import logging
import os
from collections import OrderedDict

import torch
from ema_pytorch import EMA
from torch import nn
from torch.nn.parallel import DistributedDataParallel

import models.lr_scheduler as lr_scheduler
import models.networks as networks
import open_clip
from models.modules.loss import MatchingLoss
from models.optimizer import Lion
from open_clip.prior_checkpoint import (
    check_prior_meta, load_ldel_encoder, load_stage1_component, stage1_state_dict,
)
from open_clip.prior_stage_model import (
    LocalEffectConditioner, NeighborhoodRelation, StructureEncoder,
    encode_semantic, encode_structure,
)

from .base_model import BaseModel


logger = logging.getLogger("base")


class DenoisingModel(BaseModel):
    def __init__(self, opt, stage1_checkpoint):
        super().__init__(opt)
        self.rank = torch.distributed.get_rank() if opt["dist"] else -1
        self.prior_meta = opt.get("prior_meta")
        if not isinstance(self.prior_meta, dict):
            raise ValueError("Stage II requires validated Stage I prior metadata")

        self.model = networks.define_G(opt).to(self.device)
        if opt["dist"]:
            self.model = DistributedDataParallel(
                self.model,
                device_ids=[torch.cuda.current_device()],
            )
        self.ema = EMA(self.model, beta=0.995, update_every=10).to(self.device)

        prior_config = stage1_checkpoint["prior_config"]
        structure_config = stage1_checkpoint["structure_config"]
        network_config = opt["network_G"]["setting"]
        if (network_config["context_dim"] != prior_config["embed_dim"]
                or network_config["struct_context_dim"] != structure_config["feature_dim"]
                or network_config["struct_spatial_size"] != structure_config["spatial_size"]):
            raise ValueError("Stage II network dimensions do not match the Stage I priors")

        base_model, _, _ = open_clip.create_model_and_transforms(
            prior_config["model"],
            pretrained=None,
            device=self.device,
            precision="fp32",
            force_image_size=tuple(self.prior_meta["preprocessing"]["image_size"]),
            force_quick_gelu=prior_config["force_quick_gelu"],
            force_patch_dropout=prior_config["force_patch_dropout"],
        )
        self.semantic_encoder = base_model.visual
        del base_model
        self.semantic_encoder.output_tokens = True
        self.structure_encoder = StructureEncoder(
            feature_dim=structure_config["feature_dim"],
            spatial_size=structure_config["spatial_size"],
        ).to(self.device)
        self.structure_relation = NeighborhoodRelation(
            dilations=structure_config["dilations"]).to(self.device)
        self.structure_fusion = nn.Conv2d(
            structure_config["feature_dim"] + self.structure_relation.relation_dim,
            structure_config["feature_dim"],
            kernel_size=1,
        ).to(self.device)

        state_dict = stage1_state_dict(stage1_checkpoint)
        load_stage1_component(self.semantic_encoder, state_dict, "student")
        load_stage1_component(self.structure_encoder, state_dict, "structure_encoder")
        load_stage1_component(self.structure_fusion, state_dict, "structure_fusion")
        for module in (
                self.semantic_encoder, self.structure_encoder,
                self.structure_relation, self.structure_fusion):
            module.requires_grad_(False)
            module.eval()

        conditioner = LocalEffectConditioner(
            network_config["context_dim"], freeze_encoder=True).to(self.device)
        load_ldel_encoder(stage1_checkpoint["LDEL"], conditioner.encoder)
        conditioner.encoder.requires_grad_(False)
        conditioner.encoder.eval()
        self.ema_ldel = EMA(
            conditioner.projection, beta=0.995, update_every=10).to(self.device)
        self.ldel = (DistributedDataParallel(
            conditioner, device_ids=[torch.cuda.current_device()])
            if opt["dist"] else conditioner)

        logger.info("Loaded Stage-I semantic, structure and MDEL encoders")

        self.load()
        self.ema.ema_model.load_state_dict(self.model.state_dict())
        self.ema_ldel.ema_model.load_state_dict(
            self._conditioner().projection.state_dict())

        if self.is_train:
            self.model.train()
            self.ldel.train()
            train_opt = opt["train"]
            self.loss_fn = MatchingLoss(
                train_opt["loss_type"], train_opt["is_weighted"]).to(self.device)
            self.weight = train_opt["weight"]
            parameters = [
                parameter for parameter in self.model.parameters()
                if parameter.requires_grad
            ]
            parameters.extend(self._conditioner().projection.parameters())
            optimizer = train_opt["optimizer"]
            optimizer_args = dict(
                lr=train_opt["lr_G"],
                weight_decay=float(train_opt.get("weight_decay_G", 0) or 0),
                betas=(train_opt["beta1"], train_opt["beta2"]),
            )
            if optimizer == "Adam":
                self.optimizer = torch.optim.Adam(parameters, **optimizer_args)
            elif optimizer == "AdamW":
                self.optimizer = torch.optim.AdamW(parameters, **optimizer_args)
            elif optimizer == "Lion":
                self.optimizer = Lion(parameters, **optimizer_args)
            else:
                raise ValueError(f"Unsupported optimizer: {optimizer}")
            self.optimizers.append(self.optimizer)

            if train_opt["lr_scheme"] == "MultiStepLR":
                self.schedulers.append(lr_scheduler.MultiStepLR_Restart(
                    self.optimizer,
                    train_opt["lr_steps"],
                    restarts=train_opt["restarts"],
                    weights=train_opt["restart_weights"],
                    gamma=train_opt["lr_gamma"],
                    clear_state=train_opt["clear_state"],
                ))
            elif train_opt["lr_scheme"] == "TrueCosineAnnealingLR":
                self.schedulers.append(torch.optim.lr_scheduler.CosineAnnealingLR(
                    self.optimizer,
                    T_max=train_opt["niter"],
                    eta_min=train_opt["eta_min"],
                ))
            else:
                raise ValueError(f"Unsupported learning-rate scheme: {train_opt['lr_scheme']}")
            self.log_dict = OrderedDict()

    @staticmethod
    def _unwrap(module):
        return module.module if isinstance(module, DistributedDataParallel) else module

    def _conditioner(self):
        return self._unwrap(self.ldel)

    def _degradation_conditions(self):
        features = self.ldel(self.condition)
        return {
            "deg_context": features["context"],
            "deg_spatial_map": features["prediction"],
        }

    @torch.no_grad()
    def _extract_stage1_priors(self, lq_clip):
        lq_clip = lq_clip.to(self.device, non_blocking=True)
        with torch.autocast(
                device_type=self.device.type, enabled=self.device.type == "cuda"):
            global_feature, patch_feature = encode_semantic(
                self.semantic_encoder, lq_clip)
            semantic_tokens = torch.cat(
                (global_feature.unsqueeze(1), patch_feature), dim=1)
            structure = encode_structure(
                self.structure_encoder,
                self.structure_relation,
                self.structure_fusion,
                self.condition.float(),
            )
        self.semantic_context = semantic_tokens.float()
        self.structure_map = structure["map"].float()

    def feed_data(self, state, lq, lq_clip, gt=None):
        self.state = state.to(self.device)
        self.condition = lq.to(self.device)
        if gt is not None:
            self.state_0 = gt.to(self.device)
        self._extract_stage1_priors(lq_clip)

    def optimize_parameters(self, timesteps, sde):
        sde.set_mu(self.condition)
        self.optimizer.zero_grad()
        timesteps = timesteps.to(self.device)

        degradation_conditions = self._degradation_conditions()
        noise = sde.noise_fn(
            self.state,
            timesteps.reshape(-1),
            **degradation_conditions,
            semantic_context=self.semantic_context,
            structure_map=self.structure_map,
        )
        score = sde.get_score_from_noise(noise, timesteps)
        predicted_mean = sde.reverse_sde_step_mean(self.state, score, timesteps)
        target_mean = sde.reverse_optimum_step(self.state, self.state_0, timesteps)
        loss = self.weight * self.loss_fn(predicted_mean, target_mean)
        loss.backward()
        self.optimizer.step()
        self.ema.update()
        self.ema_ldel.update()
        self.log_dict["loss"] = loss.item()

    def test(self, sde, mode="posterior", save_states=False):
        sde.set_mu(self.condition)
        model_training = self.model.training
        self.model.eval()
        with torch.no_grad():
            degradation_conditions = self._degradation_conditions()
            if mode == "sde":
                self.output = sde.reverse_sde(
                    self.state,
                    save_states=save_states,
                    **degradation_conditions,
                    semantic_context=self.semantic_context,
                    structure_map=self.structure_map,
                )
            else:
                self.output = sde.reverse_posterior(
                    self.state,
                    save_states=save_states,
                    **degradation_conditions,
                    semantic_context=self.semantic_context,
                    structure_map=self.structure_map,
                )
        self.model.train(model_training)

    def get_current_log(self):
        return self.log_dict

    def get_current_visuals(self, need_gt=True):
        visuals = OrderedDict()
        visuals["Input"] = self.condition.detach()[0].float().cpu()
        visuals["Output"] = self.output.detach()[0].float().cpu()
        if need_gt:
            visuals["GT"] = self.state_0.detach()[0].float().cpu()
        return visuals

    def print_network(self):
        description, parameter_count = self.get_network_description(self.model)
        if isinstance(self.model, DistributedDataParallel):
            network_name = (
                f"{self.model.__class__.__name__} - {self.model.module.__class__.__name__}")
        else:
            network_name = self.model.__class__.__name__
        if self.rank <= 0:
            logger.info("Network G structure: %s, with parameters: %s",
                        network_name, f"{parameter_count:,d}")
            logger.info(description)

    def load(self):
        checkpoint_path = self.opt["path"].get("pretrain_model_G")
        if checkpoint_path is None:
            return
        logger.info("Loading checkpoint from [%s] ...", checkpoint_path)
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        check_prior_meta(self.prior_meta, checkpoint["prior_meta"])
        generator = self._unwrap(self.model)
        generator.load_state_dict(checkpoint["G"], strict=True)
        self._conditioner().projection.load_state_dict(
            checkpoint["ldel_projection"], strict=True)

    def _checkpoint(self, generator, projection):
        return {
            "G": generator.state_dict(),
            "ldel_projection": projection.state_dict(),
            "prior_meta": self.prior_meta,
        }

    def save(self, iter_label):
        generator = self._unwrap(self.model)
        checkpoint = self._checkpoint(
            generator, self._conditioner().projection)
        torch.save(
            checkpoint,
            os.path.join(self.opt["path"]["models"], f"{iter_label}_G.pth"),
        )

        ema_generator = self._unwrap(self.ema.ema_model)
        ema_checkpoint = self._checkpoint(
            ema_generator, self.ema_ldel.ema_model)
        torch.save(
            ema_checkpoint,
            os.path.join(self.opt["path"]["models"], "EMA_latest.pth"),
        )

    def save_training_state(self, epoch, iter_step, **progress):
        state = {
            "epoch": epoch,
            "iter": iter_step,
            "prior_meta": self.prior_meta,
            "optimizers": [optimizer.state_dict() for optimizer in self.optimizers],
            "schedulers": [scheduler.state_dict() for scheduler in self.schedulers],
            "ema": self.ema.state_dict(),
            "ema_ldel": self.ema_ldel.state_dict(),
            **progress,
        }
        torch.save(
            state,
            os.path.join(self.opt["path"]["training_state"], f"{iter_step}.state"),
        )

    def resume_training(self, state):
        check_prior_meta(self.prior_meta, state["prior_meta"])
        super().resume_training(state)
        self.ema.load_state_dict(state["ema"])
        self.ema_ldel.load_state_dict(state["ema_ldel"])
