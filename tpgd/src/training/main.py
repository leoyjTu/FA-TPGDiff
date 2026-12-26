import json
import logging
import os
import sys
import random
from collections import Counter
from datetime import datetime
import copy

import numpy as np
import torch
from torch import optim

try:
    import wandb
except ImportError:
    wandb = None

from open_clip import create_model_and_transforms
from open_clip.prior_checkpoint import (
    check_prior_ckpt, load_ldel, pack_ldel, stage1_state_dict,
)
from open_clip.prior_stage_model import PriorStageModel

from training.data import get_data
from training.distributed import (
    broadcast_object,
    init_distributed_device,
    is_master,
)
from training.logger import setup_logging
from training.params import parse_args
from training.scheduler import cosine_lr_groups, const_lr_groups
from training.train import train_one_sampler_epoch, evaluate, unwrap_model
from training.file_utils import pt_load


def create_grad_scaler():
    """Use public GradScaler APIs available in the installed PyTorch version."""
    grad_scaler = getattr(torch.amp, "GradScaler", None)
    if grad_scaler is not None:
        return grad_scaler("cuda")
    return torch.cuda.amp.GradScaler()


def random_seed(seed=42, rank=0):
    torch.manual_seed(seed + rank)
    np.random.seed(seed + rank)
    random.seed(seed + rank)


def _transform_size(value):
    if isinstance(value, int):
        return [int(value), int(value)]
    return [int(item) for item in value]


def _interpolation_name(value):
    return str(getattr(value, "value", value)).lower()


def make_preprocess(preprocess_train, preprocess_val, patch_size):
    """Describe the preprocessing actually used by the shared-patch dataset."""
    train_transforms = preprocess_train.transforms
    val_transforms = preprocess_val.transforms

    def find(transforms, class_name):
        return next(
            transform for transform in transforms
            if transform.__class__.__name__ == class_name
        )

    train_crop = find(train_transforms, "RandomResizedCrop")
    resize = find(val_transforms, "Resize")
    center_crop = find(val_transforms, "CenterCrop")
    normalize = find(val_transforms, "Normalize")
    image_size = _transform_size(center_crop.size)
    shared_crop_size = [int(patch_size), int(patch_size)]

    return {
        "image_mean": [float(value) for value in normalize.mean],
        "image_std": [float(value) for value in normalize.std],
        "image_size": image_size,
        "inference": {
            "resize_mode": "direct_resize",
            "resize_size": image_size,
            "crop_size": image_size,
            "interpolation": _interpolation_name(resize.interpolation),
            "antialias": True,
            "convert_to_rgb": True,
            "input_range": "uint8_or_float_[0,1]",
        },
        "training": {
            "crop_type": "shared_random_crop",
            "crop_size": shared_crop_size,
            "semantic_resize_size": _transform_size(train_crop.size),
            "interpolation": _interpolation_name(train_crop.interpolation),
            "antialias": True,
            "horizontal_flip": True,
            "rotation_90": True,
            "convert_to_rgb": True,
        },
    }


def resume_position(sampler_epoch, batch_in_sampler_epoch, num_batches):
    sampler_epoch = int(sampler_epoch)
    batch_in_sampler_epoch = int(batch_in_sampler_epoch)
    if batch_in_sampler_epoch == num_batches:
        return sampler_epoch + 1, 0
    return sampler_epoch, batch_in_sampler_epoch


def calibration_mode(args):
    if args.ldel_calibration_strategy == "match_sampling":
        return args.sampling_mode
    return args.ldel_calibration_strategy


def calibration_references(dataset, strategy, seed, max_samples=None):
    if strategy == "balanced":
        generator = random.Random(int(seed))
        pools = {
            task: list(dataset.task_to_indices[task])
            for task in dataset.task_list
        }
        for pool in pools.values():
            generator.shuffle(pool)
        references = []
        active_tasks = list(dataset.task_list)
        while active_tasks:
            generator.shuffle(active_tasks)
            next_active_tasks = []
            for task in active_tasks:
                pool = pools[task]
                references.append(pool.pop())
                if pool:
                    next_active_tasks.append(task)
            active_tasks = next_active_tasks
    else:
        references = list(range(len(dataset)))
    if max_samples is not None:
        references = references[:int(max_samples)]
    if not references:
        raise ValueError("MDEL calibration has no selected samples")
    return references


def data_config(args, data):
    dataset = data["train"].dataloader.dataset
    return {
        "manifest": dataset.manifest,
        "dataset_size": len(dataset),
        "task_list": list(dataset.task_list),
        "sampling_mode": args.sampling_mode,
        "online_denoise": bool(args.online_denoise),
        "denoise_task": args.denoise_task,
        "denoise_sigmas": [float(value) for value in args.denoise_sigmas],
        "ldel_calibration_strategy": calibration_mode(args),
        "ldel_calibration_samples": args.ldel_calibration_samples,
        "ldel_patch_size": int(args.ldel_patch_size),
        "seed": int(args.seed),
        "csv_separator": args.csv_separator,
        "aug_cfg": copy.deepcopy(args.aug_cfg),
    }


def _config_for_logging(config):
    return {
        key.replace("ldel_", "mdel_", 1): value
        for key, value in config.items() if key != "manifest"
    }


def _is_no_decay_parameter(name, parameter):
    lowered = name.lower()
    return (
        parameter.ndim < 2
        or lowered.endswith(".bias")
        or "bn" in lowered
        or "ln" in lowered
        or "norm" in lowered
    )


def optimizer_groups(model, args):
    core = unwrap_model(model)
    semantic_ids = {
        id(parameter) for parameter in core.student.parameters()
        if parameter.requires_grad
    }

    buckets = {
        "semantic_decay": [],
        "semantic_no_decay": [],
        "prior_decay": [],
        "prior_no_decay": [],
    }
    for name, parameter in core.named_parameters():
        if not parameter.requires_grad:
            continue
        parameter_id = id(parameter)
        family = "semantic" if parameter_id in semantic_ids else "prior"
        decay = "no_decay" if _is_no_decay_parameter(name, parameter) else "decay"
        group_name = f"{family}_{decay}"
        buckets[group_name].append(parameter)

    groups = []
    for group_name, parameters in buckets.items():
        semantic = group_name.startswith("semantic_")
        no_decay = group_name.endswith("_no_decay")
        groups.append({
            "name": group_name,
            "params": parameters,
            "lr": float(args.semantic_lr if semantic else args.lr),
            "base_lr": float(args.semantic_lr if semantic else args.lr),
            "weight_decay": 0.0 if no_decay else float(args.wd),
        })
    return groups


def group_config(optimizer):
    return {
        group["name"]: {
            "parameter_tensors": len(group["params"]),
            "parameter_count": sum(parameter.numel() for parameter in group["params"]),
            "base_lr": float(group["base_lr"]),
            "weight_decay": float(group["weight_decay"]),
        }
        for group in optimizer.param_groups
    }


def make_checkpoint(
        model, optimizer, scaler, args, embed_dim, data, current_iter,
        sampler_epoch, batch_in_sampler_epoch, best_iter, best_val_loss):

    sampler_epoch, batch_in_sampler_epoch = resume_position(
        sampler_epoch,
        batch_in_sampler_epoch,
        data["train"].dataloader.num_batches,
    )

    target_model = unwrap_model(model)

    checkpoint = {
        "iter": int(current_iter),
        "sampler_epoch": int(sampler_epoch),
        "batch_in_sampler_epoch": int(batch_in_sampler_epoch),
        "best_iter": int(best_iter),
        "best_val_loss": float(best_val_loss),
        "amp_skipped_updates": int(getattr(args, "amp_skipped_updates", 0)),
        "state_dict": target_model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "training_args": copy.deepcopy(vars(args)),
        "data_config": data_config(args, data),
        "optimizer_group_config": group_config(optimizer),
        "prior_config": {
            "model": args.model,
            "embed_dim": embed_dim,
            "force_quick_gelu": args.force_quick_gelu,
            "force_patch_dropout": args.force_patch_dropout,
            "preprocessing": copy.deepcopy(args.prior_preprocess),
        },
        "semantic_config": target_model.semantic_config(),
        "structure_config": target_model.structure_config(),
    }

    checkpoint["LDEL"] = pack_ldel(
        target_model.effect_encoder,
        target_model.effect_builder,
        loss_config=target_model.effect_loss.config(),
    )

    if scaler is not None:
        checkpoint["scaler"] = scaler.state_dict()

    return checkpoint


def save_checkpoint(checkpoint, checkpoint_path, filename):
    os.makedirs(checkpoint_path, exist_ok=True)
    destination = os.path.join(checkpoint_path, filename)
    tmp_save_path = destination + ".tmp"
    torch.save(checkpoint, tmp_save_path)
    os.replace(tmp_save_path, destination)


def calibrate_ldel(model, data, args, device):
    """Run distributed two-pass calibration once, or reuse restored statistics."""
    target_model = unwrap_model(model)
    calibrated_count = torch.tensor(
        int(bool(target_model.effect_builder.calibrated)),
        device=device, dtype=torch.int64)
    if args.distributed:
        torch.distributed.all_reduce(calibrated_count, op=torch.distributed.ReduceOp.SUM)
        if calibrated_count.item() not in (0, args.world_size):
            raise RuntimeError("MDEL calibrated state differs across distributed ranks")
    needs_calibration = calibrated_count.item() == 0
    if needs_calibration and 'train' in data:
        calibration_set = copy.copy(data['train'].dataloader.dataset)
        calibration_set.is_train = False
        calibration_set.calibration_only = True
        calibration_set.set_epoch(0)
        calibration_strategy = calibration_mode(args)
        calibration_sequence = calibration_references(
            calibration_set, calibration_strategy, args.seed,
            args.ldel_calibration_samples)
        calibration_world_size = args.world_size if args.distributed else 1
        calibration_rank = args.rank if args.distributed else 0
        local_references = calibration_sequence[
            calibration_rank::calibration_world_size]
        calibration_loader = torch.utils.data.DataLoader(
            calibration_set, batch_size=1, shuffle=False,
            sampler=local_references, num_workers=0)
        progress_callback = None
        if is_master(args):
            calibration_counts = Counter()
            for sample_reference in calibration_sequence:
                sample_index = (
                    int(sample_reference[0])
                    if isinstance(sample_reference, (tuple, list)) else int(sample_reference))
                calibration_counts[str(calibration_set.deg_labels_raw[sample_index])] += 1
            shard_sizes = [
                len(calibration_sequence[rank::calibration_world_size])
                for rank in range(calibration_world_size)]
            logging.info(
                "MDEL distributed calibration strategy=%s global_samples=%d "
                "shard_sizes=%s task_counts=%s",
                calibration_strategy, len(calibration_sequence), shard_sizes,
                dict(sorted(calibration_counts.items())))

            def progress_callback(stage, completed, total):
                interval = max(1, total // 10)
                if completed == 1 or completed == total or completed % interval == 0:
                    logging.info(
                        "MDEL calibration pass %d/2 rank-0 shard progress=%d/%d",
                        stage, completed, total)

        target_model.effect_builder.calibrate(
            calibration_loader,
            device,
            distributed=args.distributed,
            progress_callback=progress_callback,
        )
    b = target_model.effect_builder
    if not bool(b.calibrated):
        raise RuntimeError(
            "MDEL statistics must be calibrated from training data or restored from a checkpoint")
    if is_master(args):
        logging.info("Frozen TRAIN target statistics: lambda=%s tau=%s sm=%s sv2=%s",
                     b.lambdas.tolist(), b.taus.tolist(), b.s_m.tolist(), b.s_v2.tolist())


def main(argv):
    args = parse_args(argv)
    args.amp_skipped_updates = 0
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False

    device = init_distributed_device(args)

    if args.name is None:
        model_name_safe = args.model.replace('/', '-')
        date_str = datetime.now().strftime("%Y_%m_%d-%H_%M_%S")
        if args.distributed:
            date_str = broadcast_object(args, date_str)
        args.name = '-'.join([
            date_str,
            f"priors_{model_name_safe}",
            f"sem_lr_{args.semantic_lr}",
            f"prior_lr_{args.lr}",
            f"b_{args.batch_size}",
            f"j_{args.workers}",
            f"p_{args.precision}",
        ])

    log_enabled = bool(args.logs) and args.logs.lower() != "none"
    log_base_path = os.path.join(args.logs, args.name) if log_enabled else ""
    args.save_logs = log_enabled and is_master(args)
    args.log_path = None
    args.wandb = "wandb" in args.report_to or "all" in args.report_to
    args.tensorboard = "tensorboard" in args.report_to or "all" in args.report_to
    args.checkpoint_path = os.path.join(log_base_path, "checkpoints") if log_enabled else ""
    args.results_path = os.path.join(log_base_path, "results_priors.jsonl") if log_enabled else ""
    args.tensorboard_path = (
        os.path.join(log_base_path, "tensorboard")
        if args.save_logs and args.tensorboard else ""
    )
    if args.save_logs:
        os.makedirs(log_base_path, exist_ok=True)
        args.log_path = os.path.join(log_base_path, "train.log")
        if os.path.exists(args.log_path) and args.resume is None:
            print(f"Experiment already exists: {log_base_path}. Set a different --name.")
            return -1
        for directory in (args.checkpoint_path, args.tensorboard_path):
            if directory:
                os.makedirs(directory, exist_ok=True)

    args.log_level = logging.DEBUG if args.debug else logging.INFO
    setup_logging(args.log_path, args.log_level)

    if args.distributed:
        logging.info(
            f'Running in distributed mode with multiple processes. Device: {args.device}.'
            f'Process (global: {args.rank}, local {args.local_rank}), total {args.world_size}.')
    else:
        logging.info(f'Running with a single process. Device {args.device}.')

    random_seed(args.seed, 0)
    base_model, preprocess_train, preprocess_val = create_model_and_transforms(
        args.model,
        args.pretrained,
        precision=args.precision,
        device=device,
        jit=False,
        force_quick_gelu=args.force_quick_gelu,
        force_patch_dropout=args.force_patch_dropout,
        pretrained_image=args.pretrained_image,
        image_mean=args.image_mean,
        image_std=args.image_std,
        aug_cfg=args.aug_cfg,
        output_dict=True,
    )
    args.prior_preprocess = make_preprocess(
        preprocess_train, preprocess_val, args.ldel_patch_size)

    teacher_encoder = base_model.visual
    student_encoder = copy.deepcopy(base_model.visual)
    if args.grad_checkpointing:
        student_encoder.set_grad_checkpointing(True)
        logging.info("Enabled gradient checkpointing for the trainable semantic Student encoder")
    embed_dim = base_model.visual.output_dim

    model = PriorStageModel(
        teacher_encoder=teacher_encoder,
        student_encoder=student_encoder,
        content_loss_weight=args.content_loss_weight,
        deg_loss_weight=args.deg_loss_weight,
        lambda_global=args.lambda_global,
        lambda_local=args.lambda_local,
        lambda_relation=args.lambda_relation,
        tau_local=args.tau_local,
        structure_loss_weight=args.w_struct,
        lambda_struct_relation=args.lambda_struct_relation,
        lambda_struct_contrast=args.lambda_struct_contrast,
        lambda_struct_equiv=args.lambda_struct_equiv,
        tau_struct_contrast=args.tau_struct_contrast,
        lambda_corr=args.ldel_lambda_corr,
        lambda_grad=args.ldel_lambda_grad,
        alpha_r=args.ldel_alpha_r,
    ).to(device)
    del base_model

    random_seed(args.seed, args.rank)

    if is_master(args):
        training_config = {
            "model": args.model,
            "pretrained": args.pretrained,
            "train_data": args.train_data,
            "val_data": args.val_data,
            "sampling": args.sampling_mode,
            "iterations": args.niter,
            "warmup": args.warmup_iter,
            "batch_size_per_rank": args.batch_size,
            "world_size": args.world_size,
            "precision": args.precision,
            "structure_validation": (
                "fast_single_transform" if args.fast_structure_validation else "full_five_transform"),
            "semantic_lr": args.semantic_lr,
            "prior_lr": args.lr,
            "weight_decay": args.wd,
            "scheduler": args.lr_scheduler,
            "seed": args.seed,
            "semantic_weights": {
                "total": args.content_loss_weight,
                "global": args.lambda_global,
                "local": args.lambda_local,
                "relation": args.lambda_relation,
                "local_temperature": args.tau_local,
            },
            "structure_weights": {
                "total": args.w_struct,
                "relation": args.lambda_struct_relation,
                "contrast": args.lambda_struct_contrast,
                "equivariance": args.lambda_struct_equiv,
                "contrast_temperature": args.tau_struct_contrast,
            },
            "degradation_weight": args.deg_loss_weight,
            "mdel_residual_loss": {
                "lambda_corr": args.ldel_lambda_corr,
                "lambda_grad": args.ldel_lambda_grad,
                "alpha_r": args.ldel_alpha_r,
            },
        }
        logging.info(
            "Stage I config: %s",
            json.dumps(training_config, sort_keys=True, default=str))
        if args.fast_structure_validation:
            logging.warning(
                "Fast structure validation is enabled; its metric and best-checkpoint "
                "selection are not directly comparable with full five-transform validation.")

    if args.distributed:
        ddp_args = {}
        if args.ddp_static_graph:
            ddp_args['static_graph'] = True
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[device], **ddp_args)

    optimizer = None
    scaler = None

    if args.train_data:
        parameter_groups = optimizer_groups(model, args)
        optimizer = optim.AdamW(
            parameter_groups,
            lr=args.lr,
            betas=(args.beta1, args.beta2),
            eps=args.eps,
        )
        current_groups = group_config(optimizer)
        logging.info("Stage I optimizer groups: %s", json.dumps(current_groups, sort_keys=True))

        scaler = create_grad_scaler() if args.precision == "amp" else None

    current_iter = 0
    sampler_epoch = 0
    batch_in_sampler_epoch = 0
    best_iter = -1
    best_val_loss = float("inf")
    if args.resume is not None:
        checkpoint = pt_load(args.resume, map_location='cpu')
        target_model = unwrap_model(model)
        checkpoint_semantic, checkpoint_structure = check_prior_ckpt(checkpoint)
        if checkpoint_semantic != target_model.semantic_config():
            raise ValueError("Stage-I semantic loss configuration differs from the checkpoint")
        if checkpoint_structure != target_model.structure_config():
            raise ValueError("Stage-I structure configuration differs from the checkpoint")
        load_ldel(
            checkpoint["LDEL"],
            target_model.effect_encoder,
            target_model.effect_builder,
            expected_loss_config=target_model.effect_loss.config(),
        )
        current_iter = int(checkpoint["iter"])
        sampler_epoch = int(checkpoint["sampler_epoch"])
        batch_in_sampler_epoch = int(checkpoint.get("batch_in_sampler_epoch", 0))
        best_iter = int(checkpoint["best_iter"])
        best_val_loss = float(checkpoint["best_val_loss"])
        args.amp_skipped_updates = int(
            checkpoint.get("amp_skipped_updates", 0))
        target_model.load_state_dict(stage1_state_dict(checkpoint), strict=True)
        if optimizer is not None:
            optimizer.load_state_dict(checkpoint["optimizer"])
        if scaler is not None:
            scaler.load_state_dict(checkpoint["scaler"])
        logging.info(
            "=> resuming checkpoint '%s' (iter %d, sampler_epoch %d, batch %d, "
            "cumulative AMP skips %d)",
            args.resume, current_iter, sampler_epoch, batch_in_sampler_epoch,
            args.amp_skipped_updates)

    data = get_data(
        args, (preprocess_train, preprocess_val), epoch=sampler_epoch)
    if 'train' in data:
        sampler_epoch, batch_in_sampler_epoch = resume_position(
            sampler_epoch, batch_in_sampler_epoch,
            data['train'].dataloader.num_batches)
    current_data_config = data_config(args, data) if 'train' in data else None
    if 'train' in data and is_master(args):
        logging.info("Stage I data config: %s", _config_for_logging(current_data_config))
    calibrate_ldel(model, data, args, device)

    scheduler = None
    if optimizer is not None:
        total_steps = args.niter
        base_lrs = [group["base_lr"] for group in optimizer.param_groups]
        if args.lr_scheduler == "cosine":
            scheduler = cosine_lr_groups(
                optimizer, base_lrs, args.warmup_iter, total_steps)
        else:
            scheduler = const_lr_groups(
                optimizer, base_lrs, args.warmup_iter, total_steps)

    writer = None
    if args.save_logs and args.tensorboard:
        if os.name == "nt":
            # TensorBoard's own filesystem implementation supports Unicode
            # Windows paths without importing an unrelated TensorFlow runtime.
            import tensorboard.compat as tb_compat
            from tensorboard.compat import tensorflow_stub
            tb_compat.tf = tensorflow_stub
        import torch.utils.tensorboard as tensorboard
        writer = tensorboard.SummaryWriter(args.tensorboard_path)

    if args.wandb and is_master(args):
        if wandb is None:
            raise RuntimeError("wandb is enabled but not installed")
        if "train" in data:
            args.train_sz = data["train"].dataloader.num_samples
        if "val" in data:
            args.val_sz = data["val"].dataloader.num_samples
        wandb.init(
            project=args.wandb_project_name,
            name=args.name,
            id=args.name,
            notes=args.wandb_notes,
            tags=[],
            resume=None,
            config=_config_for_logging(vars(args)),
        )
        if args.debug:
            wandb.watch(model, log='all')

    if 'train' not in data:
        evaluate(model, data, current_iter, args, writer)
        if writer is not None:
            writer.close()
        return

    logging.info(
        "Stage I iteration training: current_iter=%d, niter=%d, sampler_epoch=%d, batch=%d, "
        "per-rank batch=%d, global batch=%d, batches/sampler_epoch=%d",
        current_iter, args.niter, sampler_epoch, batch_in_sampler_epoch, args.batch_size,
        args.batch_size * args.world_size, data['train'].dataloader.num_batches)

    def iteration_end(current_completed_iter, active_sampler_epoch, next_batch_index):
        nonlocal best_iter, best_val_loss
        save_best = False
        should_validate = (
            "val" in data and args.val_freq > 0
            and current_completed_iter % args.val_freq == 0
        )
        if should_validate:
            metrics = evaluate(model, data, current_completed_iter, args, writer)
            if is_master(args):
                val_loss = float(metrics["priors_val_loss_total"])
                if val_loss < best_val_loss:
                    best_iter = current_completed_iter
                    best_val_loss = val_loss
                    save_best = True
                logging.info(
                    "[Val @ %d] Best: %.5f @ iter %d",
                    current_completed_iter, best_val_loss, best_iter)
            if args.world_size > 1:
                best_state = broadcast_object(
                    args, (best_iter, best_val_loss, save_best) if is_master(args) else None)
                best_iter, best_val_loss, save_best = best_state

        should_checkpoint = (
            args.save_checkpoint_freq > 0
            and current_completed_iter % args.save_checkpoint_freq == 0
        )

        if args.save_logs and (save_best or should_checkpoint):
            checkpoint_dict = make_checkpoint(
                model, optimizer, scaler, args, embed_dim, data,
                current_completed_iter, active_sampler_epoch, next_batch_index,
                best_iter, best_val_loss,
            )
            if save_best:
                save_checkpoint(checkpoint_dict, args.checkpoint_path, "best.pt")
            if should_checkpoint:
                save_checkpoint(
                    checkpoint_dict, args.checkpoint_path,
                    f"iter_{current_completed_iter}.pt",
                )
                logging.info(
                    "Saved Stage I iter_%d.pt (sampler_epoch=%d).",
                    current_completed_iter, active_sampler_epoch,
                )
        if args.distributed and (save_best or should_checkpoint):
            torch.distributed.barrier()

    while current_iter < args.niter:
        data['train'].set_epoch(sampler_epoch)
        if is_master(args):
            logging.info(
                "Start SamplerEpoch: %d batch %d at iter %d/%d",
                sampler_epoch, batch_in_sampler_epoch, current_iter, args.niter)
        iter_before_epoch = current_iter
        current_iter, batch_in_sampler_epoch = train_one_sampler_epoch(
            model, data, sampler_epoch, current_iter, args.niter,
            optimizer, scaler, scheduler, args, tb_writer=writer,
            iteration_end_callback=iteration_end,
            start_batch_index=batch_in_sampler_epoch)
        if current_iter == iter_before_epoch:
            raise RuntimeError(
                "A complete sampler epoch produced no optimizer update; "
                "check AMP overflows and the training DataLoader")
        if batch_in_sampler_epoch >= data['train'].dataloader.num_batches:
            sampler_epoch += 1
            batch_in_sampler_epoch = 0

    final_saved_periodically = (
        args.save_checkpoint_freq > 0
        and current_iter % args.save_checkpoint_freq == 0
    )
    if args.save_logs and not final_saved_periodically:
        checkpoint_dict = make_checkpoint(
            model, optimizer, scaler, args, embed_dim, data,
            current_iter, sampler_epoch, batch_in_sampler_epoch,
            best_iter, best_val_loss)
        save_checkpoint(
            checkpoint_dict, args.checkpoint_path, f"iter_{current_iter}.pt")
        logging.info(
            "Saved final iter_%d.pt (best=%.5f @ iter %d).",
            current_iter, best_val_loss, best_iter)
    elif args.save_logs:
        logging.info(
            "Final iter_%d.pt was already saved by the periodic checkpoint "
            "at the last successful update (best=%.5f @ iter %d).",
            current_iter, best_val_loss, best_iter)

    logging.info(
        "Completed Stage I at exactly iter %d/%d; resume sampler_epoch=%d batch=%d.",
        current_iter, args.niter, sampler_epoch, batch_in_sampler_epoch)
    logging.info(
        "Stage I cumulative AMP skipped optimizer updates: %d.",
        int(getattr(args, "amp_skipped_updates", 0)))

    if writer is not None:
        writer.close()
    if args.wandb and is_master(args):
        wandb.finish()

if __name__ == "__main__":
    main(sys.argv[1:])
