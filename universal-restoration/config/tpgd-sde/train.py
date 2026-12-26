import argparse
from collections import defaultdict
import copy
import itertools
import logging
import math
import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist

import options as option
import utils as util
from data import create_dataloader, create_dataset
from data.data_sampler import DistIterSampler
from models import create_model

from datetime import timedelta

UNIVERSAL_ROOT = Path(__file__).resolve().parents[2]
if str(UNIVERSAL_ROOT) not in sys.path:
    sys.path.insert(0, str(UNIVERSAL_ROOT))
from open_clip.prior_checkpoint import load_stage1_checkpoint


def init_dist():
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    dist.init_process_group(
        backend="nccl",
        init_method="env://",
        timeout=timedelta(hours=8),
    )
    return dist.get_rank(), dist.get_world_size()

def make_loaders(opt, rank, world_size, logger):
    dataset_opt = opt["datasets"]["train"]
    train_set = create_dataset(dataset_opt)
    if opt["dist"]:
        sampler = DistIterSampler(
            train_set, world_size, rank, 200,
            batch_size=dataset_opt["batch_size"] // world_size,
        )
    else:
        sampler = None
    train_loader = create_dataloader(train_set, dataset_opt, opt, sampler)
    if not len(train_loader):
        raise ValueError("Training dataset has no complete batches")

    val_loader = None
    if "val" in opt["datasets"] and int(opt["train"].get("val_freq", 0) or 0) > 0:
        val_opt = opt["datasets"]["val"]
        val_loader = create_dataloader(create_dataset(val_opt), val_opt, opt)

    if rank <= 0:
        logger.info(
            "Train images: %d; batches per sampler epoch: %d; global batch: %d; per GPU: %d",
            len(train_set), len(train_loader), dataset_opt["batch_size"],
            dataset_opt["batch_size"] // world_size,
        )
        if val_loader is not None:
            logger.info("Validation images: %d", len(val_loader.dataset))
    return train_loader, val_loader, sampler


def validate(model, sde, val_loader, opt, rank, current_step):
    """All DDP ranks run inference to keep wrapped-module forward calls aligned."""
    limit = int(opt["train"].get("val_max_images", 100) or 0)
    total_psnr = 0.0
    total_ssim = 0.0
    per_degradation = defaultdict(lambda: {"psnr": 0.0, "ssim": 0.0, "count": 0})
    count = 0
    save_images = bool(opt["train"].get("save_val_images", False))
    if save_images and rank <= 0:
        os.makedirs(opt["path"]["val_images"], exist_ok=True)

    for val_data in val_loader:
        lq, gt = val_data["LQ"], val_data["GT"]
        state = sde.noise_state(lq)
        model.feed_data(state, lq, val_data["LQ_clip"], gt)
        model.test(sde)

        if rank <= 0:
            visuals = model.get_current_visuals()
            output = util.tensor2img(visuals["Output"].squeeze())
            target = util.tensor2img(gt.squeeze())
            degradation = val_data["type"][0]
            psnr = float(util.calculate_psnr(output, target))
            ssim = float(util.calculate_ssim(output, target))
            total_psnr += psnr
            total_ssim += ssim
            per_degradation[degradation]["psnr"] += psnr
            per_degradation[degradation]["ssim"] += ssim
            per_degradation[degradation]["count"] += 1
            if save_images:
                filename = f"{current_step}_{count}_{degradation}"
                util.save_img(output, os.path.join(opt["path"]["val_images"], filename + "_SR.png"))
                util.save_img(target, os.path.join(opt["path"]["val_images"], filename + "_GT.png"))
                util.save_img(util.tensor2img(lq.squeeze()),
                              os.path.join(opt["path"]["val_images"], filename + "_LQ.png"))
        count += 1
        if limit > 0 and count >= limit:
            break

    if rank > 0:
        return None
    return {
        "psnr": total_psnr / count,
        "ssim": total_ssim / count,
        "by_degradation": {
            name: {"count": values["count"],
                   "psnr": values["psnr"] / values["count"],
                   "ssim": values["ssim"] / values["count"]}
            for name, values in per_degradation.items()
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-opt", required=True, help="Path to Stage-II YAML options")
    parser.add_argument("--launcher", choices=("none", "pytorch"), default="none")
    parser.add_argument("--local-rank", type=int, default=0)
    parser.add_argument("--name")
    args = parser.parse_args()

    opt = option.dict_to_nonedict(option.parse(
        args.opt, is_train=True, overrides={"name": args.name}))
    if args.launcher == "pytorch":
        rank, world_size = init_dist()
        opt["dist"] = True
    else:
        rank, world_size = -1, 1
        opt["dist"] = False

    seed = int(opt["train"].get("manual_seed", 0) or 0)
    util.set_random_seed(seed + max(rank, 0))
    torch.backends.cudnn.benchmark = True

    prior_path = opt["path"]["prior"]
    if not prior_path:
        raise ValueError("path.prior must point to the new Stage-I checkpoint")
    stage1_checkpoint, preprocessing, opt["prior_meta"] = load_stage1_checkpoint(prior_path)
    for dataset_opt in opt["datasets"].values():
        dataset_opt["semantic_preprocessing"] = copy.deepcopy(preprocessing)

    resume_state = None
    if opt["path"].get("resume_state"):
        resume_state = torch.load(opt["path"]["resume_state"], map_location="cpu")
        option.check_resume(opt, resume_state["iter"])

    if rank <= 0:
        if resume_state is None:
            util.mkdir_and_rename(opt["path"]["experiments_root"])
        util.mkdirs(opt["path"][key] for key in (
            "models", "training_state", "log", "val_images"))
    if opt["dist"]:
        dist.barrier()

    if rank <= 0:
        util.setup_logger("base", opt["path"]["log"], "train_" + opt["name"],
                          level=logging.INFO, screen=False, tofile=True)
        util.setup_logger("val", opt["path"]["log"], "val_" + opt["name"],
                          level=logging.INFO, screen=False, tofile=True)
    else:
        util.setup_logger("base", opt["path"]["log"], "train",
                          level=logging.INFO, screen=False)
    logger = logging.getLogger("base")
    if rank <= 0:
        logger.info(option.dict2str(opt))

    writer = None
    if rank <= 0 and opt["use_tb_logger"] and "debug" not in opt["name"]:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(log_dir=os.path.join(opt["path"]["experiments_root"], "tb_logger"))

    train_loader, val_loader, train_sampler = make_loaders(opt, rank, world_size, logger)
    train_size = len(train_loader)
    total_iters = int(opt["train"]["niter"])
    val_freq = int(opt["train"].get("val_freq", 0) or 0)
    save_freq = int(opt["logger"]["save_checkpoint_freq"])
    print_freq = int(opt["logger"]["print_freq"])

    model = create_model(opt, stage1_checkpoint)
    if resume_state is not None:
        model.resume_training(resume_state)
        current_step = int(resume_state["iter"])
        start_epoch = int(resume_state["epoch"])
        batch_offset = int(resume_state.get("batch_in_epoch", current_step % train_size))
        best_psnr = float(resume_state.get("best_psnr", float("-inf")))
        best_iter = int(resume_state.get("best_iter", -1))
    else:
        current_step, start_epoch, batch_offset = 0, 0, 0
        best_psnr, best_iter = float("-inf"), -1

    start_epoch += batch_offset // train_size
    batch_offset %= train_size

    sde = util.IRSDE(
        max_sigma=opt["sde"]["max_sigma"],
        T=opt["sde"]["T"],
        schedule=opt["sde"]["schedule"],
        eps=opt["sde"]["eps"], device=model.device,
    )
    sde.set_model(model.model)
    if rank <= 0:
        logger.info("Start Stage-II at iter %d/%d, sampler epoch %d, batch %d",
                    current_step, total_iters, start_epoch, batch_offset)

    last_epoch, next_batch = start_epoch, batch_offset
    for epoch in itertools.count(start_epoch):
        if current_step >= total_iters:
            break
        if opt["dist"]:
            train_sampler.set_epoch(epoch)

        for batch_idx, train_data in enumerate(train_loader):
            if epoch == start_epoch and batch_idx < batch_offset:
                continue
            if current_step >= total_iters:
                break

            lq, gt = train_data["LQ"], train_data["GT"]
            timesteps, states = sde.generate_random_states(x0=gt, mu=lq)
            model.feed_data(states, lq, train_data["LQ_clip"], gt)
            model.optimize_parameters(timesteps, sde)
            current_step += 1
            model.update_learning_rate(current_step, warmup_iter=opt["train"]["warmup_iter"])
            last_epoch, next_batch = epoch, batch_idx + 1

            if print_freq > 0 and current_step % print_freq == 0 and rank <= 0:
                logs = model.get_current_log()
                logger.info("<epoch:%d, iter:%d, lr:%.3e> %s", epoch, current_step,
                            model.get_current_learning_rate(),
                            " ".join(f"{key}: {value:.4e}" for key, value in logs.items()))
                if writer is not None:
                    for key, value in logs.items():
                        writer.add_scalar(key, value, current_step)

            improved = False
            should_validate = val_loader is not None and val_freq > 0 and current_step % val_freq == 0
            if should_validate:
                metrics = validate(model, sde, val_loader, opt, rank, current_step)
                if rank <= 0:
                    avg_psnr = metrics["psnr"]
                    if avg_psnr > best_psnr:
                        best_psnr, best_iter = avg_psnr, current_step
                        improved = True
                        model.save("best")
                    logger.info("Validation PSNR %.6f, SSIM %.6f, best %.6f @ %d",
                                avg_psnr, metrics["ssim"], best_psnr, best_iter)
                    logging.getLogger("val").info(
                        "<epoch:%d, iter:%d, PSNR:%.6f, SSIM:%.6f>",
                        epoch, current_step, avg_psnr, metrics["ssim"])
                    if writer is not None:
                        writer.add_scalar("psnr", avg_psnr, current_step)
                        writer.add_scalar("ssim", metrics["ssim"], current_step)
                    for degradation, values in metrics["by_degradation"].items():
                        logger.info("Validation [%s] %d images, PSNR %.6f, SSIM %.6f",
                                    degradation, values["count"], values["psnr"], values["ssim"])
                        logging.getLogger("val").info(
                            "<iter:%d, degradation:%s, images:%d, PSNR:%.6f, SSIM:%.6f>",
                            current_step, degradation, values["count"],
                            values["psnr"], values["ssim"])
                        if writer is not None:
                            writer.add_scalar(f"val_psnr/{degradation}", values["psnr"], current_step)
                            writer.add_scalar(f"val_ssim/{degradation}", values["ssim"], current_step)
                if opt["dist"]:
                    dist.barrier()

            periodic_save = save_freq > 0 and current_step % save_freq == 0
            if rank <= 0 and (periodic_save or improved):
                model.save(current_step)
                model.save_training_state(
                    epoch, current_step, batch_in_epoch=next_batch,
                    best_psnr=best_psnr, best_iter=best_iter,
                )
            if opt["dist"] and (periodic_save or should_validate):
                dist.barrier()

        batch_offset = 0

    if rank <= 0:
        model.save(current_step)
        model.save("latest")
        model.save_training_state(
            last_epoch, current_step, batch_in_epoch=next_batch,
            best_psnr=best_psnr, best_iter=best_iter,
        )
        logger.info("Finished Stage-II at iter %d/%d, best PSNR %.6f @ %d",
                    current_step, total_iters, best_psnr, best_iter)
        if writer is not None:
            writer.close()

    if opt["dist"]:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
