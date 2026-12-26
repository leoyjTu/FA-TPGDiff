import json
import logging
import time
from contextlib import contextmanager

import torch
import torch.distributed as dist
import torch.nn.functional as F

try:
    import wandb
except ImportError:
    wandb = None

from open_clip import get_input_dtype
from .distributed import is_master
from .precision import get_autocast


LOSS_TAGS = {
    "loss_total": "loss_total",
    "loss_sem_total": "loss_sem_total",
    "loss_deg": "loss_deg_total",
    "loss_struct_total": "loss_struct_total",
    "loss_sem_global": "sem_global",
    "loss_sem_local": "sem_local",
    "loss_sem_relation": "sem_relation",
    "L_d": "L_d",
    "L_m": "L_m",
    "L_r": "L_r",
    "loss_struct_relation": "struct_relation",
    "loss_struct_contrast": "struct_contrast",
    "loss_struct_equiv": "struct_equiv",
    "loss_struct_equiv_cos": "struct_equiv_cos",
    "loss_struct_equiv_smooth": "struct_equiv_smooth",
}
TRAIN_TENSORBOARD_KEYS = {key: f"train/{tag}" for key, tag in LOSS_TAGS.items()}
TRAIN_TENSORBOARD_KEYS.update({"lr_semantic": "train/lr_semantic", "lr_prior": "train/lr_prior"})
VAL_TENSORBOARD_KEYS = {
    f"priors_val_{key}": f"val/{tag}" for key, tag in LOSS_TAGS.items()
}
VAL_TENSORBOARD_KEYS["priors_val_loss_deg"] = "val/loss_deg"
VAL_TENSORBOARD_KEYS["priors_val_cos_sim"] = "val/cos_sim"

RESULTS_JSON_KEYS = (
    "iter", "priors_val_loss_total", "priors_val_loss_sem_total",
    "priors_val_loss_deg", "priors_val_loss_struct_total", "priors_val_cos_sim",
)


def effect_inputs(batch, device):
    """Raw aligned RGB inputs used by structure and MDEL branches."""
    return {
        "raw_gt": batch["GT"].to(device=device, dtype=torch.float32, non_blocking=True),
        "raw_lq": batch["LQ"].to(device=device, dtype=torch.float32, non_blocking=True),
        "source_valid": batch["source_valid"].to(
            device=device, dtype=torch.float32, non_blocking=True
        ),
    }


class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.sum = 0.0
        self.count = 0
        self.avg = 0.0

    def update(self, value, count=1):
        self.sum += float(value) * count
        self.count += count
        self.avg = self.sum / self.count


def unwrap_model(model):
    return model.module if hasattr(model, "module") else model


def _bad_rank_count(local_bad, args, device):
    """Keep failure decisions consistent across DDP processes."""
    result = torch.tensor(int(bool(local_bad)), device=device, dtype=torch.int32)
    if getattr(args, "distributed", False):
        dist.all_reduce(result, op=dist.ReduceOp.SUM)
    return int(result.item())


@torch.no_grad()
def _has_nonfinite_gradients(model):
    finite = [torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None]
    return bool(finite) and not bool(torch.stack(finite).all().item())


def _log_numeric_anomaly(kind, current_iter, args, outputs, names=(), scale=None):
    losses = {
        name: float(value.detach().float().item())
        for name, value in outputs.items()
        if name in LOSS_TAGS and torch.is_tensor(value) and value.numel() == 1
    }
    logging.error(
        "Stage-I %s at pending iter %d, rank %d/%d, AMP scale=%s, "
        "nonfinite=%s, losses=%s",
        kind, current_iter, getattr(args, "rank", 0), getattr(args, "world_size", 1),
        scale, list(names), json.dumps(losses, sort_keys=True),
    )


def _branch_lrs(optimizer):
    semantic_lr = next(
        float(group["lr"]) for group in optimizer.param_groups
        if group.get("name", "").startswith("semantic_")
    )
    prior_lr = next(
        float(group["lr"]) for group in optimizer.param_groups
        if group.get("name", "").startswith("prior_")
    )
    return {"lr_semantic": semantic_lr, "lr_prior": prior_lr}


@contextmanager
def stable_validation():
    old_benchmark = torch.backends.cudnn.benchmark
    old_deterministic = torch.backends.cudnn.deterministic
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    try:
        yield
    finally:
        torch.backends.cudnn.benchmark = old_benchmark
        torch.backends.cudnn.deterministic = old_deterministic


@torch.no_grad()
def reduce_logging_stats(stats, batch_size, args, device):
    names = tuple(stats)
    packed = torch.tensor(
        [float(stats[name]) * batch_size for name in names] + [float(batch_size)],
        device=device, dtype=torch.float64,
    )
    if getattr(args, "distributed", False):
        dist.all_reduce(packed, op=dist.ReduceOp.SUM)
    means = (packed[:-1] / packed[-1].clamp_min(1)).tolist()
    return dict(zip(names, means))


def train_one_sampler_epoch(
    model, data, sampler_epoch, current_iter, total_iters, optimizer, scaler,
    scheduler, args, tb_writer=None, iteration_end_callback=None, start_batch_index=0,
):
    device = torch.device(args.device)
    autocast = get_autocast(args.precision)
    input_dtype = get_input_dtype(args.precision)
    model.train()

    batch_time = AverageMeter()
    data_time = AverageMeter()
    end_time = time.time()
    next_batch_index = int(start_batch_index)

    for batch_index, batch in enumerate(data["train"].dataloader):
        if batch_index < start_batch_index:
            continue
        if current_iter >= total_iters:
            break
        next_batch_index = batch_index + 1
        pending_iter = current_iter + 1

        if not args.skip_scheduler:
            scheduler(current_iter)
        learning_rates = _branch_lrs(optimizer)
        img_gt = batch["gt"].to(device=device, dtype=input_dtype, non_blocking=True)
        img_lq = batch["lq"].to(device=device, dtype=input_dtype, non_blocking=True)
        raw_inputs = effect_inputs(batch, device)
        batch_size = img_gt.shape[0]
        data_time.update(time.time() - end_time)
        optimizer.zero_grad(set_to_none=True)

        with autocast():
            outputs = model(
                img_gt=img_gt, img_lq=img_lq, return_embeddings=False, **raw_inputs,
            )
            total_loss = outputs["loss_total"]

        local_bad = not bool(torch.isfinite(total_loss.detach()).item())
        bad_ranks = _bad_rank_count(local_bad, args, device)
        if bad_ranks:
            _log_numeric_anomaly(
                "forward", pending_iter, args, outputs, ["loss_total"] if local_bad else [],
                scaler.get_scale() if scaler is not None else None,
            )
            raise FloatingPointError(
                f"Non-finite Stage-I forward/loss at iter {pending_iter} "
                f"on {bad_ranks} DDP rank(s)"
            )

        if scaler is None:
            total_loss.backward()
        else:
            scaler.scale(total_loss).backward()
            scaler.unscale_(optimizer)

        found_inf = _has_nonfinite_gradients(model)
        bad_ranks = _bad_rank_count(found_inf, args, device)
        if bad_ranks not in (0, int(getattr(args, "world_size", 1))):
            _log_numeric_anomaly(
                "DDP gradient mismatch", pending_iter, args, outputs,
                scale=scaler.get_scale() if scaler is not None else None,
            )
            raise RuntimeError("Non-finite gradient detection differs across DDP ranks")
        if found_inf and scaler is None:
            _log_numeric_anomaly("FP32 gradient", pending_iter, args, outputs)
            raise FloatingPointError(f"Non-finite FP32 gradients at iter {pending_iter}")

        if not found_inf and args.grad_clip_norm is not None:
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), args.grad_clip_norm, norm_type=2.0
            )
            if _bad_rank_count(not bool(torch.isfinite(grad_norm).item()), args, device):
                _log_numeric_anomaly(
                    "gradient clipping", pending_iter, args, outputs, ["grad_norm"],
                    scaler.get_scale() if scaler is not None else None,
                )
                raise FloatingPointError("Non-finite gradient clipping norm")

        if scaler is None:
            optimizer.step()
            updated = True
        else:
            scale_before = float(scaler.get_scale())
            scaler.step(optimizer)
            scaler.update()
            scale_after = float(scaler.get_scale())
            updated = scale_after >= scale_before

        if not updated:
            args.amp_skipped_updates = int(getattr(args, "amp_skipped_updates", 0)) + 1
            if is_master(args):
                logging.warning(
                    "AMP skipped optimizer update at pending iter %d "
                    "(scale %.4g -> %.4g, cumulative skips %d); "
                    "current_iter was not advanced.",
                    pending_iter, scale_before, scale_after, args.amp_skipped_updates,
                )
            end_time = time.time()
            continue

        current_iter += 1
        batch_time.update(time.time() - end_time)
        end_time = time.time()

        should_log = current_iter % args.print_freq == 0 or current_iter == total_iters
        if should_log:
            stats = {
                name: outputs[name].detach().item()
                for name in LOSS_TAGS if name in outputs
            }
            stats.update(learning_rates)
            global_stats = reduce_logging_stats(stats, batch_size, args, device)

            if is_master(args):
                logging.info(
                    "Iter [%d/%d] LR-sem: %.3e LR-prior: %.3e "
                    "Loss: %.5f Sem: %.5f Deg: %.5f Struct: %.5f "
                    "Data: %.1f ms Time: %.1f ms",
                    current_iter, total_iters,
                    global_stats["lr_semantic"], global_stats["lr_prior"],
                    global_stats["loss_total"], global_stats["loss_sem_total"],
                    global_stats["loss_deg"], global_stats["loss_struct_total"],
                    data_time.avg * 1000, batch_time.avg * 1000,
                )
                if tb_writer is not None:
                    for name, tag in TRAIN_TENSORBOARD_KEYS.items():
                        if name in global_stats:
                            tb_writer.add_scalar(tag, global_stats[name], current_iter)
                if getattr(args, "wandb", False):
                    wandb.log({
                        **{TRAIN_TENSORBOARD_KEYS[name]: value
                           for name, value in global_stats.items()
                           if name in TRAIN_TENSORBOARD_KEYS},
                        "iter": current_iter,
                    })
                batch_time.reset()
                data_time.reset()

        if iteration_end_callback is not None:
            iteration_end_callback(current_iter, sampler_epoch, next_batch_index)
        if current_iter >= total_iters:
            break

    return current_iter, next_batch_index


def evaluate(model, data, current_iter, args, tb_writer=None):
    if not is_master(args) or "val" not in data:
        return {}

    device = torch.device(args.device)
    autocast = get_autocast(args.precision)
    input_dtype = get_input_dtype(args.precision)
    was_training = model.training
    model.eval()
    eval_model = unwrap_model(model)  # Avoid DDP buffer broadcasts in rank-zero validation.
    metric_names = tuple(LOSS_TAGS)
    metric_sums = torch.zeros(len(metric_names) + 1, device=device, dtype=torch.float64)
    num_samples = 0

    try:
        with stable_validation(), torch.no_grad():
            for batch in data["val"].dataloader:
                img_gt = batch["gt"].to(device=device, dtype=input_dtype, non_blocking=True)
                img_lq = batch["lq"].to(device=device, dtype=input_dtype, non_blocking=True)
                with autocast():
                    outputs = eval_model(
                        img_gt=img_gt, img_lq=img_lq, return_embeddings=True,
                        full_structure_validation=not getattr(
                            args, "fast_structure_validation", False
                        ),
                        **effect_inputs(batch, device),
                    )
                cos_sim = F.cosine_similarity(
                    outputs["student_global"], outputs["teacher_global"], dim=-1
                ).mean()
                values = torch.stack(
                    [outputs[name].detach().double() for name in metric_names]
                    + [cos_sim.detach().double()]
                )
                batch_size = img_gt.size(0)
                metric_sums += values * batch_size
                num_samples += batch_size
    finally:
        model.train(was_training)

    if num_samples == 0:
        return {}
    mean_values = (metric_sums / num_samples).cpu().tolist()
    metrics = {
        **{f"priors_val_{name}": mean_values[index]
           for index, name in enumerate(metric_names)},
        "priors_val_cos_sim": mean_values[-1],
        "iter": current_iter,
    }
    logging.info(
        "[Val @ %d] Total: %.5f Semantic: %.5f Cos: %.5f "
        "Degradation: %.5f Structure: %.5f",
        current_iter, metrics["priors_val_loss_total"],
        metrics["priors_val_loss_sem_total"], metrics["priors_val_cos_sim"],
        metrics["priors_val_loss_deg"], metrics["priors_val_loss_struct_total"],
    )

    if getattr(args, "save_logs", False):
        if tb_writer is not None:
            for name, tag in VAL_TENSORBOARD_KEYS.items():
                tb_writer.add_scalar(tag, metrics[name], current_iter)
        with open(args.results_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps({
                name: metrics[name] for name in RESULTS_JSON_KEYS
            }, allow_nan=False) + "\n")

    if getattr(args, "wandb", False):
        wandb.log({
            **{tag: metrics[name] for name, tag in VAL_TENSORBOARD_KEYS.items()},
            "iter": current_iter,
        })
    return metrics
