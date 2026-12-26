import numpy as np


def _validate_group_base_lrs(optimizer, base_lrs):
    base_lrs = tuple(float(value) for value in base_lrs)
    if len(base_lrs) != len(optimizer.param_groups):
        raise ValueError(
            "base_lrs must provide exactly one value per optimizer parameter group")
    if any(value <= 0.0 for value in base_lrs):
        raise ValueError("All optimizer-group base learning rates must be positive")
    return base_lrs


def _assign_group_learning_rates(optimizer, base_lrs, scale):
    learning_rates = []
    for param_group, base_lr in zip(optimizer.param_groups, base_lrs):
        learning_rate = float(base_lr) * float(scale)
        param_group["lr"] = learning_rate
        learning_rates.append(learning_rate)
    return tuple(learning_rates)


def const_lr_groups(optimizer, base_lrs, warmup_length, steps):
    """Warm up heterogeneous optimizer groups with one shared LR multiplier."""
    del steps
    base_lrs = _validate_group_base_lrs(optimizer, base_lrs)

    def _lr_adjuster(step):
        scale = (step + 1) / warmup_length if step < warmup_length else 1.0
        return _assign_group_learning_rates(optimizer, base_lrs, scale)

    return _lr_adjuster


def cosine_lr_groups(optimizer, base_lrs, warmup_length, steps):
    """Apply one warmup/cosine multiplier while preserving group LR ratios."""
    base_lrs = _validate_group_base_lrs(optimizer, base_lrs)

    def _lr_adjuster(step):
        if step < warmup_length:
            scale = (step + 1) / warmup_length
        else:
            elapsed = step - warmup_length
            decay_steps = steps - warmup_length
            scale = 0.5 * (1 + np.cos(np.pi * elapsed / decay_steps))
        return _assign_group_learning_rates(optimizer, base_lrs, scale)

    return _lr_adjuster
