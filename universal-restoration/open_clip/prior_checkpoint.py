import copy

import torch

from .prior_stage_model import STRUCTURE_DIRECTIONS


MODEL_FIELDS = ("model", "embed_dim", "force_quick_gelu", "force_patch_dropout")
EXPECTED_STRUCTURE = {
    "feature_dim": 256,
    "spatial_size": 16,
    "token_count": 256,
    "relation_dim": 16,
    "dilations": [1, 2],
    "direction_order": [list(offset) for offset in STRUCTURE_DIRECTIONS],
}
STRUCTURE_FIELDS = tuple(EXPECTED_STRUCTURE)


def pack_ldel(encoder, builder, projection=None, *, loss_config, **metadata):
    """Save trained MDEL weights, calibrated statistics, and actual loss settings."""
    if not bool(builder.calibrated):
        raise ValueError("Cannot save MDEL before calibration")
    builder.validate_statistics()
    return {
        "target_config": copy.deepcopy(builder.config),
        "loss_config": copy.deepcopy(loss_config),
        "encoder": encoder.state_dict(),
        "target_statistics": builder.state_dict(),
        "projection": None if projection is None else projection.state_dict(),
        **metadata,
    }


def load_ldel_encoder(payload, encoder):
    encoder.load_state_dict(payload["encoder"], strict=True)


def load_ldel(payload, encoder, builder, projection=None, expected_loss_config=None):
    """Restore MDEL without accepting a different target formulation."""
    if payload["target_config"] != builder.config:
        raise ValueError("MDEL target configuration differs from the current model")
    if expected_loss_config is not None and payload["loss_config"] != expected_loss_config:
        raise ValueError("MDEL loss configuration differs from the current training run")

    load_ldel_encoder(payload, encoder)
    builder.load_state_dict(payload["target_statistics"], strict=True)
    if not bool(builder.calibrated):
        raise ValueError("MDEL checkpoint has no calibrated statistics")
    builder.validate_statistics()

    if projection is not None:
        if payload.get("projection") is None:
            raise ValueError("MDEL checkpoint is missing projection weights")
        projection.load_state_dict(payload["projection"], strict=True)


def get_preprocess(checkpoint):
    """Read the CLIP preprocessing interface saved by Stage I."""
    prior_config = checkpoint.get("prior_config")
    if not isinstance(prior_config, dict):
        raise ValueError("Stage-I checkpoint is missing prior_config")

    preprocessing = prior_config.get("preprocessing")
    required = ("image_mean", "image_std", "image_size", "inference")
    inference_fields = (
        "resize_mode", "resize_size", "crop_size", "interpolation", "convert_to_rgb"
    )
    if (not isinstance(preprocessing, dict)
            or any(field not in preprocessing for field in required)
            or not isinstance(preprocessing["inference"], dict)
            or any(field not in preprocessing["inference"] for field in inference_fields)
            or len(preprocessing["image_mean"]) != 3
            or len(preprocessing["image_std"]) != 3):
        raise ValueError("Invalid Stage-I preprocessing configuration")
    return copy.deepcopy(preprocessing)


def prior_meta(checkpoint, preprocessing=None):
    """Record only the Stage-I interface required by Stage II."""
    if preprocessing is None:
        preprocessing = get_preprocess(checkpoint)
    prior_config = checkpoint["prior_config"]
    structure_config = checkpoint["structure_config"]
    return {
        "model": {name: copy.deepcopy(prior_config[name]) for name in MODEL_FIELDS},
        "structure": {
            name: copy.deepcopy(structure_config[name]) for name in STRUCTURE_FIELDS
        },
        "preprocessing": copy.deepcopy(preprocessing),
    }


def check_prior_meta(expected, loaded):
    """Check the Stage-I interface when resuming a Stage-II checkpoint."""
    fields = ("model", "structure", "preprocessing")
    if (not isinstance(expected, dict) or not isinstance(loaded, dict)
            or any(name not in expected or name not in loaded for name in fields)):
        raise ValueError("Stage-II checkpoint is missing Stage-I interface metadata")
    changed = [name for name in fields if expected[name] != loaded[name]]
    if changed:
        raise ValueError("Stage-I prior interface differs in: " + ", ".join(changed))
    return True


def check_stage2_prior_ckpt(checkpoint):
    """Check the model and preprocessing information needed for Stage-II loading."""
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("state_dict"), dict):
        raise ValueError("Stage-I checkpoint has no model state_dict")

    prior_config = checkpoint.get("prior_config")
    structure_config = checkpoint.get("structure_config")
    ldel_payload = checkpoint.get("LDEL")
    if (not isinstance(prior_config, dict)
            or any(name not in prior_config for name in MODEL_FIELDS)
            or not isinstance(structure_config, dict)
            or any(name not in structure_config for name in STRUCTURE_FIELDS)
            or not isinstance(ldel_payload, dict)
            or not isinstance(ldel_payload.get("encoder"), dict)):
        raise ValueError("Stage-I checkpoint has an incomplete inference interface")

    get_preprocess(checkpoint)
    if (prior_config["model"] != "ViT-B-32"
            or prior_config["embed_dim"] != 512
            or any(structure_config[name] != value
                   for name, value in EXPECTED_STRUCTURE.items())):
        raise ValueError("Stage-I checkpoint interface is incompatible")
    return structure_config


def load_stage1_checkpoint(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    check_stage2_prior_ckpt(checkpoint)
    preprocessing = get_preprocess(checkpoint)
    return checkpoint, preprocessing, prior_meta(checkpoint, preprocessing)


def stage1_state_dict(checkpoint):
    """Remove the DDP prefix from Stage-I parameter names."""
    return {
        key[7:] if key.startswith("module.") else key: value
        for key, value in checkpoint["state_dict"].items()
    }


def load_stage1_component(module, state_dict, prefix):
    prefix = prefix + "."
    component_state = {
        key[len(prefix):]: value
        for key, value in state_dict.items()
        if key.startswith(prefix)
    }
    module.load_state_dict(component_state, strict=True)


def check_prior_ckpt(checkpoint):
    """Check the full Stage-I training checkpoint for the current loss scheme."""
    structure_config = check_stage2_prior_ckpt(checkpoint)
    semantic_config = checkpoint.get("semantic_config")
    ldel_payload = checkpoint["LDEL"]
    loss_config = ldel_payload.get("loss_config")

    semantic_fields = ("lambda_global", "lambda_local", "lambda_relation", "tau_local")
    structure_loss_fields = (
        "w_struct", "lambda_struct_relation", "lambda_struct_contrast",
        "lambda_struct_equiv", "tau_struct_contrast",
    )
    ldel_fields = ("target_config", "loss_config", "encoder", "target_statistics")
    ldel_loss_fields = (
        "lambda_corr", "lambda_grad", "alpha_r", "pearson_eps", "smooth_l1_beta"
    )
    if (not isinstance(semantic_config, dict)
            or any(name not in semantic_config for name in semantic_fields)
            or any(name not in structure_config for name in structure_loss_fields)
            or any(name not in ldel_payload for name in ldel_fields)
            or not isinstance(loss_config, dict)
            or any(name not in loss_config for name in ldel_loss_fields)):
        raise ValueError("Stage-I training checkpoint has incomplete prior metadata")
    return semantic_config, structure_config
