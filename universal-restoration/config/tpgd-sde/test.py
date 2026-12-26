import argparse
import copy
import json
import logging
import re
import sys
import random
from contextlib import contextmanager
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
import torch
import options as option
import utils as util
from data import create_dataloader, create_dataset
from models import create_model

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from open_clip.prior_checkpoint import load_stage1_checkpoint


def degradation_metrics_path(output_dir, degradation):
    parts = []
    for raw_part in str(degradation).replace("\\", "/").split("/"):
        part = re.sub(r'[<>:"|?*\x00-\x1f]', "_", raw_part).strip(" .")
        parts.append(part if part not in {"", ".", ".."} else "_")
    return output_dir / "metrics_by_degradation" / Path(*parts[:-1], f"{parts[-1]}.json")


REFERENCE = ("psnr", "ssim", "lpips")
PERCEPTUAL = ("musiq", "maniqa")
IQA_MODELS = {"musiq": "musiq", "maniqa": "maniqa"}
METRIC_PRESETS = {
    "5d": PERCEPTUAL,
    "night": ("psnr", "ssim"),
    "exposure": REFERENCE,
    "mdrs": ("lpips",),
    "uieb": ("psnr", "ssim"),
    "snow": REFERENCE,
    "dense-haze": REFERENCE,
}
CDD_COMPOSITE = (
    "haze_rain", "haze_snow", "low_haze", "low_rain", "low_snow",
    "low_haze_rain", "low_haze_snow",
)


def cdd_condition(label):
    name = label.split("/")[-1].lower()
    aliases = {"l": "low", "lowlight": "low", "h": "haze", "r": "rain", "s": "snow"}
    name = re.sub(r"low[-_ ]light", "low", name)
    parts = re.split(r"[+_ -]+", name)
    if re.fullmatch(r"l?h?[rs]|lh", name):
        parts = list(name)
    return "_".join(aliases.get(part, part) for part in parts)


def evaluation_plan(dataset):
    distortion = dataset.opt["distortion"]
    if isinstance(distortion, str):
        distortion = [distortion]
    preset = distortion[0].lower() if len(distortion) == 1 else "custom"
    groups = list(dataset.deg_types)
    if preset == "5d":
        groups = [name for name in groups if name.lower() not in ("denoise_15", "denoise_50")]
        if len(groups) != 5 or "denoise_25" not in groups:
            raise ValueError(f"Expected five tasks including denoise_25, got {groups}")
    elif preset == "cdd11":
        labels = {cdd_condition(group): group for group in groups}
        if len(labels) != len(groups):
            raise ValueError(f"Duplicate CDD-11 conditions: {groups}")
        if not set(CDD_COMPOSITE).issubset(labels):
            raise ValueError(f"Expected seven CDD-11 composite conditions, got {groups}")
        return PERCEPTUAL, [labels[key] for key in CDD_COMPOSITE]
    elif preset in ("mdrs-landsat", "mdrs_landsat"):
        preset = "mdrs"
    return METRIC_PRESETS.get(preset, REFERENCE), groups


@contextmanager
def metric_rng(device):
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def load_metrics(keys, device, legacy_lpips=True):
    models = {}
    use_lpips = "lpips" in keys
    if use_lpips or legacy_lpips:
        import lpips
        if use_lpips:
            models["lpips"] = lpips.LPIPS(net="alex").to(device).eval()
        else:
            lpips.LPIPS(net="alex", pretrained=False, pnet_rand=True, verbose=False)
    with metric_rng(device):
        for key in keys:
            if key in IQA_MODELS:
                import pyiqa
                options = {"train_dataset": "pipal", "scale": 0.13} if key == "maniqa" else {}
                models[key] = pyiqa.create_metric(IQA_MODELS[key], device=device, **options).eval()
    return models


def rgb_batch(image, device):
    rgb = np.ascontiguousarray(image[:, :, ::-1])
    return torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device, torch.float32) / 255.0


def format_metrics(scores, keys):
    return " | ".join(f"{key.upper()} {scores[key]:.4f}" for key in keys)


def crop_image(image, border):
    if border <= 0:
        return image
    if image.shape[0] <= 2 * border or image.shape[1] <= 2 * border:
        raise ValueError(f"crop_border={border} is too large for image shape {image.shape}")
    return image[border:-border, border:-border]


def as_lpips_batch(tensor):
    if tensor.ndim == 3:
        tensor = tensor.unsqueeze(0)
    if tensor.ndim != 4 or tensor.shape[0] != 1:
        raise ValueError(f"LPIPS expects one image [1,C,H,W], got {tuple(tensor.shape)}")
    if tensor.shape[1] == 1:
        tensor = tensor.repeat(1, 3, 1, 1)
    if tensor.shape[1] != 3:
        raise ValueError(f"LPIPS expects one or three channels, got {tuple(tensor.shape)}")
    return tensor


def evaluate_dataset(model, sde, loader, opt, metrics, logger):
    dataset_name = loader.dataset.opt["name"]
    output_dir = Path(opt["path"]["results_root"]) / dataset_name
    output_dir.mkdir(parents=True, exist_ok=True)
    crop_border = int(opt.get("crop_border") or 0)
    suffix = opt.get("suffix") or ""
    sampling_mode = opt["sde"]["sampling_mode"]
    device = model.device
    keys, groups = evaluation_plan(loader.dataset)
    rows = []
    by_group = defaultdict(list)
    saved_paths = set()

    for index, sample in enumerate(loader):
        lq, gt = sample["LQ"], sample["GT"]
        deg_type = str(sample["type"][0])
        gt_path = Path(sample["GT_path"][0]).resolve()
        data_root = Path(loader.dataset.opt["dataroot"]).resolve()
        for gt_root in (data_root / "GT", data_root / deg_type / "GT"):
            try:
                image_relative_path = gt_path.relative_to(gt_root.resolve())
                break
            except ValueError:
                continue
        else:
            image_relative_path = Path(gt_path.name)
        image_name = image_relative_path.with_suffix("").as_posix()

        with torch.no_grad():
            state = sde.noise_state(lq)
            model.feed_data(state, lq, sample["LQ_clip"], gt)
            model.test(sde, mode=sampling_mode, save_states=False)

        visuals = model.get_current_visuals()
        output_tensor = visuals["Output"]
        image_dir = output_dir / deg_type / image_relative_path.parent
        image_dir.mkdir(parents=True, exist_ok=True)
        save_path = image_dir / f"{image_relative_path.stem}{suffix}.png"

        if save_path in saved_paths:
            save_path = save_path.with_name(f"{image_relative_path.stem}_{index}{suffix}.png")
            image_name = save_path.relative_to(output_dir / deg_type).with_suffix("").as_posix()
            if save_path in saved_paths:
                raise ValueError(f"Duplicate restoration path: {save_path}")
        saved_paths.add(save_path)

        output = util.tensor2img(output_tensor)
        target = util.tensor2img(visuals["GT"])
        if output.shape != target.shape:
            raise ValueError(f"Prediction/GT shape mismatch for {deg_type}/{image_name}")
        util.save_img(output, str(save_path))

        if deg_type not in groups:
            continue

        scores = {}
        if "psnr" in keys:
            pred_region = crop_image(output, crop_border)
            gt_region = crop_image(target, crop_border)
            scores["psnr"] = float(util.calculate_psnr(pred_region, gt_region))
            scores["ssim"] = float(util.calculate_ssim(pred_region, gt_region))
        with torch.no_grad(), metric_rng(device):
            if "lpips" in keys:
                prediction = as_lpips_batch(output_tensor).to(device).clamp(0, 1)
                reference = as_lpips_batch(gt).to(device).clamp(0, 1)
                scores["lpips"] = float(metrics["lpips"](reference * 2 - 1, prediction * 2 - 1).item())
            if "musiq" in keys:
                rgb = rgb_batch(output, device)
                for key in keys:
                    scores[key] = float(metrics[key](rgb).item())
        for key in keys:
            if not np.isfinite(scores[key]) and not (key == "psnr" and scores[key] == np.inf):
                raise ValueError(f"Invalid {key} for {deg_type}/{image_name}")
        row = {"image": image_name, "degradation": deg_type, **scores}
        rows.append(row)
        by_group[deg_type].append(row)
        logger.info("[%d] %s/%s | %s", index + 1, deg_type, image_name, format_metrics(scores, keys))

    missing = [group for group in groups if not by_group[group]]
    if not rows or missing:
        raise ValueError(f"No evaluated samples for {missing or dataset_name}")
    metadata = {
        "checkpoint": opt["path"]["pretrain_model_G"],
        "prior_checkpoint": opt["path"]["prior"],
        "sampling_mode": sampling_mode,
        "crop_border": crop_border,
        "metric_models": {key: IQA_MODELS.get(key, "alex") for key in keys if key in metrics},
        "dataset": dataset_name,
        "distortion": loader.dataset.opt["distortion"],
    }
    summary = {}
    for group in groups:
        images = by_group[group]
        scores = {key: mean(row[key] for row in images) for key in keys}
        path = degradation_metrics_path(output_dir, group)
        path.parent.mkdir(parents=True, exist_ok=True)
        values = {"num_images": len(images), **scores}
        with path.open("w", encoding="utf-8") as file:
            json.dump({**metadata, "degradation": group, **values, "images": images},
                      file, ensure_ascii=False, indent=2)
        summary[group] = {**values, "metrics_file": path.relative_to(output_dir).as_posix()}
        logger.info("[%s] %d images | %s", group, len(images), format_metrics(scores, keys))

    averages = {key: mean(values[key] for values in summary.values()) for key in keys}
    report = {**metadata, "num_images": len(rows), "num_restored": len(loader.dataset),
              "aggregation": "mean_of_degradation_means", **averages,
              "by_degradation": summary, "images": rows}
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)
    logger.info("[Average] %d groups | %s", len(groups), format_metrics(averages, keys))
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-opt", required=True, help="Path to Stage-II test YAML")
    parser.add_argument("--name")
    parser.add_argument("--checkpoint", help="Override path.pretrain_model_G")
    args = parser.parse_args()

    opt = option.parse(args.opt, is_train=False, overrides={"name": args.name})
    if args.checkpoint:
        opt["path"]["pretrain_model_G"] = str(Path(args.checkpoint).expanduser().resolve())
    opt = option.dict_to_nonedict(opt)
    opt["dist"] = False

    prior_path = opt["path"]["prior"]
    checkpoint, preprocessing, opt["prior_meta"] = load_stage1_checkpoint(prior_path)
    for dataset_opt in opt["datasets"].values():
        dataset_opt["semantic_preprocessing"] = copy.deepcopy(preprocessing)

    util.mkdirs([opt["path"]["results_root"], opt["path"]["log"]])
    util.set_random_seed(int(opt.get("manual_seed") or 0))
    util.setup_logger("base", opt["path"]["log"], "test_" + opt["name"], level=logging.INFO, screen=True, tofile=True)
    logger = logging.getLogger("base")
    logger.info(option.dict2str(opt))

    loaders = [create_dataloader(create_dataset(dataset_opt), dataset_opt) for dataset_opt in opt["datasets"].values()]
    model = create_model(opt, checkpoint)
    sde = util.IRSDE(max_sigma=opt["sde"]["max_sigma"], T=opt["sde"]["T"], schedule=opt["sde"]["schedule"],
                     eps=opt["sde"]["eps"], device=model.device)
    sde.set_model(model.model)

    keys = tuple(dict.fromkeys(
        key for loader in loaders for key in evaluation_plan(loader.dataset)[0]
    ))
    metrics = load_metrics(keys, model.device, opt.get("compute_lpips", True))
    for loader in loaders:
        evaluate_dataset(model, sde, loader, opt, metrics, logger)


if __name__ == "__main__":
    main()

