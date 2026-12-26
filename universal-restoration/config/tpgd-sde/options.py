import logging
import os
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils import OrderedYaml

Loader, Dumper = OrderedYaml()
CONFIG_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _resolve_config_path(path):
    expanded = Path(os.path.expanduser(path))
    return str(expanded if expanded.is_absolute() else (CONFIG_DIR / expanded).resolve())


def parse(opt_path, is_train=True, overrides=None):
    with open(opt_path, encoding="utf-8") as handle:
        opt = yaml.load(handle, Loader=Loader)
    opt.update({key: value for key, value in (overrides or {}).items() if value is not None})

    gpu_ids = opt.get("gpu_ids") or []
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(gpu) for gpu in gpu_ids)
    opt["is_train"] = is_train

    distortion = opt["distortion"]
    if isinstance(distortion, str):
        distortion = [distortion]
        opt["distortion"] = distortion
    scale = int(opt["degradation"]["scale"]) if distortion == ["sr"] else 1
    if distortion == ["sr"]:
        opt["network_G"]["setting"]["upscale"] = scale

    for dataset_name, dataset in opt["datasets"].items():
        dataset["phase"] = dataset_name.split("_")[0]
        dataset["scale"] = scale
        dataset["distortion"] = distortion
        for key in ("dataroot", "dataroot_GT", "dataroot_LQ"):
            if dataset.get(key):
                dataset[key] = _resolve_config_path(dataset[key])
        dataset["data_type"] = "lmdb" if any(
            str(dataset.get(key, "")).endswith("lmdb")
            for key in ("dataroot_GT", "dataroot_LQ")
        ) else "img"
        if dataset["mode"].endswith("_mc"):
            dataset["data_type"] = "mc"
            dataset["mode"] = dataset["mode"].removesuffix("_mc")

    for key, path in opt["path"].items():
        if isinstance(path, str) and path:
            opt["path"][key] = _resolve_config_path(path)
    opt["path"]["root"] = str(PROJECT_ROOT)

    config_name = CONFIG_DIR.name
    if is_train:
        experiments_root = PROJECT_ROOT / "experiments" / config_name / opt["name"]
        opt["path"].update({
            "experiments_root": str(experiments_root),
            "models": str(experiments_root / "models"),
            "training_state": str(experiments_root / "training_state"),
            "log": str(experiments_root),
            "val_images": str(experiments_root / "val_images"),
        })
        if "debug" in opt["name"]:
            opt["train"]["val_freq"] = 8
            opt["logger"]["print_freq"] = 1
            opt["logger"]["save_checkpoint_freq"] = 8
    else:
        results_root = PROJECT_ROOT / "results" / config_name / opt["name"]
        opt["path"]["results_root"] = str(results_root)
        opt["path"]["log"] = str(results_root)
    return opt


def dict2str(opt, indent_l=1):
    lines = []
    for key, value in opt.items():
        if isinstance(value, dict):
            lines.append("  " * indent_l + f"{key}:[")
            lines.append(dict2str(value, indent_l + 1))
            lines.append("  " * indent_l + "]")
        else:
            lines.append("  " * indent_l + f"{key}: {value}")
    return "\n".join(lines)


class NoneDict(dict):
    def __missing__(self, key):
        return None


def dict_to_nonedict(opt):
    if isinstance(opt, dict):
        return NoneDict({key: dict_to_nonedict(value) for key, value in opt.items()})
    if isinstance(opt, list):
        return [dict_to_nonedict(value) for value in opt]
    return opt


def check_resume(opt, resume_iter):
    if opt["path"].get("pretrain_model_G") is not None:
        logging.getLogger("base").warning(
            "pretrain_model_G will be ignored when resuming training"
        )
    opt["path"]["pretrain_model_G"] = os.path.join(
        opt["path"]["models"], f"{resume_iter}_G.pth"
    )
