import logging

import torch
from torch.utils.data import DataLoader


def create_dataloader(dataset, dataset_opt, opt=None, sampler=None):
    phase = dataset_opt["phase"]
    if phase != "train":
        return DataLoader(
            dataset, batch_size=1, shuffle=False,
            num_workers=0, pin_memory=phase == "val",
        )

    if opt["dist"]:
        world_size = torch.distributed.get_world_size()
        global_batch = int(dataset_opt["batch_size"])
        if global_batch % world_size != 0:
            raise ValueError("Global batch_size must be divisible by world_size")
        batch_size = global_batch // world_size
        num_workers = int(dataset_opt["n_workers"])
        shuffle = False
    else:
        batch_size = int(dataset_opt["batch_size"])
        num_workers = int(dataset_opt["n_workers"]) * max(1, len(opt["gpu_ids"] or []))
        shuffle = bool(dataset_opt.get("use_shuffle", True)) and sampler is None

    return DataLoader(
        dataset, batch_size=batch_size,
        shuffle=shuffle, sampler=sampler,
        num_workers=num_workers, drop_last=True, pin_memory=True,
    )


def create_dataset(dataset_opt):
    mode = dataset_opt["mode"]
    dataset_classes = {
        "LQ": ("data.LQ_dataset", "LQDataset"),
        "LQGT": ("data.LQGT_dataset", "LQGTDataset"),
        "GT": ("data.GT_dataset", "GTDataset"),
        "MDGT": ("data.MDGT_dataset", "MDGTDataset"),
        "MD": ("data.MD_dataset", "MDDataset"),
    }
    if mode not in dataset_classes:
        raise ValueError(f"Dataset mode {mode!r} is not recognized")

    from importlib import import_module
    module_name, class_name = dataset_classes[mode]
    dataset = getattr(import_module(module_name), class_name)(dataset_opt)
    logging.getLogger("base").info(
        "Dataset [%s - %s] is created.",
        dataset.__class__.__name__, dataset_opt["name"],
    )
    return dataset
