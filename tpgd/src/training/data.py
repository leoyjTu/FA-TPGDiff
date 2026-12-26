import math
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Sampler
from torch.utils.data.distributed import DistributedSampler
from torchvision import transforms as T
from torchvision.transforms import functional as TF


def seed_data_worker(worker_id):
    del worker_id
    worker_seed = torch.initial_seed() % (2 ** 32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


class PriorCsvDataset(Dataset):
    def __init__(
        self,
        input_filename,
        transforms,
        lq_key="lq_path",
        gt_key="gt_path",
        deg_key="deg_label",
        sep="\t",
        patch_size=256,
        is_train=False,
        seed=0,
        online_denoise=False,
        denoise_sigmas=(15, 25, 50),
        denoise_task="denoise",
    ):
        frame = pd.read_csv(input_filename, sep=sep)
        missing = [key for key in (lq_key, gt_key, deg_key) if key not in frame]
        if missing:
            raise ValueError(f"Missing Stage-I CSV columns {missing} in {input_filename}")

        root = Path(input_filename).resolve().parent
        self.lq_paths = [str((root / str(path)).resolve()) for path in frame[lq_key]]
        self.gt_paths = [str((root / str(path)).resolve()) for path in frame[gt_key]]
        self.deg_labels_raw = frame[deg_key].tolist()
        self.manifest = tuple(
            (lq, gt, str(label))
            for lq, gt, label in zip(self.lq_paths, self.gt_paths, self.deg_labels_raw)
        )
        self.task_list = tuple(sorted({str(label) for label in self.deg_labels_raw}))
        self.task_to_indices = {
            task: tuple(
                index for index, label in enumerate(self.deg_labels_raw)
                if str(label) == task
            )
            for task in self.task_list
        }

        self.transforms = transforms
        self.patch_size = int(patch_size)
        if self.patch_size < 21:
            raise ValueError("Stage-I MDEL patch size must be at least 21 pixels")
        self.is_train = bool(is_train)
        self.seed = int(seed)
        self.sampler_epoch = 0
        self.online_denoise = bool(online_denoise)
        self.denoise_sigmas = tuple(float(value) for value in denoise_sigmas)
        self.noise_sigmas = {f"denoise_{int(sigma)}": sigma for sigma in self.denoise_sigmas}
        unsupported = {
            str(label) for label in self.deg_labels_raw
            if str(label).lower().startswith("denoise_")
            and str(label).lower() not in self.noise_sigmas
        }
        if unsupported:
            raise ValueError(f"Unsupported denoising labels: {sorted(unsupported)}")
        self.denoise_task = str(denoise_task)
        self.calibration_only = False

        # Reuse CLIP preprocessing without a second crop.
        pipeline = self.transforms.transforms
        crop = next(
            (op for op in pipeline if isinstance(op, (T.RandomResizedCrop, T.CenterCrop))),
            None,
        )
        resize = next((op for op in pipeline if isinstance(op, T.Resize)), None)
        self.clip_normalize = next(op for op in pipeline if isinstance(op, T.Normalize))
        if crop is None:
            raise ValueError("CLIP preprocessing must specify an input crop size")
        clip_size = crop.size
        self.clip_size = (clip_size, clip_size) if isinstance(clip_size, int) else tuple(clip_size)
        self.clip_interpolation = (
            crop.interpolation if isinstance(crop, T.RandomResizedCrop)
            else resize.interpolation
        )

        legacy_noise_names = {
            "noisy", "noise", "denoise", "denoising", "gaussian_noise",
            self.denoise_task.lower(),
        }
        if any(
            str(label).lower() in legacy_noise_names and lq == gt
            for lq, gt, label in self.manifest
        ):
            raise ValueError(
                "Old clean-only noise labels are ambiguous. Regenerate the CSV "
                "with denoise_15, denoise_25 and denoise_50 labels."
            )

    def __len__(self):
        return len(self.lq_paths)

    def set_epoch(self, epoch):
        self.sampler_epoch = int(epoch)

    def _sample_seed(self, idx, occurrence, stream):
        epoch = self.sampler_epoch if self.is_train else 0
        draw = int(occurrence) if self.is_train else int(idx)
        payload = f"{self.seed}:{epoch}:{int(idx)}:{draw}:{stream}"
        return random.Random(payload).randrange(2 ** 31 - 1)

    def _online_noisy_lq(self, gt_patch, sigma, idx, occurrence):
        rng = np.random.default_rng(
            self._sample_seed(idx, occurrence, "online-gaussian-denoise")
        )
        noise = rng.standard_normal(gt_patch.shape)
        noisy = np.clip(gt_patch.astype(np.float32) + noise * sigma, 0, 255)
        return noisy.astype(np.uint8)

    @staticmethod
    def _load_image(path):
        with Image.open(path) as image:
            return image.convert("RGB")

    def _shared_patch(self, lq_img, gt_img, idx, occurrence):
        """Apply an identical crop/flip/rotation to both images and the valid mask."""
        if lq_img.size != gt_img.size:
            raise ValueError("Stage-I requires spatially registered GT/LQ images")
        lq, gt = np.asarray(lq_img, dtype=np.uint8), np.asarray(gt_img, dtype=np.uint8)
        height, width = lq.shape[:2]
        valid = np.ones((height, width, 1), dtype=np.float32)
        pad_height, pad_width = max(0, self.patch_size - height), max(0, self.patch_size - width)
        pad = ((0, pad_height), (0, pad_width), (0, 0))
        if pad_height or pad_width:
            lq, gt = np.pad(lq, pad, mode="edge"), np.pad(gt, pad, mode="edge")
            valid = np.pad(valid, ((0, pad_height), (0, pad_width), (0, 0)), mode="constant")
        height, width = lq.shape[:2]
        rng = random.Random(self._sample_seed(idx, occurrence, "shared-patch"))
        if self.is_train:
            top, left = rng.randint(0, height - self.patch_size), rng.randint(0, width - self.patch_size)
        else:
            top, left = (height - self.patch_size) // 2, (width - self.patch_size) // 2
        patch = (slice(top, top + self.patch_size), slice(left, left + self.patch_size))
        arrays = [array[patch] for array in (lq, gt, valid)]
        if self.is_train:
            if rng.random() < 0.5:
                arrays = [array[:, ::-1] for array in arrays]
            turns = rng.randrange(4)
            arrays = [np.rot90(array, turns, axes=(0, 1)) for array in arrays]
        lq, gt, valid = (np.ascontiguousarray(array) for array in arrays)
        max_value = 255.0
        raw = {
            "LQ": torch.from_numpy(lq.transpose(2, 0, 1).copy()).float().div_(max_value),
            "GT": torch.from_numpy(gt.transpose(2, 0, 1).copy()).float().div_(max_value),
            "source_valid": torch.from_numpy(valid.transpose(2, 0, 1).copy()),
        }
        return lq, gt, raw

    def _clip_tensor(self, rgb_patch):
        image = Image.fromarray(rgb_patch, mode="RGB")
        image = TF.resize(image, self.clip_size, interpolation=self.clip_interpolation, antialias=True)
        return self.clip_normalize(TF.to_tensor(image))

    def __getitem__(self, index):
        occurrence = int(index[1]) if isinstance(index, (tuple, list)) else int(index)
        idx = int(index[0]) if isinstance(index, (tuple, list)) else int(index)
        label = str(self.deg_labels_raw[idx]).lower()
        sigma = self.noise_sigmas.get(label)
        gt_img = self._load_image(self.gt_paths[idx])
        lq_img = gt_img if sigma is not None else self._load_image(self.lq_paths[idx])
        lq_patch, gt_patch, raw = self._shared_patch(lq_img, gt_img, idx, occurrence)
        if sigma is not None:
            lq_patch = self._online_noisy_lq(gt_patch, sigma, idx, occurrence)
            raw["LQ"] = torch.from_numpy(
                np.ascontiguousarray(lq_patch.transpose(2, 0, 1))
            ).float().div_(255.0)
        if self.calibration_only:
            return raw
        return {
            "gt": self._clip_tensor(gt_patch),
            "lq": self._clip_tensor(lq_patch),
            **raw,
        }


class BalancedSampler(Sampler):
    def __init__(self, dataset, num_replicas=None, rank=None,
                 shuffle=True, seed=0, drop_last=False):
        if num_replicas is None:
            num_replicas = (
                torch.distributed.get_world_size()
                if torch.distributed.is_initialized() else 1
            )
        if rank is None:
            rank = (
                torch.distributed.get_rank()
                if torch.distributed.is_initialized() else 0
            )
        self.dataset = dataset
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        if self.drop_last and len(dataset) % self.num_replicas:
            self.num_samples = math.ceil(
                (len(dataset) - self.num_replicas) / self.num_replicas
            )
        else:
            self.num_samples = math.ceil(len(dataset) / self.num_replicas)
        self.total_size = self.num_samples * self.num_replicas
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def global_sequence(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        tasks = list(self.dataset.task_list)
        pools = {task: list(self.dataset.task_to_indices[task]) for task in tasks}
        cursors = {task: 0 for task in tasks}

        def refill(task):
            values = pools[task]
            if self.shuffle:
                order = torch.randperm(len(values), generator=generator).tolist()
                pools[task] = [values[index] for index in order]
            cursors[task] = 0

        for task in tasks:
            refill(task)

        task_sequence = []
        while len(task_sequence) < self.total_size:
            if self.shuffle:
                order = torch.randperm(len(tasks), generator=generator).tolist()
                task_sequence.extend(tasks[index] for index in order)
            else:
                task_sequence.extend(tasks)

        sequence = []
        for occurrence, task in enumerate(task_sequence[:self.total_size]):
            if cursors[task] >= len(pools[task]):
                refill(task)
            sample_index = pools[task][cursors[task]]
            cursors[task] += 1
            sequence.append((sample_index, occurrence))
        return sequence

    def __iter__(self):
        sequence = self.global_sequence()
        return iter(sequence[self.rank:self.total_size:self.num_replicas])

    def __len__(self):
        return self.num_samples


@dataclass
class DataInfo:
    dataloader: DataLoader
    sampler: Sampler = None
    loader_generator: torch.Generator = None
    loader_seed: int = 0

    def set_epoch(self, epoch):
        dataset = self.dataloader.dataset
        if hasattr(dataset, "set_epoch"):
            dataset.set_epoch(epoch)
        if hasattr(self.sampler, "set_epoch"):
            self.sampler.set_epoch(epoch)
        if self.loader_generator is not None:
            self.loader_generator.manual_seed(self.loader_seed + int(epoch))


def get_prior_csv_dataset(args, preprocess_fn, is_train, epoch=0):
    input_filename = args.train_data if is_train else args.val_data
    dataset = PriorCsvDataset(
        input_filename=input_filename,
        transforms=preprocess_fn,
        sep=args.csv_separator,
        patch_size=args.ldel_patch_size,
        is_train=is_train,
        seed=args.seed,
        online_denoise=args.online_denoise,
        denoise_sigmas=args.denoise_sigmas,
        denoise_task=args.denoise_task,
    )

    if is_train:
        sampler_cls = BalancedSampler if args.sampling_mode == "balanced" else DistributedSampler
        sampler = sampler_cls(
            dataset,
            num_replicas=args.world_size if args.distributed else 1,
            rank=args.rank if args.distributed else 0,
            shuffle=True,
            seed=args.seed,
        )
    else:
        sampler = None

    loader_seed = int(args.seed) + (0 if is_train else 10_000_000)
    loader_generator = torch.Generator().manual_seed(loader_seed + int(epoch))
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        sampler=sampler,
        drop_last=is_train,
        worker_init_fn=seed_data_worker,
        generator=loader_generator,
    )
    dataloader.num_samples = len(dataset)
    dataloader.num_batches = len(dataloader)
    return DataInfo(
        dataloader, sampler, loader_generator=loader_generator,
        loader_seed=loader_seed,
    )


def get_data(args, preprocess_fns, epoch=0):
    preprocess_train, preprocess_val = preprocess_fns
    data = {}
    if args.train_data:
        data["train"] = get_prior_csv_dataset(
            args, preprocess_train, is_train=True, epoch=epoch
        )
    if args.val_data:
        data["val"] = get_prior_csv_dataset(
            args, preprocess_val, is_train=False
        )
    return data
