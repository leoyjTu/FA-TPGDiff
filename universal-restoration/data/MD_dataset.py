
import random
import sys
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from data import util

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from scripts.generate_data import (
    NIGHT_SPLITS, MDRS_TYPES, HAZE_TYPES, _shared_gt_pairs,
    match_exact_paths, match_hazy_paths, match_paired_paths, resolve_degradation_types,
)


class MDDataset(Dataset):
    IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".ppm"}
    NOISE_TYPES = {"noisy", "noise", "denoise", "denoising", "gaussian_noise"}
    NOISE_SIGMAS = {"denoise_15": 15, "denoise_25": 25, "denoise_50": 50}

    def __init__(self, opt):
        super().__init__()
        if opt.get("color", "RGB") != "RGB":
            raise ValueError("Stage II requires color: RGB")
        self.opt = opt
        self.patch_size = int(opt.get("patch_size", 256))
        self.is_train = opt["phase"] == "train"
        self.noise_seed = int(opt.get("noise_seed", 0))
        self.deg_types, self.pairs_by_type = [], []
        data_root = Path(opt["dataroot"])
        distortions = opt["distortion"]
        if isinstance(distortions, str):
            distortions = [distortions]
        preset = distortions[0].lower() if len(distortions) == 1 else None
        self.is_night = preset == "night"
        self.is_mdrs = preset in ("mdrs", "mdrs-landsat", "mdrs_landsat")
        if self.is_night:
            split = self._night_split(data_root, opt)
            data_root = self._night_root(data_root, split)
            distortion_types, use_reside_haze_pairing = list(NIGHT_SPLITS[split]), False
        elif self.is_mdrs:
            split = self._mdrs_split(data_root, opt)
            data_root = self._mdrs_root(data_root, split)
            distortion_types, use_reside_haze_pairing = list(MDRS_TYPES), False
        else:
            split = None
            distortion_types, use_reside_haze_pairing = resolve_degradation_types(data_root, distortions)
        if len(distortion_types) != len(set(distortion_types)):
            raise ValueError("Duplicate degradation types in distortion")
        direct_pair_root = len(distortion_types) == 1 and (data_root / "LQ").is_dir() and (data_root / "GT").is_dir()
        for deg_type in distortion_types:
            root = data_root / deg_type
            name = deg_type.lower()
            if self.is_night:
                self._add_pairs(f"night/{deg_type}", match_exact_paths(root / "LQ", root / "GT"))
            elif self.is_mdrs:
                self._add_pairs(f"mdrs/{deg_type}", _shared_gt_pairs(data_root / deg_type, data_root / "clean"))
            elif name == "cdd11":
                clear_dir = root / "clear"
                degradation_dirs = sorted((d for d in root.iterdir() if d.is_dir() and d.name.lower() != "clear"), key=lambda d: d.name)
                for directory in degradation_dirs:
                    self._add_pairs(f"{deg_type}/{directory.name}", self._cdd11_pairs(directory, clear_dir))
            elif name in self.NOISE_TYPES or name in self.NOISE_SIGMAS:
                if name in self.NOISE_TYPES:
                    gt_root, noise_types = root, self.NOISE_SIGMAS
                else:
                    gt_root = data_root / "noisy" if (data_root / "noisy").is_dir() else root
                    noise_types = {name: self.NOISE_SIGMAS[name]}
                gt_dir = gt_root / "GT" if (gt_root / "GT").is_dir() else gt_root
                gt_images = sorted(p for p in gt_dir.rglob("*") if p.is_file() and p.suffix.lower() in self.IMAGE_EXTENSIONS)
                for noise_type in noise_types:
                    self._add_pairs(noise_type, [(p, p) for p in gt_images])
            else:
                pairing_function = match_hazy_paths if use_reside_haze_pairing and name in HAZE_TYPES else match_paired_paths
                pair_root = data_root if direct_pair_root else root
                pairs = pairing_function(pair_root / "LQ", pair_root / "GT", opt.get("lq_prefix"), opt.get("gt_prefix"))
                self._add_pairs(deg_type, pairs)
        if not self.deg_types:
            raise ValueError(f"No degradation images found under {data_root}")
        self.data_lens = [len(pairs) for pairs in self.pairs_by_type]
        self.num_samples = sum(self.data_lens)
        self.validation_pairs = None
        if not self.is_train:
            self.validation_pairs = [
                (self.deg_types[type_idx], *self.pairs_by_type[type_idx][sample_idx])
                for sample_idx in range(max(self.data_lens))
                for type_idx in range(len(self.deg_types)) if sample_idx < self.data_lens[type_idx]
            ]

    @staticmethod
    def _night_split(data_root, opt):
        explicit = opt.get("night_split")
        if explicit is None:
            explicit = opt.get("allweather_split")
        if explicit is not None:
            split = str(explicit).lower()
        elif opt["phase"] == "train":
            split = "train"
        else:
            split = next((name for name in reversed([p.lower() for p in Path(data_root).parts]) if name in ("val", "test")), "val")
        if split not in NIGHT_SPLITS:
            raise ValueError(f"Invalid night split: {split}; available: {tuple(NIGHT_SPLITS)}")
        return split

    @staticmethod
    def _night_root(data_root, split):
        data_root = Path(data_root)
        candidates = [data_root, data_root / "night", data_root / split / "night", data_root / split]
        if data_root.name.lower() in ("train", "val", "test") and data_root.name.lower() != split:
            candidates.extend([data_root.parent / split / "night", data_root.parent / split])
        for root in candidates:
            if all((root / name).is_dir() for name in NIGHT_SPLITS[split]):
                return root
        raise FileNotFoundError(f"Cannot find night {split} subfolders; checked: {candidates}")

    @staticmethod
    def _mdrs_split(data_root, opt):
        explicit = opt.get("mdrs_split")
        if explicit is not None:
            split = str(explicit).lower()
        elif opt["phase"] == "train":
            split = "train"
        else:
            split = next((p.lower() for p in reversed(Path(data_root).parts) if p.lower() in ("val", "test")), "val")
        if split not in ("train", "val", "test"):
            raise ValueError(f"Invalid MDRS-Landsat split: {split}; expected train, val or test")
        return split

    @staticmethod
    def _mdrs_root(data_root, split):
        data_root = Path(data_root)
        candidates = [data_root, data_root / "MDRS-Landsat", data_root / split / "MDRS-Landsat"]
        if data_root.name.lower() in ("train", "val", "test"):
            candidates.append(data_root.parent / split / "MDRS-Landsat")
        if data_root.name.lower() == "mdrs-landsat" and data_root.parent.name.lower() in ("train", "val", "test"):
            candidates.append(data_root.parent.parent / split / "MDRS-Landsat")
        for root in candidates:
            if root.parent.name.lower() in ("train", "val", "test") and root.parent.name.lower() != split:
                continue
            if all((root / name).is_dir() for name in ("clean", *MDRS_TYPES)):
                return root
        raise FileNotFoundError(f"Cannot find MDRS-Landsat {split} folders (clean, blur, dark, haze, noise); checked: {candidates}")

    def _add_pairs(self, deg_type, pairs):
        if not pairs:
            raise ValueError(f"No images found for degradation {deg_type!r}")
        self.deg_types.append(deg_type)
        self.pairs_by_type.append([(str(lq), str(gt)) for lq, gt in pairs])

    @classmethod
    def _cdd11_pairs(cls, degraded_dir, clear_dir):
        clear_images = {p.stem: p for p in clear_dir.iterdir() if p.is_file() and p.suffix.lower() in cls.IMAGE_EXTENSIONS}
        degraded_images = sorted(p for p in degraded_dir.iterdir() if p.is_file() and p.suffix.lower() in cls.IMAGE_EXTENSIONS)
        missing = [p.name for p in degraded_images if p.stem not in clear_images]
        if missing:
            raise ValueError(f"CDD-11 images in {degraded_dir} have no matching clear GT: {missing[:5]}")
        return [(lq, clear_images[lq.stem]) for lq in degraded_images]

    @staticmethod
    def _pad_to_size(image, size):
        height, width = image.shape[:2]
        return np.pad(image, ((0, max(0, size - height)), (0, max(0, size - width)), (0, 0)), mode="edge")

    def __getitem__(self, index):
        if self.is_train:
            type_idx = int(index) % len(self.deg_types)
            sample_idx = np.random.randint(self.data_lens[type_idx])
            deg_type = self.deg_types[type_idx]
            lq_path, gt_path = self.pairs_by_type[type_idx][sample_idx]
        else:
            deg_type, lq_path, gt_path = self.validation_pairs[int(index)]
        sigma = self.NOISE_SIGMAS.get(deg_type.lower())
        img_gt = util.read_img(None, gt_path, None)
        img_lq = img_gt.copy() if sigma is not None else util.read_img(None, lq_path, None)
        if img_gt.shape != img_lq.shape:
            raise ValueError(f"GT/LQ dimensions differ: {gt_path} / {lq_path}")
        if self.is_train:
            img_gt = self._pad_to_size(img_gt, self.patch_size)
            img_lq = self._pad_to_size(img_lq, self.patch_size)
            height, width = img_gt.shape[:2]
            top = random.randint(0, height - self.patch_size)
            left = random.randint(0, width - self.patch_size)
            patch = np.s_[top:top + self.patch_size, left:left + self.patch_size, :]
            img_gt, img_lq = img_gt[patch], img_lq[patch]
            img_lq, img_gt = util.augment([img_lq, img_gt], self.opt.get("use_flip", False), self.opt.get("use_rot", False), mode="MD")
        else:
            height, width = img_gt.shape[:2]
            limit = int(self.opt.get("val_max_size", 0 if self.is_night or self.is_mdrs else self.patch_size * 2))
            if limit > 0 and (height > limit or width > limit):
                top, left = max(0, (height - limit) // 2), max(0, (width - limit) // 2)
                patch = np.s_[top:top + min(height, limit), left:left + min(width, limit), :]
                img_gt, img_lq = img_gt[patch], img_lq[patch]
        img_gt = util.channel_convert(img_gt.shape[2], "RGB", [img_gt])[0]
        img_lq = util.channel_convert(img_lq.shape[2], "RGB", [img_lq])[0]
        img_gt, img_lq = img_gt[:, :, ::-1], img_lq[:, :, ::-1]
        if sigma is not None:
            clean = np.rint(np.clip(img_gt, 0.0, 1.0) * 255.0).astype(np.uint8)
            noise = np.random.randn(*clean.shape) if self.is_train else np.random.default_rng(self.noise_seed + int(index)).standard_normal(clean.shape)
            noisy = np.clip(clean.astype(np.float32) + noise * sigma, 0, 255)
            img_lq = noisy.astype(np.uint8).astype(np.float32) / 255.0
        clip_tensor = util.clip_transform(img_lq, preprocessing=self.opt["semantic_preprocessing"])
        gt_tensor = torch.from_numpy(np.ascontiguousarray(img_gt.transpose(2, 0, 1))).float()
        lq_tensor = torch.from_numpy(np.ascontiguousarray(img_lq.transpose(2, 0, 1))).float()
        return {"GT": gt_tensor, "LQ": lq_tensor, "LQ_clip": clip_tensor, "type": deg_type, "GT_path": gt_path}

    def __len__(self):
        return self.num_samples
