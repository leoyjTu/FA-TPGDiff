
import argparse
import csv
import re
from pathlib import Path
from PIL import Image

IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".ppm", ".bmp", ".tif", ".tiff"}
DEFAULT_ROOT = Path(__file__).resolve().parents[1] / "datasets"
DEGRADATION_TYPES = ["5d"]
MDRS_TYPES = ("blur", "dark", "haze", "noise")

NOISE_TYPES = {"noisy", "noise", "denoise", "denoising", "gaussian_noise"}
HAZE_TYPES = {"hazy", "haze", "dehaze", "dehazing"}
NOISE_SIGMAS = {"denoise_15": 15, "denoise_25": 25, "denoise_50": 50}
NIGHT_SPLITS = {
    "train": ("rain", "snow", "drop"),
    "val": ("rain_scene", "single_drop", "single_flare", "single_haze", "single_rain", "single_snow", "snow_scene"),
}
FIVE_TASK_DIRECTORIES = {
    "rainy": ("rainy", "rain", "derain"),
    "hazy": ("hazy", "haze", "dehaze"),
    "noisy": ("noisy", "noise", "denoise"),
    "blurry": ("blurry", "blur", "deblur"),
    "low": ("low", "lowlight", "low_light", "low-light", "enhance"),
}
ROLE_NAMES = {
    "lq": ("rainy", "rain", "blurry", "blur", "hazy", "haze", "noisy", "noise", "low-light", "low_light", "lowlight", "degraded", "lq", "input"),
    "gt": ("norain", "clean", "sharp", "clear", "gt", "target"),
}

def resolve_degradation_types(split_root, degradation_types, mode=None):
    types = list(degradation_types)
    if not types:
        raise ValueError("Degradation types must not be empty")
    presets = {"5d", "night"}
    aliases = [name.lower() for name in types if name.lower() in presets]
    if not aliases:
        return types, False
    if len(types) != 1:
        raise ValueError("Specify 5d or night as a single preset")
    preset, split_root = aliases[0], Path(split_root)
    if preset == "night":
        if mode not in NIGHT_SPLITS:
            raise ValueError("night requires --splits train, val or test")
        for name in NIGHT_SPLITS[mode]:
            if not (split_root / name).is_dir():
                raise FileNotFoundError(split_root / name)
        return list(NIGHT_SPLITS[mode]), False
    result = []
    for task, candidates in FIVE_TASK_DIRECTORIES.items():
        existing = [name for name in candidates if (split_root / name).is_dir()]
        if not existing:
            raise FileNotFoundError(f"{preset} requires {task!r} in {split_root}; tried: {candidates}")
        if len(existing) > 1:
            raise ValueError(f"Ambiguous {task!r} directories in {split_root}: {existing}")
        result.append(existing[0])
    return result, True

def _get_paths_from_images(root):
    root = Path(root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    images = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTENSIONS)
    if not images:
        raise ValueError(f"No images found in {root}")
    return root, images

def _pair_key(path, root, role, prefix, canonical):
    relative = path.relative_to(root)
    stem = relative.stem
    if prefix is not None:
        if not stem.startswith(prefix):
            raise ValueError(f"Filename {path} does not start with prefix {prefix!r}")
        stem = stem[len(prefix):]
    elif canonical:
        names = "|".join(re.escape(name) for name in ROLE_NAMES[role])
        stem = re.sub(rf"^(?:{names})(?:[-_]+|(?=[0-9]))", "", stem, count=1, flags=re.I)
        stem = re.sub(rf"[-_](?:{names})$", "", stem, count=1, flags=re.I)
    if not stem:
        raise ValueError(f"Empty pairing ID: {path}")
    if canonical and stem.isascii() and stem.isdigit():
        stem = str(int(stem))
    return relative.parent.as_posix(), stem

def _index(files, root, role, prefix, canonical):
    result = {}
    for path in files:
        key = _pair_key(path, root, role, prefix, canonical)
        if key in result:
            raise ValueError(f"Ambiguous {role} image ID {key}: {result[key]} and {path}")
        result[key] = path
    return result

def match_paired_paths(lq_root, gt_root, lq_prefix=None, gt_prefix=None):
    lq_root, lqs = _get_paths_from_images(lq_root)
    gt_root, gts = _get_paths_from_images(gt_root)
    left = _index(lqs, lq_root, "lq", lq_prefix, False)
    right = _index(gts, gt_root, "gt", gt_prefix, False)
    if left.keys() != right.keys():
        left = _index(lqs, lq_root, "lq", lq_prefix, True)
        right = _index(gts, gt_root, "gt", gt_prefix, True)
        if left.keys() != right.keys():
            raise ValueError(f"Unmatched pairs: LQ-only={sorted(left.keys() - right.keys())[:10]}, GT-only={sorted(right.keys() - left.keys())[:10]}")
    return [(left[key], right[key]) for key in sorted(left)]

def match_exact_paths(lq_root, gt_root):
    lq_root, lqs = _get_paths_from_images(lq_root)
    gt_root, gts = _get_paths_from_images(gt_root)
    left = {p.relative_to(lq_root).as_posix(): p for p in lqs}
    right = {p.relative_to(gt_root).as_posix(): p for p in gts}
    if left.keys() != right.keys():
        raise ValueError(f"Unmatched filenames: LQ-only={sorted(left.keys() - right.keys())[:10]}, GT-only={sorted(right.keys() - left.keys())[:10]}")
    return [(left[key], right[key]) for key in sorted(left)]

def _haze_stem(path, prefix):
    stem = path.stem
    if prefix is not None:
        if not stem.startswith(prefix):
            raise ValueError(f"Filename {path} does not start with prefix {prefix!r}")
        stem = stem[len(prefix):]
    if not stem:
        raise ValueError(f"Empty haze image ID: {path}")
    return stem

def _haze_id(stem):
    return str(int(stem)) if stem.isascii() and stem.isdigit() else stem

def match_hazy_paths(lq_root, gt_root, lq_prefix=None, gt_prefix=None):
    _, lq_images = _get_paths_from_images(lq_root)
    _, gt_images = _get_paths_from_images(gt_root)
    gt_by_id = {}
    for gt in gt_images:
        gt_id = _haze_id(_haze_stem(gt, gt_prefix))
        if gt_id in gt_by_id:
            raise ValueError(f"Ambiguous haze GT ID {gt_id!r}: {gt_by_id[gt_id]} and {gt}")
        gt_by_id[gt_id] = gt
    pairs, unmatched = [], []
    for lq in lq_images:
        stem = _haze_stem(lq, lq_prefix)
        gt = gt_by_id.get(_haze_id(stem))
        if gt is None:
            gt = gt_by_id.get(_haze_id(stem.split("_", 1)[0]))
        if gt is None:
            unmatched.append(str(lq))
        else:
            pairs.append((lq, gt))
    if unmatched:
        raise ValueError(f"Missing haze GT for {len(unmatched)} images: {unmatched[:10]}")
    return pairs

def _shared_gt_pairs(lq_dir, clear_dir):
    lq_dir, _ = _get_paths_from_images(lq_dir)
    clear_dir, _ = _get_paths_from_images(clear_dir)
    clear_images = {}
    for path in clear_dir.iterdir():
        if path.is_file() and path.suffix.lower() in IMG_EXTENSIONS:
            if path.stem in clear_images:
                raise ValueError(f"Duplicate clear ID {path.stem!r} in {clear_dir}")
            clear_images[path.stem] = path
    lq_images = sorted(p for p in lq_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTENSIONS)
    if not lq_images:
        raise ValueError(f"No degraded images in {lq_dir}")
    missing = [p.name for p in lq_images if p.stem not in clear_images]
    if missing:
        raise ValueError(f"No matching clear GT in {lq_dir}: {missing[:10]}")
    return [(p, clear_images[p.stem]) for p in lq_images]

def _discover_shared_types(root, clear_name="clear"):
    root = Path(root)
    if not (root / clear_name).is_dir():
        raise FileNotFoundError(root / clear_name)
    names = sorted(p.name for p in root.iterdir() if p.is_dir() and p.name.lower() != clear_name.lower())
    if not names:
        raise ValueError(f"No degradation directories found in {root}")
    return names

def read_pair_manifest(filename, return_labels=False):
    filename = Path(filename).resolve()
    with filename.open(encoding="utf-8-sig", newline="") as handle:
        first_line = handle.readline()
        handle.seek(0)
        reader = csv.DictReader(handle, delimiter="\t" if "\t" in first_line else ",")
        if not {"lq_path", "gt_path"}.issubset(reader.fieldnames or []):
            raise ValueError("Pair manifest requires lq_path and gt_path columns")
        pairs, labels = [], []
        for row in reader:
            if not row["lq_path"] or not row["gt_path"]:
                raise ValueError("Empty path in pair manifest")
            pairs.append(tuple((filename.parent / row[key]).resolve() for key in ("lq_path", "gt_path")))
            labels.append((row.get("deg_label") or "").strip())
    if not pairs:
        raise ValueError("Empty pair manifest")
    keys = {(lq, label) for (lq, _), label in zip(pairs, labels)}
    if len(keys) != len(pairs):
        raise ValueError("Duplicate LQ and degradation label in pair manifest")
    for lq, gt in pairs:
        if not lq.is_file():
            raise FileNotFoundError(lq)
        if not gt.is_file():
            raise FileNotFoundError(gt)
    return (pairs, labels) if return_labels else pairs

def resolve_split_root(dataroot, mode, dataset_subdir=None):
    split_root = Path(dataroot).resolve() / mode
    if dataset_subdir is None:
        return split_root
    dataset_subdir = Path(dataset_subdir)
    if dataset_subdir.is_absolute() or not dataset_subdir.parts or ".." in dataset_subdir.parts:
        raise ValueError("--dataset-subdir must be a relative path within each split")
    return split_root / dataset_subdir

def _noise_gt_images(split_root, deg_type, denoise_task):
    name = deg_type.lower()
    if name in NOISE_SIGMAS:
        candidates = [split_root / "noisy", split_root / denoise_task, split_root / deg_type]
    else:
        candidates = [split_root / deg_type]
        if name != "noisy":
            candidates.append(split_root / "noisy")
    if split_root.name.lower() in NOISE_TYPES:
        candidates.insert(0, split_root)
    for root in candidates:
        gt_dir = root / "GT" if (root / "GT").is_dir() else root
        if not gt_dir.is_dir():
            continue
        images = sorted(p for p in gt_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTENSIONS)
        if images:
            return images
    raise FileNotFoundError(f"No clean denoising GT images found for {deg_type!r} under {split_root}")

def _noise_labels(deg_type, denoise_task="denoise"):
    name = deg_type.lower()
    if name in NOISE_SIGMAS:
        return (name,)
    if name in NOISE_TYPES or name == denoise_task.lower():
        return tuple(NOISE_SIGMAS)
    return ()

def get_paired_paths(split_root, lq_prefix=None, gt_prefix=None, degradation_types=None,
                     shared_gt=None, online_denoise=False, denoise_task="denoise", mode=None):
    split_root = Path(split_root).resolve()
    if degradation_types is None and shared_gt is not None:
        types = _discover_shared_types(split_root, shared_gt)
    else:
        types = list(DEGRADATION_TYPES if degradation_types is None else degradation_types)
    is_night = len(types) == 1 and types[0].lower() == "night"
    if is_night and shared_gt is not None:
        raise ValueError("--shared-gt cannot be combined with night")
    types, use_reside_haze_pairing = resolve_degradation_types(split_root, types, mode=mode)
    if len(types) != len(set(types)):
        raise ValueError("Duplicate degradation types")
    if shared_gt is not None and use_reside_haze_pairing:
        raise ValueError("--shared-gt cannot be combined with the 5d preset")
    gt_paths, lq_paths, labels = [], [], []
    direct = (split_root / "GT").is_dir() and (split_root / "LQ").is_dir()
    if direct and len(types) != 1 and not all(_noise_labels(t, denoise_task) for t in types):
        raise ValueError("Multiple degradation types require individual directories")
    if shared_gt is not None and not (split_root / shared_gt).is_dir():
        raise FileNotFoundError(split_root / shared_gt)
    for deg_type in types:
        if shared_gt is not None:
            if deg_type == shared_gt:
                raise ValueError("The shared GT directory cannot be a degradation type")
            pairs = _shared_gt_pairs(split_root / deg_type, split_root / shared_gt)
            label = f"cdd11/{deg_type}" if split_root.name.lower() == "cdd11" else deg_type
        elif deg_type.lower() == "cdd11":
            cdd_root = split_root / deg_type
            for cdd_type in _discover_shared_types(cdd_root):
                pairs = _shared_gt_pairs(cdd_root / cdd_type, cdd_root / "clear")
                lq_paths.extend(str(lq) for lq, _ in pairs)
                gt_paths.extend(str(gt) for _, gt in pairs)
                labels.extend([f"cdd11/{cdd_type}"] * len(pairs))
            continue
        elif deg_type.lower() == "mdrs":
            mdrs_root = split_root if (split_root / "clean").is_dir() else split_root / "MDRS-Landsat"
            if not (mdrs_root / "clean").is_dir():
                raise FileNotFoundError(f"MDRS-Landsat clean GT directory not found: {mdrs_root / 'clean'}")
            for mdrs_type in MDRS_TYPES:
                pairs = _shared_gt_pairs(mdrs_root / mdrs_type, mdrs_root / "clean")
                lq_paths.extend(str(lq) for lq, _ in pairs)
                gt_paths.extend(str(gt) for _, gt in pairs)
                labels.extend([f"mdrs/{mdrs_type}"] * len(pairs))
                print(f"  {mode}/{mdrs_type}: {len(pairs)} pairs")
            continue
        elif noise_labels := _noise_labels(deg_type, denoise_task):
            clean_images = _noise_gt_images(split_root, deg_type, denoise_task)
            for label in noise_labels:
                lq_paths.extend(str(clean) for clean in clean_images)
                gt_paths.extend(str(clean) for clean in clean_images)
                labels.extend([label] * len(clean_images))
            continue
        else:
            type_root = split_root if direct else split_root / deg_type
            if is_night:
                pairs = match_exact_paths(type_root / "LQ", type_root / "GT")
                label = f"night/{deg_type}"
            elif use_reside_haze_pairing and deg_type.lower() in HAZE_TYPES:
                pairs = match_hazy_paths(type_root / "LQ", type_root / "GT", lq_prefix, gt_prefix)
                label = deg_type
            else:
                pairs = match_paired_paths(type_root / "LQ", type_root / "GT", lq_prefix, gt_prefix)
                label = deg_type
        lq_paths.extend(str(lq) for lq, _ in pairs)
        gt_paths.extend(str(gt) for _, gt in pairs)
        labels.extend([label] * len(pairs))
        if is_night:
            print(f"  {mode}/{deg_type}: {len(pairs)} pairs")
    return gt_paths, lq_paths, labels

def generate_prior_csv(dataroot, mode="train", lq_prefix=None, gt_prefix=None, pairs_csv=None,
                       degradation_types=None, shared_gt=None, online_denoise=False,
                       denoise_task="denoise", dataset_subdir=None):
    dataroot = Path(dataroot).resolve()
    types = list(DEGRADATION_TYPES if degradation_types is None else degradation_types)
    if pairs_csv:
        if any(name.lower() in ("5d", "night") for name in types):
            raise ValueError("Dataset presets require directory discovery, not --pairs-csv")
        pairs, labels = read_pair_manifest(pairs_csv, return_labels=True)
        if len(types) == 1:
            labels = [label or types[0] for label in labels]
        expanded_pairs, expanded_labels = [], []
        for pair, label in zip(pairs, labels):
            for new_label in (_noise_labels(label, denoise_task) or (label,)):
                expanded_pairs.append(pair)
                expanded_labels.append(new_label)
        pairs, labels = expanded_pairs, expanded_labels
        selected = set(types)
        allowed_noise = {label for name in types for label in _noise_labels(name, denoise_task)}
        if any(label not in selected and label not in allowed_noise and not ("cdd11" in selected and label.startswith("cdd11/")) for label in labels):
            raise ValueError("Pair manifest labels must match selected degradation types")
    else:
        split_root = resolve_split_root(dataroot, mode, dataset_subdir)
        if len(types) == 1 and types[0].lower() == "night" and dataset_subdir is None:
            preset_dir = split_root / "night"
            if preset_dir.is_dir():
                split_root = preset_dir
        gt_paths, lq_paths, labels = get_paired_paths(
            split_root, lq_prefix, gt_prefix, degradation_types,
            shared_gt=shared_gt, online_denoise=online_denoise, denoise_task=denoise_task, mode=mode
        )
        pairs = list(zip(map(Path, lq_paths), map(Path, gt_paths)))
    if len({(lq, label) for (lq, _), label in zip(pairs, labels)}) != len(pairs):
        raise ValueError("Duplicate LQ image and degradation label")
    records = []
    for (lq, gt), label in zip(pairs, labels):
        with Image.open(lq) as lq_image, Image.open(gt) as gt_image:
            if lq_image.size != gt_image.size:
                raise ValueError(f"GT/LQ size mismatch: {lq} / {gt}")
        records.append({"lq_path": str(lq.resolve()), "gt_path": str(gt.resolve()), "deg_label": label})
    output = dataroot / f"priors_{mode}.csv"
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("lq_path", "gt_path", "deg_label"), delimiter="\t")
        writer.writeheader()
        writer.writerows(records)
    print(f"{mode}: {len(records)} pairs, {len(set(labels))} degradation types -> {output}")
    return output

def main(argv=None):
    parser = argparse.ArgumentParser(description="Generate paired-image manifests for Stage-I")
    parser.add_argument("--dataroot", type=Path, default=DEFAULT_ROOT)
    parser.add_argument(
        "--degradations", nargs="+",
        help="5d (default), mdrs, night (AllWeatherNight), exposure (CEC), cdd11, "
             "or paired image folders for WeatherBench snow and Dense-Haze. "
             "Use UIEB for zero-shot testing only.",
    )
    parser.add_argument("--splits", nargs="+", choices=("train", "val", "test"), default=("train", "val"))
    parser.add_argument("--dataset-subdir", "--dataset", dest="dataset_subdir", default=None)
    parser.add_argument("--shared-gt", default=None)
    parser.add_argument("--lq-prefix", default=None)
    parser.add_argument("--gt-prefix", default=None)
    parser.add_argument("--pairs-csv", default=None)
    parser.add_argument("--online-denoise", action="store_true")
    parser.add_argument("--denoise-task", default="denoise")
    args = parser.parse_args(argv)
    if args.pairs_csv and len(args.splits) != 1:
        parser.error("--pairs-csv requires exactly one split")
    for split in args.splits:
        generate_prior_csv(args.dataroot, split, args.lq_prefix, args.gt_prefix, args.pairs_csv,
                           args.degradations, shared_gt=args.shared_gt, online_denoise=args.online_denoise,
                           denoise_task=args.denoise_task, dataset_subdir=args.dataset_subdir)

if __name__ == "__main__":
    main()
