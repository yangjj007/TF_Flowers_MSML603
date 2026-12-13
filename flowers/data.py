"""Read TF Flowers, identify duplicates, and freeze the shared data splits."""
from collections import Counter, defaultdict
from hashlib import sha256 as digest
import tarfile
from time import perf_counter

import numpy as np
from PIL import Image, ImageOps
from scipy.fft import dctn
from sklearn.model_selection import StratifiedGroupKFold

from .common import CLASSES, DATASET_URL, FOLDS, LABELS, SEED, environment, read_rows, sha256, write_json, write_rows

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MANIFEST = ("sample_id", "path", "label", "label_id", "group", "split", "fold", "sha256")


def extract(archive, destination):
    destination.mkdir(parents=True, exist_ok=True)
    if (destination / "flower_photos").exists():
        raise FileExistsError("Destination already contains flower_photos")
    with tarfile.open(archive, mode="r:gz") as handle:
        handle.extractall(destination, filter="data")


def load_rgb(path):
    with Image.open(path) as source:
        return ImageOps.exif_transpose(source).convert("RGB")


def perceptual_hash(rgb):
    gray = rgb.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
    low = dctn(np.asarray(gray, dtype=np.float32), norm="ortho")[:8, :8].ravel()[1:]
    return int.from_bytes(np.packbits(low > np.median(low)).tobytes(), "big")


def group_near_duplicates(rows, max_distance):
    parents = list(range(len(rows)))

    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    candidates = []
    for left, row in enumerate(rows):
        left_hash = row["phash"]
        for right in range(left + 1, len(rows)):
            distance = (left_hash ^ rows[right]["phash"]).bit_count()
            if distance <= max_distance:
                first, second = root(left), root(right)
                parents[max(first, second)] = min(first, second)
                candidates.append({
                    "left": row["path"],
                    "right": rows[right]["path"],
                    "distance": distance,
                    "same_label": int(row["label"] == rows[right]["label"]),
                })
    for index, row in enumerate(rows):
        row["group"] = f"g{root(index):05d}"
    return candidates


def generate_split(labels, groups):
    placeholder = np.zeros(len(labels), dtype=np.uint8)
    outer = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    # Choose the holdout nearest to 20% in size and per-class counts using labels only.
    counts = np.bincount(labels, minlength=len(CLASSES))
    candidates = []
    for dev, test in outer.split(placeholder, labels, groups):
        if np.unique(labels[test]).size != len(CLASSES):
            continue
        class_error = np.abs(np.bincount(labels[test], minlength=len(CLASSES)) / counts - 0.2).mean()
        candidates.append((abs(len(test) / len(labels) - 0.2) + class_error, dev, test))
    if not candidates:
        raise ValueError("No group-separated holdout covers all five classes")
    _, dev, test = min(candidates, key=lambda item: item[0])
    inner = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED + 1)
    folds = np.full(len(labels), -1)
    for fold, (train, valid) in enumerate(inner.split(placeholder[dev], labels[dev], groups[dev])):
        if len(np.unique(labels[dev[train]])) != len(CLASSES) or len(np.unique(labels[dev[valid]])) != len(CLASSES):
            raise ValueError(f"Fold {fold + 1} does not cover all classes")
        folds[dev[valid]] = fold + 1
    group_folds = defaultdict(set)
    for group, fold in zip(groups, folds, strict=True):
        group_folds[group].add(fold)
    if np.any(folds[dev] < 1) or np.any(folds[test] != -1) or any(len(values) != 1 for values in group_folds.values()):
        raise RuntimeError("Invalid shared split")
    return folds


def prepare(data_root, run, archive=None, near_distance=6):
    if not 0 <= near_distance <= 12:
        raise ValueError("Near-duplicate distance must be between 0 and 12")
    start = perf_counter()
    for label in CLASSES:
        if not (data_root / label).is_dir():
            raise FileNotFoundError(f"Missing class directory: {label}")

    raw = Counter()
    files_by_hash = defaultdict(list)
    excluded = []
    for path in sorted(data_root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        relative = path.relative_to(data_root)
        label = relative.parts[0] if len(relative.parts) > 1 else ""
        raw[label or "unlabeled"] += 1
        if label not in CLASSES:
            excluded.append({"path": relative.as_posix(), "reason": "unknown_label", "duplicate_of": ""})
            continue
        try:
            rgb = load_rgb(path)
            image_hash = sha256(path)
            # Identical decoded pixel arrays also count as exact copies.
            pixel_digest = digest(f"{rgb.width}x{rgb.height}:".encode())
            pixel_digest.update(rgb.tobytes())
            pixel_hash = pixel_digest.hexdigest()
            row = {
                "path": relative.as_posix(), "label": label, "label_id": CLASSES.index(label),
                "sha256": image_hash, "phash": perceptual_hash(rgb),
            }
        except (OSError, ValueError, Image.DecompressionBombError):
            excluded.append({"path": relative.as_posix(), "reason": "unreadable", "duplicate_of": ""})
            continue
        files_by_hash[pixel_hash].append(row)

    rows = []
    for copies in files_by_hash.values():
        label_conflict = len({copy["label"] for copy in copies}) > 1
        for index, copy in enumerate(copies):
            if label_conflict or index:
                excluded.append({
                    "path": copy["path"],
                    "reason": "exact_label_conflict" if label_conflict else "exact_duplicate",
                    "duplicate_of": "" if label_conflict else copies[0]["path"],
                })
            else:
                rows.append(copy)

    rows.sort(key=lambda row: row["path"])
    groups = group_near_duplicates(rows, near_distance)
    labels = np.array([row["label_id"] for row in rows], dtype=int)
    if any(np.sum(labels == label) < FOLDS + 2 for label in LABELS):
        raise ValueError("Too few cleaned images for five folds and a holdout")
    folds = generate_split(labels, np.array([row["group"] for row in rows]))

    for index, (row, fold) in enumerate(zip(rows, folds, strict=True)):
        row.pop("phash")
        row.update(sample_id=f"f{index:05d}", split="test" if fold < 0 else "development", fold=int(fold))

    run.mkdir(parents=True, exist_ok=False)
    write_rows(run / "manifest.csv", MANIFEST, rows)
    write_rows(run / "excluded.csv", ("path", "reason", "duplicate_of"), excluded)
    write_rows(run / "near_duplicates.csv", ("left", "right", "distance", "same_label"), groups)
    write_json(run / "dataset.json", {
        "source": DATASET_URL,
        "archive_sha256": sha256(archive) if archive else None,
        "manifest_sha256": sha256(run / "manifest.csv"),
        "raw_counts": dict(raw),
        "clean_counts": dict(Counter(row["label"] for row in rows)),
        "exclusions": dict(Counter(row["reason"] for row in excluded)),
        "near_distance": near_distance,
        "near_pair_count": len(groups),
        "near_group_count": sum(count > 1 for count in Counter(row["group"] for row in rows).values()),
        "split_counts": {split: dict(Counter(row["label"] for row in rows if row["split"] == split))
                         for split in ("development", "test")},
        "fold_counts": {str(fold): dict(Counter(row["label"] for row in rows if row["fold"] == fold))
                        for fold in range(1, FOLDS + 1)},
        "seed": SEED,
        "folds": FOLDS,
        "wall_seconds": perf_counter() - start,
        "environment": environment(),
    })


def partition(run, split):
    rows = [row for row in read_rows(run / "manifest.csv") if row["split"] == split]
    return rows, np.array([int(row["label_id"]) for row in rows]), np.array([int(row["fold"]) for row in rows])
