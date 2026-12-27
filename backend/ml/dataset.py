import warnings
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = False
Image.MAX_IMAGE_PIXELS = None
warnings.filterwarnings("ignore", category=Image.DecompressionBombWarning)

import csv
import os
import torch
from collections import Counter
from torch.utils.data import Dataset, DataLoader, Subset, WeightedRandomSampler, random_split
from torchvision import datasets, transforms
import torchvision.utils as vutils
import matplotlib.pyplot as plt

DEFAULT_MANIFEST_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "data", "split_manifest_v1.csv"
)

try:
    from preprocessing import IMAGENET_MEAN, IMAGENET_STD, get_eval_transform
    from augmentations import get_robust_train_transform
except ImportError:
    from backend.ml.preprocessing import IMAGENET_MEAN, IMAGENET_STD, get_eval_transform
    from backend.ml.augmentations import get_robust_train_transform


class TransformedSubset(Dataset):
    """
    Wrapper around a torch.utils.data.Subset or Dataset to apply
    specific torchvision transforms dynamically upon item retrieval.
    """
    def __init__(self, subset, transform=None):
        self.subset = subset
        self.transform = transform

    def __getitem__(self, index):
        x, y = self.subset[index]
        if self.transform is not None:
            x = self.transform(x)
        return x, y

    def __len__(self):
        return len(self.subset)


def get_transforms(model_id: str = "efficientnet", use_robust_aug: bool = False):
    """
    Returns training and validation/test transformation pipelines.
    Evaluation/validation transforms come from the shared preprocessing module and
    ALWAYS stay clean (never augmented).
    """
    if use_robust_aug:
        train_transform = get_robust_train_transform(crop_size=224, include_tensor_norm=True)
    else:
        train_transform = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.RandomResizedCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
        ])

    val_transform = get_eval_transform(model_id)

    return train_transform, val_transform


def resolve_dataset_dir(data_dir: str) -> str:
    """
    Resolves the dataset directory path, handling nested structures like archive/train.
    """
    if not os.path.exists(data_dir):
        raise FileNotFoundError(
            f"Dataset directory '{data_dir}' does not exist."
        )
    
    candidates = [
        data_dir,
        os.path.join(data_dir, "merged_dataset"),
        os.path.join(data_dir, "archive", "train"),
        os.path.join(data_dir, "archive"),
        os.path.join(data_dir, "train")
    ]
    
    for cand in candidates:
        if os.path.exists(cand):
            try:
                subdirs = [d for d in os.listdir(cand) if os.path.isdir(os.path.join(cand, d))]
                if any(s.lower() in ['real', 'fake', 'ai_generated', 'ai'] for s in subdirs):
                    return cand
            except Exception:
                pass
                
    return data_dir


class ManifestImageDataset(Dataset):
    """
    Loads images for a single split ('train', 'val', or 'test') from a saved CSV
    split manifest produced by `build_clean_split.py`.
    Supports exact SHA-256 deduplication for the training split only.
    """
    def __init__(
        self,
        data_dir: str,
        manifest_path: str,
        split: str,
        transform=None,
        dedup_exact_sha256: bool = False,
    ):
        self.data_dir = data_dir
        self.manifest_path = manifest_path
        self.split = split
        self.transform = transform
        self.samples = []
        self.targets = []
        self.sources = []
        self.group_ids = []
        self.sha256s = []
        self.class_to_idx = {}
        self.exact_dups_dropped = 0

        seen_sha = set()
        rows_for_split = []
        with open(manifest_path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                cname = row["class_name"]
                lbl = int(row["label"])
                self.class_to_idx[cname] = lbl
                if row["split"] == split:
                    rows_for_split.append(row)

        if dedup_exact_sha256:
            rows_for_split.sort(key=lambda r: r["rel_path"])

        for row in rows_for_split:
            sha = row.get("sha256", "")
            if dedup_exact_sha256 and sha:
                if sha in seen_sha:
                    self.exact_dups_dropped += 1
                    continue
                seen_sha.add(sha)

            abs_path = os.path.join(data_dir, row["rel_path"])
            lbl = int(row["label"])
            self.samples.append((abs_path, lbl))
            self.targets.append(lbl)
            self.sources.append(row.get("source", "other"))
            self.group_ids.append(int(row.get("group_id", -1)))
            self.sha256s.append(sha)

        if not self.samples:
            raise ValueError(f"No samples found for split='{split}' in manifest '{manifest_path}'.")

    def __getitem__(self, index):
        path, target = self.samples[index]
        with Image.open(path) as img:
            rgb = img.convert("RGB")
        if self.transform is not None:
            rgb = self.transform(rgb)
        return rgb, target

    def __len__(self):
        return len(self.samples)


def build_balanced_source_class_sampler(
    dataset,
    num_samples: int = None,
    seed: int = 42,
):
    """
    Creates a WeightedRandomSampler giving equal probability mass to every
    (source, class) stratum (~25% datasetA/fake, ~25% datasetA/real,
    ~25% datasetB/fake, ~25% datasetB/real).
    """
    if not hasattr(dataset, "sources") or not hasattr(dataset, "targets"):
        raise ValueError("Balanced (source, class) sampling requires a ManifestImageDataset.")

    strata = [f"{s}__{t}" for s, t in zip(dataset.sources, dataset.targets)]
    counts = Counter(strata)
    weights = torch.DoubleTensor([1.0 / counts[st] for st in strata])

    if num_samples is None:
        source_counts = Counter(dataset.sources)
        if len(source_counts) >= 2:
            num_samples = 2 * min(source_counts.values())
        else:
            num_samples = len(dataset)

    gen = torch.Generator().manual_seed(seed)
    sampler = WeightedRandomSampler(weights=weights, num_samples=num_samples, replacement=True, generator=gen)
    return sampler, dict(sorted(counts.items())), num_samples


def resolve_manifest_path(manifest_path=None):
    """
    Resolves split manifest path:
    - If manifest_path == "": explicitly disable manifest (legacy random_split).
    - If manifest_path is None: use DEFAULT_MANIFEST_PATH if it exists.
    - Otherwise return the supplied path (raising if missing).
    """
    if manifest_path == "":
        return None
    if manifest_path is None:
        return DEFAULT_MANIFEST_PATH if os.path.exists(DEFAULT_MANIFEST_PATH) else None
    if not os.path.exists(manifest_path):
        raise FileNotFoundError(f"Split manifest not found: '{manifest_path}'")
    return manifest_path


def prepare_datasets(
    data_dir: str,
    seed: int = 42,
    model_id: str = "efficientnet",
    manifest_path=None,
    use_robust_aug: bool = False,
    dedup_train: bool = False,
):
    """
    Loads dataset splits from a saved manifest CSV (when present/specified), or
    falls back to legacy random_split 70/15/15 if manifest is explicitly disabled or absent.
    Robust augmentations and exact-SHA dedup apply ONLY to the training split.
    """
    resolved_dir = resolve_dataset_dir(data_dir)
    resolved_manifest = resolve_manifest_path(manifest_path)
    train_transform, val_transform = get_transforms(model_id=model_id, use_robust_aug=use_robust_aug)

    if resolved_manifest is not None:
        train_dataset = ManifestImageDataset(
            resolved_dir, resolved_manifest, "train", transform=train_transform, dedup_exact_sha256=dedup_train
        )
        val_dataset = ManifestImageDataset(resolved_dir, resolved_manifest, "val", transform=val_transform)
        test_dataset = ManifestImageDataset(resolved_dir, resolved_manifest, "test", transform=val_transform)
        return train_dataset, val_dataset, test_dataset, train_dataset.class_to_idx

    # Legacy fallback: random_split without deduplication
    raw_dataset = datasets.ImageFolder(root=resolved_dir, transform=None)

    if len(raw_dataset) == 0:
        raise ValueError(f"No valid images found in dataset directory '{resolved_dir}'.")

    total_size = len(raw_dataset)
    train_size = int(0.70 * total_size)
    val_size = int(0.15 * total_size)
    test_size = total_size - train_size - val_size

    generator = torch.Generator().manual_seed(seed)
    train_sub, val_sub, test_sub = random_split(
        raw_dataset, [train_size, val_size, test_size], generator=generator
    )

    train_dataset = TransformedSubset(train_sub, transform=train_transform)
    val_dataset = TransformedSubset(val_sub, transform=val_transform)
    test_dataset = TransformedSubset(test_sub, transform=val_transform)

    return train_dataset, val_dataset, test_dataset, raw_dataset.class_to_idx


def _subset_balanced_indices(dataset, max_samples: int, seed: int = 42):
    """Returns a stratified, balanced Subset of at most `max_samples` images."""
    import random
    rng = random.Random(seed)
    if hasattr(dataset, "sources") and hasattr(dataset, "targets"):
        buckets = {}
        for i, (s, t) in enumerate(zip(dataset.sources, dataset.targets)):
            buckets.setdefault(f"{s}__{t}", []).append(i)
    else:
        buckets = {}
        for i, t in enumerate(getattr(dataset, "targets", [])):
            buckets.setdefault(str(t), []).append(i)

    if not buckets:
        return Subset(dataset, list(range(min(max_samples, len(dataset)))))

    per_bucket = max(1, max_samples // len(buckets))
    chosen = []
    for k in sorted(buckets.keys()):
        b = list(buckets[k])
        rng.shuffle(b)
        chosen.extend(b[:per_bucket])
    rng.shuffle(chosen)
    return Subset(dataset, chosen[:max_samples])


def get_dataloaders(
    data_dir: str,
    batch_size: int = 32,
    num_workers: int = 0,
    seed: int = 42,
    model_id: str = "efficientnet",
    manifest_path=None,
    use_robust_aug: bool = False,
    balanced_sampling: bool = False,
    dedup_train: bool = False,
    epoch_samples: int = None,
    max_train_samples: int = None,
    max_val_samples: int = None,
):
    """
    Creates DataLoader objects for train, validation, and test splits with hardware optimizations.
    """
    train_ds, val_ds, test_ds, class_to_idx = prepare_datasets(
        data_dir,
        seed=seed,
        model_id=model_id,
        manifest_path=manifest_path,
        use_robust_aug=use_robust_aug,
        dedup_train=dedup_train,
    )
    if dedup_train and hasattr(train_ds, "exact_dups_dropped"):
        print(f"[INFO] Exact SHA-256 train dedup dropped {train_ds.exact_dups_dropped:,} duplicate copies (kept {len(train_ds):,} unique train images).")

    sampler = None
    shuffle_train = True
    if max_train_samples is not None and max_train_samples < len(train_ds):
        train_ds = _subset_balanced_indices(train_ds, max_train_samples, seed=seed)
        print(f"[INFO] Subsampled train split to {len(train_ds):,} balanced images.")
    elif balanced_sampling and hasattr(train_ds, "sources"):
        sampler, strata_counts, num_s = build_balanced_source_class_sampler(
            train_ds, num_samples=epoch_samples, seed=seed
        )
        shuffle_train = False
        print(f"[INFO] Balanced (source, class) WeightedRandomSampler enabled: strata={strata_counts} | samples/epoch={num_s:,}")

    if max_val_samples is not None and max_val_samples < len(val_ds):
        val_ds = _subset_balanced_indices(val_ds, max_val_samples, seed=seed)
        print(f"[INFO] Subsampled val split to {len(val_ds):,} balanced images.")

    pin_memory = torch.cuda.is_available()
    persistent = (num_workers > 0)
    prefetch = 4 if num_workers > 0 else None

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=shuffle_train, sampler=sampler,
        num_workers=num_workers, pin_memory=pin_memory,
        persistent_workers=persistent, prefetch_factor=prefetch
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory,
        persistent_workers=persistent, prefetch_factor=prefetch
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory,
        persistent_workers=persistent, prefetch_factor=prefetch
    )

    return train_loader, val_loader, test_loader, class_to_idx


def get_dataset_stats(loader: DataLoader, name: str = "Dataset Split"):
    """
    Prints class distribution and total sample counts for a given DataLoader/split.
    """
    dataset = loader.dataset
    total_samples = len(dataset)

    # Efficiently extract targets if available via subset structure
    targets = []
    curr = dataset
    while hasattr(curr, 'subset'):
        curr = curr.subset

    if isinstance(curr, Subset):
        indices = curr.indices
        base_ds = curr.dataset
        if hasattr(base_ds, 'targets'):
            targets = [base_ds.targets[i] for i in indices]
        elif hasattr(base_ds, 'samples'):
            targets = [base_ds.samples[i][1] for i in indices]

    # Fallback to iteration if targets couldn't be extracted directly
    if not targets:
        targets = [y for _, y in loader]
        if targets and isinstance(targets[0], torch.Tensor):
            targets = torch.cat(targets).tolist()

    class_counts = {}
    for t in targets:
        class_counts[t] = class_counts.get(t, 0) + 1

    print(f"\n--- {name} Statistics ---")
    print(f"Total Samples: {total_samples}")
    print("Class Distribution:")
    for class_idx in sorted(class_counts.keys()):
        count = class_counts[class_idx]
        pct = (count / total_samples) * 100 if total_samples > 0 else 0
        print(f"  Class {class_idx}: {count} samples ({pct:.2f}%)")

    return {"total": total_samples, "counts": class_counts}


def visualize_samples(loader: DataLoader, n: int = 8, save_path: str = "backend/ml/sample_grid.png"):
    """
    Saves a grid of sample images with labels to the specified output path.
    """
    images, labels = next(iter(loader))
    n = min(n, len(images))
    images = images[:n]
    labels = labels[:n]

    # Denormalize ImageNet normalization
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    images_denorm = images * std + mean
    images_denorm = torch.clamp(images_denorm, 0, 1)

    grid = vutils.make_grid(images_denorm, nrow=4, padding=2)
    np_grid = grid.permute(1, 2, 0).cpu().numpy()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    plt.figure(figsize=(12, 6))
    plt.imshow(np_grid)
    plt.axis("off")
    plt.title(f"Sample Batch Grid (n={n})\nLabels: {labels.tolist()}")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"Sample grid saved successfully to '{save_path}'.")


if __name__ == "__main__":
    import sys
    data_dir = sys.argv[1] if len(sys.argv) > 1 else "data"
    try:
        print(f"Loading datasets from '{data_dir}'...")
        train_l, val_l, test_l, class_map = get_dataloaders(data_dir)
        print(f"Class mapping: {class_map}")
        get_dataset_stats(train_l, name="Train Split")
        get_dataset_stats(val_l, name="Validation Split")
        get_dataset_stats(test_l, name="Test Split")
        visualize_samples(train_l, n=8)
    except FileNotFoundError as e:
        print(f"[ERROR] {e}")
