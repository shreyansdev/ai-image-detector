#!/usr/bin/env python3
"""
evaluate_wild.py - Baseline & Wild-Set Evaluation for AI Image Detector.

Rules enforced:
- Wild images are NEVER modified, copied into training datasets, or tracked in git.
- Outputs default to `<repo>/data/wild_eval/` (inside gitignored `data/`).
- Split into `wild_dev` and `wild_final` happens ONCE with a fixed seed, clustering
  near-identical shots together via exact SHA-256 and perceptual hashes (pHash/dHash).
- Re-running reuses the saved split (`wild_split.json`) and preserves user edits to
  `filter_status` in `wild_manifest.csv`.
- For `wild_final`, console output prints aggregate TOTALS ONLY (never per-image details).
- Supports all image formats Pillow can decode, plus HEIC/HEIF when `pillow-heif` is
  installed, and explicitly reports unreadable files.
"""

import argparse
import csv
import hashlib
import io
import json
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps, UnidentifiedImageError
from scipy.fftpack import dct

# Optional HEIC/HEIF support
HEIF_SUPPORT = False
try:
    import pillow_heif

    pillow_heif.register_heif_opener()
    HEIF_SUPPORT = True
except ImportError:
    HEIF_SUPPORT = False

# Ensure repo & backend imports work regardless of cwd
SCRIPT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = SCRIPT_DIR.parent
REPO_ROOT = BACKEND_DIR.parent
for path_entry in (str(REPO_ROOT), str(BACKEND_DIR), str(SCRIPT_DIR)):
    if path_entry not in sys.path:
        sys.path.insert(0, path_entry)

from backend.app.services.inference import (
    LABEL_MAPPING,
    MODEL_DISPLAY_NAMES,
    build_model_architecture,
    find_model_weights_path,
    preprocess_image_bytes,
)

# Metadata/non-image filenames to ignore if someone drops outputs into wild_dir
IGNORED_FILENAMES = {".DS_Store", "Thumbs.db", "desktop.ini"}
HEIF_EXTENSIONS = {".heic", ".heif", ".hif"}
MODEL_IDS = ["efficientnet", "forensicnet"]


def compute_sha256(file_path: Path) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_phash(img: Image.Image, hash_size: int = 8, highfreq_factor: int = 4) -> np.ndarray:
    """Computes a 64-bit perceptual hash using 2D DCT (pure NumPy/SciPy)."""
    img_size = hash_size * highfreq_factor
    gray = (
        ImageOps.exif_transpose(img)
        .convert("L")
        .resize((img_size, img_size), Image.Resampling.LANCZOS)
    )
    arr = np.asarray(gray, dtype=np.float64)
    dct_2d = dct(dct(arr, axis=0, norm="ortho"), axis=1, norm="ortho")
    dct_low = dct_2d[:hash_size, :hash_size]
    median = np.median(dct_low.ravel()[1:])  # exclude DC term
    return (dct_low > median).ravel().astype(np.uint8)


def compute_dhash(img: Image.Image, hash_size: int = 8) -> np.ndarray:
    """Computes a 64-bit difference hash."""
    gray = (
        ImageOps.exif_transpose(img)
        .convert("L")
        .resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    )
    arr = np.asarray(gray, dtype=np.float64)
    return (arr[:, 1:] > arr[:, :-1]).ravel().astype(np.uint8)


def bits_to_hex(bits: np.ndarray) -> str:
    packed = np.packbits(bits)
    return packed.tobytes().hex()


def hex_to_bits(hex_str: str) -> np.ndarray:
    raw = np.frombuffer(bytes.fromhex(hex_str), dtype=np.uint8)
    return np.unpackbits(raw)


def hamming_distance(a: np.ndarray, b: np.ndarray) -> int:
    return int(np.sum(a != b))


def extract_exif_metadata(img: Image.Image) -> Dict[str, Any]:
    """Extracts basic camera metadata safely without failing on stripped EXIF."""
    info = {
        "exif_make": "",
        "exif_model": "",
        "exif_orientation": "",
        "exif_software": "",
        "exif_datetime": "",
    }
    try:
        exif = img.getexif()
        if exif:
            info["exif_make"] = str(exif.get(271, "") or "").strip()
            info["exif_model"] = str(exif.get(272, "") or "").strip()
            orient = exif.get(274, "")
            info["exif_orientation"] = "" if orient is None else str(orient)
            info["exif_software"] = str(exif.get(305, "") or "").strip()
            dt = exif.get(36867) or exif.get(306) or ""
            info["exif_datetime"] = str(dt).strip()
    except Exception:
        pass
    return info


def infer_source_hint(filename: str, exif_meta: Dict[str, Any]) -> str:
    """Neutral source hint for manifest review (never guesses filtered/unfiltered)."""
    lower = filename.lower()
    if lower.startswith("snapchat"):
        return "snapchat_filename"
    if exif_meta.get("exif_make") or exif_meta.get("exif_model"):
        parts = [exif_meta.get("exif_make", ""), exif_meta.get("exif_model", "")]
        return "camera:" + "_".join(p for p in parts if p).replace(" ", "_")
    return "unknown_source"


def scan_wild_directory(
    wild_dir: Path, output_dir: Path
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Scans every file in `wild_dir` (recursively), skipping `output_dir` if nested.
    Attempts to decode every file regardless of extension, reporting unreadable files.
    """
    readable: List[Dict[str, Any]] = []
    unreadable: List[Dict[str, Any]] = []

    resolved_out = output_dir.resolve()
    all_files: List[Path] = []
    for root, dirs, files in os.walk(wild_dir):
        root_path = Path(root).resolve()
        # Avoid scanning generated outputs if output_dir happens to be inside wild_dir
        if root_path == resolved_out or resolved_out in root_path.parents:
            dirs[:] = []
            continue
        for fname in sorted(files):
            if fname in IGNORED_FILENAMES or fname.startswith("."):
                continue
            all_files.append(Path(root) / fname)

    all_files.sort(key=lambda p: str(p.relative_to(wild_dir)))

    for fpath in all_files:
        rel_path = str(fpath.relative_to(wild_dir))
        ext = fpath.suffix.lower()
        size_bytes = fpath.stat().st_size
        sha = compute_sha256(fpath)

        try:
            raw_bytes = fpath.read_bytes()
            with Image.open(io.BytesIO(raw_bytes)) as img:
                img.load()  # Force full decode to catch truncated/corrupt files
                fmt = img.format or ext.lstrip(".").upper() or "UNKNOWN"
                mode = img.mode
                width, height = img.size
                exif_meta = extract_exif_metadata(img)
                phash_bits = compute_phash(img)
                dhash_bits = compute_dhash(img)

            readable.append(
                {
                    "filename": fpath.name,
                    "relative_path": rel_path,
                    "abs_path": str(fpath.resolve()),
                    "extension": ext,
                    "format": fmt,
                    "mode": mode,
                    "width": width,
                    "height": height,
                    "file_size_bytes": size_bytes,
                    "sha256": sha,
                    "phash_hex": bits_to_hex(phash_bits),
                    "dhash_hex": bits_to_hex(dhash_bits),
                    "source_hint": infer_source_hint(fpath.name, exif_meta),
                    **exif_meta,
                }
            )
        except (UnidentifiedImageError, OSError, ValueError, Exception) as exc:
            reason = f"{type(exc).__name__}: {exc}"
            if ext in HEIF_EXTENSIONS and not HEIF_SUPPORT:
                reason = (
                    "HEIC/HEIF codec unavailable (install pillow-heif to decode). "
                    f"Original error: {reason}"
                )
            unreadable.append(
                {
                    "filename": fpath.name,
                    "relative_path": rel_path,
                    "extension": ext,
                    "file_size_bytes": size_bytes,
                    "sha256": sha,
                    "reason": reason,
                }
            )

    return readable, unreadable


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def cluster_near_duplicates(
    records: List[Dict[str, Any]], hash_threshold: int = 10
) -> Tuple[Dict[str, str], List[Dict[str, Any]]]:
    """
    Groups exact duplicates (SHA-256) and near-identical shots (pHash or dHash
    Hamming distance <= hash_threshold) into clusters.
    Returns (relative_path -> cluster_id, list of close pairs).
    """
    n = len(records)
    uf = UnionFind(n)
    phashes = [hex_to_bits(r["phash_hex"]) for r in records]
    dhashes = [hex_to_bits(r["dhash_hex"]) for r in records]
    close_pairs: List[Dict[str, Any]] = []

    for i in range(n):
        for j in range(i + 1, n):
            same_sha = records[i]["sha256"] == records[j]["sha256"]
            pd = hamming_distance(phashes[i], phashes[j])
            dd = hamming_distance(dhashes[i], dhashes[j])
            if same_sha or pd <= hash_threshold or dd <= hash_threshold:
                uf.union(i, j)
                close_pairs.append(
                    {
                        "a": records[i]["relative_path"],
                        "b": records[j]["relative_path"],
                        "same_sha256": same_sha,
                        "phash_dist": pd,
                        "dhash_dist": dd,
                    }
                )

    groups: Dict[int, List[int]] = defaultdict(list)
    for i in range(n):
        groups[uf.find(i)].append(i)

    # Deterministic cluster IDs ordered by first member's relative_path
    sorted_groups = sorted(
        groups.values(), key=lambda idxs: min(records[k]["relative_path"] for k in idxs)
    )
    path_to_cluster: Dict[str, str] = {}
    for cid_idx, idxs in enumerate(sorted_groups):
        cid = f"C{cid_idx:03d}"
        for k in idxs:
            path_to_cluster[records[k]["relative_path"]] = cid

    return path_to_cluster, close_pairs


def build_or_load_split(
    records: List[Dict[str, Any]],
    split_path: Path,
    seed: int = 42,
    dev_fraction: float = 0.5,
    hash_threshold: int = 10,
) -> Tuple[Dict[str, str], Dict[str, str], Dict[str, Any]]:
    """
    Loads an existing split if `split_path` exists; otherwise creates a deterministic
    cluster-grouped, source-hint-stratified split once and saves it.
    """
    path_to_cluster, close_pairs = cluster_near_duplicates(records, hash_threshold=hash_threshold)

    if split_path.exists():
        with open(split_path, "r", encoding="utf-8") as f:
            saved = json.load(f)
        saved_splits: Dict[str, str] = saved["assignments"]
        saved_clusters: Dict[str, str] = saved.get("clusters", path_to_cluster)
        # Verify all current files have an assignment (warn if new files appeared)
        missing = [r["relative_path"] for r in records if r["relative_path"] not in saved_splits]
        if missing:
            print(
                f"[WARN] {len(missing)} new image(s) not in saved split '{split_path.name}'. "
                "They will be skipped to keep the original split frozen."
            )
        return saved_splits, saved_clusters, saved

    # Group records by cluster
    clusters: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        clusters[path_to_cluster[r["relative_path"]]].append(r)

    # Stratify clusters by their majority source_hint bucket (camera vs snapchat vs other)
    def cluster_bucket(members: List[Dict[str, Any]]) -> str:
        hints = [m["source_hint"] for m in members]
        if any(h.startswith("snapchat") for h in hints):
            return "snapchat"
        if any(h.startswith("camera:") for h in hints):
            return "camera"
        return "other"

    buckets: Dict[str, List[str]] = defaultdict(list)
    for cid in sorted(clusters.keys()):
        buckets[cluster_bucket(clusters[cid])].append(cid)

    rng = random.Random(seed)
    assignments: Dict[str, str] = {}
    for bucket_name in sorted(buckets.keys()):
        cids = list(buckets[bucket_name])
        rng.shuffle(cids)
        total_imgs = sum(len(clusters[c]) for c in cids)
        target_dev = total_imgs * dev_fraction
        dev_count = 0
        for cid in cids:
            size = len(clusters[cid])
            # Assign cluster to wild_dev if it gets closer to target_dev
            if dev_count + size <= target_dev or (
                dev_count < target_dev and abs((dev_count + size) - target_dev) <= abs(dev_count - target_dev)
            ):
                split_name = "wild_dev"
                dev_count += size
            else:
                split_name = "wild_final"
            for m in clusters[cid]:
                assignments[m["relative_path"]] = split_name

    # Compute closest cross-split perceptual distance as sanity check
    min_cross_phash = None
    min_cross_dhash = None
    phashes = {r["relative_path"]: hex_to_bits(r["phash_hex"]) for r in records}
    dhashes = {r["relative_path"]: hex_to_bits(r["dhash_hex"]) for r in records}
    for i in range(len(records)):
        for j in range(i + 1, len(records)):
            p1, p2 = records[i]["relative_path"], records[j]["relative_path"]
            if assignments[p1] == assignments[p2]:
                continue
            pd = hamming_distance(phashes[p1], phashes[p2])
            dd = hamming_distance(dhashes[p1], dhashes[p2])
            if min_cross_phash is None or pd < min_cross_phash:
                min_cross_phash = pd
            if min_cross_dhash is None or dd < min_cross_dhash:
                min_cross_dhash = dd

    split_meta = {
        "seed": seed,
        "dev_fraction": dev_fraction,
        "hash_threshold": hash_threshold,
        "total_images": len(records),
        "total_clusters": len(clusters),
        "near_duplicate_pairs": close_pairs,
        "counts": {
            "wild_dev": sum(1 for v in assignments.values() if v == "wild_dev"),
            "wild_final": sum(1 for v in assignments.values() if v == "wild_final"),
        },
        "min_cross_split_phash_dist": min_cross_phash,
        "min_cross_split_dhash_dist": min_cross_dhash,
        "clusters": path_to_cluster,
        "assignments": dict(sorted(assignments.items())),
    }

    split_path.parent.mkdir(parents=True, exist_ok=True)
    with open(split_path, "w", encoding="utf-8") as f:
        json.dump(split_meta, f, indent=2)

    return assignments, path_to_cluster, split_meta


def sync_manifest(
    records: List[Dict[str, Any]],
    assignments: Dict[str, str],
    clusters: Dict[str, str],
    manifest_path: Path,
) -> Dict[str, str]:
    """
    Creates or updates `wild_manifest.csv` while preserving any `filter_status`
    and `notes` values already filled in by the user.
    Valid `filter_status` values: `unfiltered`, `filtered`, `unknown`.
    Returns mapping relative_path -> normalized filter_status.
    """
    existing_rows: Dict[str, Dict[str, str]] = {}
    if manifest_path.exists():
        with open(manifest_path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rp = row.get("relative_path", "").strip()
                if rp:
                    existing_rows[rp] = row

    fieldnames = [
        "filename",
        "relative_path",
        "split",
        "cluster_id",
        "filter_status",
        "source_hint",
        "format",
        "width",
        "height",
        "exif_make",
        "exif_model",
        "exif_orientation",
        "file_size_bytes",
        "sha256",
        "notes",
    ]

    filter_map: Dict[str, str] = {}
    manifest_rows: List[Dict[str, Any]] = []

    for r in records:
        rp = r["relative_path"]
        if rp not in assignments:
            continue
        prev = existing_rows.get(rp, {})
        raw_status = (prev.get("filter_status") or "unknown").strip().lower()
        if raw_status in {"", "unfilled", "tbd", "todo"}:
            norm_status = "unknown"
        elif raw_status in {"filtered", "filter", "yes", "true", "1"}:
            norm_status = "filtered"
        elif raw_status in {"unfiltered", "none", "no", "false", "0", "original", "raw"}:
            norm_status = "unfiltered"
        else:
            norm_status = raw_status

        filter_map[rp] = norm_status
        manifest_rows.append(
            {
                "filename": r["filename"],
                "relative_path": rp,
                "split": assignments[rp],
                "cluster_id": clusters.get(rp, ""),
                "filter_status": norm_status,
                "source_hint": r["source_hint"],
                "format": r["format"],
                "width": r["width"],
                "height": r["height"],
                "exif_make": r["exif_make"],
                "exif_model": r["exif_model"],
                "exif_orientation": r["exif_orientation"],
                "file_size_bytes": r["file_size_bytes"],
                "sha256": r["sha256"],
                "notes": prev.get("notes", ""),
            }
        )

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest_rows)

    return filter_map


def load_model(model_id: str, device: torch.device) -> Tuple[torch.nn.Module, str]:
    weights_path = find_model_weights_path(model_id)
    if not weights_path:
        raise FileNotFoundError(f"Could not locate weights for model '{model_id}'.")

    model = build_model_architecture(model_id)
    state_dict = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model, weights_path


def run_models_on_records(
    records: List[Dict[str, Any]],
    assignments: Dict[str, str],
    clusters: Dict[str, str],
    filter_map: Dict[str, str],
    device: torch.device,
) -> Tuple[List[Dict[str, Any]], Dict[str, str]]:
    """
    Runs all models using the EXACT same `preprocess_image_bytes` pipeline as the API.
    """
    models = {}
    weights_used = {}
    for mid in MODEL_IDS:
        model, wp = load_model(mid, device)
        models[mid] = model
        weights_used[mid] = wp

    # Warmup
    with torch.inference_mode():
        dummy = torch.zeros(1, 3, 224, 224, device=device)
        for m in models.values():
            _ = m(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()

    rows: List[Dict[str, Any]] = []
    for r in records:
        rp = r["relative_path"]
        if rp not in assignments:
            continue
        raw_bytes = Path(r["abs_path"]).read_bytes()

        row: Dict[str, Any] = {
            "filename": r["filename"],
            "relative_path": rp,
            "split": assignments[rp],
            "cluster_id": clusters.get(rp, ""),
            "filter_status": filter_map.get(rp, "unknown"),
            "source_hint": r["source_hint"],
            "format": r["format"],
            "width": r["width"],
            "height": r["height"],
            "exif_orientation": r["exif_orientation"],
            "file_size_bytes": r["file_size_bytes"],
            "ground_truth": "Real",
        }

        for mid in MODEL_IDS:
            model = models[mid]
            tensor = preprocess_image_bytes(raw_bytes, model_id=mid).to(device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.inference_mode():
                logits = model(tensor)
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            probs = F.softmax(logits, dim=1)[0]
            p_ai = float(probs[0].item())
            p_real = float(probs[1].item())
            pred_idx = int(torch.argmax(probs).item())
            pred_label = LABEL_MAPPING[pred_idx]
            pred_conf = float(probs[pred_idx].item())
            is_fp = int(pred_idx == 0)  # Ground truth is Real (1), AI Generated (0) is FP

            row[f"{mid}_pred_label"] = pred_label
            row[f"{mid}_is_fp"] = is_fp
            row[f"{mid}_confidence"] = round(pred_conf, 6)
            row[f"{mid}_p_ai"] = round(p_ai, 6)
            row[f"{mid}_p_real"] = round(p_real, 6)
            row[f"{mid}_logit_ai"] = round(float(logits[0, 0].item()), 6)
            row[f"{mid}_logit_real"] = round(float(logits[0, 1].item()), 6)
            row[f"{mid}_inference_ms"] = round(elapsed_ms, 3)

        rows.append(row)

    return rows, weights_used


def compute_distribution(values: List[float]) -> Dict[str, Any]:
    if not values:
        return {"count": 0}
    arr = np.asarray(values, dtype=np.float64)
    bins = [0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.000001]
    bin_labels = ["0-50%", "50-60%", "60-70%", "70-80%", "80-90%", "90-95%", "95-100%"]
    hist, _ = np.histogram(arr, bins=bins)
    return {
        "count": int(arr.size),
        "min": round(float(arr.min()), 4),
        "p25": round(float(np.percentile(arr, 25)), 4),
        "median": round(float(np.percentile(arr, 50)), 4),
        "mean": round(float(arr.mean()), 4),
        "p75": round(float(np.percentile(arr, 75)), 4),
        "p90": round(float(np.percentile(arr, 90)), 4),
        "max": round(float(arr.max()), 4),
        "histogram": {label: int(c) for label, c in zip(bin_labels, hist)},
    }


def summarize_group(rows: List[Dict[str, Any]], model_id: str) -> Dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    fps = [r for r in rows if int(r[f"{model_id}_is_fp"]) == 1]
    p_ai_all = [float(r[f"{model_id}_p_ai"]) for r in rows]
    conf_all = [float(r[f"{model_id}_confidence"]) for r in rows]
    fp_conf = [float(r[f"{model_id}_confidence"]) for r in fps]
    fp_above_80 = sum(1 for c in fp_conf if c >= 0.80)
    fp_above_90 = sum(1 for c in fp_conf if c >= 0.90)
    fp_above_95 = sum(1 for c in fp_conf if c >= 0.95)
    any_pred_above_80 = sum(1 for c in conf_all if c >= 0.80)
    avg_ms = float(np.mean([float(r[f"{model_id}_inference_ms"]) for r in rows]))

    return {
        "n": n,
        "fp_count": len(fps),
        "tn_count": n - len(fps),
        "fpr": round(len(fps) / n, 4),
        "fp_conf_ge_80": fp_above_80,
        "fp_conf_ge_90": fp_above_90,
        "fp_conf_ge_95": fp_above_95,
        "all_pred_conf_ge_80": any_pred_above_80,
        "avg_inference_ms": round(avg_ms, 2),
        "p_ai_distribution": compute_distribution(p_ai_all),
        "pred_confidence_distribution": compute_distribution(conf_all),
        "fp_confidence_distribution": compute_distribution(fp_conf),
    }


def write_csv(path: Path, rows: List[Dict[str, Any]], fieldnames: Optional[List[str]] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if fieldnames:
            writer.writeheader()
            writer.writerows(rows)


def print_model_summary_block(title: str, stats: Dict[str, Any]) -> None:
    if stats["n"] == 0:
        print(f"  {title}: n=0")
        return
    p_ai = stats["p_ai_distribution"]
    fp_dist = stats["fp_confidence_distribution"]
    print(f"  {title}:")
    print(
        f"    Total: {stats['n']} | FP (pred AI): {stats['fp_count']} | "
        f"TN (pred Real): {stats['tn_count']} | FPR: {stats['fpr']*100:.2f}%"
    )
    print(
        f"    FP >=80%: {stats['fp_conf_ge_80']} | FP >=90%: {stats['fp_conf_ge_90']} | "
        f"FP >=95%: {stats['fp_conf_ge_95']} | Any pred >=80%: {stats['all_pred_above_80'] if 'all_pred_above_80' in stats else stats['all_pred_conf_ge_80']}"
    )
    print(
        f"    P(AI) dist: min={p_ai['min']:.4f} p25={p_ai['p25']:.4f} med={p_ai['median']:.4f} "
        f"mean={p_ai['mean']:.4f} p75={p_ai['p75']:.4f} p90={p_ai['p90']:.4f} max={p_ai['max']:.4f}"
    )
    hist_str = " ".join(f"{k}:{v}" for k, v in p_ai["histogram"].items())
    print(f"    P(AI) bins: {hist_str}")
    if fp_dist["count"] > 0:
        print(
            f"    FP conf dist: min={fp_dist['min']:.4f} med={fp_dist['median']:.4f} "
            f"mean={fp_dist['mean']:.4f} max={fp_dist['max']:.4f}"
        )
    print(f"    Avg forward pass: {stats['avg_inference_ms']:.2f} ms/img")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate AI Image Detector on wild phone photos.")
    parser.add_argument(
        "--wild_dir",
        type=str,
        default=str(REPO_ROOT / "data" / "wild-test-images"),
        help="Path to real-only wild test images folder.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(REPO_ROOT / "data" / "wild_eval"),
        help="Directory for split metadata, manifest, CSVs, and summary JSON (keep inside gitignored data/).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed used when creating split once.")
    parser.add_argument("--dev_fraction", type=float, default=0.5, help="Target fraction for wild_dev.")
    parser.add_argument(
        "--hash_threshold",
        type=int,
        default=10,
        help="Max Hamming distance (pHash or dHash, 64-bit) to cluster near-identical shots.",
    )
    parser.add_argument(
        "--show_dev_rows",
        action="store_true",
        help="Print per-image results table for wild_dev (NEVER prints wild_final rows).",
    )
    args = parser.parse_args()

    wild_dir = Path(args.wild_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    if not wild_dir.exists() or not wild_dir.is_dir():
        print(f"[ERROR] wild_dir does not exist or is not a directory: {wild_dir}")
        sys.exit(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 72)
    print("WILD SET BASELINE EVALUATION (API-IDENTICAL PREPROCESSING)")
    print("=" * 72)
    print(f"Wild directory : {wild_dir}")
    print(f"Output dir     : {output_dir}")
    print(f"Device         : {device}")
    print(f"HEIC/HEIF codec: {'available (pillow-heif)' if HEIF_SUPPORT else 'NOT installed (will report .heic/.heif as unreadable)'}")

    # 1. Scan directory
    records, unreadable = scan_wild_directory(wild_dir, output_dir)
    fmt_counts: Dict[str, int] = defaultdict(int)
    for r in records:
        fmt_counts[r["format"]] += 1
    print(f"Readable images: {len(records)} | Formats: {dict(fmt_counts)}")
    print(f"Unreadable     : {len(unreadable)}")

    unreadable_fields = ["filename", "relative_path", "extension", "file_size_bytes", "sha256", "reason"]
    write_csv(output_dir / "wild_unreadable.csv", unreadable, fieldnames=unreadable_fields)
    if unreadable:
        for u in unreadable:
            print(f"  [UNREADABLE] {u['relative_path']} ({u['file_size_bytes']} bytes): {u['reason']}")

    if not records:
        print("[ERROR] No readable images found.")
        sys.exit(1)

    # 2. Split once with fixed seed, clustering near-identical shots together
    split_path = output_dir / "wild_split.json"
    split_existed = split_path.exists()
    assignments, clusters, split_meta = build_or_load_split(
        records,
        split_path=split_path,
        seed=args.seed,
        dev_fraction=args.dev_fraction,
        hash_threshold=args.hash_threshold,
    )
    print(
        f"Split status   : {'REUSED frozen split' if split_existed else 'CREATED new split'} "
        f"(seed={split_meta['seed']}, hash_threshold={split_meta['hash_threshold']})"
    )
    print(
        f"Split counts   : wild_dev={split_meta['counts']['wild_dev']} | "
        f"wild_final={split_meta['counts']['wild_final']} | "
        f"clusters={split_meta['total_clusters']} | "
        f"near-dup pairs={len(split_meta['near_duplicate_pairs'])}"
    )
    print(
        f"Min cross-split hash distance: pHash={split_meta.get('min_cross_split_phash_dist')} | "
        f"dHash={split_meta.get('min_cross_split_dhash_dist')}"
    )

    # 3. Create or update manifest preserving user edits to filter_status
    manifest_path = output_dir / "wild_manifest.csv"
    filter_map = sync_manifest(records, assignments, clusters, manifest_path)

    # 4. Run models using API-identical preprocessing
    rows, weights_used = run_models_on_records(records, assignments, clusters, filter_map, device)
    dev_rows = [r for r in rows if r["split"] == "wild_dev"]
    final_rows = [r for r in rows if r["split"] == "wild_final"]

    if dev_rows:
        write_csv(output_dir / "wild_dev_results.csv", dev_rows)
    if final_rows:
        write_csv(output_dir / "wild_final_results.csv", final_rows)

    # 5. Aggregate metrics
    summary: Dict[str, Any] = {
        "device": str(device),
        "heif_support": HEIF_SUPPORT,
        "preprocessing": "Shared preprocessing.py (per-model, NO EXIF transpose): efficientnet=Resize(256)+CenterCrop(224), forensicnet=Resize(240)+CenterCrop(224), bilinear + ImageNet normalize",
        "weights_used": weights_used,
        "total_readable": len(records),
        "total_unreadable": len(unreadable),
        "formats": dict(fmt_counts),
        "split_counts": split_meta["counts"],
        "splits": {},
        "by_filter_status": {},
    }

    for split_name, srows in (("wild_dev", dev_rows), ("wild_final", final_rows)):
        summary["splits"][split_name] = {
            mid: summarize_group(srows, mid) for mid in MODEL_IDS
        }

    # Group by filter_status across wild_dev and overall (and totals only for wild_final)
    all_statuses = sorted(set(r["filter_status"] for r in rows))
    for st in all_statuses:
        summary["by_filter_status"][st] = {
            "overall": {
                mid: summarize_group([r for r in rows if r["filter_status"] == st], mid)
                for mid in MODEL_IDS
            },
            "wild_dev": {
                mid: summarize_group([r for r in dev_rows if r["filter_status"] == st], mid)
                for mid in MODEL_IDS
            },
            "wild_final_totals_only": {
                mid: summarize_group([r for r in final_rows if r["filter_status"] == st], mid)
                for mid in MODEL_IDS
            },
        }

    summary_path = output_dir / "wild_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # 6. Report (totals only for wild_final!)
    print("\n--- WILD_DEV RESULTS (safe for decisions) ---")
    for mid in MODEL_IDS:
        print_model_summary_block(MODEL_DISPLAY_NAMES[mid], summary["splits"]["wild_dev"][mid])

    if args.show_dev_rows and dev_rows:
        print("\n--- WILD_DEV PER-IMAGE TABLE ---")
        header = (
            f"{'filename':28s} {'filter':10s} {'src':18s} "
            f"{'EffNet':13s} {'P(AI)':>7s} | {'ForensicNet':13s} {'P(AI)':>7s}"
        )
        print(header)
        print("-" * len(header))
        for r in dev_rows:
            print(
                f"{r['filename']:28s} {r['filter_status']:10s} {r['source_hint'][:18]:18s} "
                f"{r['efficientnet_pred_label']:13s} {r['efficientnet_p_ai']:7.4f} | "
                f"{r['forensicnet_pred_label']:13s} {r['forensicnet_p_ai']:7.4f}"
            )

    print("\n--- WILD_FINAL RESULTS (TOTALS ONLY - HELD OUT) ---")
    for mid in MODEL_IDS:
        print_model_summary_block(MODEL_DISPLAY_NAMES[mid], summary["splits"]["wild_final"][mid])

    print("\n--- RESULTS BY FILTER STATUS (from wild_manifest.csv) ---")
    for st in all_statuses:
        print(f"\n[filter_status = {st}]")
        for mid in MODEL_IDS:
            print_model_summary_block(
                f"{MODEL_DISPLAY_NAMES[mid]} (wild_dev)",
                summary["by_filter_status"][st]["wild_dev"][mid],
            )
            print_model_summary_block(
                f"{MODEL_DISPLAY_NAMES[mid]} (wild_final totals)",
                summary["by_filter_status"][st]["wild_final_totals_only"][mid],
            )

    print("\n--- SAVED ARTIFACTS (all inside gitignored directory) ---")
    print(f"  Split file   : {split_path}")
    print(f"  Manifest CSV : {manifest_path}")
    print(f"  Dev CSV      : {output_dir / 'wild_dev_results.csv'}")
    print(f"  Final CSV    : {output_dir / 'wild_final_results.csv'}")
    print(f"  Unreadable   : {output_dir / 'wild_unreadable.csv'}")
    print(f"  Summary JSON : {summary_path}")


if __name__ == "__main__":
    main()
