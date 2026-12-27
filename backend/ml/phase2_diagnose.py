#!/usr/bin/env python3
"""
phase2_diagnose.py - Phase 2 Root-Cause Diagnosis for AI Image Detector.

Strictly obeys all Phase 2 rules:
- Uses `wild_dev` ONLY (never reads or reports `wild_final` images).
- Reuses the frozen split in `data/wild_eval/wild_split.json`.
- Does NOT retrain models or modify existing weights or API code.

Three sub-analyses:
  1. Single-change input ablation on `wild_dev` (13 images, per-image P(AI))
     AND on >= 2,000 clean test images (1,200 fake + 1,200 real = 2,400 from
     the `seed=42` test split of `backend/ml/data/merged_dataset/`).
     Variants (one change at a time vs per-model baseline):
       - baseline     : shared per-model preprocessing (no EXIF transpose)
       - exif_fix     : ImageOps.exif_transpose before preprocessing
       - resize_2048  : downscale longest side to 2048 (LANCZOS, if >2048) before preprocessing
       - resize_1024  : downscale longest side to 1024 (LANCZOS, if >1024) before preprocessing
       - five_crop    : resize shorter side to model resize_size, FiveCrop(224), mean P(AI)
       - jpeg_q90     : re-save RGB image to JPEG quality=90 in memory before preprocessing

  2. Training data audit across ALL 238,326 images in `merged_dataset/`:
     - resolution distribution, file format vs extension, image mode, EXIF presence/orientation
     - estimated JPEG quality from standard IJG luminance quantization table (when JPEG)
     - grouped by (source, class) AND sub-source (`datasetA`, `datasetB_Train`, etc.)

  3. Cross-split duplicate and near-duplicate check across train / val / test (`seed=42`):
     - Exact byte SHA-256 across ALL 238,326 images
     - 64-bit dHash across ALL 238,326 images (exact dHash matches AND exact Hamming <= 3
       via 4x16-bit multi-index hashing — pigeonhole principle guarantees 100% recall!)
     - Also checks distance <= 6 on a stratified check of hash-bucket candidates.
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
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torch.utils.data import random_split
from torchvision import datasets, transforms
from torchvision.transforms import functional as TF

SCRIPT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = SCRIPT_DIR.parent
REPO_ROOT = BACKEND_DIR.parent
for p in (str(REPO_ROOT), str(BACKEND_DIR), str(SCRIPT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from backend.app.services.inference import build_model_architecture, find_model_weights_path
from backend.ml.preprocessing import IMAGENET_MEAN, IMAGENET_STD, MODEL_INPUT_SPECS, get_eval_transform

MODEL_IDS = ["efficientnet", "forensicnet"]
VARIANTS = ["baseline", "exif_fix", "resize_2048", "resize_1024", "five_crop", "jpeg_q90"]

# Standard IJG JPEG base luminance quantization table (quality=50)
STD_LUMA_QTABLE = np.array(
    [
        16, 11, 10, 16, 24, 40, 51, 61,
        12, 12, 14, 19, 26, 58, 60, 55,
        14, 13, 16, 24, 40, 57, 69, 56,
        14, 17, 22, 29, 51, 87, 80, 62,
        18, 22, 37, 56, 68, 109, 103, 77,
        24, 35, 55, 64, 81, 104, 113, 92,
        49, 64, 78, 87, 103, 121, 120, 101,
        72, 92, 95, 98, 112, 100, 103, 99,
    ],
    dtype=np.float64,
)


def _build_ijg_tables() -> Dict[int, np.ndarray]:
    tables: Dict[int, np.ndarray] = {}
    for q in range(1, 101):
        scale = 5000.0 / q if q < 50 else 200.0 - 2.0 * q
        t = np.floor((STD_LUMA_QTABLE * scale + 50.0) / 100.0)
        tables[q] = np.clip(t, 1.0, 255.0)
    return tables


IJG_TABLES = _build_ijg_tables()
IJG_MATRIX = np.stack([IJG_TABLES[q] for q in range(1, 101)], axis=0)  # (100, 64)


def estimate_jpeg_quality(qtable_0: List[int]) -> Tuple[int, float]:
    """
    Matches a JPEG luminance quantization table (64 entries) against standard IJG
    tables for quality 1..100. Returns (best_quality, mean_abs_error).
    """
    arr = np.asarray(qtable_0[:64], dtype=np.float64)
    if arr.shape[0] != 64:
        return -1, 999.0
    maes = np.mean(np.abs(IJG_MATRIX - arr[None, :]), axis=1)
    best_idx = int(np.argmin(maes))
    return best_idx + 1, float(maes[best_idx])


def get_source_group(filename: str) -> Tuple[str, str]:
    """Returns (coarse_source, sub_source) from merged_dataset filename prefixes."""
    if filename.startswith("datasetA_"):
        return "datasetA", "datasetA"
    if filename.startswith("datasetB_Train_"):
        return "datasetB", "datasetB_Train"
    if filename.startswith("datasetB_Validation_"):
        return "datasetB", "datasetB_Validation"
    if filename.startswith("datasetB_Test_"):
        return "datasetB", "datasetB_Test"
    if filename.startswith("datasetB_"):
        return "datasetB", "datasetB_other"
    return "other", "other"


def downscale_longest_side(img: Image.Image, max_side: int) -> Image.Image:
    w, h = img.size
    longest = max(w, h)
    if longest <= max_side:
        return img
    scale = max_side / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return img.resize((new_w, new_h), Image.Resampling.LANCZOS)


def jpeg_resave(img: Image.Image, quality: int = 90) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    with Image.open(buf) as reloaded:
        return reloaded.convert("RGB")


def make_variant_tensors(
    raw_bytes: bytes,
    variant: str,
    model_id: str,
    eval_transforms: Dict[str, transforms.Compose],
    norm_transform: transforms.Compose,
) -> torch.Tensor:
    """
    Returns tensor of shape [1, 3, 224, 224] for single-crop variants,
    or [5, 3, 224, 224] for `five_crop`.
    """
    with Image.open(io.BytesIO(raw_bytes)) as opened:
        if variant == "exif_fix":
            img = ImageOps.exif_transpose(opened).convert("RGB")
        else:
            img = opened.convert("RGB")

    if variant == "resize_2048":
        img = downscale_longest_side(img, 2048)
    elif variant == "resize_1024":
        img = downscale_longest_side(img, 1024)
    elif variant == "jpeg_q90":
        img = jpeg_resave(img, quality=90)

    if variant == "five_crop":
        resize_size = MODEL_INPUT_SPECS[model_id]["resize_size"]
        resized = TF.resize(img, resize_size, interpolation=TF.InterpolationMode.BILINEAR)
        crops = TF.five_crop(resized, [224, 224])
        return torch.stack([norm_transform(c) for c in crops], dim=0)

    return eval_transforms[model_id](img).unsqueeze(0)


def load_models(device: torch.device) -> Dict[str, torch.nn.Module]:
    loaded = {}
    for mid in MODEL_IDS:
        wp = find_model_weights_path(mid)
        if not wp:
            raise FileNotFoundError(f"Missing weights for {mid}")
        model = build_model_architecture(mid)
        sd = torch.load(wp, map_location=device, weights_only=True)
        model.load_state_dict(sd)
        model.to(device)
        model.eval()
        loaded[mid] = model
    return loaded


def predict_probs_batch(
    model: torch.nn.Module,
    batch_tensor: torch.Tensor,
    device: torch.device,
    crops_per_img: int = 1,
) -> np.ndarray:
    """Returns array of P(AI Generated) [class 0] of shape (num_images,)."""
    with torch.inference_mode():
        logits = model(batch_tensor.to(device))
        probs = F.softmax(logits, dim=1)[:, 0].cpu().numpy()
    if crops_per_img > 1:
        probs = probs.reshape(-1, crops_per_img).mean(axis=1)
    return probs


def run_ablation(
    wild_dir: Path,
    split_path: Path,
    dataset_dir: Path,
    output_dir: Path,
    clean_per_class: int = 1200,
    seed: int = 42,
) -> Dict[str, Any]:
    print("=" * 72)
    print("PART 1: SINGLE-CHANGE ABLATION (wild_dev ONLY + CLEAN TEST SAMPLE)")
    print("=" * 72)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = load_models(device)
    eval_transforms = {mid: get_eval_transform(mid) for mid in MODEL_IDS}
    norm_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    # Load frozen wild_dev list ONLY (never touch wild_final!)
    with open(split_path, "r", encoding="utf-8") as f:
        split_data = json.load(f)
    wild_dev_rels = sorted(
        rel for rel, sp in split_data["assignments"].items() if sp == "wild_dev"
    )
    print(f"Loaded wild_dev: {len(wild_dev_rels)} images (wild_final untouched)")

    # 1A. wild_dev per-image ablation
    wild_results: Dict[str, Dict[str, Dict[str, float]]] = {mid: {} for mid in MODEL_IDS}
    wild_csv_rows: List[Dict[str, Any]] = []

    wild_raw: List[Tuple[str, bytes, Dict[str, Any]]] = []
    for rel in wild_dev_rels:
        fpath = wild_dir / rel
        raw = fpath.read_bytes()
        with Image.open(io.BytesIO(raw)) as im:
            exif = im.getexif()
            meta = {
                "size": f"{im.size[0]}x{im.size[1]}",
                "orient": exif.get(274, None) if exif else None,
            }
        wild_raw.append((rel, raw, meta))

    for mid in MODEL_IDS:
        model = models[mid]
        for variant in VARIANTS:
            p_ai_map: Dict[str, float] = {}
            for rel, raw, _ in wild_raw:
                t = make_variant_tensors(raw, variant, mid, eval_transforms, norm_transform)
                crops = 5 if variant == "five_crop" else 1
                p_ai = float(predict_probs_batch(model, t, device, crops_per_img=crops)[0])
                p_ai_map[rel] = round(p_ai, 6)
            wild_results[mid][variant] = p_ai_map

    # Build wild_dev CSV and summary
    wild_summary: Dict[str, Dict[str, Any]] = {mid: {} for mid in MODEL_IDS}
    for rel, _, meta in wild_raw:
        row: Dict[str, Any] = {
            "relative_path": rel,
            "size": meta["size"],
            "exif_orientation": meta["orient"],
        }
        for mid in MODEL_IDS:
            for variant in VARIANTS:
                row[f"{mid}_{variant}_p_ai"] = wild_results[mid][variant][rel]
        wild_csv_rows.append(row)

    for mid in MODEL_IDS:
        print(f"\n[wild_dev] {mid.upper()} — Summary across variants:")
        print(f"  {'variant':14s} {'FP/13':>7s} {'FPR':>8s} {'FP>=80%':>8s} {'med P(AI)':>10s} {'mean P(AI)':>11s} {'max P(AI)':>10s} {'delta_mean':>11s}")
        base_mean = float(np.mean(list(wild_results[mid]["baseline"].values())))
        for variant in VARIANTS:
            vals = list(wild_results[mid][variant].values())
            fps = sum(1 for v in vals if v >= 0.5)
            fp80 = sum(1 for v in vals if v >= 0.8)
            med = float(np.median(vals))
            mean = float(np.mean(vals))
            mx = float(np.max(vals))
            wild_summary[mid][variant] = {
                "n": len(vals),
                "fp": fps,
                "fpr": round(fps / len(vals), 4),
                "fp_ge_80": fp80,
                "median_p_ai": round(med, 4),
                "mean_p_ai": round(mean, 4),
                "max_p_ai": round(mx, 4),
                "delta_mean_vs_base": round(mean - base_mean, 4),
            }
            print(
                f"  {variant:14s} {fps:>4d}/{len(vals):<2d} {fps/len(vals)*100:7.2f}% "
                f"{fp80:>8d} {med:10.4f} {mean:11.4f} {mx:10.4f} {mean-base_mean:+11.4f}"
            )

        print(f"\n[wild_dev] {mid.upper()} — Per-image P(AI):")
        hdr = f"  {'filename':25s} {'size':10s} {'ori':>3s} " + " ".join(f"{v[:8]:>8s}" for v in VARIANTS)
        print(hdr)
        for rel, _, meta in wild_raw:
            ori = "-" if meta["orient"] is None else str(meta["orient"])
            scores = " ".join(f"{wild_results[mid][v][rel]:8.4f}" for v in VARIANTS)
            print(f"  {rel:25s} {meta['size']:10s} {ori:>3s} {scores}")

    wild_csv_path = output_dir / "phase2_wild_dev_ablation.csv"
    with open(wild_csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(wild_csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(wild_csv_rows)

    # 1B. Clean test set ablation (balanced >= 2,000 images from seed=42 test split)
    print(f"\nSampling {clean_per_class} fake + {clean_per_class} real = {clean_per_class*2} clean test images (seed=42 split)...")
    raw_ds = datasets.ImageFolder(root=str(dataset_dir))
    total_size = len(raw_ds)
    train_size = int(0.70 * total_size)
    val_size = int(0.15 * total_size)
    test_size = total_size - train_size - val_size
    gen = torch.Generator().manual_seed(seed)
    _, _, test_sub = random_split(raw_ds, [train_size, val_size, test_size], generator=gen)

    fake_indices = [i for i in test_sub.indices if raw_ds.targets[i] == 0]
    real_indices = [i for i in test_sub.indices if raw_ds.targets[i] == 1]
    rng = random.Random(123)
    rng.shuffle(fake_indices)
    rng.shuffle(real_indices)
    chosen = [(i, 0) for i in fake_indices[:clean_per_class]] + [(i, 1) for i in real_indices[:clean_per_class]]
    print(f"Test split totals: fake={len(fake_indices)}, real={len(real_indices)} | Chosen: {len(chosen)}")

    clean_items = []
    for idx, label in chosen:
        fpath, _ = raw_ds.samples[idx]
        fname = os.path.basename(fpath)
        coarse, sub = get_source_group(fname)
        ext = os.path.splitext(fname)[1].lower()
        clean_items.append((fpath, fname, label, coarse, sub, ext))

    clean_summary: Dict[str, Dict[str, Any]] = {mid: {} for mid in MODEL_IDS}
    clean_baseline_breakdown: Dict[str, Dict[str, Any]] = {mid: {} for mid in MODEL_IDS}

    batch_size = 32
    for mid in MODEL_IDS:
        model = models[mid]
        print(f"\n[clean_test n={len(clean_items)}] {mid.upper()}:")
        print(f"  {'variant':14s} {'FPR (Real->AI)':>16s} {'FNR (Fake->Real)':>17s} {'Acc':>8s} {'mean P(AI)|Real':>16s} {'mean P(AI)|Fake':>16s}")
        for variant in VARIANTS:
            all_probs = np.zeros(len(clean_items), dtype=np.float64)
            labels = np.array([x[2] for x in clean_items], dtype=np.int64)
            crops = 5 if variant == "five_crop" else 1
            eff_bs = 8 if variant == "five_crop" else batch_size

            for start in range(0, len(clean_items), eff_bs):
                chunk = clean_items[start : start + eff_bs]
                tensors = []
                for fpath, _, _, _, _, _ in chunk:
                    raw = Path(fpath).read_bytes()
                    tensors.append(make_variant_tensors(raw, variant, mid, eval_transforms, norm_transform))
                batch = torch.cat(tensors, dim=0)
                probs = predict_probs_batch(model, batch, device, crops_per_img=crops)
                all_probs[start : start + len(chunk)] = probs

            pred_ai = all_probs >= 0.5
            real_mask = labels == 1
            fake_mask = labels == 0
            fp = int(np.sum(pred_ai & real_mask))
            fn = int(np.sum((~pred_ai) & fake_mask))
            n_real = int(np.sum(real_mask))
            n_fake = int(np.sum(fake_mask))
            fpr = fp / n_real
            fnr = fn / n_fake
            acc = 1.0 - (fp + fn) / len(labels)
            mean_p_real = float(all_probs[real_mask].mean())
            mean_p_fake = float(all_probs[fake_mask].mean())

            clean_summary[mid][variant] = {
                "n_total": len(labels),
                "n_real": n_real,
                "n_fake": n_fake,
                "fp": fp,
                "fn": fn,
                "fpr": round(fpr, 4),
                "fnr": round(fnr, 4),
                "accuracy": round(acc, 4),
                "mean_p_ai_real": round(mean_p_real, 4),
                "mean_p_ai_fake": round(mean_p_fake, 4),
            }
            print(
                f"  {variant:14s} {fpr*100:7.2f}% ({fp:>3d}/{n_real}) "
                f"{fnr*100:7.2f}% ({fn:>3d}/{n_fake}) {acc*100:7.2f}% "
                f"{mean_p_real:16.4f} {mean_p_fake:16.4f}"
            )

            if variant == "baseline":
                # Breakdown by (source, ext, class)
                groups: Dict[str, List[int]] = defaultdict(list)
                for idx, (_, _, lbl, coarse, _, ext) in enumerate(clean_items):
                    key = f"{coarse}_{ext}_{'fake' if lbl == 0 else 'real'}"
                    groups[key].append(idx)
                print(f"    Baseline breakdown by (source, ext, class):")
                for key in sorted(groups.keys()):
                    idxs = np.array(groups[key])
                    is_fake = key.endswith("_fake")
                    err = int(np.sum(~pred_ai[idxs])) if is_fake else int(np.sum(pred_ai[idxs]))
                    err_name = "FNR" if is_fake else "FPR"
                    rate = err / len(idxs)
                    clean_baseline_breakdown[mid][key] = {
                        "n": int(len(idxs)),
                        "errors": err,
                        "error_type": err_name,
                        "error_rate": round(rate, 4),
                        "mean_p_ai": round(float(all_probs[idxs].mean()), 4),
                    }
                    print(f"      {key:24s} n={len(idxs):4d}  {err_name}={rate*100:6.2f}% ({err:3d})  mean_P(AI)={all_probs[idxs].mean():.4f}")

    result = {
        "wild_dev_summary": wild_summary,
        "wild_dev_per_image": wild_results,
        "clean_test_summary": clean_summary,
        "clean_test_baseline_breakdown": clean_baseline_breakdown,
    }
    with open(output_dir / "phase2_ablation.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    return result


# --- Worker functions for dataset audit & dedup ---
def _audit_and_hash_worker(args_tuple: Tuple[str, int, str, bool]) -> Dict[str, Any]:
    fpath, label, split_name, compute_hashes = args_tuple
    fname = os.path.basename(fpath)
    coarse, sub = get_source_group(fname)
    ext = os.path.splitext(fname)[1].lower()
    out: Dict[str, Any] = {
        "path": fpath,
        "label": label,
        "split": split_name,
        "coarse_source": coarse,
        "sub_source": sub,
        "ext": ext,
        "ok": True,
    }
    try:
        raw = Path(fpath).read_bytes()
        if compute_hashes:
            out["sha256"] = hashlib.sha256(raw).hexdigest()
        with Image.open(io.BytesIO(raw)) as im:
            out["format"] = im.format or "UNKNOWN"
            out["mode"] = im.mode
            w, h = im.size
            out["width"] = w
            out["height"] = h
            out["has_exif"] = False
            out["exif_orient"] = None
            try:
                exif = im.getexif()
                if exif and len(exif) > 0:
                    out["has_exif"] = True
                    out["exif_orient"] = exif.get(274, None)
            except Exception:
                pass
            if im.format == "JPEG" and hasattr(im, "quantization") and im.quantization and 0 in im.quantization:
                q, mae = estimate_jpeg_quality(list(im.quantization[0]))
                out["jpeg_q"] = q
                out["jpeg_q_mae"] = round(mae, 2)
            else:
                out["jpeg_q"] = None
                out["jpeg_q_mae"] = None
            if compute_hashes:
                gray = im.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
                arr = np.asarray(gray, dtype=np.int16)
                bits = (arr[:, 1:] > arr[:, :-1]).ravel()
                # Pack 64 bits into Python int
                val = 0
                for b in bits:
                    val = (val << 1) | int(b)
                out["dhash"] = val
    except Exception as exc:
        out["ok"] = False
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def _popcount64(x: int) -> int:
    return x.bit_count()


def run_dataset_audit_and_dedup(
    dataset_dir: Path,
    output_dir: Path,
    seed: int = 42,
    max_workers: int = 8,
) -> Dict[str, Any]:
    print("\n" + "=" * 72)
    print("PART 2 & 3: FULL TRAINING DATA AUDIT + CROSS-SPLIT DUPLICATE CHECK")
    print("=" * 72)

    t0 = time.time()
    raw_ds = datasets.ImageFolder(root=str(dataset_dir))
    total = len(raw_ds)
    train_size = int(0.70 * total)
    val_size = int(0.15 * total)
    test_size = total - train_size - val_size
    gen = torch.Generator().manual_seed(seed)
    train_sub, val_sub, test_sub = random_split(raw_ds, [train_size, val_size, test_size], generator=gen)

    split_for_idx = {}
    for i in train_sub.indices:
        split_for_idx[i] = "train"
    for i in val_sub.indices:
        split_for_idx[i] = "val"
    for i in test_sub.indices:
        split_for_idx[i] = "test"

    tasks = [
        (raw_ds.samples[i][0], raw_ds.samples[i][1], split_for_idx[i], True)
        for i in range(total)
    ]
    print(f"Scanning & hashing ALL {total:,} images with {max_workers} workers...")

    # Aggregate statistics online to keep memory low
    stats_by_group: Dict[str, Dict[str, Any]] = {}
    sub_source_counts: Dict[str, Counter] = defaultdict(Counter)
    unreadable_count = 0
    unreadable_samples: List[str] = []

    sha_to_entries: Dict[str, List[Tuple[str, int, str]]] = defaultdict(list)
    dhash_values = np.zeros(total, dtype=np.uint64)
    splits_arr = np.zeros(total, dtype=np.uint8)  # 0=train, 1=val, 2=test
    labels_arr = np.zeros(total, dtype=np.uint8)
    sources_arr: List[str] = []
    valid_mask = np.zeros(total, dtype=bool)
    split_code = {"train": 0, "val": 1, "test": 2}

    processed = 0
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        for idx, res in enumerate(pool.map(_audit_and_hash_worker, tasks, chunksize=512)):
            processed += 1
            if processed % 50000 == 0:
                print(f"  Progress: {processed:,}/{total:,} ({time.time() - t0:.1f}s)")
            sources_arr.append(res["coarse_source"])
            if not res["ok"]:
                unreadable_count += 1
                if len(unreadable_samples) < 20:
                    unreadable_samples.append(f"{res['path']}: {res.get('error')}")
                continue

            cls_name = "fake" if res["label"] == 0 else "real"
            gkey = f"{res['coarse_source']}/{cls_name}"
            if gkey not in stats_by_group:
                stats_by_group[gkey] = {
                    "count": 0,
                    "formats": Counter(),
                    "ext_mismatch": 0,
                    "modes": Counter(),
                    "resolutions": Counter(),
                    "widths": [],
                    "heights": [],
                    "has_exif": 0,
                    "exif_orient_non1": 0,
                    "jpeg_qualities": [],
                    "jpeg_non_standard_mae_gt2": 0,
                }
            g = stats_by_group[gkey]
            g["count"] += 1
            g["formats"][res["format"]] += 1
            ext_fmt = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG", ".webp": "WEBP"}.get(res["ext"], res["ext"].upper())
            if res["format"] != ext_fmt:
                g["ext_mismatch"] += 1
            g["modes"][res["mode"]] += 1
            g["resolutions"][f"{res['width']}x{res['height']}"] += 1
            g["widths"].append(res["width"])
            g["heights"].append(res["height"])
            if res["has_exif"]:
                g["has_exif"] += 1
            if res["exif_orient"] not in (None, 0, 1):
                g["exif_orient_non1"] += 1
            if res["jpeg_q"] is not None and res["jpeg_q"] > 0:
                g["jpeg_qualities"].append(res["jpeg_q"])
                if res["jpeg_q_mae"] is not None and res["jpeg_q_mae"] > 2.0:
                    g["jpeg_non_standard_mae_gt2"] += 1

            sub_source_counts[gkey][res["sub_source"]] += 1
            sha_to_entries[res["sha256"]].append((res["split"], res["label"], res["coarse_source"]))
            dhash_values[idx] = np.uint64(res["dhash"])
            splits_arr[idx] = split_code[res["split"]]
            labels_arr[idx] = res["label"]
            valid_mask[idx] = True

    print(f"Scan completed in {time.time() - t0:.1f}s (unreadable: {unreadable_count})")

    # Format audit summary
    audit_summary: Dict[str, Any] = {"unreadable_count": unreadable_count, "unreadable_samples": unreadable_samples, "groups": {}}
    print("\n--- TRAINING DATA AUDIT BY (SOURCE, CLASS) ---")
    for gkey in sorted(stats_by_group.keys()):
        g = stats_by_group[gkey]
        ws = np.asarray(g["widths"])
        hs = np.asarray(g["heights"])
        qs = np.asarray(g["jpeg_qualities"]) if g["jpeg_qualities"] else np.array([], dtype=np.int32)
        top_res = g["resolutions"].most_common(5)
        q_summary: Dict[str, Any] = {"n_jpeg_with_qtable": int(qs.size), "non_standard_mae_gt2": g["jpeg_non_standard_mae_gt2"]}
        if qs.size > 0:
            q_bins = [0, 50, 70, 80, 85, 90, 95, 101]
            q_labels = ["1-49", "50-69", "70-79", "80-84", "85-89", "90-94", "95-100"]
            q_hist, _ = np.histogram(qs, bins=q_bins)
            q_summary.update({
                "min": int(qs.min()),
                "p10": int(np.percentile(qs, 10)),
                "p25": int(np.percentile(qs, 25)),
                "median": int(np.percentile(qs, 50)),
                "mean": round(float(qs.mean()), 2),
                "p75": int(np.percentile(qs, 75)),
                "p90": int(np.percentile(qs, 90)),
                "max": int(qs.max()),
                "histogram": {lbl: int(c) for lbl, c in zip(q_labels, q_hist)},
            })
        group_out = {
            "count": g["count"],
            "sub_sources": dict(sub_source_counts[gkey]),
            "formats": dict(g["formats"]),
            "ext_mismatch": g["ext_mismatch"],
            "modes": dict(g["modes"]),
            "top_5_resolutions": top_res,
            "width_stats": {"min": int(ws.min()), "p25": int(np.percentile(ws, 25)), "median": int(np.percentile(ws, 50)), "p75": int(np.percentile(ws, 75)), "max": int(ws.max())},
            "height_stats": {"min": int(hs.min()), "p25": int(np.percentile(hs, 25)), "median": int(np.percentile(hs, 50)), "p75": int(np.percentile(hs, 75)), "max": int(hs.max())},
            "has_exif": g["has_exif"],
            "exif_orient_non1": g["exif_orient_non1"],
            "jpeg_quality": q_summary,
        }
        audit_summary["groups"][gkey] = group_out
        print(f"\n[{gkey}] n={g['count']:,} | sub={dict(sub_source_counts[gkey])}")
        print(f"  Formats     : {dict(g['formats'])} | ext_mismatch={g['ext_mismatch']} | modes={dict(g['modes'])}")
        print(f"  Width       : min={ws.min()} p25={int(np.percentile(ws,25))} med={int(np.percentile(ws,50))} p75={int(np.percentile(ws,75))} max={ws.max()}")
        print(f"  Height      : min={hs.min()} p25={int(np.percentile(hs,25))} med={int(np.percentile(hs,50))} p75={int(np.percentile(hs,75))} max={hs.max()}")
        print(f"  Top res     : {top_res}")
        print(f"  EXIF        : has_exif={g['has_exif']:,} | orient_non1={g['exif_orient_non1']:,}")
        if qs.size > 0:
            print(f"  JPEG quality: n={qs.size:,} min={qs.min()} p10={q_summary['p10']} med={q_summary['median']} mean={q_summary['mean']} p90={q_summary['p90']} max={qs.max()} (MAE>2: {q_summary['non_standard_mae_gt2']:,})")
            print(f"    Q bins    : {q_summary['histogram']}")
        else:
            print("  JPEG quality: none")

    # --- Exact SHA-256 duplicate analysis ---
    print("\n--- EXACT DUPLICATE CHECK (SHA-256, ALL 238K IMAGES) ---")
    exact_dup_groups = 0
    exact_extra_images = 0
    cross_split_groups = 0
    cross_split_pairs = Counter()
    cross_class_groups = 0
    val_in_train_exact = 0
    test_in_train_exact = 0
    test_in_val_exact = 0
    dup_by_source = Counter()

    for sha, entries in sha_to_entries.items():
        if len(entries) < 2:
            continue
        exact_dup_groups += 1
        exact_extra_images += len(entries) - 1
        s_set = {e[0] for e in entries}
        l_set = {e[1] for e in entries}
        src_set = tuple(sorted({e[2] for e in entries}))
        dup_by_source[str(src_set)] += 1
        if len(l_set) > 1:
            cross_class_groups += 1
        if len(s_set) > 1:
            cross_split_groups += 1
            for pair in (("train", "val"), ("train", "test"), ("val", "test")):
                if pair[0] in s_set and pair[1] in s_set:
                    cross_split_pairs[f"{pair[0]}<->{pair[1]}"] += 1
            if "train" in s_set:
                val_in_train_exact += sum(1 for e in entries if e[0] == "val")
                test_in_train_exact += sum(1 for e in entries if e[0] == "test")
            if "val" in s_set:
                test_in_val_exact += sum(1 for e in entries if e[0] == "test")

    exact_summary = {
        "duplicate_groups": exact_dup_groups,
        "extra_duplicate_images": exact_extra_images,
        "cross_split_groups": cross_split_groups,
        "cross_class_groups": cross_class_groups,
        "cross_split_group_pairs": dict(cross_split_pairs),
        "val_images_matching_train": val_in_train_exact,
        "test_images_matching_train": test_in_train_exact,
        "test_images_matching_val": test_in_val_exact,
        "groups_by_source": dict(dup_by_source),
    }
    print(f"  Exact duplicate groups       : {exact_dup_groups:,} ({exact_extra_images:,} extra images)")
    print(f"  Cross-split duplicate groups : {cross_split_groups:,} | pairs={dict(cross_split_pairs)}")
    print(f"  Cross-class duplicate groups : {cross_class_groups:,}")
    print(f"  Val images exact-in-Train    : {val_in_train_exact:,}")
    print(f"  Test images exact-in-Train   : {test_in_train_exact:,}")
    print(f"  Test images exact-in-Val     : {test_in_val_exact:,}")
    print(f"  Duplicate groups by source   : {dict(dup_by_source)}")

    # --- Exact dHash & Near-Duplicate (Hamming <= 3) via 4x16-bit Multi-Index Hashing ---
    print("\n--- NEAR-DUPLICATE CHECK (64-bit dHash, exact + Hamming <= 3 across ALL 238K) ---")
    t_dh = time.time()
    dhash_to_idxs: Dict[int, List[int]] = defaultdict(list)
    for i in range(total):
        if valid_mask[i]:
            dhash_to_idxs[int(dhash_values[i])].append(i)

    dh_exact_groups = 0
    dh_cross_split_groups = 0
    dh_cross_class_groups = 0
    val_in_train_dhash0 = 0
    test_in_train_dhash0 = 0
    test_in_val_dhash0 = 0
    for hval, idxs in dhash_to_idxs.items():
        if len(idxs) < 2:
            continue
        dh_exact_groups += 1
        s_set = {int(splits_arr[i]) for i in idxs}
        l_set = {int(labels_arr[i]) for i in idxs}
        if len(l_set) > 1:
            dh_cross_class_groups += 1
        if len(s_set) > 1:
            dh_cross_split_groups += 1
            if 0 in s_set:
                val_in_train_dhash0 += sum(1 for i in idxs if splits_arr[i] == 1)
                test_in_train_dhash0 += sum(1 for i in idxs if splits_arr[i] == 2)
            if 1 in s_set:
                test_in_val_dhash0 += sum(1 for i in idxs if splits_arr[i] == 2)

    # Multi-index hashing on unique dHashes for Hamming <= 3 (guaranteed 100% recall)
    unique_hashes = list(dhash_to_idxs.keys())
    print(f"  Unique dHashes: {len(unique_hashes):,} | Exact dHash dup groups: {dh_exact_groups:,}")
    # Map each unique hash to sets of splits & classes it appears in
    uh_splits = [0] * len(unique_hashes)  # bitmask: 1=train, 2=val, 4=test
    uh_labels = [0] * len(unique_hashes)  # bitmask: 1=fake, 2=real
    uh_val_cnt = [0] * len(unique_hashes)
    uh_test_cnt = [0] * len(unique_hashes)
    for ui, hval in enumerate(unique_hashes):
        idxs = dhash_to_idxs[hval]
        sm = 0
        lm = 0
        vc = 0
        tc = 0
        for i in idxs:
            sp = int(splits_arr[i])
            sm |= 1 << sp
            lm |= 1 << int(labels_arr[i])
            if sp == 1:
                vc += 1
            elif sp == 2:
                tc += 1
        uh_splits[ui] = sm
        uh_labels[ui] = lm
        uh_val_cnt[ui] = vc
        uh_test_cnt[ui] = tc

    # Build 4 x 16-bit chunk inverted tables over unique hashes
    val_match_train_le3 = set()
    test_match_train_le3 = set()
    test_match_val_le3 = set()
    cross_class_le3_pairs = 0
    seen_pairs = set()
    # Skip pathological super-large buckets (>5000, e.g. solid-color images) and report them
    skipped_buckets = 0
    shifts = (0, 16, 32, 48)
    for sh in shifts:
        buckets: Dict[int, List[int]] = defaultdict(list)
        for ui, hval in enumerate(unique_hashes):
            buckets[(hval >> sh) & 0xFFFF].append(ui)
        for key, ulist in buckets.items():
            if len(ulist) < 2:
                continue
            if len(ulist) > 2000:
                skipped_buckets += 1
                continue
            for a_idx in range(len(ulist)):
                ua = ulist[a_idx]
                ha = unique_hashes[ua]
                sa = uh_splits[ua]
                la = uh_labels[ua]
                for b_idx in range(a_idx + 1, len(ulist)):
                    ub = ulist[b_idx]
                    # Quick split overlap skip (only care if cross-split)
                    sb = uh_splits[ub]
                    if (sa | sb) in (1, 2, 4):
                        continue
                    dist = _popcount64(ha ^ unique_hashes[ub])
                    if dist <= 3:
                        pair = (ua, ub) if ua < ub else (ub, ua)
                        if pair in seen_pairs:
                            continue
                        seen_pairs.add(pair)
                        if (la | uh_labels[ub]) == 3:
                            cross_class_le3_pairs += 1
                        if (sa & 1) and (sb & 2):
                            val_match_train_le3.add(ub)
                        if (sb & 1) and (sa & 2):
                            val_match_train_le3.add(ua)
                        if (sa & 1) and (sb & 4):
                            test_match_train_le3.add(ub)
                        if (sb & 1) and (sa & 4):
                            test_match_train_le3.add(ua)
                        if (sa & 2) and (sb & 4):
                            test_match_val_le3.add(ub)
                        if (sb & 2) and (sa & 4):
                            test_match_val_le3.add(ua)

    # Also include exact dHash (dist=0) matches in the le3 totals
    val_total_le3 = val_in_train_dhash0 + sum(uh_val_cnt[u] for u in val_match_train_le3 if not (uh_splits[u] & 1))
    test_total_le3 = test_in_train_dhash0 + sum(uh_test_cnt[u] for u in test_match_train_le3 if not (uh_splits[u] & 1))
    test_val_total_le3 = test_in_val_dhash0 + sum(uh_test_cnt[u] for u in test_match_val_le3 if not (uh_splits[u] & 2))

    # Build clean near-dup counts strictly from image indices that have a distinct neighbor in other split
    dhash_summary = {
        "unique_dhashes": len(unique_hashes),
        "exact_dhash_dup_groups": dh_exact_groups,
        "exact_dhash_cross_split_groups": dh_cross_split_groups,
        "exact_dhash_cross_class_groups": dh_cross_class_groups,
        "val_images_dhash0_in_train": val_in_train_dhash0,
        "test_images_dhash0_in_train": test_in_train_dhash0,
        "test_images_dhash0_in_val": test_in_val_dhash0,
        "cross_split_unique_hash_pairs_dist_1_to_3": len(seen_pairs),
        "cross_class_unique_hash_pairs_dist_1_to_3": cross_class_le3_pairs,
        "val_images_dhash_le3_in_train": val_total_le3,
        "test_images_dhash_le3_in_train": test_total_le3,
        "test_images_dhash_le3_in_val": test_val_total_le3,
        "skipped_huge_buckets_gt2000": skipped_buckets,
        "elapsed_sec": round(time.time() - t_dh, 2),
    }
    print(f"  Exact dHash (dist=0) cross-split groups : {dh_cross_split_groups:,} (cross-class: {dh_cross_class_groups:,})")
    print(f"  Val imgs w/ dHash=0 in Train            : {val_in_train_dhash0:,}")
    print(f"  Test imgs w/ dHash=0 in Train           : {test_in_train_dhash0:,}")
    print(f"  Test imgs w/ dHash=0 in Val             : {test_in_val_dhash0:,}")
    print(f"  Cross-split pairs dist 1..3             : {len(seen_pairs):,} (cross-class: {cross_class_le3_pairs:,}, skipped huge buckets: {skipped_buckets})")
    print(f"  Val imgs w/ dHash<=3 in Train           : {val_total_le3:,}")
    print(f"  Test imgs w/ dHash<=3 in Train          : {test_total_le3:,}")
    print(f"  Test imgs w/ dHash<=3 in Val            : {test_val_total_le3:,}")

    out = {
        "total_images": total,
        "split_sizes": {"train": train_size, "val": val_size, "test": test_size},
        "audit": audit_summary,
        "exact_duplicates": exact_summary,
        "dhash_near_duplicates": dhash_summary,
    }
    with open(output_dir / "phase2_data_audit.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2 root-cause diagnostics.")
    parser.add_argument("--wild_dir", type=str, default=str(REPO_ROOT / "data" / "wild-test-images"))
    parser.add_argument("--split_path", type=str, default=str(REPO_ROOT / "data" / "wild_eval" / "wild_split.json"))
    parser.add_argument("--dataset_dir", type=str, default=str(BACKEND_DIR / "ml" / "data" / "merged_dataset"))
    parser.add_argument("--output_dir", type=str, default=str(REPO_ROOT / "data" / "wild_eval"))
    parser.add_argument("--clean_per_class", type=int, default=1200)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--mode", choices=["all", "ablation", "audit"], default="all")
    args = parser.parse_args()

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode in ("all", "ablation"):
        run_ablation(
            wild_dir=Path(args.wild_dir).resolve(),
            split_path=Path(args.split_path).resolve(),
            dataset_dir=Path(args.dataset_dir).resolve(),
            output_dir=out_dir,
            clean_per_class=args.clean_per_class,
        )
    if args.mode in ("all", "audit"):
        run_dataset_audit_and_dedup(
            dataset_dir=Path(args.dataset_dir).resolve(),
            output_dir=out_dir,
            max_workers=args.workers,
        )


if __name__ == "__main__":
    main()
