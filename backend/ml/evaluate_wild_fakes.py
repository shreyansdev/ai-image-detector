#!/usr/bin/env python3
"""
evaluate_wild_fakes.py - Real-world AI-generated test set scan, frozen split, and fake_dev evaluation.

Rules enforced:
- Never modifies or renames files in the wild fake directory.
- Never trains on wild images or touches `wild_final`.
- Creates `data/wild_eval/wild_fakes_split.json` ONCE (`seed=42`, near-duplicates kept together).
- Evaluates ALL FOUR models on `fake_dev` ONLY (never runs inference on `fake_final`).
- Uses each model's own shared preprocessing from `backend/ml/preprocessing.py`.
- Does not guess generators from filenames.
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
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps, UnidentifiedImageError
from scipy.fftpack import dct

HEIF_SUPPORT = False
try:
    import pillow_heif

    pillow_heif.register_heif_opener()
    HEIF_SUPPORT = True
except ImportError:
    HEIF_SUPPORT = False

SCRIPT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = SCRIPT_DIR.parent
REPO_ROOT = BACKEND_DIR.parent
for p in (str(REPO_ROOT), str(BACKEND_DIR), str(SCRIPT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from backend.app.services.inference import build_model_architecture
from backend.ml.preprocessing import preprocess_image_bytes

IGNORED_FILENAMES = {".DS_Store", "Thumbs.db", "desktop.ini"}
HEIF_EXTENSIONS = {".heic", ".heif", ".hif"}

MODEL_SPECS = [
    ("eff_old", "EfficientNet-B0 (old)", "efficientnet", "best_efficientnet_b0.pth"),
    ("eff_v2data", "EfficientNet-B0 (_v2data)", "efficientnet", "best_efficientnet_b0_v2data.pth"),
    ("fn_old", "ForensicNet (old)", "forensicnet", "best_forensicnet.pth"),
    ("fn_v2data", "ForensicNet (_v2data)", "forensicnet", "best_forensicnet_v2data.pth"),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_phash(img: Image.Image, hash_size: int = 8, highfreq_factor: int = 4) -> np.ndarray:
    sz = hash_size * highfreq_factor
    gray = ImageOps.exif_transpose(img).convert("L").resize((sz, sz), Image.Resampling.LANCZOS)
    arr = np.asarray(gray, dtype=np.float64)
    d = dct(dct(arr, axis=0, norm="ortho"), axis=1, norm="ortho")[:hash_size, :hash_size]
    return (d > np.median(d.ravel()[1:])).ravel().astype(np.uint8)


def compute_dhash(img: Image.Image, hash_size: int = 8) -> np.ndarray:
    gray = ImageOps.exif_transpose(img).convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    arr = np.asarray(gray, dtype=np.float64)
    return (arr[:, 1:] > arr[:, :-1]).ravel().astype(np.uint8)


def bits_to_hex(bits: np.ndarray) -> str:
    return np.packbits(bits).tobytes().hex()


def hex_to_bits(hex_str: str) -> np.ndarray:
    return np.unpackbits(np.frombuffer(bytes.fromhex(hex_str), dtype=np.uint8))


def resolution_bucket(w: int, h: int) -> str:
    longest = max(w, h)
    if longest < 512:
        return "<512px"
    if longest < 1024:
        return "512-1023px"
    if longest < 2048:
        return "1024-2047px"
    return ">=2048px"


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


def scan_folder(fakes_dir: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    files = []
    for root, _, fnames in os.walk(fakes_dir):
        for fn in sorted(fnames):
            if fn in IGNORED_FILENAMES or fn.startswith("."):
                continue
            files.append(Path(root) / fn)
    files.sort(key=lambda p: str(p.relative_to(fakes_dir)))

    readable: List[Dict[str, Any]] = []
    unreadable: List[Dict[str, Any]] = []

    for fp in files:
        rel = str(fp.relative_to(fakes_dir))
        ext = fp.suffix.lower()
        size = fp.stat().st_size
        sha = sha256_file(fp)
        try:
            raw = fp.read_bytes()
            with Image.open(io.BytesIO(raw)) as img:
                img.load()
                fmt = img.format or ext.lstrip(".").upper() or "UNKNOWN"
                mode = img.mode
                w, h = img.size
                ph = bits_to_hex(compute_phash(img))
                dh = bits_to_hex(compute_dhash(img))
            readable.append({
                "filename": fp.name,
                "relative_path": rel,
                "abs_path": str(fp.resolve()),
                "ext": ext,
                "format": fmt,
                "mode": mode,
                "width": w,
                "height": h,
                "res_bucket": resolution_bucket(w, h),
                "file_size_bytes": size,
                "sha256": sha,
                "phash_hex": ph,
                "dhash_hex": dh,
            })
        except (UnidentifiedImageError, OSError, ValueError, Exception) as exc:
            reason = f"{type(exc).__name__}: {exc}"
            if ext in HEIF_EXTENSIONS and not HEIF_SUPPORT:
                reason = f"HEIC/HEIF codec unavailable (install pillow-heif). Original: {reason}"
            unreadable.append({
                "filename": fp.name,
                "relative_path": rel,
                "ext": ext,
                "file_size_bytes": size,
                "sha256": sha,
                "reason": reason,
            })
    return readable, unreadable


def find_duplicates_and_split(
    records: List[Dict[str, Any]],
    split_path: Path,
    seed: int = 42,
    phash_thr: int = 10,
    dhash_thr: int = 6,
) -> Dict[str, Any]:
    """
    Finds exact SHA-256 duplicates and near-duplicates (pHash <= phash_thr OR
    (dHash <= dhash_thr AND pHash <= 14)). If split_path exists, reuses it!
    """
    n = len(records)
    uf = UnionFind(n)
    phashes = [hex_to_bits(r["phash_hex"]) for r in records]
    dhashes = [hex_to_bits(r["dhash_hex"]) for r in records]

    exact_pairs = []
    near_pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            same_sha = records[i]["sha256"] == records[j]["sha256"]
            pd = int(np.sum(phashes[i] != phashes[j]))
            dd = int(np.sum(dhashes[i] != dhashes[j]))
            if same_sha:
                uf.union(i, j)
                exact_pairs.append({
                    "a": records[i]["relative_path"],
                    "b": records[j]["relative_path"],
                    "phash_dist": pd,
                    "dhash_dist": dd,
                })
            elif pd <= phash_thr or (dd <= dhash_thr and pd <= 14):
                uf.union(i, j)
                near_pairs.append({
                    "a": records[i]["relative_path"],
                    "b": records[j]["relative_path"],
                    "phash_dist": pd,
                    "dhash_dist": dd,
                })

    if split_path.exists():
        with open(split_path, "r", encoding="utf-8") as f:
            saved = json.load(f)
        print(f"[REUSE] Loaded frozen split from {split_path}")
        return saved

    groups: Dict[int, List[int]] = defaultdict(list)
    for i in range(n):
        groups[uf.find(i)].append(i)

    sorted_groups = sorted(
        groups.values(), key=lambda ms: min(records[k]["relative_path"] for k in ms)
    )
    clusters: Dict[str, str] = {}
    cluster_members: Dict[str, List[str]] = {}
    for cid_idx, ms in enumerate(sorted_groups):
        cid = f"FC{cid_idx:03d}"
        cluster_members[cid] = [records[k]["relative_path"] for k in ms]
        for k in ms:
            clusters[records[k]["relative_path"]] = cid

    # Deterministic 50/50 group split with seed=42
    cids = sorted(cluster_members.keys())
    rng = random.Random(seed)
    rng.shuffle(cids)
    target_dev = n / 2.0
    dev_count = 0
    assignments: Dict[str, str] = {}
    for cid in cids:
        sz = len(cluster_members[cid])
        if dev_count + sz <= target_dev or (
            dev_count < target_dev and abs((dev_count + sz) - target_dev) <= abs(dev_count - target_dev)
        ):
            sp = "fake_dev"
            dev_count += sz
        else:
            sp = "fake_final"
        for rel in cluster_members[cid]:
            assignments[rel] = sp

    # Sanity check: min cross-split hash distance
    min_cross_pd, min_cross_dd = None, None
    for i in range(n):
        for j in range(i + 1, n):
            if assignments[records[i]["relative_path"]] == assignments[records[j]["relative_path"]]:
                continue
            pd = int(np.sum(phashes[i] != phashes[j]))
            dd = int(np.sum(dhashes[i] != dhashes[j]))
            min_cross_pd = pd if min_cross_pd is None else min(min_cross_pd, pd)
            min_cross_dd = dd if min_cross_dd is None else min(min_cross_dd, dd)

    split_meta = {
        "seed": seed,
        "phash_threshold": phash_thr,
        "dhash_threshold": dhash_thr,
        "total_readable": n,
        "total_clusters": len(cluster_members),
        "counts": {
            "fake_dev": sum(1 for v in assignments.values() if v == "fake_dev"),
            "fake_final": sum(1 for v in assignments.values() if v == "fake_final"),
        },
        "exact_duplicate_pairs": exact_pairs,
        "near_duplicate_pairs": near_pairs,
        "min_cross_split_phash_dist": min_cross_pd,
        "min_cross_split_dhash_dist": min_cross_dd,
        "clusters": clusters,
        "assignments": dict(sorted(assignments.items())),
    }
    split_path.parent.mkdir(parents=True, exist_ok=True)
    with open(split_path, "w", encoding="utf-8") as f:
        json.dump(split_meta, f, indent=2)
    return split_meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fakes_dir", type=str, default=str(REPO_ROOT / "data" / "wiild-test-fakes"))
    parser.add_argument("--output_dir", type=str, default=str(REPO_ROOT / "data" / "wild_eval"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    fakes_dir = Path(args.fakes_dir).resolve()
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    split_path = out_dir / "wild_fakes_split.json"
    print("=" * 72)
    print("WILD FAKES SCAN, FROZEN SPLIT & fake_dev EVALUATION")
    print("=" * 72)
    print(f"Fakes dir : {fakes_dir}")
    print(f"HEIF codec: {'installed' if HEIF_SUPPORT else 'NOT installed'}")

    records, unreadable = scan_folder(fakes_dir)
    print(f"Total files found : {len(records) + len(unreadable)}")
    print(f"Readable images   : {len(records)} | Formats: {dict(Counter(r['format'] for r in records))}")
    print(f"Resolution buckets: {dict(Counter(r['res_bucket'] for r in records))}")
    print(f"Unreadable files  : {len(unreadable)}")
    for u in unreadable:
        print(f"  [UNREADABLE] {u['relative_path']} ({u['file_size_bytes']} B): {u['reason']}")

    split_meta = find_duplicates_and_split(records, split_path, seed=args.seed)
    print(f"\nDuplicates found:")
    print(f"  Exact SHA-256 pairs : {len(split_meta['exact_duplicate_pairs'])}")
    for p in split_meta["exact_duplicate_pairs"]:
        print(f"    - {p['a']}  <->  {p['b']} (pHash={p['phash_dist']}, dHash={p['dhash_dist']})")
    print(f"  Near-duplicate pairs: {len(split_meta['near_duplicate_pairs'])}")
    for p in split_meta["near_duplicate_pairs"]:
        print(f"    - {p['a']}  <->  {p['b']} (pHash={p['phash_dist']}, dHash={p['dhash_dist']})")

    print(
        f"\nFrozen split saved : {split_path}\n"
        f"Split counts       : fake_dev={split_meta['counts']['fake_dev']} | "
        f"fake_final={split_meta['counts']['fake_final']} | clusters={split_meta['total_clusters']}\n"
        f"Min cross-split    : pHash={split_meta['min_cross_split_phash_dist']} | dHash={split_meta['min_cross_split_dhash_dist']}"
    )

    # IMPORTANT: Evaluate on fake_dev ONLY — never open or infer on fake_final!
    assignments = split_meta["assignments"]
    dev_records = [r for r in records if assignments.get(r["relative_path"]) == "fake_dev"]
    print(f"\nEvaluating all 4 models on fake_dev ONLY (n={len(dev_records)}; fake_final NOT opened for inference)...")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights_dir = BACKEND_DIR / "ml" / "model_weights"
    loaded_models = {}
    for key, display, arch, wf in MODEL_SPECS:
        m = build_model_architecture(arch)
        sd = torch.load(weights_dir / wf, map_location=device, weights_only=True)
        m.load_state_dict(sd)
        m.to(device).eval()
        loaded_models[key] = (display, arch, m)

    dev_rows: List[Dict[str, Any]] = []
    for r in dev_records:
        raw = Path(r["abs_path"]).read_bytes()
        t_by_arch = {
            "efficientnet": preprocess_image_bytes(raw, model_id="efficientnet").to(device),
            "forensicnet": preprocess_image_bytes(raw, model_id="forensicnet").to(device),
        }
        row: Dict[str, Any] = {
            "relative_path": r["relative_path"],
            "format": r["format"],
            "width": r["width"],
            "height": r["height"],
            "res_bucket": r["res_bucket"],
            "mode": r["mode"],
        }
        for key, display, arch, _ in MODEL_SPECS:
            _, _, model = loaded_models[key]
            with torch.inference_mode():
                logits = model(t_by_arch[arch])
                p_ai = float(F.softmax(logits, dim=1)[0, 0].item())
            row[f"{key}_p_ai"] = round(p_ai, 6)
            row[f"{key}_missed"] = int(p_ai < 0.5)  # ground truth is Fake (AI Generated)
        dev_rows.append(row)

    # Summary per model
    model_summaries: Dict[str, Any] = {}
    print("\n--- fake_dev OVERALL SUMMARY (Ground Truth = AI Generated; Miss = pred Real) ---")
    print(f"  {'Model':28s} {'Miss/N':>8s} {'FNR':>8s} {'min':>7s} {'med':>7s} {'mean':>7s} {'max':>7s}")
    for key, display, _, _ in MODEL_SPECS:
        vals = [float(r[f"{key}_p_ai"]) for r in dev_rows]
        misses = sum(int(r[f"{key}_missed"]) for r in dev_rows)
        n = len(dev_rows)
        model_summaries[key] = {
            "display_name": display,
            "n": n,
            "missed": misses,
            "fnr": round(misses / n, 4),
            "min_p_ai": round(float(np.min(vals)), 4),
            "median_p_ai": round(float(np.median(vals)), 4),
            "mean_p_ai": round(float(np.mean(vals)), 4),
            "max_p_ai": round(float(np.max(vals)), 4),
        }
        s = model_summaries[key]
        print(f"  {display:28s} {misses:>4d}/{n:<3d} {s['fnr']*100:7.2f}% {s['min_p_ai']:7.4f} {s['median_p_ai']:7.4f} {s['mean_p_ai']:7.4f} {s['max_p_ai']:7.4f}")

    # Breakdown by format
    print("\n--- fake_dev BY FORMAT ---")
    by_format: Dict[str, Any] = {}
    for fmt in sorted(set(r["format"] for r in dev_rows)):
        sub = [r for r in dev_rows if r["format"] == fmt]
        by_format[fmt] = {"n": len(sub)}
        parts = []
        for key, display, _, _ in MODEL_SPECS:
            m = sum(int(r[f"{key}_missed"]) for r in sub)
            mean_p = float(np.mean([r[f"{key}_p_ai"] for r in sub]))
            by_format[fmt][key] = {"missed": m, "fnr": round(m / len(sub), 4), "mean_p_ai": round(mean_p, 4)}
            parts.append(f"{key}={m}/{len(sub)} ({mean_p:.3f})")
        print(f"  {fmt:6s} (n={len(sub):2d}): " + " | ".join(parts))

    # Breakdown by resolution bucket
    print("\n--- fake_dev BY RESOLUTION BUCKET ---")
    by_res: Dict[str, Any] = {}
    for rb in ["<512px", "512-1023px", "1024-2047px", ">=2048px"]:
        sub = [r for r in dev_rows if r["res_bucket"] == rb]
        if not sub:
            continue
        by_res[rb] = {"n": len(sub)}
        parts = []
        for key, display, _, _ in MODEL_SPECS:
            m = sum(int(r[f"{key}_missed"]) for r in sub)
            mean_p = float(np.mean([r[f"{key}_p_ai"] for r in sub]))
            by_res[rb][key] = {"missed": m, "fnr": round(m / len(sub), 4), "mean_p_ai": round(mean_p, 4)}
            parts.append(f"{key}={m}/{len(sub)} ({mean_p:.3f})")
        print(f"  {rb:11s} (n={len(sub):2d}): " + " | ".join(parts))

    # Per-image table for fake_dev
    print("\n--- fake_dev PER-IMAGE P(AI) ---")
    print(f"  {'filename':42s} {'fmt':4s} {'size':10s} {'eff_old':>8s} {'eff_v2d':>8s} {'fn_old':>8s} {'fn_v2d':>8s}")
    for r in dev_rows:
        short = r["relative_path"]
        if len(short) > 42:
            short = short[:39] + "..."
        def fmt_s(k):
            v = r[f"{k}_p_ai"]
            return f"{v:7.4f}{'*' if v < 0.5 else ' '}"
        print(f"  {short:42s} {r['format']:4s} {r['width']}x{r['height']:<5d} {fmt_s('eff_old')} {fmt_s('eff_v2data')} {fmt_s('fn_old')} {fmt_s('fn_v2data')}")
    print("  (* = missed fake, P(AI) < 0.5)")

    # Save CSV & JSON
    csv_path = out_dir / "fake_dev_results.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dev_rows[0].keys()))
        w.writeheader()
        w.writerows(dev_rows)

    # Combined table with wild_dev FPs (read from previously saved JSON reports)
    with open(out_dir / "phase3_stepC_compare.json") as f:
        eff_wild = json.load(f)["wild_dev_summary"]
    with open(out_dir / "forensicnet_v2data_compare.json") as f:
        fn_wild = json.load(f)["wild_dev_summary"]
    wild_map = {
        "eff_old": eff_wild["old_efficientnet"],
        "eff_v2data": eff_wild["v2data_efficientnet"],
        "fn_old": fn_wild["old_forensicnet"],
        "fn_v2data": fn_wild["v2data_forensicnet"],
    }

    print("\n--- COMBINED: fake_dev MISSES vs wild_dev FALSE POSITIVES ---")
    print(f"  {'Model':28s} {'fake_dev Miss (FNR)':>22s} | {'wild_dev FP (FPR)':>20s} | {'wild FP>=80%':>12s}")
    combined = {}
    for key, display, _, _ in MODEL_SPECS:
        fm = model_summaries[key]
        wm = wild_map[key]
        combined[key] = {"display_name": display, "fake_dev": fm, "wild_dev": wm}
        print(
            f"  {display:28s} {fm['missed']:2d}/{fm['n']:2d} ({fm['fnr']*100:5.2f}%)        | "
            f"{wm['fp']:2d}/{wm['n']:2d} ({wm['fpr']*100:5.2f}%)       | {wm['fp_ge_80']:>12d}"
        )

    json_path = out_dir / "fake_dev_report.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "fakes_dir": str(fakes_dir),
                "unreadable": unreadable,
                "split_counts": split_meta["counts"],
                "exact_duplicate_pairs": split_meta["exact_duplicate_pairs"],
                "near_duplicate_pairs": split_meta["near_duplicate_pairs"],
                "model_summaries": model_summaries,
                "by_format": by_format,
                "by_resolution": by_res,
                "combined_fake_dev_vs_wild_dev": combined,
            },
            f,
            indent=2,
        )
    print(f"\n[SAVED] {csv_path}")
    print(f"[SAVED] {json_path}")


if __name__ == "__main__":
    main()
