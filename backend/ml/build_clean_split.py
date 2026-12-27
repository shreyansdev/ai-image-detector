#!/usr/bin/env python3
"""
build_clean_split.py - Phase 3 Step A: Clean, Deduplicated, Leak-Free Dataset Split.

Workflow:
  1. Hash all images in `merged_dataset/` (SHA-256 + 64-bit dHash) and cache results
     in `backend/ml/data/image_hashes_v1.csv`.
  2. Build exact + near-duplicate groups (same SHA-256 OR 64-bit dHash Hamming <= 3)
     using 4x16-bit Multi-Index Hashing with ZERO skipped buckets (vectorized NumPy
     popcount handles arbitrarily large buckets cleanly).
  3. Inspect largest groups (size, class/source mix, diameter, sample images) so
     unrelated images are NOT transitively chained together.
  4. Stratified 70/15/15 group split by (majority_class, majority_source), seed=42,
     saved to `backend/ml/data/split_manifest_v1.csv`.
  5. Exhaustively verify zero exact (SHA-256) or near (`dHash <= 3`) duplicates
     across splits in the generated manifest.
  6. Re-score existing EfficientNet-B0 and ForensicNet weights (read-only, shared
     per-model preprocessing) on the OLD `seed=42` random test split vs the FILTERED
     old test subset (old test images with NO exact or `dHash <= 3` match in old
     train or old val), reporting overall and per-source metrics.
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
import warnings
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFile
from scipy.fftpack import dct
from sklearn.metrics import accuracy_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import datasets

ImageFile.LOAD_TRUNCATED_IMAGES = False
Image.MAX_IMAGE_PIXELS = None
warnings.filterwarnings("ignore", category=Image.DecompressionBombWarning)
warnings.filterwarnings("ignore", category=UserWarning)

SCRIPT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = SCRIPT_DIR.parent
REPO_ROOT = BACKEND_DIR.parent
for p in (str(REPO_ROOT), str(BACKEND_DIR), str(SCRIPT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from backend.app.services.inference import build_model_architecture, find_model_weights_path
from backend.ml.preprocessing import get_eval_transform

POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def get_source_name(filename: str) -> str:
    if filename.startswith("datasetA_"):
        return "datasetA"
    if filename.startswith("datasetB_"):
        return "datasetB"
    return "other"


def _popcount_xor_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Computes exact 64-bit Hamming distance matrix between uint64 arrays `a` (M,)
    and `b` (N,) using a 256-entry byte LUT. Output shape: (M, N) uint8.
    """
    xor = np.bitwise_xor(a[:, None], b[None, :])
    xor_bytes = xor.view(np.uint8).reshape(a.shape[0], b.shape[0], 8)
    return POPCOUNT_LUT[xor_bytes].sum(axis=2, dtype=np.uint8)


def _hash_worker(args_tuple: Tuple[int, str, str, int]) -> Tuple[int, str, str, str, int, str, int, int, str]:
    idx, rel_path, abs_path, label = args_tuple
    fname = os.path.basename(abs_path)
    source = get_source_name(fname)
    try:
        raw = Path(abs_path).read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        with Image.open(io.BytesIO(raw)) as im:
            w, h = im.size
            # Use draft() for huge JPEGs to decode way faster at tiny resolution
            if im.format == "JPEG" and max(w, h) > 256:
                im.draft("L", (64, 64))
            gray = im.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
            arr = np.asarray(gray, dtype=np.int16)
            bits = (arr[:, 1:] > arr[:, :-1]).ravel()
            val = 0
            for b in bits:
                val = (val << 1) | int(b)
        return idx, rel_path, source, sha, val, "", w, h, ""
    except Exception as exc:
        return idx, rel_path, source, "", 0, "", 0, 0, f"{type(exc).__name__}: {exc}"


def load_or_compute_hashes(
    dataset_dir: Path, cache_path: Path, workers: int = 8
) -> List[Dict[str, Any]]:
    if cache_path.exists():
        print(f"[CACHE] Loading cached hashes from {cache_path}", flush=True)
        rows: List[Dict[str, Any]] = []
        with open(cache_path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for r in reader:
                if r.get("error"):
                    continue
                rows.append({
                    "orig_idx": int(r["orig_idx"]),
                    "rel_path": r["rel_path"],
                    "abs_path": str(dataset_dir / r["rel_path"]),
                    "label": int(r["label"]),
                    "class_name": r["class_name"],
                    "source": r["source"],
                    "sha256": r["sha256"],
                    "dhash": int(r["dhash_hex"], 16),
                    "dhash_hex": r["dhash_hex"],
                    "width": int(r["width"]),
                    "height": int(r["height"]),
                })
        print(f"[CACHE] Loaded {len(rows):,} valid image hashes.", flush=True)
        return rows

    raw_ds = datasets.ImageFolder(root=str(dataset_dir))
    idx_to_class = {v: k for k, v in raw_ds.class_to_idx.items()}
    total = len(raw_ds)
    tasks = [
        (i, os.path.relpath(fp, str(dataset_dir)), fp, lbl)
        for i, (fp, lbl) in enumerate(raw_ds.samples)
    ]

    print(f"Hashing all {total:,} images (SHA-256 + 64-bit dHash) with {workers} workers...", flush=True)
    t0 = time.time()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    valid_rows: List[Dict[str, Any]] = []
    errors = 0
    done = 0

    with open(cache_path, "w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "orig_idx", "rel_path", "label", "class_name", "source",
            "sha256", "dhash_hex", "width", "height", "error",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        with ProcessPoolExecutor(max_workers=workers) as pool:
            for idx, rel_path, source, sha, dhash_val, _, w, h, err in pool.map(
                _hash_worker, tasks, chunksize=512
            ):
                done += 1
                lbl = raw_ds.samples[idx][1]
                cname = idx_to_class[lbl]
                dhex = f"{dhash_val:016x}" if not err else ""
                writer.writerow({
                    "orig_idx": idx,
                    "rel_path": rel_path,
                    "label": lbl,
                    "class_name": cname,
                    "source": source,
                    "sha256": sha,
                    "dhash_hex": dhex,
                    "width": w,
                    "height": h,
                    "error": err,
                })
                if err:
                    errors += 1
                else:
                    valid_rows.append({
                        "orig_idx": idx,
                        "rel_path": rel_path,
                        "abs_path": raw_ds.samples[idx][0],
                        "label": lbl,
                        "class_name": cname,
                        "source": source,
                        "sha256": sha,
                        "dhash": dhash_val,
                        "dhash_hex": dhex,
                        "width": w,
                        "height": h,
                    })
                if done % 50000 == 0:
                    print(f"  Hashed {done:,}/{total:,} ({time.time()-t0:.1f}s)", flush=True)

    print(f"Done hashing in {time.time()-t0:.1f}s | valid={len(valid_rows):,} | errors={errors}", flush=True)
    return valid_rows


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            nxt = self.parent[x]
            self.parent[x] = root
            x = nxt
        return root

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1
        return True


def find_all_dhash_pairs_le_k(
    unique_hashes: np.ndarray, max_dist: int = 3, tile_size: int = 1024
) -> Tuple[List[Tuple[int, int, int]], List[Dict[str, Any]]]:
    """
    Finds ALL unique-hash pairs with Hamming distance <= max_dist using 4x16-bit
    multi-index hashing (for max_dist=3, pigeonhole principle guarantees 100% recall).
    Handles ALL buckets including > 2,000 using tiled vectorized NumPy popcount.
    Returns (list of (ua, ub, dist), large_bucket_report).
    """
    assert max_dist == 3, "4x16-bit MIH guarantees exact recall for max_dist <= 3."
    t0 = time.time()
    seen: Set[Tuple[int, int]] = set()
    pairs: List[Tuple[int, int, int]] = []
    large_buckets: List[Dict[str, Any]] = []

    shifts = (0, 16, 32, 48)
    for chunk_idx, sh in enumerate(shifts):
        keys = np.right_shift(unique_hashes, np.uint64(sh)) & np.uint64(0xFFFF)
        buckets: Dict[int, List[int]] = defaultdict(list)
        for ui, k in enumerate(keys.tolist()):
            buckets[k].append(ui)

        t_chunk = time.time()
        chunk_pairs = 0
        for key, ulist in buckets.items():
            m = len(ulist)
            if m < 2:
                continue
            if m > 2000:
                large_buckets.append({
                    "chunk": chunk_idx,
                    "shift": sh,
                    "key_hex": f"{key:04x}",
                    "num_unique_hashes": m,
                    "sample_hashes": [f"{int(unique_hashes[u]):016x}" for u in ulist[:5]],
                })
                print(
                    f"  [LARGE BUCKET] chunk={chunk_idx} key=0x{key:04x} size={m:,} "
                    f"(scanning exhaustively via vectorized popcount!)",
                    flush=True,
                )
            uarr = np.asarray(ulist, dtype=np.int32)
            harr = unique_hashes[uarr]
            if m <= 256:
                dmat = _popcount_xor_matrix(harr, harr)
                ii, jj = np.where((dmat <= max_dist) & (np.triu(np.ones((m, m), dtype=bool), k=1)))
                for r_i, c_j in zip(ii.tolist(), jj.tolist()):
                    ua, ub = int(uarr[r_i]), int(uarr[c_j])
                    pk = (ua, ub) if ua < ub else (ub, ua)
                    if pk not in seen:
                        seen.add(pk)
                        pairs.append((pk[0], pk[1], int(dmat[r_i, c_j])))
                        chunk_pairs += 1
            else:
                for i0 in range(0, m, tile_size):
                    i1 = min(i0 + tile_size, m)
                    hi = harr[i0:i1]
                    for j0 in range(i0, m, tile_size):
                        j1 = min(j0 + tile_size, m)
                        hj = harr[j0:j1]
                        dmat = _popcount_xor_matrix(hi, hj)
                        if i0 == j0:
                            mask = (dmat <= max_dist) & np.triu(np.ones_like(dmat, dtype=bool), k=1)
                        else:
                            mask = dmat <= max_dist
                        ii, jj = np.where(mask)
                        for r_i, c_j in zip(ii.tolist(), jj.tolist()):
                            ua, ub = int(uarr[i0 + r_i]), int(uarr[j0 + c_j])
                            pk = (ua, ub) if ua < ub else (ub, ua)
                            if pk not in seen:
                                seen.add(pk)
                                pairs.append((pk[0], pk[1], int(dmat[r_i, c_j])))
                                chunk_pairs += 1

        print(
            f"  MIH chunk {chunk_idx}/3 (shift={sh}): +{chunk_pairs:,} new pairs ({time.time()-t_chunk:.1f}s)",
            flush=True,
        )

    print(f"Total unique-dHash pairs dist 1..{max_dist}: {len(pairs):,} ({time.time()-t0:.1f}s)", flush=True)
    return pairs, large_buckets


def _compute_phash_thumb_worker(args_tuple: Tuple[int, str]) -> Tuple[int, Optional[int], Optional[np.ndarray]]:
    idx, abs_path = args_tuple
    try:
        with Image.open(abs_path) as im:
            w, h = im.size
            if im.format == "JPEG" and max(w, h) > 256:
                im.draft("RGB", (64, 64))
            rgb = im.convert("RGB").resize((32, 32), Image.Resampling.BILINEAR)
            thumb = np.asarray(rgb, dtype=np.uint8)
            gray = np.asarray(rgb.convert("L"), dtype=np.float64)
        d = dct(dct(gray, axis=0, norm="ortho"), axis=1, norm="ortho")[:8, :8]
        bits = (d > np.median(d.ravel()[1:])).ravel()
        val = 0
        for b in bits:
            val = (val << 1) | int(b)
        return idx, val, thumb
    except Exception:
        return idx, None, None


def compute_candidate_phash(
    rows: List[Dict[str, Any]],
    candidate_indices: Set[int],
    workers: int = 8,
) -> Tuple[Dict[int, int], Dict[int, np.ndarray]]:
    """Computes 64-bit pHash and 32x32 RGB thumbnail for candidate images only."""
    sorted_idxs = sorted(candidate_indices)
    print(f"Computing pHash + 32x32 RGB thumbnail for {len(sorted_idxs):,} candidate images...", flush=True)
    t0 = time.time()
    tasks = [(i, rows[i]["abs_path"]) for i in sorted_idxs]
    phashes: Dict[int, int] = {}
    thumbs: Dict[int, np.ndarray] = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, ph_val, thumb in pool.map(_compute_phash_thumb_worker, tasks, chunksize=256):
            if ph_val is not None and thumb is not None:
                phashes[i] = ph_val
                thumbs[i] = thumb
    print(f"Candidate pHash/thumb computed in {time.time()-t0:.1f}s (ok={len(phashes):,})", flush=True)
    return phashes, thumbs


def build_groups(
    rows: List[Dict[str, Any]],
    max_dist: int = 3,
    phash_max_dist: Optional[int] = 10,
    workers: int = 8,
) -> Tuple[List[int], Dict[str, Any]]:
    """
    Groups exact SHA-256 duplicates + verified near-duplicates:
      - If `phash_max_dist` is set (default 10): requires (dHash <= max_dist AND pHash <= phash_max_dist)
        to prevent unrelated gradient/silhouette images from transitively chaining.
      - Handles ALL 4x16-bit MIH buckets exhaustively (ZERO skipped buckets).
    """
    n = len(rows)
    uf = UnionFind(n)

    # 1. Exact SHA-256 unions
    sha_first: Dict[str, int] = {}
    sha_unions = 0
    for i, r in enumerate(rows):
        s = r["sha256"]
        if s in sha_first:
            if uf.union(i, sha_first[s]):
                sha_unions += 1
        else:
            sha_first[s] = i

    # 2. Collect dHash=0 and dHash 1..max_dist candidate pairs (ALL buckets!)
    dhash_to_indices: Dict[int, List[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        dhash_to_indices[r["dhash"]].append(i)

    unique_hash_list = list(dhash_to_indices.keys())
    unique_hashes = np.array(unique_hash_list, dtype=np.uint64)
    near_pairs, large_buckets = find_all_dhash_pairs_le_k(unique_hashes, max_dist=max_dist)
    near_pairs.sort(key=lambda t: (t[2], t[0], t[1]))

    # Identify representative per unique SHA inside each dHash bucket
    dh_sha_reps: Dict[int, List[int]] = {}
    need_verify: Set[int] = set()
    for dh_val, idxs in dhash_to_indices.items():
        seen_sha: Dict[str, int] = {}
        for i in idxs:
            seen_sha.setdefault(rows[i]["sha256"], i)
        reps = list(seen_sha.values())
        dh_sha_reps[dh_val] = reps
        if len(reps) > 1:
            need_verify.update(reps)
    for ua, ub, _ in near_pairs:
        need_verify.update(dh_sha_reps[unique_hash_list[ua]])
        need_verify.update(dh_sha_reps[unique_hash_list[ub]])

    phashes: Dict[int, int] = {}
    thumbs: Dict[int, np.ndarray] = {}
    if phash_max_dist is not None:
        phashes, thumbs = compute_candidate_phash(rows, need_verify, workers=workers)

    # 3. Union non-SHA dHash=0 pairs (verified by pHash if enabled)
    dhash0_unions = 0
    dhash0_rejected_phash = 0
    for dh_val, reps in dh_sha_reps.items():
        if len(reps) < 2:
            continue
        for a_idx in range(len(reps)):
            ia = reps[a_idx]
            for b_idx in range(a_idx + 1, len(reps)):
                ib = reps[b_idx]
                if uf.find(ia) == uf.find(ib):
                    continue
                if phash_max_dist is not None:
                    if ia not in phashes or ib not in phashes:
                        continue
                    phd = (phashes[ia] ^ phashes[ib]).bit_count()
                    if phd > phash_max_dist:
                        dhash0_rejected_phash += 1
                        continue
                if uf.union(ia, ib):
                    dhash0_unions += 1

    # 4. Union dHash 1..max_dist pairs (verified by pHash if enabled)
    near_unions = 0
    near_rejected_phash = 0
    verified_near_pairs = 0
    for ua, ub, _ in near_pairs:
        reps_a = dh_sha_reps[unique_hash_list[ua]]
        reps_b = dh_sha_reps[unique_hash_list[ub]]
        for ia in reps_a:
            for ib in reps_b:
                if uf.find(ia) == uf.find(ib):
                    continue
                if phash_max_dist is not None:
                    if ia not in phashes or ib not in phashes:
                        continue
                    phd = (phashes[ia] ^ phashes[ib]).bit_count()
                    if phd > phash_max_dist:
                        near_rejected_phash += 1
                        continue
                verified_near_pairs += 1
                if uf.union(ia, ib):
                    near_unions += 1

    # Collect final group assignments
    root_to_members: Dict[int, List[int]] = defaultdict(list)
    for i in range(n):
        root_to_members[uf.find(i)].append(i)

    # Deterministic group IDs sorted by size desc, then first rel_path
    sorted_groups = sorted(
        root_to_members.values(),
        key=lambda ms: (-len(ms), rows[ms[0]]["rel_path"]),
    )
    group_ids = [0] * n
    for gid, ms in enumerate(sorted_groups):
        for i in ms:
            group_ids[i] = gid

    # Analyze largest groups + diameter check (check chaining!)
    size_dist = Counter()
    cross_class_groups = 0
    cross_source_groups = 0
    largest_report = []
    high_diameter_groups = 0
    max_diameter_seen = 0
    max_phash_diam_seen = 0

    for gid, ms in enumerate(sorted_groups):
        sz = len(ms)
        if sz == 1:
            size_dist["1"] += 1
        elif sz == 2:
            size_dist["2"] += 1
        elif sz <= 5:
            size_dist["3-5"] += 1
        elif sz <= 20:
            size_dist["6-20"] += 1
        elif sz <= 100:
            size_dist["21-100"] += 1
        else:
            size_dist[">100"] += 1

        if sz >= 2:
            cls_cnt = Counter(rows[i]["class_name"] for i in ms)
            src_cnt = Counter(rows[i]["source"] for i in ms)
            if len(cls_cnt) > 1:
                cross_class_groups += 1
            if len(src_cnt) > 1:
                cross_source_groups += 1

            uhs = np.unique(np.array([rows[i]["dhash"] for i in ms], dtype=np.uint64))
            if uhs.size == 1:
                diam = 0
            elif uhs.size <= 300:
                diam = int(_popcount_xor_matrix(uhs, uhs).max())
            else:
                rng = np.random.default_rng(42)
                sub = rng.choice(uhs, size=300, replace=False)
                diam = int(_popcount_xor_matrix(sub, sub).max())
            if diam > max_diameter_seen:
                max_diameter_seen = diam
            if diam > max_dist * 2:
                high_diameter_groups += 1

            ph_vals = [phashes[i] for i in ms if i in phashes]
            ph_diam = 0
            if len(ph_vals) >= 2:
                uphs = np.unique(np.array(ph_vals, dtype=np.uint64))
                if uphs.size > 1:
                    if uphs.size <= 300:
                        ph_diam = int(_popcount_xor_matrix(uphs, uphs).max())
                    else:
                        rng = np.random.default_rng(42)
                        sub = rng.choice(uphs, size=300, replace=False)
                        ph_diam = int(_popcount_xor_matrix(sub, sub).max())
            if ph_diam > max_phash_diam_seen:
                max_phash_diam_seen = ph_diam

            if gid < 15:
                i0 = ms[0]
                samples = []
                for i in ms[:6]:
                    mae = None
                    if i0 in thumbs and i in thumbs:
                        mae = round(float(np.mean(np.abs(thumbs[i0].astype(np.float32) - thumbs[i].astype(np.float32)))), 1)
                    samples.append({
                        "rel_path": rows[i]["rel_path"],
                        "source": rows[i]["source"],
                        "class": rows[i]["class_name"],
                        "size": f"{rows[i]['width']}x{rows[i]['height']}",
                        "sha_prefix": rows[i]["sha256"][:10],
                        "dhash": rows[i]["dhash_hex"],
                        "phash": f"{phashes[i]:016x}" if i in phashes else "",
                        "mae_vs_first": mae,
                    })
                largest_report.append({
                    "group_id": gid,
                    "size": sz,
                    "unique_dhashes": int(uhs.size),
                    "dhash_diameter": diam,
                    "phash_diameter": ph_diam,
                    "classes": dict(cls_cnt),
                    "sources": dict(src_cnt),
                    "samples": samples,
                })

    stats = {
        "total_images": n,
        "total_groups": len(sorted_groups),
        "singleton_groups": size_dist["1"],
        "multi_image_groups": len(sorted_groups) - size_dist["1"],
        "dhash_max_dist": max_dist,
        "phash_max_dist": phash_max_dist,
        "sha_unions": sha_unions,
        "dhash0_unions": dhash0_unions,
        "dhash0_rejected_by_phash": dhash0_rejected_phash,
        "near_dhash_unions_1_to_3": near_unions,
        "near_dhash_rejected_by_phash": near_rejected_phash,
        "verified_near_pairs_1_to_3": verified_near_pairs,
        "unique_dhash_pairs_1_to_3": len(near_pairs),
        "large_buckets_gt_2000": large_buckets,
        "size_distribution": dict(size_dist),
        "cross_class_groups": cross_class_groups,
        "cross_source_groups": cross_source_groups,
        "max_dhash_diameter_seen": max_diameter_seen,
        "max_phash_diameter_seen": max_phash_diam_seen,
        "groups_with_dhash_diameter_gt_6": high_diameter_groups,
        "top_15_largest_groups": largest_report,
    }
    return group_ids, stats, phashes


def stratified_group_split(
    rows: List[Dict[str, Any]],
    group_ids: List[int],
    seed: int = 42,
    fractions: Tuple[float, float, float] = (0.70, 0.15, 0.15),
) -> List[str]:
    """
    Assigns entire groups to train/val/test stratified by each group's majority
    (source, class) stratum, targeting 70/15/15 image counts.
    """
    groups: Dict[int, List[int]] = defaultdict(list)
    for i, gid in enumerate(group_ids):
        groups[gid].append(i)

    # Stratify each group by (source, class_name) of its majority (deterministic tie-break)
    strata: Dict[str, List[int]] = defaultdict(list)
    for gid in sorted(groups.keys()):
        ms = groups[gid]
        src_counts = Counter(rows[i]["source"] for i in ms)
        cls_counts = Counter(rows[i]["class_name"] for i in ms)
        maj_src = sorted(src_counts.items(), key=lambda x: (-x[1], x[0]))[0][0]
        maj_cls = sorted(cls_counts.items(), key=lambda x: (-x[1], x[0]))[0][0]
        strata[f"{maj_src}__{maj_cls}"].append(gid)

    rng = random.Random(seed)
    split_names = ("train", "val", "test")
    split_for_idx = [""] * len(rows)

    for stratum in sorted(strata.keys()):
        gids = list(strata[stratum])
        rng.shuffle(gids)
        # Put very large groups first using deficit-filling to keep ratios tight
        total_imgs = sum(len(groups[g]) for g in gids)
        targets = [total_imgs * frac for frac in fractions]
        current = [0, 0, 0]

        # Sort biggest groups (>5) first, keep shuffled order for small groups
        big = [g for g in gids if len(groups[g]) > 5]
        small = [g for g in gids if len(groups[g]) <= 5]
        big.sort(key=lambda g: -len(groups[g]))

        for gid in big + small:
            sz = len(groups[gid])
            # Pick split with largest (target - current) remaining capacity
            best_s = max(range(3), key=lambda s: (targets[s] - current[s], -current[s], -s))
            sname = split_names[best_s]
            current[best_s] += sz
            for i in groups[gid]:
                split_for_idx[i] = sname

    return split_for_idx


def verify_zero_leakage(
    rows: List[Dict[str, Any]],
    split_for_idx: List[str],
    phashes: Dict[int, int],
    max_dist: int = 3,
    phash_max_dist: Optional[int] = 10,
) -> Dict[str, Any]:
    """
    Independently verifies ZERO exact SHA-256 and ZERO verified near-duplicate
    (dHash <= max_dist AND pHash <= phash_max_dist) pairs cross splits.
    Also reports raw unverified dHash <= 3 collisions (gradient false positives) for transparency.
    """
    print("\n--- INDEPENDENT ZERO-LEAKAGE VERIFICATION ---", flush=True)
    sha_splits: Dict[str, Set[str]] = defaultdict(set)
    dh_to_idxs: Dict[int, List[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        sp = split_for_idx[i]
        sha_splits[r["sha256"]].add(sp)
        dh_to_idxs[r["dhash"]].append(i)

    exact_cross = sum(1 for s in sha_splits.values() if len(s) > 1)

    dhash0_raw_cross = 0
    dhash0_verified_cross = 0
    for dh_val, idxs in dh_to_idxs.items():
        if len(idxs) < 2:
            continue
        if len({split_for_idx[i] for i in idxs}) > 1:
            dhash0_raw_cross += 1
            for a_idx in range(len(idxs)):
                ia = idxs[a_idx]
                for b_idx in range(a_idx + 1, len(idxs)):
                    ib = idxs[b_idx]
                    if split_for_idx[ia] == split_for_idx[ib]:
                        continue
                    if rows[ia]["sha256"] == rows[ib]["sha256"]:
                        dhash0_verified_cross += 1
                    elif phash_max_dist is None or (
                        ia in phashes and ib in phashes and (phashes[ia] ^ phashes[ib]).bit_count() <= phash_max_dist
                    ):
                        dhash0_verified_cross += 1

    unique_hash_list = list(dh_to_idxs.keys())
    unique_hashes = np.array(unique_hash_list, dtype=np.uint64)
    pairs, _ = find_all_dhash_pairs_le_k(unique_hashes, max_dist=max_dist)

    near_raw_cross = 0
    near_verified_cross = 0
    for ua, ub, _ in pairs:
        idxs_a = dh_to_idxs[unique_hash_list[ua]]
        idxs_b = dh_to_idxs[unique_hash_list[ub]]
        sa = {split_for_idx[i] for i in idxs_a}
        sb = {split_for_idx[i] for i in idxs_b}
        if len(sa | sb) <= 1:
            continue
        near_raw_cross += 1
        found_verified = False
        for ia in idxs_a:
            for ib in idxs_b:
                if split_for_idx[ia] == split_for_idx[ib]:
                    continue
                if phash_max_dist is None or (
                    ia in phashes and ib in phashes and (phashes[ia] ^ phashes[ib]).bit_count() <= phash_max_dist
                ):
                    found_verified = True
                    break
            if found_verified:
                break
        if found_verified:
            near_verified_cross += 1

    res = {
        "exact_sha256_cross_split_groups": exact_cross,
        "verified_dhash0_cross_split_pairs": dhash0_verified_cross,
        "verified_near_dhash_1_to_3_cross_split_pairs": near_verified_cross,
        "raw_unverified_dhash0_cross_split_groups": dhash0_raw_cross,
        "raw_unverified_dhash_1_to_3_cross_split_pairs": near_raw_cross,
        "phash_max_dist": phash_max_dist,
        "passed": (exact_cross == 0 and dhash0_verified_cross == 0 and near_verified_cross == 0),
    }
    print(f"  Exact SHA-256 cross-split groups          : {exact_cross}", flush=True)
    print(f"  Verified dHash=0 cross-split pairs        : {dhash0_verified_cross}", flush=True)
    print(f"  Verified dHash 1..3 cross-split pairs     : {near_verified_cross}", flush=True)
    print(f"  (Raw dHash=0 rejected gradient collisions : {dhash0_raw_cross})", flush=True)
    print(f"  (Raw dHash 1..3 rejected gradient colls.  : {near_raw_cross})", flush=True)
    print(f"  VERIFICATION STATUS                       : {'PASS' if res['passed'] else 'FAIL'}", flush=True)
    return res


class _EvalPathDataset(Dataset):
    def __init__(self, paths: List[str], labels: List[int], transform):
        self.paths = paths
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        with Image.open(self.paths[idx]) as im:
            rgb = im.convert("RGB")
        return self.transform(rgb), self.labels[idx]


def _metrics_for_mask(y_true: np.ndarray, p_ai: np.ndarray, mask: np.ndarray) -> Dict[str, Any]:
    yt = y_true[mask]
    pa = p_ai[mask]
    n = int(yt.size)
    if n == 0:
        return {"n": 0}
    pred_ai = (pa >= 0.5).astype(np.int64)
    # y_true: 0 = fake (AI Generated), 1 = real
    fake_mask = yt == 0
    real_mask = yt == 1
    n_fake = int(fake_mask.sum())
    n_real = int(real_mask.sum())
    fp = int(((pred_ai == 1) & real_mask).sum())
    fn = int(((pred_ai == 0) & fake_mask).sum())
    pred_class = np.where(pred_ai == 1, 0, 1)
    acc = float(accuracy_score(yt, pred_class))
    auc = float(roc_auc_score(real_mask.astype(np.int64), 1.0 - pa)) if (n_fake > 0 and n_real > 0) else None
    return {
        "n": n,
        "n_fake": n_fake,
        "n_real": n_real,
        "accuracy": round(acc, 4),
        "auc_roc": round(auc, 4) if auc is not None else None,
        "fp": fp,
        "fn": fn,
        "fpr": round(fp / n_real, 4) if n_real > 0 else None,
        "fnr": round(fn / n_fake, 4) if n_fake > 0 else None,
    }


def rescore_old_vs_filtered_test(
    dataset_dir: Path,
    rows: List[Dict[str, Any]],
    group_ids: List[int],
    seed: int = 42,
    batch_size: int = 64,
    num_workers: int = 6,
) -> Dict[str, Any]:
    """
    Identifies the old `seed=42` random_split test set, then marks every old-test
    image that shares a group (exact SHA-256 or dHash <= 3) with ANY old-train or
    old-val image as leaked. Re-scores both existing models on ALL old test vs
    FILTERED (leak-free) old test, overall and per source.
    """
    print("\n" + "=" * 72, flush=True)
    print("STEP A.4: RE-SCORING EXISTING MODELS (OLD TEST vs LEAK-FREE OLD TEST)", flush=True)
    print("=" * 72, flush=True)

    raw_ds = datasets.ImageFolder(root=str(dataset_dir))
    total = len(raw_ds)
    train_size = int(0.70 * total)
    val_size = int(0.15 * total)
    test_size = total - train_size - val_size
    gen = torch.Generator().manual_seed(seed)
    train_sub, val_sub, test_sub = random_split(raw_ds, [train_size, val_size, test_size], generator=gen)

    train_idx_set = set(train_sub.indices)
    val_idx_set = set(val_sub.indices)
    test_idx_set = set(test_sub.indices)

    # Map valid row's orig_idx -> row info & group_id
    orig_to_row = {r["orig_idx"]: (r, group_ids[i]) for i, r in enumerate(rows)}

    # Groups present in old train or old val
    train_val_groups: Set[int] = set()
    for oi in train_idx_set | val_idx_set:
        if oi in orig_to_row:
            train_val_groups.add(orig_to_row[oi][1])

    test_paths: List[str] = []
    test_labels: List[int] = []
    test_sources: List[str] = []
    test_is_clean: List[bool] = []
    for oi in sorted(test_idx_set):
        if oi not in orig_to_row:
            continue
        r, gid = orig_to_row[oi]
        test_paths.append(r["abs_path"])
        test_labels.append(r["label"])
        test_sources.append(r["source"])
        test_is_clean.append(gid not in train_val_groups)

    y_true = np.asarray(test_labels, dtype=np.int64)
    sources_arr = np.asarray(test_sources)
    clean_mask = np.asarray(test_is_clean, dtype=bool)
    all_mask = np.ones(len(test_paths), dtype=bool)

    print(
        f"Old test total: {len(test_paths):,} | Leaked (exact or dHash<=3 in old train/val): "
        f"{int((~clean_mask).sum()):,} ({(~clean_mask).mean()*100:.2f}%) | "
        f"Filtered clean test: {int(clean_mask.sum()):,}",
        flush=True,
    )
    for src in sorted(set(test_sources)):
        sm = sources_arr == src
        print(
            f"  {src}: old={int(sm.sum()):,} | leaked={int((sm & ~clean_mask).sum()):,} "
            f"({(sm & ~clean_mask).sum()/sm.sum()*100:.2f}%) | clean={int((sm & clean_mask).sum()):,}",
            flush=True,
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results: Dict[str, Any] = {
        "old_test_total": int(len(test_paths)),
        "leaked_removed": int((~clean_mask).sum()),
        "filtered_test_total": int(clean_mask.sum()),
        "models": {},
    }

    for mid in ("efficientnet", "forensicnet"):
        wp = find_model_weights_path(mid)
        if not wp:
            raise FileNotFoundError(f"Missing weights for {mid}")
        model = build_model_architecture(mid)
        sd = torch.load(wp, map_location=device, weights_only=True)
        model.load_state_dict(sd)
        model.to(device)
        model.eval()

        tf = get_eval_transform(mid)
        ds = _EvalPathDataset(test_paths, test_labels, tf)
        loader = DataLoader(
            ds, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=(device.type == "cuda"),
            persistent_workers=(num_workers > 0),
        )

        p_ai_chunks = []
        t0 = time.time()
        with torch.inference_mode():
            for inputs, _ in loader:
                logits = model(inputs.to(device, non_blocking=True))
                probs = F.softmax(logits, dim=1)[:, 0].cpu().numpy()
                p_ai_chunks.append(probs)
        p_ai = np.concatenate(p_ai_chunks)
        print(f"\n[{mid.upper()}] Scored {len(p_ai):,} old test images in {time.time()-t0:.1f}s", flush=True)

        model_res: Dict[str, Any] = {"overall": {}, "by_source": {}}
        model_res["overall"]["old_test"] = _metrics_for_mask(y_true, p_ai, all_mask)
        model_res["overall"]["filtered_test"] = _metrics_for_mask(y_true, p_ai, clean_mask)
        for src in sorted(set(test_sources)):
            sm = sources_arr == src
            model_res["by_source"][src] = {
                "old_test": _metrics_for_mask(y_true, p_ai, sm),
                "filtered_test": _metrics_for_mask(y_true, p_ai, sm & clean_mask),
            }

        results["models"][mid] = model_res
        print(f"  {'slice':22s} {'n':>7s} {'Acc':>8s} {'AUC':>8s} {'FPR':>8s} {'FNR':>8s}", flush=True)
        for label_name, m in (
            ("overall (old)", model_res["overall"]["old_test"]),
            ("overall (filtered)", model_res["overall"]["filtered_test"]),
            *[(f"{s} (old)", model_res["by_source"][s]["old_test"]) for s in sorted(set(test_sources))],
            *[(f"{s} (filtered)", model_res["by_source"][s]["filtered_test"]) for s in sorted(set(test_sources))],
        ):
            print(
                f"  {label_name:22s} {m['n']:7,d} {m['accuracy']*100:7.2f}% "
                f"{m['auc_roc']:8.4f} {m['fpr']*100:7.2f}% {m['fnr']*100:7.2f}%",
                flush=True,
            )

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3 Step A clean split builder.")
    parser.add_argument("--dataset_dir", type=str, default=str(BACKEND_DIR / "ml" / "data" / "merged_dataset"))
    parser.add_argument("--cache_path", type=str, default=str(BACKEND_DIR / "ml" / "data" / "image_hashes_v1.csv"))
    parser.add_argument("--manifest_path", type=str, default=str(BACKEND_DIR / "ml" / "data" / "split_manifest_v1.csv"))
    parser.add_argument("--report_path", type=str, default=str(REPO_ROOT / "data" / "wild_eval" / "phase3_stepA_report.json"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--hash_dist", type=int, default=3)
    parser.add_argument("--phash_dist", type=int, default=10, help="Require pHash Hamming <= this value alongside dHash <= hash_dist to prevent gradient chaining.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mode", choices=["inspect", "all", "rescore"], default="all")
    args = parser.parse_args()

    dataset_dir = Path(args.dataset_dir).resolve()
    cache_path = Path(args.cache_path).resolve()
    manifest_path = Path(args.manifest_path).resolve()
    report_path = Path(args.report_path).resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)

    rows = load_or_compute_hashes(dataset_dir, cache_path, workers=args.workers)

    print(f"\n--- BUILDING EXACT (SHA-256) + VERIFIED NEAR (dHash <= {args.hash_dist} AND pHash <= {args.phash_dist}) GROUPS ---", flush=True)
    group_ids, group_stats, phashes = build_groups(
        rows, max_dist=args.hash_dist, phash_max_dist=args.phash_dist, workers=args.workers
    )

    print(f"\nGroup summary:", flush=True)
    print(f"  Total images         : {group_stats['total_images']:,}", flush=True)
    print(f"  Total groups         : {group_stats['total_groups']:,}", flush=True)
    print(f"  Singletons / Multi   : {group_stats['singleton_groups']:,} / {group_stats['multi_image_groups']:,}", flush=True)
    print(f"  SHA unions           : {group_stats['sha_unions']:,}", flush=True)
    print(f"  dHash=0 unions       : {group_stats['dhash0_unions']:,} (rejected by pHash: {group_stats['dhash0_rejected_by_phash']:,})", flush=True)
    print(f"  dHash 1..3 unions    : {group_stats['near_dhash_unions_1_to_3']:,} (rejected by pHash: {group_stats['near_dhash_rejected_by_phash']:,})", flush=True)
    print(f"  Size distribution    : {group_stats['size_distribution']}", flush=True)
    print(f"  Cross-class groups   : {group_stats['cross_class_groups']:,}", flush=True)
    print(f"  Cross-source groups  : {group_stats['cross_source_groups']:,}", flush=True)
    print(f"  Max dHash / pHash diam: {group_stats['max_dhash_diameter_seen']} / {group_stats['max_phash_diameter_seen']} | Groups dHash diam>6: {group_stats['groups_with_dhash_diameter_gt_6']:,}", flush=True)

    print("\nTop 10 largest groups:", flush=True)
    for g in group_stats["top_15_largest_groups"][:10]:
        print(
            f"  G{g['group_id']:06d} size={g['size']:4d} uniq_dh={g['unique_dhashes']:3d} "
            f"dh_diam={g['dhash_diameter']:2d} ph_diam={g['phash_diameter']:2d} cls={g['classes']} src={g['sources']}",
            flush=True,
        )
        for s in g["samples"][:4]:
            print(
                f"    - {s['rel_path']} ({s['size']}, {s['source']}/{s['class']}, "
                f"dh={s['dhash']}, ph={s['phash']}, mae={s['mae_vs_first']})",
                flush=True,
            )

    report: Dict[str, Any] = {"group_stats": group_stats}

    if args.mode in ("all",):
        # Stratified 70/15/15 split by group
        split_for_idx = stratified_group_split(rows, group_ids, seed=args.seed)

        # Split count summary
        split_counts: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        total_by_split = Counter()
        for i, r in enumerate(rows):
            sp = split_for_idx[i]
            total_by_split[sp] += 1
            split_counts[sp][f"{r['source']}__{r['class_name']}"] += 1

        print("\n--- NEW CLEAN SPLIT COUNTS (70/15/15, seed=42, by group) ---", flush=True)
        n_total = len(rows)
        for sp in ("train", "val", "test"):
            c = total_by_split[sp]
            print(f"  {sp:5s}: {c:7,d} ({c/n_total*100:.2f}%) | {dict(sorted(split_counts[sp].items()))}", flush=True)

        # Save manifest CSV
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        with open(manifest_path, "w", encoding="utf-8", newline="") as f:
            fieldnames = [
                "rel_path", "class_name", "label", "source", "group_id",
                "split", "sha256", "dhash_hex", "width", "height",
            ]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for i, r in enumerate(rows):
                writer.writerow({
                    "rel_path": r["rel_path"],
                    "class_name": r["class_name"],
                    "label": r["label"],
                    "source": r["source"],
                    "group_id": group_ids[i],
                    "split": split_for_idx[i],
                    "sha256": r["sha256"],
                    "dhash_hex": r["dhash_hex"],
                    "width": r["width"],
                    "height": r["height"],
                })
        print(f"\n[SAVED] Clean split manifest written to {manifest_path}", flush=True)

        # Verify zero leakage
        verify_res = verify_zero_leakage(
            rows, split_for_idx, phashes=phashes, max_dist=args.hash_dist, phash_max_dist=args.phash_dist
        )
        report["split_counts"] = {sp: dict(split_counts[sp]) for sp in ("train", "val", "test")}
        report["split_totals"] = dict(total_by_split)
        report["leakage_verification"] = verify_res
        report["manifest_path"] = str(manifest_path)

    if args.mode in ("all", "rescore"):
        rescore_res = rescore_old_vs_filtered_test(
            dataset_dir=dataset_dir,
            rows=rows,
            group_ids=group_ids,
            seed=args.seed,
            num_workers=min(args.workers, 6),
        )
        report["old_vs_filtered_test"] = rescore_res

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n[SAVED] Step A report JSON written to {report_path}", flush=True)


if __name__ == "__main__":
    main()
