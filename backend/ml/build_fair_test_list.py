#!/usr/bin/env python3
"""
build_fair_test_list.py - Builds the fair comparison test list for Phase 3 Step C.

Definition:
  Images that are in BOTH:
    1. The NEW clean test split (`split_manifest_v1.csv` where `split == 'test'`), AND
    2. The FILTERED old test set (old `seed=42` random_split test images that have NO
       exact SHA-256 and NO verified near-duplicate [dHash <= 3 AND pHash <= 10] in the
       old train or old validation sets).

Why this matters:
  - Old models were trained on old train; evaluating them on any old-train image leaks.
  - New `_v2data` models are trained on new train; evaluating them on any new-train image leaks.
  - The intersection contains ONLY images strictly unseen by BOTH old and new models!
"""

import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, Set

import torch
from torch.utils.data import random_split
from torchvision import datasets

SCRIPT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = SCRIPT_DIR.parent
REPO_ROOT = BACKEND_DIR.parent


def main() -> None:
    dataset_dir = BACKEND_DIR / "ml" / "data" / "merged_dataset"
    manifest_path = BACKEND_DIR / "ml" / "data" / "split_manifest_v1.csv"
    out_csv = BACKEND_DIR / "ml" / "data" / "fair_test_list_v1.csv"
    summary_json = REPO_ROOT / "data" / "wild_eval" / "phase3_stepB_fair_test_summary.json"

    # 1. Load new split manifest
    rel_to_row: Dict[str, Dict[str, str]] = {}
    new_train_val_groups: Set[int] = set()
    new_test_rels: Set[str] = set()
    with open(manifest_path, "r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            rel = r["rel_path"]
            rel_to_row[rel] = r
            gid = int(r["group_id"])
            if r["split"] == "test":
                new_test_rels.add(rel)
            else:
                new_train_val_groups.add(gid)

    # 2. Reconstruct old seed=42 random_split over ImageFolder
    raw_ds = datasets.ImageFolder(root=str(dataset_dir))
    total = len(raw_ds)
    train_size = int(0.70 * total)
    val_size = int(0.15 * total)
    test_size = total - train_size - val_size
    gen = torch.Generator().manual_seed(42)
    old_train_sub, old_val_sub, old_test_sub = random_split(
        raw_ds, [train_size, val_size, test_size], generator=gen
    )

    old_train_val_groups: Set[int] = set()
    for oi in list(old_train_sub.indices) + list(old_val_sub.indices):
        rel = os.path.relpath(raw_ds.samples[oi][0], str(dataset_dir))
        if rel in rel_to_row:
            old_train_val_groups.add(int(rel_to_row[rel]["group_id"]))

    # 3. Filtered old test = old test whose group_id is NOT in old_train_val_groups
    filtered_old_test_rels: Set[str] = set()
    for oi in old_test_sub.indices:
        rel = os.path.relpath(raw_ds.samples[oi][0], str(dataset_dir))
        if rel in rel_to_row and int(rel_to_row[rel]["group_id"]) not in old_train_val_groups:
            filtered_old_test_rels.add(rel)

    # 4. Fair comparison list = intersection(new_test, filtered_old_test)
    fair_rels = sorted(new_test_rels & filtered_old_test_rels)

    # Sanity checks: zero overlap with new train/val groups AND old train/val groups!
    for rel in fair_rels:
        gid = int(rel_to_row[rel]["group_id"])
        assert gid not in new_train_val_groups, f"Leak into new train/val: {rel}"
        assert gid not in old_train_val_groups, f"Leak into old train/val: {rel}"

    # Count by source and class
    counts = Counter()
    source_totals = Counter()
    class_totals = Counter()
    out_rows = []
    for rel in fair_rels:
        r = rel_to_row[rel]
        counts[(r["source"], r["class_name"])] += 1
        source_totals[r["source"]] += 1
        class_totals[r["class_name"]] += 1
        out_rows.append({
            "rel_path": rel,
            "class_name": r["class_name"],
            "label": r["label"],
            "source": r["source"],
            "group_id": r["group_id"],
            "sha256": r["sha256"],
        })

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["rel_path", "class_name", "label", "source", "group_id", "sha256"])
        writer.writeheader()
        writer.writerows(out_rows)

    summary = {
        "new_test_total": len(new_test_rels),
        "filtered_old_test_total": len(filtered_old_test_rels),
        "fair_test_total": len(fair_rels),
        "by_source": dict(sorted(source_totals.items())),
        "by_class": dict(sorted(class_totals.items())),
        "by_source_and_class": {f"{s}/{c}": n for (s, c), n in sorted(counts.items())},
        "zero_overlap_with_old_and_new_train_val": True,
        "output_csv": str(out_csv),
    }
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=== FAIR COMPARISON TEST LIST BUILT ===")
    print(f"New clean test total      : {len(new_test_rels):,}")
    print(f"Filtered old test total   : {len(filtered_old_test_rels):,}")
    print(f"Fair list (intersection)  : {len(fair_rels):,}")
    print(f"By source                 : {dict(sorted(source_totals.items()))}")
    print(f"By class                  : {dict(sorted(class_totals.items()))}")
    print("By (source, class):")
    for (s, c), n in sorted(counts.items()):
        print(f"  {s:10s} / {c:5s}: {n:,}")
    print(f"Saved CSV                 : {out_csv}")
    print("Leak check                : PASS (0 overlap with old or new train/val groups)")


if __name__ == "__main__":
    main()
