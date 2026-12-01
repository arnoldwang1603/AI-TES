"""Split for Round 12 (2026-11-30): splits/newdata_1130_s42.json.

The 2026-11-30 database (AI-TES/data_2026-11-30) fixes T_inner in the 16 Case 10 files that
newdata_1115_s42.json masked. Everything else is newdata_1115_s42: the same 288 training and 20
validation files, the same 4 drops (duplicates), no T_avg mask. Only the T_inner mask goes.
The script refuses to write unless
  * the training folder has the same 312 file names as data_2026-11-15;
  * every kept file is the concrete-surface T_inner type (|slope| >= 10 s, the test of
    newdata_rerun/make_split.py; the HX-face files had |slope| < 10 s, concrete files 60-92 s);
  * Time and Input are unchanged in every kept file, so the 1-D references in
    round10_resources/physics/nominal_nd1115/ (driven by Input only) still apply.
The json records the md5 digest of the training folder; run_round12.py checks it.

Usage (from src/models/GRU):  python round12_unified/make_split_r12.py [--data-root PATH]
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "newdata_rerun"))
import make_split as nd  # noqa: E402  (newdata_rerun/make_split.py; this file is make_split_r12)

BASE_SPLIT = "newdata_1115_s42.json"
OUT_NAME = "newdata_1130_s42.json"
TAG = "nd1130"
PREV_ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", "data_2026-11-15"))


def default_data_root():
    return os.path.abspath(os.path.join(HERE, "..", "..", "..", "data_2026-11-30"))


def build(data_root):
    train_dir = os.path.join(data_root, nd.TRAIN_SUBDIR)
    prev_dir = os.path.join(PREV_ROOT, nd.TRAIN_SUBDIR)
    keys = nd.train_keys(train_dir)
    if keys != nd.train_keys(prev_dir):
        raise SystemExit("training file names differ from data_2026-11-15")
    base = json.load(open(os.path.join(HERE, "splits", BASE_SPLIT), encoding="utf-8"))
    kept = sorted(base["train"] + base["val"])
    slopes, moved = {}, []
    for k in kept:
        new = pd.read_csv(os.path.join(train_dir, *k.split("/")))
        old = pd.read_csv(os.path.join(prev_dir, *k.split("/")))
        for col in ("Time (s)", "Input Temperature (C)"):
            if len(new) != len(old) or not np.array_equal(new[col].to_numpy(float), old[col].to_numpy(float)):
                moved.append("%s (%s)" % (k, col))
        slopes[k] = nd.tinner_slope(os.path.join(train_dir, *k.split("/")))
    if moved:
        raise SystemExit("Time/Input changed, the 1-D cache would be stale: %s" % moved)
    hx = sorted(k for k, s in slopes.items() if abs(s) < nd.SLOPE_A_MAX_S)
    if hx:
        raise SystemExit("files still have T_inner = Input: %s" % hx)
    spec = dict(base)
    spec.update({
        "tinner_mask": [], "tag": TAG, "split_name": OUT_NAME, "base_split": BASE_SPLIT,
        "data_source": "2026-11-30 download of the Drive folder 'Temperature model_ most-recent-data (auto-updated)' "
                       "(AI-TES/data_2026-11-30)",
        "data_manifest_sha256": nd.manifest_sha256(train_dir, keys),
        "n_tinner_mask_train": 0, "n_tinner_mask_val": 0,
        "note": "Round 12 (2026-11-30): newdata_1115_s42 without the T_inner mask; the 16 Case 10 files have the "
                "concrete-surface T_inner in this database. Same train / val / drop lists and validation swap.",
    })
    return spec, slopes


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=default_data_root())
    args = ap.parse_args(argv)
    spec, slopes = build(os.path.abspath(args.data_root))
    out = os.path.join(HERE, "splits", OUT_NAME)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(spec, f, indent=1, ensure_ascii=False)
    v = list(slopes.values())
    print("wrote %s: train %d, val %d, drop %d, T_inner mask none; T_inner slopes %.1f to %.1f s; data digest %s"
          % (out, spec["n_train"], spec["n_val"], spec["n_drop"], min(v), max(v), spec["data_manifest_sha256"][:16]))


if __name__ == "__main__":
    main()
