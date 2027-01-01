"""Input-temperature reference for variant A of Round 12 (2026-11-30): round10_resources/physics/input_nd1130/.

Arnold (meeting 2026-11-24) asked for one pre-processing rule per variant: A uses the input temperature
as the reference for all three outputs, B uses the 1-D physics model for all three.
T_inner already does this in both variants: its anchor is Input(t+1) + mean + sd * z, and in the
1-D model (physics_reference.simulate) the inner wall IS the input temperature (T_inner_phys =
boundary), so the input temperature is also B's 1-D reference for T_inner. For T_outer and T_avg, variant A
reuses B's code path unchanged (PHYS_MODE, physics_reference residual heads, C12 env) with
reference files whose T_outer_phys and T_avg_line_phys are the input temperature itself:
prediction = Input(t+1) + mean + sd * z for every channel. Under C12 the two reference curves are
also model inputs, so A gets the input temperature there too (three copies of the same series); the only
difference between A and B is which curve the residual is taken against.

Same .npz format as round10_resources/physics/nominal*, one file per training and validation
file of splits/newdata_1130_s42.json, plus index_input_nd1130.csv. Test files get the same
reference at scoring time (round10_posthoc/plot_test_posthoc.py, level "input", chosen from the
run's recorded physics_cache_dir).

Usage (from src/models/GRU):  python round12_unified/build_input_cache.py [--data-root PATH]
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "round12_unified"))
import make_split_r12 as r12split  # noqa: E402

SPLIT = os.path.join(HERE, "splits", r12split.OUT_NAME)
OUT = os.path.join(HERE, "round10_resources", "physics", "input_nd1130")


def cache_name(key):
    return key.replace("\\", "/").replace("/", "__") + ".npz"


def is_complete(out=OUT, split=SPLIT):
    spec = json.load(open(split, encoding="utf-8"))
    return all(os.path.isfile(os.path.join(out, cache_name(k))) for k in spec["train"] + spec["val"])


def build(data_root, out=OUT, split=SPLIT):
    spec = json.load(open(split, encoding="utf-8"))
    train_dir = os.path.join(data_root, spec["train_subdir"])
    os.makedirs(out, exist_ok=True)
    rows = []
    for which in ("train", "val"):
        for key in spec[which]:
            df = pd.read_csv(os.path.join(train_dir, *key.split("/")))
            time = df["Time (s)"].to_numpy(dtype=float)
            t_input = df["Input Temperature (C)"].to_numpy(dtype=float)
            name = cache_name(key)
            np.savez(os.path.join(out, name), time=time, T_inner_phys=t_input, T_outer_phys=t_input,
                     T_avg_line_phys=t_input, T_avg_volume_phys=t_input, reference=np.str_("input"), key=np.str_(key))
            folder, file = key.split("/", 1)
            rows.append(dict(key=key, folder=folder, file=file, set=which, param_set="input",
                             path=os.path.basename(out) + "/" + name))
    with open(os.path.join(os.path.dirname(out), "index_%s.csv" % os.path.basename(out)), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("input reference cache %s: %d files" % (out, len(rows)), flush=True)
    return len(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=r12split.default_data_root())
    args = ap.parse_args(argv)
    build(os.path.abspath(args.data_root))


if __name__ == "__main__":
    main()
