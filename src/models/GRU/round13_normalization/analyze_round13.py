"""Round 13 test-set comparison. Rules fixed in round13_normalization/README.md before any result.

Same rules as Round 12 (test set only, seed-paired differences, 95% seed-bootstrap interval with
10,000 resamples, bands T_inner 0.02 / T_outer 0.05 / T_avg 0.08 C). The Round 12 runs of A_input,
B_C12 and A_direct are read from the same --runs-root and must be scored on the same test files.

Usage (from src/models/GRU, after round10_posthoc/plot_test_posthoc.py has scored every run):
  python round13_normalization/analyze_round13.py --runs-root runs --data-root ../../../data_2026-11-30 --out round13_results
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "round12_unified"))
import analyze_round12 as a12  # noqa: E402

CH, BAND = a12.CH, a12.BAND
RMSE = ["RMSE_T_inner (C)", "RMSE_T_outer (C)", "RMSE_T_avg (C)"]
R13 = "r13_forward_direct_Tin-arfed_l1_w1-6-3_oth-%s_h128x1dp0.0_%sep2000_nd1130_seed*"
ARMS = {  # arm: (run-dir pattern, seeds, physics level the test scoring must have used)
    "N0": (R13 % ("abs", ""), 20, "none"),
    "A_input": a12.ARMS["A_input"],
    "D_step": (R13 % ("ratio_input", "rtR3ks_"), 20, "none"),
    "D_step_lrt": (R13 % ("ratio_input", "lrt_rtR3ks_"), 20, "none"),
    "D_init": (R13 % ("ratio_input", "rtR3ki_"), 20, "none"),
    "D_init_lrt": (R13 % ("ratio_input", "lrt_rtR3ki_"), 20, "none"),
    "B_C12": a12.ARMS["B_C12"],
    "A_direct": a12.ARMS["A_direct"],
}
LABEL = {"N0": "no normalization", "A_input": "Method 1, subtract T_in(t)", "D_step": "Method 1, divide by T_in(t)",
         "D_step_lrt": "  same, loss on the ratio", "D_init": "Method 1, divide by T_in(0)",
         "D_init_lrt": "  same, loss on the ratio", "B_C12": "Method 2, 1-D model", "A_direct": "T_inner on T_in, others direct"}
PAIRS = ([(a, "N0", "Q1 against no normalization") for a in ("A_input", "D_step", "D_step_lrt", "D_init", "D_init_lrt", "B_C12")]
         + [(a, "A_input", "Q2 divide instead of subtract") for a in ("D_step", "D_init")]
         + [("D_init", "D_step", "Q3 constant instead of per-step divisor"), ("D_init_lrt", "D_step_lrt", "Q3 constant instead of per-step divisor")]
         + [("D_step_lrt", "D_step", "Q4 loss on the ratio"), ("D_init_lrt", "D_init", "Q4 loss on the ratio")]
         + [(a, "B_C12", "Q5 Method 1 by division against Method 2") for a in ("D_step", "D_init")]
         + [("N0", "A_direct", "reference: dropping the T_inner reference")])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", default="runs")
    ap.add_argument("--data-root", required=True, help="the data root whose Test_70_cases the runs were scored on")
    ap.add_argument("--out", default="round13_results")
    args = ap.parse_args(argv)
    root = os.path.abspath(args.runs_root)
    paths = a12.test_files(os.path.abspath(args.data_root))
    t_inputs = [pd.read_csv(p)["Input Temperature (C)"].to_numpy(float) for p in paths]
    os.makedirs(args.out, exist_ok=True)

    data, run_rows = {}, []
    for a, (pattern, n, level) in ARMS.items():
        data[a], rows = a12.load_arm(root, pattern, n, level, t_inputs)
        for r, d in zip(rows, sorted(a12.glob.glob(os.path.join(root, pattern)))):
            t = pd.read_csv(os.path.join(d, "variants", "forward_direct", "summary_errors_test_posthoc.csv"))
            t = t[t["Case"] != "AVERAGE"]
            run_rows.append(dict(r, arm=a, **{"rmse_" + c: t[col].mean() for c, col in zip(CH, RMSE)}))
    cases = data["N0"][sorted(data["N0"])[0]].index
    if any(not data[a][s].index.equals(cases) for a in data for s in data[a]):
        raise SystemExit("case lists differ")
    per_run = pd.DataFrame(run_rows)
    per_run.to_csv(os.path.join(args.out, "per_run.csv"), index=False, float_format="%.5f")

    arm_rows = []
    for a in ARMS:
        g = per_run[per_run["arm"] == a]
        r = {"arm": a, "what": LABEL[a], "seeds": len(g)}
        for c in CH:
            r["MAE_" + c], r["MAE_" + c + "_sd"] = g["test_" + c].mean(), g["test_" + c].std(ddof=1)
        for c in CH:
            r["RMSE_" + c] = g["rmse_" + c].mean()
        r["epochs_median"], r["best_epoch_median"] = g["total_epoch"].median(), g["best_epoch"].median()
        r["capped_2000"] = int((g["total_epoch"] >= 2000).sum())
        arm_rows.append(r)
    arm_tab = pd.DataFrame(arm_rows)
    arm_tab.to_csv(os.path.join(args.out, "arm_table.csv"), index=False, float_format="%.4f")

    rng = np.random.default_rng(20261231)
    prow = []
    for a, b, label in PAIRS:
        seeds = sorted(set(data[a]) & set(data[b]))
        r = {"first": a, "second": b, "question": label, "seeds": len(seeds)}
        for c in CH:
            D = np.stack([data[a][s][c].values - data[b][s][c].values for s in seeds])
            m, lo, hi = a12.boot(D, rng)
            r[c], r[c + "_lo"], r[c + "_hi"] = m, lo, hi
            r[c + "_rel_pct"] = 100.0 * m / np.mean([data[b][s][c].mean() for s in seeds])
            r[c + "_cases_first_better"] = int((D.mean(axis=0) < 0).sum())
            r[c + "_seeds_first_better"] = int((D.mean(axis=1) < 0).sum())
            r[c + "_verdict"] = a12.verdict(m, lo, hi, BAND[c])
        prow.append(r)
    pd.DataFrame(prow).to_csv(os.path.join(args.out, "paired.csv"), index=False, float_format="%.4f")

    # Descriptive split, defined on the inputs only: does the input jump by more than 2 C in one step?
    jump = dict((os.path.basename(p), float(np.abs(np.diff(t)).max())) for p, t in zip(paths, t_inputs))
    key = [next((j for j in jump if j == os.path.basename(str(c)) or os.path.splitext(j)[0] == str(c)), None) for c in cases]
    if any(k is None for k in key):
        print("note: case names do not match the test file names; split by input jumps skipped")
    else:
        mask = np.array([jump[k] > 2.0 for k in key])
        srow = []
        for a in ARMS:
            M = np.stack([data[a][s][CH].values for s in sorted(data[a])]).mean(axis=0)
            for name, sel in (("input jumps > 2 C", mask), ("smooth input", ~mask)):
                srow.append(dict(arm=a, files=name, n=int(sel.sum()), **{c: M[sel, j].mean() for j, c in enumerate(CH)}))
        split = pd.DataFrame(srow)
        split.to_csv(os.path.join(args.out, "by_input_jumps.csv"), index=False, float_format="%.4f")
    with open(os.path.join(args.out, "test_set.json"), "w", encoding="utf-8") as f:
        json.dump({"data_root": os.path.abspath(args.data_root), "test_files_digest": a12.test_digest(paths)}, f, indent=1)

    pd.set_option("display.width", 250)
    print(arm_tab.round(3).to_string(index=False))
    for r in prow:
        print("%-10s - %-10s " % (r["first"], r["second"]) + "  ".join(
            "%s %+.3f [%+.3f,%+.3f] (%+.0f%%, seeds %d/%d) %s"
            % (c[2:], r[c], r[c + "_lo"], r[c + "_hi"], r[c + "_rel_pct"], r[c + "_seeds_first_better"], r["seeds"], r[c + "_verdict"])
            for c in CH))
    if all(k is not None for k in key):
        print(split.pivot(index="arm", columns="files", values=CH).loc[list(ARMS)].round(3).to_string())


if __name__ == "__main__":
    main()
