"""Round 12 test-set comparison. Rules fixed in round12_unified/README.md before any result was seen.

  test set only (70 files of the data root the runs were scored on; checked against the
  predictions, so scores from two test-set versions can never be mixed);
  seed-paired differences, 95% seed-bootstrap interval (10,000 resamples), bands
  T_inner 0.02, T_outer 0.05, T_avg 0.08 C; verdicts as in the post-hoc studies.
  Q1  A_input - B_C12          how much worse variant A is than variant B (Arnold's question)
  Q2  A_input - A_direct       variant A before and after moving T_outer / T_avg to the input reference
  Q3  B_C12_lsr - B_C12,       loss on the standardized residuals vs the default loss (S10 seeds)
      A_input_lsr - A_input
  ref B_C12 - A_direct         the physics-reference gain on this data (Round 11's Q1)
Descriptive only, never a verdict: cases won, seeds won, epochs, validation numbers.

Usage (from src/models/GRU, after round10_posthoc/plot_test_posthoc.py has scored every run):
  python round12_unified/analyze_round12.py --runs-root runs --data-root ../../../data_2026-11-30 --out round12_results
"""
import argparse
import glob
import hashlib
import json
import os

import numpy as np
import pandas as pd

CH = ["T_inner", "T_outer", "T_avg"]
COLS = ["MAE_T_inner (C)", "MAE_T_outer (C)", "MAE_T_avg (C)"]
BAND = {"T_inner": 0.02, "T_outer": 0.05, "T_avg": 0.08}
STEM = "forward_direct_Tin-anchor_l1_w1-6-3_oth-abs_h128x1dp0.0_"
ARMS = {  # arm: (run-dir pattern, seeds, physics level the test scoring must have used)
    "A_direct": ("r12_" + STEM + "ep2000_nd1130_seed*", 20, "none"),
    "B_C12": ("r12_" + STEM + "phir_ep2000_nd1130_seed*", 20, "nominal"),
    "A_input": ("r12in_" + STEM + "phir_ep2000_nd1130_seed*", 20, "input"),
    "B_C12_lsr": ("r12_" + STEM + "lsr_phir_ep2000_nd1130_seed*", 10, "nominal"),
    "A_input_lsr": ("r12in_" + STEM + "lsr_phir_ep2000_nd1130_seed*", 10, "input"),
}
PAIRS = [("A_input", "B_C12", "Q1 variant A (input reference) vs variant B (1-D reference)"),
         ("A_input", "A_direct", "Q2 variant A: input reference vs absolute T_outer / T_avg"),
         ("B_C12_lsr", "B_C12", "Q3 loss on the standardized residuals, variant B"),
         ("A_input_lsr", "A_input", "Q3 loss on the standardized residuals, variant A"),
         ("B_C12", "A_direct", "reference: 1-D reference vs today's variant A")]


def seed_of(d):
    return int(os.path.basename(d.rstrip("/\\")).rsplit("_seed", 1)[1])


def test_files(data_root):
    paths = sorted(glob.glob(os.path.join(data_root, "Test_70_cases", "**", "*.csv"), recursive=True))
    if len(paths) != 70:
        raise SystemExit("expected 70 test files under %s, found %d" % (data_root, len(paths)))
    return paths


def test_digest(paths):
    h = hashlib.sha256()
    for p in paths:
        with open(p, "rb") as f:
            h.update(hashlib.md5(f.read().replace(b"\r\n", b"\n")).hexdigest().encode())
    return h.hexdigest()


def check_scored_on(run_dir, t_inputs):
    """The run's saved test actuals must be the given test files (input column, same order)."""
    z = np.load(os.path.join(run_dir, "variants", "forward_direct", "predictions_test_posthoc.npz"), allow_pickle=True)
    acts = list(z["inv_actuals"])
    if len(acts) != len(t_inputs):
        raise SystemExit("%s: %d scored cases, %d test files" % (run_dir, len(acts), len(t_inputs)))
    for a, t_input in zip(acts, t_inputs):
        a = np.asarray(a, float)[:, 4]
        if not np.allclose(a, t_input[-len(a):], atol=1e-4):
            raise SystemExit("%s was scored on a different test set than --data-root" % run_dir)


def load_arm(root, pattern, n_seeds, level, t_inputs):
    dirs = sorted(glob.glob(os.path.join(root, pattern)))
    if len(dirs) != n_seeds:
        raise SystemExit("%s: expected %d runs, found %d" % (pattern, n_seeds, len(dirs)))
    scores, rows = {}, []
    for d in dirs:
        v = os.path.join(d, "variants", "forward_direct")
        agg = json.load(open(os.path.join(v, "test_posthoc_aggregate.json"), encoding="utf-8"))
        recorded = {"inlet": "input"}.get(agg.get("physics_level"), agg.get("physics_level"))  # old name of the level
        if recorded != level:
            raise SystemExit("%s scored with physics level %r, expected %r" % (d, agg.get("physics_level"), level))
        check_scored_on(d, t_inputs)
        t = pd.read_csv(os.path.join(v, "summary_errors_test_posthoc.csv"))
        t = t[t["Case"] != "AVERAGE"].set_index("Case")[COLS]
        t.columns = CH
        if len(t) != 70:
            raise SystemExit("expected 70 test cases in " + v)
        s = seed_of(d)
        scores[s] = t.sort_index()
        meta = json.load(open(os.path.join(v, "meta.json"), encoding="utf-8"))
        val = pd.read_csv(os.path.join(v, "summary_errors_val.csv"))
        val = val[val["Case"] != "AVERAGE"]
        r = dict(seed=s, total_epoch=meta.get("Total_Epoch"), best_epoch=meta.get("Best_Epoch"))
        r.update(dict(("test_" + c, scores[s][c].mean()) for c in CH))
        r.update(dict(("val_" + c, val[col].mean()) for c, col in zip(CH, COLS)))
        rows.append(r)
    return scores, rows


def boot(D, rng, n=10000):
    d = D.mean(axis=1)
    v = rng.choice(d, size=(n, len(d)), replace=True).mean(axis=1)
    return float(d.mean()), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def verdict(m, lo, hi, band):
    if hi < 0:
        return "better" if -m > band else "better, inside band"
    if lo > 0:
        return "worse" if m > band else "worse, inside band"
    return "unresolved"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", default="runs")
    ap.add_argument("--data-root", required=True, help="the data root whose Test_70_cases the runs were scored on")
    ap.add_argument("--out", default="round12_results")
    args = ap.parse_args(argv)
    paths = test_files(os.path.abspath(args.data_root))
    t_inputs = [pd.read_csv(p)["Input Temperature (C)"].to_numpy(float) for p in paths]
    os.makedirs(args.out, exist_ok=True)

    data, run_rows = {}, []
    for a, (pattern, n, level) in ARMS.items():
        data[a], rows = load_arm(os.path.abspath(args.runs_root), pattern, n, level, t_inputs)
        run_rows += [dict(r, arm=a) for r in rows]
    cases = data["B_C12"][sorted(data["B_C12"])[0]].index
    if any(not data[a][s].index.equals(cases) for a in data for s in data[a]):
        raise SystemExit("case lists differ")
    per_run = pd.DataFrame(run_rows)
    per_run.to_csv(os.path.join(args.out, "per_run.csv"), index=False, float_format="%.4f")

    arm_rows = []
    for a in ARMS:
        g = per_run[per_run["arm"] == a]
        r = {"arm": a, "seeds": len(g)}
        for c in CH:
            r["test_" + c], r["test_" + c + "_sd"] = g["test_" + c].mean(), g["test_" + c].std(ddof=1)
        r["test_mean3"] = g[["test_" + c for c in CH]].mean(axis=1).mean()
        for c in CH:
            r["val_" + c] = g["val_" + c].mean()
        r["epochs_median"], r["best_epoch_median"] = g["total_epoch"].median(), g["best_epoch"].median()
        arm_rows.append(r)
    arm_tab = pd.DataFrame(arm_rows)
    arm_tab.to_csv(os.path.join(args.out, "arm_table.csv"), index=False, float_format="%.4f")

    rng = np.random.default_rng(20261130)
    prow = []
    for a, b, label in PAIRS:
        seeds = sorted(set(data[a]) & set(data[b]))
        r = {"first": a, "second": b, "question": label, "seeds": len(seeds)}
        for c in CH:
            D = np.stack([data[a][s][c].values - data[b][s][c].values for s in seeds])
            m, lo, hi = boot(D, rng)
            r[c], r[c + "_lo"], r[c + "_hi"] = m, lo, hi
            r[c + "_rel_pct"] = 100.0 * m / np.mean([data[b][s][c].mean() for s in seeds])
            r[c + "_cases_first_better"] = int((D.mean(axis=0) < 0).sum())
            r[c + "_seeds_first_better"] = int((D.mean(axis=1) < 0).sum())
            r[c + "_verdict"] = verdict(m, lo, hi, BAND[c])
        prow.append(r)
    paired = pd.DataFrame(prow)
    paired.to_csv(os.path.join(args.out, "paired.csv"), index=False, float_format="%.4f")
    with open(os.path.join(args.out, "test_set.json"), "w", encoding="utf-8") as f:
        json.dump({"data_root": os.path.abspath(args.data_root), "test_files_digest": test_digest(paths)}, f, indent=1)

    pd.set_option("display.width", 250)
    print(arm_tab[["arm", "seeds"] + ["test_" + c for c in CH] + ["test_" + c + "_sd" for c in CH]
                  + ["test_mean3", "epochs_median", "best_epoch_median"]].round(3).to_string(index=False))
    for r in prow:
        print("%-11s - %-9s  " % (r["first"], r["second"]) + "  ".join(
            "%s %+.3f [%+.3f,%+.3f] (%+.0f%%, cases %d/70, seeds %d/%d) %s"
            % (c[2:], r[c], r[c + "_lo"], r[c + "_hi"], r[c + "_rel_pct"], r[c + "_cases_first_better"],
               r[c + "_seeds_first_better"], r["seeds"], r[c + "_verdict"]) for c in CH))


if __name__ == "__main__":
    main()
