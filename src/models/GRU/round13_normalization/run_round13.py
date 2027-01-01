"""Round 13 (2026-12-31): no normalization, and Method 1 by division.

Requests from Arnold, group meeting 2026-12-03 (see README.md):
  1. Add a baseline without any reference, to show what the normalization buys.
  2. Method 1: divide by the input temperature instead of subtracting it, in one unit, and try
     four combinations: divide by the input at every step or by one constant per run, and compute
     the loss after multiplying back or on the ratio itself.

Arms (registered Round 10 envs, h128; same data, split and seeds as Round 12):
  N0           C14: no reference for any output, all three predicted directly
  D_step       R3, T / Input(t+1), loss after multiplying back
  D_step_lrt   same, loss on the ratio
  D_init       R3, T / Input(0), loss after multiplying back
  D_init_lrt   same, loss on the ratio
Both sides of every ratio are in Kelvin (RATIO_REF=kelvin_step / kelvin_init).
Method 1 by subtraction (A_input) and Method 2 (B_C12) are the Round 12 runs and are not rerun.
Sealed (validation only); score the test set afterwards with round10_posthoc/plot_test_posthoc.py.
One queue over all arms, S10 seeds first. Resume-safe: rerun the same command.

Usage (from src/models/GRU):
  python round13_normalization/run_round13.py --dry-run
  nohup python round13_normalization/run_round13.py > round13_run.log 2>&1 &
  python round13_normalization/run_round13.py --smoke      # 2 epochs, seed 7, every arm, prefix r13smoke
"""
import argparse
import concurrent.futures
import copy
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "round12_unified"))

import run_round12 as r12  # noqa: E402  (also puts HERE and newdata_rerun on sys.path and moves to HERE)

p, r12split, NOMINAL = r12.p, r12.r12split, r12.NOMINAL
PREFIX = "r13"
# name: (registered env, divisor, loss space)
ARMS = {
    "N0": ("C14", None, "scaled"),
    "D_step": ("R3", "kelvin_step", "scaled"),
    "D_step_lrt": ("R3", "kelvin_step", "ratio"),
    "D_init": ("R3", "kelvin_init", "scaled"),
    "D_init_lrt": ("R3", "kelvin_init", "ratio"),
}
TAGS = {"kelvin_step": "_rtR3ks_", "kelvin_init": "_rtR3ki_"}


def build_arms(names, data_root, seed_set="S20", smoke=False):
    pr = p.protocol()
    table = {a["arm"]: a for a in p.full_arm_table(pr)}
    arms = []
    for name in names:
        registered, divisor, loss_space = ARMS[name]
        base = table[registered]
        e = base["env"]
        if e.get("TAVG_MASK") != "split" or e.get("HIDDEN_SIZE") != "128" or e.get("TINNER_MODE") != "arfed" or e.get("PHYS_MODE"):
            raise RuntimeError("registered %s env changed: %r" % (registered, e))
        a = copy.deepcopy(base)
        a["env"].update(DATA_ROOT=data_root, SPLIT_NAME=r12split.OUT_NAME, TAVG_MASK="", TINNER_MASK="",
                        PHYSICS_CACHE_DIR=NOMINAL, RUN_PREFIX=PREFIX + ("smoke" if smoke else ""),
                        LOSS_SPACE=loss_space)
        if divisor:
            a["env"]["RATIO_REF"] = divisor
        if smoke:
            a["env"]["MAX_EPOCHS"] = "2"
        a["arm"] = "R13_%s%s" % (name, "_smoke" if smoke else "")
        a["stage"], a["condition"] = "ROUND13", None
        a["seeds"] = [7] if smoke else list(map(int, pr["seeds"][seed_set]))
        arms.append((a, base, divisor))
    p.resolve_names([a for a, _, _ in arms])
    for a, _, divisor in arms:
        n = a["run_name"]
        if not n.startswith(a["env"]["RUN_PREFIX"] + "_") or "_%s" % r12split.TAG not in n:
            raise RuntimeError("unexpected run name: " + n)
        if (divisor is not None and TAGS[divisor] not in n) or (divisor is None and "_rt" in n):
            raise RuntimeError("divisor tag wrong in run name: " + n)
        if (a["env"]["LOSS_SPACE"] == "ratio") != ("_lrt" in n):
            raise RuntimeError("loss-space tag wrong in run name: " + n)
    return arms


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default=",".join(ARMS), help="comma list from %s" % list(ARMS))
    ap.add_argument("--seeds", default="S20", choices=("S10", "S20"))
    ap.add_argument("--workers", type=int, default=8, help="training runs at once (one queue over all arms)")
    ap.add_argument("--threads", type=int, default=1, help="CPU threads per training run (0 = PyTorch default)")
    ap.add_argument("--data-root", default=r12split.default_data_root())
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="2-epoch end-to-end check on seed 7, every arm")
    args = ap.parse_args(argv)
    names = [n.strip() for n in args.arms.split(",") if n.strip()]
    if not names or any(n not in ARMS for n in names):
        raise SystemExit("--arms must be a comma list from %s" % list(ARMS))
    data_root = os.path.abspath(args.data_root)
    p.set_cpu_threads(args.threads)

    spec = r12.check_data(data_root)
    if not r12.bpc.is_complete():
        r12.bpc.build(data_root)
    arms = build_arms(names, data_root, args.seeds, args.smoke)
    s10 = list(map(int, p.protocol()["seeds"]["S10"]))
    print("data %s: train %d, val %d, drop %d" % (data_root, spec["n_train"], spec["n_val"], spec["n_drop"]), flush=True)

    def done(a, s):
        return os.path.isfile(os.path.join(HERE, "runs", "%s_seed%d" % (a["run_name"], s), "variants", p.VARIANT, "done.flag"))

    jobs = []
    for first in (True, False):                     # S10 seeds of every arm first, then the rest of S20
        for a, _, _ in arms:
            jobs += [(a, s) for s in a["seeds"] if (s in s10 or args.smoke) == first]
    for a, base, _ in arms:
        diff = sorted(k for k in set(a["env"]) | set(base["env"]) if a["env"].get(k) != base["env"].get(k))
        print("%s  %s\n  differs from %s in %s\n  done %d/%d"
              % (a["arm"], a["run_name"], base["arm"], diff, sum(done(a, s) for s in a["seeds"]), len(a["seeds"])), flush=True)
    todo = [(a, s) for a, s in jobs if not done(a, s)]
    print("planned %d runs (%d already done, skipped), %d workers x %d threads"
          % (len(todo), len(jobs) - len(todo), args.workers, args.threads), flush=True)
    if args.dry_run:
        return
    failed = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = dict((pool.submit(p.launch_arm, dict(a, seeds=[s]), 1, None), (a["arm"], s)) for a, s in todo)
        for fut in concurrent.futures.as_completed(futures):
            try:
                fut.result()
            except BaseException as e:              # keep the other runs going, report at the end
                failed.append((futures[fut], repr(e)))
                print("FAILED %s seed%d: %r" % (futures[fut][0], futures[fut][1], e), flush=True)
    if failed:
        raise SystemExit("%d run(s) failed: %s" % (len(failed), failed))
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
