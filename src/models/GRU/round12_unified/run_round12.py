"""Round 12 (2026-11-30): one reference rule per variant, and the loss on the normalized difference.

Requests from Arnold, group meeting 2026-11-24 (see README.md):
  1. Variant A uses the input temperature as the reference for all three outputs, variant B the
     1-D physics model for all three. Rerun both on the latest data and report how much worse A is.
  2. Compute the loss on the normalized difference instead of after adding the reference back.

Arms (registered Round 10 envs, h128; data = AI-TES/data_2026-11-30, split newdata_1130_s42):
  A_direct      B2_mask: T_inner on the input anchor, T_outer/T_avg absolute (today's variant A)   S20
  B_C12         C12: 1-D reference for all three (T_inner's 1-D reference is the input)           S20
  A_input       C12 code path with the input as the reference curve (round10_resources/physics/
                input_nd1130, build_input_cache.py); run prefix r12in (input reference)         S20
  B_C12_lsr     B_C12 with LOSS_SPACE=residual (loss on the standardized residuals)                S10
  A_input_lsr   A_input with LOSS_SPACE=residual                                                   S10
Changes vs the registered env, nothing else: DATA_ROOT, SPLIT_NAME, TAVG_MASK="", TINNER_MASK="",
PHYSICS_CACHE_DIR, RUN_PREFIX, LOSS_SPACE. S10 seeds are the first ten of S20, so every run pairs
by seed. Sealed (validation only, 20 validation plots per run); score the test set afterwards with
round10_posthoc/plot_test_posthoc.py (70 plots per run). One job queue over all arms, S10 seeds
first. Resume-safe: rerun the same command.

Usage (from src/models/GRU):
  python round12_unified/run_round12.py --dry-run
  nohup python round12_unified/run_round12.py > round12_run.log 2>&1 &
  python round12_unified/run_round12.py --smoke      # 2 epochs, seed 7, every arm, prefix r12smoke/r12insmoke
"""
import argparse
import concurrent.futures
import copy
import json
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "newdata_rerun"))
sys.path.insert(0, os.path.join(HERE, "round12_unified"))
os.chdir(HERE)

import round10_pipeline as p  # noqa: E402
import make_split as nd  # noqa: E402  (newdata_rerun: manifest helpers)
import build_physics_cache as bpc  # noqa: E402  (newdata_rerun: nominal_nd1115; Input is the same in 11-30)
import make_split_r12 as r12split  # noqa: E402
import build_input_cache as bic  # noqa: E402

NOMINAL, INPUT_REF = bpc.OUT, bic.OUT
# name: (registered env, reference cache, run prefix, loss space, seed set)
ARMS = {
    "A_direct": ("B2_mask", NOMINAL, "r12", "scaled", "S20"),
    "B_C12": ("C12", NOMINAL, "r12", "scaled", "S20"),
    "A_input": ("C12", INPUT_REF, "r12in", "scaled", "S20"),
    "B_C12_lsr": ("C12", NOMINAL, "r12", "residual", "S10"),
    "A_input_lsr": ("C12", INPUT_REF, "r12in", "residual", "S10"),
}


def check_data(data_root):
    spec = json.load(open(os.path.join(HERE, "splits", r12split.OUT_NAME), encoding="utf-8"))
    train_dir = os.path.join(data_root, spec["train_subdir"])
    if not os.path.isdir(train_dir):
        raise SystemExit("no training folder under --data-root %s" % data_root)
    if spec["tag"] != r12split.TAG or spec["tinner_mask"]:
        raise SystemExit("unexpected split %s: tag %r, T_inner mask %d" % (r12split.OUT_NAME, spec["tag"], len(spec["tinner_mask"])))
    keys = nd.train_keys(train_dir)
    if nd.manifest_sha256(train_dir, keys) != spec["data_manifest_sha256"]:
        raise SystemExit("training files under %s differ from the ones %s was made from" % (train_dir, r12split.OUT_NAME))
    test_dir = os.path.join(data_root, "Test_70_cases")
    n_test = sum(1 for dp, _, fs in os.walk(test_dir) for f in fs if f.lower().endswith(".csv"))
    if n_test != 70:
        raise SystemExit("expected 70 test files under %s, found %d" % (test_dir, n_test))
    return spec


def build_arms(names, data_root, smoke=False):
    pr = p.protocol()
    table = {a["arm"]: a for a in p.full_arm_table(pr)}
    arms = []
    for name in names:
        registered, cache, prefix, loss_space, seed_set = ARMS[name]
        base = table[registered]
        if base["env"].get("TAVG_MASK") != "split" or base["env"].get("HIDDEN_SIZE") != "128":
            raise RuntimeError("registered %s env changed: %r" % (registered, base["env"]))
        a = copy.deepcopy(base)
        a["env"].update(DATA_ROOT=data_root, SPLIT_NAME=r12split.OUT_NAME, TAVG_MASK="", TINNER_MASK="",
                        PHYSICS_CACHE_DIR=cache, RUN_PREFIX=prefix + ("smoke" if smoke else ""),
                        LOSS_SPACE=loss_space)
        if smoke:
            a["env"]["MAX_EPOCHS"] = "2"
        a["arm"] = "R12_%s%s" % (name, "_smoke" if smoke else "")
        a["stage"], a["condition"] = "ROUND12", None
        a["seeds"] = [7] if smoke else list(map(int, pr["seeds"][seed_set]))
        arms.append((a, base))
    p.resolve_names([a for a, _ in arms])
    for a, _ in arms:
        if not a["run_name"].startswith(a["env"]["RUN_PREFIX"] + "_") or "_%s" % r12split.TAG not in a["run_name"]:
            raise RuntimeError("unexpected run name: " + a["run_name"])
        if (a["env"]["LOSS_SPACE"] == "residual") != ("_lsr" in a["run_name"]):
            raise RuntimeError("LOSS_SPACE tag missing from run name: " + a["run_name"])
    return arms


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default=",".join(ARMS), help="comma list from %s" % list(ARMS))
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

    spec = check_data(data_root)
    if not bpc.is_complete():
        bpc.build(data_root)
    if not bic.is_complete():
        bic.build(data_root)
    arms = build_arms(names, data_root, args.smoke)
    s10 = list(map(int, p.protocol()["seeds"]["S10"]))
    print("data %s: train %d, val %d, drop %d, T_inner mask %d; caches %s, %s"
          % (data_root, spec["n_train"], spec["n_val"], spec["n_drop"], len(spec["tinner_mask"]), NOMINAL, INPUT_REF),
          flush=True)
    jobs = []
    for first in (True, False):                     # S10 seeds of every arm first, then the rest of S20
        for a, _ in arms:
            jobs += [(a, s) for s in a["seeds"] if (s in s10 or args.smoke) == first]
    for a, base in arms:
        diff = sorted(k for k in set(a["env"]) | set(base["env"]) if a["env"].get(k) != base["env"].get(k))
        done = [s for s in a["seeds"] if os.path.isfile(os.path.join(HERE, "runs", "%s_seed%d" % (a["run_name"], s),
                                                                       "variants", p.VARIANT, "done.flag"))]
        print("%s  %s\n  differs from %s in %s\n  done %d/%d"
              % (a["arm"], a["run_name"], base["arm"], diff, len(done), len(a["seeds"])), flush=True)
    # Runs that are already done are skipped before launch_arm: the 30 input-reference runs of 2026-11-30
    # recorded the cache under its old name (inlet_nd1130), which launch_arm's resume check would refuse.
    finished = [(a, s) for a, s in jobs if os.path.isfile(os.path.join(HERE, "runs", "%s_seed%d" % (a["run_name"], s),
                                                                    "variants", p.VARIANT, "done.flag"))]
    jobs = [j for j in jobs if j not in finished]
    print("planned %d runs (%d already done, skipped), %d workers x %d threads"
          % (len(jobs), len(finished), args.workers, args.threads), flush=True)
    if args.dry_run:
        return
    failed = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = dict((pool.submit(p.launch_arm, dict(a, seeds=[s]), 1, None), (a["arm"], s)) for a, s in jobs)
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
