#!/usr/bin/env python3
"""Four-seed corrected-data energy run with raw-C MAE checkpoint selection.

This is a single-variable follow-up to corrected-data Z05. The architecture,
training loss, energy regularization, data split, and seeds are unchanged.
Only validation/checkpoint selection changes from normalized weighted data
loss to equal-channel MAE in physical degrees Celsius.
"""
import os
import subprocess
import sys


HERE = os.path.dirname(os.path.abspath(__file__))
RUNNER = os.path.join(HERE, "run_fix_ablation.py")


def main():
    env = dict(os.environ)
    env.setdefault("SEEDS", "7,21,42,123")
    env.setdefault("TES_DATA_ROOT",
                   "/home/cymaker/Jacob/data_temp_corrected_2026-11-12")
    env.setdefault("DATASET_TAG", "corrected20261112")
    env.setdefault("VALIDATION_SPLIT_MODE", "stratified")
    env.setdefault("VALIDATION_FRAC", "0.20")
    env.setdefault("VALIDATION_SPLIT_SEED", "42")
    env.setdefault(
        "VALIDATION_MANIFEST_PATH",
        os.path.join(HERE, "split_manifests",
                     "temperature_corrected20261112_stratified20_seed42.json"),
    )

    dry_run = "--dry-run" in sys.argv
    prepare_only = "--prepare-only" in sys.argv

    print("Corrected-temperature raw-MAE checkpoint experiment", flush=True)
    print("  arm: Z05M (same Z05 objective; raw-C MAE checkpointing)", flush=True)
    print(f"  paired seeds: {env['SEEDS']}", flush=True)
    print(f"  data root: {env['TES_DATA_ROOT']}", flush=True)
    print(f"  manifest: {env['VALIDATION_MANIFEST_PATH']}", flush=True)

    if not dry_run:
        os.environ.update({key: env[key] for key in (
            "TES_DATA_ROOT", "DATASET_TAG", "VALIDATION_SPLIT_MODE",
            "VALIDATION_FRAC", "VALIDATION_SPLIT_SEED",
            "VALIDATION_MANIFEST_PATH",
        )})
        from tes_gru.data import load_all_data
        train, validation, test, _ = load_all_data()
        if train is None:
            raise SystemExit("Preflight failed: corrected data could not be loaded")
        if len(train) != 246 or len(validation) != 62 or len(test) != 70:
            raise SystemExit(
                "Preflight failed: expected 246 train / 62 validation / 70 "
                f"test; found {len(train)} / {len(validation)} / {len(test)}"
            )
        print("Preflight passed: 246 train / 62 validation / 70 test", flush=True)
        if prepare_only:
            print("Preparation complete -- no training launched.", flush=True)
            return

    cmd = [sys.executable, RUNNER, "--only", "Z05M"]
    if dry_run:
        cmd.append("--dry-run")
    raise SystemExit(subprocess.call(cmd, cwd=HERE, env=env))


if __name__ == "__main__":
    main()
