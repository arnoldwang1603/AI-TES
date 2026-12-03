"""Matched Arm I versus Z05 rerun on the corrected line-average dataset.

The curated server dataset contains 308 development cases after four
redundant cases are moved outside the active training directory.  A new fixed
manifest and a dataset-specific run-name tag prevent reuse of old-data runs.

Usage:
    python3 run_temperature_corrected.py --dry-run
    python3 run_temperature_corrected.py --prepare-only
    python3 run_temperature_corrected.py
"""
import os
import subprocess
import sys


HERE = os.path.dirname(os.path.abspath(__file__))
RUNNER = os.path.join(HERE, "run_fix_ablation.py")


def main():
    env = dict(os.environ)
    env.setdefault("ARMS", "I,Z05")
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

    print("Corrected temperature comparison", flush=True)
    print(f"  arms: {env['ARMS']} (I=data-only baseline; Z05=energy loss)",
          flush=True)
    print(f"  paired seeds: {env['SEEDS']}", flush=True)
    print(f"  data root: {env['TES_DATA_ROOT']}", flush=True)
    print(f"  dataset tag: {env['DATASET_TAG']}", flush=True)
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
        if len(train) + len(validation) != 308 or len(test) != 70:
            raise SystemExit(
                "Preflight failed: expected 308 curated development and 70 "
                f"test cases; found {len(train) + len(validation)} and "
                f"{len(test)}"
            )
        print(f"Preflight passed: {len(train)} train / {len(validation)} "
              f"validation / {len(test)} test", flush=True)
        if prepare_only:
            print("Preparation complete -- no training launched.", flush=True)
            return

    cmd = [sys.executable, RUNNER]
    if dry_run:
        cmd.append("--dry-run")
    raise SystemExit(subprocess.call(cmd, cwd=HERE, env=env))


if __name__ == "__main__":
    main()
