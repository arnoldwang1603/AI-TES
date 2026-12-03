#!/usr/bin/env python3
"""Run the paired seed-21 radial-reference pilots on the corrected validation split."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from run_fix_ablation import ARMS


HERE = Path(__file__).resolve().parent
SOLVER_ROOT = HERE.parents[2]
DATA_ROOT = "/home/cymaker/Jacob/data_temp_corrected_2026-11-12"
MANIFEST = ("/home/cymaker/Jacob/AI-TES/src/models/GRU/split_manifests/"
            "temperature_corrected20261112_stratified20_seed42.json")
PILOTS = ("radial-energy", "radial-only")
SEED = 21
CHANNELS = ("T_inner", "T_outer", "T_avg")


def make_references(cases, scaler):
    import numpy as np

    sys.path.insert(0, str(SOLVER_ROOT))
    from radial1d_model import simulate

    references = {}
    for frame, case_id in cases:
        boundary = frame["Input Temperature (C)"].to_numpy(dtype=float)
        times = frame["Time (s)"].to_numpy(dtype=float)
        if (len(times) < 2 or not np.isfinite(times).all()
                or not np.isfinite(boundary).all() or (np.diff(times) <= 0).any()):
            raise ValueError(f"Invalid radial boundary or times in {case_id}")
        radial = simulate(boundary, times, n_layers=60, sub_steps=2)
        outputs = np.column_stack((radial["T_outer"][1:], radial["T_avg_line"][1:]))
        if not np.isfinite(outputs).all():
            raise ValueError(f"Nonfinite radial prediction for {case_id}")
        # The existing scaler orders columns as time, outer, inner, avg, input.
        indices = [1, 3]
        scaled = outputs * scaler.scale_[indices] + scaler.min_[indices]
        references[case_id] = scaled[None, :, :]
    return references


def run_pilot(pilot, smoke):
    from tes_gru import config
    from tes_gru.data import load_all_data
    from tes_gru.runio import ensure_run_layout, run_dir, save_run_config_snapshot
    from tes_gru.train import train_model

    if not smoke and config.DEVICE.type != "cuda":
        raise SystemExit("CUDA is unavailable. The full pilot requires a GPU.")
    manifest = Path(config.VALIDATION_MANIFEST_PATH)
    if not manifest.is_file():
        raise SystemExit(f"Frozen validation manifest missing: {manifest}")
    config.RUN_NAME = f"temperature-corrected20261112-{pilot}-seed{SEED}"
    if smoke:
        config.RUN_NAME += "-smoke"
    summary_path = Path(run_dir()) / "validation_result.json"
    if summary_path.is_file():
        print(summary_path.read_text())
        return

    train, validation, test, scaler = load_all_data(validation_only=True)
    if (len(train), len(validation), len(test)) != (246, 62, 0):
        raise SystemExit("Expected 246 training cases, 62 validation cases and zero test cases")
    if smoke:
        train = [(frame.iloc[:12], case) for frame, case in train[:2]]
        validation = [(frame.iloc[:12], case) for frame, case in validation[:2]]
        # Refit the smoke scaler to precisely the rows used for smoke training.
        import pandas as pd
        from tes_gru.data import ThermalDataset
        frames = [frame.rename(columns={"T_ave (C)": "T_avg (C)"})
                  for frame, _ in train]
        scaler.fit(pd.concat(frames)[ThermalDataset.BASE_COLS])
        config.LATEST_PARAMS.update(max_epochs=1, batch_size=2)

    print(f"Building 60-layer radial references for {len(train) + len(validation)} cases",
          flush=True)
    references = make_references(train + validation, scaler)
    ensure_run_layout()
    save_run_config_snapshot()
    config.set_seed(SEED)
    model, _, best, epoch, epochs, params, *_ = train_model(
        "abs_sliding", train, validation, [], scaler, config.LATEST_PARAMS,
        radial_references=references,
    )
    if model.best_val_channels is None:
        raise RuntimeError("Missing per-channel metrics at the best checkpoint")
    result = {
        "pilot": pilot,
        "seed": SEED,
        "train_cases": len(train),
        "validation_cases": len(validation),
        "radial_reference": {"layers": 60, "substeps": 2, "boundary": "Input_T"},
        "energy_loss_weight": config.PINN_ENERGY_WEIGHT,
        "best_epoch": epoch,
        "epochs_run": epochs,
        "trainable_parameters": params["total"],
        "validation_mae_c": {
            "overall": best, **dict(zip(CHANNELS, model.best_val_channels)),
        },
    }
    if not smoke:
        result["z05m_seed21_validation_mae_c"] = 0.256751
        result["delta_from_z05m_c"] = best - 0.256751
    tmp = summary_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    tmp.replace(summary_path)
    print(f"Validation result -> {summary_path}\n{summary_path.read_text()}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="One epoch on two cases per split")
    parser.add_argument("--data-root", default=DATA_ROOT)
    parser.add_argument("--manifest", default=MANIFEST)
    parser.add_argument("--worker", choices=PILOTS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        run_pilot(args.worker, args.smoke)
        return

    env = dict(os.environ, **ARMS["Z05M"])
    env.update(
        SEEDS=str(SEED), VARIANTS="abs_sliding", TINNER_MODE="anchor",
        MPLBACKEND="Agg",
        TES_DATA_ROOT=str(Path(args.data_root).resolve()), DATASET_TAG="corrected20261112",
        VALIDATION_SPLIT_MODE="stratified", VALIDATION_SPLIT_SEED="42",
        VALIDATION_FRAC="0.20", VALIDATION_MANIFEST_PATH=str(Path(args.manifest).resolve()),
    )
    for pilot in PILOTS:
        arm_env = dict(env)
        if pilot == "radial-only":
            arm_env.update(PINN_ENERGY_WEIGHT="0", PINN_BALANCE_RATIO="0")
        print(f"Starting {pilot}, seed {SEED}", flush=True)
        command = [sys.executable, "-u", __file__, "--worker", pilot]
        if args.smoke:
            command.append("--smoke")
        subprocess.run(command, cwd=HERE, env=arm_env, check=True)
    print("Both radial pilots complete.", flush=True)


if __name__ == "__main__":
    main()
