"""Run-directory layout + checkpoint / resume / meta / history I/O."""
import os
import json
import shutil
import time

import numpy as np
import torch

from . import config            # live access to the mutable config.RUN_NAME
from .config import *
from .utils import _to_jsonable


def run_dir():
    """Top-level directory for this run. e.g. src/runs/<RUN_NAME>/."""
    script_dir = BASE_DIR
    return os.path.join(script_dir, RUNS_ROOT_DIR, config.RUN_NAME)


def checkpoints_dir():
    return os.path.join(run_dir(), "checkpoints")


def comparison_dir():
    return os.path.join(run_dir(), "comparison")


def variant_dir(variant):
    """Per-variant subdir: runs/<RUN_NAME>/variants/<variant>/."""
    return os.path.join(run_dir(), "variants", variant)


def plots_dir(variant):
    """All per-case plots for this variant go here."""
    return os.path.join(variant_dir(variant), "plots")


def ensure_run_layout():
    """Create the canonical empty directory structure for the run."""
    for d in (run_dir(), checkpoints_dir(), comparison_dir(),
              os.path.join(run_dir(), "variants")):
        os.makedirs(d, exist_ok=True)
    for v in VARIANTS:
        os.makedirs(variant_dir(v), exist_ok=True)
        os.makedirs(plots_dir(v), exist_ok=True)


def save_run_config_snapshot():
    """One-time JSON dump of the config used for this run, written to
    runs/<RUN_NAME>/run_config.json. Helpful provenance for any reviewer
    who later inspects the output folder."""
    cfg = {
        'run_name': config.RUN_NAME,
        'started_or_resumed_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        # Read the LIVE value (main loop rebinds config.SEED per seed). A bare
        # star-imported SEED would be the frozen import-time constant (7).
        'seed': config.SEED,
        'window_size': WINDOW_SIZE,
        'sliding_pad_mode': SLIDING_PAD_MODE,
        'tinner_mode': TINNER_MODE,
        'anchor_lead': ANCHOR_LEAD,
        'loss_weights': LOSS_WEIGHTS,
        'physics_bound_weight': PHYSICS_BOUND_WEIGHT,
        'smooth_to_weight': SMOOTH_TO_WEIGHT,
        'smooth_ta_weight': SMOOTH_TA_WEIGHT,
        'use_dwa': USE_DWA,
        'soft_start_tau': SOFT_START_TAU,
        'early_loss_weight': EARLY_LOSS_WEIGHT,
        'early_loss_tau': EARLY_LOSS_TAU,
        'early_ch_weights': EARLY_CH_WEIGHTS,
        'early_ch_taus': EARLY_CH_TAUS,
        'early_deriv_weight': EARLY_DERIV_WEIGHT,
        'early_deriv_tau': EARLY_DERIV_TAU,
        'use_spatial_anchor': USE_SPATIAL_ANCHOR,
        'early_smooth_to_weight': EARLY_SMOOTH_TO_WEIGHT,
        'early_smooth_ta_weight': EARLY_SMOOTH_TA_WEIGHT,
        'early_smooth_tau': EARLY_SMOOTH_TAU,
        'pinn_norm': PINN_NORM,
        'pinn_balance_ratio': PINN_BALANCE_RATIO,
        'pinn_balance_start': PINN_BALANCE_START,
        'pinn_energy_weight': PINN_ENERGY_WEIGHT,
        'val_metric': VAL_METRIC,
        'curriculum_warmup_epochs': CURRICULUM_WARMUP_EPOCHS,
        'curriculum_min_horizon': CURRICULUM_MIN_HORIZON,
        'warmup_steps': WARMUP_STEPS,
        'dynamic_window_mode': getattr(config, 'DYNAMIC_WINDOW_MODE', 'fixed'),
        'window_early': getattr(config, 'WINDOW_EARLY', 3),
        'window_late': getattr(config, 'WINDOW_LATE', 20),
        'window_split_step': getattr(config, 'WINDOW_SPLIT_STEP', 10),
        'window_min': getattr(config, 'WINDOW_MIN', 2),
        'window_max': getattr(config, 'WINDOW_MAX', 25),
        'window_ramp_steps': getattr(config, 'WINDOW_RAMP_STEPS', 40),
        'flux_scale': getattr(config, 'FLUX_SCALE', 0.05),
        'window_tokens': getattr(config, 'WINDOW_TOKENS', 8),
        'window_fast': getattr(config, 'WINDOW_FAST', 3),
        'window_slow': getattr(config, 'WINDOW_SLOW', 18),
        'other_ch_mode': OTHER_CH_MODE,
        'variants': VARIANTS,
        'input_dims': INPUT_DIMS,
        'latest_params': LATEST_PARAMS,
        'data': {
            'dataset_tag': DATASET_TAG or None,
            'resolved_root_override': os.environ.get('TES_DATA_ROOT') or None,
            'train_subdir': TRAIN_SUBDIR,
            'test_subdir': TEST_SUBDIR,
            'manual_split_enabled': MANUAL_SPLIT_ENABLED,
            'outer_test_frac': OUTER_TEST_FRAC,
            'inner_val_frac': INNER_VAL_FRAC,
            'split_seed': SPLIT_SEED,
            'validation_split_mode': VALIDATION_SPLIT_MODE,
            'validation_fraction': VALIDATION_FRAC,
            'validation_split_seed': VALIDATION_SPLIT_SEED,
            'validation_manifest_path': (VALIDATION_MANIFEST_PATH or None),
        },
        'persistence': {
            'resume_enabled': RESUME_ENABLED,
            'save_predictions': SAVE_PREDICTIONS,
            'checkpoint_every_n_epochs': CHECKPOINT_EVERY_N_EPOCHS,
        },
    }
    path = os.path.join(run_dir(), "run_config.json")
    with open(path, "w") as f:
        json.dump(cfg, f, indent=2)
    return path


def is_variant_complete(variant):
    return os.path.isfile(os.path.join(variant_dir(variant), "done.flag"))


def has_resume_state(variant):
    return os.path.isfile(os.path.join(variant_dir(variant), "resume_state.pt"))


def save_resume_state(variant, payload):
    """Atomic save of the in-progress training state."""
    var_dir = variant_dir(variant)
    os.makedirs(var_dir, exist_ok=True)
    final = os.path.join(var_dir, "resume_state.pt")
    tmp = final + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, final)


def load_resume_state(variant):
    path = os.path.join(variant_dir(variant), "resume_state.pt")
    if not os.path.isfile(path):
        return None
    try:
        # weights_only=False: explicitly loading custom RNG / optimizer
        # objects (PyTorch >=2.6 default would block these as 'unsafe').
        return torch.load(path, map_location=DEVICE, weights_only=False)
    except TypeError:
        # weights_only kwarg unsupported on older PyTorch versions.
        return torch.load(path, map_location=DEVICE)


def remove_resume_state(variant):
    path = os.path.join(variant_dir(variant), "resume_state.pt")
    if os.path.isfile(path):
        try:
            os.remove(path)
        except OSError:
            pass


def save_train_history(variant, train_hist, val_hist, lr_hist,
                       best_epoch, total_epoch, val_mae, param_breakdown,
                       data_loss_hist=None, pinn_loss_hist=None):
    var_dir = variant_dir(variant)
    os.makedirs(var_dir, exist_ok=True)
    payload = {
        'variant': variant,
        'train_hist': list(train_hist),
        'val_hist': list(val_hist),
        'lr_hist': list(lr_hist),
        'data_loss_hist': list(data_loss_hist) if data_loss_hist is not None else [],
        'pinn_loss_hist': list(pinn_loss_hist) if pinn_loss_hist is not None else [],
        'best_epoch': int(best_epoch),
        'total_epoch': int(total_epoch),
        'best_val_mae': float(val_mae),
        'param_breakdown': param_breakdown,
        'saved_at': time.strftime('%Y-%m-%d %H:%M:%S'),
    }
    path = os.path.join(var_dir, "train_history.json")
    with open(path, "w") as f:
        json.dump(_to_jsonable(payload), f, indent=2)


def load_train_history(variant):
    path = os.path.join(variant_dir(variant), "train_history.json")
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        return json.load(f)


def save_predictions_npz(variant, raw_predictions):
    """raw_predictions: list of dicts with keys 'case_id', 'inv_actual', 'inv_pred'."""
    if not SAVE_PREDICTIONS:
        return
    var_dir = variant_dir(variant)
    os.makedirs(var_dir, exist_ok=True)
    np.savez_compressed(
        os.path.join(var_dir, "predictions.npz"),
        case_ids=np.array([p['case_id'] for p in raw_predictions], dtype=object),
        inv_actuals=np.array([p['inv_actual'] for p in raw_predictions],
                             dtype=object),
        inv_preds=np.array([p['inv_pred'] for p in raw_predictions], dtype=object),
    )


def save_variant_meta(variant, meta):
    var_dir = variant_dir(variant)
    os.makedirs(var_dir, exist_ok=True)
    with open(os.path.join(var_dir, "meta.json"), "w") as f:
        json.dump(_to_jsonable(meta), f, indent=2)


def load_variant_meta(variant):
    path = os.path.join(variant_dir(variant), "meta.json")
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        return json.load(f)


def mark_variant_done(variant):
    var_dir = variant_dir(variant)
    os.makedirs(var_dir, exist_ok=True)
    with open(os.path.join(var_dir, "done.flag"), "w") as f:
        f.write(f"completed at {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    # Resume state no longer needed once the variant is fully done.
    remove_resume_state(variant)
