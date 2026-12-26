import glob
import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler   # z-score instead of MinMax

from config import (
    SCALE_COLS, IDX_TIME, IDX_TOUTER, IDX_TINNER, IDX_TAVG, IDX_TIN,
    TRAIN_DATA_DIR, TEST_DATA_DIR, VAL_SPLIT,
)


class ThermalDataset(Dataset):
    """
    Per sample:
        tin_scaled   [T]    — T_in, z-score scaled
        dtin_scaled  [T]    — ΔT_in, z-score scaled (strong signal under z-score vs MinMax)
        init_scaled  [4]    — [T_outer, T_inner, T_avg, T_in] at t=0, z-score scaled
        tin_phys     [T]    — T_in in °C for ODE
        init_phys    [3]    — [T_inner, T_outer, T_avg] at t=0 in °C for ODE
        y_phys       [T, 3] — [T_inner, T_outer, T_avg] in °C (loss targets)
    """

    def __init__(self, csv_or_df, scaler: StandardScaler, file_name: str = None):
        if isinstance(csv_or_df, str):
            self.file_name = os.path.basename(csv_or_df)
            df = pd.read_csv(csv_or_df)
        else:
            self.file_name = file_name or "unknown"
            df = csv_or_df.copy()

        df["FileName"] = self.file_name

        align = getattr(scaler, 'align_input', False)
        dtin_std = getattr(scaler, 'dtin_std_', 1.0)   # set by fit_dtin_std when DTIN normalisation is on
        sc_mean = scaler.mean_
        sc_std  = scaler.scale_

        (self.tin_scaled, self.dtin_scaled, self.init_scaled,
         self.tin_phys, self.init_phys, self.y_phys) = [], [], [], [], [], []

        for _, group in df.groupby("FileName"):
            scaled = scaler.transform(group[SCALE_COLS])
            T      = len(scaled) - 1

            off = 1 if align else 0      # align: drive output step t+1 with the SAME-time input t+1
            tin_sc  = scaled[off:off + T, IDX_TIN].astype(np.float32)
            if align:
                dtin_sc = ((scaled[1:, IDX_TIN] - scaled[:-1, IDX_TIN]) / dtin_std).astype(np.float32)
            else:
                dtin_sc = np.zeros(T, dtype=np.float32)
                dtin_sc[1:] = (tin_sc[1:] - tin_sc[:-1]) / dtin_std

            init_sc = scaled[0, [IDX_TOUTER, IDX_TINNER, IDX_TAVG, IDX_TIN]].astype(np.float32)

            # Unscale T_in back to °C for ODE (z-score inverse: x * std + mean)
            tin_ph = (scaled[off:off + T, IDX_TIN] * sc_std[IDX_TIN] + sc_mean[IDX_TIN]).astype(np.float32)

            init_ph = np.array([
                scaled[0, IDX_TINNER] * sc_std[IDX_TINNER] + sc_mean[IDX_TINNER],
                scaled[0, IDX_TOUTER] * sc_std[IDX_TOUTER] + sc_mean[IDX_TOUTER],
                scaled[0, IDX_TAVG]   * sc_std[IDX_TAVG]   + sc_mean[IDX_TAVG],
            ], dtype=np.float32)

            y_ph = np.column_stack([
                scaled[1:, IDX_TINNER] * sc_std[IDX_TINNER] + sc_mean[IDX_TINNER],
                scaled[1:, IDX_TOUTER] * sc_std[IDX_TOUTER] + sc_mean[IDX_TOUTER],
                scaled[1:, IDX_TAVG]   * sc_std[IDX_TAVG]   + sc_mean[IDX_TAVG],
            ]).astype(np.float32)

            self.tin_scaled.append(tin_sc)
            self.dtin_scaled.append(dtin_sc)
            self.init_scaled.append(init_sc)
            self.tin_phys.append(tin_ph)
            self.init_phys.append(init_ph)
            self.y_phys.append(y_ph)

        self.tin_scaled  = torch.tensor(np.array(self.tin_scaled),  dtype=torch.float32)
        self.dtin_scaled = torch.tensor(np.array(self.dtin_scaled), dtype=torch.float32)
        self.init_scaled = torch.tensor(np.array(self.init_scaled), dtype=torch.float32)
        self.tin_phys    = torch.tensor(np.array(self.tin_phys),    dtype=torch.float32)
        self.init_phys   = torch.tensor(np.array(self.init_phys),   dtype=torch.float32)
        self.y_phys      = torch.tensor(np.array(self.y_phys),      dtype=torch.float32)

    def __len__(self):
        return len(self.tin_scaled)

    def __getitem__(self, idx):
        return (self.tin_scaled[idx], self.dtin_scaled[idx], self.init_scaled[idx],
                self.tin_phys[idx], self.init_phys[idx], self.y_phys[idx])


def _source(name):
    n = name.lower()
    for k in ('tejas', 'erick', 'aaron', 'daniel'):
        if k in n:
            return k
    return 'case'


def split_paths(train_dir=None, val_split: float = VAL_SPLIT, mode=None):
    """Return (train_paths, val_paths).
    mode='group' (default): whole case NAMES are held out together (the same case number recurs across
    experiment families and shares its regime), with every family and every data source (Tejas / Erick /
    Aaron) represented in validation. mode='random': plain random file split (old behaviour)."""
    import config as _C
    mode = mode or os.environ.get('SPLIT_MODE') or getattr(_C, 'SPLIT_MODE', 'group')
    paths = sorted(glob.glob(os.path.join(str(train_dir or TRAIN_DATA_DIR), "**", "*.csv"), recursive=True))
    if _C.DATA_VERSION == 'v2':
        paths = [p for p in paths if os.path.basename(p) not in _C.EXCLUDE_V2]
    if mode == 'random':
        perm = list(np.random.default_rng(42).permutation(paths))
        n_val = max(1, int(val_split * len(perm)))
        return perm[n_val:], perm[:n_val]
    fam = lambda p: os.path.basename(os.path.dirname(p))
    names = sorted({os.path.basename(p) for p in paths})
    target = int(val_split * len(paths))
    for seed in range(1000):
        rng = np.random.default_rng(seed)
        order = list(rng.permutation(names)); val_names = set(); n = 0
        cnt = {}
        for nm in order:
            members = [p for p in paths if os.path.basename(p) == nm]
            if n + len(members) > target * 1.1:
                continue
            val_names.add(nm); n += len(members)
            if n >= target:
                break
        val = [p for p in paths if os.path.basename(p) in val_names]
        fams = {}
        for p in val:
            fams[fam(p)] = fams.get(fam(p), 0) + 1
        srcs = {_source(os.path.basename(p)) for p in val}
        all_fams = {fam(p) for p in paths}
        if (0.17 * len(paths) <= len(val) <= 0.24 * len(paths) and all(fams.get(f, 0) >= 3 for f in all_fams)
                and {'tejas', 'erick'} <= srcs):
            tr = [p for p in paths if os.path.basename(p) not in val_names]
            return tr, val
    raise RuntimeError("no grouped split satisfied the coverage constraints")


_CONV_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tavg_convention_by_file.csv")


def _fix_tavg(dfs, paths):
    """Put every training/validation T_avg label on the line-average convention (the convention of the test set).

    The FE data contain two T_avg conventions (AI-TES team analysis): 'line average' (radial mean of the
    temperature profile) and 'inner-weighted', where the label sits a fraction s of the way from the line
    average toward T_inner:  label = line + s (T_inner - line).  Inverting with the per-file share s from
    the team's table gives  line = (label - s T_inner) / (1 - s).  Files whose walls do not follow the 1-D
    model, or with an anomalous T_avg, are dropped.  Test files are never touched.
    """
    conv = pd.read_csv(_CONV_CSV)
    conv["key"] = conv.folder.str.split("/").str[-1] + "/" + conv.file
    lab, share = dict(zip(conv.key, conv.label)), dict(zip(conv.key, conv.inner_share_pct))
    out = []
    for (df, fn), p in zip(dfs, paths):
        key = os.path.basename(os.path.dirname(p)) + "/" + os.path.basename(p)
        kind = lab.get(key, "line average")
        if kind in ("anomalous T_avg",) or kind.startswith("cannot judge"):
            continue
        if kind == "inner-weighted":
            sh = float(share[key]) / 100.0
            df = df.copy()
            df["T_avg (C)"] = (df["T_avg (C)"] - sh * df["T_inner (C)"]) / (1.0 - sh)
        out.append((df, fn))
    return out


def load_data(val_split: float = VAL_SPLIT):
    test_dir = str(TEST_DATA_DIR)
    test_paths = sorted(glob.glob(os.path.join(test_dir, "**", "*.csv"), recursive=True))
    train_paths, val_paths = split_paths(val_split=val_split)
    if not train_paths:
        raise FileNotFoundError(f"No training CSVs found under {TRAIN_DATA_DIR}")
    print(f"  Train: {len(train_paths)} files  |  Val: {len(val_paths)} files  |  Test: {len(test_paths)} files")

    def _load(paths):
        return [(pd.read_csv(p), os.path.basename(p)) for p in paths]

    train_dfs, val_dfs, test_dfs = _load(train_paths), _load(val_paths), _load(test_paths)
    if os.environ.get("TAVG_FIX", "none") == "relabel":
        import config as _C
        if _C.DATA_VERSION != "v1":
            raise RuntimeError("TAVG_FIX=relabel was built for the old database; it would corrupt the corrected labels")
        train_dfs = _fix_tavg(train_dfs, train_paths)
        val_dfs = _fix_tavg(val_dfs, val_paths)
    all_train = pd.concat([df for df, _ in train_dfs])
    scaler = StandardScaler()
    scaler.fit(all_train[SCALE_COLS])
    return train_dfs, val_dfs, test_dfs, scaler


def fit_dtin_std(train_dfs, scaler):
    """Pooled std of the per-step change of z-scored T_in over training files; attach to scaler."""
    diffs = []
    for df, _ in train_dfs:
        t = scaler.transform(df[SCALE_COLS])[:, IDX_TIN]
        diffs.append(np.diff(t))
    scaler.dtin_std_ = float(np.concatenate(diffs).std())
    return scaler.dtin_std_
