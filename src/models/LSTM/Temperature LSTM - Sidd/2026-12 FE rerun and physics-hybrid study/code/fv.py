"""ctypes wrapper for fvsolve.c plus file loading for the corrected (v2) database."""
import os, ctypes as ct, glob, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
_lib = ct.CDLL(os.path.join(HERE, 'fvsolve.dylib'))
_P = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
_lib.solve.argtypes = [ct.c_int] * 4 + [_P] * 4 + [ct.c_double] * 2 + [_P]
R_IN, R_OUT, RHO, DT = 0.0254, 0.127, 2400.0, 10.0
#        h_in h_out Tamb  k100 k400 cp100 cp200 cp400 theta
NOMINAL = np.array([0., 0., 25., 1., 1., 1., 1., 1., 1.])     # the original model: prescribed wall, insulated
COLS = ['T_inner (C)', 'T_outer (C)', 'T_avg (C)']

def grid(N=24, stretch=1.3):
    u = np.linspace(0, 1, N + 1)
    if stretch != 1: u = (stretch ** u - 1) / (stretch - 1)
    return R_IN + (R_OUT - R_IN) * u

def solve(bc, T0, par, N=24, stretch=1.3, nsub=1, r=None):
    bc = np.ascontiguousarray(bc, np.float64); B, Tp1 = bc.shape
    r = grid(N, stretch) if r is None else np.ascontiguousarray(r, np.float64)
    out = np.empty((B, Tp1 - 1, 3))
    _lib.solve(B, Tp1 - 1, len(r) - 1, nsub, bc, np.ascontiguousarray(T0, np.float64), r,
               np.ascontiguousarray(par, np.float64), RHO, DT, out)
    return out

def load(paths):
    D = [pd.read_csv(p) for p in paths]
    tin = np.stack([d['Input Temperature (C)'].values for d in D]).astype(np.float64)
    y = np.stack([d[COLS].values for d in D]).astype(np.float64)          # [B, 1441, 3] = Ti, To, Ta
    return dict(tin=tin, y=y, names=[os.path.basename(p) for p in paths], paths=list(paths),
                fam=[os.path.basename(os.path.dirname(p)) for p in paths])

def splits():
    from dataset import split_paths
    import config as C
    tr, va = split_paths()
    te = sorted(glob.glob(os.path.join(str(C.TEST_DATA_DIR), '**', '*.csv'), recursive=True))
    return load(tr), load(va), load(te)
