"""1-D radial finite-volume model of the FE team's Ansys model, with NOTHING fitted.

Source of every number: the Ansys deck in 'FE Group Items/Ansys Transient Thermal Model/ANSYS10inchFile_12_17_25_Final_4_15_26.wbpz'
(ds.dat / MatML.xml, read 2026-12-12):
    steel pipe wall   r = 19.05 .. 25.4 mm   rho 7850, cp 434, k 60.5        (Structural Steel)
    concrete          r = 25.4 .. 127 mm     rho 2400, cp(T) 900/900/1000/1100/1100 at 20/100/200/400/500 C,
                                             k(T) 2.5/2.5/2.0/2.0 at 20/100/400/500 C
    steel and concrete bonded; the input temperature is PRESCRIBED on the steel's inner face (d,_CM49,temp);
    no other load -> every other face adiabatic.   Transient, dt = 10 s, 14,400 s.
The model is a quarter-cylinder slice, so with adiabatic cut faces it is a 1-D radial conduction problem.
"""
import os, sys
import numpy as np
from scipy.linalg import solve_banded
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import fv

R_S0, R_S1, R_C1 = 0.01905, 0.0254, 0.127
RHO_S, CP_S, K_S, RHO_C = 7850.0, 434.0, 60.5, 2400.0
K_T, K_V = [20, 100, 400, 500], [2.5, 2.5, 2.0, 2.0]
C_T, C_V = [20, 100, 200, 400, 500], [900, 900, 1000, 1100, 1100]
DT = 10.0


def grid(n_steel=6, n_conc=24, stretch=1.3):
    fs = np.linspace(R_S0, R_S1, n_steel + 1)
    fc = fv.grid(n_conc, stretch)                          # faces from 25.4 to 127 mm, finer near the steel
    return np.concatenate([fs, fc[1:]]), n_steel


def simulate(tin, T0, n_steel=6, n_conc=24, stretch=1.3, dt=DT, h_film=None):
    """tin [T+1] prescribed temperature on the steel inner face (index 0 = initial), T0 uniform initial temperature.
    returns dict of [T] arrays: wall (steel/concrete interface), outer (r = 127 mm), avg_line, avg_area, avg_conc_area, avg_all_area"""
    f, ns = grid(n_steel, n_conc, stretch); n = len(f) - 1
    rc = 0.5 * (f[:-1] + f[1:]); area = np.pi * (f[1:] ** 2 - f[:-1] ** 2)
    is_s = np.arange(n) < ns
    T = np.full(n, float(T0)); out = {k: np.empty(len(tin) - 1) for k in ('wall', 'outer', 'avg_line', 'avg_area', 'avg_conc_area', 'avg_all_area')}
    rho = np.where(is_s, RHO_S, RHO_C); cs = np.where(is_s, CP_S, 0.0)
    for t in range(1, len(tin)):
        k = np.where(is_s, K_S, np.interp(T, K_T, K_V)); c = np.where(is_s, CP_S, np.interp(T, C_T, C_V))     # properties from the last step
        res = np.log(f[1:-1] / rc[:-1]) / k[:-1] + np.log(rc[1:] / f[1:-1]) / k[1:]                       # series resistance between cell centres (per 2*pi*L)
        G = 2 * np.pi / res
        Gb = 2 * np.pi * K_S / np.log(rc[0] / f[0])                                                       # prescribed face -> first steel cell
        if h_film is not None:                                                                            # film (convection) at the steel inner face, in series with the half cell
            hh = h_film[t - 1] if np.ndim(h_film) else h_film
            Gb = 1.0 / (1.0 / (hh * 2 * np.pi * f[0]) + 1.0 / Gb)
        C = rho * c * area / dt
        main = C.copy(); main[0] += Gb; main[:-1] += G; main[1:] += G
        ab = np.zeros((3, n)); ab[1] = main; ab[0, 1:] = -G; ab[2, :-1] = -G
        rhs = C * T; rhs[0] += Gb * tin[t]
        T = solve_banded((1, 1), ab, rhs)
        gs = 2 * np.pi * K_S / np.log(f[ns] / rc[ns - 1]); gc = 2 * np.pi * np.interp(T[ns], K_T, K_V) / np.log(rc[ns] / f[ns])
        out['wall'][t - 1] = (gs * T[ns - 1] + gc * T[ns]) / (gs + gc)                                    # temperature at the steel/concrete interface
        out['outer'][t - 1] = T[-1]
        tc = T[ns:]; ac = area[ns:]
        out['avg_area'][t - 1] = out['avg_conc_area'][t - 1] = (tc * ac).sum() / ac.sum()                 # area (volume) weighted, concrete only
        out['avg_all_area'][t - 1] = (T * area).sum() / area.sum()
        rf = f[ns:]; out['avg_line'][t - 1] = (tc * np.diff(rf)).sum() / np.diff(rf).sum()               # uniform-in-radius (line) average, concrete only
    return out


if __name__ == '__main__':
    tr, va, te = fv.splits()
    for name, d in (('val', va), ('test', te)):
        errs = {k: [] for k in ('wall', 'outer', 'avg_line', 'avg_area', 'avg_all_area')}
        for i in range(len(d['tin'])):
            o = simulate(d['tin'][i], d['y'][i, 0, 1]); y = d['y'][i, 1:]
            errs['wall'].append(np.abs(o['wall'] - y[:, 0]).mean()); errs['outer'].append(np.abs(o['outer'] - y[:, 1]).mean())
            for k in ('avg_line', 'avg_area', 'avg_all_area'): errs[k].append(np.abs(o[k] - y[:, 2]).mean())
        print(f'{name}: nothing fitted.  T_inner {np.mean(errs["wall"]):.3f}   T_outer {np.mean(errs["outer"]):.3f}   '
              f'T_avg: line {np.mean(errs["avg_line"]):.3f}  area {np.mean(errs["avg_area"]):.3f}  steel+concrete area {np.mean(errs["avg_all_area"]):.3f}', flush=True)
