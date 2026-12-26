"""Compare our Ansys runs (server_results/fe_runs) with the database CSVs and the 1-D model."""
import numpy as np, pandas as pd, steel1d
NEW, OLD = '../../Latest Database (11:30:26)/', '../../Latest Database (Use this for training)/'
C10, C4 = 'Case 10 (Discharging + Constant)/', 'Case 4 (Linear Charging+Discharging)/'
CASES = {'c10_25': C10 + 'Case 25.csv', 'c10_9': C10 + 'Case 9.csv', 'c4_new10': C4 + '2nd Run Case new 10.csv', 'test12': None}
mae = lambda a, b: float(np.abs(a - b).mean())
for n, rel in CASES.items():
    d = pd.read_csv(NEW + rel if rel else '../../data/tests/test_in_10s/(test)Case (12).csv')
    D = 'server_results/fe_runs/%s/' % n
    r = pd.read_csv(D + 'radial.csv', header=None, names=['t', 'r', 'n', 'T'])
    P = r.groupby(['t', 'r']).T.mean().unstack(); R = P.columns.values / 1e6; P = P.values
    at = lambda x: P[:, np.argmin(abs(R - x))]
    nd = np.loadtxt(D + 'nodes.csv', delimiter=','); S = np.loadtxt(D + 'snaps.csv').reshape(240, len(nd))
    xyz, conc = nd[:, :3] / 1000, nd[:, 3] > 0.5                                  # mm
    ax = int(np.argmin([np.ptp(xyz[:, i]) for i in range(3)]))                   # slice axis = shortest extent
    rad = np.hypot(*[xyz[:, i] for i in range(3) if i != ax])
    c = R >= 0.0254 - 1e-9
    line = np.trapezoid(P[:, c], R[c], axis=1) / (R[c][-1] - R[c][0])
    k = slice(5, None, 6)                                                          # snapshot rows of the 10 s series
    print('\n==', n, ' nodes', len(nd), 'concrete', int(conc.sum()), 'axis', 'xyz'[ax])
    for col, fe in (('T_inner (C)', at(0.0254)), ('T_outer (C)', at(0.127))):
        y = d[col].values[1:]
        s = '%-12s FE-vs-new %.3f (%+.3f)' % (col[:7], mae(fe, y), (fe - y).mean())
        if rel: s += '   FE-vs-old %.3f' % mae(fe, pd.read_csv(OLD + rel)[col].values[1:])
        print(s)
    out = np.isclose(rad, 127, atol=0.05)
    y = d['T_outer (C)'].values[1:][k]
    print('  outer face: mean %.3f  min %.3f  max %.3f  (MAE vs database)' % (mae(S[:, out].mean(1), y), mae(S[:, out].min(1), y), mae(S[:, out].max(1), y)))
    y = d['T_avg (C)'].values[1:][k]
    defs = {'line, concrete': line[k], 'node mean, concrete': S[:, conc].mean(1), 'node mean, all': S.mean(1),
            '(min+max)/2, concrete': (S[:, conc].min(1) + S[:, conc].max(1)) / 2, 'node mean, outer+interface': (S[:, out].mean(1) + at(0.0254)[k]) / 2}
    for m, v in defs.items(): print('  T_avg as %-28s MAE %.3f  bias %+.3f' % (m, mae(v, y), (v - y).mean()))
    o = steel1d.simulate(d['Input Temperature (C)'].values, d['T_outer (C)'].iloc[0])
    print('  1-D vs our FE: inner %.3f  outer %.3f   | 1-D vs database: outer %.3f' % (mae(o['wall'], at(0.0254)), mae(o['outer'], at(0.127)), mae(o['outer'], d['T_outer (C)'].values[1:])))
