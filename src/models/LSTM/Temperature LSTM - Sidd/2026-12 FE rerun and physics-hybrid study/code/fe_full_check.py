"""Does Ansys with exact nonlinear updates (thopt,full) agree with the 1-D model?  The team's deck uses thopt,quasi,0.05."""
import numpy as np, pandas as pd, steel1d as s
NEW = '../../Latest Database (11:30:26)/'
C = {'c4_new10': NEW + 'Case 4 (Linear Charging+Discharging)/2nd Run Case new 10.csv', 'test12': '../../data/tests/test_in_10s/(test)Case (12).csv',
     'c10_25': NEW + 'Case 10 (Discharging + Constant)/Case 25.csv'}
def outer(n):
    r = pd.read_csv('server_results/fe_runs/%s/radial.csv' % n, header=None, names=['t', 'r', 'n', 'T'])
    return r.groupby(['t', 'r']).T.mean().unstack().values[:, -1]
for n, f in C.items():
    d = pd.read_csv(f); db = d['T_outer (C)'].values[1:]
    m = s.simulate(d['Input Temperature (C)'].values, d['T_outer (C)'].iloc[0])['outer']
    q, full = outer(n), outer('full_' + n); mae = lambda a, b: np.abs(a - b).mean()
    print(f'{n:9s} outer MAE: 1D vs FE-full {mae(m, full):.3f} | FE-quasi vs FE-full {mae(q, full):.3f} (max {np.abs(q-full).max():.3f}) | database vs FE-full {mae(db, full):.3f}')
