import json, glob, os, numpy as np
rows = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'norm_runs', '*.json')))]
by = {}
for r in rows: by.setdefault(r['variant'], []).append(r)
out = []
for k, v in by.items():
    a = np.array([r['val'] for r in v]); j = np.array([r['val_J'] for r in v])
    out.append((j.mean(), k, len(v), a.mean(0), a.std(0, ddof=1) if len(v) > 1 else a.std(0) * 0, j.std(ddof=1) if len(v) > 1 else 0, np.mean([r['best_epoch'] for r in v])))
out.sort(key=lambda x: x[0])
print('validation MAE in deg C (mean +- sd over seeds), sorted by J = 0.2 inner + 0.4 outer + 0.4 average')
print(f'{"variant":16s} {"n":>2s}  {"inner":>13s} {"outer":>13s} {"average":>13s}  {"J":>13s}  best_ep')
for J_, k, n, m, s, sj, be in out:
    print(f'{k:16s} {n:2d}  ' + ' '.join(f'{m[i]:6.3f}+-{s[i]:5.3f}' for i in range(3)) + f'  {J_:6.3f}+-{sj:5.3f}  {be:5.0f}')
