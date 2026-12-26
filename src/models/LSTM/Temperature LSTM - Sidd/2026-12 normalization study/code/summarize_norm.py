"""Normalization comparison table.  usage: python summarize_norm.py RUN_DIR OUT_CSV
Variants are ranked by VALIDATION J = 0.2 inner + 0.4 outer + 0.4 average; test error is reported for all variants but not used to rank."""
import sys, glob, json, numpy as np, pandas as pd
by = {}
for f in sorted(glob.glob(sys.argv[1] + '/*.json')): r = json.load(open(f)); by.setdefault(r['variant'], []).append(r)
rows = []
for k, v in by.items():
    va = np.array([r['val'] for r in v]); te = np.array([r['test'] for r in v]) if 'test' in v[0] else np.full((len(v), 3), np.nan); J = np.array([r['val_J'] for r in v])
    d = dict(variant=k, seeds=len(v), val_J=J.mean(), val_J_sd=J.std(ddof=1) if len(v) > 1 else 0, best_epoch=np.mean([r['best_epoch'] for r in v]))
    for j, c in enumerate(('inner', 'outer', 'avg')): d[f'val_{c}'] = va[:, j].mean(); d[f'test_{c}'] = te[:, j].mean(); d[f'test_{c}_sd'] = te[:, j].std(ddof=1) if len(v) > 1 else 0
    rows.append(d)
T = pd.DataFrame(rows).sort_values('val_J'); T.to_csv(sys.argv[2], index=False, float_format='%.5g'); pd.set_option('display.width', 220); print(T.round(3).to_string(index=False))
