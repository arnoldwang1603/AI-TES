"""Aggregate use_runs_paper/*.json (5 seeds) -> results_table.csv.  usage: python summarize_paper.py RUN_DIR OUT_CSV"""
import sys, glob, json, numpy as np, pandas as pd
R = [json.load(open(f)) for f in sorted(glob.glob(sys.argv[1] + '/*.json'))]; rows = []
keys = {}
for r in R: keys.setdefault((r['group'], r['phys'], r['N']), []).append(r)
for (g, p, N), v in sorted(keys.items()):
    d = dict(group=g, physics=p, N_train=N, seeds=len(v), n_test=v[0]['n_test'])
    for name, k in (('mean', 'test'), ('median', 'test_median'), ('noval', 'test_last')):
        a = np.array([r[k] for r in v])
        for j, c in enumerate(('inner', 'outer', 'avg')):
            d[f'{name}_{c}'] = a[:, j].mean(); d[f'{name}_{c}_sd'] = a[:, j].std(ddof=1) if len(v) > 1 else 0.0
    a = np.array(v[0]['phys_test'])
    for j, c in enumerate(('inner', 'outer', 'avg')): d[f'alone_{c}'] = np.nan if p == 'none' else a[j]
    d['train_minutes'] = np.mean([r['minutes'] for r in v]); rows.append(d)
T = pd.DataFrame(rows); T.to_csv(sys.argv[2], index=False, float_format='%.5g')
pd.set_option('display.width', 250); print(T[['group', 'physics', 'N_train', 'seeds', 'alone_outer', 'mean_outer', 'mean_outer_sd', 'median_outer', 'mean_avg', 'mean_avg_sd', 'mean_inner', 'noval_outer']].round(4).to_string())
