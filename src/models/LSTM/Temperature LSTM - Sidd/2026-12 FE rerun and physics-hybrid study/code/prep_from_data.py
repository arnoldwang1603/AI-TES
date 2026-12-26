"""Build the study cache directly from the regenerated CSVs (data/train, val, test) - no Ansys, no server.
   usage: USE_AVG=nodes USE_CACHE=use_cache_full python prep_from_data.py DATA_DIR"""
import os, sys, glob
os.environ['USE_AVG'] = 'nodes'; os.environ.setdefault('USE_CACHE', 'use_cache_full')
import numpy as np, pandas as pd, usecase, fv
src = sys.argv[1]
for split in ('train', 'val', 'test'):
    files = sorted(glob.glob(os.path.join(src, split, '*.csv'))); d = fv.load(files)
    pack = dict(tin=d['tin'], y=d['y'], names=np.array([os.path.basename(f) for f in files]))
    for p in ('lumped', 'rough', 'nosteel', 'full'): pack['R_' + p] = usecase.solve(d['tin'], d['y'][:, 0, 1], p)
    np.savez(os.path.join(usecase.CACHE, split + '.npz'), **pack)
    e = np.abs(pack['R_full'] - d['y'][:, 1:]).mean((0, 1)).round(3); print(split, len(files), 'full 1-D MAE inner/outer/avg', e, flush=True)
