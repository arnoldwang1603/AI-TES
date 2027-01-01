"""use_cache/ (old FE targets) -> use_cache_full/ (targets from the thopt,full regeneration), matched by split and position
(job names are split_index in the order of fv.splits()); each input history is checked against the deck that was solved.
    python retarget.py FE_RESULTS_DIR"""
import os, sys
import numpy as np, pandas as pd
src = sys.argv[1]; man = pd.read_csv(os.path.join(src, 'manifest.csv'))
os.makedirs('use_cache_full', exist_ok=True)
for split in ('train', 'val', 'test'):
    d = dict(np.load(f'use_cache/{split}.npz')); old = d['y'].copy()
    for i in range(len(d['tin'])):
        name = '%s_%03d' % (split, i)
        deck = open(os.path.join(src, '..', 'jobs', name, 'run.inp'), errors='ignore').read()
        vals = np.array([float(l.split('=')[1]) for l in deck.split('\n') if l.startswith('_loadvari') and ',1,1) =' in l])
        assert len(vals) == 1441 and np.abs(vals - d['tin'][i]).max() < 1e-3, name
        d['y'][i, 1:] = np.loadtxt(os.path.join(src, name + '.csv'), delimiter=',')[:, [2, 1, 3]]     # inner, outer, avg
    os.environ['USE_AVG'] = 'nodes'; import usecase
    for k in [k for k in d if k.startswith('R_')]:
        d[k] = usecase.solve(d['tin'], d['y'][:, 0, 1], k[2:])
    np.savez(f'use_cache_full/{split}.npz', **d)
    print(split, len(d['tin']), 'change in targets (inner/outer/avg)', np.abs(d['y'] - old).mean((0, 1)).round(3))
    for k in sorted(k for k in d if k.startswith('R_')):
        e = np.abs(d[k] - d['y'][:, 1:]).mean(1)
        print(f'   {k[2:]:8s} physics alone MAE {e.mean(0).round(3)}  median {np.median(e, 0).round(3)}  worst case {e.max(0).round(3)}')
