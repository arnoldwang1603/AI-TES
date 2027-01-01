"""Wall-clock cost per test case, single CPU thread: 1-D solvers and LSTM inference (trained models from use_runs_paper).
   Ansys times are measured separately (about 108 s quasi / 162 s full per case on 2 cores).   usage: USE_CACHE=use_cache_full python timing.py"""
import os, time, json, numpy as np, torch
os.environ['USE_AVG'] = 'nodes'; import usecase; from norm_exp import Net
torch.set_num_threads(1); te = dict(np.load(os.path.join(usecase.CACHE, 'test.npz'))); n = len(te['tin']); out = {}
for kind in ('lumped', 'rough', 'nosteel', 'full'):
    usecase.solve(te['tin'][:2], te['y'][:2, 0, 1], kind); t0 = time.time(); usecase.solve(te['tin'], te['y'][:, 0, 1], kind); out['solver_' + kind + '_batch70_s_per_case'] = (time.time() - t0) / n
    t0 = time.time()
    for i in range(5): usecase.solve(te['tin'][i:i+1], te['y'][i:i+1, 0, 1], kind)
    out['solver_' + kind + '_single_s_per_case'] = (time.time() - t0) / 5
for phys in ('none', 'rough', 'full'):
    ck = torch.load(f'use_runs_paper/temp_{phys}_0_s1.pt', weights_only=False); nf = 3 + (0 if phys == 'none' else 3)
    m = Net(nf, 64); m.load_state_dict(ck['state']); m.eval(); X = torch.randn(n, 1440, nf)
    with torch.no_grad():
        m(X[:2]); t0 = time.time(); m(X); out['lstm_' + phys + '_batch70_s_per_case'] = (time.time() - t0) / n
        t0 = time.time()
        for i in range(5): m(X[i:i+1])
        out['lstm_' + phys + '_single_s_per_case'] = (time.time() - t0) / 5
json.dump(out, open('timing.json', 'w'), indent=1); [print(k, '%.4f' % v) for k, v in out.items()]
