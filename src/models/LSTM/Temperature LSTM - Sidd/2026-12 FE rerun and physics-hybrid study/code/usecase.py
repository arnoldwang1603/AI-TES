"""Does ML earn its place next to a cheap physics model?   Nothing in any physics level is fitted to FE data.

    python usecase.py prep                 build and cache every physics reference
    python usecase.py run  GROUP PHYS N SEED
    python usecase.py summary

GROUP  temp    temperature database: train 245 / val 64 / test 70 (N = number of training cases used)
       extrap  train and validate only on cases whose peak input is < 400 C, test on the 70-case cases with peak >= 400 C
       conv    convection database: train on some film coefficients, test on film coefficients never seen
PHYS   none     no physics (the network predicts T - T_in)
       lumped   one concrete node, no steel, constant properties, 60 s step
       rough    3 concrete cells, no steel, constant properties, 60 s step
       nosteel  fine 1-D concrete, real property tables, inner wall = input
       full     steel wall + concrete, real property tables (the FE geometry)
"""
import os, sys, glob, json, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import fv
OUT = os.path.join(HERE, os.environ.get('USE_OUT', 'use_runs')); CACHE = os.path.join(HERE, os.environ.get('USE_CACHE', 'use_cache')); os.makedirs(OUT, exist_ok=True); os.makedirs(CACHE, exist_ok=True)
PHYS = ['none', 'lumped', 'rough', 'nosteel', 'full']
H_TRAIN = [5, 10, 30, 50, 80, 100, 300, 500]; H_TEST = [20, 40, 60, 70, 90, 200, 400]
R_S0, R_S1, R_C1 = 0.01905, 0.0254, 0.127


def solve(tin, T0, kind, h=None):
    """batched backward-Euler 1-D radial solver. tin [B,1441], T0 [B], h [B] film coefficient or None. returns [B,1440,3] = inner, outer, avg"""
    ns, nc, sub, const, steel = dict(lumped=(0, 1, 6, True, False), rough=(0, 3, 6, True, False), nosteel=(0, 24, 1, False, False), full=(6, 24, 1, False, True))[kind]
    if h is not None and not steel: ns, steel_res = 0, True
    f = fv.grid(nc, 1.3 if nc > 3 else 1.0)
    if steel: f = np.concatenate([np.linspace(R_S0, R_S1, ns + 1), f[1:]])
    n = len(f) - 1; rc = 0.5 * (f[:-1] + f[1:]); area = np.pi * (f[1:] ** 2 - f[:-1] ** 2); is_s = np.arange(n) < (ns if steel else 0)
    B = len(tin); dt = 10.0 * sub; steps = 1440 // sub
    wn = None
    if os.environ.get('USE_AVG') == 'nodes':                  # T_avg as the database defines it: mean over the FE mesh's concrete nodes
        j0 = ns if steel else 0; xp = np.r_[f[j0], rc[j0:]]; rn = np.load(os.path.join(HERE, 'fe_node_radii.npy'))
        wn = np.array([np.interp(rn, xp, e).mean() for e in np.eye(len(xp))])
    T = np.repeat(T0[:, None], n, 1).astype(float); out = np.empty((B, steps, 3))
    for t in range(steps):
        u = tin[:, (t + 1) * sub]
        k = np.where(is_s, 60.5, 2.25 if const else np.interp(T, [100, 400], [2.5, 2.0]))
        c = np.where(is_s, 434.0, 1000.0 if const else np.interp(T, [100, 200, 400], [900, 1000, 1100])); rho = np.where(is_s, 7850.0, 2400.0)
        k = np.broadcast_to(k, T.shape); c = np.broadcast_to(c, T.shape)
        G = 2 * np.pi / (np.log(f[1:-1] / rc[:-1]) / k[:, :-1] + np.log(rc[1:] / f[1:-1]) / k[:, 1:])
        Rb = np.log(rc[0] / f[0]) / (2 * np.pi * k[:, 0])
        if h is not None:                                      # film on the steel inner face (r = 19.05 mm); levels without steel get film + steel as resistances
            Rb = Rb + 1.0 / (h * 2 * np.pi * R_S0)
            if not steel: Rb = Rb + np.log(R_S1 / R_S0) / (2 * np.pi * 60.5)
        Gb = 1.0 / Rb
        C = rho * c * area / dt
        d = C.copy(); d[:, 0] += Gb; d[:, :-1] += G; d[:, 1:] += G
        rhs = C * T; rhs[:, 0] += Gb * u
        cp = np.empty((B, n - 1)); dp = np.empty((B, n))                              # Thomas algorithm, all cases at once
        dp[:, 0] = rhs[:, 0] / d[:, 0]; m = d[:, 0]
        for i in range(1, n):
            cp[:, i - 1] = -G[:, i - 1] / m; m = d[:, i] + G[:, i - 1] * cp[:, i - 1]; dp[:, i] = (rhs[:, i] + G[:, i - 1] * dp[:, i - 1]) / m
        T = dp
        for i in range(n - 2, -1, -1): T[:, i] -= cp[:, i] * T[:, i + 1]
        j = ns if steel else 0
        if steel:
            gs = 2 * np.pi * 60.5 / np.log(f[j] / rc[j - 1]); gc = 2 * np.pi * k[:, j] / np.log(rc[j] / f[j]); wall = (gs * T[:, j - 1] + gc * T[:, j]) / (gs + gc)
        elif h is None:
            wall = u
        else:                                                  # inner concrete face from the boundary heat flow
            q = Gb * (u - T[:, 0]); wall = T[:, 0] + q * np.log(rc[0] / f[0]) / (2 * np.pi * k[:, 0])
        dr = np.diff(f[j:]); out[:, t, 0] = wall; out[:, t, 1] = T[:, -1]; out[:, t, 2] = (T[:, j:] * dr).sum(1) / dr.sum() if wn is None else wall * wn[0] + T[:, j:] @ wn[1:]
    if sub > 1:                                                 # back to 10 s samples
        tc = np.arange(1, steps + 1) * sub; tf = np.arange(1, 1441); full = np.empty((B, 1440, 3))
        for b in range(B):
            start = [tin[b, 0] if h is None else T0[b], T0[b], T0[b]]
            for ch in range(3): full[b, :, ch] = np.interp(tf, np.r_[0, tc], np.r_[start[ch], out[b, :, ch]])
        return full
    return out


def conv_data():
    fs = []
    for f in sorted(glob.glob(os.path.join(HERE, '..', '..', 'new data', 'Convection input', '**', '*.csv'), recursive=True)):
        d = pd.read_csv(f); c = d['Convection (W/m2C)'].values
        if len(d) == 1441 and np.all(c == c[0]): fs.append((f, float(c[0])))
    return fs


def load(paths):
    d = fv.load(paths); return dict(tin=d['tin'], y=d['y'], names=d['names'])


def prep():
    sets = {}
    tr, va, te = fv.splits()
    sets['train'], sets['val'], sets['test'] = tr, va, te
    fs = conv_data(); rng = np.random.default_rng(0)
    seen = [x for x in fs if x[1] in H_TRAIN]; unseen = [x for x in fs if x[1] in H_TEST]
    idx = rng.permutation(len(seen)); nv = len(seen) // 7
    for name, lst in (('ctrain', [seen[i] for i in idx[nv:]]), ('cval', [seen[i] for i in idx[:nv]]), ('ctest', unseen)):
        d = load([x[0] for x in lst]); d['h'] = np.array([x[1] for x in lst]); sets[name] = d
    for name, d in sets.items():
        pack = dict(tin=d['tin'], y=d['y'])
        if 'h' in d: pack['h'] = d['h']
        for p in (['lumped', 'rough', 'nosteel', 'full'] if 'h' not in d else ['rough', 'full']):
            t0 = time.time(); pack['R_' + p] = solve(d['tin'], d['y'][:, 0, 1], p, d.get('h')); el = time.time() - t0
            e = np.abs(pack['R_' + p] - d['y'][:, 1:]).mean((0, 1))
            print(f'{name:7s} {p:8s} n={len(d["tin"]):4d}  physics MAE {e.round(3)}  {el:.1f}s', flush=True)
        np.savez(os.path.join(CACHE, name + '.npz'), **pack)


def run(group, phys, N, seed):
    import torch, torch.nn as nn
    from norm_exp import Net, W, J
    torch.manual_seed(seed); np.random.seed(seed); torch.set_num_threads(1)
    z = lambda n: dict(np.load(os.path.join(CACHE, n + '.npz')))
    if group == 'conv': tr, va, te = z('ctrain'), z('cval'), z('ctest')
    else: tr, va, te = z('train'), z('val'), z('test')
    def sub(d, m): return {k: v[m] for k, v in d.items()}
    if group == 'extrap':
        tr, va = sub(tr, tr['tin'].max(1) < 400), sub(va, va['tin'].max(1) < 400); te = sub(te, te['tin'].max(1) >= 400)
    if N and N < len(tr['tin']): tr = sub(tr, np.random.default_rng(100 + seed).permutation(len(tr['tin']))[:N])
    def ref(d): return d['tin'][:, 1:, None].repeat(3, 2) if phys == 'none' else d['R_' + phys]
    mu_sd = {}
    def pack(d, fit=False):
        R = ref(d); u = d['tin'][:, 1:]; T = d['y'][:, 1:]
        if fit: mu_sd['s'] = np.maximum((T - R).reshape(-1, 3).std(0), 1e-3)
        feats = [(u - 300) / 150, np.diff(d['tin'], axis=1), np.repeat((d['y'][:, 0, 1:2] - 300) / 150, 1440, 1)]
        if phys != 'none': feats += [R[:, :, 0] - u, (R[:, :, 1] - u) / 50, (R[:, :, 2] - u) / 50]
        if 'h' in d: feats.append(np.repeat(np.log10(d['h'])[:, None] - 1.7, 1440, 1))
        X = torch.tensor(np.stack(feats, -1).astype(np.float32))
        return X, torch.tensor(R, dtype=torch.float32), torch.tensor(T, dtype=torch.float32)
    Xtr, Rtr, Ttr = pack(tr, True); Xva, Rva, Tva = pack(va); Xte, Rte, Tte = pack(te)
    S = torch.tensor(mu_sd['s'], dtype=torch.float32); Wt = torch.tensor(W, dtype=torch.float32).view(1, 1, 3) / 2.667
    steps = int(os.environ.get('STEPS', 2880)); per = int(np.ceil(len(Xtr) / 16)); EP = max(1, int(np.ceil(steps / per))); every = max(1, EP // 90)    # same number of updates at every N
    m = Net(Xtr.shape[-1], int(os.environ.get('HID', 64))); opt = torch.optim.AdamW(m.parameters(), lr=float(os.environ.get('LR', 3e-3)), weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EP, eta_min=1.5e-4)
    @torch.no_grad()
    def ev(X, R, T):
        m.eval(); return torch.cat([(R[i:i+32] + S * m(X[i:i+32]) - T[i:i+32]).abs().mean(1) for i in range(0, len(X), 32)])
    best, bs, be = 1e18, None, 0; t0 = time.time()
    for ep in range(1, EP + 1):
        m.train()
        for b in torch.randperm(len(Xtr)).split(16):
            loss = ((m(Xtr[b]) - (Ttr[b] - Rtr[b]) / S).abs() * Wt).mean()
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        sch.step()
        if ep % every == 0 or ep == EP:
            v = J(ev(Xva, Rva, Tva).mean(0))
            if v < best: best, bs, be = v, {k: x.clone() for k, x in m.state_dict().items()}, ep
    last = ev(Xte, Rte, Tte)                                  # final-epoch model: no validation cases used to choose it
    m.load_state_dict(bs); ev_va = ev(Xva, Rva, Tva).mean(0); et = ev(Xte, Rte, Tte)
    phys_te = (Rte - Tte).abs().mean(1)
    if os.environ.get('USE_SAVEPRED'):                         # per-case predictions of the selected model (for plotting)
        with torch.no_grad(): pred = torch.cat([Rte[i:i+32] + S * m(Xte[i:i+32]) for i in range(0, len(Xte), 32)]).numpy()
        np.savez_compressed(os.path.join(OUT, f'{group}_{phys}_{N}_s{seed}' + os.environ.get('TAG', '') + '_pred.npz'), pred=pred.astype(np.float32), truth=Tte.numpy().astype(np.float32), phys=Rte.numpy().astype(np.float32), tin=te['tin'].astype(np.float32), names=te.get('names', np.array([])))
    row = dict(hid=int(os.environ.get('HID', 64)), lr=float(os.environ.get('LR', 3e-3)), steps=steps, group=group, phys=phys, N=len(Xtr), seed=seed, val=[float(x) for x in ev_va], test=[float(x) for x in et.mean(0)],
               test_median=[float(x) for x in et.median(0).values], test_last=[float(x) for x in last.mean(0)], phys_test=[float(x) for x in phys_te.mean(0)], n_test=len(Xte), best_ep=be, ep=EP, minutes=(time.time() - t0) / 60)
    name = f'{group}_{phys}_{N}_s{seed}' + os.environ.get('TAG', '')
    json.dump(row, open(os.path.join(OUT, name + '.json'), 'w')); torch.save(dict(state=bs, S=mu_sd['s']), os.path.join(OUT, name + '.pt'))
    print('FINAL', json.dumps(row), flush=True)


def summary():
    rows = [json.load(open(f)) for f in glob.glob(os.path.join(OUT, '*.json'))]
    df = {}
    for r in rows: df.setdefault((r['group'], r['phys'], r['N']), []).append(r)
    print('test MAE (C): inner / outer / average      [physics alone]  ->  [physics + LSTM, mean of seeds]')
    for key in sorted(df, key=lambda k: (k[0], PHYS.index(k[1]), k[2])):
        v = df[key]; t = np.mean([r['test'] for r in v], 0); md = np.mean([r['test_median'] for r in v], 0); p = v[0]['phys_test']
        ph = '      (T_in only)     ' if key[1] == 'none' else ' '.join(f'{x:7.3f}' for x in p)
        print(f'{key[0]:6s} {key[1]:8s} N={key[2]:4d} seeds={len(v)} n_test={v[0]["n_test"]:3d} | {ph} | ' + ' '.join(f'{x:7.3f}' for x in t) + ' | median case ' + ' '.join(f'{x:6.3f}' for x in md)
              + (' | no val selection ' + ' '.join(f'{x:6.3f}' for x in np.mean([r['test_last'] for r in v], 0)) if 'test_last' in v[0] else ''))


if __name__ == '__main__':
    if sys.argv[1] == 'prep': prep()
    elif sys.argv[1] == 'run': run(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))
    else: summary()
