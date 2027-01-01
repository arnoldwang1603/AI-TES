"""Normalization experiments for the sequence network.   usage:  python norm_exp.py VARIANT SEED      env: EP (180), HID (64), LOSS (norm|celsius), TEST (0|1)

Every variant trains the SAME network on the SAME data; only the quantity the network predicts changes.
    prediction in temperature units:   T_hat = R + S * y_hat          (y_hat = network output, normalized)
    training target:                   y     = (T - R) / S
R is the reference temperature, S the scale.  Nothing in R or S is fitted to the data except plain global means / stds
computed on the TRAINING files (the same "fit scaling on training sets" step as the flowchart).

variants without a physics model
    abs         R = mean of T, S = std of T                         (no reference at all)
    diff_in     R = T_in,      S = global std of (T - T_in)         (Method 1)
    ratio_in    R = T_in,      S = T_in * std of (T/T_in - 1)       (divide by T_in, Celsius)
    ratio_K     R = T_in,      S = (T_in + 273.15) * std            (divide by T_in, kelvin)
    diff_T0     R = T_initial, S = global std of (T - T_0)
    swing_T0    R = T_initial, S = case swing max|T_in - T_0|       (per-case, dimensionless response)
    swing_in    R = T_in,      S = case swing * std                 (per-case scaling of the Method-1 target)
variants with a physics reference (Method 2).  The solver uses the lab's ORIGINAL material properties; nothing is fitted.
    phys_orig       R = original 1D model (inner wall = input temperature)
    steel           R = steel wall + concrete 1D model (steel1d.py): FE geometry and materials, nothing fitted
    film_h<H>       R = 1D model with a film condition at the inner wall, h = H W/m2K given, NOT fitted   (e.g. film_h8640)
                    (physics variants also receive R - T_in as input features)
add suffix  _cel  to train with the loss in degrees C instead of normalized units, e.g.  diff_in_cel, film_h8640_cel
"""
import os, sys, re, json, time
import numpy as np, torch, torch.nn as nn
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import fv

OUT = os.path.join(HERE, os.environ.get('NORM_OUT', 'norm_runs')); os.makedirs(OUT, exist_ok=True)
W = np.array([1., 4., 3.])                    # loss weights inner : outer : average (same as the main model)
J = lambda e: float(0.2 * e[0] + 0.4 * e[1] + 0.4 * e[2])


def parse(variant):
    cel = variant.endswith('_cel'); v = variant[:-4] if cel else variant
    m = re.fullmatch(r'film_h(\d+(?:\.\d+)?)', v)
    return v, cel, (float(m.group(1)) if m else None)


def physics_ref(d, v, h):
    par = fv.NOMINAL.copy()
    if v == 'steel' and 'R_full' in d: return d['R_full']
    if v == 'steel':
        import steel1d
        o = [steel1d.simulate(d['tin'][i], d['y'][i, 0, 1]) for i in range(len(d['tin']))]
        return np.stack([np.stack([r['wall'], r['outer'], r['avg_line']], -1) for r in o])
    if v == 'phys_orig':
        p = fv.solve(d['tin'], d['y'][:, 0, 1], par); p[:, :, 0] = d['tin'][:, 1:]; return p
    par[0] = h                                                    # film coefficient is GIVEN, not fitted
    return fv.solve(d['tin'], d['y'][:, 0, 1], par)


def ref_scale(d, v, h, st=None):
    """returns R, S (both [B,1440,3]) and, when st is None, the training statistics to reuse for val / test."""
    u = d['tin'][:, 1:, None] * np.ones((1, 1, 3)); T = d['y'][:, 1:]; T0 = d['y'][:, 0:1, 1:2] * np.ones((1, 1440, 3))
    swing = np.abs(d['tin'][:, 1:] - d['y'][:, 0:1, 1]).max(1)[:, None, None] + 10.0 * np.ones((1, 1440, 3))
    fit = st is None; st = {} if fit else st
    def sd(x, key):
        if fit: st[key] = np.maximum(x.reshape(-1, 3).std(0), 1e-6)
        return st[key]
    if v == 'abs':
        if fit: st['mu'] = T.reshape(-1, 3).mean(0)
        R = st['mu'] * np.ones_like(T); S = sd(T, 's') * np.ones_like(T)
    elif v == 'diff_in': R = u; S = sd(T - u, 's') * np.ones_like(T)
    elif v == 'ratio_in': R = u; S = u * sd((T - u) / u, 's')
    elif v == 'ratio_K': R = u; S = (u + 273.15) * sd((T - u) / (u + 273.15), 's')
    elif v == 'diff_T0': R = T0; S = sd(T - T0, 's') * np.ones_like(T)
    elif v == 'swing_T0': R = T0; S = swing
    elif v == 'swing_in': R = u; S = swing * sd((T - u) / swing, 's')
    elif v in ('phys_orig', 'steel') or v.startswith('film_h'):
        R = physics_ref(d, v, h); S = sd(T - R, 's') * np.ones_like(T)
    else: raise SystemExit('unknown variant ' + v)
    return R.astype(np.float64), S.astype(np.float64), st


def features(d, R, use_ref):
    tin = d['tin']; u = tin[:, 1:]; du = np.diff(tin, axis=1); T0 = d['y'][:, 0, 1:2]
    f = [(u - 300) / 150, du, np.repeat((T0 - 300) / 150, 1440, 1)]
    if use_ref: f += [(R[:, :, 0] - u), (R[:, :, 1] - u) / 50, (R[:, :, 2] - u) / 50]
    return np.stack(f, -1).astype(np.float32)


class Net(nn.Module):                      # same size and structure as the main model, without the tanh bound on the output
    def __init__(self, nf, hid):
        super().__init__(); self.h0 = nn.Linear(1, hid); self.c0 = nn.Linear(1, hid); self.inp = nn.Linear(nf, hid)
        self.lstm = nn.LSTM(hid, hid, batch_first=True); self.drop = nn.Dropout(0.05); self.head = nn.Linear(hid, 3)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)
    def forward(self, x):
        z = x[:, 0, 2:3]                                                  # scaled initial temperature
        h, _ = self.lstm(torch.relu(self.inp(x)), (torch.tanh(self.h0(z))[None], torch.tanh(self.c0(z))[None]))
        return self.head(self.drop(h))


def main():
    variant, seed = sys.argv[1], int(sys.argv[2]); EP = int(os.environ.get('EP', 180)); hid = int(os.environ.get('HID', 64))
    v, cel, h = parse(variant); cel = cel or os.environ.get('LOSS', 'norm') == 'celsius'
    torch.manual_seed(seed); np.random.seed(seed); torch.set_num_threads(1)
    if os.environ.get('NORM_CACHE'):                                       # corrected (thopt,full) data: use the study cache
        z = lambda k: dict(np.load(os.path.join(HERE, os.environ['NORM_CACHE'], k + '.npz')))
        tr, va, te = z('train'), z('val'), z('test')
    else: tr, va, te = fv.splits()
    use_ref = v in ('phys_orig', 'steel') or v.startswith('film_h')
    def pack(d, st=None):
        R, S, st = ref_scale(d, v, h, st); X = torch.tensor(features(d, R, use_ref))
        T = torch.tensor(d['y'][:, 1:], dtype=torch.float32)
        return X, torch.tensor(R, dtype=torch.float32), torch.tensor(S, dtype=torch.float32), T, st
    Xtr, Rtr, Str, Ttr, st = pack(tr); Xva, Rva, Sva, Tva, _ = pack(va, st)
    Wt = torch.tensor(W, dtype=torch.float32).view(1, 1, 3) / 2.667
    m = Net(Xtr.shape[-1], hid); EPS = EP
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-4); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPS, eta_min=1.5e-4)
    @torch.no_grad()
    def ev(X, R, S, T):                                                    # per-file MAE in deg C
        m.eval(); return torch.cat([(R[i:i+32] + S[i:i+32] * m(X[i:i+32]) - T[i:i+32]).abs().mean(1) for i in range(0, len(X), 32)])
    e0 = ev(Xva, Rva, Sva, Tva).mean(0); best, bs, be, curve = J(e0), {k: x.clone() for k, x in m.state_dict().items()}, 0, [J(e0)]; t0 = time.time()
    for ep in range(1, EPS + 1):
        m.train()
        for b in torch.randperm(len(Xtr)).split(16):
            y_hat = m(Xtr[b])
            if cel: loss = ((Rtr[b] + Str[b] * y_hat - Ttr[b]).abs() * Wt).mean() / 20.0     # loss in deg C
            else:   loss = ((y_hat - (Ttr[b] - Rtr[b]) / Str[b]).abs() * Wt).mean()           # loss in normalized units
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        sch.step(); e = ev(Xva, Rva, Sva, Tva).mean(0); curve.append(J(e))
        if J(e) < best: best, bs, be = J(e), {k: x.clone() for k, x in m.state_dict().items()}, ep
        if ep % 10 == 0 or ep == EPS: print(f'{variant} s{seed} ep {ep}/{EPS} valJ {J(e):.4f} best {best:.4f}@{be} {time.time()-t0:.0f}s', flush=True)
    m.load_state_dict(bs); e = ev(Xva, Rva, Sva, Tva).mean(0)
    row = dict(variant=variant, seed=seed, ep=EPS, loss='celsius' if cel else 'norm', best_epoch=be, val=[float(x) for x in e], val_J=J(e),
               val_at_start=[float(x) for x in e0], curve=curve, minutes=(time.time() - t0) / 60)
    if os.environ.get('TEST') == '1':                                      # only for configurations already chosen on validation
        Xte, Rte, Ste, Tte, _ = pack(te, st); row['test'] = [float(x) for x in ev(Xte, Rte, Ste, Tte).mean(0)]
    json.dump(row, open(os.path.join(OUT, f'{variant}_s{seed}.json'), 'w')); print('FINAL', variant, seed, [round(x, 4) for x in row['val']], 'J', round(row['val_J'], 4), flush=True)


if __name__ == '__main__':
    main()
