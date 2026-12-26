"""Per-test-case graphs + gallery page.   usage: python make_case_gallery.py PRED_DIR DATA_TEST_DIR OUT_DIR
PRED_DIR holds <group>_<phys>_<N>_s<seed>_pred.npz written by usecase.py (USE_SAVEPRED=1). One figure per test case (seed 1 curves),
one index table with per-case errors (mean over all seeds)."""
import sys, os, glob, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
PRED, DATA, OUT = sys.argv[1:4]; os.makedirs(OUT + '/img', exist_ok=True)
files = sorted(glob.glob(DATA + '/*.csv')); names = [os.path.basename(f) for f in files]
def L(p, N=0, s=1, g='temp'): return np.load(f'{PRED}/{g}_{p}_{N}_s{s}_pred.npz')
seeds = sorted({int(f.split('_s')[-1].split('_')[0]) for f in glob.glob(f'{PRED}/temp_none_0_s*_pred.npz')})
base = L('none', 0, seeds[0]); truth = base['truth']; tin = base['tin']; phys = {p: L(p, 0, seeds[0])['phys'] for p in ('rough', 'full')}
M = {'LSTM only': 'none', '3-cell physics + LSTM': 'rough', 'Full 1-D + LSTM': 'full'}
pred = {k: [L(p, 0, s)['pred'] for s in seeds] for k, p in M.items()}
err = {k: np.mean([np.abs(x - truth).mean(1) for x in v], 0) for k, v in pred.items()}      # [case, 3] mean over seeds
err['3-cell physics alone'] = np.abs(phys['rough'] - truth).mean(1); err['Full 1-D alone'] = np.abs(phys['full'] - truth).mean(1)
C = {'LSTM only': '#d1242f', '3-cell physics + LSTM': '#1f6feb', 'Full 1-D + LSTM': '#2da44e', '3-cell physics alone': '#8b949e'}
t = np.arange(1, 1441) * 10 / 3600; ch = ['Inner wall', 'Outer wall', 'Cross-section average']; rows = []
for i, nm in enumerate(names):
    fig, ax = plt.subplots(2, 3, figsize=(14, 7.6), sharex=True)
    for c in range(3):
        a = ax[0, c]; a.plot(t, truth[i, :, c], 'k', lw=2.4, label='FE simulation (the truth)')
        a.plot(t, tin[i, 1:], color='#bbb', lw=1, label='Input temperature given to the model') if c == 0 else None
        a.plot(t, phys['rough'][i, :, c], color=C['3-cell physics alone'], ls=':', lw=1.4, label='3-cell physics alone')
        for k in ('LSTM only', '3-cell physics + LSTM', 'Full 1-D + LSTM'): a.plot(t, pred[k][0][i, :, c], color=C[k], lw=1.2, label=k)
        a.set_title(['Inner wall', 'Outer wall', 'Concrete average'][c] + ': temperature', fontsize=11); a.set_ylabel('Temperature (°C)') if c == 0 else None
        b = ax[1, c]
        for k in ('LSTM only', '3-cell physics + LSTM', 'Full 1-D + LSTM'): b.plot(t, pred[k][0][i, :, c] - truth[i, :, c], color=C[k], lw=1.2)
        b.plot(t, phys['rough'][i, :, c] - truth[i, :, c], color=C['3-cell physics alone'], ls=':', lw=1.2)
        b.axhline(0, color='k', lw=.8); b.set_xlabel('Time (hours)'); b.set_title('Error vs. truth (closer to 0 is better)', fontsize=10)
        b.set_ylabel('Prediction minus FE (°C)') if c == 0 else None
    h, l = ax[0, 0].get_legend_handles_labels(); fig.legend(h, l, ncol=3, loc='lower center', frameon=False, fontsize=10)
    fig.suptitle(f'Test case {i:02d}: {nm[:-4].split("__",1)[-1]}   (input {tin[i].min():.0f}-{tin[i].max():.0f} °C)\n'
                 f'Average outer-wall error:  LSTM only {err["LSTM only"][i,1]:.2f} °C   |   3-cell + LSTM {err["3-cell physics + LSTM"][i,1]:.2f} °C   |   Full 1-D + LSTM {err["Full 1-D + LSTM"][i,1]:.3f} °C', fontsize=12, fontweight='bold')
    fig.tight_layout(rect=(0, .11, 1, .93)); fig.savefig(f'{OUT}/img/case_{i:02d}.png', dpi=110); plt.close()
    rows.append(dict(case=i, file=nm, t_in_min=tin[i].min(), t_in_max=tin[i].max(), **{f'{k} {n}': err[k][i, j] for k in err for j, n in ((1, 'outer'), (2, 'avg'))}))
D = pd.DataFrame(rows); D.to_csv(OUT + '/per_case_errors.csv', index=False)
md = ['# Per-test-case results', '', f'70 test cases, one figure each. Curves are from seed {seeds[0]}; error columns are the mean over {len(seeds)} seeds. '
      'Errors are mean absolute error over the run, in C. Training: 245 cases, default settings (see the main README).', '',
      '**How to read a figure.** Top row: temperature over the 4-hour run at three places in the concrete (black = the FE simulation, i.e. the truth; the closer a coloured line is to black, the better). Bottom row: predictions minus the truth, so a line on zero is perfect. Red = LSTM alone, blue = 3-cell physics + LSTM, green = full 1-D physics + LSTM (it sits on zero), dotted grey = the 3-cell physics with no LSTM.', '',
      'Table columns are average errors in °C over the whole run (mean of 5 training runs); lower is better. "Full 1-D alone" is the physics solver with no LSTM.', '',
      '| Case | File | Input range (C) | LSTM only outer / avg | 3-cell + LSTM outer / avg | Full 1-D + LSTM outer / avg | Full 1-D alone outer / avg | Figure |', '|---|---|---|---|---|---|---|---|']
for r in rows:
    f = lambda k: f"{r[k + ' outer']:.3f} / {r[k + ' avg']:.3f}"
    md.append(f"| {r['case']:02d} | {r['file'][:-4].split('__',1)[-1]} | {r['t_in_min']:.0f}-{r['t_in_max']:.0f} | {f('LSTM only')} | {f('3-cell physics + LSTM')} | {f('Full 1-D + LSTM')} | {f('Full 1-D alone')} | [plot](img/case_{r['case']:02d}.png) |")
w = D.sort_values('LSTM only outer', ascending=False).head(8)
md += ['', '## Worst cases for LSTM only (outer wall)', ''] + [f"![case {r.case}](img/case_{r.case:02d}.png)" for r in w.head(3).itertuples()]
open(OUT + '/README.md', 'w').write('\n'.join(md) + '\n'); print('gallery', len(rows), 'cases;', 'median LSTM-only outer', np.median(D['LSTM only outer']).round(3), 'mean', D['LSTM only outer'].mean().round(3))

# ---------- noise robustness: cases whose names contain "Type 9" have jagged, noisy input temperatures ----------
noisy = np.array(['Type 9' in n for n in names]); ks = ['LSTM only', '3-cell physics + LSTM', 'Full 1-D + LSTM']
pd.DataFrame({k: [err[k][noisy, 1].mean(), err[k][~noisy, 1].mean()] for k in ks}, index=['noisy', 'other']).to_csv(OUT + '/noisy_vs_other_outer.csv')
