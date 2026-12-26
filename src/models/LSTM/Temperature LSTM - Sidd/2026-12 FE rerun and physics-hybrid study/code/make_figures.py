"""Builds every figure in ../figures from the saved results.  Run from PhysTFv4/v2 (needs steel1d.py and server_results/).
   usage: python make_figures.py OUT_DIR RESULTS_TABLE_CSV [NORM_RUN_DIR] [TUNE_RUN_DIR] [TUNED_RESULTS_CSV]"""
import sys, re, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import steel1d as s
OUT = sys.argv[1]; NEW = '../../Latest Database (11:30:26)/'
BL, GR, RD, OR = '#1f6feb', '#8b949e', '#d1242f', '#e08a00'
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})

# ---------- results table (summarize_paper.py output; 5 seeds) ----------
TABLE = sys.argv[2]; NORM = sys.argv[3] if len(sys.argv) > 3 else None; TUNE = sys.argv[4] if len(sys.argv) > 4 else None; TUNED = sys.argv[5] if len(sys.argv) > 5 else None
T = pd.read_csv(TABLE); t = T[T.group == 'temp']; e = T[T.group == 'extrap']
names = {'none': 'No physics\n(LSTM only)', 'lumped': 'Single node', 'rough': '3 cells', 'nosteel': 'Concrete only\n(fine)', 'full': 'Full 1-D\n(steel+concrete)'}
order = ['none', 'lumped', 'rough', 'nosteel', 'full']
row = lambda d, p, N=None: d[(d.physics == p) & ((d.N_train == N) if N else True)].iloc[0]

# ---------- Fig 1: FE solver setting ----------
def outer(n):
    r = pd.read_csv('server_results/fe_runs/%s/radial.csv' % n, header=None, names=['t', 'r', 'n', 'T'])
    return r.groupby(['t', 'r']).T.mean().unstack().values[:, -1]
cases = {'Test case 12 (155-350 C input)': ('test12', '../../data/tests/test_in_10s/(test)Case (12).csv'),
         'Case 10, Case 25 (starts at 487 C)': ('c10_25', NEW + 'Case 10 (Discharging + Constant)/Case 25.csv')}
fig, ax = plt.subplots(2, 2, figsize=(11, 6.5), sharex='col')
for j, (ttl, (n, f)) in enumerate(cases.items()):
    d = pd.read_csv(f); db = d['T_outer (C)'].values[1:]; full = outer('full_' + n)
    m = s.simulate(d['Input Temperature (C)'].values, d['T_outer (C)'].iloc[0])['outer']; tm = np.arange(1, len(full) + 1) * 10 / 3600
    ax[0, j].plot(tm, full, color='k', lw=2, label='FE, exact updating (thopt,full)')
    ax[0, j].plot(tm, db, color=RD, lw=1.2, ls='--', label='FE database (thopt,quasi)')
    ax[0, j].plot(tm, m, color=BL, lw=1.2, ls=':', label='Our 1-D model')
    ax[0, j].set_title(ttl); ax[0, j].set_ylabel('Outer-wall temperature (C)')
    ax[1, j].plot(tm, db - full, color=RD, label='database - exact FE (MAE %.2f C)' % np.abs(db - full).mean())
    ax[1, j].plot(tm, m - full, color=BL, label='1-D model - exact FE (MAE %.3f C)' % np.abs(m - full).mean())
    ax[1, j].axhline(0, color='k', lw=.5); ax[1, j].set_xlabel('Time (h)'); ax[1, j].set_ylabel('Difference (C)'); ax[1, j].legend(fontsize=8)
ax[0, 0].legend(fontsize=8); fig.suptitle('Database vs exact FE (thopt,full) vs our 1-D model', y=.99); fig.tight_layout()
fig.savefig(OUT + '/fig1_fe_solver_setting.png', dpi=170); plt.close()

# ---------- Fig 2: physics level ----------
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for a, (k, ttl) in zip(ax, [('outer', 'Outer wall'), ('avg', 'Cross-section average')]):
    x = np.arange(5); w = .27; rr = [row(t, p, 245) for p in order]
    a.bar(x - w, [r['alone_' + k] for r in rr], w, color=GR, label='Physics alone')
    a.bar(x, [r['mean_' + k] for r in rr], w, yerr=[r['mean_' + k + '_sd'] for r in rr], capsize=2, color=BL, label='Physics + LSTM (mean of cases; bar = sd over seeds)')
    a.bar(x + w, [r['median_' + k] for r in rr], w, color='#79c0ff', label='Physics + LSTM (median case)')
    a.set_yscale('log'); a.set_xticks(x); a.set_xticklabels([names[p] for p in order], fontsize=8); a.set_title(ttl)
ax[0].set_ylabel('Test error (C, mean abs.)'); ax[0].legend(fontsize=7, loc='upper right'); fig.suptitle('Test error by physics level (245 training cases, 70 test cases, 5 seeds)', fontsize=10)
fig.tight_layout(); fig.savefig(OUT + '/fig2_physics_levels.png', dpi=170); plt.close()

# ---------- Fig 3: data needed ----------
fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
for a, (k, ttl) in zip(ax, [('outer', 'Outer wall'), ('avg', 'Cross-section average')]):
    for p, c, lb in [('none', RD, 'LSTM only'), ('rough', BL, '3-cell physics + LSTM'), ('full', '#2da44e', 'Full 1-D + LSTM')]:
        d = t[t.physics == p].sort_values('N_train')
        a.errorbar(d.N_train, d['mean_' + k], yerr=d['mean_' + k + '_sd'], fmt='o-', color=c, capsize=2, label=lb + ' (mean, +-sd over 5 seeds)')
        a.plot(d.N_train, d['median_' + k], 'o--', color=c, alpha=.45, ms=3, label=lb + ' (median case)')
    if TUNED:
        U = pd.read_csv(TUNED)
        for p, c, lb in [('none', RD, 'LSTM only, tuned'), ('rough', BL, '3-cell + LSTM, tuned')]:
            d = U[U.physics == p].sort_values('N_train'); a.errorbar(d.N_train, d['mean_' + k], yerr=d['mean_' + k + '_sd'], fmt='s:', color=c, mfc='white', capsize=2, label=lb + ' (mean)')
    a.set_xscale('log'); a.set_yscale('log'); a.set_xticks([15, 30, 60, 120, 245]); a.set_xticklabels([15, 30, 60, 120, 245]); a.set_xlabel('Training cases'); a.set_title(ttl)
ax[0].set_ylabel('Test error (C)'); h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, ncol=3, fontsize=7.5, loc='lower center'); fig.suptitle('How much training data is needed (70 test cases)', fontsize=10)
fig.tight_layout(rect=(0, .14, 1, 1)); fig.savefig(OUT + '/fig3_training_data_needed.png', dpi=170); plt.close()

# ---------- Fig 4: extrapolation ----------
fig, ax = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for a, (k, ttl) in zip(ax, [('outer', 'Outer wall'), ('avg', 'Cross-section average')]):
    ps = ['none', 'rough', 'full']; x = np.arange(3); w = .38
    a.bar(x - w/2, [e[e.physics == p]['alone_' + k].values[0] for p in ps], w, color=GR, label='Physics alone')
    a.bar(x + w/2, [e[e.physics == p]['mean_' + k].values[0] for p in ps], w, yerr=[e[e.physics == p]['mean_' + k + '_sd'].values[0] for p in ps], capsize=2, color=BL, label='Physics + LSTM (bar = sd over seeds)')
    a.set_yscale('log'); a.set_xticks(x); a.set_xticklabels(['LSTM only', '3 cells', 'Full 1-D']); a.set_title(ttl)
ax[0].set_ylabel('Test error (C)'); ax[0].legend(fontsize=8); fig.suptitle('Extrapolation: trained on inputs below 400 C (118 cases), tested at 400 C and above (37 cases)', fontsize=10)
fig.tight_layout(); fig.savefig(OUT + '/fig4_extrapolation.png', dpi=170); plt.close()
# ---------- Fig 5: normalization comparison ----------
if NORM:
    import glob, json
    by = {}
    for f in glob.glob(NORM + '/*.json'): r = json.load(open(f)); by.setdefault(r['variant'], []).append(r)
    lab = {'steel': 'Full 1-D reference\n+ LSTM', 'diff_in': 'T - T_in', 'ratio_K': 'divide by T_in (K)', 'diff_in_cel': 'T - T_in,\nloss in C', 'diff_T0': 'T - T_0', 'ratio_in': 'divide by T_in (C)', 'abs': 'absolute T', 'swing_T0': 'swing-scaled\n(T - T_0)', 'swing_in': 'swing-scaled\n(T - T_in)'}
    ks = sorted(by, key=lambda k: np.mean([r['val_J'] for r in by[k]]))
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    for a, (j, ttl) in zip(ax, [(1, 'Outer wall'), (2, 'Cross-section average')]):
        m = [np.mean([r['test'][j] for r in by[k]]) for k in ks]; sd = [np.std([r['test'][j] for r in by[k]], ddof=1) for k in ks]
        a.bar(range(len(ks)), m, yerr=sd, capsize=2, color=[('#2da44e' if k == 'steel' else BL) for k in ks]); a.set_yscale('log'); a.set_xticks(range(len(ks))); a.set_xticklabels([lab[k] for k in ks], fontsize=7, rotation=35, ha='right'); a.set_title(ttl)
    ax[0].set_ylabel('Test error (C), mean +- sd over 5 seeds'); fig.suptitle('Normalization / prediction-target comparison (LSTM, 245 training cases; ordered by validation error, best first)', fontsize=10)
    fig.tight_layout(); fig.savefig(OUT + '/fig5_normalization.png', dpi=170); plt.close()
# ---------- Fig 6: tuning of the no-physics baseline ----------
if TUNE:
    import glob, json
    rs = [json.load(open(f)) for f in glob.glob(TUNE + '/*.json')]
    rs.sort(key=lambda r: np.mean(r['val']) if False else 0.2 * r['val'][0] + 0.4 * r['val'][1] + 0.4 * r['val'][2])
    fig, a = plt.subplots(figsize=(9, 4)); lbl = [f"hid {r['hid']}, lr {r['lr']:g}, {r['steps']} steps" for r in rs]
    a.barh(range(len(rs)), [0.2 * r['val'][0] + 0.4 * r['val'][1] + 0.4 * r['val'][2] for r in rs], color=RD); a.set_yticks(range(len(rs))); a.set_yticklabels(lbl, fontsize=8); a.invert_yaxis()
    a.set_xlabel('Validation error J = 0.2 inner + 0.4 outer + 0.4 avg (C), seed 1'); a.set_title('LSTM-only baseline: hyperparameter sweep (245 training cases)', fontsize=10)
    fig.tight_layout(); fig.savefig(OUT + '/fig6_baseline_tuning.png', dpi=170); plt.close()
print('ok')
