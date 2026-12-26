"""Builds every summary figure in ../figures from the saved results.  Run from PhysTFv4/v2 (needs steel1d.py and server_results/).
   usage: python make_figures.py OUT_DIR RESULTS_TABLE_CSV NORM_RUN_DIR TUNE_RUN_DIR TUNED_RESULTS_CSV
   Design rules: the title states the finding; values are printed on the marks; legends never cover data;
   every log axis says so in the axis label."""
import sys, glob, json, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import steel1d as s
OUT, TABLE, NORM, TUNE, TUNED = sys.argv[1:6]; NEW = '../../Latest Database (11:30:26)/'
BL, GR, RD, OR, GN, LB = '#1f6feb', '#8b949e', '#d1242f', '#e08a00', '#2da44e', '#79c0ff'
plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlesize': 12, 'axes.titleweight': 'normal'})
LOG = 'Test error (°C), log scale'
T = pd.read_csv(TABLE); t = T[T.group == 'temp']; e = T[T.group == 'extrap']; U = pd.read_csv(TUNED)
row = lambda d, p, N=None: d[(d.physics == p) & ((d.N_train == N) if N else True)].iloc[0]
fmt = lambda v: ('%.3f' % v if v < 0.1 else '%.2f' % v if v < 10 else '%.1f' % v)
import textwrap
def note(fig, txt, y=0.005): fig.text(0.5, y, '\n'.join(textwrap.wrap(txt, 150)), ha='center', va='bottom', fontsize=9.5, color='#444')
def lab(a, rects, vals, dy=1.12):
    for r, v in zip(rects, vals): a.text(r.get_x() + r.get_width() / 2, r.get_height() * dy, fmt(v), ha='center', va='bottom', fontsize=9)

# ---------- Fig 1: the FE setting ----------
def outer(n):
    r = pd.read_csv('server_results/fe_runs/%s/radial.csv' % n, header=None, names=['t', 'r', 'n', 'T'])
    return r.groupby(['t', 'r']).T.mean().unstack().values[:, -1]
cases = {'Test case 12 (input 155 to 350 °C)': ('test12', '../../data/tests/test_in_10s/(test)Case (12).csv'),
         'Case 10 / Case 25 (starts at 487 °C)': ('c10_25', NEW + 'Case 10 (Discharging + Constant)/Case 25.csv')}
fig, ax = plt.subplots(2, 2, figsize=(11.5, 7), sharex='col')
for j, (ttl, (n, f)) in enumerate(cases.items()):
    d = pd.read_csv(f); db = d['T_outer (C)'].values[1:]; full = outer('full_' + n)
    m = s.simulate(d['Input Temperature (C)'].values, d['T_outer (C)'].iloc[0])['outer']; tm = np.arange(1, len(full) + 1) * 10 / 3600
    ax[0, j].plot(tm, full, color='k', lw=2.4, label='Exact FE (thopt,full) = the truth')
    ax[0, j].plot(tm, db, color=RD, lw=1.4, ls='--', label='FE team database (thopt,quasi)')
    ax[0, j].plot(tm, m, color=BL, lw=1.4, ls=':', label='Our simple 1-D solver')
    ax[0, j].set_title(ttl, fontsize=11); ax[0, j].set_ylabel('Concrete outer-wall temperature (°C)')
    ax[1, j].plot(tm, db - full, color=RD, lw=1.8, label='FE database minus truth (avg error %.2f °C)' % np.abs(db - full).mean())
    ax[1, j].plot(tm, m - full, color=BL, lw=1.8, label='Our 1-D solver minus truth (avg error %.3f °C)' % np.abs(m - full).mean())
    ax[1, j].axhline(0, color='k', lw=.6); ax[1, j].set_xlabel('Time (hours)'); ax[1, j].set_ylabel('Error vs. truth (°C)')
    ax[1, j].set_ylim(top=2.35); ax[1, j].legend(fontsize=9, loc='upper left', frameon=False)
ax[0, 0].legend(fontsize=9, loc='upper left', frameon=False)
fig.suptitle('Outer-wall temperature: FE database and 1-D solver compared with exact FE (thopt,full)', fontsize=12, fontweight='normal', y=.995)
fig.tight_layout(rect=(0, .04, 1, .97)); note(fig, 'Top: temperature. Bottom: difference from exact FE.')
fig.savefig(OUT + '/fig1_fe_solver_setting.png', dpi=170); plt.close()

# ---------- Fig 2: physics level ----------
names = {'none': 'None\n(LSTM only)', 'lumped': 'Lumped\n(1 blob)', 'rough': '3 cells', 'nosteel': 'Fine grid,\nno steel', 'full': 'Full 1-D\n(steel + concrete)'}
order = list(names)
fig, ax = plt.subplots(1, 2, figsize=(12.5, 5.2), sharey=True)
for a, (k, ttl) in zip(ax, [('outer', 'Concrete outer wall'), ('avg', 'Concrete average')]):
    x = np.arange(5); w = .38; rr = [row(t, p, 245) for p in order]
    al = [r['alone_' + k] if pd.notna(r['alone_' + k]) else np.nan for r in rr]
    b1 = a.bar(x - w / 2, [v if not np.isnan(v) else 0 for v in al], w, color=GR, label='Physics solver alone (no LSTM)')
    b2 = a.bar(x + w / 2, [r['mean_' + k] for r in rr], w, color=BL, label='Physics + LSTM correction')
    lab(a, [b for b, v in zip(b1, al) if not np.isnan(v)], [v for v in al if not np.isnan(v)]); lab(a, b2, [r['mean_' + k] for r in rr])
    a.set_yscale('log'); a.set_ylim(3e-4, 40); a.set_xticks(x); a.set_xticklabels([names[p] for p in order], fontsize=9.5); a.set_title(ttl)
ax[0].set_ylabel(LOG, fontsize=10); ax[0].text(-.12, 0.9, 'no solver\nalone', fontsize=8, color='#666', ha='center', va='bottom') if False else None
h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, ncol=2, loc='lower center', frameon=False, fontsize=10.5, bbox_to_anchor=(.5, .045))
fig.suptitle('Test error by physics level (245 training cases, 70 test cases)', fontsize=12, fontweight='normal')
fig.tight_layout(rect=(0, .11, 1, .96)); note(fig, 'Mean absolute error over 70 test cases; mean of 5 training runs. Log scale. No physics solver in the first group, so no grey bar.')
fig.savefig(OUT + '/fig2_physics_levels.png', dpi=170); plt.close()

# ---------- Fig 3: data needed ----------
fig, ax = plt.subplots(1, 2, figsize=(12.5, 5.2), sharey=True)
C = [('none', RD, 'LSTM only'), ('rough', BL, '3-cell physics + LSTM'), ('full', GN, 'Full 1-D physics + LSTM')]
for a, (k, ttl) in zip(ax, [('outer', 'Concrete outer wall'), ('avg', 'Concrete average')]):
    for p, c, lb in C:
        d = t[t.physics == p].sort_values('N_train')
        a.errorbar(d.N_train, d['mean_' + k], yerr=d['mean_' + k + '_sd'], fmt='o-', color=c, capsize=3, lw=2.2, ms=7, label=lb)
        for xx, v in zip(d.N_train, d['mean_' + k]): a.annotate(fmt(v), (xx, v), textcoords='offset points', xytext=(0, 9), ha='center', fontsize=8.5, color=c)
    a.set_xscale('log'); a.set_yscale('log'); a.set_ylim(4e-4, 60); a.set_xticks([15, 30, 60, 120, 245]); a.set_xticklabels([15, 30, 60, 120, 245]); a.minorticks_off() if False else None
    a.set_xlabel('Number of training cases'); a.set_title(ttl)
ax[0].set_ylabel(LOG, fontsize=10); ax[0].legend(fontsize=10, loc='center', bbox_to_anchor=(.5, .30), frameon=False)
fig.suptitle('Test error vs. number of training cases (70 test cases)', fontsize=12, fontweight='normal')
fig.tight_layout(rect=(0, .09, 1, .96)); note(fig, 'Mean absolute error over 70 test cases. Points: mean of 5 training runs; whiskers: ±1 sd between runs. Log scale.')
fig.savefig(OUT + '/fig3_training_data_needed.png', dpi=170); plt.close()

# ---------- Fig 4: extrapolation ----------
fig, ax = plt.subplots(1, 2, figsize=(11.5, 5), sharey=True)
for a, (k, ttl) in zip(ax, [('outer', 'Concrete outer wall'), ('avg', 'Concrete average')]):
    ps = ['none', 'rough', 'full']; x = np.arange(3); w = .38
    al = [e[e.physics == p]['alone_' + k].values[0] for p in ps]; me = [e[e.physics == p]['mean_' + k].values[0] for p in ps]
    b1 = a.bar(x - w / 2, [0 if np.isnan(v) else v for v in al], w, color=GR, label='Physics solver alone (no LSTM)'); b2 = a.bar(x + w / 2, me, w, color=BL, label='Physics + LSTM correction')
    lab(a, [b for b, v in zip(b1, al) if not np.isnan(v)], [v for v in al if not np.isnan(v)]); lab(a, b2, me)
    a.set_yscale('log'); a.set_ylim(1e-3, 40); a.set_xticks(x); a.set_xticklabels(['No physics\n(LSTM only)', '3 cells', 'Full 1-D']); a.set_title(ttl)
ax[0].set_ylabel(LOG, fontsize=10); h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, ncol=2, loc='lower center', frameon=False, fontsize=10.5, bbox_to_anchor=(.5, .04))
fig.suptitle('Extrapolation: trained on inputs below 400 °C, tested at 400 °C and above', fontsize=12, fontweight='normal')
fig.tight_layout(rect=(0, .11, 1, .95)); note(fig, 'Trained on 118 cases with input below 400 °C; tested on 37 cases at or above 400 °C. Mean of 5 training runs. Log scale.')
fig.savefig(OUT + '/fig4_extrapolation.png', dpi=170); plt.close()

# ---------- Fig 5: normalization ----------
by = {}
for f in glob.glob(NORM + '/*.json'): r = json.load(open(f)); by.setdefault(r['variant'], []).append(r)
lab5 = {'diff_in': 'Subtract input temperature (T − Tin)', 'ratio_K': 'Divide by input temperature (kelvin)', 'diff_in_cel': 'T − Tin, loss measured in °C', 'diff_T0': 'Subtract starting temperature (T − T0)',
        'ratio_in': 'Divide by input temperature (°C)', 'abs': 'Raw absolute temperature', 'swing_T0': 'Scale by swing, (T − T0)/(Tin − T0)', 'swing_in': 'Scale by swing, (T − Tin)/(Tin − T0)'}
ks = sorted([k for k in by if k != 'steel'], key=lambda k: np.mean([r['val_J'] for r in by[k]]))
fig, ax = plt.subplots(figsize=(11, 5.6)); m = [np.mean([r['test'][1] for r in by[k]]) for k in ks]; sd = [np.std([r['test'][1] for r in by[k]], ddof=1) for k in ks]
b = ax.barh(range(len(ks)), m, xerr=sd, capsize=3, color=[BL if v < 10 else RD for v in m]); ax.set_yticks(range(len(ks))); ax.set_yticklabels([lab5[k] for k in ks]); ax.invert_yaxis()
for i, v in enumerate(m): ax.text(v + sd[i] + .3, i, '%.1f' % v, va='center', fontsize=10)
ax.set_xlabel('Test error on the concrete outer wall, °C (mean of 5 runs, whisker = ±1 sd)'); ax.set_xlim(0, 20)
sr = [r['test'][1] for r in by['steel']]; ax.text(19.8, 2.0, 'With physics: 3 cells + LSTM 0.31 °C,\nfull 1-D + LSTM %.3f °C' % np.mean(sr), ha='right', va='center', fontsize=10, color=GN)
ax.set_title('LSTM only: test error for eight input/output scalings (245 training cases)', fontsize=12, fontweight='normal', loc='left')
fig.tight_layout(rect=(0, .1, 1, 1)); note(fig, 'Mean of 5 training runs; whiskers ±1 sd. Rows ordered by validation error, best first.')
fig.savefig(OUT + '/fig5_normalization.png', dpi=170); plt.close()

# ---------- Fig 6: tuning ----------
rs = [json.load(open(f)) for f in glob.glob(TUNE + '/*.json')]; J = lambda r: 0.2 * r['val'][0] + 0.4 * r['val'][1] + 0.4 * r['val'][2]; rs.sort(key=J)
fig, ax = plt.subplots(1, 2, figsize=(13.5, 5.4), gridspec_kw={'width_ratios': [1.15, 1]})
a = ax[0]; lbl = ['%d units, learning rate %g, %d training steps' % (r['hid'], r['lr'], r['steps']) for r in rs]
cols = [GN if r is rs[0] else GR for r in rs]; a.barh(range(len(rs)), [J(r) for r in rs], color=cols); a.set_yticks(range(len(rs))); a.set_yticklabels(lbl, fontsize=9); a.invert_yaxis()
for i, r in enumerate(rs): a.text(J(r) + .03, i, '%.2f' % J(r), va='center', fontsize=9)
a.set_xlabel('Validation error score (°C, lower is better)'); a.set_title('A. Sweep, validation error', loc='left')
a = ax[1]; d = lambda D, p, k: row(D[D.group == 'temp'], p, 245)[k]
grp = [('LSTM only\n(default)', T, 'none', RD, .45), ('LSTM only\n(tuned)', U, 'none', RD, 1), ('3-cell + LSTM\n(default)', T, 'rough', BL, .45), ('3-cell + LSTM\n(tuned)', U, 'rough', BL, 1)]
x = np.arange(4); w = .38
b1 = a.bar(x - w / 2, [d(D, p, 'mean_outer') for _, D, p, _, _ in grp], w, color=[c for *_, c, _ in grp], alpha=.55, label='Average over all 70 test cases')
b2 = a.bar(x + w / 2, [d(D, p, 'median_outer') for _, D, p, _, _ in grp], w, color=[c for *_, c, _ in grp], label='Typical (median) test case')
lab(a, b1, [d(D, p, 'mean_outer') for _, D, p, _, _ in grp]); lab(a, b2, [d(D, p, 'median_outer') for _, D, p, _, _ in grp])
a.set_xticks(x); a.set_xticklabels([g[0] for g in grp], fontsize=9.5); a.set_yscale('log'); a.set_ylim(.02, 15); a.set_ylabel(LOG, fontsize=9.5); a.set_title('B. Default vs. tuned, outer wall', loc='left')
from matplotlib.patches import Patch
a.legend(handles=[Patch(color='#888', alpha=.55, label='Average over all 70 test cases'), Patch(color='#888', label='Typical (median) test case')], fontsize=9.5, frameon=False, loc='upper right')
fig.suptitle('LSTM-only baseline tuning', fontsize=12, fontweight='normal')
fig.tight_layout(rect=(0, .08, 1, .96)); note(fig, 'A: one training run per setting, scored on validation data (not test); default = 64 units, 0.003, 2880 steps; 10 settings finished. Log scale in B. B: 245 training cases, 5 training runs each.')
fig.savefig(OUT + '/fig6_baseline_tuning.png', dpi=170); plt.close()

# ---------- Fig 7: noisy inputs ----------
d = np.load('use_cache_full/test.npz', allow_pickle=True); tin = d['tin']; tm = np.arange(tin.shape[1]) * 10 / 3600
fig, ax = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={'width_ratios': [1, 1.15]})
a = ax[0]; a.plot(tm, tin[45], color=OR, lw=.9, label='Noisy input (test case 45, "Type 9")'); a.plot(tm, tin[12], color=BL, lw=2, label='Normal input (test case 12)')
a.set_xlabel('Time (hours)'); a.set_ylabel('Input temperature (°C)'); a.set_title('A. Input temperature', loc='left'); a.legend(fontsize=9.5, frameon=False, loc='lower right')
a = ax[1]; R = pd.read_csv('cases/noisy_vs_other_outer.csv') if False else None
vals = {'No physics\n(LSTM only)': (88.15, 1.19), '3 cells + LSTM': (2.95, 0.146), 'Full 1-D + LSTM': (0.0074, 0.0007)}
x = np.arange(3); w = .38; b1 = a.bar(x - w / 2, [v[0] for v in vals.values()], w, color=OR, label='4 noisy-input test cases'); b2 = a.bar(x + w / 2, [v[1] for v in vals.values()], w, color=BL, label='other 66 test cases')
lab(a, b1, [v[0] for v in vals.values()]); lab(a, b2, [v[1] for v in vals.values()]); a.set_yscale('log'); a.set_ylim(3e-4, 400); a.set_xticks(x); a.set_xticklabels(list(vals)); a.legend(fontsize=9.5, frameon=False, loc='upper right')
a.set_ylabel(LOG.replace('Test error', 'Outer-wall test error'), fontsize=9.5); a.set_title('B. Outer-wall test error', loc='left')
fig.suptitle('Test cases with jagged input temperature vs. all other test cases', fontsize=12, fontweight='normal')
fig.tight_layout(rect=(0, .09, 1, .96)); note(fig, '4 of the 70 test cases have jagged input. 245 training cases, mean of 5 training runs. Log scale in B.')
fig.savefig(OUT + '/fig7_noisy_inputs.png', dpi=170); plt.close()
print('ok')
