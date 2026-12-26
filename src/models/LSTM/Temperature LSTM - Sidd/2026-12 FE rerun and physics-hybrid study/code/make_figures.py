"""Builds every figure in ../figures from the saved results.  Run from PhysTFv4/v2 (needs steel1d.py and server_results/).
   usage: python make_figures.py OUT_DIR"""
import sys, re, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import steel1d as s
OUT = sys.argv[1]; NEW = '../../Latest Database (11:30:26)/'
BL, GR, RD, OR = '#1f6feb', '#8b949e', '#d1242f', '#e08a00'
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})

# ---------- parse summary.txt ----------
rows = []
for ln in open('server_results/full_data_study/logs_full/summary.txt'):
    m = re.match(r'(\w+)\s+(\w+)\s+N=\s*(\d+) seeds=(\d+) n_test=\s*(\d+) \|(.*)\|(.*)\| median case(.*)\| no val selection(.*)', ln)
    if not m: continue
    g, p, N, sd, nt, a, h, md, nv = m.groups(); f = lambda x: [float(v) for v in re.findall(r'[\d.]+', x)]
    a = f(a) if 'T_in' not in a else [np.nan] * 3
    rows.append(dict(group=g, physics=p, N_train=int(N), seeds=int(sd), n_test=int(nt),
        alone_inner=a[0], alone_outer=a[1], alone_avg=a[2], mean_inner=f(h)[0], mean_outer=f(h)[1], mean_avg=f(h)[2],
        median_inner=f(md)[0], median_outer=f(md)[1], median_avg=f(md)[2], noval_inner=f(nv)[0], noval_outer=f(nv)[1], noval_avg=f(nv)[2]))
T = pd.DataFrame(rows); T.to_csv(OUT + '/../results/results_table.csv', index=False)
t = T[T.group == 'temp']; e = T[T.group == 'extrap']
names = {'none': 'No physics\n(LSTM only)', 'lumped': 'Single node', 'rough': '3 cells', 'nosteel': 'Concrete only\n(fine)', 'full': 'Full 1-D\n(steel+concrete)'}
order = ['none', 'lumped', 'rough', 'nosteel', 'full']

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
    x = np.arange(5); w = .27
    al = [t[(t.physics == p) & (t.N_train == 245)]['alone_' + k].values[0] for p in order]
    mn = [t[(t.physics == p) & (t.N_train == 245)]['mean_' + k].values[0] for p in order]
    md = [t[(t.physics == p) & (t.N_train == 245)]['median_' + k].values[0] for p in order]
    a.bar(x - w, al, w, color=GR, label='Physics alone'); a.bar(x, mn, w, color=BL, label='Physics + LSTM (mean of cases)')
    a.bar(x + w, md, w, color='#79c0ff', label='Physics + LSTM (median case)')
    a.set_yscale('log'); a.set_xticks(x); a.set_xticklabels([names[p] for p in order], fontsize=8); a.set_title(ttl)
ax[0].set_ylabel('Test error (C, mean abs.)'); ax[0].legend(fontsize=8, loc='upper right'); fig.suptitle('Test error by physics level (245 training cases, 70 test cases, 3 seeds; values are rounded to 0.001 C)', fontsize=10)
fig.tight_layout(); fig.savefig(OUT + '/fig2_physics_levels.png', dpi=170); plt.close()

# ---------- Fig 3: data needed ----------
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for a, (k, ttl) in zip(ax, [('outer', 'Outer wall'), ('avg', 'Cross-section average')]):
    for p, c, lb in [('none', RD, 'LSTM only'), ('rough', BL, '3-cell physics + LSTM'), ('full', '#2da44e', 'Full 1-D + LSTM')]:
        d = t[t.physics == p].sort_values('N_train').replace(0.0, np.nan); a.plot(d.N_train, d['mean_' + k], 'o-', color=c, label=lb + ' (mean)')
        a.plot(d.N_train, d['median_' + k], 'o--', color=c, alpha=.45, ms=3, label=lb + ' (median case)')
    a.set_xscale('log'); a.set_yscale('log'); a.set_xticks([15, 30, 60, 120, 245]); a.set_xticklabels([15, 30, 60, 120, 245])
    a.set_xlabel('Training cases'); a.set_title(ttl)
ax[0].set_ylabel('Test error (C)'); h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, ncol=3, fontsize=8, loc='lower center'); fig.suptitle('How much training data is needed (70 test cases; errors are logged to 0.001 C, so lower points are "<= 0.001")', fontsize=10)
fig.tight_layout(rect=(0, .1, 1, 1)); fig.savefig(OUT + '/fig3_training_data_needed.png', dpi=170); plt.close()

# ---------- Fig 4: extrapolation ----------
fig, ax = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for a, (k, ttl) in zip(ax, [('outer', 'Outer wall'), ('avg', 'Cross-section average')]):
    ps = ['none', 'rough', 'full']; x = np.arange(3); w = .38
    a.bar(x - w/2, [e[e.physics == p]['alone_' + k].values[0] for p in ps], w, color=GR, label='Physics alone')
    a.bar(x + w/2, [e[e.physics == p]['mean_' + k].values[0] for p in ps], w, color=BL, label='Physics + LSTM')
    a.set_yscale('log'); a.set_xticks(x); a.set_xticklabels(['LSTM only', '3 cells', 'Full 1-D']); a.set_title(ttl)
ax[0].set_ylabel('Test error (C)'); ax[0].legend(fontsize=8); fig.suptitle('Extrapolation: trained on inputs below 400 C (118 cases), tested at 400 C and above (37 cases)', fontsize=10)
fig.tight_layout(); fig.savefig(OUT + '/fig4_extrapolation.png', dpi=170); plt.close()
print(T[['group', 'physics', 'N_train']].shape, 'ok')
