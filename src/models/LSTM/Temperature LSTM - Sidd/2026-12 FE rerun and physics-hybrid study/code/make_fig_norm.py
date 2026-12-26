"""Normalization study figures.  Run from PhysTFv4/v2.
   usage: python make_fig_norm.py OUT_DIR NORM_RUN_DIR
   fig5a: the target y = (T - R)/S the network is trained on, for each variant, on three test cases
   fig5b: validation score and test error (inner / outer / average) per variant, one dot per training seed"""
import sys, glob, json, textwrap, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
OUT, NORM = sys.argv[1:3]
sys.argv = ['x']; import norm_exp as ne
BL, GR, RD, GN = '#1f6feb', '#8b949e', '#d1242f', '#2da44e'
plt.rcParams.update({'font.size': 14, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.titleweight': 'normal'})
tr, te = np.load('use_cache_full/train.npz', allow_pickle=True), np.load('use_cache_full/test.npz', allow_pickle=True)
dtr = {k: tr[k] for k in tr.files}; dte = {k: te[k] for k in te.files}

# variant -> (name, formula)
V = {'abs': ('Raw temperature', 'R = mean of T\nS = std of T'),
     'diff_in': ('Subtract input temperature', 'R = T_in\nS = std of (T − T_in)'),
     'ratio_K': ('Divide by input temperature (K)', 'R = T_in\nS = (T_in+273) × std of relative error'),
     'ratio_in': ('Divide by input temperature (°C)', 'R = T_in\nS = T_in × std of relative error'),
     'diff_T0': ('Subtract starting temperature', 'R = T_0\nS = std of (T − T_0)'),
     'swing_T0': ('Scale by case swing', 'R = T_0\nS = max|T_in − T_0| + 10'),
     'swing_in': ('Subtract T_in, scale by swing', 'R = T_in\nS = swing × std'),
     'steel': ('Full 1-D physics reference', 'R = steel + concrete solver\nS = std of (T − R)')}

# ---------- Fig 5a: the targets (8 variants + physics reference), one panel each ----------
short = {'abs': 'Raw temperature', 'diff_in': 'T − T_in', 'ratio_K': 'T / T_in (kelvin)', 'ratio_in': 'T / T_in (°C)', 'diff_T0': 'T − T_0',
         'swing_T0': 'T − T_0, ÷ swing', 'swing_in': 'T − T_in, ÷ swing', 'steel': 'Physics reference'}
cases = [(26, 'input 208-258 °C', '#e08a00'), (20, 'input 100-481 °C', BL), (37, 'input 411-495 °C', RD)]
t = np.arange(1, 1441) * 10 / 3600
fig, ax = plt.subplots(3, 3, figsize=(13, 11)); ax = ax.ravel()
a = ax[0]
for i, nm, c in cases: a.plot(t, dte['y'][i, 1:, 1], color=c, lw=3, label=nm); a.plot(t, dte['tin'][i, 1:], color=c, lw=1.5, ls='--')
a.set_title('Temperatures (°C): solid = outer wall, dashed = input', fontsize=11.5); h, l = a.get_legend_handles_labels()
for k, (v, nm) in enumerate(short.items()):
    R, S, st = ne.ref_scale(dtr, v, None); Rt, St, _ = ne.ref_scale(dte, v, None, st); a = ax[k + 1]
    for i, _, c in cases: a.plot(t, ((dte['y'][i, 1:] - Rt[i]) / St[i])[:, 1], color=c, lw=3)
    a.axhline(0, color='k', lw=.8); a.set_title(nm, color=GN if v == 'steel' else 'k')
for a in ax[6:]: a.set_xlabel('Time (h)')
for a in ax: a.set_xticks([0, 2, 4])
fig.suptitle('Target the network is trained on, outer wall, for three test cases', fontsize=15)
fig.legend(h, l, ncol=3, loc='lower center', frameon=False, fontsize=12, bbox_to_anchor=(.5, .03)); fig.tight_layout(rect=(0, .09, 1, .96)); fig.text(.5, .008, 'Target y = (T − R) / S. Each panel has its own y-axis (no units: y is a normalized quantity).', ha='center', fontsize=11.5, color='#444')
fig.savefig(OUT + '/fig5a_normalization_targets.png', dpi=130); plt.close()

# ---------- Fig 5b: results ----------
by = {}
for f in glob.glob(NORM + '/*.json'): r = json.load(open(f)); by.setdefault(r['variant'], []).append(r)
order = sorted([k for k in by if k not in ('steel',)], key=lambda k: np.mean([r['val_J'] for r in by[k]]))
lab = {**short, 'diff_in_cel': 'T − T_in, loss in °C'}
fig, ax = plt.subplots(1, 2, figsize=(13, 6.2), sharey=True, gridspec_kw={'width_ratios': [1, 1]}); y = np.arange(len(order))
for a, (j, ttl, log) in zip(ax, [(1, 'Outer wall: test error (°C)', False), (0, 'Inner wall: test error (°C), log scale', True)]):
    for i, k in enumerate(order):
        v = np.array([r['test'][j] for r in by[k]]); a.scatter(v, np.full(len(v), i) + np.linspace(-.2, .2, len(v)), s=55, color=BL, alpha=.6, zorder=3)
        a.plot([v.mean()] * 2, [i - .33, i + .33], color='k', lw=3, zorder=4)
    if log: a.set_xscale('log')
    else: a.set_xlim(0, 20)
    a.set_title(ttl); a.grid(axis='x', color='#e5e5e5', zorder=0)
ax[0].set_yticks(y); ax[0].set_yticklabels([lab[k] for k in order]); ax[0].invert_yaxis()
fig.suptitle('Test error by normalization variant (one dot per training seed, bar = mean)', fontsize=15)
fig.tight_layout(rect=(0, .1, 1, .95))
fig.text(.5, .012, 'Rows ordered by validation score (best at top). 245 training cases, 70 test cases, 5 seeds.\nFor comparison, the physics reference gives 0.001 °C (outer wall) and 0.002 °C (inner wall).', ha='center', fontsize=11.5, color='#444')
fig.savefig(OUT + '/fig5b_normalization_results.png', dpi=130); plt.close()
print('ok')
