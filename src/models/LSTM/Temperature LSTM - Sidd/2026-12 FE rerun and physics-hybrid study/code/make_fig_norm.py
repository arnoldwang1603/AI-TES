"""Normalization study figures.  Run from PhysTFv4/v2.
   usage: python make_fig_norm.py OUT_DIR NORM_RUN_DIR
   fig5a: the target y = (T - R)/S the network is trained on, for each variant, on three test cases
   fig5b: validation score and test error (inner / outer / average) per variant, one dot per training seed"""
import sys, glob, json, textwrap, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
OUT, NORM = sys.argv[1:3]
sys.argv = ['x']; import norm_exp as ne
BL, GR, RD, GN = '#1f6feb', '#8b949e', '#d1242f', '#2da44e'
plt.rcParams.update({'font.size': 10.5, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.titleweight': 'normal'})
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

# ---------- Fig 5a: the targets ----------
cases = [(26, 'Case (3): input 208-258 °C', '#e08a00'), (20, 'Case (24): input 100-481 °C', BL), (37, 'Case (4): input 411-495 °C', RD)]
t = np.arange(1, 1441) * 10 / 3600
fig, ax = plt.subplots(2, 5, figsize=(17, 7.4)); ax = ax.ravel()
a = ax[0]
for i, nm, c in cases:
    a.plot(t, dte['y'][i, 1:, 1], color=c, lw=2, label=nm); a.plot(t, dte['tin'][i, 1:], color=c, lw=1, ls='--')
a.set_title('Temperatures (°C)\nsolid: outer wall T, dashed: input T_in', fontsize=9.5); a.set_ylabel('°C')
for k, (v, (nm, fm)) in enumerate(V.items()):
    R, S, st = ne.ref_scale(dtr, v, None); Rt, St, _ = ne.ref_scale(dte, v, None, st)
    a = ax[k + 1]
    for i, _, c in cases:
        y = ((dte['y'][i, 1:] - Rt[i]) / St[i])[:, 1]; a.plot(t, y, color=c, lw=1.6)
    a.axhline(0, color='k', lw=.5); a.set_title(nm + '\n' + fm, fontsize=9.5)
    if v == 'steel': a.set_ylabel('')
ax[5].set_ylabel('target y (dimensionless)')
ax[0].set_ylabel('°C')
for a in ax[5:9]: a.set_xlabel('Time (h)')
ax[9].axis('off')
for j, (_, nm, c) in enumerate(cases): ax[9].plot([0, .12], [.8 - .14 * j] * 2, color=c, lw=3, transform=ax[9].transAxes); ax[9].text(.16, .8 - .14 * j, nm, transform=ax[9].transAxes, va='center', fontsize=10)
ax[9].text(0, .18, 'Colours are the same in every panel.\nTop-left panel: the temperatures\nbeing normalized.', transform=ax[9].transAxes, fontsize=9.5, color='#444')
fig.suptitle('Prediction target of each normalization variant: y = (T − R) / S, outer wall, three test cases', fontsize=12.5)
fig.tight_layout(rect=(0, .07, 1, .96))
fig.text(.5, .008, '\n'.join(textwrap.wrap('T = concrete outer-wall temperature, R = reference, S = scale. Statistics are computed on the training set and applied unchanged to these test cases. The network is trained to predict y; the temperature estimate is R + S·y. Panels have independent y-axes.', 190)), ha='center', fontsize=9.5, color='#444')
fig.savefig(OUT + '/fig5a_normalization_targets.png', dpi=160); plt.close()

# ---------- Fig 5b: results ----------
by = {}
for f in glob.glob(NORM + '/*.json'): r = json.load(open(f)); by.setdefault(r['variant'], []).append(r)
order = sorted([k for k in by if k != 'steel'], key=lambda k: np.mean([r['val_J'] for r in by[k]])) + ['steel']
vlab = {**{k: V[k][0] for k in V}, 'diff_in_cel': 'Subtract input temperature,\nloss measured in °C'}
cols = [('Validation score J', lambda r: r['val_J'], 'weighted validation error (°C-like units)'), ('Test error, inner wall (°C)', lambda r: r['test'][0], ''),
        ('Test error, outer wall (°C)', lambda r: r['test'][1], ''), ('Test error, concrete average (°C)', lambda r: r['test'][2], '')]
fig, ax = plt.subplots(1, 4, figsize=(17, 5.6), sharey=True); y = np.arange(len(order))
for a, (ttl, fn, _) in zip(ax, cols):
    for i, k in enumerate(order):
        vals = np.array([fn(r) for r in by[k]]); c = GN if k == 'steel' else BL
        a.scatter(vals, np.full(len(vals), i) + np.linspace(-.18, .18, len(vals)), s=26, color=c, alpha=.55, zorder=3)
        a.plot([vals.mean()] * 2, [i - .3, i + .3], color='k', lw=2, zorder=4)
        a.text(vals.max() * 1.35, i, '%.3g' % vals.mean(), va='center', fontsize=9)
    a.set_xscale('log'); a.set_title(ttl, fontsize=11); a.grid(axis='x', color='#e5e5e5', zorder=0); a.set_xlim(5e-4, 300)
ax[0].set_yticks(y); ax[0].set_yticklabels([vlab[k] + ('' if k == 'steel' else '') for k in order], fontsize=9.5); ax[0].invert_yaxis()
for a in ax: a.set_xlabel('log scale')
fig.suptitle('Normalization variants: validation score and test error, 5 training seeds each (245 training cases, 70 test cases)', fontsize=12.5)
fig.tight_layout(rect=(0, .09, 1, .95))
fig.text(.5, .01, '\n'.join(textwrap.wrap('Each dot is one training seed; the black bar is the mean (value printed at right). J = 0.2 x inner + 0.4 x outer + 0.4 x average validation error. Rows are ordered by mean J, best first, which is how a variant would be chosen without looking at the test set. The last row is the physics-reference model (green).', 200)), ha='center', fontsize=9.5, color='#444')
fig.savefig(OUT + '/fig5b_normalization_results.png', dpi=160); plt.close()
print('ok', order)
