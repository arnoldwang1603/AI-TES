"""Normalization study figures, one simple message per figure.  Run from PhysTFv4/v2.
   usage: python make_fig_norm.py OUT_DIR NORM_RUN_DIR
   variant_<name>.png : true outer-wall temperature, the reference curve R, and the gap the network has to predict (one test case)
   results_<wall>.png : plain bar chart of test error per variant"""
import sys, glob, json, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
OUT, NORM = sys.argv[1:3]
sys.argv = ['x']; import norm_exp as ne
plt.rcParams.update({'font.size': 15, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.titleweight': 'normal'})
BLK, REF, GAP, GRY, GN, BL = '#111111', '#d1242f', '#f4c7c3', '#9aa0a6', '#2da44e', '#1f6feb'
tr, te = np.load('use_cache_full/train.npz', allow_pickle=True), np.load('use_cache_full/test.npz', allow_pickle=True)
dtr = {k: tr[k] for k in tr.files}; dte = {k: te[k] for k in te.files}
CASE = 20; t = np.arange(1, 1441) * 10 / 3600
T = dte['y'][CASE, 1:, 1]; TIN = dte['tin'][CASE, 1:]

V = {'abs': ('Raw temperature', 'a fixed temperature (the average over all training data)', 'the spread (std) of temperatures in the training data'),
     'diff_in': ('T − T_in', 'the input temperature curve', 'the typical size of (T − T_in) in the training data'),
     'ratio_K': ('T / T_in (kelvin)', 'the input temperature curve', 'the same, but larger when the input is hotter (proportional to T_in in kelvin)'),
     'ratio_in': ('T / T_in (°C)', 'the input temperature curve', 'the same, but proportional to T_in in °C'),
     'diff_T0': ('T − T_0', 'a flat line at the starting temperature', 'the typical size of (T − T_0) in the training data'),
     'swing_T0': ('T − T_0, divided by the case swing', 'a flat line at the starting temperature', "this case's own temperature swing (max |T_in − T_0| + 10)"),
     'swing_in': ('T − T_in, divided by the case swing', 'the input temperature curve', "this case's own temperature swing times a training-set constant"),
     'steel': ('Physics reference (1-D solver)', 'the output of the 1-D physics solver', 'the typical size of the solver error in the training data')}
info = {}
for v, (nm, rd, sd_) in V.items():
    R, S, st = ne.ref_scale(dtr, v, None); Rt, St, _ = ne.ref_scale(dte, v, None, st)
    r = Rt[CASE][:, 1]; s = St[CASE][:, 1]; info[v] = float(np.mean(s))
    fig, a = plt.subplots(figsize=(9, 6))
    if not np.allclose(r, TIN): a.plot(t, TIN, color=GRY, lw=2, ls='--', label='input temperature (steel inner face)')
    a.fill_between(t, r, T, color=GAP, label='gap the network predicts')
    a.plot(t, T, color=BLK, lw=3.5, label='true outer-wall temperature')
    a.plot(t, r, color=REF, lw=3, label='reference R')
    a.set_xlabel('Time (hours)'); a.set_ylabel('Temperature (°C)'); a.set_xticks([0, 1, 2, 3, 4])
    a.set_title(nm, fontsize=18, pad=14); a.legend(frameon=False, fontsize=13, loc='upper center', bbox_to_anchor=(.5, -.2), ncol=2)
    if v == 'steel': a.text(2.9, 150, 'The gap is under 0.1 °C here,\ntoo small to see.', fontsize=13, color='#444', ha='center')
    fig.tight_layout(); fig.savefig('%s/variant_%s.png' % (OUT, v), dpi=130); plt.close()

by = {}
for f in glob.glob(NORM + '/*.json'): r = json.load(open(f)); by.setdefault(r['variant'], []).append(r)
lab = {k: V[k][0] for k in V}; lab['diff_in_cel'] = 'T − T_in, loss measured in °C'
for j, wall, fn in [(1, 'outer wall', 'results_outer_wall'), (0, 'inner wall', 'results_inner_wall'), (2, 'concrete average', 'results_average')]:
    ks = sorted(by, key=lambda k: np.mean([r['test'][j] for r in by[k]]), reverse=True)
    m = [np.mean([r['test'][j] for r in by[k]]) for k in ks]; sd = [np.std([r['test'][j] for r in by[k]], ddof=1) for k in ks]
    fig, a = plt.subplots(figsize=(10.5, 5.6)); y = np.arange(len(ks))
    a.barh(y, m, color=[GN if k == 'steel' else BL for k in ks], height=.62)
    a.errorbar(m, y, xerr=sd, fmt='none', ecolor='k', capsize=4, lw=1.5)
    for i, (v, s_) in enumerate(zip(m, sd)): a.text(v + s_ + max(m) * .02, i, '%.3g °C' % v, va='center', fontsize=14)
    a.set_yticks(y); a.set_yticklabels([lab[k] for k in ks], fontsize=14); a.set_xlim(0, max(m) * 1.28)
    a.set_xlabel('Test error (°C), lower is better'); a.set_title('Test error, %s' % wall, fontsize=18, pad=12)
    fig.tight_layout(); fig.savefig('%s/%s.png' % (OUT, fn), dpi=130); plt.close()
json.dump(info, open(OUT + '/scale_values.json', 'w'), indent=1)
print('ok', {v: round(x, 3) for v, x in info.items()})
