import json, numpy as np, collections
G = collections.defaultdict(list)
for l in open('runs/results.jsonl'):
    r = json.loads(l); G[r['name'].rsplit('_', 1)[0]].append(r)
for k, v in G.items():
    a = np.array([r['val'] for r in v]); j = [r['val_J'] for r in v]
    print(f"{k:12s} n={len(v)} val Ti {a[:,0].mean():.4f} To {a[:,1].mean():.4f} Ta {a[:,2].mean():.4f} | J {np.mean(j):.4f} +-{np.std(j):.4f} | best_ep {[r['best_epoch'] for r in v]} min {np.mean([r['minutes'] for r in v]):.1f}")
