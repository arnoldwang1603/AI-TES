"""Regenerate the temperature-input database with Ansys using exact property updating (thopt,full).

    python regen.py decks BASE_run.inp OUT_DIR      one deck per case of fv.splits(), same split membership
    python regen.py assemble FE_RESULTS OUT_DIR     FE outputs -> CSVs with the database's columns, in train/ val/ test/
Each FE output has 1440 rows: time, T_outer, T_inner, T_avg (nodal mean over the concrete, as in the database).
"""
import os, sys, re
import numpy as np, pandas as pd
import fv, make_deck

make_deck.POST = """
! ---- appended: export the database's three temperatures for every 10 s step ----
/post1
allsel
*get,nmx,node,0,num,max
*dim,cm,array,nmx
*dim,tn,array,nmx
esel,s,mat,,2
nsle
*vget,cm(1),node,1,nsel
nsel,r,loc,y,-1,1
nsel,r,loc,z,-1,1
nsel,r,loc,x,25399,25401
*get,nin,node,0,num,min
nsle
nsel,r,loc,y,-1,1
nsel,r,loc,z,-1,1
nsel,r,loc,x,126999,127001
*get,nout,node,0,num,min
allsel
*cfopen,fe,csv
*do,k,1,1440
  set,,,,,k*10
  *get,ti,node,nin,temp
  *get,to,node,nout,temp
  *vget,tn(1),node,1,temp
  *vmask,cm(1)
  *vscfun,ta,mean,tn(1)
  tt=k*10
  *vwrite,tt,to,ti,ta
(F8.0,',',F14.7,',',F14.7,',',F14.7)
*enddo
*cfclos
finish
/exit,nosave
"""


def cases():
    for split, d in zip(('train', 'val', 'test'), fv.splits()):
        for i, p in enumerate(d['paths']):
            yield f'{split}_{i:03d}', split, p


if __name__ == '__main__':
    mode, src, out = sys.argv[1], sys.argv[2], sys.argv[3]
    if mode == 'decks':
        base = open(src, errors='ignore').read().split('\n! ---- appended:')[0] + '\n'
        os.makedirs(out, exist_ok=True)
        tmp = os.path.join(out, '_base.tmp'); open(tmp, 'w').write(base)
        rows = []
        for name, split, p in cases():
            make_deck.build(tmp, p, os.path.join(out, name))
            rows.append((name, split, os.path.abspath(p)))
        os.remove(tmp)
        pd.DataFrame(rows, columns=['name', 'split', 'source']).to_csv(os.path.join(out, 'manifest.csv'), index=False)
    else:
        man = pd.read_csv(os.path.join(src, 'manifest.csv'))
        for r in man.itertuples():
            f = os.path.join(src, r.name + '.csv')
            if not os.path.exists(f):
                continue
            a = np.loadtxt(f, delimiter=','); d = pd.read_csv(r.source)
            assert a.shape == (1440, 4) and np.allclose(a[:, 0], d['Time (s)'].values[1:])
            d.loc[1:, ['T_outer (C)', 'T_inner (C)', 'T_avg (C)']] = a[:, 1:]
            os.makedirs(os.path.join(out, r.split), exist_ok=True)
            d.to_csv(os.path.join(out, r.split, f'{r.name}__{os.path.basename(r.source)}'), index=False)
