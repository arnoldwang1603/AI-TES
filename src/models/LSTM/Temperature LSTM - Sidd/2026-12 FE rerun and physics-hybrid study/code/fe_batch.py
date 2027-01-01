"""Build FE decks for database cases from an existing deck, adding a whole-mesh temperature dump every 60 s.

    python fe_batch.py base_run.inp out_root name=case.csv [name=case.csv ...]
Writes out_root/name/run.inp.  Extra outputs of each run: radial.csv (as make_deck.py), nodes.csv (x, y, z, is_concrete
for node numbers 1..N) and snaps.csv (N temperatures per snapshot, at t = 60, 120, ... 14400 s).
"""
import sys, os, make_deck

DUMP = """allsel
*get,nmx,node,0,num,max
*dim,cx,array,nmx
*dim,cy,array,nmx
*dim,cz,array,nmx
*dim,cm,array,nmx
*dim,tn,array,nmx
*vget,cx(1),node,1,loc,x
*vget,cy(1),node,1,loc,y
*vget,cz(1),node,1,loc,z
esel,s,mat,,2
nsle
*vget,cm(1),node,1,nsel
allsel
*cfopen,nodes,csv
*vwrite,cx(1),cy(1),cz(1),cm(1)
(F14.3,',',F14.3,',',F14.3,',',F4.0)
*cfclos
*cfopen,snaps,csv
*do,k,6,1440,6
  set,,,,,k*10
  *vget,tn(1),node,1,temp
  *vwrite,tn(1)
(F14.7)
*enddo
*cfclos
finish
/exit,nosave
"""

make_deck.POST = make_deck.POST.replace('allsel\nfinish\n/exit,nosave\n', DUMP)
assert 'snaps' in make_deck.POST

if __name__ == '__main__':
    base = open(sys.argv[1], errors='ignore').read().split('\n! ---- appended:')[0] + '\n'
    tmp = sys.argv[1] + '.stripped'; open(tmp, 'w').write(base)
    for a in sys.argv[3:]:
        name, csv = a.split('=', 1)
        make_deck.build(tmp, csv, os.path.join(sys.argv[2], name))
