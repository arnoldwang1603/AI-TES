"""Turn the FE team's Ansys deck (ds.dat from ANSYS10inchFile_12_17_25_Final_4_15_26.wbpz) into a run for one database case.

Changed: the prescribed-temperature table (replaced by the case's 1441-point input temperature), the uniform initial temperature,
and thopt,quasi -> thopt,full.  Appended at the end: commands that write the nodal temperatures along one radial line to radial.csv
(columns: time s, radius um, temperature C) for every 10 s step.

    python make_deck.py ds.dat case.csv out_dir
"""
import re, sys, os
import pandas as pd

POST = """
! ---- appended: export temperatures along the radial line y=0, z=0 ----
/post1
nsel,s,loc,y,-1,1
nsel,r,loc,z,-1,1
*get,cnt,node,0,count
*dim,nid,array,cnt
*dim,nrad,array,cnt
n=0
*do,i,1,cnt
  n=ndnext(n)
  nid(i)=n
  nrad(i)=nx(n)
*enddo
*cfopen,radial,csv
*do,k,1,1440
  set,,,,,k*10
  *do,i,1,cnt
    *get,tv,node,nid(i),temp
    tt=k*10
    rr=nrad(i)
    nn=nid(i)
    *vwrite,tt,rr,nn,tv
(F8.0,',',F12.2,',',F8.0,',',F14.7)
  *enddo
*enddo
*cfclos
allsel
finish
/exit,nosave
"""


def build(deck, csv, out_dir):
    d = pd.read_csv(csv)
    tin = d['Input Temperature (C)'].values
    T0 = float(d['T_outer (C)'].iloc[0])
    assert len(tin) == 1441
    s = open(deck, encoding='utf-8', errors='ignore').read()
    name = re.search(r'\*DIM,(_loadvari\d+),TABLE,(\d+),1,1,TIME', s)
    var = name.group(1)
    start = name.start()
    # the table block runs from *DIM to the last "<var>(i,1,1) = value" line
    last = list(re.finditer(r'^%s\(\d+,1,1\) = .*$' % var, s, re.M))[-1].end()
    lines = ['*DIM,%s,TABLE,1441,1,1,TIME, , ,0' % var]
    for i in range(0, 1441, 10):
        lines.append('*TAXIS,%s(%d),1,%s' % (var, i + 1, ','.join('%.1f' % (j * 10) for j in range(i, min(i + 10, 1441)))))
    lines += ['%s(%d,1,1) = %.10g' % (var, i + 1, v) for i, v in enumerate(tin)]
    s = s[:start] + '\n'.join(lines) + s[last:]
    s, n = re.subn(r'^tunif,.*$', 'tunif,%.10g' % T0, s, flags=re.M)
    assert n == 1
    # exact property updating: the team's deck has thopt,quasi,0.05, which lags k(T), cp(T) until they change by 5 % (see FE_solver_note.md)
    s = re.sub(r'^thopt,quasi,.*$', 'thopt,full', s, flags=re.M)
    assert re.search(r'^thopt,full', s, re.M)
    os.makedirs(out_dir, exist_ok=True)
    open(os.path.join(out_dir, 'run.inp'), 'w').write(s + POST)
    print(out_dir, var, 'T0', T0, 'tin range', tin.min(), tin.max())


if __name__ == '__main__':
    build(sys.argv[1], sys.argv[2], sys.argv[3])
