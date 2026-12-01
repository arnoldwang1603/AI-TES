"""Copy the 2026-11-30 temperature download into AI-TES/data_2026-11-30 (run once, on the PC).

Source: calit2-thermal-wiki/Model development database/Temperature model_ most-recent-data (auto-updated),
downloaded 2026-11-30 21:52 (Drive times: training files 2026-11-30, test files 2026-11-25). Same
layout and the same single rename as data_2026-11-15: ` Discharge 14- Erick WKCp.csv` (leading space on
the Drive) is stored as `Discharge 14- Erick WKCp.csv`, so file keys stay those of the splits. Writes
MANIFEST_md5.csv (md5 after CRLF -> LF, see newdata_rerun/make_split.content_md5) and prints the files
that differ from data_2026-11-15. The source folder is only read.

Usage (from src/models/GRU):  python round12_unified/snapshot_data.py "<source folder>"
"""
import csv
import hashlib
import os
import shutil
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
OUT = os.path.join(REPO, "data_2026-11-30")
PREV = os.path.join(REPO, "data_2026-11-15")
SUBDIRS = ("Latest Database (Use this for training)", "Test_70_cases")
RENAME = {" Discharge 14- Erick WKCp.csv": "Discharge 14- Erick WKCp.csv"}


def content_md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read().replace(b"\r\n", b"\n")).hexdigest()


def read_manifest(root):
    with open(os.path.join(root, "MANIFEST_md5.csv"), encoding="utf-8", newline="") as f:
        return dict((r["path"], r["md5"]) for r in csv.DictReader(f))


def main(src):
    src = os.path.abspath(src)
    if os.path.exists(OUT):
        raise SystemExit("%s already exists; move it away first" % OUT)
    rows = []
    for sub in SUBDIRS:
        for dp, _, fs in os.walk(os.path.join(src, sub)):
            for name in sorted(fs):
                if not name.lower().endswith(".csv"):
                    continue
                source = os.path.join(dp, name)
                rel_src = os.path.relpath(source, src).replace(os.sep, "/")
                parts = rel_src.split("/")
                parts[-1] = RENAME.get(parts[-1], parts[-1])
                dest = os.path.join(OUT, *parts)
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                shutil.copy2(source, dest)
                rows.append(("/".join(parts), content_md5(dest), rel_src))
    rows.sort()
    n_train = sum(1 for r in rows if r[0].startswith(SUBDIRS[0]))
    n_test = sum(1 for r in rows if r[0].startswith(SUBDIRS[1]))
    if (n_train, n_test) != (312, 70):
        raise SystemExit("expected 312 training and 70 test files, copied %d and %d" % (n_train, n_test))
    with open(os.path.join(OUT, "MANIFEST_md5.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["path", "md5", "source_path"])
        w.writerows(rows)
    prev = read_manifest(PREV)
    now = dict((r[0], r[1]) for r in rows)
    changed = sorted(k for k in now if k in prev and prev[k] != now[k])
    added = sorted(k for k in now if k not in prev)
    removed = sorted(k for k in prev if k not in now)
    print("copied %d training + %d test files to %s" % (n_train, n_test, OUT))
    print("vs data_2026-11-15: %d identical, %d changed, %d added, %d removed"
          % (len(now) - len(changed) - len(added), len(changed), len(added), len(removed)))
    for k in changed:
        print("  changed  " + k)
    for k in added:
        print("  added    " + k)
    for k in removed:
        print("  removed  " + k)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
