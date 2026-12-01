# Temperature database, 2026-11-30 download

Copy of the data group's Drive folder `Model development database/Temperature model_ most-recent-data (auto-updated)` as downloaded on 2026-11-30 21:52 (Drive file times: the 312 training files 2026-11-30, the 70 test files 2026-11-25). Made with `src/models/GRU/round12_unified/snapshot_data.py`. Same flat layout as `../data_2026-11-15/`: `Latest Database (Use this for training)/` (312 files) and `Test_70_cases/` (70 files). `MANIFEST_md5.csv` lists every file with its md5 (after CRLF -> LF) and its path in the download.

One change from the download, the same as in `../data_2026-11-15/`: `Case 8 (linear discharging)/ Discharge 14- Erick WKCp.csv` (leading space in the Drive name) is stored as `Discharge 14- Erick WKCp.csv`.

Compared with `../data_2026-11-15/` (349 files identical, 33 changed, none added or removed):

- Training, 18 changed, all in T_inner only (Time, Input, T_outer, T_avg unchanged):
  - the 16 Case 10 files that had T_inner from the HX face (Case 9-22, 24, 25) now have the concrete inner surface, like every other file. The T_inner mask of `newdata_1115_s42.json` is no longer needed.
  - the two `2nd Run` files, fixed the same way; they are now exact copies of `Case 1/Case new 18 (1 second step)` and `Case 4/Case new 10` and stay dropped.
- Test, 15 changed: tests 14, 26 and 29 were re-exported as native 10 s output (inlet corrected by up to 1.07 / 5.38 / 59.21 C); 12 others were only re-saved (differences below 1e-7).
- Still in this version: 30 test files are linear interpolations of coarse (about 2 min) output; Arnold asked the data group on 2026-11-30 to rerun the test cases with a 10 s time step, so `Test_70_cases/` will be replaced by a newer snapshot. Duplicates (`Case new 19` ~ `Case new 7`, `Discharge 13` = `Discharge 11`, the two `2nd Run` files) are dropped by the split.
- T_avg is a line average in every file (377 line, 5 borderline, 0 inner-weighted).

Audit: calit2-thermal-wiki `outputs/data-audit-2026-11-30/report_zh.md`.
