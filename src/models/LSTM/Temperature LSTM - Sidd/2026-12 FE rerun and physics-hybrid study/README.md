# FE rerun and physics-hybrid study (Dec 2026)

Author: Sidd. Concrete TES pipe, temperature-input cases (245 train / 64 val / 70 test).

## 1. FE solver setting (see FE_solver_note.md)
The team's transient thermal deck contains `thopt,quasi,5.e-002`. Thermal matrices are then updated only after a ~5% property
change, so k(T) and cp(T) of the concrete lag. Outer-wall error vs exact (`thopt,full`) FE: database 0.27-0.92 C, our 1-D model 0.006-0.027 C.
We reran all 379 temperature-input cases with `thopt,full` (Ansys 2025 R2, `code/make_deck.py`, `code/regen.py`). Nothing was run with quasi.
Open: cause of 0.13-0.80 C differences between our quasi rerun and the database on hotter cases is unknown. Convection database not checked/rerun.

## 2. Data (`data/`)
Corrected targets in the original database CSV format, split train/val/test, plus `manifest.csv`. T_avg = plain mean over FE concrete nodes.
Based on "Latest Database (11:30:26)" inputs (11/30 update corrected inner-wall input temperatures in 18 files).

## 3. Results (`results/`, 3 seeds each; test MAE in C, outer wall / cross-section average)
| Physics level | physics alone | physics + LSTM |
|---|---|---|
| full 1-D (steel + concrete, nothing fitted) | 0.018 / 0.029 | 0.001 / 0.001 |
| concrete only, fine | 0.32 / 0.43 | 0.012 / 0.008 |
| concrete only, 3 cells | 3.65 / 3.10 | 0.30 / 0.22 |
| single lumped node | 8.43 / 5.92 | 0.42 / 0.34 |
| no physics (LSTM only, N=245) | - | 6.60 / 4.54 (median case 0.70 / 0.51) |

3 cells + LSTM with 30 training cases: 0.72 / 0.51. Train <400 C, test >=400 C: 3 cells + LSTM 1.65 / 1.19 vs LSTM only 9.18 / 6.91.
Conclusions: the full 1-D solver already suffices for this geometry (hybrid adds nothing useful); standalone LSTM is a feasibility
result with a heavy tail; the hybrid only helps when the physics is crude. No speed-up measured. Test set was inspected repeatedly.
Summaries: `results/logs_full/summary.txt`, per-run JSON in `results/use_runs_full/`.

## 4. Code (`code/`)
- `usecase.py` physics-level study (env: USE_OUT, USE_CACHE, USE_AVG=nodes); `retarget.py` swaps in the new targets; `run_usecase_full.sh` runs all 60.
- `make_deck.py`, `fe_batch.py`, `regen.py`, `run_fe.sh`, `run_regen.sh` FE deck building/rerun (needs Ansys + license; not included).
- `fv.py`, `steel1d.py`, `fvsolve*.c` 1-D solvers (compile the C files into `.dylib`/`.so` yourself; binaries not committed).
- `norm_exp.py`, `run_norm_tonight.sh`, `summarize_norm.py` normalization comparison: written, **not yet run**.
- `config.py`, `dataset.py` copied from PhysTFv4; paths inside the scripts may need adjusting.
