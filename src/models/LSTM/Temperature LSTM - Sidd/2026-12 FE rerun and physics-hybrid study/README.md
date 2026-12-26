# FE rerun and physics-hybrid LSTM study (Dec 2026)

Author: Sidd (UCI). Concrete thermal-energy-storage pipe, temperature-input cases. This folder holds everything behind the
December 2026 results: the FE solver-setting finding, the regenerated FE dataset, the physics + LSTM study, all code, all figures.
It does **not** change anything else in this section (the older fitted LSTM and its `best_model.pt` are untouched and were
trained on the old, quasi-solver data).

**Contents**
1. [Summary](#1-summary) 2. [The FE solver setting](#2-the-fe-solver-setting) 3. [The corrected dataset](#3-the-corrected-dataset)
4. [The study: how it works](#4-the-study-how-it-works) 5. [Results](#5-results) 6. [Conclusions](#6-conclusions)
7. [Limitations and open items](#7-limitations-and-open-items) 8. [Reproducing](#8-reproducing) 9. [File guide](#9-file-guide) 10. [Next steps](#10-next-steps)

---

## 1. Summary

- The FE team's transient thermal deck uses `thopt,quasi,5.e-002` (approximate property updating). Compared with exact updating (`thopt,full`), the database outer-wall temperature is off by 0.27-0.92 C on the cases checked. An independent 1-D model built from the deck's geometry and materials agrees with exact FE to 0.006-0.027 C. We do not know whether the setting was intentional.
- We reran all 379 temperature-input cases (245 train / 64 val / 70 test) with `thopt,full`. All completed. Everything below uses that data.
- With known physics underneath, the LSTM reaches about 0.001 C error, **but the full 1-D solver alone is already 0.018 C (outer wall) and 0.029 C (average).** On this cylinder the solver suffices, so the hybrid adds little.
- An LSTM with no physics (245 training cases) gives 6.60 / 4.54 C mean error (outer wall / cross-section average) on 70 unseen cases. The median case is 0.70 / 0.51 C, so a minority of cases are far worse. Not tuned.
- With deliberately crude physics (3 concrete cells) + LSTM the error is 0.30 / 0.22 C, needs far less data (30 cases: 0.72 / 0.51 C), and extrapolates better (train below 400 C, test at/above 400 C: 1.65 / 1.19 vs 9.18 / 6.91 C for LSTM only).
- No run-time comparison has been done yet. No speed-up is claimed.

## 2. The FE solver setting

The deck (`ANSYS10inchFile_12_17_25_Final_4_15_26.wbpz`, `ds.dat`) contains `thopt,quasi,5.e-002`. In quasi mode Ansys rebuilds the thermal
matrices only when a material property has changed by about 5%, so the concrete's temperature-dependent k(T) and cp(T) lag the true values.
`thopt,full` updates exactly. We cannot tell from the deck whether a person chose it or the software wrote it; the setting should be under
Analysis Settings > Nonlinear Controls > Nonlinear Formulation in Mechanical (not verified).

How it was found: the 1-D model (`code/steel1d.py`, nothing fitted: geometry and properties read from the deck) matched exact FE to a few
hundredths of a degree but matched the database only to 0.3-0.9 C. With constant properties the 1-D model and FE agree to 0.006 C, so the gap comes from property updating.

![FE solver setting](figures/fig1_fe_solver_setting.png)

Outer-wall mean absolute difference vs exact FE, C (Ansys 2025 R2, our reruns):

| Case | 1-D model | Database (quasi) |
|---|---|---|
| Case 4, 2nd Run Case new 10 (145-195 C input) | 0.006 | 0.269 |
| Test case 12 (155-350 C input) | 0.018 | 0.922 |
| Case 10, Case 25 (starts at 487 C) | 0.027 | 0.599 |

- Cost: full updating is about 160 s per case vs about 110 s for quasi (2 cores). A case is 14,400 s of simulated time, dt = 10 s.
- Open: our rerun of their deck *with* quasi matches the database exactly on the low-temperature case but differs by 0.13-0.80 C on hotter ones. The cause is unknown (Ansys version or other settings may differ).
- Not checked: the convection database.
- Decision: do not use quasi. `code/make_deck.py` rewrites the line to `thopt,full` (with an assert) when building decks.
- Question for the FE team: was `thopt,quasi` intentional, and which Ansys version and solver settings produced the database? Full note: `FE_solver_note.md`.

## 3. The corrected dataset

`data/{train,val,test}/` hold 245 / 64 / 70 CSVs in the original database format, regenerated with `thopt,full`:

| Column | Meaning |
|---|---|
| Time (s) | 0 to 14,400 in 10 s steps (1,441 rows) |
| T_outer (C) | concrete outer-wall temperature (r = 127 mm) |
| T_inner (C) | inner-side temperature, as defined in the original database |
| T_avg (C) | plain mean over the FE mesh's concrete nodes (checked against the database to 0.002 C) |
| Input Temperature (C) | temperature prescribed on the steel inner face |

- `data/manifest.csv` maps each file to its split and its source file in the database.
- Inputs come from "Latest Database (11:30:26)". That update corrected inner-wall input temperatures in 18 files (up to 2.9 C); the new values match FE to 0.003-0.005 C.
- FE model: quarter-cylinder, 25.4 mm slice. Steel wall r = 19.05-25.4 mm (rho 7850, cp 434, k 60.5); concrete r = 25.4-127 mm (rho 2400, cp(T), k(T) tables); bonded; all other faces adiabatic; uniform initial temperature. 10,983 nodes. Temperature varies almost only with radius, so the problem is effectively 1-D.
- The raw per-case FE outputs and the Ansys decks are not included (size, and the deck is the FE team's file).

## 4. The study: how it works

Question: does an ML model earn its place next to a cheap physics model? Nothing in any physics model is fitted to FE data.

**Physics levels** (`code/usecase.py`, `code/fv.py`, `code/steel1d.py`):

| Level | What the physics model is |
|---|---|
| none | no physics; the network predicts T - T_in |
| lumped | one concrete node, no steel, constant properties, 60 s step |
| rough | 3 concrete cells, no steel, constant properties, 60 s step |
| nosteel | fine 1-D concrete, real property tables, inner wall = input temperature |
| full | steel wall + concrete, real property tables (the FE geometry) |

**Network.** The LSTM predicts a *correction*: T_hat = R + S * y_hat, where R is the physics prediction at inner wall / outer wall / average and S is a scale from the training residuals. Inputs: input temperature, its step change, initial temperature, and (for physics levels) the physics-minus-input features. 64 hidden units (about 34k weights). Loss: L1 weighted 1 : 4 : 3 on inner : outer : average. AdamW (lr 3e-3, wd 1e-4), cosine schedule, batch 16, **2,880 optimizer steps at every training size**, gradient clipping 1.0. The model is picked by validation error; "no val selection" numbers (final-epoch model) are in `results_table.csv` and are essentially identical.

**Experiments.**
- `temp`: train on N = 15 / 30 / 60 / 120 / 245 cases (random subsets), test on the 70 test cases.
- `extrap`: train and validate only on cases whose peak input is below 400 C (118 train cases), test on the 37 test cases with peak >= 400 C.
- 3 random seeds per setting, 60 runs total. Numbers below are means over seeds; "median case" is the median over test cases of the per-case error.

## 5. Results

Test error = mean absolute error over the 1,440 time steps, in C. Full numbers: [`results/results_table.csv`](results/results_table.csv), raw text `results/logs_full/summary.txt`, per-run JSON `results/use_runs_full/`.

### 5.1 Physics level (245 training cases, 70 test cases)

![Physics levels](figures/fig2_physics_levels.png)

| Physics level | Physics alone (outer / avg) | Physics + LSTM mean (outer / avg) | Median case (outer / avg) |
|---|---|---|---|
| No physics (LSTM only) | - | 6.600 / 4.544 | 0.695 / 0.514 |
| Single node | 8.428 / 5.919 | 0.416 / 0.335 | 0.123 / 0.085 |
| 3 cells | 3.648 / 3.096 | 0.302 / 0.222 | 0.119 / 0.080 |
| Concrete only, fine | 0.315 / 0.427 | 0.012 / 0.008 | 0.006 / 0.004 |
| Full 1-D (steel + concrete) | 0.018 / 0.029 | 0.001 / 0.001 | 0.000 / 0.000 |

Inner wall (mean, C): LSTM only 0.055; 3 cells + LSTM 0.102; full 1-D alone 0.009, + LSTM 0.002. At the inner wall the LSTM-only model is better than the crude-physics hybrid, since the inner wall is nearly the input temperature.
Values are logged to 0.001 C, so "0.001" means at most about 0.001.

### 5.2 How much training data

![Training data needed](figures/fig3_training_data_needed.png)

| Training cases | LSTM only (outer / avg) | 3 cells + LSTM (outer / avg) | Full 1-D + LSTM (outer / avg) |
|---|---|---|---|
| 15 | 17.52 / 13.17 | 1.389 / 0.956 | 0.003 / 0.002 |
| 30 | 8.92 / 6.52 | 0.720 / 0.511 | 0.002 / 0.002 |
| 60 | 5.86 / 4.35 | 0.507 / 0.351 | 0.002 / 0.001 |
| 120 | 5.97 / 4.31 | 0.363 / 0.253 | 0.002 / 0.001 |
| 245 | 6.60 / 4.54 | 0.302 / 0.222 | 0.001 / 0.001 |

3 cells + LSTM with 30 cases beats LSTM only with 245 on the mean. At 15 cases the median case of 3 cells + LSTM (0.72 outer) is about the same as LSTM only at 245 (0.70), so the advantage is smaller there.

### 5.3 Extrapolation to hotter inputs

![Extrapolation](figures/fig4_extrapolation.png)

| | Physics alone (outer / avg) | Physics + LSTM (outer / avg) |
|---|---|---|
| LSTM only | - | 9.175 / 6.911 |
| 3 cells | 5.210 / 4.492 | 1.651 / 1.193 |
| Full 1-D | 0.020 / 0.033 | 0.003 / 0.003 |

## 6. Conclusions

1. **The FE database has a solver artifact.** Its quasi updating costs 0.3-0.9 C at the outer wall; an exact rerun fixes it.
2. **For this cylinder, a correct 1-D solver is enough.** It is within 0.03 C of exact FE. Adding an LSTM brings it to about 0.001 C, which is not a meaningful gain, so this geometry cannot demonstrate the value of solver + ML.
3. **Standalone ML is feasible but not yet accurate enough to replace the solver.** Typical cases are within about 0.7 C; the mean is 6.6 C because of a tail of poor cases.
4. **Physics helps ML when physics is crude.** It cuts the data needed by about 8x (30 vs 245 cases for a better mean) and extrapolates better. That benefit disappears when the physics is already accurate.

## 7. Limitations and open items

- The standalone LSTM (no physics) was not tuned; a better network or normalization may close part of the gap. The normalization comparison (`code/norm_exp.py`, `run_norm_tonight.sh`, `summarize_norm.py`) is written but **has not been run**.
- The test set was examined repeatedly during development. Confirm on fresh cases before publishing.
- Only one geometry and one material set. Nothing here says how the models behave on new geometries.
- No timing study. Speed claims need a comparison against a light-mesh FE run (error vs run time).
- Convection database not regenerated or checked for the quasi setting; the convection group in `usecase.py` was not rerun.
- Cause of the 0.13-0.80 C mismatch between our quasi rerun and the database on hotter cases is unknown.
- Seeds: 3 per setting; spread between seeds is in the per-run JSON but not plotted.

## 8. Reproducing

Needs Python 3 with numpy, pandas, scipy, torch, matplotlib, and a C compiler. Ansys 2025 R2 (v252) and a license are only needed to regenerate FE data (`regen.py`, `run_fe.sh`, `run_regen.sh`); the regenerated data is already in `data/`.

```bash
# 1-D solvers: compile the C sources next to fv.py (binaries are not committed)
cc -O3 -shared -fPIC -o fvsolve.so fvsolve.c
cc -O3 -shared -fPIC -o fvsolve_tab.so fvsolve_tab.c      # fv.py loads fvsolve.dylib: change the name for .so
# study (paths inside the scripts are relative to the original working folder and may need adjusting)
python usecase.py prep
bash run_usecase_full.sh          # 60 runs, 16 in parallel
python usecase.py summary
# figures
python make_figures.py ../figures
```
The scripts were run from `PhysTFv4/v2` in the author's project folder and expect that layout. They have not been re-run from this repo copy.

## 9. File guide

| Path | What it is |
|---|---|
| `FE_solver_note.md` | one-page note for the FE team on the quasi setting |
| `figures/` | fig1 FE solver setting, fig2 physics levels, fig3 training data, fig4 extrapolation |
| `data/train, val, test` | regenerated FE database (245 / 64 / 70 CSVs); `manifest.csv` = split and source map |
| `results/results_table.csv` | all 20 settings, mean over 3 seeds (alone / hybrid / median / no-validation-selection) |
| `results/logs_full/summary.txt` | the study's own summary printout |
| `results/use_runs_full/*.json` | one file per run (60): val/test errors, median-case, final-epoch model, epochs, minutes |
| `code/usecase.py` | the physics-level study (train, evaluate, summary) |
| `code/retarget.py` | swaps the regenerated FE targets into the cached study data |
| `code/fv.py`, `fvsolve*.c` | 1-D finite-volume solvers (lumped / rough / nosteel) |
| `code/steel1d.py` | steel + concrete 1-D model of the FE deck (full level) |
| `code/make_deck.py`, `fe_batch.py`, `regen.py` | build Ansys decks (forces `thopt,full`), batch-run, assemble the database |
| `code/run_fe.sh`, `run_regen.sh`, `run_usecase_full.sh` | run scripts (server) |
| `code/fe_compare.py`, `fe_full_check.py` | FE vs database vs 1-D comparisons behind section 2 |
| `code/norm_exp.py`, `run_norm_tonight.sh`, `summarize_norm.py` | normalization experiments (written, not yet run); `usecase.py` reuses its network |
| `code/make_figures.py` | rebuilds all figures and `results_table.csv` |
| `code/config.py`, `dataset.py` | copied from PhysTFv4; used by `fv.py` |

## 10. Next steps

1. Ask the FE team about `thopt,quasi` and the Ansys version; check the convection database.
2. Tune the standalone LSTM and run the normalization comparison on the corrected data.
3. A geometry where 1-D fails (2-D finned pipe, varying fin count, length, thickness), with a baseline of a very light-mesh FE run (error vs run time) and a reduced-order model.
4. Design the model and dataset for varying geometry (full-field outputs, sampling of geometry and inputs, held-out geometries for testing).
5. Time the methods before claiming any speed-up.
