# FE rerun and physics-hybrid LSTM study (Dec 2026)

Author: Sidd (UCI). Concrete thermal-energy-storage (TES) pipe, temperature-input cases. This folder holds everything behind the December 2026 results:
the FE solver-setting finding, the regenerated FE dataset, the physics + LSTM study (5 seeds), a tuned LSTM baseline, the normalization comparison,
per-test-case graphs, timing, and all code. It does **not** change anything else in this section (the older fitted LSTM and `best_model.pt` are untouched and were trained on the old data).

## Start here (plain-language version)

**The question.** Can a machine-learning model (an LSTM) replace a slow finite-element (FE) simulation of heat moving through a steel pipe wall into concrete? The model is given the water temperature over 4 hours and must predict the concrete temperature. We also tested whether a *hybrid* helps: a very simple physics calculation does the rough work and the LSTM only learns the correction.

**The short answer.**
1. *The FE database had a solver-setting issue* (about 1 °C off at the concrete outer wall). We reran all 379 cases with the exact setting. Everything here uses the corrected data.
2. *For this simple pipe, a plain 1-D physics solver is already almost perfect* (0.02 °C error, 0.18 s per case, against about 160 s for exact Ansys). A hybrid adds nothing useful here, so this system cannot show the value of "solver + ML".
3. *The LSTM alone can estimate typical cases* (about 0.4 to 0.7 °C error for a typical case), but it is unreliable: its average error is 5 to 6 °C, driven by four test cases with jagged input temperatures where it is off by about 88 °C.
4. *Even very crude physics under the LSTM fixes most of that* (average error about 0.3 °C, robust to the jagged inputs, needs much less training data, extrapolates better). That benefit disappears once the physics is already accurate.
5. *Next:* a geometry where simple physics fails (for example a finned pipe), and a fair comparison with a coarse-mesh FE run.

**Terms used below.**

| Term | Meaning |
|---|---|
| Inner wall, outer wall, average | Three outputs of the database: the inner-side temperature (as the original database defines it; it stays close to the input temperature), the concrete outer-wall temperature, and the concrete average |
| Error / test error | Mean absolute difference between prediction and the FE simulation over the 4-hour run, in °C, averaged over test cases. Lower is better |
| Test cases | 70 FE simulations the model never saw during training |
| LSTM only | The neural network with no physics help |
| 3 cells, lumped, full 1-D | Physics solvers of increasing accuracy: 3 concrete slices, one concrete blob, and a full steel + concrete model |
| Physics + LSTM | The LSTM learns a correction to the physics output |
| Seeds, ± | Each setting was trained 5 times with different random starts; ± is the spread between those runs |
| Median case | The typical test case (half do better, half worse); the mean is pulled up by a few very bad cases |
| Log scale | On charts marked "log scale" each gridline is 10 times the one below it, so a short bar can be 1000 times better than a tall one. Numbers are printed on the bars |

---

**Contents:** [1 Summary](#1-summary) · [2 FE solver setting](#2-the-fe-solver-setting) · [3 Dataset](#3-the-corrected-dataset) · [4 Study design](#4-study-design) ·
[5 Results](#5-results) · [6 Conclusions](#6-conclusions) · [7 Limitations](#7-limitations-and-open-items) · [8 Reproducing](#8-reproducing) · [9 File guide](#9-file-guide) · [10 Next steps](#10-next-steps)

**Per-test-case graphs for all 70 test cases: [`cases/README.md`](cases/README.md).**

---

## 1. Summary

- **Data problem.** The FE deck uses `thopt,quasi,5.e-002` (approximate property updating). Against exact updating (`thopt,full`) the database outer-wall temperature is off by 0.27–0.92 °C on the cases checked; an independent 1-D model agrees with exact FE to 0.006–0.027 °C. Whether the setting was intentional is unknown. All 379 temperature-input cases were rerun with exact updating; everything below uses that data.
- **A correct 1-D solver is enough for this cylinder.** Full 1-D alone: 0.018 °C (outer wall) / 0.029 °C (average). Adding an LSTM brings it to about 0.001 °C, which is not a meaningful gain, so this geometry cannot show the value of solver + ML.
- **Standalone LSTM (no physics), 245 training cases, 5 seeds:** 6.16 ± 1.09 °C outer wall / 4.44 ± 0.55 °C average (mean over 70 test cases); median case 0.73 / 0.54 °C. After a hyperparameter sweep (validation-selected): 5.29 ± 1.31 / 3.86 °C, median 0.39 / 0.29 °C. Its mean is dominated by 4 test cases with noisy input temperatures where it fails completely (≈88 °C); on the other 66 cases the mean is 1.19 °C.
- **Crude physics + LSTM** (3 concrete cells): 0.31 / 0.22 °C (tuned: 0.25 / 0.18), including on the noisy-input cases (≈3 °C). It needs far less data (30 cases: 0.76 °C) and extrapolates better (train < 400 °C, test ≥ 400 °C: 1.66 vs 9.42 °C for LSTM only).
- **Speed (single CPU thread):** the 1-D solvers cost 0.18 s per case (full) and the LSTM about 0.002 s per case, against about 160 s per case for exact Ansys (2 cores). No light-mesh FE baseline has been timed yet, so no speed-up claim against a coarse FE mesh is made.

## 2. The FE solver setting

The deck (`ANSYS10inchFile_12_17_25_Final_4_15_26.wbpz`, `ds.dat`) contains `thopt,quasi,5.e-002`. Quasi mode rebuilds the thermal matrices only when a material property has changed by about 5%, so the concrete's k(T) and cp(T) lag the true values; `thopt,full` updates exactly. We cannot tell whether a person chose it or the software wrote it (in Mechanical it should be under Analysis Settings > Nonlinear Controls > Nonlinear Formulation; not verified).

How it was found: the 1-D model (`code/steel1d.py`, nothing fitted: geometry and properties read from the deck) matched exact FE to hundredths of a degree but matched the database only to 0.3–0.9 °C. With constant properties the 1-D model and FE agree to 0.006 °C, so the gap comes from property updating.

![FE solver setting](figures/fig1_fe_solver_setting.png)

**What this shows:** the top plots show that the three curves look identical, but the bottom plots show that the FE team database (red) drifts by up to about 1.8 °C from the exact FE answer, while our simple 1-D solver (blue) stays within 0.03 °C of it.

Outer-wall mean absolute difference vs exact FE, °C (Ansys 2025 R2, our reruns):

| Case | 1-D model | Database (quasi) |
|---|---|---|
| Case 4, 2nd Run Case new 10 (145–195 °C input) | 0.006 | 0.269 |
| Test case 12 (155–350 °C input) | 0.018 | 0.922 |
| Case 10, Case 25 (starts at 487 °C) | 0.027 | 0.599 |

- Cost: exact updating about 160 s per case vs about 110 s for quasi (2 cores); a case is 14,400 s simulated, dt = 10 s.
- Open: our rerun of their deck *with* quasi matches the database exactly on the low-temperature case but differs by 0.13–0.80 °C on hotter ones; cause unknown (Ansys version or other settings).
- Not checked: the convection database.
- Decision: do not use quasi. `code/make_deck.py` rewrites the line to `thopt,full` (with an assert).
- Question for the FE team: was `thopt,quasi` intentional, and which Ansys version and solver settings produced the database? One-page note: `FE_solver_note.md`.

## 3. The corrected dataset

`data/{train,val,test}/`: 245 / 64 / 70 CSVs in the original database format, regenerated with `thopt,full`.

| Column | Meaning |
|---|---|
| Time (s) | 0 to 14,400 in 10 s steps (1,441 rows) |
| T_outer (C) | concrete outer-wall temperature (r = 127 mm) |
| T_inner (C) | inner-side temperature, as defined in the original database |
| T_avg (C) | plain mean over the FE mesh's concrete nodes (matches the database definition to 0.002 °C) |
| Input Temperature (C) | temperature prescribed on the steel inner face |

- `data/manifest.csv` maps each file to its split and source file. Inputs come from "Latest Database (11:30:26)", whose update corrected inner-wall input temperatures in 18 files (up to 2.9 °C).
- FE model: quarter-cylinder, 25.4 mm slice; steel wall r = 19.05–25.4 mm (rho 7850, cp 434, k 60.5); concrete r = 25.4–127 mm (rho 2400, cp(T), k(T) tables); bonded; other faces adiabatic; uniform initial temperature; 10,983 nodes. Temperature varies almost only with radius, so the problem is effectively 1-D.
- Test-set note: 20 of the 70 test files have "Type n" in their names; no train or validation file does. Four of them ("Type 9") have jagged, noisy input temperatures (see 5.5).
- Raw per-case FE outputs and the Ansys decks are not included (size; the deck is the FE team's file).

## 4. Study design

Question: does an ML model earn its place next to a cheap physics model? Nothing in any physics model is fitted to FE data.

| Physics level | What the physics model is |
|---|---|
| none | no physics; the network predicts T − T_in |
| lumped | one concrete node, no steel, constant properties, 60 s step |
| rough | 3 concrete cells, no steel, constant properties, 60 s step |
| nosteel | fine 1-D concrete, real property tables, inner wall = input temperature |
| full | steel wall + concrete, real property tables (the FE geometry) |

**Network** (`code/usecase.py`, `code/norm_exp.py`). The LSTM predicts a correction: T_hat = R + S·y_hat, where R is the physics prediction (inner wall / outer wall / average) and S a scale from the training residuals. Inputs: input temperature, its step change, initial temperature and, for physics levels, the physics-minus-input features. Default settings: 64 hidden units (about 34k weights), L1 loss weighted 1:4:3 (inner:outer:average), AdamW (lr 3e-3, weight decay 1e-4), cosine schedule, batch 16, **2,880 optimizer steps at every training size**, gradient clipping 1.0. The model is selected by validation error; final-epoch ("no val selection") numbers are in `results/results_table.csv` and are essentially identical.

**Experiments** (all on the 70 test cases, **5 seeds** each; ± is the sd over seeds; "median case" is the mean over seeds of the per-seed median over cases):
- *Physics level*: all 5 levels at 245 training cases.
- *Data size*: LSTM only, 3 cells, full 1-D at 15 / 30 / 60 / 120 / 245 random training cases.
- *Extrapolation*: train/validate only on cases with peak input < 400 °C (118 cases), test on the 37 test cases with peak ≥ 400 °C.
- *Tuned baseline*: LSTM-only sweep over hidden size {64, 128, 256} × lr {0.003, 0.001} × steps {2,880, 8,640}, 1 seed, **selected on validation error** (J = 0.2·inner + 0.4·outer + 0.4·average). Two of the 12 settings (hidden 256 at 8,640 steps) were stopped for time and are not in the sweep. Winner: hidden 128, lr 0.003, 8,640 steps. It was then run at all data sizes (5 seeds), and the 3-cell hybrid was rerun with the same settings.
- *Normalization*: nine prediction targets / scalings, 180 epochs, 5 seeds, ranked on validation error; test error reported for all.

## 5. Results

Errors are mean absolute error over the 1,440 time steps, in °C. Tables: [`results/results_table.csv`](results/results_table.csv), [`results/results_tuned_table.csv`](results/results_tuned_table.csv), [`results/normalization_table.csv`](results/normalization_table.csv); per-run JSON in `results/`.

### 5.1 Physics level (default settings, 245 training cases)

![Physics levels](figures/fig2_physics_levels.png)

**What this shows:** each group of bars is one kind of physics underneath the LSTM. Grey is that physics alone, blue is physics plus LSTM. Even the crudest physics (lumped, 3 cells) makes the LSTM about 15 to 20 times more accurate than LSTM only. With the full 1-D solver the error is already 0.018 °C without any LSTM, so the LSTM adds little there.

| Physics level | Physics alone (outer / avg) | Physics + LSTM, outer (mean ± sd over seeds) | Physics + LSTM, avg | Median case (outer / avg) | Inner |
|---|---|---|---|---|---|
| No physics (LSTM only) | - | 6.163 ± 1.090 | 4.437 ± 0.547 | 0.732 / 0.535 | 0.060 |
| Single node | 8.428 / 5.919 | 0.408 ± 0.059 | 0.325 ± 0.067 | 0.121 / 0.083 | 0.119 |
| 3 cells | 3.648 / 3.096 | 0.306 ± 0.031 | 0.224 ± 0.026 | 0.122 / 0.081 | 0.102 |
| Concrete only, fine | 0.315 / 0.427 | 0.011 ± 0.002 | 0.008 ± 0.001 | 0.005 / 0.004 | 0.027 |
| Full 1-D (steel + concrete) | 0.018 / 0.029 | 0.001 ± 0.000 | 0.001 ± 0.000 | 0.000 / 0.000 | 0.002 |

Inner wall (last column): LSTM only is better there than the crude-physics hybrids, since the inner wall is almost the input temperature. Values are logged to 0.001 °C, so "0.001" means at most about 0.001.

### 5.2 Training data needed

![Training data needed](figures/fig3_training_data_needed.png)

**What this shows:** the error against the number of training cases. LSTM only (red) needs hundreds of cases and is still at about 6 °C. With 3-cell physics (blue), 30 cases (0.76 °C) already beat LSTM only trained on 245 (6.16 °C). The tuned baseline is in section 5.3.

Mean over test cases, default settings:

| Training cases | LSTM only (outer / avg) | 3 cells + LSTM (outer / avg) | Full 1-D + LSTM (outer / avg) |
|---|---|---|---|
| 15 | 16.4 / 12.3 | 1.34 / 0.925 | 0.0025 / 0.00217 |
| 30 | 9.51 / 7.01 | 0.757 / 0.528 | 0.00177 / 0.00183 |
| 60 | 6.39 / 4.76 | 0.479 / 0.337 | 0.00154 / 0.00135 |
| 120 | 5.11 / 3.66 | 0.354 / 0.247 | 0.00133 / 0.00121 |
| 245 | 6.16 / 4.44 | 0.306 / 0.224 | 0.00111 / 0.00104 |

### 5.3 Tuned LSTM-only baseline

The no-physics baseline was tuned so the comparison is fair ([`results/baseline_sweep/`](results/baseline_sweep/)).

![Baseline sweep](figures/fig6_baseline_tuning.png)

**What this shows:** panel A is the search for better LSTM-only settings (shorter bar = better; the green bar is the winner). Panel B compares default and tuned settings on the test set. Tuning cuts the typical-case error of LSTM only from 0.73 to 0.39 °C, but its average stays around 5 °C, and the 3-cell hybrid is still ahead.

Validation error fell from 0.69 (default) to 0.40 (best setting). Test results with that setting, against the defaults:

| Setting | N | outer mean ± sd | avg mean | median outer / avg | default-settings outer (for comparison) |
|---|---|---|---|---|---|
| No physics (LSTM only) + tuned | 15 | 15.10 ± 4.45 | 11.4 | 10.944 / 8.328 | 16.4 (median 11.690) |
| No physics (LSTM only) + tuned | 30 | 8.598 ± 1.820 | 6.32 | 3.541 / 2.646 | 9.51 (median 3.888) |
| No physics (LSTM only) + tuned | 60 | 5.532 ± 0.483 | 4.06 | 1.291 / 0.988 | 6.39 (median 1.948) |
| No physics (LSTM only) + tuned | 120 | 4.857 ± 0.758 | 3.19 | 0.689 / 0.499 | 5.11 (median 0.972) |
| No physics (LSTM only) + tuned | 245 | 5.287 ± 1.310 | 3.86 | 0.393 / 0.289 | 6.16 (median 0.732) |
| 3 cells + tuned | 30 | 0.771 ± 0.106 | 0.528 | 0.391 / 0.251 | 0.757 (median 0.404) |
| 3 cells + tuned | 245 | 0.251 ± 0.042 | 0.181 | 0.043 / 0.034 | 0.306 (median 0.122) |

Tuning helps both models, mostly by lowering the typical-case error (LSTM only: median 0.73 → 0.39 °C), but not the mean, which stays dominated by the noisy-input cases. With the tuned baseline, the median case of LSTM only at 245 training cases (0.39 °C) is about equal to the 3-cell hybrid trained on just 30 cases (0.39 °C), so the data-efficiency advantage is clear on the mean but not on the median.

### 5.4 Extrapolation to hotter inputs

![Extrapolation](figures/fig4_extrapolation.png)

**What this shows:** models trained only on inputs below 400 °C were tested on hotter inputs. LSTM only (9.4 °C) breaks down. The 3-cell hybrid is better (1.7 °C) and the full 1-D hybrid is essentially unaffected (0.002 °C), because the physics already handles the hotter range.

| | Physics alone (outer / avg) | Physics + LSTM (outer / avg) |
|---|---|---|
| LSTM only | - | 9.42 / 7 |
| 3 cells | 5.210 / 4.492 | 1.66 / 1.2 |
| Full 1-D | 0.020 / 0.033 | 0.00249 / 0.00298 |

### 5.5 Noisy input temperatures

![Noisy inputs](figures/fig7_noisy_inputs.png)

**What this shows:** panel A is the kind of jagged input (orange) that four test cases have, next to a normal smooth input (blue). Panel B shows LSTM only is off by 88 °C on those four, against 1.2 °C on the other 66; the physics hybrids stay accurate.

Four test cases ("Type 9" files) have jagged input temperature histories. LSTM only reaches ≈88 °C outer-wall error on them, against 1.19 °C on the other 66 cases; this alone explains why its mean (6.2 °C) is far above its median (0.7 °C). The 3-cell hybrid gives 2.95 °C there and the full 1-D hybrid 0.007 °C: the solver smooths the input. We have not checked whether the noise amplitude lies outside the training distribution. [`cases/img/case_45.png`](cases/img/case_45.png) shows one.

### 5.6 Normalization / prediction-target comparison

![Normalization](figures/fig5_normalization.png)

**What this shows:** eight ways of scaling the LSTM-only network's inputs and outputs. None of them rescues it: errors stay between 3 and 16 °C, while any model with physics underneath is at 0.3 °C or better (green note). The top six choices cannot be told apart given the run-to-run spread.

| Rank (by val.) | Prediction target | Val. J | Test inner | Test outer (± sd) | Test avg (± sd) |
|---|---|---|---|---|---|
| 1 | Full 1-D reference + LSTM | 0.001 | 0.002 | 0.00111 ± 8.2e-05 | 0.00104 ± 8.2e-05 |
| 2 | divide by T_in (kelvin) | 0.742 | 0.057 | 5.09 ± 2.1 | 3.74 ± 1.6 |
| 3 | T − T_in | 0.750 | 0.060 | 6.15 ± 1.1 | 4.43 ± 0.56 |
| 4 | T − T_in, loss in °C | 0.847 | 0.083 | 5.76 ± 1.7 | 4.41 ± 1.1 |
| 5 | T − T_0 | 1.044 | 2.729 | 3.44 ± 0.98 | 2.8 ± 0.67 |
| 6 | divide by T_in (°C) | 1.074 | 0.075 | 5.57 ± 2 | 4.15 ± 1.4 |
| 7 | absolute T | 1.284 | 2.261 | 4.66 ± 1.5 | 3.76 ± 1.2 |
| 8 | swing-scaled (T − T_0) | 4.539 | 19.636 | 7.16 ± 0.46 | 9.56 ± 0.54 |
| 9 | swing-scaled (T − T_in) | 5.768 | 0.161 | 15.8 ± 1.1 | 11.8 ± 0.79 |

Subtracting the input temperature (T − T_in) and dividing by it in kelvin are the best no-physics targets and are statistically tied (the seed spread on test error is large). Absolute temperature and T − T_0 are worse on the inner wall; the swing-scaled targets are clearly worse. Every no-physics target is thousands of times worse than a physics reference. Validation J is used for ranking; the test outer-wall error is lowest for T − T_0, which is within the seed spread.

### 5.7 Per-test-case results

All 70 test cases have a figure (FE truth, physics alone, LSTM only, hybrids; temperature and error vs time) and a row of per-case errors: [`cases/README.md`](cases/README.md), [`cases/per_case_errors.csv`](cases/per_case_errors.csv). Curves are from seed 1 with default settings.

### 5.8 Timing

Single CPU thread, per test case ([`results/timing.json`](results/timing.json)):

| Method | Time per case |
|---|---|
| Ansys, exact updating (`thopt,full`), 2 cores | about 160 s |
| Ansys, quasi, 2 cores | about 110 s |
| Full 1-D solver (numpy, one case at a time) | 0.18 s (0.003 s per case when 70 are batched) |
| 3-cell solver | 0.008 s |
| LSTM inference | about 0.002 s |
| LSTM training (default settings, 2,880 steps) | about 14 min per run; tuned (8,640 steps, hidden 128): about 70 min on a loaded server |

These do not include FE data generation: each training case costs about 160 s of Ansys. The relevant comparison for a real speed claim is a light-mesh FE run (error vs run time), which has not been timed.

## 6. Conclusions

1. **The FE database has a solver artifact.** Quasi updating costs 0.3–0.9 °C at the outer wall; the exact rerun removes it.
2. **For this cylinder a correct 1-D solver is enough.** It is within 0.03 °C of exact FE and about 900× faster than exact Ansys; an LSTM on top gives about 0.001 °C. The geometry cannot demonstrate a solver + ML benefit.
3. **Standalone ML is feasible, not yet a solver replacement.** Typical cases are within about 0.4–0.7 °C, but it fails on noisy-input cases and its mean error is 5–6 °C.
4. **Crude physics makes ML much more reliable.** The 3-cell hybrid is about 20× better on the mean and 6–9× on the median, is robust to noisy inputs, needs far less data on the mean, and extrapolates better. This holds with a tuned baseline. The benefit vanishes once the physics itself is accurate.

## 7. Limitations and open items

- Single geometry and material set; nothing here says how the models behave on new geometries.
- The test set was examined repeatedly during development. Confirm on fresh cases before publication.
- The baseline sweep used one seed per setting and was incomplete for the largest network at 8,640 steps; the hybrids were not separately tuned (only the 3-cell hybrid was rerun with the baseline's tuned settings).
- No light-mesh FE baseline or reduced-order model was timed or compared yet.
- Convection database not regenerated or checked; the convection group in `usecase.py` was not rerun.
- Cause of the 0.13–0.80 °C mismatch between our quasi rerun and the database is unknown.
- The noisy-input failure was characterized from the file names and plots, not from a noise-amplitude analysis of the training data.
- Values were logged to 0.001 °C.

## 8. Reproducing

Python 3 with numpy, pandas, scipy, torch, matplotlib, and a C compiler. Ansys 2025 R2 (v252) and a license are only needed to regenerate FE data (`regen.py`, `run_fe.sh`, `run_regen.sh`); the regenerated data is in `data/`.

```bash
# 1-D solvers: compile the C sources next to fv.py (binaries are not committed)
cc -O3 -shared -fPIC -o fvsolve.so fvsolve.c
cc -O3 -shared -fPIC -o fvsolve_tab.so fvsolve_tab.c      # fv.py loads fvsolve.dylib: change the name for .so
# build the study cache from the regenerated CSVs, then run the study (paths are relative to the original working folder)
USE_CACHE=use_cache_full python prep_from_data.py ../data
bash run_paper.sh                 # 100 runs + tuning sweep + normalization (needs many cores; ~2 h on 48)
bash run_tuned.sh                 # tuned baseline and hybrid, 35 runs
python summarize_paper.py use_runs_paper ../results/results_table.csv
python summarize_norm.py norm_runs_full ../results/normalization_table.csv
python make_case_gallery.py use_runs_paper ../data/test ../cases
python make_figures.py ../figures ../results/results_table.csv norm_runs_full use_runs_tune ../results/results_tuned_table.csv
```
The scripts were run from `PhysTFv4/v2` in the author's project folder on a lab server (48 cores, one CPU thread per run) and expect that layout; they have not been rerun from this repo copy. Per-case prediction files (`*_pred.npz`, about 270 MB) are not committed; rerun with `USE_SAVEPRED=1` to regenerate them.

## 9. File guide

| Path | What it is |
|---|---|
| `FE_solver_note.md` | one-page note for the FE team on the quasi setting |
| `figures/` | fig1 FE solver setting · fig2 physics levels · fig3 data needed · fig4 extrapolation · fig5 normalization · fig6 baseline sweep · fig7 noisy inputs |
| `cases/` | per-test-case graphs (`img/`), `per_case_errors.csv`, gallery `README.md`, `noisy_vs_other_outer.csv` |
| `data/train, val, test` | regenerated FE database (245 / 64 / 70 CSVs); `manifest.csv` |
| `results/results_table.csv` | all 20 default-setting settings, mean ± sd over 5 seeds (alone / hybrid / median / no-validation-selection) |
| `results/results_tuned_table.csv` | tuned LSTM-only (5 sizes) and tuned 3-cell hybrid (2 sizes) |
| `results/normalization_table.csv`, `normalization/` | normalization comparison and its per-run JSON |
| `results/baseline_sweep/` | the 10 completed tuning runs |
| `results/use_runs_paper/`, `use_runs_tuned/` | per-run JSON (100 and 35) |
| `results/timing.json` | timing measurements |
| `code/usecase.py` | the study: train, evaluate (`HID`, `LR`, `STEPS`, `TAG`, `USE_SAVEPRED` env options) |
| `code/norm_exp.py` | network definition and the normalization experiments |
| `code/prep_from_data.py` | builds the cache from the regenerated CSVs |
| `code/fv.py`, `fvsolve*.c`, `steel1d.py` | 1-D solvers (lumped / rough / nosteel; steel + concrete) |
| `code/make_deck.py`, `fe_batch.py`, `regen.py`, `retarget.py` | build Ansys decks (forces `thopt,full`), batch-run, assemble and retarget |
| `code/run_fe.sh`, `run_regen.sh`, `run_paper.sh`, `run_tuned.sh` | run scripts |
| `code/fe_compare.py`, `fe_full_check.py` | FE vs database vs 1-D comparisons behind section 2 |
| `code/summarize_paper.py`, `summarize_norm.py`, `make_figures.py`, `make_case_gallery.py`, `timing.py` | tables, figures, gallery, timing |
| `code/config.py`, `dataset.py` | copied from PhysTFv4; used by `fv.py` |

## 10. Next steps

1. Ask the FE team about `thopt,quasi` and the Ansys version; check the convection database.
2. Establish the light-mesh FE baseline (error vs run time) and a reduced-order model on the cylinder.
3. A geometry where 1-D fails (2-D finned pipe; varying fin count, length, thickness) with held-out geometries for testing.
4. Design the model and dataset for varying geometry (full-field outputs, deliberate sampling of geometry and inputs).
5. Investigate the noisy-input failure (noise in training data, input filtering).
