# Round 13 (2026-12-31): what the normalization buys, and Method 1 by division

Requests from Arnold at the group meeting on 2026-12-03:

1. Add a baseline without any normalization and drop `A_direct` from the comparison figure.
2. Method 1: divide by the input temperature instead of subtracting it, with both temperatures in the same unit, on the corrected data. Four combinations: divide by the input at every step or by one constant per run, and compute the loss after multiplying back or on the normalized values.
3. Method 2 uses the 1-D model for all three outputs, T_inner included.

## Request 3 needs no run

`B_C12` already does this. The inner wall of the 1-D model is its boundary condition, the input temperature. Converted to C, the constants stored with the Round 12 runs give

    T_inner = 1.00000000 * T_in(t+1) - 0.113 + 0.864 * z

which is the 1-D inner wall plus a residual with the training mean and sd, the same form as the T_outer and T_avg heads. Nothing is fitted to the slope.

## Arms

Data, split, network, optimizer and seeds are those of Round 12 (`data_2026-11-30`, `splits/newdata_1130_s42.json`, one GRU layer with 128 units, S20), so every run pairs by seed with the Round 12 runs, which are not repeated.

| Arm | What | Registered env | Runs |
|---|---|---|---|
| `N0` | no reference for any output | `C14` | 20 new |
| `D_step` | T / T_in(t+1), loss after multiplying back | `R3` + `RATIO_REF=kelvin_step` | 20 new |
| `D_step_lrt` | T / T_in(t+1), loss on the ratio | as above + `LOSS_SPACE=ratio` | 20 new |
| `D_init` | T / T_in(0), loss after multiplying back | `R3` + `RATIO_REF=kelvin_init` | 20 new |
| `D_init_lrt` | T / T_in(0), loss on the ratio | as above + `LOSS_SPACE=ratio` | 20 new |
| `A_input` | Method 1 by subtraction | Round 12 | reused |
| `B_C12` | Method 2 | Round 12 | reused |
| `A_direct` | T_inner on the input, T_outer / T_avg direct | Round 12 | reused, reference row only |

Choices:

- **Kelvin above and below the line.** The Round 10 ratio divided C by K, which Arnold rejected. Celsius on both sides is consistent but not usable: 7 training files have inputs below 50 C and the lowest is 1 C, so T / T_in reaches 22 and T / T_in(0) reaches 596. In Kelvin the ratios stay between 0.45 and 3.2.
- **The constant is the initial input temperature** (Arnold's suggestion). It is known at the start of a run; the mean of the input (the alternative raised in the meeting) needs the whole input curve.
- **"No normalization" still has min-max scaling.** Every arm scales the network's inputs and outputs to 0-1. `N0` removes the reference, which is the step the methods differ in.
- **Loss on the ratio** is the 1:6:3 L1 on T / divisor itself. Since |ratio error| = |T error| / divisor, it is the default loss with every step weighted by 1 / divisor (0.6 to 2.1 times the default in Kelvin); one common factor keeps the total size. Early stopping uses the same loss as training, as in Round 12.

Spread of what the network has to predict (sd on the training files, in C):

| | T_inner | T_outer | T_avg |
|---|---|---|---|
| no reference | 114 | 114 | 107 |
| minus T_in | 0.9 | 94 | 70 |
| divided by T_in(t+1) | 0.9 | 98 | 72 |
| divided by T_in(0) | 146 | 66 | 83 |

So per-step division in one unit leaves the network nearly the same task as subtraction. Expectation, written before any result: `D_step` close to `A_input`; `D_init` close to `N0`.

## Checks (PC, 2026-12-31)

- `check_round13.py`: fitted constants, exact reconstruction (below 0.001 C) and the ratio loss against independent float64 computations; the two Round 10 divisors give the same reconstruction bit for bit. `round10_checks/check_h5.py` passes.
- Default path unchanged: `A_direct`, `B_C12` and `B_C12_lsr` retrained for 2 epochs give the training histories and validation predictions of 2026-11-30 bit for bit.
- All five arms trained for 2 epochs. Scored by the real test-scoring code on a fake test folder that holds the validation files, each gives exactly its training-time validation MAE.
- `analyze_round13.py` reproduces the Round 12 numbers when copies of Round 12 runs stand in for the new arms.

## Server commands (from `src/models/GRU`)

```bash
git pull
python round13_normalization/run_round13.py --dry-run
nohup python round13_normalization/run_round13.py > round13_run.log 2>&1 &
grep -c " complete " round13_run.log        # 100 when done
```

The dry run should list five arms and 100 planned runs. Rerun the same command after an interruption.

Test readout afterwards (70 plots per run, logged in `round10_posthoc/posthoc_test_access_<hostname>.log`):

```bash
DATA_ROOT=$(realpath ../../../data_2026-11-30) nohup python round10_posthoc/plot_test_posthoc.py --reason "Round 13 test readout" --runs-root runs --glob "r13_*_ep2000_nd1130_seed*" --workers 8 > test_round13.log 2>&1 &
python round13_normalization/analyze_round13.py --runs-root runs --data-root ../../../data_2026-11-30 --out round13_results
```

The analysis needs the Round 12 run directories (`runs/r12_*`, `runs/r12in_*`) in the same `runs` folder. 30 test files are still interpolated; when the 10 s versions arrive, score copies of the Round 12 and Round 13 runs on them and rerun the analysis with the new `--data-root`.

## Analysis, fixed before the results

Test set only, same rules as Round 12: seed-paired differences with a 95% seed-bootstrap interval (10,000 resamples); "better" / "worse" only when the interval excludes 0, "inside band" when the difference is below 0.02 / 0.05 / 0.08 C for T_inner / T_outer / T_avg. Per channel; no ranking on the three-channel mean. 15 comparisons without a multiplicity correction, so read size and consistency, not single intervals.

1. **Q1** each method minus `N0`: does normalizing by the input or by the 1-D model help at all?
2. **Q2** `D_step - A_input` and `D_init - A_input`: divide or subtract?
3. **Q3** `D_init - D_step`, with either loss: constant or per-step divisor?
4. **Q4** `D_step_lrt - D_step` and `D_init_lrt - D_init`: where should the loss be computed? This decides where denormalization goes in the flowchart.
5. **Q5** `D_step - B_C12` and `D_init - B_C12`: how far is Method 1 by division from Method 2?
6. Reference row `N0 - A_direct`: what dropping the T_inner reference alone costs.

Descriptive only: RMSE, epochs, seeds won, and every arm split by whether the test input jumps by more than 2 C in one step (defined on the inputs; raised in the meeting as the case where a per-step divisor could fail).
