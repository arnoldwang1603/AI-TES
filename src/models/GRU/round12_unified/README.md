# Round 12 (2026-11-30): one reference rule per variant, and the loss on the normalized difference

Two requests from Arnold at the group meeting on 2026-11-24:

1. Make the pre-processing consistent inside each variant: variant A uses the inlet temperature as the reference for all three outputs, variant B the 1-D physics model for all three. Rerun both on the latest data and report how much worse A is than B.
2. Compute the loss on the normalized difference instead of after adding the reference back, and see what changes.

## Data

`AI-TES/data_2026-11-30` (`snapshot_data.py`, see its `SOURCE.md`): the 16 Case 10 training files now have the concrete-surface T_inner, so `splits/newdata_1130_s42.json` (`make_split_r12.py`) is `newdata_1115_s42` without the T_inner mask: the same 288 training and 20 validation files, the same 4 dropped duplicates, no T_avg mask. Time and Input are unchanged in every kept file, so the 1-D references `round10_resources/physics/nominal_nd1115/` still apply.

The test set is the Drive version of 2026-11-25 (tests 14, 26, 29 re-exported). 30 test files are still interpolated from coarse output; the data group was asked on 2026-11-30 to rerun them at 10 s. When they do: make a new snapshot, copy the run directories, score the copies on the new test set and rerun the analysis with the new `--data-root` (the plan below does not change).

## Arms

| Arm | What | Registered env | Seeds |
|---|---|---|---|
| `A_direct` | today's variant A: T_inner on the inlet anchor, T_outer / T_avg absolute | `B2_mask` | S20 |
| `B_C12` | variant B: 1-D reference for all three outputs | `C12` | S20 |
| `A_inlet` | variant A with the inlet as the reference for all three outputs | `C12` + inlet cache, prefix `r12in` | S20 |
| `B_C12_lsr` | `B_C12` with the loss on the standardized residuals | `C12` + `LOSS_SPACE=residual` | S10 |
| `A_inlet_lsr` | `A_inlet` with the loss on the standardized residuals | as above, prefix `r12in` | S10 |

Every arm changes only DATA_ROOT, SPLIT_NAME, TAVG_MASK="", TINNER_MASK="", PHYSICS_CACHE_DIR, RUN_PREFIX and LOSS_SPACE against its registered env (`run_round12.py --dry-run` lists them). S10 seeds are the first ten of S20, so every comparison pairs by seed. 80 runs.

How the two requests are implemented:

- **B already uses the 1-D model for all three.** In the 1-D model (`physics_reference.simulate`) the inner wall is the inlet boundary condition (`T_inner_phys` = Input), so T_inner's 1-D reference is the inlet. The T_inner anchor, Input(t+1) + mean + sd * z, is that reference with the same residual form as the T_outer / T_avg heads, phys(t+1) + mean + sd * z. `B_C12` is therefore the Round 11 recipe on the new data.
- **A with the inlet as the reference** (`build_inlet_cache.py`): the C12 code path unchanged, with reference files whose T_outer and T_avg curves are the inlet itself. Under C12 the two reference curves are also model inputs, so A sees the inlet three times; the only difference between `A_inlet` and `B_C12` is the curve the residual is taken against. The test set gets the same reference at scoring time (`plot_test_posthoc.py`, physics level `inlet`, chosen from the run's recorded cache). The inlet is a weak reference for the far wall: at epoch 0 (reference plus the mean residual) the validation MAE is T_outer 86.7 / T_avg 64.0 C, against 0.56 / 0.42 C for the 1-D reference.
- **Loss on the normalized difference** (`LOSS_SPACE=residual`, new knob in `tes_gru/config.py`, `train.realised_loss_weights`): the reconstruction is affine per channel, prediction = reference + slope x network output, so the 1:6:3 L1 on the network's standardized outputs is the default L1 with each weight divided by its slope (KC for T_inner, scale x sd for the residual heads). One common factor keeps the total loss at the default size, so gradient clipping acts the same; only the channel ratio changes. On the unstandardized difference (T - reference) the loss would be identical to the default, because the reference cancels in |prediction - truth|; that case needs no run. Realised weights in the smoke runs:
  - `B_C12_lsr`: 1 : 7.51 : 5.42 (residual sd 0.86 / 0.69 / 0.48 C).
  - `A_inlet_lsr`: 1 : 0.05 : 0.04. The inlet-referenced T_outer / T_avg residuals have sd 94 / 69 C, so measured in their own sd the loss almost ignores T_outer and T_avg. This is what the request means for variant A; expect a much worse T_outer / T_avg.

Smoke test (PC, 2026-11-30): all five arms, seed 7, 2 epochs, completed. Scoring check without the test set: the 20 validation files placed in a fake test folder and scored with `plot_test_posthoc.py` give exactly the training-time validation MAE for `A_inlet` (level `inlet`) and `B_C12` (level `nominal`), so the test-time references equal the training caches.

## Server commands (from `src/models/GRU`)

```bash
git pull
python round12_unified/run_round12.py --dry-run
nohup python round12_unified/run_round12.py > round12_run.log 2>&1 &
grep -c " complete " round12_run.log        # 80 when done
```

The dry run should list five arms, 80 planned runs and the seven changed settings above. Defaults: 8 workers x 1 thread, one queue over all arms, S10 seeds first. It builds `round10_resources/physics/nominal_nd1115` and `inlet_nd1130` if they are missing. Rerun the same command after an interruption.

Test readout afterwards (70 test plots per run, logged in `round10_posthoc/posthoc_test_access_<hostname>.log`; the glob leaves out smoke runs):

```bash
DATA_ROOT=$(realpath ../../../data_2026-11-30) nohup python round10_posthoc/plot_test_posthoc.py --reason "Round 12 test readout" --runs-root runs --glob "r12*_ep2000_nd1130_seed*" --workers 8 > test_round12.log 2>&1 &
python round12_unified/analyze_round12.py --runs-root runs --data-root ../../../data_2026-11-30 --out round12_results
```

Hand back `runs/r12_*`, `runs/r12in_*`, `round12_run.log`, `test_round12.log`, `round12_results/` and the test access log.

## Analysis, fixed before the results

Test set only. Seed-paired differences with a 95% seed-bootstrap interval (10,000 resamples); bands T_inner 0.02, T_outer 0.05, T_avg 0.08 C; "better" / "worse" only when the interval excludes 0, "inside band" when the difference is smaller than the band. `analyze_round12.py` refuses runs scored on a test set other than `--data-root` and runs scored with the wrong reference.

1. **Q1** `A_inlet - B_C12`: how much worse variant A is than variant B, per channel, in C and in % of B.
2. **Q2** `A_inlet - A_direct`: what moving T_outer / T_avg to the inlet reference does to variant A.
3. **Q3** `B_C12_lsr - B_C12` and `A_inlet_lsr - A_inlet` (S10 seeds): the loss on the standardized residuals against the default loss.
4. Reference row `B_C12 - A_direct`: the 1-D reference gain on this data (Round 11's Q1).

Descriptive only, never a verdict: cases and seeds won, epochs, validation numbers.
