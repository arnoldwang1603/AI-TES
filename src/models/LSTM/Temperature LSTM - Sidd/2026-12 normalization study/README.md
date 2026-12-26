# Normalization study

Comparison of eight ways of choosing what the LSTM predicts, requested by the PI. Dec 2026. Everything here uses the regenerated FE data (`thopt,full`) described in [`../2026-12 FE rerun and physics-hybrid study/`](../2026-12%20FE%20rerun%20and%20physics-hybrid%20study/README.md).

**Contents:** [What is being compared](#what-is-being-compared) · [The methods](#the-methods) · [Results](#results) · [Setup](#setup) · [Not covered](#not-covered) · [Files](#files)

## What is being compared

The network does not predict the temperature directly. It predicts a gap: the difference between the true temperature `T` and a reference curve `R`, divided by a scale `S`:

```
network output y = (T − R) / S        temperature estimate = R + S · y
```

A normalization method is a choice of `R` and `S`. `R` and `S` only use training-set statistics (averages and standard deviations) and are applied unchanged to validation and test data. Everything else is identical across methods: same network, same data, same training.

Each picture below uses the same test case (Case (24): input from 100 to 481 °C, outer wall) so the methods can be compared by eye. **Black** = the true outer-wall temperature, **red** = the reference `R`, **shaded** = the gap the network has to predict. The input features the network receives are the same in every method, except that the physics reference variant also receives the physics solver output minus the input temperature.

## The methods

### Raw temperature

![Raw temperature](figures/variant_abs.png)

- **Reference R:** a fixed temperature, the average over all training data.
- **Scale S:** the spread (standard deviation) of temperatures in the training data. For the case shown, S is about 116 °C.
- The network has to predict the entire temperature curve from scratch. Nothing about the input is built in.

### T − T_in

![T − T_in](figures/variant_diff_in.png)

- **Reference R:** the input temperature curve.
- **Scale S:** the typical size of (T − T_in) in the training data. For the case shown, S is about 94.4 °C.
- The network predicts how far the concrete wall lags behind the input temperature.

### T / T_in (kelvin)

![T / T_in (kelvin)](figures/variant_ratio_K.png)

- **Reference R:** the input temperature curve.
- **Scale S:** like the previous variant, but larger when the input is hotter (proportional to T_in in kelvin). For the case shown, S is about 122 °C.
- Same gap as `T − T_in`, but measured relative to the input temperature, so hot cases and cool cases are put on a more similar scale.

### T / T_in (°C)

![T / T_in (°C)](figures/variant_ratio_in.png)

- **Reference R:** the input temperature curve.
- **Scale S:** like `T / T_in (kelvin)`, but proportional to T_in in °C. For the case shown, S is about 219 °C.
- Same idea, with the scale proportional to the input in °C instead of kelvin.

### T − T_0

![T − T_0](figures/variant_diff_T0.png)

- **Reference R:** a flat line at the starting temperature.
- **Scale S:** the typical size of (T − T_0) in the training data. For the case shown, S is about 55.4 °C.
- The network predicts how much the wall has warmed up since the start. The input temperature is not part of the target.

### T − T_0, divided by the case swing

![T − T_0, divided by the case swing](figures/variant_swing_T0.png)

- **Reference R:** a flat line at the starting temperature.
- **Scale S:** this case's own temperature swing, max |T_in − T_0| + 10. For the case shown, S is about 391 °C.
- Like `T − T_0`, but divided by how large a swing the case has, so the target is a fraction of the swing.

### T − T_in, divided by the case swing

![T − T_in, divided by the case swing](figures/variant_swing_in.png)

- **Reference R:** the input temperature curve.
- **Scale S:** this case's own swing times a training-set constant. For the case shown, S is about 164 °C.
- `T − T_in`, with each case divided by its own swing.

### Physics reference (1-D solver)

![Physics reference (1-D solver)](figures/variant_steel.png)

- **Reference R:** the output of a 1-D physics solver (steel wall + concrete, the FE geometry, nothing fitted).
- **Scale S:** the typical size of the solver's error in the training data. For the case shown, S is about 0.02 °C.
- The network only predicts the small error of the physics solver.

`T − T_in, loss measured in °C` uses the same target as `T − T_in`; only the training loss is computed in °C instead of in normalized units.

## Results

245 training cases, 70 test cases, 5 training seeds per method. Error is the mean absolute difference from the FE simulation over the 4 h run. Bars show the mean over seeds; the black line is ±1 standard deviation across seeds. Lower is better.

![Outer wall](figures/results_outer_wall.png)

![Inner wall](figures/results_inner_wall.png)

![Concrete average](figures/results_average.png)

| Method | Validation score J | Inner wall (°C) | Outer wall (°C) | Concrete average (°C) |
|---|---|---|---|---|
| Physics reference (1-D solver) | 0.000507 | 0.00223 ± 5.8e-05 | 0.00111 ± 8.2e-05 | 0.00104 ± 8.2e-05 |
| T / T_in (kelvin) | 0.742 | 0.0568 ± 0.0099 | 5.09 ± 2.1 | 3.74 ± 1.6 |
| T − T_in | 0.75 | 0.0596 ± 0.011 | 6.15 ± 1.1 | 4.43 ± 0.56 |
| T − T_in, loss measured in °C | 0.847 | 0.0834 ± 0.0097 | 5.76 ± 1.7 | 4.41 ± 1.1 |
| T − T_0 | 1.04 | 2.73 ± 0.59 | 3.44 ± 0.98 | 2.8 ± 0.67 |
| T / T_in (°C) | 1.07 | 0.0745 ± 0.01 | 5.57 ± 2 | 4.15 ± 1.4 |
| Raw temperature | 1.28 | 2.26 ± 0.15 | 4.66 ± 1.5 | 3.76 ± 1.2 |
| T − T_0, divided by the case swing | 4.54 | 19.6 ± 2.1 | 7.16 ± 0.46 | 9.56 ± 0.54 |
| T − T_in, divided by the case swing | 5.77 | 0.161 ± 0.012 | 15.8 ± 1.1 | 11.8 ± 0.79 |

Rows ordered by validation score `J = 0.2·inner + 0.4·outer + 0.4·average` (validation error, best first). Test columns are mean ± standard deviation over 5 seeds.

### What the numbers show

- **Inner wall.** Methods whose reference is the input temperature give 0.06 to 0.16 °C. Methods without it (raw temperature, `T − T_0`, `T − T_0` divided by swing) give 2.3 to 19.6 °C. The inner-side output follows the input temperature closely, so a reference that contains it removes most of what has to be predicted.
- **Outer wall and concrete average.** Six methods (all except the two swing-scaled ones) give 3.4 to 6.2 °C on the outer wall. The spread across seeds is 1 to 2 °C, so these means overlap.
- **Validation vs. test.** Validation score does not order the outer-wall test error among those six. `T − T_0` has the lowest test mean (3.44 °C) but is 5th by validation score; raw temperature (4.66 °C) is 7th by validation and has a lower test mean than `T − T_in` (6.15 °C).
- **Swing scaling.** Both swing-scaled methods are consistent across seeds but have higher error (7.2 and 15.8 °C on the outer wall).
- **Loss units.** Computing the loss in °C instead of normalized units changes the outer-wall mean from 6.15 to 5.76 °C, within the seed spread.
- **Physics reference.** With the physics solver as the reference, the error is 0.0011 °C (outer wall), about three orders of magnitude below every method without physics.

## Setup

- Network: LSTM with 64 hidden units, 180 epochs, loss weighted 1 : 4 : 3 for inner : outer : average, model selected by validation error. Details in [`code/norm_exp.py`](code/norm_exp.py).
- Data: 245 / 64 / 70 train / validation / test cases from `../2026-12 FE rerun and physics-hybrid study/data/`.
- Seeds: 1 to 5 per method. Per-run results in `results/runs/`.

## Not covered

- One network size and one training length per method; no per-method hyperparameter tuning.
- One geometry and material set.
- The test set was examined repeatedly during development of the main study.

## Files

| Path | Contents |
|---|---|
| `figures/variant_*.png` | one picture per method |
| `figures/results_*.png` | bar charts of test error |
| `results/normalization_table.csv` | the table above (all columns) |
| `results/runs/` | one JSON per method and seed (validation and test errors, best epoch, training time) |
| `code/norm_exp.py` | the methods and the training script |
| `code/summarize_norm.py` | builds the table from `results/runs/` |
| `code/make_fig_norm.py` | builds the figures; written to run inside the author's project folder (`PhysTFv4/v2`), not from this repo copy |
