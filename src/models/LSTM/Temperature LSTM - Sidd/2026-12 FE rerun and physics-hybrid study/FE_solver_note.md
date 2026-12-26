# FE database: solver setting to raise with the FE team (found 12/12/2026)

**Issue.** The transient thermal deck (`ANSYS10inchFile_12_17_25_Final_4_15_26.wbpz`, `ds.dat`) contains `thopt,quasi,5.e-002`.
With this option Ansys does not update the thermal matrices until a material property has changed by about 5%, so the
temperature-dependent k(T) and cp(T) of the concrete lag behind the real values.

**Effect** (outer-wall temperature, mean absolute difference, C; our reruns with Ansys 2025 R2):

| Case | 1-D model vs exact FE (`thopt,full`) | Database vs exact FE |
|---|---|---|
| Case 4, 2nd Run Case new 10 (145-195 C) | 0.006 | 0.269 |
| Test case 12 (155-350 C) | 0.018 | 0.922 |
| Case 10, Case 25 (starts at 487 C) | 0.027 | 0.599 |

With constant material properties the 1-D model and the FE run agree to 0.006 C, so the gap comes from the property updating.
The exact option costs about 160 s per case instead of 110 s (2 cores).

**Open.** Our rerun of their deck (with quasi) matches the database exactly on the low-temperature case but differs by 0.13-0.80 C
on hotter ones. Their Ansys version or run settings may differ; not confirmed. The convection database has not been checked.

**Ask them.** "Our transient thermal deck uses thopt,quasi,0.05. Was that intentional? With full updating the outer-wall
temperature changes by 0.3-0.9 C on the cases we checked. Which Ansys version and solver settings generated the database?"
In Mechanical the setting should be under Analysis Settings > Nonlinear Controls > Nonlinear Formulation (not verified).

**Our decision.** Do not use quasi. Runs now use `thopt,full` (`PhysTFv4/v2/make_deck.py`); the temperature-input database
is being regenerated that way.
