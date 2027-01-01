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
