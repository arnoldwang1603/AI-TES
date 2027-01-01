import os
from pathlib import Path

MODEL_VERSION = "PhysTFv4"

BASE_DIR       = Path(__file__).parent
_TRAIN_ROOT    = BASE_DIR.parent / "new data" / "Temperature input" / "training_data (temperature input)"
# v2 = corrected database delivered 2026-11-24 (default); v1 = the previous one (needs TAVG_FIX=relabel). TES_DATA=v1 reproduces old runs.
DATA_VERSION   = os.environ.get("TES_DATA", "v2")
TRAIN_DATA_DIR = _TRAIN_ROOT / {"v1": "Latest Database (Use this for training)", "v2": "Fixed Database 2026-11-24"}[DATA_VERSION]
# v2 files left out of train/val: stale second copies (wall column is a copy of the input) and one exact duplicate
EXCLUDE_V2     = ("2nd Run Case new 18 (1 second s.csv", "2nd Run Case new 10.csv", "Discharge 13- Erick wKCp.csv")
TEST_DATA_DIR  = BASE_DIR.parent / "new data" / "Temperature input" / "tests (temperature input)" / "70_cases"
CHECKPOINT_DIR = BASE_DIR / "checkpoints"
RESULTS_DIR    = BASE_DIR / "results"

SEQ_LEN = 1440
DT      = 10.0

SCALE_COLS = ["Time (s)", "T_outer (C)", "T_inner (C)", "T_avg (C)", "Input Temperature (C)"]
IDX_TIME   = 0
IDX_TOUTER = 1
IDX_TINNER = 2
IDX_TAVG   = 3
IDX_TIN    = 4

# Transformer (AlphaTransformer) — simplified from v3
D_MODEL    = 128
N_HEADS    = 4
N_LAYERS   = 3       # was 4
FFN_DIM    = 256     # was 512
TF_DROPOUT = 0.15

# Physics
D      = 0.1016
W      = 0.00635
# Radial grid for the cylindrical heat equation. rho = r_inner / r_outer is LEARNED
# (exact radii unknown); R_OUTER only sets the length scale the diffusivities act on.
R_OUTER  = D / 2
N_NODES  = 10
RHO_INIT = 0.35   # prior from the TES FE diagram: concrete ~0.019 m to ~0.053 m; still learned
RHO_MIN  = 0.05
RHO_MAX  = 0.95
# Outer boundary: heat loss through insulation/jacket to ambient (both learned)
KAPPA_INIT = 1e-5   # 1/s, ~28 h time constant at init (nearly adiabatic)
T_AMB_INIT = 25.0   # deg C

ALPHA1_MIN = 1e-7;  ALPHA1_MAX = 2e-5
ALPHA2_MIN = 5e-8;  ALPHA2_MAX = 2e-6
ALPHA3_MIN = 1e-7;  ALPHA3_MAX = 8e-7

# LSTM — unidirectional
LSTM_DIM      = 64
LSTM_LAYERS   = 2
N_ATTN_LAYERS = 1    # was 2 — one layer is sufficient for lag-pattern capture
ATTN_WINDOW   = 120

TA_DELTA_SCALE = 5.0   # max residual correction on T_avg physics formula (°C)

# Training
BATCH_SIZE   = 16
MAX_EPOCHS   = 300
PATIENCE     = 60
SEED         = 42
VAL_SPLIT    = 0.20

LR           = 5e-4
WEIGHT_DECAY = 1e-3
GRAD_CLIP    = 1.0

# Loss weights
T_INNER_WEIGHT      = 1.0
T_OUTER_WEIGHT      = 4.0   # was 6.0 — slightly relaxed, To is hard but 6x caused instability
T_AVG_WEIGHT        = 1.0   # T_avg is the only supervision on the interior radial profile
PHYS_REG_WEIGHT     = 0.05
ALPHA_SMOOTH_WEIGHT = 0.005

# Ta warmup (still useful: ramp in T_avg loss to let Ti/To stabilise first)
TAVG_WARMUP_START = 20
TAVG_WARMUP_LEN   = 20

# T_avg quadrature head (flags; patched by the A/B script)
QUAD_SHAPE      = False   # feed normalized radial-profile shape + heat-flow sign to the quadrature head
QUAD_REG_WEIGHT = 0.0     # L2 + temporal-smoothness penalty on quadrature logit offsets
LAYERED         = False   # learnable per-face conductivity / per-node capacity multipliers in the radial ODE
KF_INIT = None   # optional list (N_NODES-1): initial face conductivity multipliers (physics-fit warm start)
CN_INIT = None   # optional list (N_NODES):   initial node heat-capacity multipliers

# Validation split: 'group' holds out whole case names (harder, closer to the test set); 'random' = old file split
SPLIT_MODE = 'group'
LAYER_REG_WEIGHT = 0.0   # smoothness penalty on the log layer multipliers (across wall depth)
OUTER_DYN = False       # outer-interface conductance predicted per condition/time from the input (zero-init)
OUTER_DYN_RANGE = 8.0   # multiplier range [1/R, R]
