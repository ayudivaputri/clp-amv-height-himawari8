# CLP study, version 2 (Dec 2026): dual-layer AMVs with a CNN layer separation + tuned TV-L1, compared directly
# with operational JMA AMVs. This folder is independent of PAPER1_CLP, PAPER1_CLP_RERUN, PAPER1_DUAL and TEST1:
# raw data are only read, nothing is written outside PAPER1_CLP_V2.
#
# Stage 1 (go/no-go): is a tuned single-layer TV-L1 as accurate as the JMA tracking? TV-L1 vectors are sampled at
# the JMA AMV positions and evaluated at the JMA height, so only the tracking differs. All settings are chosen on
# the 2021 periods; Nanmadol 2022 and Baiu 2018 are not touched in this stage.
import itertools
import os
from pathlib import Path

# Root of the raw data copies (Himawari, CLP, MERRA-2, PREPBUFR). Set CLP_AMV_DATA before running.
DATA_ROOT = Path(os.environ.get("CLP_AMV_DATA", "data_root"))

ROOT = Path(__file__).resolve().parents[1]                 # repository root
OUT = ROOT / "output"
TABLES = OUT / "tables"
INTER = OUT / "intermediate"
OBS = ROOT / "data" / "obs"

# Shared raw copies (read only)
RAW2021 = Path(DATA_ROOT, "PAPER1_DUAL_DATA/tune2021")
HIMAWARI = RAW2021 / "himawari"                            # {YYYYMMDD}/NC_H08_{YYYYMMDD}_{HHMM}_R21_HSD.nc
PREPBUFR = RAW2021 / "prepbufr"                            # {period}/{YYYYMMDD}/prepbufr.gdas.{YYYYMMDD}.t00z.nr
PERIODS = {"Tune2021Jul": ("2021-07-01", "2021-07-07"),
           "Tune2021Aug": ("2021-08-13", "2021-08-19"),
           "Tune2021Sep": ("2021-09-13", "2021-09-19")}
BOX = {"lat": (20.0, 42.0), "lon": (128.0, 145.0)}           # Himawari crop of the 2021 copies (0.02 deg)
CYCLES = ("00",)

# PREPBUFR selection (operational JMA AMVs and JMA radiosondes)
JMA_SAID = 173
JMA_TYP = {242: "IR/VIS low", 250: "WV", 252: "IR/VIS"}
RAOB_TYP = 220
RAOB_SID_RANGE = (47400, 47999)
GOOD_QM = 3

# Tracking pair for the JMA vectors stamped 00:10 UTC: B13 images 00:10 -> 00:20 (forward) and back.
T0, T1 = "0010", "0020"
DT_S = 600.0
CHANNEL = "tbb_13"
MARGIN_PX = 20                     # JMA vectors closer than this to the crop edge are skipped
SAMPLE_HALF_PX = (0, 2)            # flow sampled at the pixel (0) and as the mean of a 5 x 5 px box (2)

# TV-L1 grid (OpenCV DualTVL1). lambda: weight of the data term (small = smoother flow).
# Normalisation: "fixed" maps 300..190 K to 0..1 for every image (same scale in both images),
# "pct" per-image 2-98 percentile, "minmax" per-image min-max (the setting criticised by the reviewer).
NORMS = ("fixed", "pct", "minmax")
LAMBDAS = (0.03, 0.08, 0.15, 0.3, 0.6)
SCALE_STEPS = (0.8, 0.5)            # 0.8 = OpenCV default (coarsest level 0.41); 0.5 reaches 1/16 for large shifts
N_SCALES = 5
GRID = [dict(norm=n, lam=l, step=s) for n, l, s in itertools.product(NORMS, LAMBDAS, SCALE_STEPS)]


def cfg_name(c):
    return f"{c['norm']}_l{c['lam']}_s{c['step']}"


# Radiosonde collocation and best fit (same rules as the CLP rerun)
MAX_DIST_KM = 150.0
MAX_DT_H = 1.5
P_GRID_TOP, P_GRID_BOT = 100.0, 1000.0
MAX_SONDE_GAP_HPA = 100.0
LAYERS = [("high", 0, 400), ("mid", 400, 700), ("low", 700, 1100)]
FB_MAX = (None, 2.0, 1.0)           # forward/backward consistency limits tested as QC (m/s); None = no QC
N_BOOT = 2000
SEED = 1

# Stage 2 (CNN layer separation, synthetic composites). Large arrays go to scratch, in a new folder of this study.
S2DATA = Path(DATA_ROOT, "PAPER1_CLP_V2_DATA/stage2")
S2SCENES = S2DATA / "scenes"
S2TRAIN = ("Tune2021Jul", "Tune2021Aug")      # CNN training
S2VAL = ("Tune2021Sep",)                      # validation + synthetic motion test
S3DATA = Path(DATA_ROOT, "PAPER1_CLP_V2_DATA/stage3")   # stage 3: CNN fields + vectors on real 2021

# Stage 3c: CNN variant. CNN_TAG="" = round-0 model (s08); CNN_TAG="ft" = self-supervised fine-tuned model (s15).
# A tagged run writes its CNN fields/vectors and tables to separate folders, so round-0 results are kept.
import os
S3DATA0, TABLES0 = S3DATA, TABLES
CNN_TAG = os.environ.get("CNN_TAG", "")
MODEL_FILE = f"unet_sep_{CNN_TAG}.pt" if CNN_TAG else "unet_sep.pt"
if CNN_TAG:
    S3DATA = S3DATA0.parent / f"stage3_{CNN_TAG}"
    TABLES = OUT / f"tables_{CNN_TAG}"

# Stage 4: frozen configuration on the test cases (never used for any choice). Raw copies, read only.
CASEROOT = Path(DATA_ROOT, "PAPER1_DUAL_DATA/cases")      # himawari/, merra2/, prepbufr/ (raw)
CLPROOT = Path(DATA_ROOT, "PUNYA_AYU_DATA/CLP_crop/clp_crop")
CASES4 = {"Nanmadol2022": dict(days=("2022-09-13", "2022-09-20"), box={"lat": (20.0, 42.0), "lon": (128.0, 145.0)},
                               clp="nanmadol"),
          "Baiu2018": dict(days=("2018-06-28", "2018-07-08"), box={"lat": (31.0, 37.0), "lon": (128.0, 137.0)},
                           clp="baiu")}
S4DATA = Path(DATA_ROOT, "PAPER1_CLP_V2_DATA/stage4")
CASE_SLOTS = [f"{h:02d}{m:02d}" for h in (0, 1) for m in range(0, 60, 10)]   # Himawari case copies: 00:00-01:50
CLP_BOX_HALF = 0.15                 # as in the CLP rerun (fixed a priori)
CLP_MIN_PX = 5


def case_himawari(case, t):
    """Himawari crop file of slot t (Timestamp) for a test case."""
    d = CASEROOT / "himawari" / case / f"{t:%Y%m%d}"
    f = sorted(d.glob(f"NC_H08_{t:%Y%m%d}_{t:%H%M}_R21_CROP*.nc"))
    return f[0] if f else None
