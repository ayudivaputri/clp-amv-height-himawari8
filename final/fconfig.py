# Final, consolidated analysis of paper CLP (Dec 2026). Every fixed choice is listed here once, with its reason.
# Nothing in this file is tuned on the test cases (Nanmadol 2022, Baiu 2018).
#   tuned on 2021 (three independent periods, s03/s05) : tracker settings and tracker QC
#   literature / a priori                               : collocation rules, layer boundaries, CLP box, EBBT rule
#   trained on the other case (cross-case)              : CLP+ML height model (CLP for 2021 is not downloadable)
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                                   # .../PAPER1_CLP_V2
sys.path.insert(0, str(ROOT / "scripts"))
import config as C                                    # noqa: E402  (shared paths, sonde rules, case boxes)

OUT = HERE / "output"
TAB = OUT / "tables"
FIG = OUT / "figures"
DATA = Path(C.DATA_ROOT, "PAPER1_CLP_V2_DATA/final")     # per-case analysis tables (large)

# ---- Targets ---------------------------------------------------------------------------------------------------
# JMA IR/VIS AMVs (PREPBUFR types 242, 252) stamped on a Himawari slot that has the two following slots
# (00:10 and 01:10 UTC in the case copies). Reason: the vector positions are then identical for every product,
# so all comparisons are paired. WV AMVs (250) are excluded: our tracker uses B13/B03, not WV.
TARGET_TYPES = (242, 252)

# ---- Tracker (frozen, chosen on 2021 by the tracking-only score, s05) ------------------------------------------
# upper cloud : B13 10.4 um, per-image 2-98 % stretch, lambda 0.03, 7 scales x 10 warps, triplet, QC fb <= 1 m/s
# low cloud   : B03 0.64 um, per-image 2-98 % stretch, lambda 0.3,  5 scales x 5 warps,  triplet, QC acc <= 2 m/s
# "triplet" = 00:10->00:20 and 00:20->00:30 averaged along the track (as in the JMA algorithm, Shimoji 2017).
UPPER = dict(ch="B13", norm="pct", lam=0.03, sc=7, wp=10)
LOWER = dict(ch="B03", norm="pct", lam=0.3, sc=5, wp=5)
QC_FB_UP = 1.0          # m/s, forward/backward consistency of the upper vector
QC_ACC_LO = 2.0         # m/s, difference between the two triplet steps of the low vector
# Reference for the reviewer: OpenCV Dual TV-L1 with its default parameters (lambda 0.15, scale step 0.8, 5 scales,
# 5 warps), per-image min-max scaling, one image pair 00:10->00:20 (the set-up of the rejected manuscript).

# ---- Layer decision (a priori, satellite only) ------------------------------------------------------------------
# low cloud if the B13 equivalent-blackbody height (EBBT) is at or below 700 hPa, else upper cloud.
# 700 hPa is the usual low/mid AMV boundary (CGMS / NWP SAF). 650 and 750 hPa are reported as sensitivity.
P_LOW = 700.0
P_LOW_SENS = (650.0, 750.0)

# ---- Heights ----------------------------------------------------------------------------------------------------
# EBBT      : B13 (5 x 5 px mean) as an opaque cloud, MERRA-2 T profile (classic IR-window method, Nieman 1993)
# CLP median: median CLTH of cloudy CLP pixels in a +-0.15 deg box (>= 5 px), km -> hPa with MERRA-2 geopotential
# CLP top25 : mean of the highest 25 % of those CLTH values (cloud top of the tracked feature)
# CLP+ML    : LightGBM correction of the CLP height (features: CLP statistics + Himawari BTs + vector quality;
#             no JMA height, no NWP wind), label = sharp MERRA-2 best-fit pressure, trained on the other case
# The +-0.15 deg box and the >= 5 px rule were fixed before any result (CLP rerun, Dec 2026).

# ---- Truth and statistics ---------------------------------------------------------------------------------------
# Radiosonde: nearest JMA sonde within 150 km and +-1.5 h, 1-hPa grid in ln p, no interpolation across gaps
# > 100 hPa (C.MAX_DIST_KM, C.MAX_DT_H, C.MAX_SONDE_GAP_HPA). Paired bootstrap by sonde profile, 2000 resamples.
LAYERS_JMA = [("high (<400 hPa)", 0, 400), ("mid (400-700 hPa)", 400, 700), ("low (>=700 hPa)", 700, 1100)]
MIN_N = 20              # strata with fewer vectors are listed with N only
