# Final analysis, step f01 (HPC CPU, env "bufr"): recompute every vector and every height at the JMA targets of the
# two test cases, in one table per case. No choice is made here; all settings come from fconfig.py.
# Per target (JMA IR/VIS AMV at t0 with Himawari slots t0, t0+10, t0+20 min):
#   vectors : tuned TV-L1 upper (B13) and low (B03) triplet + their QC quantities;
#             default TV-L1 (OpenCV defaults, min-max scaling, one pair t0 -> t0+10) as the reviewer reference
#   heights : EBBT (B13, MERRA-2 T), CLP median / CLP top25 (JAXA CLP CLTH, MERRA-2 geopotential)
#   features: CLP box statistics, Himawari BTs, vector quality (s23 feature set, used by the CLP+ML model)
#   labels  : MERRA-2 best-fit pressure (and sharpness) of the upper and of the low vector, for ML training only
# Output: DATA/{case}/targets.csv
# Usage: python f01_build.py [n_workers]
import sys
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd
import xarray as xr

import fconfig as FC
from fconfig import C
import s04_tvl1_v2 as S
import s11_dual_vectors as V
import s21_case_vectors as K
import s23_ml_features as F


def default_flow(a, b):
    cv2.setNumThreads(1)
    return cv2.optflow.DualTVL1OpticalFlow_create().calc(a, b, None)     # every OpenCV default


def minmax(x):
    x = np.where(np.isfinite(x), x, np.nanmax(x))
    lo, hi = np.nanmin(x), np.nanmax(x)
    return ((hi - x) / max(hi - lo, 1e-3)).astype(np.float32)          # cold cloud = bright, as in the old code


def task(arg):
    case, t0, vec = arg
    ts = [t0 + pd.Timedelta(minutes=10 * k) for k in range(3)]
    if any(C.case_himawari(case, t) is None for t in ts):
        return pd.DataFrame()
    b13 = [K.raw(case, t, "tbb_13")[0] for t in ts]
    b03 = [K.raw(case, t, "albedo_03")[0] for t in ts]
    _, lat, lon = K.raw(case, t0, "tbb_13")
    ny, nx = b13[0].shape
    dlat, dlon = abs(lat[1] - lat[0]), abs(lon[1] - lon[0])
    r = ((lat[0] - vec.lat.values) / dlat * np.sign(lat[0] - lat[-1])).astype(np.float32)
    q = ((vec.lon.values - lon[0]) / dlon).astype(np.float32)
    ok = (r >= C.MARGIN_PX) & (r <= ny - 1 - C.MARGIN_PX) & (q >= C.MARGIN_PX) & (q <= nx - 1 - C.MARGIN_PX)
    vec, r, q = vec[ok].reset_index(drop=True), r[ok], q[ok]
    if not len(vec):
        return pd.DataFrame()
    mx = np.cos(np.radians(vec.lat.values)) * np.radians(dlon) * 6371.0e3 / C.DT_S
    my = np.radians(dlat) * 6371.0e3 / C.DT_S
    out = vec.copy()
    # tuned tracker (frozen 2021 choice)
    up = K.tri([S.normalise(x, "B13", "pct") for x in b13], FC.UPPER, r, q, mx, my)
    lo = K.tri([S.normalise(np.where(np.isfinite(x), x, 0), "B03", "pct") for x in b03], FC.LOWER, r, q, mx, my)
    for k, v in up.items():
        out[f"{k}_up"] = v
    for k, v in lo.items():
        out[f"{k}_lo"] = v
    # default tracker (reviewer reference)
    a, b = minmax(b13[0]), minmax(b13[1])
    f01, f10 = default_flow(a, b), default_flow(b, a)
    ax, ay = S.at(f01[..., 0], r, q), S.at(f01[..., 1], r, q)
    rx, ry = S.at(f10[..., 0], r + ay, q + ax), S.at(f10[..., 1], r + ay, q + ax)
    out["u_def"], out["v_def"] = ax * mx, -ay * my
    out["fb_def"] = np.hypot((ax + rx) * mx, (ay + ry) * my)
    # EBBT and CLP heights
    out["b13"] = S.at(cv2.blur(np.where(np.isfinite(b13[0]), b13[0], 300.0).astype(np.float32), (5, 5)), r, q)
    T, H = K.merra(case, t0, C.CASES4[case]["box"])
    la, lo_ = out.lat.values, out.lon.values
    out["p_ebbt"] = V.height(T, la, lo_, out.b13.values, "top")
    med, top = K.clp_stats(case, t0, la, lo_)
    out["p_clp_median"] = K.km_to_p(H, la, lo_, med)
    out["p_clp_top25"] = K.km_to_p(H, la, lo_, top)
    out["case"] = case
    # features (s23 set); s23 also adds a JMA-grouped best fit, which is dropped here
    feat = F.task((case, t0, out))
    feat = feat.drop(columns=[c for c in ("grp_low", "in_group", "p_bf_model", "d_bf_model", "sharp", "speed",
                                          "fb_t", "acc_t") if c in feat.columns])
    # MERRA-2 best fit of each tracked vector (ML labels only)
    mf = sorted((C.CASEROOT / "merra2" / case / "M2I3NPASM").glob(f"MERRA2_*.inst3_3d_asm_Np.{t0:%Y%m%d}.nc4"))[0]
    box = C.CASES4[case]["box"]
    with xr.open_dataset(mf) as d:
        d = d[["U", "V"]].sel(time=t0, method="nearest").sel(
            lev=slice(1000, 100), lat=slice(box["lat"][0] - 2, box["lat"][1] + 2),
            lon=slice(box["lon"][0] - 2, box["lon"][1] + 2)).load()
    U, Vv = F.nearest_cols(d["U"], la, lo_), F.nearest_cols(d["V"], la, lo_)
    for s in ("up", "lo"):
        pbf, _, sh = F.best_fit(feat[f"u_{s}"].values, feat[f"v_{s}"].values, U, Vv, d.lev.values)
        feat[f"pbf_{s}"], feat[f"sharp_{s}"] = pbf, sh
    return feat


def main():
    nw = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    for case in C.CASES4:
        A = pd.read_csv(C.OBS / f"jma_amv_{case}.csv", parse_dates=["cycle", "time"])
        n0 = len(A)
        A = A[A.typ.isin(FC.TARGET_TYPES)]
        A["t0"] = A.time.dt.floor("10min")
        A = A[(A.time - A.t0) < pd.Timedelta(minutes=1)]
        A["vid"] = np.arange(len(A))
        with Pool(nw) as pool:
            res = pool.map(task, [(case, t0, g) for t0, g in A.groupby("t0")])
        out = pd.concat([x for x in res if len(x)], ignore_index=True)
        (FC.DATA / case).mkdir(parents=True, exist_ok=True)
        out.to_csv(FC.DATA / case / "targets.csv", index=False)
        print(f"{case}: {n0} JMA AMVs, {len(A)} IR/VIS on a slot, {len(out)} with three images; "
              f"times {out.t0.dt.strftime('%H:%M').value_counts().sort_index().to_dict()}; "
              f"CLP {out.p_clp_top25.notna().mean():.1%}, EBBT {out.p_ebbt.notna().mean():.1%}", flush=True)


if __name__ == "__main__":
    main()
