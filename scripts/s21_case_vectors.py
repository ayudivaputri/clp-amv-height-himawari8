# Stage 4, step s21 (HPC CPU, env "bufr"): frozen tracker and heights at the JMA targets of the test cases.
# Every JMA AMV whose time t0 has Himawari slots t0, t0+10, t0+20 min:
#   tracking (stage-1b selections, frozen): triplet TV-L1
#       upper : B13, pct, lambda 0.03, 7 scales x 10 warps, QC fb <= 1 m/s
#       lower : B03, pct, lambda 0.3, 5 scales x 5 warps,  QC acc <= 2 m/s
#   heights (no choice made on the cases; all reported):
#       CLP median / CLP top25 : JAXA CLP CLTH in a +-0.15 deg box (cloudy: CLTH > 0, CLTYPE 1-9, >= 5 px), as in the
#                                CLP rerun; km -> hPa with the MERRA-2 geopotential height profile
#       CNN  : thin cirrus (eps 0.2-0.9): semi-transparency-corrected cirrus temperature; lower layer: CNN B13 below;
#              otherwise B13 as opaque; temperature -> hPa with the MERRA-2 T profile (as s11)
#       EBBT : B13 (5 x 5 px mean) as opaque cloud, MERRA-2 T profile
# Output: S4DATA/{case}/vectors.csv
import sys
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd
import xarray as xr

import config as C
import s04_tvl1_v2 as S
import s11_dual_vectors as V
import synth as Y

UPPER = dict(ch="B13", norm="pct", lam=0.03, sc=7, wp=10)
LOWER = dict(ch="B03", norm="pct", lam=0.3, sc=5, wp=5)


def raw(case, t, var):
    with xr.open_dataset(C.case_himawari(case, t)) as d:
        return np.squeeze(d[var].values).astype(np.float32), d.latitude.values, d.longitude.values


def tri(imgs, c, r, q, mx, my):
    a, b, d = imgs
    f01, f12, f10 = S.flow(a, b, c), S.flow(b, d, c), S.flow(b, a, c)
    ax, ay = S.at(f01[..., 0], r, q), S.at(f01[..., 1], r, q)
    bx, by = S.at(f12[..., 0], r + ay, q + ax), S.at(f12[..., 1], r + ay, q + ax)
    rx, ry = S.at(f10[..., 0], r + ay, q + ax), S.at(f10[..., 1], r + ay, q + ax)
    return dict(u=(ax + bx) / 2 * mx, v=-(ay + by) / 2 * my, fb=np.hypot((ax + rx) * mx, (ay + ry) * my),
                acc=np.hypot((ax - bx) * mx, (ay - by) * my))


def merra(case, t, box):
    f = sorted((C.CASEROOT / "merra2" / case / "M2I3NPASM").glob(f"MERRA2_*.inst3_3d_asm_Np.{t:%Y%m%d}.nc4"))[0]
    with xr.open_dataset(f) as d:
        d = d[["T", "H"]].sel(time=t, method="nearest").sel(
            lev=slice(1000, 100), lat=slice(box["lat"][0] - 2, box["lat"][1] + 2),
            lon=slice(box["lon"][0] - 2, box["lon"][1] + 2)).load()
    return d["T"], d["H"]


def km_to_p(H, lat, lon, h_km):
    prof = H.sel(lat=xr.DataArray(lat), lon=xr.DataArray(lon), method="nearest").values.T / 1000.0
    p = H.lev.values
    out = np.full(len(h_km), np.nan)
    for i, (z, h) in enumerate(zip(prof, h_km)):
        ok = np.isfinite(z)
        if not np.isfinite(h) or ok.sum() < 3:
            continue
        o = np.argsort(z[ok])
        out[i] = np.exp(np.interp(h, z[ok][o], np.log(p[ok][o])))
    return out


def clp_stats(case, t, lat, lon):
    f = C.CLPROOT / C.CASES4[case]["clp"] / f"{t:%Y%m%d}" / f"{t:%H}" / \
        f"NC_H08_{t:%Y%m%d}_{t:%H%M}_L2CLP010_FLDK.02401_02401_CROP.nc"
    med, top = np.full(len(lat), np.nan), np.full(len(lat), np.nan)
    if not f.exists():
        return med, top
    with xr.open_dataset(f) as ds:
        ds = ds[["CLTH", "CLTYPE"]].load()
    h = C.CLP_BOX_HALF
    for i, (la, lo) in enumerate(zip(lat, lon)):
        sub = ds.sel(latitude=slice(la + h, la - h), longitude=slice(lo - h, lo + h))
        cth, typ = sub["CLTH"].values.ravel(), sub["CLTYPE"].values.ravel()
        ok = np.isfinite(cth) & (cth > 0) & np.isfinite(typ) & (typ >= 1) & (typ <= 9)
        if ok.sum() < C.CLP_MIN_PX:
            continue
        c = cth[ok]
        med[i] = np.median(c)
        top[i] = c[c >= np.percentile(c, 75)].mean()
    return med, top


def task(arg):
    case, t0, vec = arg
    ts = [t0 + pd.Timedelta(minutes=10 * k) for k in range(3)]
    if any(C.case_himawari(case, t) is None for t in ts):
        return pd.DataFrame()
    b13 = [raw(case, t, "tbb_13")[0] for t in ts]
    b03 = [raw(case, t, "albedo_03")[0] for t in ts]
    _, lat, lon = raw(case, t0, "tbb_13")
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
    up = tri([S.normalise(x, "B13", "pct") for x in b13], UPPER, r, q, mx, my)
    lo = tri([S.normalise(np.where(np.isfinite(x), x, 0), "B03", "pct") for x in b03], LOWER, r, q, mx, my)
    out = vec.copy()
    for k, v in up.items():
        out[f"{k}_up"] = v
    for k, v in lo.items():
        out[f"{k}_lo"] = v
    cnn = np.load(C.S4DATA / case / f"cnn_{t0:%Y%m%d_%H%M}.npy").astype(np.float32)
    sv = {"b13": b13[0], "eps": cnn[0], "t13b": cnn[1], "r03b": cnn[2]}
    for k, f in sv.items():
        out[k] = S.at(cv2.blur(np.where(np.isfinite(f), f, 300.0 if k == "b13" else 0.0).astype(np.float32),
                               (5, 5)), r, q)
    nu = Y.WAVENUM[Y.I13]
    e = np.clip(out.eps.values, 1e-3, 1.0)
    rad = (Y.planck(nu, out.b13.values.astype(np.float64))
           - (1 - e) * Y.planck(nu, out.t13b.values.astype(np.float64))) / e
    t_ci = np.where((out.eps >= 0.2) & (rad > 0), Y.inv_planck(nu, np.maximum(rad, 1e-12)), np.nan)
    T, H = merra(case, t0, C.CASES4[case]["box"])
    la, lo_ = out.lat.values, out.lon.values
    out["p_ebbt"] = V.height(T, la, lo_, out.b13.values, "top")
    p_ci = V.height(T, la, lo_, t_ci, "top")
    p_below = V.height(T, la, lo_, out.t13b.values, "bottom")
    thin = ((out.eps >= 0.2) & (out.eps < 0.9)).values
    low = (out.p >= 700).values                                      # JMA low-level target
    out["p_ci"], out["p_below"] = p_ci, p_below
    out["p_cnn"] = np.where(thin & ~low & np.isfinite(p_ci), p_ci,
                            np.where(low & (out.eps < 0.9).values & np.isfinite(p_below), p_below, out.p_ebbt))
    med, top = clp_stats(case, t0, la, lo_)
    out["p_clp_median"] = km_to_p(H, la, lo_, med)
    out["p_clp_top25"] = km_to_p(H, la, lo_, top)
    out["case"] = case
    return out


def main():
    nw = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    for case, cfg in C.CASES4.items():
        A = pd.read_csv(C.OBS / f"jma_amv_{case}.csv", parse_dates=["cycle", "time"])
        A["t0"] = A.time.dt.floor("10min")
        A = A[(A.time - A.t0) < pd.Timedelta(minutes=1)]               # stamped on a Himawari slot
        A["vid"] = np.arange(len(A))
        tasks = [(case, t0, g) for t0, g in A.groupby("t0")]
        with Pool(nw) as pool:
            res = pool.map(task, tasks)
        out = pd.concat([x for x in res if len(x)], ignore_index=True)
        out.to_csv(C.S4DATA / case / "vectors.csv", index=False)
        print(f"{case}: {len(A)} JMA AMVs on slots, {len(out)} tracked; times "
              f"{out.t0.dt.strftime('%H:%M').value_counts().sort_index().to_dict()}; "
              f"CLP height for {out.p_clp_median.notna().mean():.0%}", flush=True)


if __name__ == "__main__":
    main()
