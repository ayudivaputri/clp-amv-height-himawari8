# Stage 3, step s11 (HPC CPU, env "bufr"): real 2021 dual-layer vectors from the CNN layers.
# Triplet TV-L1 (00:10 -> 00:20 -> 00:30), settings frozen from stage 1b, forward/backward (fb) and step
# consistency (acc), m/s:
#   upper_cnn   : CNN eps13 sequence, B13 upper setting (lambda 0.03, 7 scales x 10 warps; and lambda 0.08, 5 x 5)
#   upper_naive : observed B13, same settings (stage-1b single-layer tracker)
#   lower_cnn   : CNN B03-below sequence, B03 lower setting (lambda 0.3, 5 x 5)
#   lower_naive : observed B03, same setting
# Heights (00:10 image, 5 x 5 px means, MERRA-2 00 UTC temperature profile, nearest grid column):
#   cirrus temperature from the semi-transparent layer: B(Tci) = (B(B13obs) - (1 - eps) B(B13below)) / eps,
#     pressure = first level below the tropopause (coldest level 100-400 hPa) where T >= Tci
#   lower layer: B13 below, pressure = first level above the surface where T <= B13 below
#   naive (single-layer) height: observed B13 treated as opaque (EBBT), searched like the cirrus
# Sampled at (A) every JMA AMV stamped 00:10 and (B) an own grid every 10 px (0.2 deg), 20 px margin.
# Output: S3DATA/jmapos_{day}.csv, S3DATA/grid_{day}.csv
import sys
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd
import xarray as xr

import config as C
import s04_tvl1_v2 as S
import synth as Y

FIELDS = {
    "upper_cnn_l03": ("eps", dict(ch="B13", norm="pct", lam=0.03, sc=7, wp=10)),
    "upper_cnn_l08": ("eps", dict(ch="B13", norm="pct", lam=0.08, sc=5, wp=5)),
    "upper_naive_l03": ("b13", dict(ch="B13", norm="pct", lam=0.03, sc=7, wp=10)),
    "upper_naive_l08": ("b13", dict(ch="B13", norm="pct", lam=0.08, sc=5, wp=5)),
    "lower_cnn": ("r03b", dict(ch="B03", norm="pct", lam=0.3, sc=5, wp=5)),
    "lower_naive": ("b03", dict(ch="B03", norm="pct", lam=0.3, sc=5, wp=5)),
}
STEP = 10
LAT0, LON0, DLAT, DLON = 42.0, 128.0, 0.02, 0.02          # 2021 crop: latitude descending from 42 N


def pct(x):
    lo, hi = np.percentile(x, [2, 98])
    return np.clip((x - lo) / max(hi - lo, 1e-3), 0, 1).astype(np.float32)


def images(day, src):
    arr = np.load(C.S2SCENES / f"{day:%Y%m%d}.npy", mmap_mode="r")
    if src == "b13":
        return [S.normalise(np.asarray(arr[k, Y.I13], np.float32), "B13", "pct") for k in range(3)]
    if src == "b03":
        return [pct(np.asarray(arr[k, Y.I03], np.float32)) for k in range(3)]
    cnn = np.load(C.S3DATA / f"cnn_{day:%Y%m%d}.npy", mmap_mode="r")
    j = 0 if src == "eps" else 2
    return [pct(np.asarray(cnn[k, j], np.float32)) for k in range(3)]


def points(day, jma):
    ny, nx = 1101, 851
    r = ((LAT0 - jma.lat.values) / DLAT).astype(np.float32)
    q = ((jma.lon.values - LON0) / DLON).astype(np.float32)
    gr, gq = np.mgrid[C.MARGIN_PX:ny - C.MARGIN_PX:STEP, C.MARGIN_PX:nx - C.MARGIN_PX:STEP]
    return (r, q), (gr.ravel().astype(np.float32), gq.ravel().astype(np.float32))


def flow_task(task):
    day, name, jma = task
    src, c = FIELDS[name]
    a, b, d = images(day, src)
    f01, f12, f10 = S.flow(a, b, c), S.flow(b, d, c), S.flow(b, a, c)
    out = []
    for r, q in points(day, jma):
        lat = LAT0 - r * DLAT
        mx = np.cos(np.radians(lat)) * np.radians(DLON) * 6371.0e3 / C.DT_S
        my = np.radians(DLAT) * 6371.0e3 / C.DT_S
        ax, ay = S.at(f01[..., 0], r, q), S.at(f01[..., 1], r, q)
        bx, by = S.at(f12[..., 0], r + ay, q + ax), S.at(f12[..., 1], r + ay, q + ax)
        rx, ry = S.at(f10[..., 0], r + ay, q + ax), S.at(f10[..., 1], r + ay, q + ax)
        out.append(pd.DataFrame({f"u_{name}": (ax + bx) / 2 * mx, f"v_{name}": -(ay + by) / 2 * my,
                                 f"fb_{name}": np.hypot((ax + rx) * mx, (ay + ry) * my),
                                 f"acc_{name}": np.hypot((ax - bx) * mx, (ay - by) * my)}))
    return day, name, out


def merra_profile(day):
    per = [p for p, (d0, d1) in C.PERIODS.items() if pd.Timestamp(d0) <= day <= pd.Timestamp(d1)][0]
    f = C.RAW2021 / "merra2" / per / "M2I3NPASM" / f"MERRA2_401.inst3_3d_asm_Np.{day:%Y%m%d}.nc4"
    with xr.open_dataset(f) as d:
        t = d["T"].isel(time=0).sel(lev=slice(1000, 100), lat=slice(18, 44), lon=slice(126, 147)).load()
    return t                                                     # (lev, lat, lon), NaN below ground


def height(tt, lat, lon, target, mode):
    """Pressure (hPa) where the MERRA-2 column T equals target. mode 'top' = search down from the tropopause,
    'bottom' = search up from the surface."""
    prof = tt.sel(lat=xr.DataArray(lat), lon=xr.DataArray(lon), method="nearest").values.T   # (n, lev)
    p = tt.lev.values                                                                          # 1000 ... 100
    out = np.full(len(target), np.nan)
    for i, (T, x) in enumerate(zip(prof, target)):
        ok = np.isfinite(T)
        if not np.isfinite(x) or ok.sum() < 3:
            continue
        pp, TT = p[ok], T[ok]
        if mode == "top":
            sub = pp <= 400
            itp = np.where(sub)[0][np.argmin(TT[sub])]                 # tropopause index (pressure decreasing)
            if x <= TT[itp]:
                out[i] = pp[itp]
                continue
            for j in range(itp, 0, -1):                                 # towards higher pressure
                if TT[j - 1] >= x >= TT[j] or TT[j - 1] <= x <= TT[j]:
                    w = (x - TT[j]) / (TT[j - 1] - TT[j]) if TT[j - 1] != TT[j] else 0.0
                    out[i] = np.exp(np.log(pp[j]) + w * (np.log(pp[j - 1]) - np.log(pp[j])))
                    break
        else:
            if x >= TT[0]:
                continue                                                # warmer than the surface level: no cloud
            for j in range(1, len(pp)):
                if TT[j] <= x <= TT[j - 1]:
                    w = (TT[j - 1] - x) / (TT[j - 1] - TT[j]) if TT[j - 1] != TT[j] else 0.0
                    out[i] = np.exp(np.log(pp[j - 1]) + w * (np.log(pp[j]) - np.log(pp[j - 1])))
                    break
    return out


def scene_values(day, r, q):
    arr = np.load(C.S2SCENES / f"{day:%Y%m%d}.npy", mmap_mode="r")
    cnn = np.load(C.S3DATA / f"cnn_{day:%Y%m%d}.npy", mmap_mode="r")
    fields = {"b13": arr[0, Y.I13], "b03": arr[0, Y.I03], "eps": cnn[0, 0], "t13b": cnn[0, 1], "r03b": cnn[0, 2]}
    out = {}
    for k, f in fields.items():
        m = cv2.blur(np.asarray(f, np.float32), (5, 5))
        out[k] = S.at(m, r, q)
    nu = Y.WAVENUM[Y.I13]
    e = np.clip(out["eps"], 1e-3, 1.0)
    rad = (Y.planck(nu, out["b13"].astype(np.float64)) - (1 - e) * Y.planck(nu, out["t13b"].astype(np.float64))) / e
    out["t_ci"] = np.where((out["eps"] >= 0.2) & (rad > 0), Y.inv_planck(nu, rad), np.nan)
    return pd.DataFrame(out)


def main():
    nw = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    A = []
    for per in C.PERIODS:
        a = pd.read_csv(C.OBS / f"jma_amv_{per}.csv", parse_dates=["cycle", "time"])
        a["period"] = per
        A.append(a)
    A = pd.concat(A, ignore_index=True)
    A = A[A.time.dt.strftime("%H%M") == C.T0].reset_index(drop=True)
    A["vid"] = np.arange(len(A))
    days = [d for per, (d0, d1) in C.PERIODS.items() for d in pd.date_range(d0, d1)]
    jd = {d: A[A.time.dt.normalize() == d].reset_index(drop=True) for d in days}
    tasks = [(d, n, jd[d]) for d in days for n in FIELDS]
    res = {d: {} for d in days}
    with Pool(nw) as pool:
        for i, (d, n, out) in enumerate(pool.imap_unordered(flow_task, tasks), 1):
            res[d][n] = out
            if i % 12 == 0:
                print(f"  {i}/{len(tasks)} flow fields", flush=True)
    for d in days:
        tt = merra_profile(d)
        (jr, jq), (gr, gq) = points(d, jd[d])
        for tag, r, q, base in (("jmapos", jr, jq, jd[d]), ("grid", gr, gq, None)):
            sv = scene_values(d, r, q)
            lat, lon = LAT0 - r * DLAT, LON0 + q * DLON
            sv["p_ci"] = height(tt, lat, lon, sv.t_ci.values, "top")
            sv["p_below"] = height(tt, lat, lon, sv.t13b.values, "bottom")
            sv["p_naive"] = height(tt, lat, lon, sv.b13.values, "top")
            fl = pd.concat([res[d][n][0 if tag == "jmapos" else 1] for n in FIELDS], axis=1)
            if base is None:
                base = pd.DataFrame({"lat": lat, "lon": lon, "time": d + pd.Timedelta(minutes=10),
                                     "period": [p for p, (d0, d1) in C.PERIODS.items()
                                                if pd.Timestamp(d0) <= d <= pd.Timestamp(d1)][0]})
            ok = (r >= C.MARGIN_PX) & (r <= 1100 - C.MARGIN_PX) & (q >= C.MARGIN_PX) & (q <= 850 - C.MARGIN_PX)
            df = pd.concat([base.reset_index(drop=True), sv, fl], axis=1)[ok]
            df.to_csv(C.S3DATA / f"{tag}_{d:%Y%m%d}.csv", index=False)
        print(f"  {d:%Y-%m-%d}: heights done", flush=True)


if __name__ == "__main__":
    main()
