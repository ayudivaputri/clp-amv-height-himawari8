# Stage 5, step s23 (HPC CPU, env "ml"): features and labels for the ML correction of the CLP height.
# Rows = the stage-4 vectors (JMA targets of the test cases, our TV-L1 vector; s21 vectors.csv).
# Features (satellite only; no NWP wind, no JMA height, no CALIPSO, no stage-2 CNN):
#   CLP in the +-0.15 deg box: cloudy fraction, CLTH median / top25 / p10 / p90 / std / min / max, CLTH at the target
#     pixel, CLOT median and at the pixel, CLTT median / min, CLER_23 median, CLTYPE fractions 1-9 and at the pixel,
#     CLP heights in hPa (median, top25; MERRA-2 geopotential) and the CLTT height (MERRA-2 temperature)
#   Himawari at the target (5 x 5 px mean): B08-B11, B13-B16 BT, B03 reflectance; B13 std (15 x 15 px); EBBT height
#   our vector: speed, forward/backward and step consistency; latitude; group (upper / low)
# Label: best-fit pressure of our vector against the MERRA-2 wind profile at the nearest grid column and time
#   (5-hPa grid in ln p, 100-1000 hPa). Used for training only where the fit is sharp (Salonen et al. 2015 style):
#   minimum vector difference < 4 m/s and every level farther than 100 hPa from it differs by > minimum + 2 m/s.
# Output: S4DATA/{case}/ml_table.csv
import sys
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd
import xarray as xr

import config as C

PG = np.arange(100.0, 1000.1, 5.0)
BANDS = ("tbb_08", "tbb_09", "tbb_10", "tbb_11", "tbb_13", "tbb_14", "tbb_15", "tbb_16", "albedo_03")


def nearest_cols(da, lat, lon):
    return da.sel(lat=xr.DataArray(lat), lon=xr.DataArray(lon), method="nearest").values.T   # (n, lev)


def t_to_p(T, p, target):
    """Pressure where the column temperature first equals target, searching down from the tropopause."""
    out = np.full(len(target), np.nan)
    for i, (t, x) in enumerate(zip(T, target)):
        ok = np.isfinite(t)
        if not np.isfinite(x) or ok.sum() < 3:
            continue
        pp, tt = p[ok], t[ok]
        sub = pp <= 400
        itp = np.where(sub)[0][np.argmin(tt[sub])]
        if x <= tt[itp]:
            out[i] = pp[itp]
            continue
        for j in range(itp, 0, -1):
            if min(tt[j - 1], tt[j]) <= x <= max(tt[j - 1], tt[j]):
                w = (x - tt[j]) / (tt[j - 1] - tt[j]) if tt[j - 1] != tt[j] else 0.0
                out[i] = np.exp(np.log(pp[j]) + w * (np.log(pp[j - 1]) - np.log(pp[j])))
                break
    return out


def z_to_p(Z, p, h_km):
    out = np.full(len(h_km), np.nan)
    for i, (z, h) in enumerate(zip(Z / 1000.0, h_km)):
        ok = np.isfinite(z)
        if np.isfinite(h) and ok.sum() >= 3:
            o = np.argsort(z[ok])
            out[i] = np.exp(np.interp(h, z[ok][o], np.log(p[ok][o])))
    return out


def best_fit(u, v, U, V, p):
    """Best-fit pressure of each vector against its model wind column; sharpness flag."""
    lp = np.log(p[::-1])
    pbf, dmin, sharp = np.full(len(u), np.nan), np.full(len(u), np.nan), np.zeros(len(u), bool)
    for i in range(len(u)):
        a, b = U[i][::-1], V[i][::-1]
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() < 5 or not np.isfinite(u[i]):
            continue
        ug = np.interp(np.log(PG), lp[ok], a[ok], left=np.nan, right=np.nan)
        vg = np.interp(np.log(PG), lp[ok], b[ok], left=np.nan, right=np.nan)
        d = np.hypot(u[i] - ug, v[i] - vg)
        if not np.isfinite(d).any():
            continue
        k = np.nanargmin(d)
        pbf[i], dmin[i] = PG[k], d[k]
        far = np.abs(PG - PG[k]) > 100
        sharp[i] = d[k] < 4.0 and np.all(~np.isfinite(d[far]) | (d[far] > d[k] + 2.0))
    return pbf, dmin, sharp


def task(arg):
    case, t0, g = arg
    g = g.reset_index(drop=True)
    out = pd.DataFrame(index=g.index)
    # Himawari
    with xr.open_dataset(C.case_himawari(case, t0)) as d:
        lat, lon = d.latitude.values, d.longitude.values
        dlat, dlon = abs(lat[1] - lat[0]), abs(lon[1] - lon[0])
        r = ((lat[0] - g.lat.values) / dlat * np.sign(lat[0] - lat[-1])).astype(np.float32)
        q = ((g.lon.values - lon[0]) / dlon).astype(np.float32)
        for b in BANDS:
            x = np.squeeze(d[b].values).astype(np.float32)
            x = np.where(np.isfinite(x), x, np.nanmedian(x))
            m = cv2.blur(x, (5, 5))
            out[b] = cv2.remap(m, q.reshape(-1, 1), r.reshape(-1, 1), cv2.INTER_LINEAR).ravel()
            if b == "tbb_13":
                m15 = cv2.blur(x, (15, 15))
                sd = np.sqrt(np.maximum(cv2.blur(x * x, (15, 15)) - m15 * m15, 0))
                out["b13_std15"] = cv2.remap(sd, q.reshape(-1, 1), r.reshape(-1, 1), cv2.INTER_LINEAR).ravel()
    # CLP
    f = C.CLPROOT / C.CASES4[case]["clp"] / f"{t0:%Y%m%d}" / f"{t0:%H}" / \
        f"NC_H08_{t0:%Y%m%d}_{t0:%H%M}_L2CLP010_FLDK.02401_02401_CROP.nc"
    rows = []
    if f.exists():
        with xr.open_dataset(f) as ds:
            ds = ds[["CLTH", "CLTT", "CLOT", "CLER_23", "CLTYPE"]].load()
        h = C.CLP_BOX_HALF
        for la, lo in zip(g.lat.values, g.lon.values):
            sub = ds.sel(latitude=slice(la + h, la - h), longitude=slice(lo - h, lo + h))
            pix = ds.sel(latitude=la, longitude=lo, method="nearest")
            cth, typ = sub.CLTH.values.ravel(), sub.CLTYPE.values.ravel()
            cld = np.isfinite(cth) & (cth > 0) & np.isfinite(typ) & (typ >= 1) & (typ <= 9)
            s = {"clp_npx": cth.size, "clp_frac": cld.mean() if cth.size else np.nan}
            if cld.sum() >= C.CLP_MIN_PX:
                c = cth[cld]
                q75 = np.percentile(c, 75)
                ott = sub.CLTT.values.ravel()[cld]
                oot = sub.CLOT.values.ravel()[cld]
                oer = sub.CLER_23.values.ravel()[cld]
                s.update(clth_median=np.median(c), clth_top25=c[c >= q75].mean(), clth_p10=np.percentile(c, 10),
                         clth_p90=np.percentile(c, 90), clth_std=c.std(), clth_min=c.min(), clth_max=c.max(),
                         cltt_median=np.nanmedian(np.where(ott > 0, ott, np.nan)),
                         cltt_min=np.nanmin(np.where(ott > 0, ott, np.nan)) if (ott > 0).any() else np.nan,
                         clot_median=np.nanmedian(np.where(oot >= 0, oot, np.nan)),
                         cler_median=np.nanmedian(np.where(oer > 0, oer, np.nan)))
                t = typ[cld].astype(int)
                for k in range(1, 10):
                    s[f"type{k}"] = float((t == k).mean())
            ph, pt = float(pix.CLTH), float(pix.CLTYPE)
            s.update(clth_pix=ph if ph > 0 else np.nan, type_pix=pt if 1 <= pt <= 9 else 0,
                     clot_pix=float(pix.CLOT) if float(pix.CLOT) >= 0 else np.nan)
            rows.append(s)
    clp = pd.DataFrame(rows, index=g.index) if rows else pd.DataFrame(index=g.index)
    out = pd.concat([out, clp], axis=1)
    # MERRA-2 columns
    mf = sorted((C.CASEROOT / "merra2" / case / "M2I3NPASM").glob(f"MERRA2_*.inst3_3d_asm_Np.{t0:%Y%m%d}.nc4"))[0]
    box = C.CASES4[case]["box"]
    with xr.open_dataset(mf) as d:
        d = d[["T", "H", "U", "V"]].sel(time=t0, method="nearest").sel(
            lev=slice(1000, 100), lat=slice(box["lat"][0] - 2, box["lat"][1] + 2),
            lon=slice(box["lon"][0] - 2, box["lon"][1] + 2)).load()
    p = d.lev.values
    T, Z = nearest_cols(d["T"], g.lat.values, g.lon.values), nearest_cols(d["H"], g.lat.values, g.lon.values)
    U, V = nearest_cols(d["U"], g.lat.values, g.lon.values), nearest_cols(d["V"], g.lat.values, g.lon.values)
    out["p_cltt"] = t_to_p(T, p, out.get("cltt_median", pd.Series(np.nan, index=g.index)).values)
    out["p_clp_median_f"] = z_to_p(Z, p, out.get("clth_median", pd.Series(np.nan, index=g.index)).values)
    out["p_clp_top25_f"] = z_to_p(Z, p, out.get("clth_top25", pd.Series(np.nan, index=g.index)).values)
    out["p_clp_pix"] = z_to_p(Z, p, out.get("clth_pix", pd.Series(np.nan, index=g.index)).values)
    upper = ((g.typ == 252) & (g.p < 700)).values
    low = (g.p >= 700).values
    ut = np.where(low, g.u_lo, g.u_up)
    vt = np.where(low, g.v_lo, g.v_up)
    out["grp_low"] = low.astype(int)
    out["in_group"] = upper | low
    out["speed"] = np.hypot(ut, vt)
    out["fb_t"] = np.where(low, g.fb_lo, g.fb_up)
    out["acc_t"] = np.where(low, g.acc_lo, g.acc_up)
    out["p_bf_model"], out["d_bf_model"], out["sharp"] = best_fit(ut, vt, U, V, p)
    return pd.concat([g, out.drop(columns=[c for c in out.columns if c in g.columns])], axis=1)


def main():
    nw = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    for case in C.CASES4:
        v = pd.read_csv(C.S4DATA / case / "vectors.csv", parse_dates=["cycle", "time", "t0"])
        with Pool(nw) as pool:
            res = pool.map(task, [(case, t0, g) for t0, g in v.groupby("t0")])
        t = pd.concat(res, ignore_index=True)
        t.to_csv(C.S4DATA / case / "ml_table.csv", index=False)
        ig = t[t.in_group]
        print(f"{case}: {len(t)} vectors, {len(ig)} in groups, sharp model best fit {ig.sharp.mean():.0%}, "
              f"CLP features {ig.clth_median.notna().mean():.0%}", flush=True)


if __name__ == "__main__":
    main()
