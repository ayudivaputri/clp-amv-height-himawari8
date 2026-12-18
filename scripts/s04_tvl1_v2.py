# Stage 1b, step s04 (HPC, env "bufr"). Second TV-L1 grid after stage 1 (s02/s03) showed: default settings
# reproduce the reviewer's ~12 m/s, tuned B13 tracking is close to JMA only in the high layer, too slow by ~3 m/s,
# and poor for low cloud. Changes tested here, on 2021 only:
#   channel : B13 (10.4 um) and B03 (0.64 um visible, the JMA channel for low-level AMVs in daytime)
#   pairs   : "p1"  00:10 -> 00:20 (as stage 1)
#             "p2"  00:10 -> 00:30, displacement / 2 (20-min interval, larger shifts, less noise per m/s)
#             "tri" 00:10 -> 00:20 at x and 00:20 -> 00:30 at x + f1, averaged (JMA-like triplet); the difference
#                   of the two steps is kept as a consistency check
#   flow    : normalisation fixed / pct, lambda, pyramid step 0.5 with 5 scales x 5 warps or 7 scales x 10 warps
# Forward/backward consistency (00:20 -> 00:10) is kept for p1 and tri. Flow sampled bilinearly at every JMA AMV
# stamped 00:10 UTC. Output: output/intermediate/v2_{setting}.csv
# Usage: python s04_tvl1_v2.py [n_workers]
import itertools
import sys
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd
import xarray as xr

import config as C

R_EARTH = 6371.0e3
CHANNELS = {"B13": "tbb_13", "B03": "albedo_03"}
SLOTS = ("0010", "0020", "0030")
GRID2 = [dict(ch=ch, norm=n, lam=l, sc=sc, wp=wp)
         for ch, n, l, (sc, wp) in itertools.product(CHANNELS, ("fixed", "pct"), (0.03, 0.08, 0.15, 0.3),
                                                     ((5, 5), (7, 10)))]


def name2(c):
    return f"{c['ch']}_{c['norm']}_l{c['lam']}_s{c['sc']}w{c['wp']}"


def load(day, hhmm, var):
    f = C.HIMAWARI / f"{day:%Y%m%d}" / f"NC_H08_{day:%Y%m%d}_{hhmm}_R21_HSD.nc"
    with xr.open_dataset(f) as d:
        return d[var].values.astype(np.float32), d.latitude.values, d.longitude.values


def normalise(x, ch, how):
    if ch == "B13":
        x = np.where(np.isfinite(x), x, 300.0)
        if how == "fixed":
            y = (300.0 - x) / 110.0
        else:
            lo, hi = np.percentile(x, [2, 98])
            y = (hi - x) / max(hi - lo, 1e-3)
    else:                                   # albedo: bright cloud = high value already
        x = np.where(np.isfinite(x), x, 0.0)
        if how == "fixed":
            y = x / 1.1
        else:
            lo, hi = np.percentile(x, [2, 98])
            y = (x - lo) / max(hi - lo, 1e-3)
    return np.clip(y, 0, 1).astype(np.float32)


def flow(a, b, c):
    cv2.setNumThreads(1)
    of = cv2.optflow.DualTVL1OpticalFlow_create(lambda_=c["lam"], scaleStep=0.5, nscales=c["sc"],
                                                warps=c["wp"])
    return of.calc(a, b, None)


def at(field, r, q):
    return cv2.remap(field, q.astype(np.float32).reshape(-1, 1), r.astype(np.float32).reshape(-1, 1),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel()


def run(task):
    ci, day, vec = task
    c = GRID2[ci]
    imgs = []
    for s in SLOTS:
        x, lat, lon = load(day, s, CHANNELS[c["ch"]])
        imgs.append(normalise(x, c["ch"], c["norm"]))
    f01 = flow(imgs[0], imgs[1], c)
    f10 = flow(imgs[1], imgs[0], c)
    f12 = flow(imgs[1], imgs[2], c)
    f02 = flow(imgs[0], imgs[2], c)
    ny, nx = imgs[0].shape
    dlat, dlon = abs(lat[1] - lat[0]), abs(lon[1] - lon[0])
    if not len(vec):
        return ci, pd.DataFrame()
    r = (lat[0] - vec.lat.values) / dlat * np.sign(lat[0] - lat[-1])
    q = (vec.lon.values - lon[0]) / dlon
    ok = (r >= C.MARGIN_PX) & (r <= ny - 1 - C.MARGIN_PX) & (q >= C.MARGIN_PX) & (q <= nx - 1 - C.MARGIN_PX)
    v = vec[ok][["vid"]].copy()
    r, q = r[ok], q[ok]
    mx = np.cos(np.radians(vec[ok].lat.values)) * np.radians(dlon) * R_EARTH / C.DT_S
    my = np.radians(dlat) * R_EARTH / C.DT_S
    ax, ay = at(f01[..., 0], r, q), at(f01[..., 1], r, q)                 # step 1 (px / 10 min)
    bx, by = at(f12[..., 0], r + ay, q + ax), at(f12[..., 1], r + ay, q + ax)   # step 2 at the advected point
    cx, cy = at(f02[..., 0], r, q) / 2, at(f02[..., 1], r, q) / 2         # 20-min flow per 10 min
    rx, ry = at(f10[..., 0], r + ay, q + ax), at(f10[..., 1], r + ay, q + ax)
    fb = np.hypot((ax + rx) * mx, (ay + ry) * my)
    for m, (fx, fy) in {"p1": (ax, ay), "p2": (cx, cy), "tri": ((ax + bx) / 2, (ay + by) / 2)}.items():
        v[f"u_{m}"] = fx * mx
        v[f"v_{m}"] = -fy * my
    v["fb"] = fb                                                          # forward/backward, m/s
    v["acc"] = np.hypot((ax - bx) * mx, (ay - by) * my)                    # step-1 vs step-2 difference, m/s
    v["setting"] = name2(c)
    return ci, v


def main():
    nw = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    C.INTER.mkdir(parents=True, exist_ok=True)
    A = []
    for per in C.PERIODS:
        a = pd.read_csv(C.OBS / f"jma_amv_{per}.csv", parse_dates=["cycle", "time"])
        a["period"] = per
        A.append(a)
    A = pd.concat(A, ignore_index=True)
    A = A[A.time.dt.strftime("%H%M") == C.T0].reset_index(drop=True)
    A["vid"] = np.arange(len(A))                                          # same ids as s02 (same rows, same order)
    days = [d for per, (d0, d1) in C.PERIODS.items() for d in pd.date_range(d0, d1)]
    tasks = [(ci, d, A[A.time.dt.normalize() == d]) for ci in range(len(GRID2)) for d in days]
    print(f"{len(A)} JMA AMVs; {len(GRID2)} settings x {len(days)} days = {len(tasks)} runs (4 flows each)",
          flush=True)
    res = {ci: [] for ci in range(len(GRID2))}
    with Pool(nw) as pool:
        for i, (ci, v) in enumerate(pool.imap_unordered(run, tasks), 1):
            res[ci].append(v)
            if i % 50 == 0:
                print(f"  {i}/{len(tasks)} runs done", flush=True)
    for ci, vs in res.items():
        pd.concat(vs).sort_values("vid").to_csv(C.INTER / f"v2_{name2(GRID2[ci])}.csv", index=False)
    print("done", flush=True)


if __name__ == "__main__":
    main()
