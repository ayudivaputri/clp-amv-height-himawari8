# Stage 4, step s22 (HPC CPU, env "bufr"): evaluation on the test cases (Nanmadol 2022, Baiu 2018) with the frozen
# configuration. Same JMA targets for every product; QC of our tracker (upper fb <= 1, low acc <= 2) also applied to
# JMA, so all products are scored on exactly the same vectors (paired). Truth: nearest JMA sonde within 150 km,
# +-1.5 h, 1-hPa grid, no interpolation across gaps > 100 hPa (same rules as all stages).
# Products (vector + height):
#   JMA AMV                          : JMA u, v at the JMA height (operational reference)
#   JMA vector + {CLP median, CLP top25, CNN, EBBT} height : height-only test (question of the CLP rerun)
#   TV-L1 vector + JMA height        : tracker-only test (stage 1 protocol on the cases)
#   our AMV = TV-L1 vector + {CLP median, CLP top25, CNN, EBBT} height
# Groups: upper = JMA IR (type 252) above 700 hPa, tracked on B13; low = JMA below 700 hPa, tracked on B03.
# Main sample: vectors with every height available and a sonde wind at every one of them (strict pairing). Bootstrap by sonde profile (2000).
# Metrics: RMSVD at the assigned height, speed bias, median |p - best-fit p| (best sonde level for that vector over
# 100-1000 hPa), tracking-only RMSVD (best level within +-100 hPa of the assigned height).
# Output: output/tables/s22_cases.csv, s22_cases_scene.csv
import numpy as np
import pandas as pd

import config as C
import s03_evaluate as E

HEIGHTS = {"JMA": "p", "CLP median": "p_clp_median", "CLP top25": "p_clp_top25", "CNN": "p_cnn",
           "EBBT": "p_ebbt"}
G = E.GRID


def profiles(d, raob):
    profs = []
    for (sid, cyc), pr in raob.groupby(["sid", "cycle"]):
        ug, vg = E.profile_on_grid(pr)
        profs.append((f"{sid}_{cyc:%Y%m%d%H}", pr.launch.iloc[0], pr.lat.iloc[0], pr.lon.iloc[0], ug, vg))
    best, dist = np.full(len(d), -1), np.full(len(d), np.inf)
    for i, (_, launch, la, lo, _, _) in enumerate(profs):
        km = E.haversine_km(d.lat.values, d.lon.values, la, lo)
        dt = np.abs((d.time - launch).dt.total_seconds().values) / 3600.0
        ok = (km <= C.MAX_DIST_KM) & (dt <= C.MAX_DT_H) & (km < dist)
        best[ok], dist[ok] = i, km[ok]
    UG = np.array([profs[b][4] if b >= 0 else np.full(G.size, np.nan) for b in best])
    VG = np.array([profs[b][5] if b >= 0 else np.full(G.size, np.nan) for b in best])
    pid = np.array([profs[b][0] if b >= 0 else "" for b in best])
    return UG, VG, pid


def errors(u, v, p, UG, VG):
    k = np.clip(np.rint(p - C.P_GRID_TOP).astype(int), 0, G.size - 1)
    r = np.arange(len(u))
    us, vs = UG[r, k], VG[r, k]
    e2 = (u - us) ** 2 + (v - vs) ** 2
    with np.errstate(all="ignore"):
        d = np.hypot(u[:, None] - UG, v[:, None] - VG)
        dd = np.where(np.isfinite(d), d, np.inf)
        ibf = np.argmin(dd, 1)
        dp_bf = np.abs(p - G[ibf])
        win = np.abs(G[None, :] - p[:, None]) <= 100
        trk = np.min(np.where(win, dd, np.inf), 1)
    sb = np.hypot(u, v) - np.hypot(us, vs)
    return e2, sb, dp_bf, np.where(np.isfinite(trk), trk ** 2, np.nan)


def evaluate(d, UG, VG, pid, rng):
    prods = {"JMA AMV": ("u", "v", "p")}
    for h, col in HEIGHTS.items():
        if h != "JMA":
            prods[f"JMA vector + {h} height"] = ("u", "v", col)
    prods["TV-L1 vector + JMA height"] = ("ut", "vt", "p")
    for h, col in HEIGHTS.items():
        if h != "JMA":
            prods[f"our AMV: TV-L1 + {h} height"] = ("ut", "vt", col)
    res = {name: errors(d[cu].values, d[cv].values, d[cp].values, UG, VG) for name, (cu, cv, cp) in prods.items()}
    ok = np.all([np.isfinite(r[0]) for r in res.values()], 0)       # sonde wind at every product's height
    pid = pid[ok]
    E2 = {}
    rows = []
    for name, (e2, sb, dp, t2) in res.items():
        e2, sb, dp, t2 = e2[ok], sb[ok], dp[ok], t2[ok]
        E2[name] = e2
        rows.append(dict(product=name, N=int(ok.sum()), N_prof=len(set(pid)), RMSVD=np.sqrt(np.mean(e2)),
                         bias_speed=np.mean(sb), median_abs_dp_bf=np.median(dp), TRK=np.sqrt(np.nanmean(t2))))
    agg = pd.DataFrame(E2).groupby(pid).sum()
    cnt = pd.Series(1.0, index=range(len(pid))).groupby(pid).sum().reindex(agg.index).values
    w = rng.multinomial(len(agg), np.full(len(agg), 1 / len(agg)), size=C.N_BOOT)
    n = w @ cnt
    ref = np.sqrt((w @ agg["JMA AMV"].values) / n)
    for r in rows:
        if r["product"] != "JMA AMV":
            dd = np.sqrt((w @ agg[r["product"]].values) / n) - ref
            r["d_vs_JMA"] = r["RMSVD"] - rows[0]["RMSVD"]
            r["ci_lo"], r["ci_hi"] = np.percentile(dd, [2.5, 97.5])
    return rows


def main(vec="vectors.csv", prefix="s22"):
    rng = np.random.default_rng(C.SEED)
    out, out_sc = [], []
    for case in C.CASES4:
        d = pd.read_csv(C.S4DATA / case / vec, parse_dates=["cycle", "time", "t0"])
        raob = pd.read_csv(C.OBS / f"raob_{case}.csv", parse_dates=["cycle", "launch"])
        UG, VG, pid = profiles(d, raob)
        k = np.clip(np.rint(d.p.values - C.P_GRID_TOP).astype(int), 0, G.size - 1)
        has = (pid != "") & np.isfinite(UG[np.arange(len(d)), k])
        d, UG, VG, pid = d[has].reset_index(drop=True), UG[has], VG[has], pid[has]
        grp = {"upper": ((d.typ == 252) & (d.p < 700)).values, "low": (d.p >= 700).values}
        for g, gm in grp.items():
            sfx = "up" if g == "upper" else "lo"
            qc = (d.fb_up <= 1.0).values if g == "upper" else (d.acc_lo <= 2.0).values
            allh = np.all([np.isfinite(d[c]).values for c in HEIGHTS.values()], 0)
            for sample, m in (("all heights available, QC", gm & qc & allh), ("all heights available, no QC", gm & allh)):
                x = d[m].assign(ut=d[f"u_{sfx}"][m], vt=d[f"v_{sfx}"][m])
                if len(x) < 20:
                    out.append(dict(case=case, group=g, sample=sample, N=len(x)))
                    continue
                for r in evaluate(x.reset_index(drop=True), UG[m], VG[m], pid[m], rng):
                    out.append(dict(case=case, group=g, sample=sample, keep_qc=(gm & qc).sum() / max(gm.sum(), 1),
                                    **r))
                if sample.endswith(", QC"):
                    for sc, sm in (("thin cirrus (CNN eps 0.2-0.9)", (x.eps >= 0.2) & (x.eps < 0.9)),
                                   ("other", ~((x.eps >= 0.2) & (x.eps < 0.9)))):
                        sm = sm.values
                        if sm.sum() < 20:
                            out_sc.append(dict(case=case, group=g, scene=sc, N=int(sm.sum())))
                            continue
                        xs = x[sm].reset_index(drop=True)
                        for r in evaluate(xs, UG[m][sm], VG[m][sm], pid[m][sm], rng):
                            out_sc.append(dict(case=case, group=g, scene=sc, **r))
    T, S = pd.DataFrame(out), pd.DataFrame(out_sc)
    T.to_csv(C.TABLES / f"{prefix}_cases.csv", index=False)
    S.to_csv(C.TABLES / f"{prefix}_cases_scene.csv", index=False)
    pd.set_option("display.width", 250)
    cols = ["case", "group", "sample", "product", "N", "N_prof", "RMSVD", "ci_lo", "ci_hi", "bias_speed",
            "median_abs_dp_bf", "TRK"]
    print(T[[c for c in cols if c in T]].round(2).to_string(index=False))
    print(S[[c for c in ["case", "group", "scene", "product", "N", "RMSVD", "ci_lo", "ci_hi", "median_abs_dp_bf"]
             if c in S]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
