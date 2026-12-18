# Stage 1, step s03. Go/no-go test of the single-layer TV-L1 tracking against the operational JMA tracking.
# Same JMA vectors, same position, same height (the JMA pressure); only u, v differ:
#   JMA   : operational u, v from PREPBUFR
#   TV-L1 : B13 flow 00:10 -> 00:20 at the vector position (pixel or 5 x 5 px mean), optional forward/backward QC
# Both are compared with the radiosonde wind at the JMA pressure (nearest JMA sonde within 150 km, +-1.5 h,
# 1-hPa grid, no interpolation across gaps > 100 hPa). With a QC, JMA is scored on exactly the same vectors.
# The tracer is B13, so the main sample is the IR vectors (JMA types 252 IR/VIS and 242 IR/VIS low); WV vectors
# are reported separately for information only.
# Two scores per vector set:
#   at the JMA height : favours JMA, because JMA picks its height partly by fitting its own vector to the NWP wind;
#   tracking-only     : each vector at its own best-fit sonde level within +-100 hPa of the JMA height (same rule for
#                       both, so the height choice no longer favours one tracker). Selection uses this score.
# Selection: the setting with the lowest pooled tracking-only ratio RMSVD(TV-L1)/RMSVD(JMA) on the IR sample with
# >= 70 % of the vectors kept; stability by leave-one-period-out (choose on two periods, score the third).
# Output: output/tables/s03_grid.csv, s03_lopo.csv, s03_selected.csv
import numpy as np
import pandas as pd

import config as C

GRID = np.arange(C.P_GRID_TOP, C.P_GRID_BOT + 1.0, 1.0)
IR = ("IR/VIS", "IR/VIS low")
MIN_KEEP = 0.7
BF_HALF = 100                       # hPa window around the JMA height for the tracking-only score
USW = VSW = None                    # sonde u, v in that window, one row per vector (row index = column "wi")


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def profile_on_grid(prof):
    prof = prof.groupby("p", as_index=False)[["u", "v"]].mean().sort_values("p")
    p, u, v = prof.p.values, prof.u.values, prof.v.values
    ug = np.full(GRID.size, np.nan)
    vg = np.full(GRID.size, np.nan)
    if p.size < 2:
        return ug, vg
    ok = (GRID >= p[0]) & (GRID <= p[-1])
    ug[ok] = np.interp(np.log(GRID[ok]), np.log(p), u)
    vg[ok] = np.interp(np.log(GRID[ok]), np.log(p), v)
    idx = np.searchsorted(p, GRID[ok])
    gap = p[np.clip(idx, 1, p.size - 1)] - p[np.clip(idx - 1, 0, p.size - 2)]
    bad = np.where(ok)[0][gap > C.MAX_SONDE_GAP_HPA]
    ug[bad] = vg[bad] = np.nan
    return ug, vg


def sonde_at_vectors(a, raob):
    """Sonde u, v at the JMA pressure of each vector; profile id for the bootstrap."""
    profs = []
    for (sid, cyc), pr in raob.groupby(["sid", "cycle"]):
        ug, vg = profile_on_grid(pr)
        profs.append((f"{sid}_{cyc:%Y%m%d%H}", pr.launch.iloc[0], pr.lat.iloc[0], pr.lon.iloc[0], ug, vg))
    best = np.full(len(a), -1)
    dist = np.full(len(a), np.inf)
    for i, (_, launch, la, lo, _, _) in enumerate(profs):
        d = haversine_km(a.lat.values, a.lon.values, la, lo)
        dt = np.abs((a.time - launch).dt.total_seconds().values) / 3600.0
        ok = (d <= C.MAX_DIST_KM) & (dt <= C.MAX_DT_H) & (d < dist)
        best[ok], dist[ok] = i, d[ok]
    k = np.clip(np.rint(a.p.values - C.P_GRID_TOP).astype(int), 0, GRID.size - 1)
    us = np.array([profs[b][4][kk] if b >= 0 else np.nan for b, kk in zip(best, k)])
    vs = np.array([profs[b][5][kk] if b >= 0 else np.nan for b, kk in zip(best, k)])
    prof = np.array([profs[b][0] if b >= 0 else "" for b in best])
    off = np.arange(-BF_HALF, BF_HALF + 1)
    kk = np.clip(k[:, None] + off[None, :], 0, GRID.size - 1)
    inside = (k[:, None] + off[None, :] >= 0) & (k[:, None] + off[None, :] < GRID.size)
    UG = np.array([profs[b][4] if b >= 0 else np.full(GRID.size, np.nan) for b in best])
    VG = np.array([profs[b][5] if b >= 0 else np.full(GRID.size, np.nan) for b in best])
    r = np.arange(len(a))[:, None]
    usw = np.where(inside, UG[r, kk], np.nan)
    vsw = np.where(inside, VG[r, kk], np.nan)
    return us, vs, prof, usw, vsw


def rmsvd(du, dv):
    return float(np.sqrt(np.mean(du ** 2 + dv ** 2))) if len(du) else np.nan


def score(d, h, fb):
    """RMSVD of TV-L1 and JMA on the vectors kept by the QC."""
    keep = np.ones(len(d), bool) if fb is None else (d[f"fb_h{h}"] <= fb).values
    g = d[keep]
    r_t = rmsvd(g[f"u_h{h}"] - g.us, g[f"v_h{h}"] - g.vs)
    r_j = rmsvd(g.u - g.us, g.v - g.vs)
    wi = g.wi.values
    with np.errstate(all="ignore"):
        bt = np.nanmin(np.hypot(g[f"u_h{h}"].values[:, None] - USW[wi], g[f"v_h{h}"].values[:, None] - VSW[wi]), 1)
        bj = np.nanmin(np.hypot(g.u.values[:, None] - USW[wi], g.v.values[:, None] - VSW[wi]), 1)
    b_t, b_j = float(np.sqrt(np.mean(bt ** 2))), float(np.sqrt(np.mean(bj ** 2)))
    return dict(N=len(g), keep=keep.mean() if len(d) else np.nan, N_prof=g.profile.nunique(),
                RMSVD_TVL1=r_t, RMSVD_JMA=r_j, ratio=r_t / r_j if r_j else np.nan,
                TRK_TVL1=b_t, TRK_JMA=b_j, ratio_trk=b_t / b_j if b_j else np.nan,
                bias_TVL1=float(np.mean(np.hypot(g[f"u_h{h}"], g[f"v_h{h}"]) - np.hypot(g.us, g.vs))),
                bias_JMA=float(np.mean(np.hypot(g.u, g.v) - np.hypot(g.us, g.vs)))), keep


def boot_diff(g, h, rng):
    """95 % intervals of RMSVD(TV-L1) - RMSVD(JMA), at the JMA height and tracking-only, resampling profiles."""
    wi = g.wi.values
    with np.errstate(all="ignore"):
        bt = np.nanmin(np.hypot(g[f"u_h{h}"].values[:, None] - USW[wi], g[f"v_h{h}"].values[:, None] - VSW[wi]), 1)
        bj = np.nanmin(np.hypot(g.u.values[:, None] - USW[wi], g.v.values[:, None] - VSW[wi]), 1)
    sq = pd.DataFrame({"t": (g[f"u_h{h}"] - g.us) ** 2 + (g[f"v_h{h}"] - g.vs) ** 2,
                       "j": (g.u - g.us) ** 2 + (g.v - g.vs) ** 2, "bt": bt ** 2, "bj": bj ** 2, "n": 1.0})
    agg = sq.groupby(g.profile.values).sum()
    w = rng.multinomial(len(agg), np.full(len(agg), 1 / len(agg)), size=C.N_BOOT)
    S = w @ agg.values
    n = S[:, 4]
    d1 = np.sqrt(S[:, 0] / n) - np.sqrt(S[:, 1] / n)
    d2 = np.sqrt(S[:, 2] / n) - np.sqrt(S[:, 3] / n)
    return (*np.percentile(d1, [2.5, 97.5]), *np.percentile(d2, [2.5, 97.5]))


def main():
    global USW, VSW
    C.TABLES.mkdir(parents=True, exist_ok=True)
    raob = pd.concat(pd.read_csv(C.OBS / f"raob_{p}.csv", parse_dates=["cycle", "launch"]) for p in C.PERIODS)
    rows, data = [], {}
    for c in C.GRID:
        name = C.cfg_name(c)
        d = pd.read_csv(C.INTER / f"tvl1_{name}.csv", parse_dates=["cycle", "time"])
        if name == C.cfg_name(C.GRID[0]):
            us, vs, prof, USW, VSW = sonde_at_vectors(d, raob)
            sonde = pd.DataFrame({"vid": d.vid.values, "us": us, "vs": vs, "profile": prof, "wi": np.arange(len(d))})
        d = d.merge(sonde, on="vid")
        d = d[np.isfinite(d.us) & np.isfinite(d.vs)].reset_index(drop=True)
        d["layer"] = pd.cut(d.p, [l[1] for l in C.LAYERS] + [C.LAYERS[-1][2]], labels=[l[0] for l in C.LAYERS],
                            right=False)
        data[name] = d
        for h in C.SAMPLE_HALF_PX:
            for fb in C.FB_MAX:
                for sample, g in [("IR", d[d.channel.isin(IR)]), ("WV", d[d.channel == "WV"])]:
                    for per in ["all"] + list(C.PERIODS):
                        gp = g if per == "all" else g[g.period == per]
                        s, _ = score(gp, h, fb)
                        rows.append(dict(setting=name, **c, half_px=h, fb_max=fb, sample=sample, period=per, **s))
    T = pd.DataFrame(rows)
    T.to_csv(C.TABLES / "s03_grid.csv", index=False)

    ir = T[(T["sample"] == "IR") & (T.keep >= MIN_KEEP)]
    key = ["setting", "half_px", "fb_max"]
    pooled = ir[ir.period == "all"].sort_values("ratio_trk")
    best = pooled.iloc[0]
    print("Top settings, IR sample, all 2021 periods (TV-L1 and JMA on the same vectors, at the JMA height):")
    cols = key + ["N", "keep", "N_prof", "RMSVD_TVL1", "RMSVD_JMA", "ratio", "TRK_TVL1", "TRK_JMA", "ratio_trk",
                  "bias_TVL1", "bias_JMA"]
    print(pooled[cols].head(12).round(3).to_string(index=False))
    print("\nDefault-like settings for reference:")
    ref = pooled[pooled.setting.isin(["minmax_l0.15_s0.8", "fixed_l0.15_s0.8", "pct_l0.15_s0.8"])
                 & pooled.fb_max.isna()]
    print(ref[cols].round(3).to_string(index=False))

    # leave-one-period-out
    lopo = []
    for held in C.PERIODS:
        tr = ir[ir.period.isin([p for p in C.PERIODS if p != held])]
        tr = tr[tr.groupby(key, dropna=False).period.transform("count") == len(C.PERIODS) - 1]
        agg = tr.groupby(key, dropna=False).apply(
            lambda x: np.sqrt(np.average(x.TRK_TVL1 ** 2, weights=x.N)) /
            np.sqrt(np.average(x.TRK_JMA ** 2, weights=x.N)), include_groups=False).sort_values()
        sel = agg.index[0]
        allir = T[(T["sample"] == "IR")]
        te = allir[(allir.period == held) & (allir.setting == sel[0]) & (allir.half_px == sel[1]) &
                   ((allir.fb_max == sel[2]) | (allir.fb_max.isna() & pd.isna(sel[2])))].iloc[0]
        lopo.append(dict(held_out=held, chosen=f"{sel[0]} h{sel[1]} fb{sel[2]}", N=te.N, keep=te.keep,
                         RMSVD_TVL1=te.RMSVD_TVL1, RMSVD_JMA=te.RMSVD_JMA, ratio=te.ratio,
                         TRK_TVL1=te.TRK_TVL1, TRK_JMA=te.TRK_JMA, ratio_trk=te.ratio_trk))
    L = pd.DataFrame(lopo)
    L.to_csv(C.TABLES / "s03_lopo.csv", index=False)
    print("\nLeave-one-period-out (chosen on two periods, scored on the third):")
    print(L.round(3).to_string(index=False))

    # selected setting: per layer, per channel, bootstrap interval of the difference
    rng = np.random.default_rng(C.SEED)
    d = data[best.setting]
    h, fb = int(best.half_px), (None if pd.isna(best.fb_max) else best.fb_max)
    _, keep = score(d, h, fb)
    d = d[keep]
    sel = []
    for lab, g in [("IR all", d[d.channel.isin(IR)])] + \
                  [(f"IR {l}", d[d.channel.isin(IR) & (d.layer == l)]) for l, _, _ in C.LAYERS] + \
                  [("WV all", d[d.channel == "WV"])]:
        if len(g) < 20:
            continue
        s, _ = score(g, h, None)
        lo, hi, tlo, thi = boot_diff(g, h, rng)
        sel.append(dict(group=lab, **s, dRMSVD_lo=lo, dRMSVD_hi=hi, dTRK_lo=tlo, dTRK_hi=thi))
    S = pd.DataFrame(sel)
    S.insert(0, "setting", f"{best.setting} h{h} fb{fb}")
    S.to_csv(C.TABLES / "s03_selected.csv", index=False)
    print(f"\nSelected: {best.setting}, half_px {h}, fb_max {fb}. TV-L1 - JMA RMSVD with 95 % profile bootstrap:")
    print(S.drop(columns=["setting"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
