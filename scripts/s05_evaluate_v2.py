# Stage 1b, step s05. Evaluation of the s04 grid (channel x pair method x TV-L1 setting x QC) against the JMA
# tracking, same vectors, same sondes, same rules as s03.
# Scores (TV-L1 and JMA on exactly the same vectors):
#   at the JMA height : RMSVD with the sonde wind at the JMA pressure (favours JMA, whose height is fitted partly to
#                       its own vector);
#   tracking-only     : RMSVD with each vector at its own best sonde level within +-100 hPa of the JMA height;
#   speed bias        : TV-L1 speed - sonde speed at the TV-L1 best level (tracking-only bias).
# Selection rule, fixed before the results were seen: for each layer group, the lowest tracking-only ratio
# TV-L1/JMA among the combinations with >= 70 % of vectors kept and |tracking-only speed bias| <= 1 m/s (so that
# smooth, slow flows cannot win). Groups: "upper" = JMA IR vectors (type 252) above 700 hPa; "low" = all JMA
# vectors below 700 hPa (mostly the visible type 242). Stability: leave-one-period-out with the same rule.
# Output: output/tables/s05_grid.csv, s05_lopo.csv, s05_selected.csv
import numpy as np
import pandas as pd

import config as C
import s03_evaluate as E
from s04_tvl1_v2 import GRID2, name2

METHODS = ("p1", "p2", "tri")
QCS = {"none": lambda d: np.ones(len(d), bool),
       "fb1": lambda d: (d.fb <= 1.0).values,
       "acc2": lambda d: (d.acc <= 2.0).values,
       "fb1_acc2": lambda d: ((d.fb <= 1.0) & (d.acc <= 2.0)).values}
MIN_KEEP, MAX_BIAS = 0.7, 1.0


def vectors():
    A = []
    for per in C.PERIODS:
        a = pd.read_csv(C.OBS / f"jma_amv_{per}.csv", parse_dates=["cycle", "time"])
        a["period"] = per
        A.append(a)
    A = pd.concat(A, ignore_index=True)
    A = A[A.time.dt.strftime("%H%M") == C.T0].reset_index(drop=True)
    A["vid"] = np.arange(len(A))
    return A


def metrics(g):
    """g has ut, vt (TV-L1), u, v (JMA), us, vs (sonde at JMA p), wi (sonde window row)."""
    if not len(g):
        return dict(N=0)
    wi = g.wi.values
    with np.errstate(all="ignore"):
        dt = np.hypot(g.ut.values[:, None] - E.USW[wi], g.vt.values[:, None] - E.VSW[wi])
        dj = np.hypot(g.u.values[:, None] - E.USW[wi], g.v.values[:, None] - E.VSW[wi])
    it = np.nanargmin(dt, 1)
    r = np.arange(len(g))
    bt, bj = dt[r, it], dj[r, np.nanargmin(dj, 1)]
    sp_bf = np.hypot(E.USW[wi][r, it], E.VSW[wi][r, it])
    rt = np.sqrt(np.mean((g.ut - g.us) ** 2 + (g.vt - g.vs) ** 2))
    rj = np.sqrt(np.mean((g.u - g.us) ** 2 + (g.v - g.vs) ** 2))
    tt, tj = np.sqrt(np.mean(bt ** 2)), np.sqrt(np.mean(bj ** 2))
    return dict(N=len(g), N_prof=g.profile.nunique(), RMSVD_TVL1=rt, RMSVD_JMA=rj, ratio=rt / rj,
                TRK_TVL1=tt, TRK_JMA=tj, ratio_trk=tt / tj,
                bias_trk=float(np.mean(np.hypot(g.ut, g.vt) - sp_bf)),
                bias_jmah=float(np.mean(np.hypot(g.ut, g.vt) - np.hypot(g.us, g.vs))),
                bias_JMA=float(np.mean(np.hypot(g.u, g.v) - np.hypot(g.us, g.vs))))


def boot(g, rng):
    wi = g.wi.values
    with np.errstate(all="ignore"):
        bt = np.nanmin(np.hypot(g.ut.values[:, None] - E.USW[wi], g.vt.values[:, None] - E.VSW[wi]), 1)
        bj = np.nanmin(np.hypot(g.u.values[:, None] - E.USW[wi], g.v.values[:, None] - E.VSW[wi]), 1)
    sq = pd.DataFrame({"t": (g.ut - g.us) ** 2 + (g.vt - g.vs) ** 2, "j": (g.u - g.us) ** 2 + (g.v - g.vs) ** 2,
                       "bt": bt ** 2, "bj": bj ** 2, "n": 1.0}).groupby(g.profile.values).sum()
    w = rng.multinomial(len(sq), np.full(len(sq), 1 / len(sq)), size=C.N_BOOT)
    S = w @ sq.values
    d1 = np.sqrt(S[:, 0] / S[:, 4]) - np.sqrt(S[:, 1] / S[:, 4])
    d2 = np.sqrt(S[:, 2] / S[:, 4]) - np.sqrt(S[:, 3] / S[:, 4])
    return dict(zip(["dRMSVD_lo", "dRMSVD_hi", "dTRK_lo", "dTRK_hi"],
                    [*np.percentile(d1, [2.5, 97.5]), *np.percentile(d2, [2.5, 97.5])]))


def groups(d):
    return {"upper": d[(d.typ == 252) & (d.p < 700)], "low": d[d.p >= 700]}


def pick(T):
    ok = T[(T.keep >= MIN_KEEP) & (T.bias_trk.abs() <= MAX_BIAS)]
    return ok.sort_values("ratio_trk").iloc[0] if len(ok) else None


def main():
    A = vectors()
    raob = pd.concat(pd.read_csv(C.OBS / f"raob_{p}.csv", parse_dates=["cycle", "launch"]) for p in C.PERIODS)
    us, vs, prof, E.USW, E.VSW = E.sonde_at_vectors(A, raob)
    A["us"], A["vs"], A["profile"], A["wi"] = us, vs, prof, np.arange(len(A))
    A = A[np.isfinite(A.us) & np.isfinite(A.vs)].reset_index(drop=True)
    print(f"{len(A)} JMA vectors at {C.T0} with a sonde wind; upper {len(groups(A)['upper'])}, "
          f"low {len(groups(A)['low'])}", flush=True)

    rows, cache = [], {}
    for c in GRID2:
        name = name2(c)
        f = pd.read_csv(C.INTER / f"v2_{name}.csv")
        d = A.merge(f, on="vid")
        for m in METHODS:
            dm = d.assign(ut=d[f"u_{m}"], vt=d[f"v_{m}"])
            for qn, qf in QCS.items():
                if m == "p2" and "acc" in qn:
                    continue                          # no step-to-step check for the direct 20-min flow
                keep = qf(dm)
                for gname, g in groups(dm).items():
                    k = keep[g.index.values]
                    for per in ["all"] + list(C.PERIODS):
                        gp = g[k] if per == "all" else g[k & (g.period == per).values]
                        n_all = len(g) if per == "all" else int((g.period == per).sum())
                        rows.append(dict(setting=name, **c, method=m, qc=qn, group=gname, period=per,
                                         keep=len(gp) / max(n_all, 1), **metrics(gp)))
                cache[(name, m, qn)] = (dm, keep)
    T = pd.DataFrame(rows)
    T.to_csv(C.TABLES / "s05_grid.csv", index=False)

    cols = ["setting", "method", "qc", "N", "keep", "N_prof", "RMSVD_TVL1", "RMSVD_JMA", "ratio",
            "TRK_TVL1", "TRK_JMA", "ratio_trk", "bias_trk", "bias_jmah", "bias_JMA"]
    rng = np.random.default_rng(C.SEED)
    sel, lopo = [], []
    for gname in ("upper", "low"):
        Tg = T[(T.group == gname) & (T.period == "all")]
        print(f"\n=== {gname}: best 8 by tracking-only ratio among keep >= {MIN_KEEP}, |bias_trk| <= {MAX_BIAS}")
        ok = Tg[(Tg.keep >= MIN_KEEP) & (Tg.bias_trk.abs() <= MAX_BIAS)].sort_values("ratio_trk")
        print(ok[cols].head(8).round(3).to_string(index=False))
        print(f"--- {gname}: best per channel without the bias rule (for reference)")
        for ch in ("B13", "B03"):
            x = Tg[(Tg.ch == ch) & (Tg.keep >= MIN_KEEP)].sort_values("ratio_trk")
            print(x[cols].head(2).round(3).to_string(index=False, header=(ch == "B13")))
        b = pick(Tg)
        if b is None:
            print(f"{gname}: no combination passes the rule")
            continue
        dm, keep = cache[(b.setting, b.method, b.qc)]
        g = groups(dm[keep])[gname]
        sel.append(dict(group=gname, setting=b.setting, method=b.method, qc=b.qc, keep=b.keep, **metrics(g),
                        **boot(g, rng)))
        for held in C.PERIODS:
            tr = T[(T.group == gname) & T.period.isin([p for p in C.PERIODS if p != held])]
            key = ["setting", "method", "qc"]
            agg = tr.groupby(key).apply(lambda x: pd.Series({
                "keep": np.average(x.keep, weights=x.N.clip(lower=1)),
                "bias_trk": np.average(x.bias_trk.fillna(0), weights=x.N.clip(lower=1)),
                "ratio_trk": np.sqrt(np.average(x.TRK_TVL1 ** 2, weights=x.N.clip(lower=1))) /
                np.sqrt(np.average(x.TRK_JMA ** 2, weights=x.N.clip(lower=1)))}), include_groups=False).reset_index()
            bb = pick(agg)
            te = T[(T.group == gname) & (T.period == held) & (T.setting == bb.setting) & (T.method == bb.method)
                   & (T.qc == bb.qc)].iloc[0]
            lopo.append(dict(group=gname, held_out=held, chosen=f"{bb.setting} {bb.method} {bb.qc}",
                             **{k: te[k] for k in cols[3:]}))
    S = pd.DataFrame(sel)
    S.to_csv(C.TABLES / "s05_selected.csv", index=False)
    L = pd.DataFrame(lopo)
    L.to_csv(C.TABLES / "s05_lopo.csv", index=False)
    pd.set_option("display.width", 250)
    print("\n=== Selected per group (95 % profile bootstrap of TV-L1 - JMA):")
    print(S.round(3).to_string(index=False))
    print("\n=== Leave-one-period-out:")
    print(L.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
