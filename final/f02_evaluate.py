# Final analysis, step f02 (HPC CPU, env "ml"): all comparisons of the paper on ONE paired sample per case.
#
# Sample (per case, fixed before looking at results):
#   JMA IR/VIS targets from f01 -> own layer decision (EBBT >= 700 hPa = low) -> QC of our tracker for that layer
#   -> CLP and EBBT heights available -> a radiosonde within 150 km / 1.5 h -> sonde wind at EVERY height used below.
#   The same vectors therefore enter every comparison; differences between rows are caused only by the vector or
#   the height that is swapped.
#
# Comparisons (each answers one question; reference = operational JMA AMV on the same targets):
#   A  Tracking  : JMA vector vs TV-L1 vector, both at the JMA height (only the motion differs)
#                  default TV-L1 (set-up of the rejected manuscript) vs TV-L1 tuned on 2021
#   B  Height    : JMA vector at the JMA height vs the same JMA vector at EBBT / CLP median / CLP top25 / CLP+ML
#                  (only the height differs)
#   C  Product   : our satellite-only AMV (tuned TV-L1, own layer decision, CLP+ML for upper cloud, EBBT for low
#                  cloud) vs JMA AMV; plus what happens when CLP+ML is replaced by raw CLP top25 or by EBBT
#   D  Strata    : C (and A, B) by JMA layer, by CLP scene type at the target pixel, by own layer
#   E  Sensitivity: layer threshold 650 / 750 hPa; without tracker QC
# CLP+ML: LightGBM trained on the other case only (Nanmadol -> Baiu, Baiu -> Nanmadol), on targets that our
#   decision calls upper, label = sharp MERRA-2 best-fit pressure of our upper vector. Sondes never enter training.
# Metrics: N, sonde profiles, RMSVD, mean vector difference (MVD), speed bias, NRMSVD (= RMSVD / mean sonde speed),
#   median |p - best-fit p| (best sonde level, 100-1000 hPa), tracking-only RMSVD (best sonde level within +-100 hPa
#   of the assigned height). Uncertainty: paired bootstrap by sonde profile (2000), 95 % interval of each contrast.
# Output: final/output/tables/*.csv and summary.md
import lightgbm as lgb
import numpy as np
import pandas as pd

import fconfig as FC
from fconfig import C
import s22_case_evaluate as EV
import s24_ml_clp_height as M

FEATS = [f for f in M.FEATURES if f != "grp_low"]          # JMA-free feature set

PRODUCTS = {   # name: (u, v, p, comparison block)
    "JMA AMV (operational)": ("u", "v", "p", "ref"),
    "TV-L1 default + JMA height": ("u_def", "v_def", "p", "A"),
    "TV-L1 tuned + JMA height": ("ut", "vt", "p", "A"),
    "JMA vector + EBBT height": ("u", "v", "p_ebbt", "B"),
    "JMA vector + CLP median height": ("u", "v", "p_clp_median", "B"),
    "JMA vector + CLP top25 height": ("u", "v", "p_clp_top25", "B"),
    "JMA vector + our height (CLP+ML upper, EBBT low)": ("u", "v", "p_own", "B"),
    "Our AMV (TV-L1, CLP+ML upper, EBBT low)": ("ut", "vt", "p_own", "C"),
    "Our AMV with raw CLP top25 (no ML)": ("ut", "vt", "p_own_raw", "C"),
    "Our AMV with EBBT only (no CLP)": ("ut", "vt", "p_ebbt", "C"),
}
REF = "JMA AMV (operational)"
CONTRASTS = [(k, REF) for k in PRODUCTS if k != REF] + [
    ("TV-L1 tuned + JMA height", "TV-L1 default + JMA height"),
    ("Our AMV (TV-L1, CLP+ML upper, EBBT low)", "Our AMV with raw CLP top25 (no ML)"),
    ("Our AMV (TV-L1, CLP+ML upper, EBBT low)", "Our AMV with EBBT only (no CLP)"),
]


def load(case):
    t = pd.read_csv(FC.DATA / case / "targets.csv", parse_dates=["cycle", "time", "t0"])
    return t[np.isfinite(t.p_ebbt)].reset_index(drop=True)


def add_vector_features(t, low):
    """Vector-quality features of the vector chosen by OUR layer decision (s23 derived them from the JMA layer)."""
    t = t.copy()
    t["speed"] = np.hypot(np.where(low, t.u_lo, t.u_up), np.where(low, t.v_lo, t.v_up))
    t["fb_t"] = np.where(low, t.fb_lo, t.fb_up)
    t["acc_t"] = np.where(low, t.acc_lo, t.acc_up)
    return t


def fit_ml(train, low_train):
    train = add_vector_features(train, low_train)
    m = ~low_train & train.sharp_up.astype(bool).values & np.isfinite(train.pbf_up.values)
    model = lgb.LGBMRegressor(**M.PARAMS).fit(train.loc[m, FEATS].astype(float), train.pbf_up.values[m])
    return model, int(m.sum())


def prepare(t, low, model):
    t = add_vector_features(t, low)
    p_ml = np.clip(model.predict(t[FEATS].astype(float)), 100, 1000)
    t["low_own"] = low
    t["ut"], t["vt"] = np.where(low, t.u_lo, t.u_up), np.where(low, t.v_lo, t.v_up)
    t["qc"] = np.where(low, t.acc_lo <= FC.QC_ACC_LO, t.fb_up <= FC.QC_FB_UP)
    t["p_own"] = np.where(low, t.p_ebbt, p_ml)
    t["p_own_raw"] = np.where(low, t.p_ebbt, t.p_clp_top25)
    t["p_clpml_raw"] = p_ml
    return t


def metrics(t, UG, VG, pid, rng, products=PRODUCTS):
    res = {k: EV.errors(t[cu].values.astype(float), t[cv].values.astype(float), t[cp].values.astype(float), UG, VG)
           for k, (cu, cv, cp, _) in products.items()}
    E2 = pd.DataFrame({k: r[0] for k, r in res.items()})
    agg = E2.groupby(pid).sum()
    cnt = pd.Series(1.0, index=range(len(pid))).groupby(pid).sum().reindex(agg.index).values
    w = rng.multinomial(len(agg), np.full(len(agg), 1 / len(agg)), size=C.N_BOOT)
    boot = {k: np.sqrt((w @ agg[k].values) / (w @ cnt)) for k in products}
    rows = []
    for k, (e2, sb, dp, t2) in res.items():
        u = t[products[k][0]].values.astype(float)
        v = t[products[k][1]].values.astype(float)
        ssp = np.hypot(u, v) - sb                              # sonde speed at the assigned height
        rmsvd = float(np.sqrt(e2.mean()))
        rows.append(dict(block=products[k][3], product=k, N=len(e2), N_prof=len(agg), RMSVD=rmsvd,
                         RMSVD_lo=np.percentile(boot[k], 2.5), RMSVD_hi=np.percentile(boot[k], 97.5),
                         MVD=float(np.sqrt(e2).mean()), bias_speed=float(sb.mean()),
                         NRMSVD=rmsvd / float(ssp.mean()), median_abs_dp_bf=float(np.median(dp)),
                         TRK=float(np.sqrt(np.nanmean(t2)))))
    con = []
    for a, b in CONTRASTS:
        if a in products and b in products:
            d = boot[a] - boot[b]
            con.append(dict(contrast=f"{a}  minus  {b}", d_RMSVD=float(np.sqrt(E2[a].mean()) - np.sqrt(E2[b].mean())),
                            ci_lo=np.percentile(d, 2.5), ci_hi=np.percentile(d, 97.5),
                            significant=bool(np.percentile(d, 2.5) > 0 or np.percentile(d, 97.5) < 0)))
    return rows, con


def sample(t, raob, use_qc=True):
    """Paired sample: sonde wind at every product height. Returns the reduced table, sonde grids, profile ids and a
    step-by-step count of the filtering."""
    steps = [("JMA IR/VIS targets with three images and EBBT", len(t))]
    m = t.qc.to_numpy(dtype=bool, copy=True) if use_qc else np.ones(len(t), bool)
    steps.append(("tracker QC passed" if use_qc else "no tracker QC", int(m.sum())))
    m &= np.isfinite(t.p_clp_top25.values) & np.isfinite(t.p_clp_median.values)
    steps.append(("CLP height available", int(m.sum())))
    t = t[m].reset_index(drop=True)
    UG, VG, pid = EV.profiles(t, raob)
    has = np.array(pid != "", copy=True)
    steps.append(("radiosonde within 150 km, 1.5 h", int(has.sum())))
    for k, (cu, cv, cp, _) in PRODUCTS.items():
        e2 = EV.errors(t[cu].values.astype(float), t[cv].values.astype(float), t[cp].values.astype(float), UG, VG)[0]
        has &= np.isfinite(e2) & np.isfinite(t[cp].values.astype(float))
    steps.append(("sonde wind at every height (paired sample)", int(has.sum())))
    return t[has].reset_index(drop=True), UG[has], VG[has], pid[has], steps


def strata(t):
    out = [("all", np.ones(len(t), bool))]
    for name, a, b in FC.LAYERS_JMA:
        out.append((f"JMA layer {name}", ((t.p >= a) & (t.p < b)).values))
    out.append(("own layer upper", ~t.low_own.values))
    out.append(("own layer low", t.low_own.values))
    ci = (t.type_pix == 1).values
    out.append(("CLP pixel cirrus (type 1, semi-transparent)", ci))
    out.append(("CLP pixel other cloud types", ~ci & (t.type_pix >= 1).values))
    return out


def main():
    rng = np.random.default_rng(C.SEED)
    FC.TAB.mkdir(parents=True, exist_ok=True)
    cases = list(C.CASES4)
    T = {c: load(c) for c in cases}
    R = {c: pd.read_csv(C.OBS / f"raob_{c}.csv", parse_dates=["cycle", "launch"]) for c in cases}
    main_rows, con_rows, step_rows, sens_rows, ml_rows, imp_rows, conf_rows = [], [], [], [], [], [], []
    for th in (FC.P_LOW,) + FC.P_LOW_SENS:
        low = {c: (T[c].p_ebbt >= th).values for c in cases}
        for train, test in ((cases[0], cases[1]), (cases[1], cases[0])):
            model, n_lab = fit_ml(T[train], low[train])
            t = prepare(T[test], low[test], model)
            jl = (t.p >= FC.P_LOW).values
            conf_rows.append(dict(threshold=th, case=test, N=len(t), own_low=int(low[test].sum()),
                                  own_low_jma_low=int((low[test] & jl).sum()),
                                  own_low_jma_upper=int((low[test] & ~jl).sum()),
                                  own_upper_jma_low=int((~low[test] & jl).sum()),
                                  own_upper_jma_upper=int((~low[test] & ~jl).sum())))
            for use_qc in ((True, False) if th == FC.P_LOW else (True,)):
                x, UG, VG, pid, steps = sample(t, R[test], use_qc)
                if th == FC.P_LOW and use_qc:
                    step_rows += [dict(case=test, step=s, N=n) for s, n in steps]
                    # ML check against the held-out model best fit (labels of the test case, never used to train)
                    te = x[~x.low_own & x.sharp_up.astype(bool) & np.isfinite(x.pbf_up)]
                    ml_rows.append(dict(train=train, test=test, N_train_labels=n_lab, N_test_labels=len(te),
                                        **{f"MAE_vs_bestfit_{h}": float(np.mean(np.abs(te[h] - te.pbf_up)))
                                           for h in ("p", "p_ebbt", "p_clp_median", "p_clp_top25", "p_clpml_raw")}))
                    imp_rows.append(pd.DataFrame({"train": train, "feature": FEATS,
                                                  "gain": model.booster_.feature_importance("gain")}))
                    for sname, sm in strata(x):
                        if sm.sum() < FC.MIN_N:
                            main_rows.append(dict(case=test, stratum=sname, N=int(sm.sum())))
                            continue
                        rows, con = metrics(x[sm].reset_index(drop=True), UG[sm], VG[sm], pid[sm], rng)
                        main_rows += [dict(case=test, stratum=sname, **r) for r in rows]
                        con_rows += [dict(case=test, stratum=sname, **r) for r in con]
                else:
                    rows, con = metrics(x, UG, VG, pid, rng)
                    tag = f"layer threshold {th:.0f} hPa" + ("" if use_qc else ", no tracker QC")
                    sens_rows += [dict(case=test, variant=tag, **r) for r in rows if r["block"] in ("ref", "C")]
                    sens_rows += [dict(case=test, variant=tag, block="contrast", product=c["contrast"],
                                       RMSVD=c["d_RMSVD"], RMSVD_lo=c["ci_lo"], RMSVD_hi=c["ci_hi"])
                                  for c in con if c["contrast"].startswith("Our AMV (TV-L1") and REF in c["contrast"]]
        print(f"threshold {th:.0f} hPa done", flush=True)
    out = {"results": pd.DataFrame(main_rows), "contrasts": pd.DataFrame(con_rows),
           "sample_steps": pd.DataFrame(step_rows), "sensitivity": pd.DataFrame(sens_rows),
           "ml_check": pd.DataFrame(ml_rows), "ml_importance": pd.concat(imp_rows),
           "layer_confusion": pd.DataFrame(conf_rows)}
    for k, v in out.items():
        v.to_csv(FC.TAB / f"{k}.csv", index=False)
    write_summary(out)


def md(df):
    try:
        return df.to_markdown(index=False)
    except ImportError:                       # tabulate not installed
        return "```\n" + df.to_string(index=False) + "\n```"


def fmt(df, cols):
    return md(df[[c for c in cols if c in df]].round(2))


def write_summary(o):
    r, c = o["results"], o["contrasts"]
    cols = ["product", "N", "N_prof", "RMSVD", "RMSVD_lo", "RMSVD_hi", "MVD", "bias_speed", "NRMSVD",
            "median_abs_dp_bf", "TRK"]
    L = ["# Paper CLP, final analysis (auto-generated by f02_evaluate.py)", ""]
    L += ["## Sample construction", "", md(o["sample_steps"]), ""]
    for case in r.case.unique():
        a = r[(r.case == case) & (r.stratum == "all")]
        for blk, title in (("A", "A. Tracking (JMA height for every vector)"),
                           ("B", "B. Height (JMA vector for every height)"),
                           ("C", "C. Satellite-only product vs JMA AMV")):
            L += [f"## {case}: {title}", "", fmt(a[a.block.isin(["ref", blk])], cols), ""]
        cc = c[(c.case == case) & (c.stratum == "all")]
        L += [f"## {case}: paired contrasts (RMSVD difference, 95 % bootstrap interval)", "",
              fmt(cc, ["contrast", "d_RMSVD", "ci_lo", "ci_hi", "significant"]), ""]
        s = r[(r.case == case) & (r.stratum != "all") & r["product"].isin(
            [REF, "Our AMV (TV-L1, CLP+ML upper, EBBT low)", "TV-L1 tuned + JMA height", "JMA vector + our height (CLP+ML upper, EBBT low)"])]
        L += [f"## {case}: strata", "", fmt(s, ["stratum"] + cols[:6] + ["bias_speed"]), ""]
    L += ["## Sensitivity", "", fmt(o["sensitivity"], ["case", "variant", "product", "N", "RMSVD", "RMSVD_lo",
                                                       "RMSVD_hi"]), ""]
    L += ["## Layer decision vs JMA layer", "", md(o["layer_confusion"]), ""]
    L += ["## CLP+ML model check (held-out case, MAE vs MERRA-2 best fit, hPa)", "",
          md(o["ml_check"].round(1)), ""]
    top = o["ml_importance"].sort_values("gain", ascending=False).groupby("train").head(8)
    L += ["## CLP+ML top features", "", md(top.round(0)), ""]
    (FC.TAB / "summary.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    main()
