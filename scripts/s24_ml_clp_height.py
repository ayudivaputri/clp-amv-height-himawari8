# Stage 5, step s24 (HPC CPU, env "ml"): ML correction of the CLP height, trained on one case and tested on the
# other (Nanmadol 2022 -> Baiu 2018 and Baiu 2018 -> Nanmadol 2022). CLP for the 2021 tuning periods cannot be
# downloaded (JAXA P-Tree offline), so cross-case training is the only option; nothing is tuned on the test case.
#   model : LightGBM, L1 loss (median), fixed hyper-parameters chosen before the run
#   label : sharp MERRA-2 best-fit pressure of our vector (s23); sondes are never used for training
#   baseline correction: CLP top25 + the median offset (best fit - CLP top25) per group on the training case
# Evaluation on the test case with s22 (same targets, paired, sondes): JMA height, CLP median, CLP top25,
# CLP + offset, CLP + ML, EBBT; for the JMA vector (height-only test) and our TV-L1 vector.
# Output: output/tables/s24_cases.csv, s24_cases_scene.csv, s24_model_check.csv, s24_importance.csv;
#         S4DATA/{case}/vectors_ml.csv
import os

import lightgbm as lgb
import numpy as np
import pandas as pd

import config as C
import s22_case_evaluate as EV

FEATURES = ["clp_frac", "clth_median", "clth_top25", "clth_p10", "clth_p90", "clth_std", "clth_min", "clth_max",
            "clth_pix", "clot_median", "clot_pix", "cltt_median", "cltt_min", "cler_median", "type_pix",
            *[f"type{k}" for k in range(1, 10)], "p_clp_median_f", "p_clp_top25_f", "p_clp_pix", "p_cltt",
            "tbb_08", "tbb_09", "tbb_10", "tbb_11", "tbb_13", "tbb_14", "tbb_15", "tbb_16", "albedo_03", "b13_std15",
            "p_ebbt", "speed", "fb_t", "acc_t", "grp_low"]   # latitude left out: the case boxes differ
# Robustness variant (env ML_DROP, e.g. "grp_low"): grp_low comes from the JMA height (p >= 700 hPa), so a strictly
# JMA-free model must leave it out. ML_TAG names the outputs of a variant (s24{tag}_*, vectors_ml{tag}.csv).
FEATURES = [f for f in FEATURES if f not in os.environ.get("ML_DROP", "").split(",")]
TAG = os.environ.get("ML_TAG", "")
PARAMS = dict(objective="l1", n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=40,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=C.SEED, verbose=-1)


def main():
    T = {c: pd.read_csv(C.S4DATA / c / "ml_table.csv", parse_dates=["cycle", "time", "t0"]) for c in C.CASES4}
    cases = list(C.CASES4)
    checks, imps = [], []
    for train, test in ((cases[0], cases[1]), (cases[1], cases[0])):
        a, b = T[train], T[test].copy()
        tr = a[a.in_group & a.sharp & np.isfinite(a.p_bf_model)]
        X = tr.reindex(columns=FEATURES).astype(float)
        m = lgb.LGBMRegressor(**PARAMS).fit(X, tr.p_bf_model)
        b["p_ml"] = np.clip(m.predict(b.reindex(columns=FEATURES).astype(float)), 100, 1000)
        off = (tr.p_bf_model - tr.p_clp_top25).groupby(tr.grp_low).median()   # baseline only (uses JMA group)
        b["p_clp_off"] = np.clip(b.p_clp_top25 + b.grp_low.map(off).values, 100, 1000)
        b.to_csv(C.S4DATA / test / f"vectors_ml{TAG}.csv", index=False)
        imps.append(pd.DataFrame({"train": train, "feature": FEATURES,
                                  "gain": m.booster_.feature_importance("gain")}).sort_values("gain", ascending=False))
        te = b[b.in_group & b.sharp & np.isfinite(b.p_bf_model)]
        for g, gt in te.groupby("grp_low"):
            row = dict(train=train, test=test, group="low" if g else "upper", N_train=len(tr), N_test=len(gt),
                       offset_used=off.get(g, np.nan))
            for h in ("p", "p_clp_median", "p_clp_top25", "p_clp_off", "p_ml", "p_ebbt"):
                row[f"MAE_vs_model_bf_{h}"] = float(np.nanmean(np.abs(gt[h] - gt.p_bf_model)))
            checks.append(row)
        print(f"trained on {train} ({len(tr)} sharp labels), tested on {test}; offsets {off.round(0).to_dict()}",
              flush=True)
    pd.DataFrame(checks).to_csv(C.TABLES / f"s24{TAG}_model_check.csv", index=False)
    pd.concat(imps).to_csv(C.TABLES / f"s24{TAG}_importance.csv", index=False)
    EV.HEIGHTS = {"JMA": "p", "CLP median": "p_clp_median", "CLP top25": "p_clp_top25", "CLP + offset": "p_clp_off",
                  "CLP + ML": "p_ml", "EBBT": "p_ebbt"}
    EV.main(f"vectors_ml{TAG}.csv", f"s24{TAG}")
    pd.set_option("display.width", 250)
    print(pd.DataFrame(checks).round(1).to_string(index=False))
    print(pd.concat(imps).groupby("train").head(12).to_string(index=False))


if __name__ == "__main__":
    main()
