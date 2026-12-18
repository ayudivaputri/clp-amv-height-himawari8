# Final analysis, step f06 (HPC CPU, env "ml"): which regression model should correct the CLP height.
# Same design as f02 for every model: trained on one case, applied to the other (Nanmadol -> Baiu, Baiu -> Nanmadol),
# same 42 satellite features, same label (sharp MERRA-2 best fit of our upper vector), same EBBT >= 700 hPa layer rule,
# same paired radiosonde sample as the main results. Only the regression model changes.
# Models (settings fixed before the run, no tuning on the test case):
#   raw CLP top25          : no correction
#   CLP top25 + offset     : one constant, the median (label - CLP top25) of the training case
#   linear regression      : median imputation, standardised features, ordinary least squares
#   random forest          : median imputation, 400 trees, >= 40 samples per leaf, 50 % of features per split
#   LightGBM               : as f02 (L1 loss, 400 trees, learning rate 0.03, 15 leaves, >= 40 per leaf)
#   MLP neural network     : median imputation, standardised features and target, 64-32 hidden units, early stopping
# Scores: (1) mean absolute distance to the held-out sharp MERRA-2 best fit (all held-out upper targets);
#         (2) RMSVD of our AMV vs radiosondes on the paired sample, with bootstrap intervals of the difference to
#             LightGBM and to the JMA AMV.
# Output: final/output/tables/ml_compare.csv, ml_compare_contrasts.csv
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import fconfig as FC
from fconfig import C
import f02_evaluate as E
import s22_case_evaluate as EV
import s24_ml_clp_height as M

FEATS = E.FEATS


def models():
    imp = lambda: SimpleImputer(strategy="median")
    return {
        "linear regression": make_pipeline(imp(), StandardScaler(), LinearRegression()),
        "random forest": make_pipeline(imp(), RandomForestRegressor(n_estimators=400, min_samples_leaf=40,
                                                                    max_features=0.5, n_jobs=8,
                                                                    random_state=C.SEED)),
        "LightGBM": lgb.LGBMRegressor(**M.PARAMS),
        "MLP neural network": make_pipeline(imp(), StandardScaler(), TransformedTargetRegressor(
            regressor=MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-3, early_stopping=True, max_iter=2000,
                                   random_state=C.SEED), transformer=StandardScaler())),
    }


def X(t):
    return t[FEATS].astype(float).replace([np.inf, -np.inf], np.nan)


def main():
    rng = np.random.default_rng(C.SEED)
    cases = list(C.CASES4)
    T = {c: E.load(c) for c in cases}
    low = {c: (T[c].p_ebbt >= FC.P_LOW).values for c in cases}
    rows, cons = [], []
    for train, test in ((cases[0], cases[1]), (cases[1], cases[0])):
        tr = E.add_vector_features(T[train], low[train])
        m = ~low[train] & tr.sharp_up.astype(bool).values & np.isfinite(tr.pbf_up.values)
        Xtr, ytr = X(tr[m]), tr.pbf_up.values[m]
        offset = float(np.nanmedian(ytr - tr.p_clp_top25.values[m]))
        fitted = {k: mdl.fit(Xtr, ytr) for k, mdl in models().items()}
        # test table and paired sample exactly as in f02 (built with the LightGBM height)
        t = E.prepare(T[test], low[test], fitted["LightGBM"])
        x, UG, VG, pid, _ = E.sample(t, pd.read_csv(C.OBS / f"raob_{test}.csv", parse_dates=["cycle", "launch"]))
        heights = {"raw CLP top25": x.p_clp_top25.values,
                   "CLP top25 + offset": np.clip(x.p_clp_top25.values + offset, 100, 1000)}
        for k, mdl in fitted.items():
            heights[k] = np.clip(mdl.predict(X(x)), 100, 1000)
        # (1) height check on all held-out upper targets with a sharp label
        te = E.add_vector_features(T[test], low[test])
        mt = ~low[test] & te.sharp_up.astype(bool).values & np.isfinite(te.pbf_up.values) \
            & np.isfinite(te.p_clp_top25.values)
        mae = {"raw CLP top25": np.abs(te.p_clp_top25.values[mt] - te.pbf_up.values[mt]).mean(),
               "CLP top25 + offset": np.abs(np.clip(te.p_clp_top25.values[mt] + offset, 100, 1000)
                                            - te.pbf_up.values[mt]).mean()}
        for k, mdl in fitted.items():
            mae[k] = np.abs(np.clip(mdl.predict(X(te[mt])), 100, 1000) - te.pbf_up.values[mt]).mean()
        # (2) our AMV vs radiosondes on the paired sample
        u, v, lo = x.ut.values.astype(float), x.vt.values.astype(float), x.low_own.values
        err = {"JMA AMV (operational)": EV.errors(x.u.values.astype(float), x.v.values.astype(float),
                                                  x.p.values.astype(float), UG, VG)}
        for k, h in heights.items():
            err[k] = EV.errors(u, v, np.where(lo, x.p_ebbt.values, h), UG, VG)
        ok = np.all([np.isfinite(e[0]) for e in err.values()], 0)
        p_ok = pid[ok]
        E2 = pd.DataFrame({k: e[0][ok] for k, e in err.items()})
        agg = E2.groupby(p_ok).sum()
        cnt = pd.Series(1.0, index=range(len(p_ok))).groupby(p_ok).sum().reindex(agg.index).values
        w = rng.multinomial(len(agg), np.full(len(agg), 1 / len(agg)), size=C.N_BOOT)
        boot = {k: np.sqrt((w @ agg[k].values) / (w @ cnt)) for k in err}
        for k in err:
            rows.append(dict(train=train, test=test, model=k, N_labels_train=int(m.sum()), N_labels_test=int(mt.sum()),
                             MAE_vs_bestfit_hPa=mae.get(k, np.nan), N=int(ok.sum()), N_prof=len(agg),
                             RMSVD=float(np.sqrt(E2[k].mean())),
                             RMSVD_lo=np.percentile(boot[k], 2.5), RMSVD_hi=np.percentile(boot[k], 97.5),
                             median_abs_dp_bf=float(np.median(err[k][2][ok]))))
            for ref in ("LightGBM", "JMA AMV (operational)"):
                if k != ref:
                    d = boot[k] - boot[ref]
                    cons.append(dict(test=test, contrast=f"{k} minus {ref}",
                                     d_RMSVD=float(np.sqrt(E2[k].mean()) - np.sqrt(E2[ref].mean())),
                                     ci_lo=np.percentile(d, 2.5), ci_hi=np.percentile(d, 97.5),
                                     significant=bool(np.percentile(d, 2.5) > 0 or np.percentile(d, 97.5) < 0)))
        print(f"{train} -> {test} done", flush=True)
    R, K = pd.DataFrame(rows), pd.DataFrame(cons)
    R.to_csv(FC.TAB / "ml_compare.csv", index=False)
    K.to_csv(FC.TAB / "ml_compare_contrasts.csv", index=False)
    pd.set_option("display.width", 250)
    print(R.round(2).to_string(index=False))
    print(K.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
