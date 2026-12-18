# Final analysis, step f07 (HPC CPU, env "ml"): per-vector table of the paired main sample (700 hPa rule, QC), for
# scatter / density figures. Same sample and products as f02.
# Columns per product k: VD_k (m/s), S_k (AMV speed), Ss_k (sonde speed at the assigned height), p_k (assigned hPa).
# pbf_op / pbf_own: radiosonde best-fit pressure of the operational vector and of our vector (100-1000 hPa).
# Output: final/output/tables/pervector_{case}.csv
import numpy as np
import pandas as pd

import fconfig as FC
from fconfig import C
import f02_evaluate as E
import s22_case_evaluate as EV

SHORT = {"JMA AMV (operational)": "op", "TV-L1 default + JMA height": "def", "TV-L1 tuned + JMA height": "trk",
         "JMA vector + EBBT height": "h_ebbt", "JMA vector + CLP median height": "h_med",
         "JMA vector + CLP top25 height": "h_top", "JMA vector + our height (CLP+ML upper, EBBT low)": "h_ml",
         "Our AMV (TV-L1, CLP+ML upper, EBBT low)": "own", "Our AMV with raw CLP top25 (no ML)": "own_raw",
         "Our AMV with EBBT only (no CLP)": "own_ebbt"}


def best_fit(u, v, UG, VG):
    d = np.hypot(u[:, None] - UG, v[:, None] - VG)
    d = np.where(np.isfinite(d), d, np.inf)
    return EV.G[np.argmin(d, 1)]


def main():
    cases = list(C.CASES4)
    T = {c: E.load(c) for c in cases}
    low = {c: (T[c].p_ebbt >= FC.P_LOW).values for c in cases}
    for train, test in ((cases[0], cases[1]), (cases[1], cases[0])):
        model, _ = E.fit_ml(T[train], low[train])
        t = E.prepare(T[test], low[test], model)
        x, UG, VG, pid, _ = E.sample(t, pd.read_csv(C.OBS / f"raob_{test}.csv", parse_dates=["cycle", "launch"]))
        out = x[["lat", "lon", "time", "p", "typ", "low_own", "type_pix", "p_ebbt", "p_clp_median", "p_clp_top25",
                 "p_own"]].copy()
        out["profile"] = pid
        for k, (cu, cv, cp, _) in E.PRODUCTS.items():
            u, v, p = (x[c].values.astype(float) for c in (cu, cv, cp))
            e2, sb, dp, _ = EV.errors(u, v, p, UG, VG)
            s = SHORT[k]
            out[f"VD_{s}"], out[f"S_{s}"], out[f"Ss_{s}"], out[f"p_{s}"] = np.sqrt(e2), np.hypot(u, v), \
                np.hypot(u, v) - sb, p
        out["pbf_op"] = best_fit(x.u.values.astype(float), x.v.values.astype(float), UG, VG)
        out["pbf_own"] = best_fit(x.ut.values.astype(float), x.vt.values.astype(float), UG, VG)
        out.to_csv(FC.TAB / f"pervector_{test}.csv", index=False)
        print(test, len(out), flush=True)


if __name__ == "__main__":
    main()
