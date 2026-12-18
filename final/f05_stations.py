# Final analysis, step f05 (HPC CPU, env "ml"): radiosonde stations of the paired main sample (700 hPa rule, QC),
# for the station map and the data section. Rebuilds the f02 sample with the same functions.
# Output: final/output/tables/stations.csv (case, station id, lat, lon, profiles, vectors)
import numpy as np
import pandas as pd

import fconfig as FC
from fconfig import C
import f02_evaluate as E


def main():
    cases = list(C.CASES4)
    T = {c: E.load(c) for c in cases}
    low = {c: (T[c].p_ebbt >= FC.P_LOW).values for c in cases}
    rows = []
    for train, test in ((cases[0], cases[1]), (cases[1], cases[0])):
        model, _ = E.fit_ml(T[train], low[train])
        t = E.prepare(T[test], low[test], model)
        raob = pd.read_csv(C.OBS / f"raob_{test}.csv", parse_dates=["cycle", "launch"])
        x, UG, VG, pid, _ = E.sample(t, raob, True)
        sid = pd.Series([p.split("_")[0] for p in pid])
        loc = raob.groupby("sid")[["lat", "lon"]].median()
        loc.index = loc.index.astype(str)
        for s, g in pd.DataFrame({"sid": sid, "pid": pid}).groupby("sid"):
            rows.append(dict(case=test, sid=s, lat=loc.loc[s, "lat"], lon=loc.loc[s, "lon"],
                             profiles=g.pid.nunique(), vectors=len(g)))
    S = pd.DataFrame(rows)
    S.to_csv(FC.TAB / "stations.csv", index=False)
    print(S.to_string(index=False))


if __name__ == "__main__":
    main()
