# Stage 4, step s19 (HPC, env "bufr"): JMA AMVs and JMA radiosondes of the test cases (00 UTC PREPBUFR cycles),
# same reader and rules as s01. Output: data/obs/jma_amv_{case}.csv, raob_{case}.csv
from datetime import datetime

import pandas as pd

import config as C
from s01_extract_obs import read_file


def main():
    for case, cfg in C.CASES4.items():
        amv, raob = [], []
        for day in pd.date_range(*cfg["days"]):
            f = C.CASEROOT / "prepbufr" / case / f"{day:%Y%m%d}" / f"prepbufr.gdas.{day:%Y%m%d}.t00z.nr"
            if not f.exists():
                print("missing", f, flush=True)
                continue
            a, r = read_file(f, datetime.strptime(f"{day:%Y%m%d}00", "%Y%m%d%H"), cfg["box"])
            amv += a
            raob += r
        A = pd.DataFrame(amv, columns=["cycle", "time", "typ", "channel", "lat", "lon", "p", "u", "v", "qm"])
        R = pd.DataFrame(raob, columns=["sid", "cycle", "launch", "lat", "lon", "p", "u", "v", "qm"])
        A.to_csv(C.OBS / f"jma_amv_{case}.csv", index=False)
        R.to_csv(C.OBS / f"raob_{case}.csv", index=False)
        print(f"{case}: {len(A)} JMA AMVs, times {A.time.dt.strftime('%H:%M').value_counts().sort_index().to_dict()}; "
              f"{R.groupby(['sid', 'cycle']).ngroups} sonde profiles, {R.sid.nunique()} stations", flush=True)


if __name__ == "__main__":
    main()
