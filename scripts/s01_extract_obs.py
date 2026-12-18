# Stage 1, step s01 (HPC, conda env "bufr"). Operational JMA AMVs (SATWND, SAID 173) and JMA radiosonde winds
# (ADPUPA, TYP 220) of the 00 UTC PREPBUFR cycles of the three 2021 tuning periods.
# Reads the PREPBUFR copies (read only) and writes only to PAPER1_CLP_V2/data/obs/:
#   jma_amv_{case}.csv : cycle, time, typ, channel, lat, lon, p, u, v, qm
#   raob_{case}.csv    : sid, cycle, launch, lat, lon, p, u, v, qm
import struct
from datetime import datetime, timedelta

import ncepbufr
import numpy as np
import pandas as pd

import config as C


def values(arr):
    return np.ma.filled(np.ma.asarray(arr, dtype=float), np.nan)


def station_id(b):
    raw = np.ma.getdata(b.read_subset("SID"))[0, 0]
    return struct.pack("d", raw).decode("ascii", "ignore").strip("\x00 ")


def inside(lat, lon, box):
    return box["lat"][0] <= lat <= box["lat"][1] and box["lon"][0] <= lon <= box["lon"][1]


def read_file(path, cycle, box):
    amv, raob = [], []
    b = ncepbufr.open(str(path))
    while b.advance() == 0:
        if b.msg_type == "SATWND":
            while b.load_subset() == 0:
                said, typ, lon, lat, dhr = values(b.read_subset("SAID TYP XOB YOB DHR"))[:, 0]
                if said != C.JMA_SAID or int(typ) not in C.JMA_TYP or not inside(lat, lon, box):
                    continue
                p, u, v, qm = values(b.read_subset("POB UOB VOB WQM"))[:, 0]
                if np.isnan(p) or np.isnan(u) or qm > C.GOOD_QM:
                    continue
                amv.append((cycle, cycle + timedelta(hours=float(dhr)), int(typ), C.JMA_TYP[int(typ)],
                            lat, lon, p, u, v, int(qm)))
        elif b.msg_type == "ADPUPA":
            while b.load_subset() == 0:
                typ, lon, lat, dhr = values(b.read_subset("TYP XOB YOB DHR"))[:, 0]
                if int(typ) != C.RAOB_TYP or not inside(lat, lon, box):
                    continue
                sid = station_id(b)
                if not (sid.isdigit() and C.RAOB_SID_RANGE[0] <= int(sid) <= C.RAOB_SID_RANGE[1]):
                    continue
                launch = cycle + timedelta(hours=float(dhr))
                for p, u, v, qm in values(b.read_subset("POB UOB VOB WQM")).T:
                    if np.isnan(p) or np.isnan(u) or qm > C.GOOD_QM:
                        continue
                    raob.append((sid, cycle, launch, lat, lon, p, u, v, int(qm)))
    b.close()
    return amv, raob


def main():
    C.OBS.mkdir(parents=True, exist_ok=True)
    box = C.BOX
    for case, days in C.PERIODS.items():
        amv, raob, n = [], [], 0
        for day in pd.date_range(*days):
            for hh in C.CYCLES:
                f = C.PREPBUFR / case / f"{day:%Y%m%d}" / f"prepbufr.gdas.{day:%Y%m%d}.t{hh}z.nr"
                if not f.exists():
                    print("missing", f, flush=True)
                    continue
                a, r = read_file(f, datetime.strptime(f"{day:%Y%m%d}{hh}", "%Y%m%d%H"), box)
                amv += a
                raob += r
                n += 1
        A = pd.DataFrame(amv, columns=["cycle", "time", "typ", "channel", "lat", "lon", "p", "u", "v", "qm"])
        R = pd.DataFrame(raob, columns=["sid", "cycle", "launch", "lat", "lon", "p", "u", "v", "qm"])
        A.to_csv(C.OBS / f"jma_amv_{case}.csv", index=False)
        R.to_csv(C.OBS / f"raob_{case}.csv", index=False)
        print(f"{case}: {n} files, {len(A)} JMA AMVs, times {sorted(A.time.dt.strftime('%H:%M').unique())}, "
              f"{R.groupby(['sid', 'cycle']).ngroups} sonde profiles from {R.sid.nunique()} stations", flush=True)


if __name__ == "__main__":
    main()
