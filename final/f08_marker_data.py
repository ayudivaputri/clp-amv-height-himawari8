# Final analysis, step f08 (HPC, env "bufr"): data for the marker figure (Fig. 3), 15 September 2021.
# Recomputes the advected-marker tracks of s06 for one day (same seeds, flows and window rule) and stores the
# window images and the tracks in lon/lat, so that the figure can be drawn on the laptop.
# Output: final/output/tables/markers_20210915.npz
import numpy as np
import pandas as pd

import fconfig as FC
import s06_marker_check as M

DAY = pd.Timestamp("2021-09-15")


def main():
    day, rows, tracks, raw, up, lo, lat, lon = M.day_task(DAY)
    r0w, q0w = M.best_window(up, lo)
    sl = (slice(r0w, r0w + M.WIN), slice(q0w, q0w + M.WIN))
    dlat, dlon = abs(lat[1] - lat[0]), abs(lon[1] - lon[0])
    sgn = np.sign(lat[0] - lat[-1])
    out = dict(lat=lat[sl[0]], lon=lon[sl[1]], b13=raw[M.SLOTS[-1]]["B13"][sl], b03=raw[M.SLOTS[-1]]["B03"][sl])
    for key in ("upper_sel", "lower_sel"):
        R, Q = tracks[key]
        m = (R[0] >= r0w) & (R[0] < r0w + M.WIN) & (Q[0] >= q0w) & (Q[0] < q0w + M.WIN)
        out[f"{key}_lon"] = lon[0] + Q[:, m] * dlon
        out[f"{key}_lat"] = lat[0] - R[:, m] * dlat * sgn
    np.savez_compressed(FC.TAB / "markers_20210915.npz", **out)
    print({k: v.shape for k, v in out.items()})


if __name__ == "__main__":
    main()
