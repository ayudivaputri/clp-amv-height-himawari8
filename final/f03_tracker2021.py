# Final analysis, step f03 (any env): how the tracker settings were chosen on 2021 (never on the test cases).
# Collects the 2021 tables already computed by s03 (single pair grid), s05 (channel x pairs x TV-L1 x QC grid,
# selection + leave-one-period-out) and s06 (advected-marker check requested by the reviewer) into one table.
# Rows: default TV-L1 (reviewer's criticism), best single-pair setting (s03), frozen selection (s05), LOPO.
# Score: JMA vectors of 2021, same positions; "at JMA height" and "tracking-only" (best sonde level within
# +-100 hPa of the JMA height, so the JMA height choice does not favour either tracker).
import pandas as pd

import fconfig as FC
from fconfig import C

COLS = ["N", "N_prof", "keep", "RMSVD_TVL1", "RMSVD_JMA", "TRK_TVL1", "TRK_JMA"]


def main():
    FC.TAB.mkdir(parents=True, exist_ok=True)
    g = pd.read_csv(C.TABLES0 / "s03_grid.csv")
    g = g[(g["sample"] == "IR") & (g["period"] == "all")]
    rows = []
    d = g[(g.setting == "minmax_l0.15_s0.8") & (g.half_px == 0) & g.fb_max.isna()]
    if len(d):
        rows.append(dict(step="1 default TV-L1 (min-max, lambda 0.15, step 0.8, one pair, no QC)", group="IR all",
                         **d.iloc[0][COLS].to_dict()))
    b = g[g.keep >= 0.7].sort_values("ratio_trk").iloc[0]
    rows.append(dict(step=f"2 best single-pair B13 setting ({b.setting}, half {b.half_px} px, fb {b.fb_max})",
                     group="IR all", **b[COLS].to_dict()))
    s = pd.read_csv(C.TABLES0 / "s05_selected.csv")
    for _, x in s.iterrows():
        rows.append(dict(step=f"3 frozen selection: {x.setting} {x.method} {x.qc}", group=x.group,
                         **x[COLS].to_dict()))
    lo = pd.read_csv(C.TABLES0 / "s05_lopo.csv")
    for _, x in lo.iterrows():
        rows.append(dict(step=f"4 leave-one-period-out, held out {x.held_out} (chosen {x.chosen})", group=x.group,
                         **x[COLS].to_dict()))
    T = pd.DataFrame(rows)
    T["ratio_at_JMA_height"] = T.RMSVD_TVL1 / T.RMSVD_JMA
    T["ratio_tracking_only"] = T.TRK_TVL1 / T.TRK_JMA
    T.to_csv(FC.TAB / "tracker_2021.csv", index=False)
    m = pd.read_csv(C.TABLES0 / "s06_marker_summary.csv")
    m.to_csv(FC.TAB / "tracker_2021_markers.csv", index=False)
    pd.set_option("display.width", 250)
    print(T.round(2).to_string(index=False))
    print(m.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
