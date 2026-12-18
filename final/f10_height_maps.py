# Height of every Nanmadol target from the operational product and from the CLP+ML AMV (CLP+ML upper, EBBT low),
# with the model trained on the Baiu case as in f02. Output: final/output/tables/height_map_Nanmadol2022.csv
import numpy as np

import fconfig as FC
from f02_evaluate import fit_ml, load, prepare


def main():
    train, test = "Baiu2018", "Nanmadol2022"
    tr, te = load(train), load(test)
    model, _ = fit_ml(tr, (tr.p_ebbt >= FC.P_LOW).values)
    low = (te.p_ebbt >= FC.P_LOW).values
    t = prepare(te, low, model)
    t = t[t.qc.astype(bool)]
    out = t[["time", "lat", "lon", "p", "p_own", "p_ebbt", "low_own"]].copy()
    FC.TAB.mkdir(parents=True, exist_ok=True)
    out.to_csv(FC.TAB / f"height_map_{test}.csv", index=False)
    print(len(out), np.nanmedian(out.p_own - out.p))


if __name__ == "__main__":
    main()
