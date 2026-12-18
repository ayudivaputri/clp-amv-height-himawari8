# CLP-based height assignment for TV-L1 atmospheric motion vectors from Himawari-8

Code for the manuscript on atmospheric motion vectors (AMVs) derived from Himawari-8 AHI with a TV-L1 optical-flow
tracker, height-assigned with the JAXA Himawari cloud property product (CLP) and a LightGBM correction (CLP+ML),
and evaluated against radiosondes and operational JMA AMVs.

## Overview

| Step | What it does | Script |
|---|---|---|
| Observations | Reads operational AMVs (PREPBUFR report types 242/252) and radiosondes (type 220, WMO 47400–47999) from NCEP GDAS PREPBUFR | `scripts/s01_extract_obs.py`, `scripts/s19_case_obs.py` |
| Tracker selection (2021) | OpenCV Dual TV-L1 on B13 and B03, normalisation × λ × pyramid settings, triplet tracking, QC; selection on the three 2021 periods only | `scripts/s04_tvl1_v2.py`, `scripts/s05_evaluate_v2.py`, `final/f03_tracker2021.py` |
| Advected-marker and warping checks | Markers moved with the selected flows over 00:10–01:00 UTC | `scripts/s06_marker_check.py`, `final/f08_marker_data.py` |
| Case vectors and heights | TV-L1 vectors at the operational AMV positions, EBBT height (B13 + MERRA-2 T), CLP heights (CLTH, km → hPa with MERRA-2 geopotential) | `final/f01_build.py`, `scripts/s21_case_vectors.py`, `scripts/s23_ml_features.py` |
| CLP+ML height | LightGBM correction of the CLP height, trained on one case and applied to the other | `scripts/s24_ml_clp_height.py`, `final/f02_evaluate.py`, `final/f06_ml_compare.py` |
| Evaluation | Radiosonde collocation (150 km, ±1.5 h), RMSVD, paired bootstrap by sonde profile | `final/f02_evaluate.py`, `scripts/s22_case_evaluate.py`, `final/f05_stations.py`, `final/f07_pervector.py` |
| Height maps | Operational and CLP+ML height fields for Typhoon Nanmadol | `final/f10_height_maps.py` |

All fixed choices (tracker settings, QC thresholds, layer boundary, CLP box, collocation rules) are listed with their
reason in `final/fconfig.py` and `scripts/config.py`. Nothing is selected on the test cases (Typhoon Nanmadol,
13–20 September 2022, and the Baiu front, 28 June–8 July 2018).

## Data

The raw data are not redistributed here. They are freely available from:

- Himawari-8 AHI gridded data (0.02°) and the Himawari L2 cloud property product (CLP): JAXA P-Tree,
  https://www.eorc.jaxa.jp/ptree/
- NCEP GDAS PREPBUFR (operational AMVs and radiosondes): NCAR RDA ds337.0, https://doi.org/10.5065/Z83F-N512
- MERRA-2 M2I3NPASM: NASA GES DISC, https://doi.org/10.5067/QBZ6MG944HW0

Set the root of the local data copies before running:

```bash
export CLP_AMV_DATA=/path/to/data_root
```

The expected sub-folders are listed in `scripts/config.py`.

`final/output/tables/` holds the derived tables of the manuscript (per-vector errors, RMSVD with bootstrap
intervals, height maps, station list).

## Running

```bash
conda env create -f environment.yml
conda activate clp-amv
cd scripts && python s01_extract_obs.py && python s19_case_obs.py      # observations
python s04_tvl1_v2.py && python s05_evaluate_v2.py                     # 2021 tracker selection
cd ../final && mkdir -p logs && sbatch run_final.sbatch                # f01-f03 (or run them in order)
python f05_stations.py; python f06_ml_compare.py; python f07_pervector.py
python f08_marker_data.py; python f10_height_maps.py
```

`run_final.sbatch` and `run_eval.sbatch` are SLURM scripts; adjust the partition line to your cluster.

## Note on file names

Some module names (`s11_dual_vectors.py`, `synth.py`) come from an earlier stage of the project. In this work they
are used only for shared helper functions (EBBT height from MERRA-2, brightness-temperature conversion).

## License

MIT (see `LICENSE`).
