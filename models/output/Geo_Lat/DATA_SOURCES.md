# Data sources — NMME crop-yield / climate exposure (Geo_Lat)

Living record of every input used by `NMME_Crop_Yield.m` (and the related population-weighting script).
Update the **Update log** at the bottom every time a file is downloaded, replaced or reprocessed.

Last updated: 2026-12-05

---

## 1. Summary table

| # | Dataset | Provider / where to get it | Variables used | Resolution / period | File name(s) in code | Local copy |
|---|---|---|---|---|---|---|
| 1 | **NMME** multi-model ensemble-mean forecast anomalies | NOAA CPC — <https://ftp.cpc.ncep.noaa.gov/NMME/realtime_anom/ENSMEAN/> (project page <https://www.cpc.ncep.noaa.gov/products/NMME/>) | `prate` (precipitation rate anomaly), `tmp2m` (2 m temperature anomaly) | 1° global, 12 target months per cycle | `NMME.prate.<YYYYMM>.ENSMEAN.anom.nc`, `NMME.tmp2m.<YYYYMM>.ENSMEAN.anom.nc` → `NMME.<YYYYMM>.ENSMEAN.anom.mat` | cycle 202606: `~/Desktop/TRP/seasonal_download/NMME crop yield/` |
| 2 | **ERA5** monthly averaged reanalysis | Copernicus CDS — dataset `reanalysis-era5-single-levels-monthly-means`, DOI 10.24381/cds.f17050d7 (<https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels-monthly-means>) | `2m_temperature` (`var167`, K), `total_precipitation` (`var228`, m) | 0.25° (1440×721), 1961-01 → 2026 (785 months in current file) | `era5_1961_2026.grib` → `era5_1961_2026.nc` → `era5_1961_2026.mat` | `.mat` only: `~/Desktop/To_Do_List/era5_1961_2026.mat` (433 MB, Sep 8). grib/nc: **not found locally** |
| 3 | **MIRCA-OS** monthly growing area, 2020, rainfed | MIRCA-OS (open-source update of MIRCA2000). *Download URL / version to be recorded.* | `harvested_area` (ha) by month | 5-arcmin → aggregated to NMME 1° | `MIRCA-OS_<crop>_2020_rf.nc` for Maize, Soybeans, Rice1–3, Wheat1–2 → `MIRCA_MonthlyGrowingArea_<crop>.mat` | **not found locally**; exported grids: `Geo_Lat/H_<crop>.csv` |
| 4 | **FAOSTAT** crop statistics | FAO — domain *Crops and livestock products* (QCL), <https://www.fao.org/faostat/en/#data/QCL> | `Yield` (also `Area harvested`, `Production` for plots) | country × year, 1961–2024 | `FAOSTAT_data_en_7-5-2026_yield.csv` | **not found locally** |
| 5 | **Natural Earth** admin-0 countries | <https://www.naturalearthdata.com/downloads/50m-cultural-vectors/> | country polygons (`NAME`) | 1:50m, version 5.1.1 | `ne_50m_admin_0_countries/ne_50m_admin_0_countries.shp` | `~/Desktop/TRP/seasonal_download/NMME crop yield/ne_50m_admin_0_countries/`; masks exported to `Geo_Lat/mask_<country>.csv` |
| 6 | **Population** grid (for population-weighted climate) | WorldPop Global2, release R2025A, 1 km, constrained, UN-adjusted, 2027 projection | population count | 1 km → NMME 1° | `global_pop_2027_CN_1km_R2025A_UA_v1.tif` | `~/Desktop/TRP/seasonal_download/NMME crop yield/`; script `Geo_Lat/population/nmme_population_weighted_climate.py` |
| 7 | ENSO (commented-out block only) | internal panel | `ENSO` (quarterly) | 1948– | `external_global_drivers.csv` | `~/Desktop/TRP_Dashboard/data/external_global_drivers.csv` |
| — | CROPGRIDS v1.08 (maize) | *replaced by MIRCA-OS; kept for reference* | `harvarea` | 0.05° | `CROPGRIDSv1.08_maize.nc` | — |

---

## 2. Details per dataset

### 2.1 NMME (forecast)
- **Cycle directory** = `YYYYMM0800` (e.g. `2026110800`); file name uses `YYYYMM` of the cycle. New cycles usually appear in the first week of the month — check availability, do not assume a date.
- Only files starting `NMME.` and ending `.ENSMEAN.anom.nc` (ensemble mean anomalies); the directory also holds single-model files.
- Read in `read_NMME(yr_mo, flag_save)`; variables `lon` (0…359), `lat` (90…−90), `target` (12), `fcst`. Dates: `datetime(1960,1,1) + calmonths(target−1)`.
- Precipitation converted from rate to mm/month: `fcst × days × 86400` (assumes mm/s — **check units attribute**).
- **Cycle currently hard-coded in the script:** `read_NMME(202606, 0)`; prediction year hard-coded `yearPred = 2027`.
- Latest cycle seen online (colleague check, 2026-12-03): `2026110800` (both files present, ~3 MB each).

**Contents of a cycle directory** (example `2026090800/`, listing checked 2026-12-05):

| Group | Models | Variables | Types | Size | Posted |
|---|---|---|---|---|---|
| Single models | `CanESM5`, `CFSv2`, `GEM5.2_NEMO`, `NASA_GEOS5v2`, `NCAR_CCSM4`, `NCAR_CESM1` | `prate`, `tmp2m`, `tmpsfc` | `.ENSMEAN.anom.nc` (anomaly) and `.ENSMEAN.fcst.nc` (full field) | 2.2 MB | 08-Sep 18:01–18:04 |
| Multi-model `NMME.` | ensemble of the above | `prate`, `tmp2m`, `tmpsfc` | `.anom.nc` only (no `fcst`) | 3.0 MB | 08-Sep 18:01–18:04 |
| Multi-model `NMME.` (late) | — | `tmax`, `tmin`, `z200` | `.anom.nc` only | 3.0 MB | 17-Sep 11:31–12:41 (9 days later) |

Notes:
- File name pattern: `<MODEL>.<var>.<YYYYMM>.ENSMEAN.<anom|fcst>.nc`; we use `NMME.prate…anom.nc` and `NMME.tmp2m…anom.nc`.
- `tmax`/`tmin`/`z200` arrive about a week after the rest → the updater must only require `prate` and `tmp2m`, and may re-check later for optional variables.
- Single-model files give the **inter-model spread** (6 models) → a direct measure of forecast uncertainty if needed later.
- Single-model `fcst` (full-field) files can be used to sanity-check units of `prate`/`tmp2m` (issue 3).
- `tmax` could be a better basis for heat stress than mean `tmp2m` (not used yet).

### 2.2 ERA5 (history)
- CDS request: product `monthly_averaged_reanalysis`, variables `2m_temperature`, `total_precipitation`, years 1961–2026, all months, time 00:00, GRIB (full request kept at the bottom of `NMME_Crop_Yield.m`).
- Conversion done once in terminal: `cdo -f nc copy era5_1961_2026.grib era5_1961_2026.nc`.
- Processing in `read_ERA5`: K → °C; precipitation × 1000 (m → mm); monthly **climatology 1991–2020**; anomalies regridded (linear) to the NMME 1° grid; saved as `era5_1961_2026.mat` (`prE`, `t2E`, `datesE`, `yearE`, `monthE`, `ntE`).

### 2.3 MIRCA-OS (crop calendar / area)
- Rainfed (`_rf`) files only. Crop mapping: Maize → `Maize`; Soya → `Soybeans`; Rice → `Rice1+Rice2+Rice3`; Wheat → `Wheat1+Wheat2` (summed).
- Aggregated to the NMME grid (sum of ha per 1° cell), divided by cell area (`f_areas`) → cropland fraction, capped to [0, 1].

### 2.4 FAOSTAT (target variable)
- Filtered by `startsWith(Area, country)` and `startsWith(Item, crop)`; element `Yield`.
- Yield anomaly (%) = `100 × (Yield − trend)/trend`, trend = `smoothdata(…,'sgolay')` (default window).
- File name date `7-5-2026` is presumably 5 July 2026 (US format) — confirm.

### 2.5 Derived indices (in the script)
- Dryness = `max(0, −precip anomaly)`, Heat = `max(0, temp anomaly)`, each weighted by monthly cropland fraction, summed over the country mask.
- Season for yield year *y*: Nov (*y*−1) → Oct (*y*). `HeatDry = Heat + 0.7 × Dry`; model `fitlm(Yield ~ HeatDry)` on ERA5, predicted with NMME.
- Exports: `precipitation_NMME.csv`, `temp_NMME.csv` (lat, lon, 12 months), `Heat.csv`, `Moisture.csv`, `H_<crop>.csv`, `mask_<country>.csv`.

---

## 3. Open issues / to verify

| # | Issue | Why it matters | Status |
|---|---|---|---|
| 1 | NMME precipitation conversion uses `eomday(2026, m)` with `m` = target **index** 1…12, not the calendar month (and year) of each target. | For cycle 202606 the first target is June but gets January's day count; targets in 2027 use 2026. Small error (≤3 days/month) but systematic. | open |
| 2 | Units of ERA5 monthly-mean `total_precipitation`: CDS monthly means of accumulated fields are usually given as **mean daily accumulation (m/day)**, so ×1000 gives mm/day, while NMME is converted to mm/month. | If confirmed, ERA5 (fit) and NMME (prediction) dryness are on scales ~30× apart, biasing the 2027 prediction. Check the GRIB/NetCDF units attribute. | to verify |
| 3 | NMME `prate` units assumed mm/s (code comment). | Check `units` attribute with `ncinfo`/xarray before conversion. | to verify |
| 4 | MIRCA-OS rainfed only. | Irrigated area excluded — e.g. Egypt (almost all irrigated) and irrigated rice/wheat in India get little or no weight. | open (decide rf vs rf+ir) |
| 5 | Raw ERA5 grib/nc, MIRCA-OS nc and FAOSTAT csv not stored on this machine. | Cannot re-run with `flag_save = 1` or audit. | record location / download again |
| 6 | NMME anomalies are relative to NMME's own hindcast climatology; ERA5 anomalies use 1991–2020 (no detrending in this script). Reconciliation of NMME vs detrended ERA5 anomalies is an open methodological question (colleague plan). | Consistency of fit vs forecast inputs. | open |

---

## 4. Planned monthly update procedure (summary of colleague's plan, 2026-12-03)

- **Phase I – acquisition:** (1) find latest complete NMME cycle (`01_find_nmme.py`: newest `YYYYMMDDHH/` directory containing both `tmp2m` and `prate` ENSMEAN files); (2) download NMME; (3) inspect existing ERA5 file for missing months; (4) download missing ERA5 months with `cdsapi`.
- **Phase II – processing/QC:** inspect metadata → standardise names/units/coords → merge ERA5 → QC on overlapping months (ERA5T vs final) → save NetCDF and check MATLAB compatibility.
- **Phase III – automation:** combine into one monthly updater.
- Principles: keep raw downloads untouched; keep **all** NMME cycles (for lead-time evaluation); keep native resolution (ERA5 0.25°, NMME 1°) and regrid separately; use target-month day counts for NMME; inspect metadata before converting; keep methodology changes (detrending, NMME adjustment) out of the raw archive.
- Proposed folders: `climate_data/{raw/nmme/<cycle>, raw/era5, historical, processed, scripts, logs}`.
- Python: `requests numpy pandas xarray netCDF4 cdsapi dask scipy` (+ `pip freeze > requirements.txt`).

---

## 5. Update log

| Date | Dataset | Change | Who | Notes |
|---|---|---|---|---|
| 2026-07-02 | NMME | Downloaded cycle 202606 (`prate`, `tmp2m`) | Poppy | `~/Desktop/TRP/seasonal_download/NMME crop yield/` |
| 2026-07-02 | Natural Earth | admin-0 50m v5.1.1 | Poppy | |
| 2026-07-03 | WorldPop | `global_pop_2027_CN_1km_R2025A_UA_v1.tif` | Poppy | population weighting |
| 2026-07-05 (?) | FAOSTAT | `FAOSTAT_data_en_7-5-2026_yield.csv` | | confirm date |
| 2026-09-08 | ERA5 | `era5_1961_2026.mat` saved | | 785 months |
| 2026-09-08 | NMME exports | `precipitation_NMME.csv`, `temp_NMME.csv` | | |
| 2026-12-03 | NMME | Latest available cycle checked online: `2026110800` | colleague | not downloaded yet |
| 2026-12-05 | NMME | Recorded directory contents of cycle `2026090800` (6 single models + NMME ensemble; tmax/tmin/z200 posted 9 days later) | Poppy | see §2.1 |
