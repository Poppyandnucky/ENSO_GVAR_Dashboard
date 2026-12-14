"""Pack the ERA5 history CSVs (over 300 MB each) into the small .npz files the dashboard reads.

Dash_Input/temp_era5.csv, precipitation_era5.csv -> same names with .npz (a few MB).
Only the last YEARS_SHOWN years are kept, plus one field per calendar month with the average of all earlier
years, so "relative to prior same-month average" still uses the full history from 1990.
Values are rounded to 0.01 and stored as 16-bit integers: m1..m12 (year x cell), prior1..prior12 (cell).
Called by TRP_visualization_Tool/retrieve_climate_data/export_dashboard.py; by hand:
  python3 analysis/pack_era5_grids.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

DASH_INPUT = Path(__file__).resolve().parent / "Dash_Input"
STEP, MISSING = 0.01, -32768
YEARS_SHOWN = 5


def pack(csv: Path) -> Path:
    frame = pd.read_csv(csv)
    years = frame["year"].drop_duplicates().to_numpy(int)
    cells = len(frame) // len(years)
    lat, lon = (frame[c].to_numpy(float).reshape(len(years), -1) for c in ("lat", "lon"))
    if not ((lat == lat[0]).all() and (lon == lon[0]).all()
            and (frame["year"].to_numpy(int) == np.repeat(years, cells)).all()):
        raise ValueError(f"{csv.name}: the grid is not the same in every year")
    def encode(values):
        values = values / STEP
        if np.nanmax(np.abs(values)) > 32767:
            raise ValueError(f"{csv.name}: values too large for 16-bit storage")
        return np.where(np.isnan(values), MISSING, np.round(np.nan_to_num(values))).astype("int16")

    arrays, early = {}, len(years) - YEARS_SHOWN
    for month in range(1, 13):
        values = frame[str(month)].to_numpy(float).reshape(len(years), cells)
        arrays[f"m{month}"] = encode(values[early:])
        arrays[f"prior{month}"] = encode(values[:early].mean(axis=0))
    out = csv.with_suffix(".npz")
    np.savez_compressed(out, years=years[early:], prior_years=early, lat=lat[0], lon=lon[0], step=STEP, missing=MISSING, **arrays)
    return out


if __name__ == "__main__":
    for name in ("temp_era5.csv", "precipitation_era5.csv"):
        path = pack(DASH_INPUT / name)
        print(f"{path.name}: {path.stat().st_size / 1e6:.1f} MB")
