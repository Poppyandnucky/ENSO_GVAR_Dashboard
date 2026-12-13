"""Build positive crop-weighted heat and dry exposure columns for the panel."""

from __future__ import annotations

import csv
import os
from pathlib import Path

import h5py
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
GEO_DIR = ROOT / "models" / "output" / "Geo_Lat"
PANEL_PATH = ROOT / "analysis" / "gvar_panel_streamlit (8 + EGY + PER).csv"
ERA5_PATH = Path(
    os.environ.get("ERA5_MAT_PATH", Path.home() / "Downloads" / "era5_1961_2026.mat")
).expanduser()

CROPS = ("Maize", "Rice", "Soya", "Wheat")
COUNTRIES = {
    "Brazil": "BRA",
    "Chile": "CHL",
    "Colombia": "COL",
    "Egypt": "EGY",
    "India": "IND",
    "Indonesia": "IDN",
    "Kenya": "KEN",
    "Mexico": "MEX",
    "Peru": "PER",
    "Philippines": "PHL",
    "South Africa": "ZAF",
    "Thailand": "THA",
}
GRID = pd.MultiIndex.from_product(
    [range(360), range(90, -91, -1)], names=["lon", "lat"]
)


def _read_grid(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame.columns = [str(column).strip() for column in frame.columns]
    frame["lon"] = pd.to_numeric(frame["lon"])
    frame["lat"] = pd.to_numeric(frame["lat"])
    return frame.set_index(["lon", "lat"]).reindex(GRID)


def _monthly_country_weights() -> tuple[list[str], dict[int, np.ndarray]]:
    crop_frames = [_read_grid(GEO_DIR / f"H_{crop}.csv") for crop in CROPS]
    country_names = list(COUNTRIES)
    masks = np.vstack(
        [
            _read_grid(GEO_DIR / f"mask_{country}.csv")["country_mask"].to_numpy(float)
            for country in country_names
        ]
    )

    weights = {}
    for month in range(1, 13):
        crop_weight = sum(frame[str(month)].to_numpy(float) for frame in crop_frames)
        weights[month] = masks * crop_weight
    return country_names, weights


def _weighted_numerators(
    heat: np.ndarray,
    dry: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    denominator = np.nansum(weights, axis=1)
    heat_numerator = weights @ np.nan_to_num(heat, nan=0.0)
    dry_numerator = weights @ np.nan_to_num(dry, nan=0.0)
    return heat_numerator, dry_numerator, denominator


def _historical_months(
    country_names: list[str], weights: dict[int, np.ndarray], start_year: int
) -> tuple[list[dict[str, object]], pd.Timestamp]:
    rows = []
    with h5py.File(ERA5_PATH, "r") as source:
        years = source["yearE"][:].reshape(-1).astype(int)
        months = source["monthE"][:].reshape(-1).astype(int)
        for index, (year, month) in enumerate(zip(years, months, strict=True)):
            if year < start_year:
                continue
            temperature = source["t2E"][index, :, :]
            precipitation = source["prE"][index, :, :]
            heat = np.maximum(0.0, temperature).reshape(-1)
            dry = np.maximum(0.0, -precipitation).reshape(-1)
            heat_num, dry_num, denominator = _weighted_numerators(
                heat, dry, weights[month]
            )
            date = pd.Timestamp(year=year, month=month, day=1)
            for position, country in enumerate(country_names):
                rows.append(
                    {
                        "country": COUNTRIES[country],
                        "date": date,
                        "heat_num": heat_num[position],
                        "dry_num": dry_num[position],
                        "denominator": denominator[position],
                    }
                )
    return rows, pd.Timestamp(year=int(years[-1]), month=int(months[-1]), day=1)


def _forecast_months(
    country_names: list[str],
    weights: dict[int, np.ndarray],
    after: pd.Timestamp,
) -> list[dict[str, object]]:
    temperature = _read_grid(GEO_DIR / "temp_NMME.csv")
    precipitation = _read_grid(GEO_DIR / "precipitation_NMME.csv")
    month_columns = [column for column in temperature.columns if column not in {"lat", "lon"}]
    dates = pd.date_range("2026-08-01", periods=len(month_columns), freq="MS")
    rows = []

    for column, date in zip(month_columns, dates, strict=True):
        if date <= after:
            continue
        temperature_values = temperature[column].to_numpy(float)
        precipitation_values = precipitation[column].to_numpy(float)
        temperature_available = np.nanmax(np.abs(temperature_values)) > 0
        precipitation_available = np.nanmax(np.abs(precipitation_values)) > 0
        if not temperature_available and not precipitation_available:
            continue

        heat = np.maximum(0.0, temperature_values)
        dry = np.maximum(0.0, -precipitation_values)
        heat_num, dry_num, denominator = _weighted_numerators(
            heat, dry, weights[date.month]
        )
        for position, country in enumerate(country_names):
            rows.append(
                {
                    "country": COUNTRIES[country],
                    "date": date,
                    "heat_num": heat_num[position] if temperature_available else np.nan,
                    "dry_num": dry_num[position] if precipitation_available else np.nan,
                    "denominator": denominator[position],
                }
            )
    return rows


def build_quarterly_exposure() -> pd.DataFrame:
    panel_dates = pd.read_csv(PANEL_PATH, usecols=["quarter"], parse_dates=["quarter"])
    start_year = int(panel_dates["quarter"].dt.year.min())
    country_names, weights = _monthly_country_weights()
    rows, historical_end = _historical_months(country_names, weights, start_year)
    rows.extend(_forecast_months(country_names, weights, historical_end))

    monthly = pd.DataFrame(rows)
    monthly["quarter"] = monthly["date"].dt.to_period("Q").dt.start_time
    quarterly_rows = []
    for (country, quarter), group in monthly.groupby(["country", "quarter"], sort=True):
        row = {"country": country, "quarter": quarter}
        for source, target in (("heat_num", "weighted_heat"), ("dry_num", "weighted_dry")):
            valid = group[source].notna()
            denominator = group.loc[valid, "denominator"].sum()
            row[target] = (
                group.loc[valid, source].sum() / denominator
                if valid.sum() == 3 and denominator > 0
                else np.nan
            )
        quarterly_rows.append(row)
    return pd.DataFrame(quarterly_rows)


def _format_value(value: float) -> str:
    return "" if pd.isna(value) else format(float(value), ".15g")


def write_panel(exposure: pd.DataFrame) -> None:
    values = exposure.set_index(["country", "quarter"])
    with PANEL_PATH.open(newline="") as source:
        rows = list(csv.reader(source))

    header = rows[0]
    for column in ("weighted_heat", "weighted_dry"):
        if column not in header:
            header.append(column)
            for row in rows[1:]:
                row.append("")

    country_index = header.index("country")
    quarter_index = header.index("quarter")
    heat_index = header.index("weighted_heat")
    dry_index = header.index("weighted_dry")
    for row in rows[1:]:
        quarter = pd.Timestamp(row[quarter_index]).to_period("Q").start_time
        key = (row[country_index], quarter)
        if key in values.index:
            row[heat_index] = _format_value(values.at[key, "weighted_heat"])
            row[dry_index] = _format_value(values.at[key, "weighted_dry"])
        else:
            row[heat_index] = ""
            row[dry_index] = ""

    temporary = PANEL_PATH.with_suffix(PANEL_PATH.suffix + ".tmp")
    with temporary.open("w", newline="") as target:
        csv.writer(target, lineterminator="\n").writerows(rows)
    temporary.replace(PANEL_PATH)


def main() -> None:
    if not ERA5_PATH.is_file():
        raise FileNotFoundError(f"Historical ERA5 MAT file not found: {ERA5_PATH}")
    exposure = build_quarterly_exposure()
    write_panel(exposure)
    print(f"[SAVE] {PANEL_PATH}")
    print(exposure.groupby("country")[["weighted_heat", "weighted_dry"]].count())


if __name__ == "__main__":
    main()
