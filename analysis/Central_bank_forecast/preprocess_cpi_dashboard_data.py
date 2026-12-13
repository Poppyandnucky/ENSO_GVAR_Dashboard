"""Prepare fixed realized CPI and central-bank forecast vintages for Streamlit.

The source workbook and historical source files are read-only. Run this script
only when those sources change; the dashboard reads the generated workbook.

Dec 8 2026 (user): two realized CPI series, both drawn in the dashboard tab:
  realized_CB     the central bank's own history (digitized quarterly estimates, else the
                  history part (h < 0) of the merged forecast waves); NaN where none
  realized_panel  CPI_YoY of the current macro panel (IMF IFS, quarterly-average YoY;
                  analysis/gvar_panel_streamlit (8 + EGY + PER).csv, updated by econ_update.py)
h = target quarter - report quarter (quarters). Optional sheet "KF Forecasts" from
kf_cpi_realtime_vintages.csv (generate_kf_cpi_realtime_vintages.py) when that file exists.

Dec 13 2026: Colombia gaps filled from COL_CPI_waves_long.csv (67 reports read from the BanRep
PDFs/Excel annexes, Nov 30 2026). CPI_plot_data.xlsx only has 27 of them and wins where both exist.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl.styles import Font, PatternFill


HERE = Path(__file__).resolve().parent
DASHBOARD_ROOT = HERE.parents[1]
OUTPUT_WORKBOOK = Path(
    os.environ.get("CPI_DASHBOARD_DATA", HERE / "CPI_dashboard_data.xlsx")
).expanduser()
GVAR_FILE = Path(
    os.environ.get(
        "CPI_GVAR_DATA",
        DASHBOARD_ROOT / "analysis" / "gvar_panel_streamlit (8 + EGY + PER).csv",
    )
).expanduser()

TRP_VISUALIZATION_ROOT = Path(
    os.environ.get(
        "TRP_VISUALIZATION_ROOT",
        Path.home() / "Desktop" / "TRP_visualization_Tool",
    )
).expanduser()
SOURCE_WORKBOOK = Path(
    os.environ.get("CPI_PLOT_DATA", TRP_VISUALIZATION_ROOT / "CPI_plot_data.xlsx")
).expanduser()
DIGITIZED_OUTPUT_ROOT = TRP_VISUALIZATION_ROOT / "TRP_image_CB" / "output"
MERGED_FORECAST_ROOT = TRP_VISUALIZATION_ROOT / "merged_poppy_priority_v2"
# Extra report vintages, used only for reports missing from the source workbook.
# report_qtr = last observed quarter, the workbook's convention.
SUPPLEMENT_FILES = {
    "COL": TRP_VISUALIZATION_ROOT / "analysis" / "COL_enso" / "COL_CPI_waves_long.csv",
}
# (country, report_qtr, target_qtr): value re-read from the chart where the extraction failed.
SUPPLEMENT_CORRECTIONS = {
    # 2015_03.pdf p.69 Grafico 46: extracted 0.182, the darkest band is at about 2.9-3.3.
    ("COL", "2015Q1", "2017Q1"): 3.1,
}

FORECAST_COLUMNS = ["country", "report_qtr", "target_qtr", "CB_forecast"]
OUTPUT_COLUMNS = [
    "country",
    "report_qtr",
    "target_qtr",
    "h",
    "CB_forecast",
    "realized_CB",
    "realized_CB_source",
    "realized_panel",
]
KF_FILE = HERE / "kf_cpi_realtime_vintages.csv"


def _normalize_quarter(values: pd.Series, label: str) -> pd.Series:
    text = values.astype("string").str.strip()
    try:
        return pd.PeriodIndex(text, freq="Q").astype(str)
    except ValueError as exc:
        bad = text[pd.to_datetime(text, errors="coerce").isna()].dropna().unique()
        raise ValueError(f"Invalid quarter in {label}: {bad[:5].tolist()}") from exc


def _load_supplement(country: str) -> pd.DataFrame:
    path = SUPPLEMENT_FILES[country]
    if not path.exists():
        raise FileNotFoundError(f"Supplementary forecasts for {country} not found: {path}")
    frame = pd.read_csv(path)
    missing = {"pub_q", "last_obs", "target", "kind", "value"}.difference(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing {sorted(missing)}")
    frame["country"] = country
    frame["report_qtr"] = _normalize_quarter(frame["last_obs"], f"{path}.last_obs")
    frame["target_qtr"] = _normalize_quarter(frame["target"], f"{path}.target")
    frame["CB_forecast"] = pd.to_numeric(frame["value"], errors="coerce")
    for (iso, report, target), value in SUPPLEMENT_CORRECTIONS.items():
        hit = frame["report_qtr"].eq(report) & frame["target_qtr"].eq(target)
        if iso == country:
            if hit.sum() != 1:
                raise ValueError(f"Correction {iso} {report}->{target} matches {hit.sum()} rows")
            frame.loc[hit, "CB_forecast"] = value
    return frame


def add_supplements(forecasts: pd.DataFrame) -> pd.DataFrame:
    """Append whole reports the workbook lacks; never mix two sources within a report."""
    frames = [forecasts]
    for country in SUPPLEMENT_FILES:
        extra = _load_supplement(country)
        have = forecasts.loc[forecasts["country"].eq(country), "report_qtr"].unique()
        # Fan-chart reports start at the last observed quarter (h = 0), as in the workbook.
        start = extra["pub_q"].eq(extra["last_obs"]) & extra["target"].eq(extra["last_obs"])
        keep = (extra["kind"].eq("forecast") | start) & ~extra["report_qtr"].isin(have)
        frames.append(extra.loc[keep, FORECAST_COLUMNS].dropna(subset=["CB_forecast"]))
    return pd.concat(frames, ignore_index=True)


def load_forecasts() -> pd.DataFrame:
    sheets = pd.read_excel(SOURCE_WORKBOOK, sheet_name=None)
    frames: list[pd.DataFrame] = []
    for sheet_name, sheet in sheets.items():
        missing = set(FORECAST_COLUMNS).difference(sheet.columns)
        if missing:
            raise ValueError(f"Sheet {sheet_name!r} is missing {sorted(missing)}")
        frame = sheet[FORECAST_COLUMNS].copy()
        frame["country"] = frame["country"].fillna(sheet_name).astype(str).str.strip()
        frame["report_qtr"] = _normalize_quarter(
            frame["report_qtr"], f"{sheet_name}.report_qtr"
        )
        frame["target_qtr"] = _normalize_quarter(
            frame["target_qtr"], f"{sheet_name}.target_qtr"
        )
        frame["CB_forecast"] = pd.to_numeric(frame["CB_forecast"], errors="coerce")
        frames.append(frame.dropna(subset=["CB_forecast"]))

    forecasts = add_supplements(pd.concat(frames, ignore_index=True))
    keys = ["country", "report_qtr", "target_qtr"]
    conflicts = forecasts.groupby(keys)["CB_forecast"].nunique().gt(1)
    if conflicts.any():
        examples = conflicts[conflicts].index.tolist()[:5]
        raise ValueError(f"Conflicting forecast duplicates: {examples}")
    return forecasts.drop_duplicates(keys).sort_values(keys).reset_index(drop=True)


def _quarterly_estimate_history(country: str) -> pd.DataFrame:
    path = DIGITIZED_OUTPUT_ROOT / country / "quarterly_estimates.csv"
    if not path.exists():
        return pd.DataFrame()
    frame = pd.read_csv(path)
    required = {"quarter", "series", "inflation_pct_yoy"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Unexpected quarterly-estimates schema: {path}")
    frame = frame[frame["series"].astype(str).str.lower().eq("historical")].copy()
    frame["target_qtr"] = _normalize_quarter(frame["quarter"], str(path))
    frame["realized_CPI"] = pd.to_numeric(
        frame["inflation_pct_yoy"], errors="coerce"
    )
    frame["country"] = country
    frame["actual_source"] = "digitized CB historical (quarterly estimates)"
    return frame[["country", "target_qtr", "realized_CPI", "actual_source"]].dropna(
        subset=["realized_CPI"]
    )


def _merged_forecast_history(country: str) -> pd.DataFrame:
    path = MERGED_FORECAST_ROOT / country / "forecasts.csv"
    if not path.exists():
        return pd.DataFrame()
    frame = pd.read_csv(path)
    required = {"target", "forecast", "h"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Unexpected merged-forecast schema: {path}")
    # Negative horizons are observations before the report vintage. Horizon
    # zero is excluded because its historical/forecast status can be ambiguous.
    frame = frame[pd.to_numeric(frame["h"], errors="coerce").lt(0)].copy()
    frame["target_qtr"] = _normalize_quarter(frame["target"], str(path))
    frame["realized_CPI"] = pd.to_numeric(frame["forecast"], errors="coerce")
    frame["country"] = country
    frame["actual_source"] = "digitized CB historical (merged forecasts)"
    return frame[["country", "target_qtr", "realized_CPI", "actual_source"]].dropna(
        subset=["realized_CPI"]
    )


def load_cb_realized(countries: list[str]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for country in countries:
        history = _quarterly_estimate_history(country)
        if history.empty:
            history = _merged_forecast_history(country)
        if not history.empty:
            frames.append(history)
    if not frames:
        return pd.DataFrame(columns=["country", "target_qtr", "realized_CPI", "actual_source"])

    raw = pd.concat(frames, ignore_index=True)
    medians = (
        raw.groupby(["country", "target_qtr", "actual_source"], as_index=False)
        .agg(realized_CPI=("realized_CPI", "median"), source_observations=("realized_CPI", "size"))
    )
    # Quarters without a CB value: median of the history lines in the supplementary reports.
    for country in SUPPLEMENT_FILES:
        history = _load_supplement(country).query("kind == 'history'")
        have = medians.loc[medians["country"].eq(country), "target_qtr"]
        extra = (
            history[~history["target_qtr"].isin(have)]
            .groupby(["country", "target_qtr"], as_index=False)
            .agg(realized_CPI=("CB_forecast", "median"), source_observations=("CB_forecast", "size"))
            .assign(actual_source="CB report history (re-extracted waves)")
        )
        medians = pd.concat([medians, extra], ignore_index=True)
    return medians


def load_panel_realized(countries: list[str]) -> pd.DataFrame:
    frame = pd.read_csv(GVAR_FILE, usecols=["country", "quarter", "CPI_YoY"])
    frame = frame[frame["country"].isin(countries)].copy()
    frame["target_qtr"] = (
        pd.to_datetime(frame["quarter"], errors="coerce").dt.to_period("Q").astype(str)
    )
    frame["realized_panel"] = pd.to_numeric(frame["CPI_YoY"], errors="coerce")
    frame = frame.dropna(subset=["realized_panel"])
    return (
        frame.sort_values("quarter")
        .drop_duplicates(["country", "target_qtr"], keep="last")
        [["country", "target_qtr", "realized_panel"]]
    )


def build_dashboard_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    forecasts = load_forecasts()
    countries = sorted(forecasts["country"].unique())

    cb = load_cb_realized(countries).rename(
        columns={"realized_CPI": "realized_CB", "actual_source": "realized_CB_source"}
    )
    panel = load_panel_realized(countries)
    # realized table: every quarter from the first report/target to the last, per country
    span = []
    for country, g in forecasts.groupby("country"):
        lo = min(pd.Period(g["report_qtr"].min(), "Q"), pd.Period(g["target_qtr"].min(), "Q"))
        hi = max(pd.Period(g["report_qtr"].max(), "Q"), pd.Period(g["target_qtr"].max(), "Q"))
        span.append(pd.DataFrame({"country": country,
                                  "target_qtr": pd.period_range(lo, hi, freq="Q").astype(str)}))
    realized = (
        pd.concat(span, ignore_index=True)
        .merge(cb, on=["country", "target_qtr"], how="left")
        .merge(panel, on=["country", "target_qtr"], how="left")
    )
    realized["source_observations"] = realized["source_observations"].fillna(0).astype(int)

    dashboard = forecasts.merge(
        realized[["country", "target_qtr", "realized_CB", "realized_CB_source", "realized_panel"]],
        on=["country", "target_qtr"],
        how="left",
        validate="many_to_one",
    )
    dashboard["h"] = (
        pd.PeriodIndex(dashboard["target_qtr"], freq="Q").astype("int64")
        - pd.PeriodIndex(dashboard["report_qtr"], freq="Q").astype("int64")
    )
    dashboard = dashboard[OUTPUT_COLUMNS].sort_values(
        ["country", "report_qtr", "target_qtr"]
    ).reset_index(drop=True)

    source_summary = (
        realized.assign(
            realized_CB_source=realized["realized_CB_source"].fillna("none"),
            has_panel=realized["realized_panel"].notna(),
        )
        .groupby(["country", "realized_CB_source", "has_panel"], as_index=False)
        .agg(quarters=("target_qtr", "size"))
        .sort_values(["country", "realized_CB_source"])
    )
    return dashboard, realized.sort_values(["country", "target_qtr"]), source_summary


def validate_dashboard_data(dashboard: pd.DataFrame, realized: pd.DataFrame) -> None:
    keys = ["country", "report_qtr", "target_qtr"]
    if dashboard.duplicated(keys).any():
        raise ValueError("Dashboard data contains duplicate forecast observations")
    if realized.duplicated(["country", "target_qtr"]).any():
        raise ValueError("Realized CPI table contains duplicate country-quarter rows")


def load_kf_forecasts() -> pd.DataFrame | None:
    if not KF_FILE.exists():
        return None
    return pd.read_csv(KF_FILE)


def write_workbook(
    dashboard: pd.DataFrame, realized: pd.DataFrame, source_summary: pd.DataFrame
) -> None:
    with pd.ExcelWriter(OUTPUT_WORKBOOK, engine="openpyxl") as writer:
        dashboard.to_excel(writer, sheet_name="Forecasts", index=False)
        realized.to_excel(writer, sheet_name="Realized CPI", index=False)
        source_summary.to_excel(writer, sheet_name="Source Summary", index=False)
        kf = load_kf_forecasts()
        if kf is not None:
            kf.to_excel(writer, sheet_name="KF Forecasts", index=False)

        header_fill = PatternFill("solid", fgColor="1F4E78")
        for sheet in writer.book.worksheets:
            sheet.freeze_panes = "A2"
            sheet.auto_filter.ref = sheet.dimensions
            for cell in sheet[1]:
                cell.fill = header_fill
                cell.font = Font(color="FFFFFF", bold=True)
            for column in sheet.columns:
                width = min(48, max(len(str(cell.value or "")) for cell in column) + 2)
                sheet.column_dimensions[column[0].column_letter].width = width


def main() -> None:
    dashboard, realized, source_summary = build_dashboard_data()
    validate_dashboard_data(dashboard, realized)
    write_workbook(dashboard, realized, source_summary)
    print(f"Saved {len(dashboard):,} forecast rows to {OUTPUT_WORKBOOK}")
    print(f"Realized table: {len(realized):,} country-quarter rows; "
          f"CB history {int(realized['realized_CB'].notna().sum())}, "
          f"panel {int(realized['realized_panel'].notna().sum())}; "
          f"KF sheet: {'yes' if KF_FILE.exists() else 'no'}")


if __name__ == "__main__":
    main()
