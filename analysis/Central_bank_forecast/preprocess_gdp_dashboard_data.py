"""Prepare central-bank GDP forecast vintages (COL, THA, MEX, IND) for the Streamlit tab.

Reads existing extractions only (nothing is re-extracted from PDFs) and writes
GDP_dashboard_data.xlsx, the GDP counterpart of CPI_dashboard_data.xlsx:
  COL, THA  TRP_Core_Model/inputs/cb_forecasts/<ISO>_GDP_CB.csv
  MEX       TRP_visualization_Tool/merged_poppy_priority_v2/MEX/GDP_forecasts_Banxico_fanchart.csv
  IND       TRP_visualization_Tool/merged_poppy_priority_v2/IND/GDP_forecasts_MPR.csv

Forecasts: only true forecasts; the last observed point drawn on a chart is history.
realized_CB    first value published in the available reports (GDP is revised, so later reports
               differ); none for IND, whose MPR extraction has no history series
realized_panel GDP_YoY of the current macro panel (latest revision)
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
DASHBOARD_ROOT = HERE.parents[1]
DESKTOP = Path.home() / "Desktop"
VIS_ROOT = Path(os.environ.get("TRP_VISUALIZATION_ROOT", DESKTOP / "TRP_visualization_Tool")).expanduser()
CORE_ROOT = Path(os.environ.get("TRP_CORE_MODEL_ROOT", DESKTOP / "TRP_Core_Model")).expanduser()
PANEL_FILE = DASHBOARD_ROOT / "analysis" / "gvar_panel_streamlit (8 + EGY + PER).csv"
OUTPUT_WORKBOOK = HERE / "GDP_dashboard_data.xlsx"

KEYS = ["country", "report_qtr", "target_qtr"]


def _core(iso: str) -> pd.DataFrame:
    d = pd.read_csv(CORE_ROOT / "inputs" / "cb_forecasts" / f"{iso}_GDP_CB.csv")
    return d.assign(is_forecast=d["series"].eq("forecast"), measure="real GDP y/y")


def _mex() -> pd.DataFrame:
    d = pd.read_csv(VIS_ROOT / "merged_poppy_priority_v2" / "MEX" / "GDP_forecasts_Banxico_fanchart.csv")
    return d.rename(columns={"forecast": "value"}).assign(
        is_forecast=d["series"].eq("forecast"), measure="real GDP y/y, seasonally adjusted")


def _ind() -> pd.DataFrame:
    d = pd.read_csv(VIS_ROOT / "merged_poppy_priority_v2" / "IND" / "GDP_forecasts_MPR.csv")
    # h = -1 is still a projection (the October MPR precedes the Q2 release); h <= -2 is published data.
    return d[d["h"].ge(-1)].rename(columns={"forecast": "value"}).assign(is_forecast=True)


def load_waves() -> pd.DataFrame:
    frames = []
    for iso, d in {"COL": _core("COL"), "THA": _core("THA"), "MEX": _mex(), "IND": _ind()}.items():
        d = d.rename(columns={"report": "report_qtr", "target": "target_qtr"})
        d["country"] = iso
        for col in ("report_qtr", "target_qtr"):
            d[col] = pd.PeriodIndex(d[col], freq="Q").astype(str)
        d["value"] = pd.to_numeric(d["value"], errors="raise")
        frames.append(d[KEYS + ["value", "is_forecast", "measure"]])
    waves = pd.concat(frames, ignore_index=True)
    if waves["value"].isna().any() or waves.duplicated(KEYS).any():
        raise ValueError("GDP waves contain missing values or duplicate country/report/target rows")
    return waves


def load_panel(countries: list[str]) -> pd.DataFrame:
    p = pd.read_csv(PANEL_FILE, usecols=["country", "quarter", "GDP_YoY"])
    p = p[p["country"].isin(countries)].dropna(subset=["GDP_YoY"])
    p["target_qtr"] = pd.to_datetime(p["quarter"]).dt.to_period("Q").astype(str)
    return p.rename(columns={"GDP_YoY": "realized_panel"})[["country", "target_qtr", "realized_panel"]]


def build() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    waves = load_waves()
    forecasts = waves[waves["is_forecast"]].rename(columns={"value": "CB_forecast"})
    first = (
        waves[~waves["is_forecast"]]
        .sort_values(KEYS)
        .drop_duplicates(["country", "target_qtr"], keep="first")
        .rename(columns={"value": "realized_CB"})[["country", "target_qtr", "realized_CB"]]
    )
    spans = []
    for iso, g in forecasts.groupby("country"):
        lo = min(g["report_qtr"].min(), g["target_qtr"].min())
        hi = max(g["report_qtr"].max(), g["target_qtr"].max())
        spans.append(pd.DataFrame({"country": iso, "target_qtr": pd.period_range(lo, hi, freq="Q").astype(str)}))
    realized = (
        pd.concat(spans, ignore_index=True)
        .merge(first, on=["country", "target_qtr"], how="left", validate="one_to_one")
        .merge(load_panel(sorted(forecasts["country"].unique())), on=["country", "target_qtr"],
               how="left", validate="one_to_one")
    )
    out = forecasts.merge(realized, on=["country", "target_qtr"], how="left", validate="many_to_one")
    out["h"] = (pd.PeriodIndex(out["target_qtr"], freq="Q").astype("int64")
                - pd.PeriodIndex(out["report_qtr"], freq="Q").astype("int64"))
    out = out[KEYS + ["h", "CB_forecast", "realized_CB", "realized_panel", "measure"]].sort_values(KEYS)
    summary = out.groupby("country", as_index=False).agg(
        reports=("report_qtr", "nunique"), first_report=("report_qtr", "min"),
        last_report=("report_qtr", "max"), forecast_rows=("h", "size"))
    return out, realized, summary


def main() -> None:
    forecasts, realized, summary = build()
    with pd.ExcelWriter(OUTPUT_WORKBOOK, engine="openpyxl") as writer:
        forecasts.to_excel(writer, sheet_name="Forecasts", index=False)
        realized.to_excel(writer, sheet_name="Realized GDP", index=False)
        summary.to_excel(writer, sheet_name="Source Summary", index=False)
    print(f"Saved {len(forecasts):,} forecast rows to {OUTPUT_WORKBOOK}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
