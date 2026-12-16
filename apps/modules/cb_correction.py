"""Climate-corrected central-bank forecasts, shown below the forecast-vintage chart.

Display only. Both CSVs are written by TRP_Core_Model/scripts/export_dashboard_correction.py,
which holds the models (GDP: signals of the Dec 2026 slides; CPI: all
countries, cpi_correction.py). Judgements on the models stay off the page: TRP_Core_Model/docs/correction_evaluation.md.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from apps.modules.plot_style import join_to_realized, render_plotly_chart


DATA_DIR = Path(__file__).resolve().parents[2] / "analysis" / "Central_bank_forecast"
PATHS, RMSE = DATA_DIR / "CB_correction_paths.csv", DATA_DIR / "CB_correction_rmse.csv"
BLACK, BLUE, RED = "#111111", "#1769AA", "#C0392B"
HISTORY_QUARTERS = 8

MODEL_TEXT = {
    ("THA", "GDP"): (
        "Corrected forecast = BoT forecast + a + b × ENSO two quarters before the report. "
        "It has two parts: BoT's average past error, and the ENSO effect."
    ),
    ("COL", "GDP"): (
        "Corrected forecast = BanRep forecast + b × (Western V one quarter before the report − its past "
        "mean). Only the climate effect is added."
    ),
}
TOLERANCE_TEXT = ("Before the fit, errors for 2020-2023 targets (COVID and global inflation) are scaled down "
                  "to the average size of the errors in other years.")
CPI_SIGNAL = {"Temperature": "temperature", "Dryness": "dryness"}


def _model_text(path: pd.DataFrame, country: str, variable: str) -> str:
    if variable == "GDP":
        return f"{MODEL_TEXT[(country, variable)]} {TOLERANCE_TEXT}"
    signal, lag = path["signal"].iloc[0], int(path["lag"].iloc[0])
    when = "one quarter" if lag == 1 else f"{lag} quarters"
    return (f"Corrected forecast = central bank forecast + a + b × {CPI_SIGNAL.get(signal, signal)} {when} "
            "before the report. It has two parts: the central bank's average past error, and the climate "
            "effect. " + TOLERANCE_TEXT)


def _data_text(path: pd.DataFrame) -> str:
    data_to = path["data_to"].iloc[0] if "data_to" in path else None
    if pd.isna(data_to):
        return "The model used only errors already known at that report."
    text = f"This is the latest report, so the model used all CPI data available now, up to {data_to}."
    if path["corrected"].isna().any():
        text += " The corrected forecast starts after that quarter."
    return text


@st.cache_data(show_spinner=False)
def _load(path: str, modified_ns: int) -> pd.DataFrame:
    del modified_ns
    return pd.read_csv(path, dtype={"h": str} if "rmse" in path else None)


def _dates(quarters) -> pd.DatetimeIndex:
    return pd.PeriodIndex(quarters, freq="Q").to_timestamp(how="end").normalize()


def correction_figure(path: pd.DataFrame, realized: pd.Series, country: str, variable: str,
                      report: str, realized_label: str) -> go.Figure:
    """realized: value by target quarter label."""
    start = pd.Period(path["target_qtr"].iloc[0], freq="Q") - HISTORY_QUARTERS
    end = pd.Period(path["target_qtr"].iloc[-1], freq="Q")
    grid = pd.period_range(start, end, freq="Q").astype(str)
    series = [
        (realized_label, realized.reindex(grid), BLACK, "solid", 2.5),
        (f"CB forecast: {report}", path.set_index("target_qtr")["CB_forecast"], BLUE, "solid", 3),
        ("Corrected forecast", path.set_index("target_qtr")["corrected"], RED, "dash", 3),
    ]
    fig = go.Figure()
    for name, values, color, dash, width in series:
        fig.add_trace(go.Scatter(
            x=_dates(values.index), y=values.to_numpy(), mode="lines+markers", name=name,
            line=dict(color=color, dash=dash, width=width), marker=dict(size=7), connectgaps=False,
            hovertemplate=f"{name}: %{{y:.2f}}%<extra></extra>"))
    known = pd.Series(series[0][1].to_numpy(), index=_dates(grid))
    for name, *_ in series[1:]:
        join_to_realized(fig, known, name)
    ticks = list(grid)[::2]
    fig.update_layout(
        title=dict(text=f"{country}: {variable} forecast of report {report}, before and after the correction",
                   yref="container", y=0.98, yanchor="top"),
        yaxis_title=f"{variable} YoY (%)", hovermode="x unified", height=450,
        margin=dict(l=35, r=20, t=110, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0))
    fig.update_xaxes(tickvals=_dates(ticks), ticktext=ticks)
    fig.update_yaxes(zeroline=True, zerolinecolor="#CBD5E1")
    return fig


def _path_table(path: pd.DataFrame, realized: pd.Series, realized_label: str) -> pd.DataFrame:
    table = pd.DataFrame({
        "Target quarter": path["target_qtr"], "CB forecast": path["CB_forecast"],
        "Average past error": path["average_part"], "Climate effect": path["climate_part"],
        "Corrected": path["corrected"],
        realized_label: path["target_qtr"].map(realized),
    })
    if path["average_part"].abs().max() < 1e-6:
        table = table.drop(columns="Average past error")
    if table[realized_label].isna().all():
        table = table.drop(columns=realized_label)
    return table


def _rmse_table(scores: pd.DataFrame) -> pd.DataFrame:
    rows = scores[scores["sample"].eq("all")]
    strong = scores[scores["sample"].eq("regime")].set_index("h")["gain_pct"]
    table = pd.DataFrame({
        "Quarters ahead": rows["h"].replace("all", "All"), "Forecasts": rows["n"],
        "CB RMSE": rows["rmse_cb"], "Average-error correction RMSE": rows["rmse_average"],
        "Corrected RMSE": rows["rmse_corr"],
        "RMSE reduction (%)": rows["gain_pct"],
        "Reduction, strong signal only (%)": rows["h"].map(strong),
    })
    return table.dropna(axis=1, how="all")          # the average-error column exists for CPI only


def render_cb_correction(country: str, variable: str, report: str, realized_data: pd.DataFrame) -> None:
    st.divider()
    st.subheader("Climate-Corrected Forecast")
    if not (PATHS.exists() and RMSE.exists()):
        st.info("No correction data. Run `TRP_Core_Model/scripts/export_dashboard_correction.py`.")
        return
    paths = _load(str(PATHS), PATHS.stat().st_mtime_ns)
    scores = _load(str(RMSE), RMSE.stat().st_mtime_ns)
    mine = paths[paths["country"].eq(country) & paths["variable"].eq(variable)]
    if mine.empty:
        available = paths[["country", "variable"]].drop_duplicates()
        names = "; ".join(f"{v}: {', '.join(g['country'])}" for v, g in available.groupby("variable"))
        st.info(f"No climate correction for {country} {variable}. Available: {names}. "
                "Change the variable and country at the top of this tab.")
        return
    path = mine[mine["report_qtr"].eq(report)]
    st.markdown(_model_text(mine, country, variable))
    if path.empty:
        st.info(f"No correction for report {report}: it needs at least 16 earlier forecast errors per "
                f"horizon. The first corrected report is {mine['report_qtr'].min()}.")
    else:
        first = path.iloc[0]
        st.caption(
            f"Report {report}: {first['signal']} was {first['x']:+.2f} in {first['x_quarter']}, "
            f"a {'strong' if first['strong'] else 'weak'} signal (strong means above "
            f"{first['strong_cut']:.2f} in size). {_data_text(path)}")
        realized = realized_data.drop_duplicates("target_qtr").set_index("target_qtr")
        realized_label = "Realized (first release)" if variable == "GDP" else "Realized"
        realized = (realized["realized_CB"] if variable == "GDP"
                    else realized["realized_CB"].fillna(realized["realized_panel"]))
        render_plotly_chart(correction_figure(path, realized, country, variable, report, realized_label),
                            width="stretch", key=f"cb_correction_{country}_{variable}")
        number = st.column_config.NumberColumn(format="%.2f")
        table = _path_table(path, realized, realized_label)
        st.dataframe(table, hide_index=True, width="stretch",
                     column_config={c: number for c in table.columns[1:]})
        if path["h"].max() > 4:
            st.caption("Beyond four quarters ahead, the four-quarter correction is used.")

    st.markdown("**Historical Accuracy of the Correction**")
    mine_scores = scores[scores["country"].eq(country) & scores["variable"].eq(variable)]
    table = _rmse_table(mine_scores)
    st.dataframe(table, hide_index=True, width="stretch", column_config={
        **{c: st.column_config.NumberColumn(format="%.2f") for c in table.columns if "RMSE" in c and "(%)" not in c},
        **{c: st.column_config.NumberColumn(format="%+.1f") for c in table.columns if "(%)" in c}})
    actual = ("first-release values" if variable == "GDP" else
              "CPI from central bank reports, or from the IMF where the reports have none")
    scope = "Targets in 2020-2021 are not scored." if variable == "GDP" else "Targets in 2020-2023 are included."
    st.caption(f"All reports, real time, against {actual}. {scope} "
               "Positive reduction = the corrected forecast was closer to the outcome.")
