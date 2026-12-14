"""Climate-corrected central-bank forecasts, shown below the forecast-vintage chart.

Display only. Both CSVs are written by TRP_Core_Model/scripts/export_dashboard_correction.py,
which holds the models (GDP: the two real-time corrections of the Dec 2026 slides; CPI: same framework,
all countries, cpi_correction.py).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from apps.modules.plot_style import render_plotly_chart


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
        "mean). Only the climate effect is added; BanRep has no average error worth correcting."
    ),
}
WARNINGS = {
    ("THA", "GDP"): (
        "The accuracy gain depends on a few unusual years. Without target years 2008, 2009, 2011 and 2014 "
        "(global crisis, flood, coup), the corrected forecast is **less** accurate than BoT's own: "
        "RMSE {rmse_corr:.2f} against {rmse_cb:.2f}."
    ),
    ("COL", "GDP"): (
        "The gain is small and comes from three to four quarters ahead. At shorter horizons the correction "
        "does not improve on BanRep's forecast."
    ),
}
FEW_REPORTS = 15          # fewer corrected reports than this: accuracy is indicative only
CPI_SIGNAL = {"Temperature": "temperature", "Dryness": "dryness"}


def _model_text(path: pd.DataFrame, country: str, variable: str) -> str:
    if variable == "GDP":
        return MODEL_TEXT[(country, variable)]
    signal, lag = path["signal"].iloc[0], int(path["lag"].iloc[0])
    when = "one quarter" if lag == 1 else f"{lag} quarters"
    return (f"Corrected forecast = central bank forecast + a + b × {CPI_SIGNAL.get(signal, signal)} {when} "
            "before the report. It has two parts: the central bank's average past error, and the climate "
            "effect. The climate signal is the most accurate of 16 tested for this country "
            "(ENSO, IOD, temperature, dryness; 1 to 4 quarters before the report).")


def _cpi_verdict(scores: pd.DataFrame) -> tuple[bool, str]:
    """(climate helps, text) from the accuracy over all horizons."""
    row = scores[scores["h"].eq("all")].set_index("sample")
    full = row.loc["all"]
    vs_average = 100 * (1 - full["rmse_corr"] / full["rmse_average"])
    few = full["reports"] < FEW_REPORTS
    if full["gain_pct"] <= 0:
        text = "The correction does **not** improve on the central bank's CPI forecast."
    elif vs_average < 1:
        text = ("The correction is closer to the outcome than the central bank, but the climate signal adds "
                "almost nothing: correcting the average past error alone does as well.")
    else:
        text = (f"Adding the climate signal lowers RMSE by {vs_average:.1f}% compared with correcting the "
                "average past error alone.")
    if few:
        text += (f" Only {int(full['reports'])} reports could be corrected, too few to judge the accuracy.")
    if "ex_events" in row.index and row.loc["ex_events", "n"] < full["n"] and not few:
        ex = row.loc["ex_events"]
        text += (f" Without target years 2022 and 2023 (global inflation), RMSE is {ex['rmse_corr']:.2f} "
                 f"against {ex['rmse_cb']:.2f} for the central bank.")
    if "preselected" in row.index and not few:
        pre = row.loc["preselected"]
        text += (" The signal was chosen with hindsight. If it is chosen at each report from past accuracy "
                 f"only, RMSE is {pre['rmse_corr']:.2f}, against {pre['rmse_cb']:.2f} for the central bank and "
                 f"{pre['rmse_average']:.2f} for the average-error correction.")
    beats_average = "preselected" in row.index and (
        row.loc["preselected", "rmse_corr"] < row.loc["preselected", "rmse_average"])
    return bool(full["gain_pct"] > 0 and vs_average >= 1 and beats_average and not few), text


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
            f"{first['strong_cut']:.2f} in size). The model used only errors already known at that report.")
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
    st.caption(f"All reports, real time, against {actual}. Targets in 2020-2021 are not scored. "
               "Positive reduction = the corrected forecast was closer to the outcome.")
    if variable == "CPI":
        helps, text = _cpi_verdict(mine_scores)
        (st.info if helps else st.warning)(text)
        return
    without = mine_scores[mine_scores["sample"].eq("ex_events") & mine_scores["h"].eq("all")]
    values = without.iloc[0].to_dict() if len(without) else {}
    st.warning(WARNINGS[(country, variable)].format(**values))
