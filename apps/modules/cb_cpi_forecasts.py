"""Interactive central-bank CPI and GDP forecast-vintage visualization.

Data: analysis/Central_bank_forecast/CPI_dashboard_data.xlsx (preprocess_cpi_dashboard_data.py).
Dec 8 2026: two realized CPI lines (the central bank's own history and the macro panel's IMF
CPI_YoY), and a checkbox that overlays the Kalman-filter forecast made at the same report vintage
(dashed; forecast path only, no in-sample history). KF forecasts: pseudo real-time vintages of each
country's approved model (generate_kf_cpi_realtime_vintages.py -> workbook sheet "KF Forecasts").
Dec 13 2026: CPI/GDP switch. GDP (COL, THA, MEX, IND) comes from GDP_dashboard_data.xlsx
(preprocess_gdp_dashboard_data.py); no KF vintages for GDP. Climate-corrected forecasts (CPI: all
countries; GDP: COL and THA) below the chart: cb_correction.py.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from apps.modules.controls import analysis_scope, control_panel
from apps.modules.cb_correction import render_cb_correction
from apps.modules.plot_style import join_to_realized, render_plotly_chart


DASHBOARD_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = DASHBOARD_ROOT / "analysis" / "Central_bank_forecast"


@dataclass(frozen=True)
class VariableConfig:
    name: str
    path: Path
    script: str
    realized_sheet: str
    key: str  # widget-key prefix
    panel_label: str
    panel_source: str
    cb_hist_label: str


VARIABLES = {
    "CPI": VariableConfig(
        "CPI", DATA_DIR / "CPI_dashboard_data.xlsx", "preprocess_cpi_dashboard_data.py",
        "Realized CPI", "cb_cpi", "Realized CPI (IMF, panel)",
        "IMF IFS, quarterly-average YoY, updated macro panel",
        "Realized CPI (central bank history)",
    ),
    "GDP": VariableConfig(
        "GDP", DATA_DIR / "GDP_dashboard_data.xlsx", "preprocess_gdp_dashboard_data.py",
        "Realized GDP", "cb_gdp", "Realized GDP (macro panel, latest revision)",
        "real GDP YoY, updated macro panel",
        "Realized GDP (first published in CB reports)",
    ),
}

GDP_NOTES = {
    "COL": "COL: midpoint of the central fan band, or the published Excel annex value where available.",
    "THA": "THA: midpoint of the darkest fan band, read from the report charts. "
           "No forecast for 2025Q1: that report has scenarios only.",
    "MEX": "MEX: seasonally adjusted YoY, read from Banxico fan charts (approximate, roughly ±0.2 pp). "
           "Some reports lack the final quarter of the path; no 2020 reports.",
    "IND": "IND: projections stated in RBI Monetary Policy Reports (about two per year). "
           "Forecasts for the next fiscal year may come from RBI's structural model.",
}
COVID_START, COVID_END = pd.Period("2020Q1", freq="Q"), pd.Period("2021Q4", freq="Q")


def _quarter_cols(frame: pd.DataFrame, *cols: str) -> pd.DataFrame:
    for col in cols:
        frame[col] = frame[col].astype(str)
        frame[col.replace("_qtr", "_period")] = pd.PeriodIndex(frame[col], freq="Q")
    return frame


@st.cache_data(show_spinner=False)
def load_cb_dashboard_data(path: str, modified_ns: int, realized_sheet: str, script: str) -> dict[str, pd.DataFrame]:
    del modified_ns
    sheets = pd.read_excel(path, sheet_name=None)
    forecasts = sheets["Forecasts"]
    required = {"country", "report_qtr", "target_qtr", "h", "CB_forecast", "realized_CB", "realized_panel"}
    missing = required.difference(forecasts.columns)
    if missing:
        raise ValueError(
            f"Central-bank workbook is missing {sorted(missing)}; rerun "
            f"analysis/Central_bank_forecast/{script}"
        )
    forecasts = _quarter_cols(forecasts.copy(), "report_qtr", "target_qtr")
    for col in ("CB_forecast", "realized_CB", "realized_panel"):
        forecasts[col] = pd.to_numeric(forecasts[col], errors="coerce")
    realized = _quarter_cols(sheets[realized_sheet].copy(), "target_qtr")
    for col in ("realized_CB", "realized_panel"):
        realized[col] = pd.to_numeric(realized[col], errors="coerce")
    out = {
        "forecasts": forecasts.sort_values(["country", "report_period", "target_period"]),
        "realized": realized.sort_values(["country", "target_period"]),
    }
    if "KF Forecasts" in sheets:
        kf = _quarter_cols(sheets["KF Forecasts"].copy(), "report_qtr", "target_qtr")
        kf["KF_forecast"] = pd.to_numeric(kf["KF_forecast"], errors="coerce")
        out["kf"] = kf
    return out


def _complete_quarter_grid(
    frame: pd.DataFrame, value_column: str, start: pd.Period, end: pd.Period
) -> pd.DataFrame:
    periods = pd.period_range(start, end, freq="Q")
    values = (
        frame.drop_duplicates("target_period", keep="last")
        .set_index("target_period")[value_column]
        .reindex(periods)
    )
    return pd.DataFrame(
        {
            "period": periods,
            "date": periods.to_timestamp(how="end").normalize(),
            "value": values.to_numpy(),
            "quarter": periods.astype(str),
        }
    )


def _line(grid: pd.DataFrame, name: str, color: str, *, width=2.5, dash=None, size=5,
          label="Value", extra: str | None = None) -> go.Scatter:
    custom = np.column_stack([grid["quarter"], np.repeat(extra or "", len(grid))])
    hover = f"Quarter: %{{customdata[0]}}<br>{label}: %{{y:.2f}}%"
    if extra:
        hover += "<br>%{customdata[1]}"
    return go.Scatter(
        x=grid["date"], y=grid["value"], mode="lines+markers", name=name,
        line=dict(color=color, width=width, dash=dash), marker=dict(size=size),
        connectgaps=False, customdata=custom, hovertemplate=hover + "<extra></extra>",
    )


def _span(country_data: pd.DataFrame) -> tuple[pd.Period, pd.Period]:
    start = min(country_data["target_period"].min(), country_data["report_period"].min())
    end = max(country_data["target_period"].max(), country_data["report_period"].max())
    return start, end


def _report_marker(fig: go.Figure, selected_period: pd.Period, label: str) -> None:
    selected_date = selected_period.to_timestamp(how="end").normalize()
    fig.add_shape(type="line", x0=selected_date, x1=selected_date, y0=0, y1=1, xref="x",
                  yref="paper", line=dict(color="#64748B", dash="dot", width=1.5))
    fig.add_annotation(x=selected_date, y=1, xref="x", yref="paper", text=label,
                       showarrow=False, yshift=12, font=dict(color="#475569"))


def _y_range(*arrays) -> list[float] | None:
    values = np.concatenate([np.asarray(a, float).ravel() for a in arrays])
    values = values[np.isfinite(values)]
    if not values.size:
        return None
    low, high = float(values.min()), float(values.max())
    padding = max((high - low) * 0.08, 0.5)
    return [low - padding, high + padding]


def build_cb_forecast_figure(
    country_data: pd.DataFrame,
    realized_data: pd.DataFrame,
    selected_report: str,
    previous_report: str | None,
    kf_data: pd.DataFrame | None = None,
    latest_kf_report: str | None = None,
    config: VariableConfig = VARIABLES["CPI"],
) -> go.Figure:
    country = str(country_data["country"].iloc[0])
    selected_period = pd.Period(selected_report, freq="Q")
    latest_period = pd.Period(latest_kf_report, freq="Q") if latest_kf_report else None
    start, end = _span(country_data)
    if kf_data is not None and not kf_data.empty:
        shown = [selected_period] + ([latest_period] if latest_period is not None else [])
        kf_targets = kf_data.loc[kf_data["report_period"].isin(shown), "target_period"]
        if len(kf_targets):
            end = max(end, kf_targets.max())

    fig = go.Figure()
    panel = _complete_quarter_grid(realized_data, "realized_panel", start, end)
    fig.add_trace(_line(panel, config.panel_label, "#111111", label=f"Realized {config.name}",
                        extra=f"Source: {config.panel_source}"))
    cb_hist = _complete_quarter_grid(realized_data, "realized_CB", start, end)
    if cb_hist["value"].notna().any():
        fig.add_trace(_line(cb_hist, config.cb_hist_label, "#9CA3AF", width=2, dash="dot", size=4,
                            label="CB history", extra="Source: central-bank reports (digitized)"))

    selected = _complete_quarter_grid(
        country_data[country_data["report_period"].eq(selected_period)], "CB_forecast", start, end)
    fig.add_trace(_line(selected, f"CB forecast: {selected_report}", "#1769AA", width=3, size=7,
                        label="CB forecast", extra=f"Report vintage: {selected_report}"))
    if previous_report is not None:
        previous = _complete_quarter_grid(
            country_data[country_data["report_period"].eq(pd.Period(previous_report, freq="Q"))],
            "CB_forecast", start, end)
        fig.add_trace(_line(previous, f"Previous forecast: {previous_report}", "#D97706", dash="dash",
                            size=6, label="CB forecast", extra=f"Report vintage: {previous_report}"))
    known = pd.Series(panel["value"].fillna(cb_hist["value"]).to_numpy(), index=pd.DatetimeIndex(panel["date"]))
    join_to_realized(fig, known, f"CB forecast: {selected_report}")
    if previous_report is not None:
        join_to_realized(fig, known, f"Previous forecast: {previous_report}")
    extra_values = []
    if kf_data is not None and not kf_data.empty:
        # h = 0 row = CPI of the report quarter (observed, or ragged-edge nowcast): the line starts there.
        kf_rows = kf_data.loc[kf_data["report_period"].eq(selected_period), ["target_period", "KF_forecast"]]
        kf_sel = _complete_quarter_grid(kf_rows, "KF_forecast", start, end)
        fig.add_trace(_line(kf_sel, f"Kalman filter: {selected_report}", "#16A34A", width=2.5, dash="dash",
                            size=6, label="KF forecast", extra="Pseudo real-time, approved model"))
        extra_values.append(kf_sel["value"])
        if latest_period is not None:
            # Latest KF forecast with all data available today (not comparable with this CB report).
            latest_rows = kf_data.loc[kf_data["report_period"].eq(latest_period), ["target_period", "KF_forecast"]]
            kf_latest = _complete_quarter_grid(latest_rows, "KF_forecast", start, end)
            fig.add_trace(_line(kf_latest, f"KF latest forecast (data to {latest_kf_report})", "#7C3AED",
                                width=2.5, dash="dot", size=6, label="KF latest",
                                extra=f"Data up to {latest_kf_report}"))
            extra_values.append(kf_latest["value"])

    _report_marker(fig, selected_period, f"Report {selected_report}")
    fig.update_layout(
        # title at the top edge; the top margin leaves room for a legend of two rows below it
        title=dict(text=f"{country}: Central bank {config.name} forecast vintage {selected_report}",
                   yref="container", y=0.98, yanchor="top"),
        xaxis_title="Calendar quarter",
        yaxis_title=f"{config.name} YoY (%)",
        hovermode="x unified",
        height=665,
        margin=dict(l=35, r=20, t=130, b=45),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    fig.update_xaxes(range=[start.start_time, end.end_time], dtick="M12", tickformat="%Y")
    if config.name == "GDP":
        # COVID swings (-20% to +20%) would flatten every other year: leave those quarters out of
        # the axis range, except where the displayed forecasts themselves cover them.
        keep = ~panel["period"].between(COVID_START, COVID_END)
        other = country_data.loc[~country_data["target_period"].between(COVID_START, COVID_END), "CB_forecast"]
        y_range = _y_range(other, panel.loc[keep, "value"], cb_hist.loc[keep, "value"], selected["value"],
                           *([previous["value"]] if previous_report is not None else []))
    else:
        y_range = _y_range(country_data["CB_forecast"], panel["value"], cb_hist["value"], *extra_values)
    fig.update_yaxes(
        range=y_range,
        zeroline=True, zerolinecolor="#CBD5E1")
    return fig


@st.fragment                                      # selections here refresh this tab only
def render_cb_forecasts(default_country: str | None = None, country_label_func=str) -> None:
    country_col, variable_col = analysis_scope(
        "cb", "Applies to this tab.\n\nCountry: central banks with forecast data for the chosen variable."
        "\n\nVariable: CPI inflation or GDP growth.")
    variable = variable_col.selectbox("Variable", list(VARIABLES), key="cb_variable")
    st.subheader("Central Bank Forecast Revisions")
    config = VARIABLES[variable]
    if not config.path.exists():
        st.warning(
            f"{variable} dashboard data is unavailable. Run "
            f"`analysis/Central_bank_forecast/{config.script}`."
        )
        return

    try:
        data = load_cb_dashboard_data(
            str(config.path), config.path.stat().st_mtime_ns, config.realized_sheet, config.script)
    except (OSError, ValueError, KeyError) as exc:
        st.error(f"Could not load {variable} dashboard data: {exc}")
        return
    forecasts = data["forecasts"]

    countries = sorted(forecasts["country"].dropna().unique())
    if not countries:
        st.info(f"No central-bank {variable} forecasts are available.")
        return
    # keep the country when the variable changes, if that central bank forecasts both
    wanted = st.session_state.get("_cb_country", default_country)
    if f"{config.key}_country" not in st.session_state:
        st.session_state[f"{config.key}_country"] = wanted if wanted in countries else countries[0]
    selected_country = country_col.selectbox(
        "Country", countries, format_func=country_label_func, key=f"{config.key}_country")
    if wanted not in countries:
        st.caption(f"No {variable} forecasts for {country_label_func(wanted)}; showing {country_label_func(selected_country)}.")
    else:
        st.session_state["_cb_country"] = selected_country

    vintage_col, previous_col, kf_col = control_panel("cb_vintage").columns(
        [2.8, 1.5, 1.5], vertical_alignment="center"
    )
    country_data = forecasts[forecasts["country"].eq(selected_country)].copy()
    realized_data = data["realized"][data["realized"]["country"].eq(selected_country)].copy()
    kf_all = data.get("kf")
    kf_data = kf_all[kf_all["country"].eq(selected_country)].copy() if kf_all is not None else None
    report_periods = sorted(country_data["report_period"].unique())
    report_labels = [str(period) for period in report_periods]
    with vintage_col:
        selected_report = st.select_slider(
            "Report vintage",
            options=report_labels,
            value=report_labels[-1],
            key=f"{config.key}_vintage_{selected_country}",
        )
    with previous_col:
        show_previous = st.checkbox(
            "Show previous report forecast", value=False, key=f"{config.key}_previous"
        )

    with kf_col:
        show_kf = st.checkbox(
            "Show Kalman filter forecast", value=False, key=f"{config.key}_show_kf",
            disabled=kf_data is None or kf_data.empty,
            help="Not available for GDP yet." if variable == "GDP" else None,
        )

    selected_index = report_labels.index(selected_report)
    previous_report = (
        report_labels[selected_index - 1]
        if show_previous and selected_index > 0
        else None
    )
    st.caption(f"Selected report vintage: **{selected_report}**")
    # On the latest CB report, also draw the KF's latest forecast when the KF has newer data.
    latest_kf_report = None
    if show_kf and kf_data is not None and not kf_data.empty and selected_index == len(report_labels) - 1:
        kf_reports = kf_data.loc[kf_data["h"].gt(0), "report_period"]
        if len(kf_reports) and kf_reports.max() > pd.Period(selected_report, freq="Q"):
            latest_kf_report = str(kf_reports.max())
    figure = build_cb_forecast_figure(
        country_data, realized_data, selected_report, previous_report,
        kf_data if show_kf else None, latest_kf_report, config,
    )
    render_plotly_chart(figure, width="stretch", key=f"{config.key}_forecast_chart")
    st.caption(
        f"Black: {config.panel_label} ({config.panel_source}). "
        f"Grey dotted: {config.cb_hist_label}, where available."
    )
    if variable == "GDP":
        note = GDP_NOTES.get(selected_country, "")
        measures = country_data.loc[country_data["report_qtr"].eq(selected_report), "measure"].unique()
        if any("GVA" in str(m) for m in measures):
            note += (f" **The {selected_report} report projects GVA, not GDP**, so it is not directly "
                     "comparable with the realized line.")
        st.caption(f"{note} The vertical axis is set without 2020-2021 unless the displayed forecast "
                   "covers those quarters.")

    if show_kf:
        sel = kf_data[kf_data["report_qtr"].eq(selected_report)]
        has_kf = sel["h"].gt(0).any()
        spec = kf_data["spec"].iloc[0] if "spec" in kf_data else "?"
        imputed = sel["ragged_imputed"].dropna().astype(str) if "ragged_imputed" in sel else pd.Series(dtype=str)
        imputed = imputed[imputed.str.len() > 0]
        if has_kf and len(imputed):
            st.caption(
                "Ragged edge: values missing from the IMF panel in the latest quarters were taken from "
                "the central bank's own report where available (marked ←CB), otherwise filled with the "
                f"KF's own prediction before forecasting ({imputed.iloc[0].replace('<-CB', ' ←CB')})."
            )
        if has_kf:
            st.caption(
                f"Green dashed: Kalman-filter forecast at report {selected_report} — approved model "
                f"({spec}, discount KF), filtered on data up to and including {selected_report} (starts at "
                "that quarter's CPI: realized, or a nowcast if not yet published); forecast path only, pseudo real-time; exogenous path = "
                "realized values, then the dashboard's exogenous forecast path."
            )
        else:
            st.info(f"No Kalman-filter forecast for report {selected_report} (KF vintages start later).")
        if latest_kf_report:
            latest = kf_data[kf_data["report_qtr"].eq(latest_kf_report)]
            note = latest["ragged_imputed"].dropna().astype(str) if "ragged_imputed" in latest else pd.Series(dtype=str)
            note = note[note.str.len() > 0]
            st.caption(
                f"Purple dotted: KF latest forecast — same model, all data available now (up to "
                f"{latest_kf_report}), starting at that quarter's CPI"
                + (f"; filled: {note.iloc[0].replace('<-CB', ' ←CB')}" if len(note) else "")
                + f". It uses information the {selected_report} CB report did not have, so compare it with the "
                "CB path only as today's view, not as a like-for-like forecast test."
            )

    render_cb_correction(selected_country, variable, selected_report, realized_data)
