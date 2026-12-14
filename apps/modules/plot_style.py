from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


DASHBOARD_FONT_STATE_KEY = "dashboard_font_size"
MIN_DASHBOARD_FONT_SIZE = 14
MAX_DASHBOARD_FONT_SIZE = 24


def configured_dashboard_font_size() -> int:
    """Return the static Streamlit theme size used as the session default."""
    configured = st.get_option("theme.baseFontSize")
    return int(configured) if configured else 16


def dashboard_font_size() -> int:
    """Return the current session's interface font size."""
    value = st.session_state.get(
        DASHBOARD_FONT_STATE_KEY,
        configured_dashboard_font_size(),
    )
    return max(MIN_DASHBOARD_FONT_SIZE, min(MAX_DASHBOARD_FONT_SIZE, int(value)))


def plot_font_size() -> int:
    """Keep chart text slightly more compact than surrounding interface text."""
    return max(12, dashboard_font_size() - 1)


def apply_plot_fonts(fig: go.Figure) -> go.Figure:
    """Apply the session font preference to Plotly text elements."""
    size = plot_font_size()
    fig.update_layout(
        font=dict(size=size),
        title=dict(text=fig.layout.title.text or "", font=dict(size=size + 2)),   # no text would show "undefined"
        legend=dict(
            font=dict(size=size),
            title=dict(font=dict(size=size)),
        ),
    )
    fig.update_xaxes(
        title_font=dict(size=size),
        tickfont=dict(size=size),
    )
    fig.update_yaxes(
        title_font=dict(size=size),
        tickfont=dict(size=size),
    )
    for annotation in fig.layout.annotations or ():
        annotation.font = dict(size=size)
    return fig


def render_plotly_chart(fig: go.Figure, *args: Any, **kwargs: Any):
    """Render a Plotly figure using the dashboard's session font preference."""
    return st.plotly_chart(apply_plot_fonts(fig), *args, **kwargs)


def join_to_realized(fig, realized, name: str, max_gap: int = 4) -> None:
    """Draw a link from the last realized value before the forecast to the first point of trace `name`.

    realized: values indexed by quarter-end date. The link has no marker, hover or legend entry, so the
    realized value is not presented as a forecast; it is hidden together with the forecast line.
    """
    trace = next(t for t in fig.data if t.name == name)
    points = pd.Series(np.asarray(trace.y, float), index=pd.DatetimeIndex(trace.x)).dropna()
    if points.empty:
        return
    before = realized.dropna()
    before = before[before.index < points.index[0]]
    if before.empty or (points.index[0] - before.index[-1]).days > 92 * max_gap + 2:
        return
    trace.legendgroup = name
    fig.add_trace(go.Scatter(
        x=[before.index[-1], points.index[0]], y=[before.iloc[-1], points.iloc[0]], mode="lines", line=trace.line,
        name=name, legendgroup=name, showlegend=False, hoverinfo="skip"))
