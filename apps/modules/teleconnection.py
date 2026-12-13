"""Teleconnection tab: climate responses to ENSO, episodes, country groups, and CPI forecast errors.

Display only. All numbers come from analysis/teleconnection/teleconnection_dashboard.json, written by
TRP_Core_Model/scripts/export_dashboard_teleconnection.py, where the methods live.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from apps.modules.controls import control_panel
from apps.modules.plot_style import render_plotly_chart


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "analysis" / "teleconnection" / "teleconnection_dashboard.json"

RED, OCHRE, BLUE, GREY = "#C85737", "#D9A441", "#3F72A3", "#9A9A9A"
INK, GRID, LAND = "#1F1F1F", "#E6E6E6", "#F1F1F1"
DIVERGING = [[0, BLUE], [.25, "#A9C0D6"], [.5, "#F5F5F5"], [.75, "#E5B3A3"], [1, RED]]
CLIMATE = {"heat_and_dry": ("Higher temperature, drier", RED), "heat_only": ("Higher temperature", OCHRE),
           "dry_only": ("Wetter conditions", BLUE), "none": ("No clear response", GREY)}
CLIMATE_CLUSTERS = {"Higher temperature": OCHRE, "Higher temperature, drier": RED, "Weak or wetter": "#8A8A8A"}
CLUSTER_LABEL = dict(zip(("Hotter", "Hotter and drier", "Weak or wetter"), CLIMATE_CLUSTERS))     # names used in Core -> shown here
ERROR_CLUSTERS = {"South America": OCHRE, "Southeast Asia": RED, "Mexico": BLUE}
STATES = ("up", "normal", "down", "few", "none")
STATE_COLOR = {"up": RED, "normal": "#D2D2D2", "down": BLUE, "few": "#E9E9E9", "none": "#FAFAFA"}
SYMBOL = {"up": "↑", "down": "↓", "normal": "≈", "few": "?", "none": "–"}
HEAT_TEXT = {"up": "Higher temperature", "normal": "Near normal", "down": "Lower temperature"}
CPI_TEXT = {"up": "Central bank underestimated CPI", "normal": "Near normal", "down": "Central bank overestimated CPI",
            "few": "Too few quarters", "none": "No forecast data"}
CPI_LEGEND = {"up": "CPI underestimated", "normal": "Near normal", "down": "CPI overestimated", "few": "Too few quarters"}
PHASES = {"El Niño": "el_nino", "La Niña": "la_nina"}
LABEL_SIDE = {"BRA": "middle center", "THA": "top center", "IDN": "bottom center", "PHL": "middle right", "KEN": "middle right",
              "ZAF": "middle right", "EGY": "middle right"}                  # all others: middle left
BASES = {"Climate response": "climate", "CPI forecast errors": "errors"}


@st.cache_data(show_spinner=False)
def _load(path: str, modified_ns: int) -> dict:
    del modified_ns
    data = json.loads(Path(path).read_text())
    climate = data["reasons"]["climate"]
    climate["tree"]["groups"] = {c: CLUSTER_LABEL[g] for c, g in climate["tree"]["groups"].items()}
    climate["mean"] = {CLUSTER_LABEL[g]: v for g, v in climate["mean"].items()}
    return data


def _minus(value: float, digits: int = 2, sign: bool = True) -> str:
    value = round(value, digits) + 0.                                  # no "−0.00"
    return f"{value:{'+' if sign and value else ''}.{digits}f}".replace("-", "−")


# ---------------------------------------------------------------- maps
def _map(shapes: dict, groups: list[tuple[str, str, list[str]]], hover: dict[str, str], labels: dict[str, str], *,
         height: int, title: str | None = None, faded=()) -> go.Figure:
    """groups: (legend name, colour, countries). Outlines are projected in advance, so they are drawn as plain shapes."""
    def shape(outline, color, **kwargs):
        return go.Scatter(x=outline["x"], y=outline["y"], mode="lines", fill="toself", fillcolor=color,
                          line=dict(color="white", width=.7), showlegend=False, **kwargs)
    fig = go.Figure(shape(shapes["land"], LAND, hoverinfo="skip"))
    for name, color, members in groups:
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=name, marker=dict(size=13, color=color, symbol="square")))
        for c in members:
            fig.add_trace(shape(shapes["countries"][c], color, hoveron="fills", text=hover[c], hoverinfo="text", name="",
                                opacity=.22 if c in faded else 1, hoverlabel=dict(bgcolor="white", font_color=INK)))
    fig.add_trace(go.Scatter(
        x=[shapes["labels"][c][0] for c in labels], y=[shapes["labels"][c][1] for c in labels], text=list(labels.values()), mode="text",
        textposition=[LABEL_SIDE.get(c, "middle left") for c in labels], hoverinfo="skip", showlegend=False,
        textfont=dict(color=["#B0B0B0" if c in faded else INK for c in labels])))
    fig.update_xaxes(range=shapes["x"], visible=False, fixedrange=True)
    fig.update_yaxes(range=shapes["y"], visible=False, fixedrange=True, scaleanchor="x")
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=42 if title else 5, b=0), dragmode=False, plot_bgcolor="white", hovermode="closest",
                      legend=dict(orientation="h", yanchor="top", y=0, x=0, itemclick=False, itemdoubleclick=False))
    if title:
        fig.update_layout(title=dict(text=title, x=0))
    return fig


def climate_map(data: dict) -> go.Figure:
    t = pd.DataFrame(data["climate"]).set_index("country")
    names, star = data["names"], data["seasonal_dryness"]
    hover = {c: f"<b>{names[c]}</b><br>Temperature: {_minus(r.heat_r)}<br>Dryness: {_minus(r.dry_r)}" for c, r in t.iterrows()}
    groups = [(name, color, list(t.index[t.group.eq(key)])) for key, (name, color) in CLIMATE.items()]
    return _map(data["map"], groups, hover, {c: names[c] + ("*" if c in star else "") for c in t.index}, height=430)


def episode_maps(cells: pd.DataFrame, names: dict, shapes: dict) -> tuple[go.Figure, go.Figure]:
    t = cells.set_index("country")
    figs = []
    for col, words, title in (("heat", HEAT_TEXT, "Local temperature"), ("cpi", CPI_TEXT, "CPI forecast error")):
        state = t[f"{col}_state"]
        unit = "standard deviations" if col == "heat" else "times its usual error"
        hover = {c: f"<b>{names[c]}</b><br>{words[state[c]]}"
                    + (f"<br>{_minus(t.loc[c, col], 1)} {unit}" if pd.notna(t.loc[c, col]) else "") for c in t.index}
        legend = HEAT_TEXT if col == "heat" else CPI_LEGEND
        groups = [(f"{SYMBOL[s]} {legend[s]}", STATE_COLOR[s], list(state.index[state.eq(s)])) for s in STATES[:4] if s in legend]
        labels = {c: f"{SYMBOL[state[c]]} {c}" for c in t.index if state[c] != "none"}
        figs.append(_map(shapes, groups, hover, labels, height=330, title=title))
    return figs[0], figs[1]


# ---------------------------------------------------------------- country groups
def group_colors(basis: str) -> dict[str, str]:
    return CLIMATE_CLUSTERS if basis == "climate" else ERROR_CLUSTERS


def cluster_map(data: dict, basis: str, chosen: str | None) -> go.Figure:
    member = data["reasons"][basis]["tree"]["groups"]
    star = data["cluster_tests"]["unsettled"] if basis == "climate" else ()
    groups = [(name, color, [c for c in member if member[c] == name]) for name, color in group_colors(basis).items()]
    return _map(data["map"], groups, {c: _country_reason(data, basis, c) for c in member}, {c: c + ("*" if c in star else "") for c in member},
                height=400, title="Map of the groups", faded=[c for c in member if chosen and member[c] != chosen])


def tree_figure(data: dict, basis: str, chosen: str | None) -> go.Figure:
    names, tree, colors = data["names"], data["reasons"][basis]["tree"], group_colors(basis)
    member, order = tree["groups"], tree["order"]
    star = data["cluster_tests"]["unsettled"] if basis == "climate" else ()
    fig, px, py, text, dots = go.Figure(), [], [], [], []
    for j in tree["joins"]:
        g = {member[c] for c in j["countries"]}
        group = g.pop() if len(g) == 1 else None
        color = colors[group] if group else "#B5B5B5"
        on = not chosen or group == chosen
        fig.add_trace(go.Scatter(x=j["x"], y=j["y"], mode="lines", line=dict(color=color, width=4 if chosen and on else 2.5),
                                 opacity=1 if on else .25, hoverinfo="skip"))
        px.append(j["x"][1])
        py.append((j["y"][0] + j["y"][2]) / 2)
        dots.append(color if on else "#E3E3E3")
        what = (f"Difference between responses: {j['x'][1]:.2f}" if basis == "climate" else f"Average correlation of errors: {_minus(1 - j['x'][1])}")
        text.append(f"<b>{', '.join(names[c] for c in j['countries'])}</b><br>join here. {what}")
    fig.add_trace(go.Scatter(x=px, y=py, mode="markers", marker=dict(size=10, color=dots, line=dict(color="white", width=1)), text=text,
                             hovertemplate="%{text}<extra></extra>"))
    fig.add_trace(go.Scatter(
        x=[0] * len(order), y=list(range(len(order))), mode="markers", text=[_country_reason(data, basis, c) for c in order],
        marker=dict(size=11, color=[colors[member[c]] if not chosen or member[c] == chosen else "#E3E3E3" for c in order]),
        hovertemplate="%{text}<extra></extra>"))
    label = [f"<b>{names[c]}</b>" + ("*" if c in star else "") if chosen == member[c] else names[c] + ("*" if c in star else "") for c in order]
    fig.update_yaxes(tickvals=list(range(len(order))), ticktext=label, showgrid=False, zeroline=False, range=[-.6, len(order) - .4], fixedrange=True)
    fig.update_xaxes(title="Difference between climate responses" if basis == "climate" else "Distance (1 − correlation of errors)", autorange="reversed",
                     gridcolor=GRID, zeroline=False, fixedrange=True)
    # countries on the right, next to the ends of the branches
    fig.update_yaxes(side="right")
    fig.update_layout(title=dict(text="Similarity tree", x=0), height=400, margin=dict(l=10, r=10, t=42, b=10), plot_bgcolor="white", showlegend=False,
                      hovermode="closest", hoverlabel=dict(bgcolor="white", font_color=INK))
    return fig


def _country_reason(data: dict, basis: str, c: str) -> str:
    reasons = data["reasons"][basis]
    group = reasons["tree"]["groups"][c]
    head = f"<b>{data['names'][c]}</b>: {group}<br>"
    if basis == "climate":
        best = {v: max(reasons["profile"][v][c], key=abs) for v in ("Heat", "Dry")}
        return head + f"Strongest correlation with ENSO<br>Temperature: {_minus(best['Heat'])}, Dryness: {_minus(best['Dry'])}"
    m = pd.DataFrame(data["matrices"]["error_correlation"]["values"], data["matrices"]["error_correlation"]["countries"],
                     data["matrices"]["error_correlation"]["countries"])[c].drop(c)
    own = [k for k in m.index if reasons["tree"]["groups"][k] == group]
    parts = ([f"With its own group: {_minus(m[own].mean())}"] if own else []) + [f"With other countries: {_minus(m.drop(own).mean())}"]
    return head + "Average correlation of forecast errors<br>" + "<br>".join(parts)


def group_reasons(data: dict, basis: str) -> dict[str, str]:
    """One explanation per group, with its numbers taken from the exported results."""
    r, n = data["reasons"][basis], _minus
    if basis == "climate":
        m, mex = r["mean"], {v: r["profile"][v]["MEX"] for v in ("Heat", "Dry")}
        warm, warm_dry, weak = CLIMATE_CLUSTERS
        return {
            warm: f"Crop-area temperature rises after El Niño, most clearly two quarters later (average correlation {n(m[warm]['Heat'][2])}). "
                  f"There is no common change in dryness (average {n(m[warm]['Dry'][2])}): conditions become slightly drier in Colombia "
                  f"({n(r['profile']['Dry']['COL'][2])}) and wetter in Indonesia ({n(r['profile']['Dry']['IDN'][2])}).",
            warm_dry: f"Crop areas have higher temperatures ({n(m[warm_dry]['Heat'][2])}) and drier conditions ({n(m[warm_dry]['Dry'][2])}) two "
                      f"quarters after El Niño. Mexico joins because it is drier in the same quarter and one quarter later ({n(mex['Dry'][0])}, {n(mex['Dry'][1])}); "
                      f"its temperature response is weak ({n(mex['Heat'][2])}), so its place is uncertain.",
            weak: f"Temperature shows almost no response ({n(m[weak]['Heat'][2])}), and conditions become slightly wetter "
                  f"(correlation with dryness {n(m[weak]['Dry'][2])}). Chile and Kenya show the wetter response; Egypt and India show almost none.",
        }
    s = r["stats"]
    sa, sea, mx = s["South America"], s["Southeast Asia"], s["Mexico"]
    return {
        "South America": f"Forecast errors rise and fall together (average correlation {n(sa['within'])}, against {n(sa['with_others'])} with other countries). "
                         "The clearest shared episode is 2014–16, when all four central banks underestimated CPI.",
        "Southeast Asia": f"Errors in Thailand and the Philippines move together ({n(sea['within'])}, against {n(sea['with_others'])} with other countries). "
                          "In 2014–16 both central banks overestimated CPI, the opposite of South America.",
        "Mexico": f"Mexico stands alone: its errors do not move with any group (average correlation with other countries {n(mx['with_others'])}).",
    }


def reason_figure(data: dict, basis: str, chosen: str | None) -> go.Figure:
    """The series behind the grouping: chosen group in colour, the rest in grey; or the average of every group."""
    r, names, colors = data["reasons"][basis], data["names"], group_colors(basis)
    member = r["tree"]["groups"]
    if basis == "climate":
        panels, x = [("Temperature", r["profile"]["Heat"]), ("Dryness", r["profile"]["Dry"])], list(range(7))
    else:
        panels, x = [("", r["series"])], r["quarters"]
    fig = make_subplots(1, len(panels), shared_yaxes=True, horizontal_spacing=.04, subplot_titles=[p[0] for p in panels] if len(panels) > 1 else None)
    for k, (_, series) in enumerate(panels, start=1):
        t = pd.DataFrame(series, dtype=float)
        t.index = x
        def line(v, name, color, width, opacity=1., hover=True, legend=False):
            fig.add_trace(go.Scatter(x=x, y=v, mode="lines", name=name, line=dict(color=color, width=width), opacity=opacity, connectgaps=False,
                                     showlegend=legend and k == 1, hoverinfo=None if hover else "skip",
                                     hovertemplate=f"{name}: %{{y:.2f}}<extra></extra>" if hover else None), 1, k)
        if chosen:
            for c in [c for c in t if member[c] != chosen]:
                line(t[c], names[c], "#CFCFCF", 1.2, hover=False)
            own = [c for c in t if member[c] == chosen]
            for i, c in enumerate(own):
                fig.add_trace(go.Scatter(x=x, y=t[c], mode="lines", name=names[c], connectgaps=False, showlegend=k == 1,
                                         line=dict(color=colors[chosen], width=2.6, dash=("solid", "dash", "dot", "dashdot")[i % 4]),
                                         hovertemplate=f"{names[c]}: %{{y:.2f}}<extra></extra>"), 1, k)
        else:
            for g, color in colors.items():
                line(t[[c for c in t if member[c] == g]].mean(axis=1), g, color, 3, legend=True)
    if basis == "climate":
        fig.update_xaxes(title="Quarters after ENSO", dtick=1)
        fig.update_yaxes(title="Correlation with ENSO", row=1, col=1)
    else:
        ticks = [q for q in x if q.endswith("Q1") and int(q[:4]) % 2 == 0]
        fig.update_xaxes(type="category", tickvals=ticks, ticktext=[q[:4] for q in ticks])
        fig.update_yaxes(title="Error (multiples of usual size)")
        fig.add_vrect(x0=x.index("2014Q4"), x1=x.index("2016Q3"), fillcolor="#FAEDE8", line_width=0, layer="below")
    fig.add_hline(y=0, line=dict(color="#8C8C8C", width=1))
    fig.update_xaxes(showgrid=False, fixedrange=True)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, fixedrange=True)
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=30, b=10), plot_bgcolor="white", hovermode="x unified",
                      legend=dict(orientation="h", yanchor="top", y=-.3 if basis == "climate" else -.15, x=0))
    return fig


def render_groups(data: dict) -> None:
    tests = data["cluster_tests"]
    left, right = control_panel("tele_groups").columns([1, 1.9])
    with left:
        basis = BASES[st.segmented_control("Group countries by", list(BASES), default="Climate response", key="tele_basis") or "Climate response"]
    with right:
        everything = "All groups"
        chosen = st.segmented_control("Highlight a group", [everything, *group_colors(basis)], default=everything, key=f"tele_group_{basis}") or everything
    chosen = None if chosen == everything else chosen
    left, right = st.columns(2)
    with left:
        _chart(tree_figure(data, basis, chosen), "tree")
    with right:
        _chart(cluster_map(data, basis, chosen), "cluster_map")
    st.caption("Countries whose branches join closer to the names are more alike. Hover over a country or a joint to see its numbers."
               + (" * Group membership is uncertain. This uses seven quarters of temperature and dryness, so it can differ from section 1, which uses one."
                  if basis == "climate" else " Seven countries with at least 50 quarters of forecasts; 2021Q1–2023Q1 excluded."))
    st.markdown("**Basis for the grouping**")
    for group, text in group_reasons(data, basis).items():
        if chosen in (None, group):
            st.markdown(f"- **{group}:** {text}")
    _chart(reason_figure(data, basis, chosen), "reason")
    st.caption("Each line shows how strongly local conditions follow ENSO. " + ("Grey: countries in other groups." if chosen else "Group averages.")
               if basis == "climate" else
               "Forecast errors two quarters ahead. Above 0: the central bank underestimated CPI. Below 0: it overestimated CPI. Pink: 2014–16 El Niño and the "
               "two quarters after it. " + ("Grey: countries in other groups." if chosen else "Group averages."))
    a, b = tests["with_2014_16"], tests["without_2014_16"]
    if basis == "errors":
        st.warning(f"**These groups depend on the 2014–16 El Niño.** Excluding it, errors in South America are as correlated with those in Southeast Asia "
                   f"({b['south_america_vs_southeast_asia']:.2f}) as with each other ({b['within_south_america']:.2f}). Including it, the figures are "
                   f"{a['south_america_vs_southeast_asia']:.2f} and {a['within_south_america']:.2f}.")
    else:
        st.warning(f"**The boundaries between climate groups are approximate.** The groups are not more separate than chance would produce (p = {tests['climate_p']:.2f}).")


# ---------------------------------------------------------------- other charts
def episode_tiles(cells: pd.DataFrame, order: list[str], names: dict) -> go.Figure:
    """All episodes side by side, for reading along a country."""
    episodes = list(dict.fromkeys(cells["label"]))
    scale = []
    for i, s in enumerate(STATES):
        scale += [[i / len(STATES), STATE_COLOR[s]], [(i + 1) / len(STATES), STATE_COLOR[s]]]
    fig = make_subplots(1, 2, shared_yaxes=True, horizontal_spacing=.03, subplot_titles=("Local temperature", "CPI forecast error"))
    for k, (col, words) in enumerate((("heat", HEAT_TEXT), ("cpi", CPI_TEXT)), start=1):
        state = cells.pivot(index="country", columns="label", values=f"{col}_state").loc[order, episodes]
        value = cells.pivot(index="country", columns="label", values=col).loc[order, episodes]
        hover = [[f"<b>{names[c]}, {e}</b><br>{words[state.loc[c, e]]}"
                  + (f" ({_minus(value.loc[c, e], 1)})" if pd.notna(value.loc[c, e]) else "") for e in episodes] for c in order]
        fig.add_trace(go.Heatmap(
            z=state.map(STATES.index).to_numpy(), zmin=-.5, zmax=len(STATES) - .5, x=episodes, y=[names[c] for c in order],
            text=state.map(SYMBOL.get).to_numpy(), texttemplate="%{text}", colorscale=scale, showscale=False, xgap=4, ygap=4,
            hovertext=hover, hovertemplate="%{hovertext}<extra></extra>"), 1, k)
    fig.update_xaxes(type="category", showgrid=False, tickangle=-35 if len(episodes) > 5 else 0)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=35, b=30), plot_bgcolor="white")
    return fig


def link_figure(data: dict, phase: str) -> go.Figure:
    t, names = pd.DataFrame(data["link"][PHASES[phase]]), data["names"]
    fig = go.Figure()
    for r in t.itertuples():
        color = RED if r.all_episodes > 0 else BLUE
        fig.add_trace(go.Scatter(x=[r.heat_r] * 2, y=[r.low, r.high], mode="lines", line=dict(color=color, width=7),
                                 opacity=.28, hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(
            x=[r.heat_r], y=[r.all_episodes], mode="markers+text", text=[names[r.country]],
            textposition="middle left" if r.country in ("PER", "BRA", "THA") else "middle right",
            marker=dict(size=15, color=color if r.heat_p < .05 else "white", line=dict(color=color, width=2)), showlegend=False,
            hovertemplate=(f"<b>{names[r.country]}</b><br>Temperature response: {_minus(r.heat_r)}<br>Extra CPI error: "
                           f"{_minus(r.all_episodes)} pp<br>Leaving out one {phase}: {_minus(r.low)} to {_minus(r.high)}<extra></extra>")))
    fig.add_hline(y=0, line=dict(color="#8C8C8C", width=1.2, dash="dash"))
    fig.update_layout(height=460, margin=dict(l=10, r=10, t=15, b=10), plot_bgcolor="white")
    fig.update_xaxes(title="Temperature response (correlation with ENSO, two quarters later)", range=[-.25, 1], gridcolor=GRID, zeroline=False)
    fig.update_yaxes(title=f"Extra CPI error during {phase} (pp)", range=[-1, 1], gridcolor=GRID, zeroline=False)
    return fig


def agreement_figure(data: dict, phase: str) -> go.Figure:
    t = pd.DataFrame(data["agreement"])
    q = pd.PeriodIndex(t["quarter"], freq="Q")
    t = t.set_index(q).reindex(pd.period_range(q.min(), q.max(), freq="Q"))
    quarter = t.index.astype(str)
    fig = make_subplots(2, 1, shared_xaxes=True, vertical_spacing=.1, row_heights=[.36, .64],
                        subplot_titles=("ENSO index (°C)", "Agreement index"))
    fig.add_trace(go.Scatter(x=quarter, y=t["enso"], mode="lines", line=dict(color="#7D746C", width=2.5), showlegend=False,
                             hovertemplate="%{x}: %{y:.1f}<extra></extra>"), 1, 1)
    text = [f"{int(r.too_low)} of {int(r.countries)} central banks underestimated CPI, {int(r.too_high)} overestimated" if pd.notna(r.A) else "" for r in t.itertuples()]
    fig.add_trace(go.Bar(x=quarter, y=t["A"], marker_color=np.where(t["A"] > 0, RED, BLUE), showlegend=False, customdata=text,
                         hovertemplate="%{x}: %{y:+.2f}<br>%{customdata}<extra></extra>"), 2, 1)
    def shade(start, end, color):
        a, b = max(pd.Period(start, "Q"), t.index[0]), min(pd.Period(end, "Q"), t.index[-1])
        if b >= a:
            fig.add_vrect(x0=t.index.get_loc(a) - .5, x1=t.index.get_loc(b) + .5, fillcolor=color, line_width=0, layer="below")
    for e in data["enso_episodes"]:
        if e["phase"] == PHASES[phase]:
            shade(e["start"], e["end"], "#FAEDE8" if phase == "El Niño" else "#E4EDF5")
    ticks = [str(p) for p in t.index if p.quarter == 1 and p.year % 2 == 0]
    fig.update_xaxes(type="category", tickvals=ticks, ticktext=[k[:4] for k in ticks], showgrid=False)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor="#7A7A7A")
    fig.update_yaxes(range=[-1.05, 1.05], row=2, col=1)
    fig.update_layout(height=470, margin=dict(l=10, r=10, t=30, b=20), plot_bgcolor="white", bargap=.2)
    return fig


def matrix_figure(m: dict, names: dict, order: list[str], title: str) -> go.Figure:
    t = pd.DataFrame(m["values"], m["countries"], m["countries"]).loc[order, order]
    v = t.to_numpy(float).copy()
    np.fill_diagonal(v, np.nan)
    text = [["" if np.isnan(x) else _minus(round(x, 1) + 0, 1, sign=False) for x in row] for row in v]
    fig = go.Figure(go.Heatmap(
        z=v, x=order, y=[names[c] for c in order], text=text, texttemplate="%{text}", xgap=3, ygap=3, showscale=False,
        colorscale=DIVERGING, zmin=-.6, zmax=.6,
        hovertemplate="%{y} and %{x}: %{text}<extra></extra>"))
    fig.update_xaxes(side="top", showgrid=False)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_layout(title=dict(text=title, x=0, y=1, yanchor="top", pad=dict(t=8)), height=130 + 32 * len(order),
                      margin=dict(l=10, r=10, t=85, b=5), plot_bgcolor="white")
    return fig


# ---------------------------------------------------------------- page
def _chart(fig: go.Figure, key: str) -> None:
    render_plotly_chart(fig, width="stretch", key=f"tele_{key}", config={"displayModeBar": False, "scrollZoom": False})


def _phase(key: str) -> str:
    return control_panel(f"tele_{key}").radio("ENSO phase", list(PHASES), horizontal=True, key=f"tele_phase_{key}")


@st.fragment                                      # switches here refresh this tab only, not the whole dashboard
def render_teleconnection() -> None:
    if not DATA.exists():
        st.info("No teleconnection data. Run `TRP_Core_Model/scripts/export_dashboard_teleconnection.py`.")
        return
    data = _load(str(DATA), DATA.stat().st_mtime_ns)
    names = data["names"]
    episodes = pd.DataFrame(data["episodes"])
    st.markdown("ENSO changes the weather in distant countries. This tab shows which countries respond alike, "
                "and whether their central banks make similar CPI forecast errors.")

    st.subheader("1. Climate Responses to El Niño")
    _chart(climate_map(data), "climate")
    st.caption(f"Correlation of crop-area temperature and dryness with ENSO two quarters earlier, all seasons, since 1990. "
               f"Below about {data['critical_r']:.1f} in size, a correlation cannot be told from zero. "
               "* Dryness responds clearly in some harvest quarters only.")

    st.subheader("2. Climate and CPI Forecast Errors by ENSO Event")
    phase = _phase("episodes")
    cells = episodes[episodes["phase"].eq(PHASES[phase])]
    _chart(episode_tiles(cells, [r["country"] for r in sorted(data["link"]["el_nino"], key=lambda r: -r["heat_r"])], names), "tiles")
    st.caption("Left: ↑ higher temperature, ↓ lower temperature. Right: ↑ the central bank underestimated CPI, ↓ it overestimated CPI. ≈ near normal. ? too few quarters. "
               "– no forecast data. "
               "Near normal means within half of the country's usual deviation. CPI errors are actual minus forecast, two quarters "
               "ahead, compared with neutral times." + (" 2020–23: CPI errors cover 2020 only." if phase == "La Niña" else ""))
    options = list(dict.fromkeys(cells["label"]))
    chosen = control_panel("tele_event").segmented_control("Show one event on the map", options, key=f"tele_episode_{PHASES[phase]}",
                                  default="2014–16" if "2014–16" in options else options[0]) or options[0]
    for column, fig, key in zip(st.columns(2), episode_maps(cells[cells["label"].eq(chosen)], names, data["map"]), ("heat", "cpi")):
        with column:
            _chart(fig, f"episode_{key}")

    st.subheader("3. Country Groups")
    render_groups(data)

    st.subheader("4. Climate Response and CPI Forecast Errors")
    phase = _phase("link")
    _chart(link_figure(data, phase), "link")
    st.caption(f"Above 0: the central bank underestimated CPI more than in neutral times. Below 0: it overestimated CPI. Pale bar: range when any one {phase} is left out. "
               "Hollow: temperature response not significant." + (" 2021Q1–2023Q1 is left out." if phase == "La Niña" else ""))
    rho, p = data["link_test"][PHASES[phase]]
    st.warning(f"**No reliable link.** Across the seven countries, the rank correlation between temperature response and extra CPI error "
               "(in units of each bank's usual error) is "
               f"{_minus(rho)} (p = {p:.2f}), which could be chance.")

    with st.expander("Agreement among Central Banks"):
        phase = _phase("agreement")
        _chart(agreement_figure(data, phase), "agreement")
        st.caption(f"Index = share of central banks that clearly underestimated CPI − share that clearly overestimated it. +1: all underestimated. −1: all overestimated. "
                   f"0: evenly divided, or mostly near normal. {'Pink' if phase == 'El Niño' else 'Blue'} background: {phase}. "
                   "2021Q1–2023Q1 is the global inflation surge.")
        stat, calm = data["agreement_by_phase"][PHASES[phase]], data["agreement_by_phase"]["neutral"]
        st.markdown(f"Average size of the index: {stat['mean_strength']:.2f} in {phase} quarters and {calm['mean_strength']:.2f} in neutral "
                    f"quarters (p = {data['agreement_vs_neutral'][PHASES[phase]]['p']:.2f}), so no clear difference. "
                    f"Only {calm['quarters']} neutral quarters are available.")
    error_order = data["matrices"]["error_correlation"]["countries"]
    with st.expander("CPI Forecast-Error Correlations Excluding the 2014–16 El Niño"):
        st.markdown("Correlation of CPI forecast errors between countries. Red: errors move together. Blue: they move apart.")
        for column, key, title in zip(st.columns(2), ("error_correlation", "error_correlation_without_2014_16"),
                                      ("All quarters", "Excluding the 2014–16 El Niño")):
            with column:
                _chart(matrix_figure(data["matrices"][key], names, error_order, title), key)
