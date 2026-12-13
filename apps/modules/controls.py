"""Shared look for selections: one Analysis Scope per tab, and the same card style for controls inside a tab.

The styles are in `inject_global_control_styles` (apps/streamlit_TRP.py), matched by the key prefixes used here.
"""

from __future__ import annotations

import html

import streamlit as st


def analysis_scope(tab: str, help_text: str, n_controls: int = 2) -> list:
    """The selections that drive a whole tab. Stays visible while scrolling. Returns one column per control."""
    widths = [1.45] + [1.2] * n_controls + [max(.2, 4.55 - 1.2 * n_controls)]
    columns = st.container(key=f"scope_{tab}").columns(widths, vertical_alignment="center")
    tip = html.escape(help_text, quote=True).replace("\n", "&#10;")      # a real line break would end the HTML block
    columns[0].markdown(
        f"""<div class="analysis-scope-heading"><h3>🌎 Analysis Scope</h3>
        <span class="analysis-scope-help" title="{tip}" aria-label="{tip}" role="img" tabindex="0">?</span></div>""",
        unsafe_allow_html=True,
    )
    return columns[1:-1]


def control_panel(name: str):
    """Selections that drive one section only: same style as the Analysis Scope, but scrolls with the page."""
    return st.container(key=f"controls_{name}")
