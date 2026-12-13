"""ENSO coefficients for the dashboard's ENSO Peak Event Study ("Estimated ENSO effects").

Replaces the EM coefficients in Dash_Input/gvar_pipeline_results.pkl (Aug 12 2026), which diverged
(up to 1e115) for every country except IND. The model is unchanged (GDP, CPI, FX, EX; lag 1; drivers
ENSO + OIL_YoY); only the estimator is the approved discount KF (lambda 0.99, kappa by likelihood).
Coefficients are the filtered ones (data up to each quarter), as before.

The regressor of target quarter t is the driver of t-1, so the direct effect in t is
beta_t * standardized ENSO_(t-1) * sd(y), in percentage points, relative to average ENSO.

Usage (from TRP_Dashboard):  python3 analysis/diagnose/export_enso_event_effects.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kf_grid_search as kg  # noqa: E402

EXO = ["ENSO", "OIL_YoY"]
LAMBDA = 0.99
OUT = kg.ROOT / "Dash_Input" / "enso_event_effects.csv"


def main():
    bid = kg.bid
    bid.COUNTRY_SPECIFIC_WRITE_PANEL = False
    panel = bid._load_panel("new_panel")
    rows = []
    for c in kg.COUNTRIES:
        kg.cd._set_bid_globals(c)
        prep = bid._prepare_run("enso_event", {"data_vintage": "new_panel", "external_variables": EXO,
                                               "drop_last_n": 0, "append_new_n": 0}, {"new_panel": panel})
        res = kg.discount_result(prep, LAMBDA)
        theta = np.asarray(res["theta_est"], float)
        x = np.asarray(prep.x, float)[:, list(prep.exo_use).index("ENSO")]
        q = pd.to_datetime(pd.Index(prep.quarters))
        n_y, width = len(prep.endo_use), theta.shape[1] // len(prep.endo_use)
        raw = prep.g.set_index(pd.to_datetime(prep.g["quarter"])).reindex(q)
        for j, v in enumerate(prep.endo_use):
            beta = theta[:, j * width + bid.LAGS * n_y + list(prep.exo_use).index("ENSO")]
            sd = float(np.nanstd(pd.to_numeric(raw[v], errors="coerce").to_numpy(float)))
            for t in range(1, len(q)):
                if np.isfinite(beta[t]) and np.isfinite(x[t - 1]):
                    rows.append((c, q[t].date(), v, beta[t], x[t - 1], beta[t] * x[t - 1] * sd))
    out = pd.DataFrame(rows, columns=["country", "quarter", "variable", "beta", "enso_z_lag1", "effect_pp"])
    if not np.isfinite(out["effect_pp"]).all() or out["beta"].abs().max() > 5:
        raise SystemExit("STOP: implausible coefficients, nothing written")
    out.to_csv(OUT, index=False, float_format="%.6g")
    print(out.groupby(["country", "variable"]).agg(n=("beta", "size"), start=("quarter", "min"), end=("quarter", "max"),
          beta_max=("beta", lambda s: s.abs().max()), effect_max=("effect_pp", lambda s: s.abs().max())).round(3).to_string())
    print("saved", OUT)


if __name__ == "__main__":
    main()
