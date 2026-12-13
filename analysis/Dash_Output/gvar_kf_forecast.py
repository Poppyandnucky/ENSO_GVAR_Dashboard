"""
Multi-step KF forecast after EM estimation (GVAR_LLM_pickle pipeline).

Uses the final EM/KF state and user-supplied exogenous forecasts (ENSO, Oil).
Forecast bands are generated offline by Monte Carlo beta random walks using Q
from the Kalman filter. The last filtered beta is treated as known (P = 0) and
observation noise is excluded (R = 0), so uncertainty enters through future beta
variation and the nonlinear recursion of lagged predicted y.
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import os

os.environ.setdefault("GVAR_IMPORT_ONLY", "1")
_ROOT = Path(__file__).resolve().parents[2]
_STRUCTURAL_BREAK_DIR = _ROOT / "structural_break"
if str(_STRUCTURAL_BREAK_DIR) not in sys.path:
    sys.path.insert(0, str(_STRUCTURAL_BREAK_DIR))
import GVAR_LLM_pickle as gp  # noqa: E402

# -----------------------------------------------------------------------------
# User forecast inputs (edit here)
# -----------------------------------------------------------------------------
FORECAST_ENSO_MEAN = {
    "2025Q3": -0.6055,
    "2025Q4": -0.9034,
    "2026Q1": -0.6499,
    "2026Q2": 0.49,
    "2026Q3": 1.7784,
    "2026Q4": 2.2875,
    "2027Q1": 1.8143,
    "2027Q2": 1.61,
}

FORECAST_ENSO_MIN = {
    "2025Q3": -0.6055,
    "2025Q4": -0.9034,
    "2026Q1": -0.6499,
    "2026Q2": 0.49,
    "2026Q3": 0.9385,
    "2026Q4": 1.4430,
    "2027Q1": 0.8575,
    "2027Q2": 1.3,
}

FORECAST_ENSO_MAX = {
    "2025Q3": -0.6055,
    "2025Q4": -0.9034,
    "2026Q1": -0.6499,
    "2026Q2": 0.49,
    "2026Q3": 2.0330,
    "2026Q4": 3.0678,
    "2027Q1": 2.2604,
    "2027Q2": 2.3,
}

FORECAST_ENSO_SCENARIOS: dict[str, dict[str, float]] = {
    "mean": FORECAST_ENSO_MEAN,
    "min": FORECAST_ENSO_MIN,
    "max": FORECAST_ENSO_MAX,
}
# Backward-compatible alias (mean scenario).
FORECAST_ENSO = FORECAST_ENSO_MEAN

EXTEND_TARGETS_TO_OIL_RANGE = True
RAGGED_EDGE_FORECAST_INIT = True
CORE_COUNTRIES = [
    "BRA",
    "MEX",
    "CHL",
    "PHL",
    "IND",
    "IDN",
    "PER",
    "THA",
    "COL",
    "KEN",
    "EGY",
    "ZAF",
]
CORE_COUNTRY_FORECAST_DIR = _ROOT / "Dash_Input" / "country_forecasts"
CORE_COUNTRY_FORECAST_BACKUP_DIR = CORE_COUNTRY_FORECAST_DIR / "backup"
ENSO_FORECAST_OVERRIDE_QUARTERS = {
    pd.Period("2026Q3", freq="Q").to_timestamp(),
    pd.Period("2026Q4", freq="Q").to_timestamp(),
    pd.Period("2027Q1", freq="Q").to_timestamp(),
    pd.Period("2027Q2", freq="Q").to_timestamp(),
}


def _quarter_start(ts) -> pd.Timestamp:
    """Match panel `quarter` column: period start (e.g. 2024Q4 → 2024-10-01)."""
    return pd.to_datetime(ts).to_period("Q").to_timestamp()


def _all_forecast_target_quarters() -> list[pd.Timestamp]:
    enso_keys: set[str] = set()
    for enso_map in FORECAST_ENSO_SCENARIOS.values():
        enso_keys.update(enso_map)
    enso_q = {pd.Period(str(k).strip().upper(), freq="Q").to_timestamp() for k in enso_keys}
    oil_q: set[pd.Timestamp] = set()
    oil_path = _ROOT / "analysis" / "Brent_Crude_Oil_Spot_Price.csv"
    if oil_path.is_file():
        raw = pd.read_csv(oil_path, usecols=["Quarter"])
        q = raw["Quarter"].astype(str).str.extract(r"Q([1-4])\s+(\d{4})").dropna()
        oil_q = {
            pd.Period(year=int(year), quarter=int(quarter), freq="Q").to_timestamp()
            for quarter, year in zip(q[0], q[1])
        }
    iod_q: set[pd.Timestamp] = set()
    iod_path = _ROOT / "analysis" / "validation" / "enso_quarterly_merged_with_screenshot.csv"
    if iod_path.is_file():
        raw_iod = pd.read_csv(iod_path, usecols=["quarter"])
        iod_q = {
            pd.Period(str(q).strip(), freq="Q").to_timestamp()
            for q in raw_iod["quarter"].dropna()
        }
    all_q = enso_q | oil_q | iod_q
    if EXTEND_TARGETS_TO_OIL_RANGE and all_q:
        p_min = min(all_q)
        p_max = max(all_q)
    else:
        p_min = min(enso_q)
        p_max = max(enso_q)
    targets: list[pd.Timestamp] = []
    p = p_min.to_period("Q")
    p_end = p_max.to_period("Q")
    while p <= p_end:
        targets.append(p.to_timestamp())
        p += 1
    return targets


Z_CI = 1.96
FORECAST_MC_SIMULATIONS = 500
FORECAST_MC_SEED = 20260531
FORECAST_MC_METHOD = "beta_q_random_walk_monte_carlo"
FORECAST_MC_BAND_METHOD = "mean_plus_minus_z_std"
FORECAST_MC_INTERVAL_LABEL = "95% interval"
FORECAST_COEFF_METHOD_WINDOWS = {
    "last": 1,
    "avg4": 4,
    "avg8": 8,
}
# Legacy single-scenario output dirs (mean); multi-scenario uses _scenario_output_dirs().
OUTPUT_DIR = Path("Dash_Output/forecast")
OUTPUT_DIR_KF_TRACK = Path("Dash_Output/forecast_kf_track")
OUTPUT_DIR_VARX_TRACK = Path("Dash_Output/forecast_varx_track")
FORECAST_PICKLE_PATH = Path("Dash_Input/gvar_forecast_results.pkl")


def _scenario_output_dirs(scenario: str) -> dict[str, Path]:
    """Per ENSO scenario: forecast / kf_track / varx_track under Dash_Output/forecast_enso_{scenario}/."""
    base = Path(f"Dash_Output/forecast_enso_{scenario}")
    return {
        "forecast": base / "forecast",
        "kf_track": base / "kf_track",
        "varx_track": base / "varx_track",
    }
MAX_EM_ITER = 10
VARX_ROLLING_WINDOW = 40
# Open-loop multi-step forecasts can explode when the last filtered VAR block has
# roots outside the unit circle. Keep the fitted in-sample path untouched, but
# stabilize the forecast-only transition before recursive rollout.
STABILIZE_FORECAST = False
FORECAST_MAX_EIGENVALUE = 0.98
# Only show the last N quarters of history so the forecast segment is visible.
HIST_PLOT_QUARTERS = 24
# KF track plots: in-sample segment starts at this quarter (period start).
KF_TRACK_PLOT_START = "1990-01-01"

# Restrict forecast/track plots to this short list of countries.
# Original full list comes from `gp.countries_to_run` (kept as fallback below, commented).
DEFAULT_COUNTRIES: list[str] = [
    "BRA",  # Brazil
    "CHL",  # Chile
    "COL",  # Colombia
    "MEX",  # Mexico
    "KEN",  # Kenya
    "ZAF",  # South Africa
    "IND",  # India
    "IDN",  # Indonesia
    "THA",  # Thailand
    "PER",  # Peru
    "PHL",  # Philippines
    "EGY",  # Egypt
]


def _period_ts(q: str | pd.Timestamp) -> pd.Timestamp:
    if isinstance(q, pd.Timestamp):
        return _quarter_start(q)
    s = str(q).strip().upper().replace("-", "")
    if len(s) == 6 and s[4] == "Q":
        return pd.Period(s, freq="Q").to_timestamp()
    return _quarter_start(q)


FORECAST_TARGET_QUARTERS = _all_forecast_target_quarters()


def _panel_exog_history() -> pd.DataFrame:
    """Load unique quarterly exogenous values from the panel when available."""
    cols = ["ENSO", "OIL_YoY", "IOD"]
    try:
        raw = pd.read_csv(gp.PATH, usecols=["quarter"] + cols)
    except Exception as exc:
        print(f"[WARN] could not load panel exogenous history from {gp.PATH}: {exc}")
        return pd.DataFrame(columns=["quarter"] + cols)
    raw["quarter"] = pd.to_datetime(raw["quarter"]).dt.to_period("Q").dt.to_timestamp()
    hist = (
        raw.groupby("quarter", as_index=False)[cols]
        .first()
        .sort_values("quarter")
    )
    return hist


def _oil_yoy_history() -> pd.DataFrame:
    """Brent quarterly YoY from the source oil CSV, including forecast-period rows."""
    oil_path = _ROOT / "analysis" / "Brent_Crude_Oil_Spot_Price.csv"
    price_col = "Brent Crude Oil Spot Price dollars per barrel"
    try:
        raw = pd.read_csv(oil_path)
    except Exception as exc:
        print(f"[WARN] could not load oil history from {oil_path}: {exc}")
        return pd.DataFrame(columns=["quarter", "OIL_YoY"])

    q = raw["Quarter"].astype(str).str.extract(r"Q([1-4])\s+(\d{4})")
    raw = raw.loc[~q.isna().any(axis=1)].copy()
    q = q.loc[raw.index]
    raw["quarter"] = [
        pd.Period(year=int(year), quarter=int(quarter), freq="Q").to_timestamp()
        for quarter, year in zip(q[0], q[1])
    ]
    raw["oil_price"] = pd.to_numeric(raw[price_col], errors="coerce")
    oil = (
        raw.dropna(subset=["oil_price"])
        .sort_values("quarter")
        .groupby("quarter", as_index=False)["oil_price"]
        .mean()
    )
    oil["OIL_YoY"] = oil["oil_price"].pct_change(4)
    return oil[["quarter", "OIL_YoY"]]


def _iod_history() -> pd.DataFrame:
    """IOD quarterly index from the merged screenshot CSV."""
    iod_path = _ROOT / "analysis" / "validation" / "enso_quarterly_merged_with_screenshot.csv"
    try:
        raw = pd.read_csv(iod_path)
    except Exception as exc:
        print(f"[WARN] could not load IOD history from {iod_path}: {exc}")
        return pd.DataFrame(columns=["quarter", "IOD"])
    if "quarter" not in raw.columns or "index" not in raw.columns:
        print(f"[WARN] IOD history missing quarter/index columns: {iod_path}")
        return pd.DataFrame(columns=["quarter", "IOD"])
    raw["quarter"] = raw["quarter"].astype(str).str.strip().map(
        lambda q: pd.Period(q, freq="Q").to_timestamp()
    )
    raw["IOD"] = pd.to_numeric(raw["index"], errors="coerce")
    return (
        raw.dropna(subset=["IOD"])
        .sort_values("quarter")
        .groupby("quarter", as_index=False)["IOD"]
        .mean()
    )


def build_forecast_exo_df(
    enso_map: dict[str, float] | None = None,
    target_quarters: list[pd.Timestamp] | None = None,
) -> pd.DataFrame:
    """Build exogenous panel, preferring actual panel values before forecast values."""
    enso_map = enso_map or FORECAST_ENSO_MEAN

    enso_s = {_period_ts(k): float(v) for k, v in enso_map.items()}
    exog_hist = _panel_exog_history()
    enso_actual = dict(
        zip(exog_hist["quarter"], pd.to_numeric(exog_hist["ENSO"], errors="coerce"))
    )
    oil_panel_actual = dict(
        zip(exog_hist["quarter"], pd.to_numeric(exog_hist["OIL_YoY"], errors="coerce"))
    )
    oil_hist = _oil_yoy_history()
    oil_source_actual = dict(zip(oil_hist["quarter"], pd.to_numeric(oil_hist["OIL_YoY"], errors="coerce")))
    oil_actual = dict(oil_panel_actual)
    oil_actual.update(
        oil_source_actual
    )

    if target_quarters is None:
        target_quarters = list(FORECAST_TARGET_QUARTERS)
    else:
        target_quarters = [_period_ts(q) for q in target_quarters]

    rows = []
    for tq in target_quarters:
        zq = (tq.to_period("Q") - 1).to_timestamp()
        enso_val = enso_actual.get(zq, np.nan)
        oil_val = oil_actual.get(tq, np.nan)
        enso_source = "forecast" if zq in ENSO_FORECAST_OVERRIDE_QUARTERS else ("panel" if np.isfinite(enso_val) else "forecast")
        if np.isfinite(oil_panel_actual.get(tq, np.nan)):
            oil_source = "panel"
        elif np.isfinite(oil_source_actual.get(tq, np.nan)):
            oil_source = "oil_csv"
        else:
            oil_source = "missing"
        rows.append(
            {
                "target_quarter": tq,
                "exo_quarter": zq,
                "ENSO": enso_val if enso_source == "panel" else enso_s.get(zq, np.nan),
                "OIL_YoY": oil_val,
                "ENSO_source": enso_source,
                "OIL_YoY_source": oil_source,
            }
        )
    out = pd.DataFrame(rows).sort_values("target_quarter").reset_index(drop=True)
    return out


# -----------------------------------------------------------------------------
# External-variable diagnostic specs. No generic commodity index is included.
# Heat / Dry (Dec 8 2026, replace the truncated HeatDry / HeatDryF columns):
# crop-weighted signed temperature and -precipitation anomalies (ERA5 history +
# NMME forecast through 2027Q4), written into the panel by
# TRP_Core_Model/scripts/build_heat_moisture.py --update-panels. Dry = -Moisture,
# so positive = adverse for every climate driver. HeatDryYoY (the original
# combined HeatDry index) was removed from the panel too. No 10-year-mean fallback --
# raw panel values only.
# -----------------------------------------------------------------------------
CLIMATE_TOGGLE_VARS = ["ENSO", "IOD", "Heat", "Dry", "OIL_YoY", "ENSO_L2", "IOD_L2", "Heat_L2", "Dry_L2"]
HEAT_DRIVERS = ("Heat", "Heat_L2", "HeatDry", "HeatDryF", "HeatDryYoY")   # y_hat_heat0 (first in EXO_use; HeatDry/HeatDryF = old panel)
DRY_DRIVERS = ("Dry", "Dry_L2")                 # counterfactual y_hat_dry0
ENSO_DRIVERS = ("ENSO", "ENSO_L2")              # counterfactual y_hat_enso0
IOD_DRIVERS = ("IOD", "IOD_L2")                 # counterfactual y_hat_iod0
LAG2_SUFFIX = "_L2"


def lag_base(var: str) -> tuple[str, int]:
    """'Heat_L2' -> ('Heat', 2); 'Heat' -> ('Heat', 1). Lag = quarters between driver and target."""
    return (var[: -len(LAG2_SUFFIX)], 2) if var.endswith(LAG2_SUFFIX) else (var, 1)


def add_lag2_columns(panel: pd.DataFrame, exo_vars, *, country_col: str = "country",
                     time_col: str = "quarter") -> pd.DataFrame:
    """Add '<X>_L2' columns (X of the previous quarter, per country) for the lag-2 drivers in exo_vars.
    The KF uses z_{t-1}, so a column holding X_{t-1} at row t enters as X_{t-2}. In memory only."""
    out = panel.copy()
    for var in exo_vars:
        base, lag = lag_base(var)
        if lag == 1 or var in out.columns or base not in out.columns:
            continue
        q = pd.to_datetime(out[time_col]).dt.to_period("Q")
        prev = out[[country_col]].assign(_q=q + 1, _v=pd.to_numeric(out[base], errors="coerce"))
        key = out[[country_col]].assign(_q=q)
        out[var] = key.merge(prev, on=[country_col, "_q"], how="left")["_v"].to_numpy()
    return out


def climate_variant_key(exo_vars_subset) -> str:
    order = {v: i for i, v in enumerate(CLIMATE_TOGGLE_VARS)}
    return "+".join(sorted(exo_vars_subset, key=lambda v: order.get(v, 99)))


def build_forecast_exo_df_multi(
    exo_vars: list[str],
    country: str,
    *,
    enso_map: dict[str, float] | None = None,
    target_quarters: list[pd.Timestamp] | None = None,
) -> pd.DataFrame:
    """Generalized exogenous-forecast builder for the climate-variant toggle
    ENSO/IOD: prefer the real panel value, else the external forecast/source
    value when available. Heat/Dry/OIL_YoY: raw panel/source value only -- no fallback.
    """
    enso_map = enso_map or FORECAST_ENSO_MEAN
    enso_s = {_period_ts(k): float(v) for k, v in enso_map.items()}
    oil_hist = _oil_yoy_history()
    oil_actual = dict(zip(oil_hist["quarter"], pd.to_numeric(oil_hist["OIL_YoY"], errors="coerce")))
    iod_hist = _iod_history()
    iod_source_actual = dict(zip(iod_hist["quarter"], pd.to_numeric(iod_hist["IOD"], errors="coerce")))

    try:
        header = pd.read_csv(gp.PATH, nrows=0).columns
        all_cols = [c for c in dict.fromkeys(["ENSO", "IOD", "Heat", "Dry", "OIL_YoY", *[lag_base(v)[0] for v in exo_vars]])
                    if c in header]
        raw = pd.read_csv(gp.PATH, usecols=["country", "quarter"] + all_cols)
    except Exception as exc:
        print(f"[WARN] could not load panel exogenous history from {gp.PATH}: {exc}")
        all_cols = ["ENSO", "IOD", "Heat", "Dry", "OIL_YoY"]
        raw = pd.DataFrame(columns=["country", "quarter"] + all_cols)
    raw["quarter"] = pd.to_datetime(raw["quarter"]).dt.to_period("Q").dt.to_timestamp()
    hist = (
        raw.loc[raw["country"] == country]
        .groupby("quarter", as_index=False)[all_cols]
        .first()
        .set_index("quarter")
    )

    if target_quarters is None:
        target_quarters = list(FORECAST_TARGET_QUARTERS)
    else:
        target_quarters = [_period_ts(q) for q in target_quarters]

    def _actual(var: str, q: pd.Timestamp) -> float:
        if var not in hist.columns or q not in hist.index:
            return np.nan
        return float(pd.to_numeric(pd.Series([hist.loc[q, var]]), errors="coerce").iloc[0])

    rows = []
    for tq in target_quarters:
        # Timing (fixed Dec 8 2026): the KF regressor for quarter t is z_{t-1} for every exogenous
        # column, so target quarter tq takes each driver's value from tq-1; "<X>_L2" columns (lag-2
        # drivers, panel column = X shifted one quarter, see add_lag2_columns) take X from tq-2.
        # Before Dec 8 2026 only ENSO used tq-1 and IOD / HeatDry / OIL_YoY used tq itself.
        row = {"target_quarter": tq, "exo_quarter": (tq.to_period("Q") - 1).to_timestamp()}
        for var in exo_vars:
            base, lag = lag_base(var)
            src_q = (tq.to_period("Q") - lag).to_timestamp()
            if base == "ENSO":
                actual = _actual("ENSO", src_q)
                source = "forecast" if src_q in ENSO_FORECAST_OVERRIDE_QUARTERS else ("panel" if np.isfinite(actual) else "forecast")
                row[var] = actual if source == "panel" else enso_s.get(src_q, np.nan)
                row[f"{var}_source"] = source
            elif base == "IOD":
                actual = _actual("IOD", src_q)
                if np.isfinite(actual):
                    row[var] = actual
                    row[f"{var}_source"] = "panel"
                else:
                    row[var] = iod_source_actual.get(src_q, np.nan)
                    row[f"{var}_source"] = "iod_csv" if np.isfinite(row[var]) else "missing"
            else:  # Heat / Dry / OIL_YoY -- raw panel/source data only, no fallback
                actual = oil_actual.get(src_q, np.nan) if base == "OIL_YoY" else _actual(base, src_q)
                row[var] = actual
                source = "oil_csv" if base == "OIL_YoY" and np.isfinite(actual) else "panel"
                row[f"{var}_source"] = source if np.isfinite(actual) else "missing"
        rows.append(row)
    return pd.DataFrame(rows).sort_values("target_quarter").reset_index(drop=True)


# Test requested climate/oil specifications; do not include the generic commodity index.
CLIMATE_VARIANT_COMBOS: list[tuple[str, ...]] = [
    ("ENSO",),
    ("ENSO", "OIL_YoY"),
    ("ENSO", "Heat"),
    ("ENSO", "Heat", "OIL_YoY"),
    ("OIL_YoY", "Heat"),
    ("IOD",),
    ("IOD", "OIL_YoY"),
    ("IOD", "Heat"),
    ("IOD", "Heat", "OIL_YoY"),
    ("Heat",),
    ("Dry",),
    ("Heat", "Dry"),
]


def run_forecast_all_climate_variants(
    countries: list[str] | None = None,
    *,
    path: str | None = None,
    max_em_iter: int = MAX_EM_ITER,
) -> dict:
    """Precompute EM + forecast for each external-variable diagnostic spec.
    EM is refit once per (country, spec) because each EXO set has a different
    regressor matrix. ENSO specs have mean/min/max ENSO scenarios; non-ENSO
    specs use one observed/source exogenous path.
    """
    path = path or gp.PATH
    countries = countries or list(DEFAULT_COUNTRIES)

    variants: dict = {}
    for combo in CLIMATE_VARIANT_COMBOS:
        key = climate_variant_key(combo)
        exo_vars = list(combo)
        has_enso = "ENSO" in combo
        scenarios = ["mean", "min", "max"] if has_enso else ["observed"]
        variants[key] = {"exo_vars": exo_vars, "scenarios": {}}

        for scenario in scenarios:
            enso_map = FORECAST_ENSO_SCENARIOS.get(scenario, FORECAST_ENSO_MEAN) if has_enso else None
            bundle: dict = {
                "config": {
                    "exo_vars": exo_vars,
                    "enso_scenario": scenario if has_enso else None,
                    "forecast_target_quarters": [pd.Timestamp(x).isoformat() for x in FORECAST_TARGET_QUARTERS],
                },
                "per_country": {},
            }
            for country in countries:
                prep, res = gp._run_kf_em_cached(
                    PATH=path,
                    country=country,
                    COL_COUNTRY=gp.COL_COUNTRY,
                    COL_TIME=gp.COL_TIME,
                    ENDO=gp.ENDO,
                    EXO=exo_vars,
                    lags=gp.lags,
                    min_T=gp.lags + 5,
                    max_em_iter=max_em_iter,
                    exo_mode="all",
                )
                if prep is None or res is None:
                    print(f"[SKIP] {country} [{key}/{scenario}]: no EM result")
                    continue
                exo_fc = build_forecast_exo_df_multi(
                    exo_vars,
                    country,
                    enso_map=enso_map,
                    target_quarters=FORECAST_TARGET_QUARTERS,
                )
                fc = forecast_country_from_em(prep, res, exo_fc, country=country, scenario_name=scenario)
                if fc is None:
                    print(f"[SKIP] {country} [{key}/{scenario}]: forecast failed")
                    continue
                fc["enso_scenario"] = scenario if has_enso else None
                fc["iod_scenario"] = None if has_enso else scenario
                fc["climate_variant"] = key
                bundle["per_country"][country] = fc
            variants[key]["scenarios"][scenario] = bundle
            print(f"[OK] variant={key} scenario={scenario}: {len(bundle['per_country'])}/{len(countries)} countries")

    return variants


def _marginal_bounds_from_S(
    yhat: np.ndarray,
    S: np.ndarray,
    *,
    z_ci: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Marginal 95% bounds per endogenous: yhat ± z * sqrt(diag(S))."""
    se = np.sqrt(np.clip(np.diag(S), 0.0, None))
    yhat = np.asarray(yhat, dtype=float).ravel()
    return yhat - z_ci * se, yhat + z_ci * se


def _insample_kf_track(
    prep: dict,
    pack: dict,
    R: np.ndarray,
    *,
    z_ci: float = Z_CI,
    eps: float = 1e-8,
) -> dict:
    """In-sample one-step-ahead KF path: y_hat = H @ theta_pred, S = H P_pred H' + R."""
    valid = np.asarray(pack["valid_mask"], dtype=bool)
    Yd = np.asarray(prep["Yd"], dtype=float)
    quarters = pd.to_datetime(prep["quarters"])
    mY = Yd.shape[1]
    R = np.asarray(R, dtype=float)

    y_hat = np.full_like(Yd, np.nan)
    y_lo = np.full_like(Yd, np.nan)
    y_hi = np.full_like(Yd, np.nan)

    for t in np.where(valid)[0]:
        H = pack["H_list"][t]
        if H is None:
            continue
        theta_pr = np.asarray(pack["theta_pred"][t], dtype=float).reshape(-1, 1)
        P_pr = np.asarray(pack["P_pred"][t], dtype=float)
        yh = (H @ theta_pr).ravel()
        S = H @ P_pr @ H.T + R
        S = 0.5 * (S + S.T) + eps * np.eye(mY)
        lo, hi = _marginal_bounds_from_S(yh, S, z_ci=z_ci)
        y_hat[t, :] = yh
        y_lo[t, :] = lo
        y_hi[t, :] = hi

    mask = valid & np.isfinite(Yd).all(axis=1)
    q = pd.to_datetime([_quarter_start(x) for x in quarters[mask]])
    return {
        "quarters": q,
        "y": Yd[mask],
        "y_hat": y_hat[mask],
        "y_lower": y_lo[mask],
        "y_upper": y_hi[mask],
    }

def _varx_window_residual_se(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    coef: np.ndarray,
    *,
    min_obs: int = 3,
) -> np.ndarray:
    """Per-equation residual std from the current rolling training window."""
    resid = Y_train - X_train @ coef
    mY = Y_train.shape[1]
    se = np.full(mY, np.nan)
    for j in range(mY):
        r = resid[:, j]
        r = r[np.isfinite(r)]
        if r.size >= min_obs:
            se[j] = float(np.std(r, ddof=1))
        elif r.size >= 1:
            se[j] = float(np.std(r, ddof=0))
    fallback = np.nanstd(resid, axis=0)
    se = np.where(np.isfinite(se) & (se > 0), se, fallback)
    se = np.where(np.isfinite(se) & (se > 0), se, 1e-8)
    return se


def _varx_insample_track(
    prep: dict,
    *,
    kf_mask: np.ndarray | None = None,
    window: int = VARX_ROLLING_WINDOW,
    ridge: float = 1e-6,
    z_ci: float = Z_CI,
) -> dict:
    """Rolling VARX 1-step path; 95% band = y_hat ± z * residual SE in each fit window."""
    Yd = np.asarray(prep["Yd"], dtype=float)
    Xd = np.asarray(prep["Xd"], dtype=float)
    lags = int(gp.lags)
    n, mY = Yd.shape
    m = lags * mY + Xd.shape[1]

    y_hat = np.full((n, mY), np.nan)
    y_lo = np.full((n, mY), np.nan)
    y_hi = np.full((n, mY), np.nan)

    for t in range(lags + 1, n - 1):
        s0 = max(lags + 1, t - 1 - window + 1) if window is not None else lags + 1
        T = t - s0
        if T <= 0:
            continue

        X_train = np.zeros((T, m))
        Y_train = np.zeros((T, mY))
        for k, s in enumerate(range(s0, t)):
            reg_y = np.concatenate([Yd[s - i, :] for i in range(1, lags + 1)], axis=0)
            X_train[k, :] = np.concatenate([reg_y, Xd[s - 1, :]], axis=0)
            Y_train[k, :] = Yd[s, :]

        coef = np.linalg.solve(X_train.T @ X_train + ridge * np.eye(m), X_train.T @ Y_train)
        reg_next = np.concatenate([Yd[t + 1 - i, :] for i in range(1, lags + 1)], axis=0)
        yhat = np.concatenate([reg_next, Xd[t, :]], axis=0) @ coef
        se = _varx_window_residual_se(X_train, Y_train, coef)
        y_hat[t + 1, :] = yhat
        y_lo[t + 1, :] = yhat - z_ci * se
        y_hi[t + 1, :] = yhat + z_ci * se

    if kf_mask is None:
        kf_mask = np.isfinite(Yd).all(axis=1) & np.isfinite(y_hat).any(axis=1)
    else:
        kf_mask = np.asarray(kf_mask, dtype=bool)

    quarters = pd.to_datetime(prep["quarters"])
    q = pd.to_datetime([_quarter_start(x) for x in quarters[kf_mask]])
    return {
        "quarters": q,
        "y": Yd[kf_mask],
        "y_hat": y_hat[kf_mask],
        "y_lower": y_lo[kf_mask],
        "y_upper": y_hi[kf_mask],
    }


def _varx_multistep_forecast(
    prep: dict,
    *,
    last_t: int,
    z_fc: np.ndarray,
    window: int = VARX_ROLLING_WINDOW,
    ridge: float = 1e-6,
    z_ci: float = Z_CI,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Multi-step VARX; band = y_hat ± z * residual SE from each step's rolling window."""
    Yd = np.asarray(prep["Yd"], dtype=float)
    Xd = np.asarray(prep["Xd"], dtype=float)
    lags = int(gp.lags)
    n_fc = z_fc.shape[0]
    mY = Yd.shape[1]
    m = lags * mY + Xd.shape[1]

    Y_work = np.vstack([Yd, np.full((n_fc, mY), np.nan)])
    Z_work = np.vstack([Xd, z_fc])
    y_hat_fc = np.full((n_fc, mY), np.nan)
    y_lo_fc = np.full((n_fc, mY), np.nan)
    y_hi_fc = np.full((n_fc, mY), np.nan)

    for h in range(n_fc):
        t = last_t + h
        s0 = max(lags + 1, t - 1 - window + 1) if window is not None else lags + 1
        T = t - s0
        if T <= 0:
            continue

        X_train = np.zeros((T, m))
        Y_train = np.zeros((T, mY))
        for k, s in enumerate(range(s0, t)):
            reg_y = np.concatenate([Y_work[s - i, :] for i in range(1, lags + 1)], axis=0)
            X_train[k, :] = np.concatenate([reg_y, Z_work[s - 1, :]], axis=0)
            Y_train[k, :] = Y_work[s, :]

        coef = np.linalg.solve(X_train.T @ X_train + ridge * np.eye(m), X_train.T @ Y_train)
        se = _varx_window_residual_se(X_train, Y_train, coef)
        reg_next = np.concatenate([Y_work[t + 1 - i, :] for i in range(1, lags + 1)], axis=0)
        z_row = z_fc[h, :]
        if not np.isfinite(z_row).all():
            z_row = np.where(np.isfinite(z_row), z_row, 0.0)
        yhat = np.concatenate([reg_next, z_row], axis=0) @ coef
        Y_work[t + 1, :] = yhat
        y_hat_fc[h, :] = yhat
        y_lo_fc[h, :] = yhat - z_ci * se
        y_hi_fc[h, :] = yhat + z_ci * se

    return y_hat_fc, y_lo_fc, y_hi_fc


def _roll_forecast_path(
    *,
    theta: np.ndarray,
    y_buf0: list[np.ndarray],
    z_fc: np.ndarray,
    mY: int,
    m: int,
    lags: int,
) -> np.ndarray:
    """Recursive deterministic forecast for one fixed beta draw."""
    theta = np.asarray(theta, dtype=float).reshape(-1, 1)
    y_buf = [y.copy() for y in y_buf0]
    n_fc = z_fc.shape[0]
    y_hat = np.full((n_fc, mY), np.nan)

    for h in range(n_fc):
        z_row = z_fc[h, :]
        if not np.isfinite(z_row).all():
            z_row = np.where(np.isfinite(z_row), z_row, 0.0)
        H = _build_H(y_buf, z_row, mY, m, lags)
        yhat = (H @ theta).ravel()
        y_hat[h, :] = yhat
        y_buf = [yhat.copy()] + y_buf[:-1]

    return y_hat


def _chol_lower_psd(cov: np.ndarray, *, eps: float = 1e-8) -> np.ndarray:
    """Lower factor for a nearly-PSD covariance, with eigenvalue fallback."""
    cov = np.asarray(cov, dtype=float)
    cov = 0.5 * (cov + cov.T)
    eye = np.eye(cov.shape[0])
    for scale in (1.0, 10.0, 100.0, 1000.0):
        try:
            return np.linalg.cholesky(cov + scale * eps * eye)
        except np.linalg.LinAlgError:
            continue

    vals, vecs = np.linalg.eigh(cov)
    vals = np.maximum(vals, eps)
    return vecs @ np.diag(np.sqrt(vals))


def _roll_kf_forecast(
    *,
    theta0: np.ndarray,
    P0: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
    y_buf0: list[np.ndarray],
    z_fc: np.ndarray,
    mY: int,
    m: int,
    lags: int,
    z_ci: float,
    eps: float,
    with_ci: bool = True,
    mc_simulations: int = FORECAST_MC_SIMULATIONS,
    mc_seed: int = FORECAST_MC_SEED,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Multi-step forecast; optional bands are offline beta/Q Monte Carlo.

    P0 and R are kept in the signature for backward compatibility. The
    forecast band intentionally sets P=0 and R=0, starts from the last filtered
    beta as known, and evolves beta forward with the Kalman-filter Q.
    """
    _ = (P0, R)
    theta = np.asarray(theta0, dtype=float).reshape(-1, 1)
    y_hat = _roll_forecast_path(
        theta=theta,
        y_buf0=y_buf0,
        z_fc=z_fc,
        mY=mY,
        m=m,
        lags=lags,
    )
    if not with_ci:
        return y_hat, None, None

    n_sim = max(1, int(mc_simulations))
    L = _chol_lower_psd(Q, eps=eps)
    rng = np.random.default_rng(int(mc_seed))
    paths = np.full((n_sim, z_fc.shape[0], mY), np.nan)
    n_pairs = int(np.ceil(n_sim / 2))
    raw_draws = rng.standard_normal((theta.shape[0], n_pairs, z_fc.shape[0]))
    draws = np.concatenate([raw_draws, -raw_draws], axis=1)[:, :n_sim, :]
    for s in range(n_sim):
        beta_draw = theta.copy()
        y_buf = [y.copy() for y in y_buf0]
        for h in range(z_fc.shape[0]):
            beta_draw = beta_draw + L @ draws[:, [s], h]
            z_row = z_fc[h, :]
            if not np.isfinite(z_row).all():
                z_row = np.where(np.isfinite(z_row), z_row, 0.0)
            H = _build_H(y_buf, z_row, mY, m, lags)
            yhat_s = (H @ beta_draw).ravel()
            paths[s, h, :] = yhat_s
            y_buf = [yhat_s.copy()] + y_buf[:-1]

    sim_sd = np.nanstd(paths, axis=0, ddof=1)
    y_lo = y_hat - float(z_ci) * sim_sd
    y_hi = y_hat + float(z_ci) * sim_sd
    return y_hat, y_lo, y_hi


def _companion_matrix(a_blocks: list[np.ndarray]) -> np.ndarray:
    mY = a_blocks[0].shape[0]
    lags = len(a_blocks)
    comp = np.zeros((mY * lags, mY * lags), dtype=float)
    comp[:mY, : mY * lags] = np.hstack(a_blocks)
    if lags > 1:
        comp[mY:, :-mY] = np.eye(mY * (lags - 1))
    return comp


def _spectral_radius(a_blocks: list[np.ndarray]) -> float:
    comp = _companion_matrix(a_blocks)
    eig = np.linalg.eigvals(comp)
    return float(np.max(np.abs(eig))) if eig.size else 0.0


def _stabilize_theta_for_forecast(
    theta: np.ndarray,
    *,
    mY: int,
    m: int,
    lags: int,
    max_eigenvalue: float = FORECAST_MAX_EIGENVALUE,
) -> tuple[np.ndarray, dict]:
    """Scale endogenous lag coefficients if the forecast companion is unstable."""
    theta = np.asarray(theta, dtype=float).reshape(-1, 1)
    B = theta.reshape(mY, m, order="C").copy()
    a_blocks = [B[:, i * mY : (i + 1) * mY].copy() for i in range(lags)]
    rho_before = _spectral_radius(a_blocks)

    info = {
        "enabled": bool(STABILIZE_FORECAST),
        "applied": False,
        "max_eigenvalue": float(max_eigenvalue),
        "rho_before": rho_before,
        "rho_after": rho_before,
        "scale": 1.0,
    }
    if (not STABILIZE_FORECAST) or (not np.isfinite(rho_before)) or rho_before <= max_eigenvalue:
        return theta, info

    scale = max_eigenvalue / max(rho_before, 1e-12)
    for i in range(lags):
        B[:, i * mY : (i + 1) * mY] *= scale
    a_blocks_after = [B[:, i * mY : (i + 1) * mY].copy() for i in range(lags)]
    rho_after = _spectral_radius(a_blocks_after)
    info.update(
        {
            "applied": True,
            "rho_after": rho_after,
            "scale": float(scale),
        }
    )
    return B.reshape(-1, 1, order="C"), info


def _build_H(Y_lags: list[np.ndarray], z_row: np.ndarray, mY: int, m: int, lags: int) -> np.ndarray:
    pieces = []
    for y_l in Y_lags:
        pieces.append(np.asarray(y_l, dtype=float).ravel())
    if z_row is not None and len(z_row) > 0:
        pieces.append(np.asarray(z_row, dtype=float).ravel())
    x_t = np.concatenate(pieces)
    H = np.zeros((mY, mY * m))
    for j in range(mY):
        H[j, j * m : (j + 1) * m] = x_t
    return H


def _truncate_to_complete_required_exog(
    exo_fc: pd.DataFrame,
    required_cols: list[str],
) -> pd.DataFrame:
    """Keep the consecutive forecast prefix with all required exogenous values."""
    if exo_fc.empty:
        return exo_fc.copy()
    out = exo_fc.sort_values("target_quarter").reset_index(drop=True).copy()
    if not required_cols:
        return out
    missing_cols = [c for c in required_cols if c not in out.columns]
    if missing_cols:
        return out.iloc[0:0].copy()
    complete = np.ones(len(out), dtype=bool)
    for col in required_cols:
        complete &= np.isfinite(pd.to_numeric(out[col], errors="coerce").to_numpy(float))
    if not complete.any() or not complete[0]:
        return out.iloc[0:0].copy()
    first_missing = np.where(~complete)[0]
    end = int(first_missing[0]) if len(first_missing) else len(out)
    return out.iloc[:end].reset_index(drop=True)


def _ragged_edge_completed_history(
    *,
    prep: dict,
    country: str,
    theta: np.ndarray,
    exo_fc: pd.DataFrame,
    ENDO_use: list[str],
    EXO_use: list[str],
    mu_y: np.ndarray,
    sd_y: np.ndarray,
    mu_x: np.ndarray,
    sd_x: np.ndarray,
    mY: int,
    m: int,
    lags: int,
) -> tuple[pd.DatetimeIndex, np.ndarray, np.ndarray, list[np.ndarray], list[dict], pd.DataFrame]:
    """Complete terminal ragged-edge rows by predicting only missing y entries.

    EM fitting remains complete-case. This only updates the initial state used
    for recursive forecasts, preserving real observed GDP/CPI/FX/EX values in
    trailing quarters where another endogenous component is missing.
    """
    Y_hist = np.asarray(prep["Yd"], dtype=float)
    hist_q = pd.DatetimeIndex(pd.to_datetime(prep["quarters"]))
    hist_raw = prep["g"][ENDO_use].to_numpy(float)
    y_buf = [Y_hist[-i, :].copy() for i in range(1, lags + 1)]
    completed: list[dict] = []

    if not RAGGED_EDGE_FORECAST_INIT or exo_fc.empty:
        return hist_q, Y_hist, hist_raw, y_buf, completed, exo_fc

    try:
        raw = gp._load_panel_df_cached(gp.PATH, gp.COL_COUNTRY, gp.COL_TIME)
    except Exception:
        return hist_q, Y_hist, hist_raw, y_buf, completed, exo_fc

    raw = raw.loc[raw[gp.COL_COUNTRY].astype(str).eq(str(country))].copy()
    if raw.empty:
        return hist_q, Y_hist, hist_raw, y_buf, completed, exo_fc
    raw[gp.COL_TIME] = pd.to_datetime(raw[gp.COL_TIME], errors="coerce").dt.to_period("Q").dt.to_timestamp()
    raw = raw.dropna(subset=[gp.COL_TIME]).groupby(gp.COL_TIME, as_index=False).first().set_index(gp.COL_TIME)

    exo_work = exo_fc.sort_values("target_quarter").reset_index(drop=True).copy()
    exo_work["_target_period"] = pd.to_datetime(exo_work["target_quarter"]).dt.to_period("Q")
    last_p = pd.Timestamp(hist_q[-1]).to_period("Q")
    theta = np.asarray(theta, dtype=float).reshape(-1, 1)

    consumed_periods: set[pd.Period] = set()
    for _, row in exo_work.iterrows():
        p = row["_target_period"]
        if p <= last_p:
            consumed_periods.add(p)
            continue
        q = p.to_timestamp()
        if q not in raw.index:
            break
        raw_y = pd.to_numeric(raw.loc[q, ENDO_use], errors="coerce").to_numpy(float)
        obs = np.isfinite(raw_y)
        if not obs.any():
            break
        if not set(EXO_use).issubset(row.index):
            break
        x_raw = pd.to_numeric(row[EXO_use], errors="coerce").to_numpy(float)
        if not np.isfinite(x_raw).all():
            break

        z_row = (x_raw - mu_x) / sd_x
        y_pred = (_build_H(y_buf, z_row, mY, m, lags) @ theta).ravel()
        y_completed = y_pred.copy()
        y_completed[obs] = (raw_y[obs] - mu_y[obs]) / sd_y[obs]
        raw_completed = y_completed * sd_y + mu_y

        hist_q = hist_q.append(pd.DatetimeIndex([q]))
        Y_hist = np.vstack([Y_hist, y_completed.reshape(1, -1)])
        hist_raw = np.vstack([hist_raw, raw_completed.reshape(1, -1)])
        y_buf = [y_completed.copy()] + y_buf[:-1]
        last_p = p
        consumed_periods.add(p)
        completed.append(
            {
                "quarter": q,
                "observed": [ENDO_use[i] for i, ok in enumerate(obs) if ok],
                "imputed": [ENDO_use[i] for i, ok in enumerate(obs) if not ok],
            }
        )

    exo_remaining = exo_work.loc[~exo_work["_target_period"].isin(consumed_periods)].drop(columns=["_target_period"])
    return hist_q, Y_hist, hist_raw, y_buf, completed, exo_remaining.reset_index(drop=True)


def forecast_country_from_em(
    prep: dict,
    res: dict,
    exo_fc: pd.DataFrame,
    *,
    country: str = "",
    scenario_name: str = "mean",
    z_ci: float = Z_CI,
    eps: float = 1e-8,
) -> dict | None:
    """Roll KF forward using last EM state; no measurement updates in forecast."""
    pack = res.get("e_step_store")
    if not pack:
        return None

    valid = np.asarray(pack["valid_mask"], dtype=bool)
    if not np.any(valid):
        return None
    last_t = int(np.where(valid)[0][-1])

    theta_est_final = np.asarray(res.get("theta_est", []), dtype=float)
    p_hist_final = np.asarray(res.get("P_hist", []), dtype=float)
    if (
        theta_est_final.ndim == 2
        and p_hist_final.ndim == 3
        and last_t < len(theta_est_final)
        and last_t < len(p_hist_final)
        and np.isfinite(theta_est_final[last_t]).all()
        and np.isfinite(p_hist_final[last_t]).all()
    ):
        theta = theta_est_final[last_t].reshape(-1, 1)
        P = p_hist_final[last_t]
    else:
        theta = np.asarray(pack["theta_filt"][last_t], dtype=float).reshape(-1, 1)
        P = np.asarray(pack["P_filt"][last_t], dtype=float)
    Q = np.asarray(res["Q"], dtype=float)
    R = np.asarray(res["R"], dtype=float)

    Yd = np.asarray(prep["Yd"], dtype=float)
    Xd = np.asarray(prep["Xd"], dtype=float)
    g = prep["g"]
    ENDO_use = list(prep["ENDO_use"])
    EXO_use = list(prep["EXO_use"])
    lags = int(gp.lags)
    mY = len(ENDO_use)
    mX = len(EXO_use)
    m = lags * mY + mX
    theta_raw = theta.copy()
    theta, forecast_stability = _stabilize_theta_for_forecast(
        theta,
        mY=mY,
        m=m,
        lags=lags,
    )

    mu_x = np.nanmean(g[EXO_use].to_numpy(float), axis=0)
    sd_x = np.nanstd(g[EXO_use].to_numpy(float), axis=0) + 1e-8
    mu_y = np.nanmean(g[ENDO_use].to_numpy(float), axis=0)
    sd_y = np.nanstd(g[ENDO_use].to_numpy(float), axis=0) + 1e-8

    hist_q = pd.DatetimeIndex(pd.to_datetime(prep["quarters"]))
    Y_hist = Yd.copy()
    hist_y_raw = g[ENDO_use].to_numpy(float)
    y_buf0 = [Y_hist[-i, :].copy() for i in range(1, lags + 1)]
    last_hist_p = pd.Timestamp(hist_q[-1]).to_period("Q")
    exo_fc = exo_fc[
        exo_fc["target_quarter"].apply(lambda x: pd.Timestamp(x).to_period("Q") > last_hist_p)
    ].reset_index(drop=True)
    exo_fc = _truncate_to_complete_required_exog(exo_fc, EXO_use)
    if exo_fc.empty:
        return None

    hist_q, Y_hist, hist_y_raw, y_buf0, ragged_completed, exo_fc = _ragged_edge_completed_history(
        prep=prep,
        country=country,
        theta=theta,
        exo_fc=exo_fc,
        ENDO_use=ENDO_use,
        EXO_use=EXO_use,
        mu_y=mu_y,
        sd_y=sd_y,
        mu_x=mu_x,
        sd_x=sd_x,
        mY=mY,
        m=m,
        lags=lags,
    )
    exo_fc = _truncate_to_complete_required_exog(exo_fc, EXO_use)
    if exo_fc.empty:
        return None

    # Standardize forecast exogenous using in-sample scaling.
    z_fc = np.zeros((len(exo_fc), mX), dtype=float)
    for j, col in enumerate(EXO_use):
        raw = pd.to_numeric(exo_fc[col], errors="coerce").to_numpy(float)
        z_fc[:, j] = (raw - mu_x[j]) / sd_x[j]
    if not np.isfinite(z_fc).all():
        return None

    seed_key = f"{country}:{scenario_name}"
    mc_seed = FORECAST_MC_SEED + sum(ord(ch) for ch in seed_key)

    def _zero_driver_counterfactual(driver: str) -> np.ndarray | None:
        if driver not in EXO_use:
            return None
        j = EXO_use.index(driver)
        z0 = z_fc.copy()
        # The counterfactual is defined in raw driver units. In standardized
        # model space, raw zero is (0 - in-sample mean) / in-sample sd.
        z0[:, j] = (0.0 - mu_x[j]) / sd_x[j]
        return z0

    enso_var = next((v for v in ENSO_DRIVERS if v in EXO_use), None)
    iod_var = next((v for v in IOD_DRIVERS if v in EXO_use), None)
    z_fc_enso0 = _zero_driver_counterfactual(enso_var) if enso_var else None
    z_fc_iod0 = _zero_driver_counterfactual(iod_var) if iod_var else None
    heat_var = next((v for v in HEAT_DRIVERS if v in EXO_use), None)
    z_fc_heat0 = _zero_driver_counterfactual(heat_var) if heat_var is not None else None
    dry_var = next((v for v in DRY_DRIVERS if v in EXO_use), None)
    z_fc_dry0 = _zero_driver_counterfactual(dry_var) if dry_var is not None else None

    def _forecast_method_pack(
        method: str,
        theta_method: np.ndarray,
        theta_method_raw: np.ndarray,
        stability: dict,
    ) -> dict:
        y_m, y_lo_m, y_hi_m = _roll_kf_forecast(
            theta0=theta_method,
            P0=P,
            Q=Q,
            R=R,
            y_buf0=y_buf0,
            z_fc=z_fc,
            mY=mY,
            m=m,
            lags=lags,
            z_ci=z_ci,
            eps=eps,
            with_ci=True,
            mc_seed=mc_seed,
        )
        y_enso0_m = None
        if z_fc_enso0 is not None:
            y_enso0_m, _, _ = _roll_kf_forecast(
                theta0=theta_method,
                P0=P,
                Q=Q,
                R=R,
                y_buf0=y_buf0,
                z_fc=z_fc_enso0,
                mY=mY,
                m=m,
                lags=lags,
                z_ci=z_ci,
                eps=eps,
                with_ci=False,
            )
        y_iod0_m = None
        if z_fc_iod0 is not None:
            y_iod0_m, _, _ = _roll_kf_forecast(
                theta0=theta_method,
                P0=P,
                Q=Q,
                R=R,
                y_buf0=y_buf0,
                z_fc=z_fc_iod0,
                mY=mY,
                m=m,
                lags=lags,
                z_ci=z_ci,
                eps=eps,
                with_ci=False,
            )
        y_heat0_m = None
        if z_fc_heat0 is not None:
            y_heat0_m, _, _ = _roll_kf_forecast(
                theta0=theta_method,
                P0=P,
                Q=Q,
                R=R,
                y_buf0=y_buf0,
                z_fc=z_fc_heat0,
                mY=mY,
                m=m,
                lags=lags,
                z_ci=z_ci,
                eps=eps,
                with_ci=False,
            )
        y_dry0_m = None
        if z_fc_dry0 is not None:
            y_dry0_m, _, _ = _roll_kf_forecast(
                theta0=theta_method,
                P0=P,
                Q=Q,
                R=R,
                y_buf0=y_buf0,
                z_fc=z_fc_dry0,
                mY=mY,
                m=m,
                lags=lags,
                z_ci=z_ci,
                eps=eps,
                with_ci=False,
            )
        return {
            "method": method,
            "theta_window": FORECAST_COEFF_METHOD_WINDOWS[method],
            "theta": np.asarray(theta_method, dtype=float).ravel(),
            "theta_raw": np.asarray(theta_method_raw, dtype=float).ravel(),
            "y_hat": y_m,
            "y_hat_enso0": y_enso0_m,
            "y_hat_iod0": y_iod0_m,
            "y_hat_heat0": y_heat0_m,
            "heat0_var": heat_var,
            "y_hat_dry0": y_dry0_m,
            "dry0_var": dry_var,
            "y_lower": y_lo_m,
            "y_upper": y_hi_m,
            "forecast_stability": stability,
        }

    y_hat, y_lo, y_hi = _roll_kf_forecast(
        theta0=theta,
        P0=P,
        Q=Q,
        R=R,
        y_buf0=y_buf0,
        z_fc=z_fc,
        mY=mY,
        m=m,
        lags=lags,
        z_ci=z_ci,
        eps=eps,
        with_ci=True,
        mc_seed=mc_seed,
    )

    y_hat_enso0 = None
    if z_fc_enso0 is not None:
        y_hat_enso0, _, _ = _roll_kf_forecast(
            theta0=theta,
            P0=P,
            Q=Q,
            R=R,
            y_buf0=y_buf0,
            z_fc=z_fc_enso0,
            mY=mY,
            m=m,
            lags=lags,
            z_ci=z_ci,
            eps=eps,
            with_ci=False,
        )

    y_hat_iod0 = None
    if z_fc_iod0 is not None:
        y_hat_iod0, _, _ = _roll_kf_forecast(
            theta0=theta,
            P0=P,
            Q=Q,
            R=R,
            y_buf0=y_buf0,
            z_fc=z_fc_iod0,
            mY=mY,
            m=m,
            lags=lags,
            z_ci=z_ci,
            eps=eps,
            with_ci=False,
        )

    y_hat_heat0 = None
    if z_fc_heat0 is not None:
        y_hat_heat0, _, _ = _roll_kf_forecast(
            theta0=theta,
            P0=P,
            Q=Q,
            R=R,
            y_buf0=y_buf0,
            z_fc=z_fc_heat0,
            mY=mY,
            m=m,
            lags=lags,
            z_ci=z_ci,
            eps=eps,
            with_ci=False,
        )

    y_hat_dry0 = None
    if z_fc_dry0 is not None:
        y_hat_dry0, _, _ = _roll_kf_forecast(
            theta0=theta,
            P0=P,
            Q=Q,
            R=R,
            y_buf0=y_buf0,
            z_fc=z_fc_dry0,
            mY=mY,
            m=m,
            lags=lags,
            z_ci=z_ci,
            eps=eps,
            with_ci=False,
        )

    forecast_methods = {
        "last": {
            "method": "last",
            "theta_window": 1,
            "theta": theta.ravel(),
            "theta_raw": theta_raw.ravel(),
            "y_hat": y_hat,
            "y_hat_enso0": y_hat_enso0,
            "y_hat_iod0": y_hat_iod0,
            "y_hat_heat0": y_hat_heat0,
            "heat0_var": heat_var,
            "y_hat_dry0": y_hat_dry0,
            "dry0_var": dry_var,
            "y_lower": y_lo,
            "y_upper": y_hi,
            "forecast_stability": forecast_stability,
        }
    }
    theta_est = np.asarray(res.get("theta_est"), dtype=float)
    theta_trace = None
    theta_trace_quarters = None
    if theta_est.ndim == 2 and theta_est.shape[1] == theta_raw.size and len(theta_est) == len(valid):
        theta_trace_mask = valid & np.isfinite(theta_est).all(axis=1)
        theta_valid = theta_est[theta_trace_mask]
        # Full in-sample theta trajectory (not just "last"/"avg4"/"avg8"), kept
        # so forecasts can be reconstructed/re-derived later without rerunning EM.
        theta_trace = theta_valid
        theta_trace_quarters = prep["quarters"][theta_trace_mask]
        for method, window in FORECAST_COEFF_METHOD_WINDOWS.items():
            if method == "last" or len(theta_valid) < window:
                continue
            theta_method_raw = theta_valid[-window:].mean(axis=0).reshape(-1, 1)
            theta_method, method_stability = _stabilize_theta_for_forecast(
                theta_method_raw,
                mY=mY,
                m=m,
                lags=lags,
            )
            forecast_methods[method] = _forecast_method_pack(
                method,
                theta_method,
                theta_method_raw,
                method_stability,
            )

    fc_q = pd.to_datetime([_quarter_start(x) for x in exo_fc["target_quarter"].values])
    enso_src_col = next((c for c in ("ENSO_source", "ENSO_L2_source") if c in exo_fc.columns), None)
    if enso_src_col is not None:
        scenario_mask = exo_fc[enso_src_col].astype(str).eq("forecast").to_numpy()
    else:
        scenario_mask = np.ones(len(fc_q), dtype=bool)
    period_type = np.where(scenario_mask, "Scenario forecast", "Gap fill / nowcast")
    scenario_start_quarter = fc_q[scenario_mask][0] if np.any(scenario_mask) else fc_q[0]
    last_hist_p = pd.Period(hist_q[-1], freq="Q")
    fc_start_p = pd.Period(fc_q[0], freq="Q") if len(fc_q) else None
    if fc_start_p is not None:
        gap_quarters = max(0, fc_start_p.ordinal - last_hist_p.ordinal - 1)
    else:
        gap_quarters = 0

    kf_mask = valid & np.isfinite(Yd).all(axis=1)
    kf_insample = _insample_kf_track(prep, pack, R, z_ci=z_ci, eps=eps)
    varx_insample = _varx_insample_track(prep, kf_mask=kf_mask, z_ci=z_ci)
    varx_y_hat, varx_y_lo, varx_y_hi = _varx_multistep_forecast(
        prep, last_t=last_t, z_fc=z_fc, z_ci=z_ci
    )

    return {
        "ENDO_use": ENDO_use,
        "EXO_use": EXO_use,
        "hist_quarters": hist_q,
        "hist_y": Y_hist,
        "hist_y_raw": hist_y_raw,
        "hist_last_quarter": hist_q[-1],
        "ragged_edge_init": bool(ragged_completed),
        "ragged_edge_completed": ragged_completed,
        "fc_quarters": fc_q,
        "gap_quarters": gap_quarters,
        "period_type": period_type.tolist(),
        "scenario_start_quarter": scenario_start_quarter,
        "y_mu": mu_y,
        "y_sd": sd_y,
        "y_hat": y_hat,
        "y_hat_enso0": y_hat_enso0,
        "y_hat_iod0": y_hat_iod0,
        "y_hat_heat0": y_hat_heat0,
        "heat0_var": heat_var,
        "y_hat_dry0": y_hat_dry0,
        "dry0_var": dry_var,
        "y_lower": y_lo,
        "y_upper": y_hi,
        "forecast_methods": forecast_methods,
        "forecast_uncertainty": {
            "method": FORECAST_MC_METHOD,
            "simulations": FORECAST_MC_SIMULATIONS,
            "seed": mc_seed,
            "band_method": FORECAST_MC_BAND_METHOD,
            "interval": FORECAST_MC_INTERVAL_LABEL,
            "antithetic_draws": True,
            "uses_P": False,
            "uses_Q": True,
            "uses_R": False,
            "initial_beta_assumed_known": True,
        },
        "enso0_baseline": {
            "raw_enso_value": 0.0,
            "applies_to_enso_source": "forecast",
            "keeps_panel_enso_before_forecast_start": True,
        },
        "heat0_baseline": {
            "raw_value": 0.0,
            "var": heat_var,
            "applies_to_source_other_than": "panel",
        } if heat_var is not None else None,
        "dry0_baseline": {
            "raw_value": 0.0,
            "var": dry_var,
            "applies_to_source_other_than": "panel",
        } if dry_var is not None else None,
        "kf_insample": kf_insample,
        "varx_insample": varx_insample,
        "varx_y_hat": varx_y_hat,
        "varx_y_lower": varx_y_lo,
        "varx_y_upper": varx_y_hi,
        "theta_last": theta.ravel(),
        "theta_last_raw": theta_raw.ravel(),
        "theta_trace": theta_trace,  # full in-sample filtered theta trajectory (valid rows only)
        "theta_trace_quarters": theta_trace_quarters,
        "forecast_stability": forecast_stability,
        "P_last": P,
        "Q": Q,
        "R": R,
        "exo_forecast": exo_fc,
    }


def _countries_from_pickle(pickle_path: Path = Path("Dash_Input/gvar_pipeline_results.pkl")) -> list[str] | None:
    if not pickle_path.is_file():
        return None
    with pickle_path.open("rb") as f:
        bundle = pickle.load(f)
    cfg = bundle.get("config", {})
    for key in ("COUNTRIES_FOR_COEF_PLOT", "countries_to_run"):
        if key in cfg and cfg[key]:
            return list(cfg[key])
    return None


def run_forecast_for_countries(
    countries: list[str] | None = None,
    *,
    path: str | None = None,
    max_em_iter: int = MAX_EM_ITER,
    enso_map: dict[str, float] | None = None,
    enso_scenario: str = "mean",
) -> dict:
    path = path or gp.PATH
    # Original behavior used the full panel: list(gp.countries_to_run)
    # countries = countries or _countries_from_pickle() or list(gp.countries_to_run)
    countries = countries or list(DEFAULT_COUNTRIES)
    enso_map = enso_map or FORECAST_ENSO_SCENARIOS.get(enso_scenario, FORECAST_ENSO_MEAN)
    exo_fc = build_forecast_exo_df(enso_map=enso_map, target_quarters=FORECAST_TARGET_QUARTERS)

    out: dict = {
        "config": {
            "PATH": path,
            "lags": gp.lags,
            "ENDO": gp.ENDO,
            "EXO": gp.EXO,
            "z_ci": Z_CI,
            "enso_scenario": enso_scenario,
            "stabilize_forecast": STABILIZE_FORECAST,
            "forecast_max_eigenvalue": FORECAST_MAX_EIGENVALUE,
            "forecast_uncertainty_method": FORECAST_MC_METHOD,
            "forecast_mc_simulations": FORECAST_MC_SIMULATIONS,
            "forecast_mc_seed": FORECAST_MC_SEED,
            "forecast_mc_band_method": FORECAST_MC_BAND_METHOD,
            "forecast_mc_interval": FORECAST_MC_INTERVAL_LABEL,
            "forecast_mc_antithetic_draws": True,
            "forecast_ci_uses_P": False,
            "forecast_ci_uses_Q": True,
            "forecast_ci_uses_R": False,
            "forecast_initial_beta_assumed_known": True,
            "forecast_target_quarters": [pd.Timestamp(x).isoformat() for x in FORECAST_TARGET_QUARTERS],
        },
        "exo_forecast": exo_fc,
        "per_country": {},
    }

    for country in countries:
        prep, res = gp._run_kf_em_cached(
            PATH=path,
            country=country,
            COL_COUNTRY=gp.COL_COUNTRY,
            COL_TIME=gp.COL_TIME,
            ENDO=gp.ENDO,
            EXO=gp.EXO,
            lags=gp.lags,
            min_T=gp.lags + 5,
            max_em_iter=max_em_iter,
            exo_mode="all",
        )
        if prep is None or res is None:
            print(f"[SKIP] {country}: no EM result")
            continue
        fc = forecast_country_from_em(
            prep,
            res,
            exo_fc,
            country=country,
            scenario_name=enso_scenario,
        )
        if fc is None:
            print(f"[SKIP] {country}: forecast failed")
            continue
        fc["enso_scenario"] = enso_scenario
        out["per_country"][country] = fc
        print(f"[OK] {country} [{enso_scenario}]: forecast steps={len(fc['fc_quarters'])}")

    return out


def _empty_scenario_bundle(path: str, scenario: str, exo_fc: pd.DataFrame) -> dict:
    return {
        "config": {
            "PATH": path,
            "lags": gp.lags,
            "ENDO": gp.ENDO,
            "EXO": gp.EXO,
            "z_ci": Z_CI,
            "enso_scenario": scenario,
            "stabilize_forecast": STABILIZE_FORECAST,
            "forecast_max_eigenvalue": FORECAST_MAX_EIGENVALUE,
            "forecast_uncertainty_method": FORECAST_MC_METHOD,
            "forecast_mc_simulations": FORECAST_MC_SIMULATIONS,
            "forecast_mc_seed": FORECAST_MC_SEED,
            "forecast_mc_band_method": FORECAST_MC_BAND_METHOD,
            "forecast_mc_interval": FORECAST_MC_INTERVAL_LABEL,
            "forecast_mc_antithetic_draws": True,
            "forecast_ci_uses_P": False,
            "forecast_ci_uses_Q": True,
            "forecast_ci_uses_R": False,
            "forecast_initial_beta_assumed_known": True,
            "forecast_target_quarters": [pd.Timestamp(x).isoformat() for x in FORECAST_TARGET_QUARTERS],
        },
        "exo_forecast": exo_fc,
        "per_country": {},
    }


def run_forecast_all_enso_scenarios(
    countries: list[str] | None = None,
    *,
    path: str | None = None,
    max_em_iter: int = MAX_EM_ITER,
) -> dict[str, dict]:
    """Run mean/min/max ENSO scenarios; EM once per country, forecast path varies by exo only."""
    path = path or gp.PATH
    countries = countries or list(DEFAULT_COUNTRIES)
    exo_by_scenario = {
        scenario: build_forecast_exo_df(enso_map=enso_map, target_quarters=FORECAST_TARGET_QUARTERS)
        for scenario, enso_map in FORECAST_ENSO_SCENARIOS.items()
    }
    bundles = {
        scenario: _empty_scenario_bundle(path, scenario, exo_fc)
        for scenario, exo_fc in exo_by_scenario.items()
    }

    for country in countries:
        prep, res = gp._run_kf_em_cached(
            PATH=path,
            country=country,
            COL_COUNTRY=gp.COL_COUNTRY,
            COL_TIME=gp.COL_TIME,
            ENDO=gp.ENDO,
            EXO=gp.EXO,
            lags=gp.lags,
            min_T=gp.lags + 5,
            max_em_iter=max_em_iter,
            exo_mode="all",
        )
        if prep is None or res is None:
            print(f"[SKIP] {country}: no EM result")
            continue
        for scenario, exo_fc in exo_by_scenario.items():
            fc = forecast_country_from_em(
                prep,
                res,
                exo_fc,
                country=country,
                scenario_name=scenario,
            )
            if fc is None:
                print(f"[SKIP] {country} [{scenario}]: forecast failed")
                continue
            fc["enso_scenario"] = scenario
            bundles[scenario]["per_country"][country] = fc
            print(f"[OK] {country} [{scenario}]: forecast steps={len(fc['fc_quarters'])}")

    return bundles


def plot_forecast_paths(
    forecast_bundle: dict,
    *,
    output_dir: str | Path = OUTPUT_DIR,
    countries: list[str] | None = None,
    hist_plot_quarters: int = HIST_PLOT_QUARTERS,
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    per = forecast_bundle.get("per_country", {})
    use_countries = countries or sorted(per.keys())

    warned_enso0 = False
    for country in use_countries:
        d = per.get(country)
        if not d:
            continue
        if set(ENSO_DRIVERS) & set(d.get("EXO_use", [])) and d.get("y_hat_enso0") is None and not warned_enso0:
            print("[WARN] y_hat_enso0 missing in bundle; rerun forecast (not --plot-only) to draw red line")
            warned_enso0 = True
        endo = d["ENDO_use"]
        mY = len(endo)
        ncols = 2
        nrows = int(np.ceil(mY / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 3.5 * nrows), sharex=True)
        axes = np.atleast_1d(axes).flatten()

        hq = pd.to_datetime([_quarter_start(x) for x in d["hist_quarters"]])
        fq = pd.to_datetime([_quarter_start(x) for x in d["fc_quarters"]])
        n_hist = min(hist_plot_quarters, len(hq))
        hq_win = hq[-n_hist:]
        y_win = d["hist_y"][-n_hist:, :]
        gap_q = int(d.get("gap_quarters", 0))

        for j in range(mY):
            ax = axes[j]
            ax.plot(hq_win, y_win[:, j], color="black", linewidth=1.6, label="history")
            ax.plot(fq, d["y_hat"][:, j], color="C0", linewidth=1.6, marker="o", markersize=4, label="forecast")
            y_enso0 = d.get("y_hat_enso0")
            if y_enso0 is not None:
                ax.plot(
                    fq,
                    y_enso0[:, j],
                    color="red",
                    linewidth=1.6,
                    linestyle="-",
                    marker="x",
                    markersize=4,
                    label="ENSO=0 baseline" if j == 0 else None,
                )
            ax.fill_between(
                fq,
                d["y_lower"][:, j],
                d["y_upper"][:, j],
                color="C0",
                alpha=0.30,
                label="95% band" if j == 0 else None,
            )
            ax.axvline(hq[-1], color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
            ax.set_title(endo[j])
            ax.grid(alpha=0.25)

        for k in range(mY, len(axes)):
            axes[k].axis("off")

        gap_note = f" | gap={gap_q}Q (no panel / no exo)" if gap_q > 0 else ""
        scen = forecast_bundle.get("config", {}).get("enso_scenario", "")
        scen_note = f" | ENSO {scen}" if scen else ""
        fig.suptitle(
            f"{country} — last {n_hist}Q + forecast{scen_note}{gap_note}",
            y=1.02,
            fontsize=10,
        )
        axes[0].legend(loc="upper left", fontsize=8)
        fig.autofmt_xdate()
        fig.tight_layout()
        fig.savefig(output_dir / f"forecast_{country}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)


def _coverage_fraction(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    ok = np.isfinite(y) & np.isfinite(lo) & np.isfinite(hi)
    if not np.any(ok):
        return float("nan")
    inside = (y[ok] >= lo[ok]) & (y[ok] <= hi[ok])
    return float(np.mean(inside))


def _plot_track_paths(
    country: str,
    d: dict,
    *,
    model: str,
    output_dir: Path,
    track_plot_start: str | pd.Timestamp,
    z_ci: float,
) -> None:
    """One figure per model: mY rows x 1 col; KF or VARX residual-based 95% bands."""
    ins = d["kf_insample"] if model == "kf" else d.get("varx_insample")
    if not ins:
        return

    endo = d["ENDO_use"]
    mY = len(endo)
    fig, axes = plt.subplots(mY, 1, figsize=(11, 3.2 * mY), sharex=True, squeeze=False)
    axes = axes.flatten()

    iq = pd.to_datetime(ins["quarters"])
    iy = np.asarray(ins["y"], dtype=float)
    ilo = np.asarray(ins["y_lower"], dtype=float)
    ihi = np.asarray(ins["y_upper"], dtype=float)
    ihat = np.asarray(ins["y_hat"], dtype=float)

    fq = pd.to_datetime([_quarter_start(x) for x in d["fc_quarters"]])
    fhat = np.asarray(d["varx_y_hat" if model == "varx" else "y_hat"], dtype=float)
    if model == "varx":
        flo = np.asarray(d["varx_y_lower"], dtype=float)
        fhi = np.asarray(d["varx_y_upper"], dtype=float)
    else:
        flo = np.asarray(d["y_lower"], dtype=float)
        fhi = np.asarray(d["y_upper"], dtype=float)
    fenso0 = d.get("y_hat_enso0") if model == "kf" else None

    t0 = pd.Timestamp(track_plot_start)
    ins_mask = iq >= t0
    iq_w = iq[ins_mask]
    iy_w = iy[ins_mask, :]
    ihat_w = ihat[ins_mask, :]
    ilo_w = ilo[ins_mask, :]
    ihi_w = ihi[ins_mask, :]

    t_fc0 = fq[0] if len(fq) else None
    gap_q = int(d.get("gap_quarters", 0))
    line_color = "C0" if model == "kf" else "C2"
    band_color = "C0" if model == "kf" else "C2"
    band_tag = "KF" if model == "kf" else "VARX"
    ins_label = "KF 1-step" if model == "kf" else "VARX 1-step"
    fc_label = "KF forecast" if model == "kf" else "VARX forecast"

    for j in range(mY):
        ax = axes[j]
        ax.plot(iq_w, iy_w[:, j], color="black", linewidth=1.6, label="actual")
        ax.plot(iq_w, ihat_w[:, j], color=line_color, linewidth=1.4, label=ins_label if j == 0 else None)
        ax.fill_between(
            iq_w,
            ilo_w[:, j],
            ihi_w[:, j],
            color=band_color,
            alpha=0.22,
            label=f"95% band {band_tag} (in-sample)" if j == 0 else None,
        )

        out_ins = ~((iy_w[:, j] >= ilo_w[:, j]) & (iy_w[:, j] <= ihi_w[:, j]))
        if np.any(out_ins):
            ax.scatter(
                iq_w[out_ins],
                iy_w[out_ins, j],
                s=28,
                color="crimson",
                zorder=5,
                label=f"actual outside {band_tag} band" if j == 0 else None,
            )

        ax.plot(
            fq,
            fhat[:, j],
            color=line_color,
            linewidth=1.6,
            marker="o",
            markersize=4,
            label=fc_label if j == 0 else None,
        )
        ax.fill_between(
            fq,
            flo[:, j],
            fhi[:, j],
            color=band_color,
            alpha=0.30,
            label=f"95% band {band_tag} (forecast)" if j == 0 else None,
        )

        if fenso0 is not None:
            y0 = np.asarray(fenso0, dtype=float)
            out_fc0 = (y0[:, j] < flo[:, j]) | (y0[:, j] > fhi[:, j])
            ax.plot(
                fq,
                y0[:, j],
                color="red",
                linewidth=1.6,
                linestyle="-",
                marker="x",
                markersize=4,
                label="ENSO=0 baseline" if j == 0 else None,
            )
            if np.any(out_fc0):
                ax.scatter(
                    fq[out_fc0],
                    y0[out_fc0, j],
                    s=36,
                    facecolors="none",
                    edgecolors="red",
                    linewidths=1.2,
                    zorder=6,
                )

        if len(iq_w):
            ax.axvline(iq_w[-1], color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
        if t_fc0 is not None:
            ax.axvline(t_fc0, color="C1", linestyle=":", linewidth=0.9, alpha=0.85)

        cov_ins = _coverage_fraction(iy_w[:, j], ilo_w[:, j], ihi_w[:, j])
        ax.set_ylabel(endo[j])
        ax.set_title(f"actual in {band_tag} band: {cov_ins:.0%}")
        ax.grid(alpha=0.25)

    gap_note = f" | gap={gap_q}Q" if gap_q > 0 else ""
    model_title = "KF" if model == "kf" else "VARX"
    band_note = "KF S=HP'H+R" if model == "kf" else "VARX rolling residual SE"
    scen = d.get("enso_scenario") or ""
    scen_note = f" | ENSO {scen}" if scen else ""
    fig.suptitle(
        f"{country} — {model_title} track from {t0.year} ({band_note}, z={z_ci:g}){scen_note}{gap_note}",
        y=1.01,
        fontsize=10,
    )
    axes[0].legend(loc="upper left", fontsize=7, ncol=2)
    fig.autofmt_xdate()
    fig.tight_layout()
    prefix = "forecast_kf_track" if model == "kf" else "forecast_varx_track"
    fig.savefig(output_dir / f"{prefix}_{country}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_forecast_kf_track_paths(
    forecast_bundle: dict,
    *,
    output_dir: str | Path = OUTPUT_DIR_KF_TRACK,
    countries: list[str] | None = None,
    track_plot_start: str | pd.Timestamp = KF_TRACK_PLOT_START,
) -> None:
    """KF track + KF 95% bands; one row per endogenous variable."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    per = forecast_bundle.get("per_country", {})
    use_countries = countries or sorted(per.keys())
    z_ci = float(forecast_bundle.get("config", {}).get("z_ci", Z_CI))

    warned = False
    for country in use_countries:
        d = per.get(country)
        if not d or not d.get("kf_insample"):
            if not warned:
                print("[WARN] kf_insample missing; rerun forecast for track plots")
                warned = True
            continue
        _plot_track_paths(
            country, d, model="kf", output_dir=output_dir, track_plot_start=track_plot_start, z_ci=z_ci
        )


def plot_forecast_varx_track_paths(
    forecast_bundle: dict,
    *,
    output_dir: str | Path = OUTPUT_DIR_VARX_TRACK,
    countries: list[str] | None = None,
    track_plot_start: str | pd.Timestamp = KF_TRACK_PLOT_START,
) -> None:
    """VARX track + VARX residual-based 95% bands; one row per endogenous variable."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    per = forecast_bundle.get("per_country", {})
    use_countries = countries or sorted(per.keys())
    z_ci = float(forecast_bundle.get("config", {}).get("z_ci", Z_CI))

    warned = False
    for country in use_countries:
        d = per.get(country)
        if not d or not d.get("varx_insample") or d.get("varx_y_lower") is None:
            if not warned:
                print("[WARN] varx track/bounds missing; rerun forecast or --plot-only to backfill")
                warned = True
            continue
        _plot_track_paths(
            country, d, model="varx", output_dir=output_dir, track_plot_start=track_plot_start, z_ci=z_ci
        )


def _backfill_track_data(prep: dict, res: dict, d: dict) -> None:
    """Fill kf_insample / varx_insample / varx_y_hat on an existing per-country record."""
    pack = res.get("e_step_store")
    if pack is None:
        return
    valid = np.asarray(pack["valid_mask"], dtype=bool)
    if not np.any(valid):
        return
    last_t = int(np.where(valid)[0][-1])
    R = np.asarray(d.get("R", res.get("R")), dtype=float)
    z_ci = float(Z_CI)

    kf_mask = valid & np.isfinite(np.asarray(prep["Yd"], dtype=float)).all(axis=1)
    if not d.get("kf_insample"):
        d["kf_insample"] = _insample_kf_track(prep, pack, R, z_ci=z_ci)
    need_varx = (
        not d.get("varx_insample")
        or d.get("varx_y_hat") is None
        or d.get("varx_y_lower") is None
        or not (d.get("varx_insample") or {}).get("y_lower")
    )
    if need_varx and d.get("exo_forecast") is not None:
        d["varx_insample"] = _varx_insample_track(prep, kf_mask=kf_mask, z_ci=z_ci)
        exo_fc = _truncate_to_complete_required_exog(d["exo_forecast"], list(prep["EXO_use"]))
        if exo_fc.empty:
            return
        g = prep["g"]
        EXO_use = list(prep["EXO_use"])
        mu_x = np.nanmean(g[EXO_use].to_numpy(float), axis=0)
        sd_x = np.nanstd(g[EXO_use].to_numpy(float), axis=0) + 1e-8
        mX = len(EXO_use)
        z_fc = np.zeros((len(exo_fc), mX), dtype=float)
        for j, col in enumerate(EXO_use):
            raw = pd.to_numeric(exo_fc[col], errors="coerce").to_numpy(float)
            z_fc[:, j] = (raw - mu_x[j]) / sd_x[j]
        if not np.isfinite(z_fc).all():
            return
        vy, vlo, vhi = _varx_multistep_forecast(prep, last_t=last_t, z_fc=z_fc, z_ci=z_ci)
        d["varx_y_hat"] = vy
        d["varx_y_lower"] = vlo
        d["varx_y_upper"] = vhi


def enrich_kf_insample_if_missing(
    bundle: dict,
    *,
    path: str | None = None,
    max_em_iter: int = MAX_EM_ITER,
) -> dict:
    """Backfill kf/varx track fields from EM when loading an older forecast pickle."""
    per = bundle.get("per_country", {})
    if not per:
        return bundle

    path = path or bundle.get("config", {}).get("PATH") or gp.PATH
    for country, d in per.items():
        if not d:
            continue
        need = (
            not d.get("kf_insample")
            or not d.get("varx_insample")
            or d.get("varx_y_hat") is None
            or d.get("varx_y_lower") is None
            or not (d.get("varx_insample") or {}).get("y_lower")
        )
        if not need:
            continue
        prep, res = gp._run_kf_em_cached(
            PATH=path,
            country=country,
            COL_COUNTRY=gp.COL_COUNTRY,
            COL_TIME=gp.COL_TIME,
            ENDO=gp.ENDO,
            EXO=gp.EXO,
            lags=gp.lags,
            min_T=gp.lags + 5,
            max_em_iter=max_em_iter,
            exo_mode="all",
        )
        if prep is None or res is None:
            continue
        _backfill_track_data(prep, res, d)
        print(f"[OK] backfilled track data: {country}")
    return bundle


def save_forecast_pickle(bundle: dict, path: str | Path = FORECAST_PICKLE_PATH) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(bundle, f)
    print(f"[PICKLE] Saved: {path}")


def _load_core_country_bundle(path: Path) -> dict:
    with path.open("rb") as f:
        bundle = pickle.load(f)
    if not isinstance(bundle, dict):
        raise ValueError(f"Invalid country pickle: {path}")
    return bundle


def _approved_specs_from_country_pickles(
    source_dir: str | Path = CORE_COUNTRY_FORECAST_BACKUP_DIR,
) -> dict[str, dict]:
    """Read the approved Core-12 specs from existing country pickles."""
    source_dir = Path(source_dir)
    specs: dict[str, dict] = {}
    for country in CORE_COUNTRIES:
        path = source_dir / f"{country}.pkl"
        if not path.exists():
            continue
        bundle = _load_core_country_bundle(path)
        approved = (bundle.get("forecasts") or {}).get("approved", {})
        settings = approved.get("approved_settings") if isinstance(approved, dict) else None
        if not isinstance(settings, dict):
            continue
        specs[country] = dict(settings)
    return specs


def _apply_forecast_coeff_method(fc: dict, coeff_method: str) -> dict:
    out = dict(fc)
    if coeff_method != "last":
        method_pack = fc.get("forecast_methods", {}).get(coeff_method)
        if not isinstance(method_pack, dict):
            raise RuntimeError(f"Forecast method {coeff_method!r} is unavailable")
        for key in ("y_hat", "y_hat_enso0", "y_hat_iod0", "y_hat_heat0", "heat0_var", "y_hat_dry0", "dry0_var",
                    "y_lower", "y_upper"):
            if key in method_pack:
                out[key] = method_pack[key]
    out["selected_coeff_method"] = coeff_method
    return out


def run_approved_core_country_forecasts(
    *,
    source_dir: str | Path = CORE_COUNTRY_FORECAST_BACKUP_DIR,
    output_dir: str | Path = CORE_COUNTRY_FORECAST_DIR,
    path: str | None = None,
    countries: list[str] | None = None,
) -> dict[str, dict]:
    """Regenerate only the approved Core-12 country pickle entries.

    The approved country specs are read from the source pickles, usually the
    backup originals. EM fitting uses each approved EXO/update_P0/max-iteration
    setting, and the forecast step uses ragged observed-forward initialization
    when the current panel has partially observed quarters.
    """
    source_dir = Path(source_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = path or gp.PATH
    specs = _approved_specs_from_country_pickles(source_dir)
    countries_to_run = countries or CORE_COUNTRIES
    out: dict[str, dict] = {}

    for country in countries_to_run:
        spec = specs.get(country)
        if not spec:
            print(f"[SKIP] {country}: no approved spec in {source_dir}")
            continue
        if spec.get("estimator") == "discount":
            print(f"[SKIP] {country}: approved spec uses the discount KF; rerun "
                  "analysis/diagnose/approve_recommended_specs.py instead of the EM refit")
            continue
        exo_vars = list(spec.get("exo_vars") or spec.get("external_variables") or [])
        if not exo_vars:
            print(f"[SKIP] {country}: approved spec has no exogenous variables")
            continue
        max_em_iter = int(spec.get("max_em_iter", MAX_EM_ITER))
        update_P0 = bool(spec.get("update_P0", True))
        coeff_method = str(spec.get("coeff_method", "last"))

        prep, res = gp._run_kf_em_cached(
            PATH=path,
            country=country,
            COL_COUNTRY=gp.COL_COUNTRY,
            COL_TIME=gp.COL_TIME,
            ENDO=gp.ENDO,
            EXO=exo_vars,
            lags=gp.lags,
            min_T=gp.lags + 5,
            max_em_iter=max_em_iter,
            exo_mode="all",
            update_P0=update_P0,
        )
        if prep is None or res is None:
            print(f"[SKIP] {country}: no EM result")
            continue

        exo_fc = build_forecast_exo_df_multi(
            exo_vars,
            country,
            enso_map=FORECAST_ENSO_MEAN,
            target_quarters=FORECAST_TARGET_QUARTERS,
        )
        fc = forecast_country_from_em(
            prep,
            res,
            exo_fc,
            country=country,
            scenario_name="approved",
        )
        if fc is None:
            print(f"[SKIP] {country}: forecast failed")
            continue

        fc = _apply_forecast_coeff_method(fc, coeff_method)
        fc["scenario_name"] = "approved"
        fc["enso_scenario"] = "approved" if set(ENSO_DRIVERS) & set(exo_vars) else None
        fc["climate_variant"] = climate_variant_key(exo_vars)
        fc["approved_country_spec"] = True
        fc["approved_settings"] = {
            "country": country,
            "exo_vars": exo_vars,
            "max_em_iter": max_em_iter,
            "update_P0": update_P0,
            "coeff_method": coeff_method,
            "counterfactual": "same fitted model, selected climate driver set to raw 0",
        }
        fc["setting"] = (
            f"{'+'.join(exo_vars)} | lag{gp.lags} | KF | coeff={coeff_method} | "
            f"EM={max_em_iter} | P0={'EM' if update_P0 else 'init'}"
        )

        src_path = source_dir / f"{country}.pkl"
        if src_path.exists():
            country_bundle = _load_core_country_bundle(src_path)
        else:
            country_bundle = {
                "format": "core_country_forecast_v1",
                "country": country,
                "source_pickle": str(FORECAST_PICKLE_PATH),
                "source_format": None,
                "source_active_scenario": "approved",
                "forecasts": {},
            }
        forecasts = dict(country_bundle.get("forecasts") or {})
        forecasts["approved"] = fc
        country_bundle["format"] = "core_country_forecast_v1"
        country_bundle["country"] = country
        country_bundle["forecasts"] = forecasts
        country_bundle["source_active_scenario"] = "approved"

        out_path = output_dir / f"{country}.pkl"
        with out_path.open("wb") as f:
            pickle.dump(country_bundle, f, protocol=pickle.HIGHEST_PROTOCOL)
        out[country] = fc
        print(
            f"[OK] {country}: {fc['setting']} steps={len(fc['fc_quarters'])} "
            f"ragged={bool(fc.get('ragged_edge_init'))}"
        )

    return out


def _plot_bundle_all_charts(bundle: dict, *, scenario: str | None = None) -> None:
    """Write forecast / KF track / VARX track PNGs for one scenario bundle."""
    scenario = scenario or bundle.get("config", {}).get("enso_scenario", "mean")
    dirs = _scenario_output_dirs(scenario)
    plot_forecast_paths(bundle, output_dir=dirs["forecast"])
    plot_forecast_kf_track_paths(bundle, output_dir=dirs["kf_track"])
    plot_forecast_varx_track_paths(bundle, output_dir=dirs["varx_track"])


def main(*, plot_only: bool = False) -> dict:
    if plot_only:
        with FORECAST_PICKLE_PATH.open("rb") as f:
            saved = pickle.load(f)
        print(f"[INFO] plot-only from {FORECAST_PICKLE_PATH}")
        if "scenarios" in saved:
            for scenario, bundle in saved["scenarios"].items():
                bundle = enrich_kf_insample_if_missing(bundle)
                _plot_bundle_all_charts(bundle, scenario=scenario)
            return saved
        saved = enrich_kf_insample_if_missing(saved)
        _plot_bundle_all_charts(saved)
        return saved

    scenario_bundles = run_forecast_all_enso_scenarios()
    climate_variants = run_forecast_all_climate_variants()
    gp.print_numerical_diagnostics()
    saved = {"scenarios": scenario_bundles, "climate_variants": climate_variants}
    save_forecast_pickle(saved)
    for scenario, bundle in scenario_bundles.items():
        _plot_bundle_all_charts(bundle, scenario=scenario)
    return saved


if __name__ == "__main__":
    import sys

    main(plot_only="--plot-only" in sys.argv)
