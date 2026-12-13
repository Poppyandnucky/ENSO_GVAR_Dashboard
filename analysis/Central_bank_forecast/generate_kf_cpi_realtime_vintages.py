"""Pseudo real-time KF CPI forecasts for the central-bank comparison (CB CPI Forecasts tab).

Model per country = the approved spec in Dash_Input/country_forecasts/<ISO>.pkl (Dec 8 2026:
discount KF, lambda 0.99, kappa and exogenous drivers as approved; "_L2" = lag-2 driver), on the
dashboard's data prep (new panel, standardized with full-sample mean / sd).
Vintages: TRP_Core_Model kf_vintages(refit="filter"): for every origin quarter t the filter is
rerun on data up to t with the full-sample lambda / kappa, and CPI is forecast for t+1..t+HORIZON
using the realised exogenous path (climate / oil known ex post -- the usual pseudo real-time
convention here; endogenous data are never used beyond t).
Alignment with CB reports (user, Dec 8 2026): a CB report in quarter r is compared with the KF origin
t = r, i.e. the KF knows quarter r's data (the CB report itself carries a nowcast of quarter r);
the KF forecasts r+1..r+HORIZON, h = target - report = 1..HORIZON. The tab starts the KF line at
the realized CPI of quarter r. (Before Dec 8 evening: origin = r - 1.)
Each origin also gets an h = 0 row: CPI of quarter r itself (value_type "observed", or "nowcast"
when CPI is not yet in the panel for r).
Ragged edge (user's rule, same as the dashboard's _ragged_edge_completed_history): for report
quarters r after the last complete quarter T (some of GDP/CPI/FX/EX missing), take the coefficients
filtered up to T, predict T+1, replace the entries observed at T+1 with their real values, keep the
prediction for the missing ones, and roll on to r; the forecast for r+1.. starts from that completed
row. Only values observed up to r are used. Column ragged_imputed lists what was filled.
CB fallback (user, Dec 8 2026): where the IMF panel lacks CPI_YoY / GDP_YoY in such a quarter, the
central bank's own value is used if a CB report dated <= r carries it (history or current-quarter
estimate, h <= 0; merged_poppy_priority_v2/<ISO>/forecasts.csv, latest such report). Only what
neither source has is predicted. Notes mark CB-filled entries as "<var><-CB".
Beyond the last sample quarter the exogenous path is the panel's own exogenous values (the panel
already carries the climate forecast quarters), completed with the dashboard's forecast path
(approved pickle "exo_forecast", e.g. OIL_YoY from the oil file); raw units standardized with the
same mean / sd; no further
assumption (user, Dec 8 2026), so forecasts stop where that path ends (IOD countries 2027Q2,
Heat/Dry countries 2027Q4) and the latest reports have fewer than 9 quarters.

Output: analysis/Central_bank_forecast/kf_cpi_realtime_vintages.csv
  country, origin_qtr, report_qtr, target_qtr, h, KF_forecast (CPI YoY %), spec, coeff, lambda, kappa
Then rerun preprocess_cpi_dashboard_data.py so the workbook gets the "KF Forecasts" sheet.
Usage (from TRP_Dashboard):
  python3 analysis/Central_bank_forecast/generate_kf_cpi_realtime_vintages.py [--countries COL ...]
"""
from __future__ import annotations

import argparse, os, pickle, sys, warnings
from pathlib import Path

os.environ.setdefault("COUNTRY_DIAG_NONINTERACTIVE", "1")
os.environ.setdefault("MPLBACKEND", "Agg")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "analysis" / "diagnose"))
import country_diag as cd  # noqa: E402

sys.path.insert(0, "/Users/poppy/Desktop/TRP_Core_Model/src")
from trp_core_model.forecast import discount_filter, estimate, forecast_coefficients, kf_forecast, kf_vintages  # noqa: E402

bid, gkf = cd.bid, cd.gkf
PKL_DIR = ROOT / "Dash_Input" / "country_forecasts"
OUT = HERE / "kf_cpi_realtime_vintages.csv"
CB_COUNTRIES = ["BRA", "CHL", "COL", "EGY", "IND", "MEX", "PER", "PHL", "THA", "ZAF"]
HORIZON = 9          # origin steps 1..9 = report h 1..9
MIN_ORIGIN = 12      # quarters of data before the first origin
CHECK_CORE = True    # compare with core kf_vintages on the non-extended part
CB_ROOT = Path.home() / "Desktop" / "TRP_visualization_Tool" / "merged_poppy_priority_v2"
CB_VARS = {"CPI": "CPI_YoY", "GDP": "GDP_YoY"}


def load_cb_history(country: str) -> pd.DataFrame | None:
    f = CB_ROOT / country / "forecasts.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f)
    d = d[pd.to_numeric(d["h"], errors="coerce").le(0) & d["variable"].isin(list(CB_VARS))].copy()
    d["endo"] = d["variable"].map(CB_VARS)
    d["report_p"] = pd.PeriodIndex(d["report"].astype(str), freq="Q")
    d["target_p"] = pd.PeriodIndex(d["target"].astype(str), freq="Q")
    d["forecast"] = pd.to_numeric(d["forecast"], errors="coerce")
    return d.dropna(subset=["forecast"])


def cb_value(cb: pd.DataFrame | None, endo: str, p: pd.Period, r: pd.Period) -> float:
    if cb is None:
        return np.nan
    rows = cb[cb["endo"].eq(endo) & cb["target_p"].eq(p) & cb["report_p"].le(r)]
    return float(rows.sort_values(["report_p", "h"])["forecast"].iloc[-1]) if len(rows) else np.nan


def approved_spec(country: str) -> dict:
    b = pickle.load(open(PKL_DIR / f"{country}.pkl", "rb"))
    s = dict(b["forecasts"]["approved"]["approved_settings"])
    if s.get("estimator") != "discount":
        raise SystemExit(f"STOP: {country} approved spec is not the discount KF: {s}")
    s["exo_forecast"] = b["forecasts"]["approved"].get("exo_forecast")
    return s


def future_exo(country: str, s: dict, prep, q: pd.PeriodIndex, panel_l2: pd.DataFrame) -> np.ndarray:
    """Standardized exogenous rows after the sample: panel values, then the dashboard path."""
    exo = list(prep.exo_use)
    pc = panel_l2[panel_l2["country"].eq(country)].copy()
    pc["q"] = pd.PeriodIndex(pd.to_datetime(pc["quarter"]), freq="Q")
    from_panel = pc.drop_duplicates("q", keep="last").set_index("q")[exo].apply(pd.to_numeric, errors="coerce")
    e = s.get("exo_forecast")
    if e is not None and len(e):
        missing = [c for c in exo if c not in e.columns]
        if missing:
            raise SystemExit(f"STOP: {country} exo_forecast lacks {missing}")
        e = e.copy()
        e["q"] = pd.PeriodIndex(pd.to_datetime(e["exo_quarter"]), freq="Q")
        e = e.drop_duplicates("q", keep="last").set_index("q")[exo].apply(pd.to_numeric, errors="coerce")
        both = from_panel.index.intersection(e.index)
        a, b = from_panel.loc[both].to_numpy(float), e.loc[both].to_numpy(float)
        ok = np.isfinite(a) & np.isfinite(b)
        if not np.allclose(a[ok], b[ok], atol=1e-6):
            raise SystemExit(f"STOP: {country} panel exo and dashboard exo_forecast disagree")
        e = from_panel.combine_first(e)
    else:
        e = from_panel
    # Overlap check: the path's in-sample quarters must equal the sample's raw values.
    pos = {p: i for i, p in enumerate(q)}
    for p, row in e[e.index <= q[-1]].iterrows():
        if p in pos and np.isfinite(row.to_numpy(float)).all():
            if not np.allclose(row.to_numpy(float), prep.x_raw[pos[p]], atol=1e-6, equal_nan=True):
                raise SystemExit(f"STOP: {country} exo_forecast at {p} != panel value "
                                 f"({row.to_numpy(float)} vs {prep.x_raw[pos[p]]})")
    rows = []
    p = q[-1] + 1
    while p in e.index and np.isfinite(e.loc[p].to_numpy(float)).all():
        rows.append((e.loc[p].to_numpy(float) - prep.x_mu) / prep.x_sd)
        p += 1
    return np.asarray(rows, float).reshape(-1, len(exo))


def vintages_ext(y, zz, full, coeff):
    """kf_vintages(refit="filter", method="discount") but with z extended past the sample."""
    z = zz[: len(y)]
    out = np.full((len(y) - MIN_ORIGIN, HORIZON, y.shape[1]), np.nan)
    for i, origin in enumerate(range(MIN_ORIGIN, len(y))):
        ys, zs = y[: origin + 1], z[: origin + 1]
        filtered = discount_filter(ys, zs, full["theta0"], full["P0"], lam=full["lambda"],
                                   kappa=full["kappa"], lam_exo=full["lambda_exo"], lags=bid.LAGS)
        theta = forecast_coefficients(filtered, coeff="last" if coeff == "last" else "avg", window=4)
        steps = min(HORIZON, len(zz) - origin)
        if steps >= 1:
            out[i, :steps] = kf_forecast(ys, zs, theta, zz[origin + 1: origin + steps], horizon=steps, lags=bid.LAGS)
    return out


def ragged_vintages(country, prep, q, y, zz, full, coeff, panel_l2):
    """Origins after the last complete quarter T, completed with the user's ragged-edge rule.

    For each origin r the chain T+1..r is rebuilt with what was known at r (IMF panel, then CB
    reports dated <= r). Returns (period, completed_row_std, cpi_source, forecast std, note).
    """
    endo = list(prep.endo_use)
    pc = panel_l2[panel_l2["country"].eq(country)].copy()
    pc["q"] = pd.PeriodIndex(pd.to_datetime(pc["quarter"]), freq="Q")
    raw = pc.drop_duplicates("q", keep="last").set_index("q")[endo].apply(pd.to_numeric, errors="coerce")
    z = zz[: len(y)]
    filtered = discount_filter(y, z, full["theta0"], full["P0"], lam=full["lambda"], kappa=full["kappa"],
                               lam_exo=full["lambda_exo"], lags=bid.LAGS)
    theta = forecast_coefficients(filtered, coeff="last" if coeff == "last" else "avg", window=4)
    cb = load_cb_history(country)
    jc = endo.index("CPI_YoY")

    def known(p, r):
        """Raw values of quarter p known at origin r, and their source per variable."""
        vals = raw.loc[p].to_numpy(float).copy() if p in raw.index else np.full(len(endo), np.nan)
        src = np.where(np.isfinite(vals), "IMF", "")
        for i, v in enumerate(endo):
            if not np.isfinite(vals[i]):
                c = cb_value(cb, v, p, r)
                if np.isfinite(c):
                    vals[i], src[i] = c, "CB"
        return vals, src

    out = []
    r = q[-1] + 1
    while len(y) + (r - q[-1]).n - 1 < len(zz):            # exogenous value exists for r
        if not np.isfinite(known(r, r)[0]).any():
            break
        ys, zs, notes = y.copy(), z.copy(), []
        p = q[-1] + 1
        while p <= r:
            t = len(ys)
            y_pred = kf_forecast(ys, zs, theta, np.empty((0, zz.shape[1])), horizon=1, lags=bid.LAGS)[0]
            vals, src = known(p, r)
            obs = np.isfinite(vals)
            yc = y_pred.copy()
            yc[obs] = (vals[obs] - prep.y_mu[obs]) / prep.y_sd[obs]
            ys, zs = np.vstack([ys, yc]), np.vstack([zs, zz[t]])
            parts = [endo[i] for i in range(len(endo)) if not obs[i]]
            parts += [f"{endo[i]}<-CB" for i in range(len(endo)) if src[i] == "CB"]
            notes.append(f"{p}: " + ",".join(parts))
            if p == r:
                cpi_src = {"IMF": "observed", "CB": "observed_CB"}.get(src[jc], "nowcast")
            p += 1
        t = len(ys) - 1
        steps = min(HORIZON, len(zz) - t)
        fc = kf_forecast(ys, zs, theta, zz[t + 1: t + steps], horizon=steps, lags=bid.LAGS) if steps >= 1 else None
        out.append((r, ys[-1], cpi_src, fc, "; ".join(notes)))
        r += 1
    return out


def country_vintages(country: str, panel: pd.DataFrame) -> pd.DataFrame:
    s = approved_spec(country)
    exo = list(s["exo_vars"])
    cd._set_bid_globals(country)
    panel_l2 = gkf.add_lag2_columns(panel, exo)
    prep = bid._prepare_run("cb_compare", {"data_vintage": "new_panel", "external_variables": exo,
                                           "drop_last_n": 0, "append_new_n": 0},
                            {"new_panel": panel_l2})
    y, z = np.asarray(prep.y, float), np.asarray(prep.x, float)
    q = pd.PeriodIndex(pd.to_datetime(pd.Index(prep.quarters)), freq="Q")
    if not (np.diff(q.astype("int64")) == 1).all():
        raise SystemExit(f"STOP: {country} sample has gaps between quarters")
    j = list(prep.endo_use).index("CPI_YoY")
    coeff = s["coeff_method"]
    z_ext = future_exo(country, s, prep, q, panel_l2)
    zz = np.vstack([z, z_ext]) if len(z_ext) else z
    full = estimate(y, z, method="discount", lags=bid.LAGS, lambdas=(s["lambda"],), kappas=(s["kappa"],))
    v = vintages_ext(y, zz, full, coeff)
    if CHECK_CORE:  # identical to the core kf_vintages wherever no extension is involved
        ref = kf_vintages(y, z, first_origin=MIN_ORIGIN, horizon=HORIZON,
                          coeff="last" if coeff == "last" else "avg", window=4, refit="filter",
                          lags=bid.LAGS, method="discount", lambdas=(s["lambda"],), kappas=(s["kappa"],))
        ok = np.isfinite(ref)
        if not np.allclose(v[ok], ref[ok], atol=1e-9):
            raise SystemExit(f"STOP: {country} extended vintages differ from core kf_vintages")
    rows = []
    base = {"spec": "+".join(exo), "coeff": coeff, "lambda": s["lambda"], "kappa": s["kappa"]}
    to_raw = lambda val: float(val * prep.y_sd[j] + prep.y_mu[j])

    def add(period, h, value, value_type, exo_source, imputed=""):
        rows.append({"country": country, "origin_qtr": str(period), "report_qtr": str(period),
                     "target_qtr": str(period + h), "h": h, "KF_forecast": value, "value_type": value_type,
                     "exo_source": exo_source, "ragged_imputed": imputed, **base})

    for i, origin in enumerate(range(MIN_ORIGIN, len(y))):
        add(q[origin], 0, to_raw(y[origin, j]), "observed", "")
        for k in range(1, HORIZON + 1):
            val = v[i, k - 1, j]
            if np.isfinite(val):
                add(q[origin], k, to_raw(val), "forecast",
                    "panel" if origin + k - 1 < len(y) else "dashboard_exo_path")
    for period, yc, cpi_src, fc, note in ragged_vintages(country, prep, q, y, zz, full, coeff, panel_l2):
        add(period, 0, to_raw(yc[j]), cpi_src, "", note)
        if fc is not None:
            for k in range(1, len(fc) + 1):
                add(period, k, to_raw(fc[k - 1, j]), "forecast", "dashboard_exo_path", note)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--countries", nargs="+", default=CB_COUNTRIES)
    a = ap.parse_args()
    bid.COUNTRY_SPECIFIC_WRITE_PANEL = False
    panel = bid._load_panel("new_panel")
    frames = []
    for c in a.countries:
        d = country_vintages(c, panel)
        frames.append(d)
        last = d[d.report_qtr.eq(d.report_qtr.max())]
        print(f"{c}: {d.report_qtr.nunique()} report quarters {d.report_qtr.min()}..{d.report_qtr.max()}, "
              f"spec {d.spec.iloc[0]} ({d.coeff.iloc[0]}); last report targets {last.target_qtr.min()}.."
              f"{last.target_qtr.max()}; max target {d.target_qtr.max()}", flush=True)
    out = pd.concat(frames, ignore_index=True)
    if OUT.exists() and a.countries != CB_COUNTRIES:
        old = pd.read_csv(OUT)
        out = pd.concat([old[~old.country.isin(a.countries)], out], ignore_index=True)
    out.to_csv(OUT, index=False, float_format="%.4f")
    print(f"wrote {OUT} ({len(out)} rows); now rerun preprocess_cpi_dashboard_data.py")


if __name__ == "__main__":
    main()
