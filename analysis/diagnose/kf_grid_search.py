"""KF specification grid per country, with a GDP sign check. Diagnostic only.

Nothing is saved to Dash_Input/country_forecasts (no pickles) and the panel is only read.

Grid (per country): climate driver {ENSO, Heat, Dry, IOD} x {alone, + OIL_YoY}
  (runs before Dec 8 2026 used the panel's truncated HeatDry / HeatDryF instead of Heat / Dry)
                    x P0 {EM (P0 updated by EM), init (P0 fixed)} x coeff {last, avg4}
  = 32 specs; coeff only changes the forecast, so 16 EM fits per country.
Fit/forecast: the same code path as country_diag.py (baseline_intervention_kf_diag._prepare_run,
  _run_kf_em_trace, gvar_kf_forecast.forecast_country_from_em with ragged-edge init), EM 10 iter,
  data_vintage new_panel (analysis/gvar_panel_streamlit (8 + EGY + PER).csv).
ENSO path: the quarterly mean of analysis/ENSO_climate_total.csv (RONI history + CPC forecast
  median) is passed as the ENSO forecast map, replacing the hard-coded FORECAST_ENSO_MEAN in
  gvar_kf_forecast.py (stale: 2026Q3 1.78 there vs 1.69 observed).

GDP sign check ("adverse shock -> GDP down", user decision Dec 7 2026):
  effect_h = GDP forecast - GDP forecast with the climate driver set to raw 0 (dashboard
  counterfactual), pp; driver_h = climate value feeding target quarter h (exo table row).
  Informative quarters: |driver_h| >= 0.5. Expected sign = -sign(driver_h) (El Nino / heat / dry /
  positive IOD = adverse). agree = share of informative quarters with sign(effect) == expected;
  mean_ok = sign(mean effect) == -sign(mean driver) over informative quarters.
  Status order: diverged (in-sample GDP RMSE > MAX_RMSE pp or not finite: EM/filter blew up),
  no_informative_quarter, negligible (max |effect| < MIN_EFFECT pp: says nothing about direction),
  pass (mean_ok and agree >= 0.5 and max |effect| <= MAX_EFFECT pp), too_large, wrong_sign.
Ranking among passing specs: in-sample one-step GDP RMSE (raw pp) over 2010Q1 on, COVID quarters
  2020Q1-2021Q4 excluded (lower = better).

--method discount (Dec 7 2026): estimation by TRP_Core_Model discount.run_discount instead of EM:
  Minnesota prior, discount factor lambda fixed (--lam, default 0.99), observation covariance
  learned online with kappa in {0.94, 0.96, 0.98} chosen by predictive likelihood; one filter +
  one smoother pass, no P0 option (16 specs per country). The result is mapped into the EM result
  layout so the dashboard forecast code (ragged edge, counterfactual) is unchanged.
  Pseudo real-time GDP errors (TRP_Core_Model kf_vintages, refit="filter": full-sample kappa,
  origins RT_FROM on, realised exogenous path, COVID targets out) for h = 1..4.
  OIL rule ("keep climate only unless OIL is clearly better", user Dec 7 2026): for each climate
  variable and coeff, climate+OIL is used only if, on common target quarters, its h=1 GDP RMSE is
  lower with a one-sided Diebold-Mariano p < DM_ALPHA (squared-error loss) AND its h=4 RMSE is not
  higher. h=1 needs no future exogenous values (target t+1 uses z_t), so it is a true real-time test.
  Selection: among specs that pass the sign check, lowest pseudo real-time h=1 GDP RMSE.

Usage (from TRP_Dashboard):
  python3 analysis/diagnose/kf_grid_search.py                          # EM, 12 countries
  python3 analysis/diagnose/kf_grid_search.py --method discount        # discount, lambda 0.99
  python3 analysis/diagnose/kf_grid_search.py --countries BRA PER
Outputs: analysis/diagnose/output/kf_grid/<date>[_discount]/grid.csv (one row per spec),
  effects.csv (per quarter), best.csv (selected spec per country, vs the approved spec),
  oil_tests.csv (discount only), summary.json.
"""
from __future__ import annotations

import argparse, datetime as dt, json, os, pickle, sys, warnings
from pathlib import Path

os.environ.setdefault("COUNTRY_DIAG_NONINTERACTIVE", "1")
os.environ.setdefault("MPLBACKEND", "Agg")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import country_diag as cd  # noqa: E402

CORE_SRC = Path("/Users/poppy/Desktop/TRP_Core_Model/src")
sys.path.insert(0, str(CORE_SRC))
from trp_core_model.discount import run_discount  # noqa: E402
from trp_core_model.forecast import kf_vintages  # noqa: E402

bid, gkf = cd.bid, cd.gkf
ROOT = cd.ROOT
COUNTRIES = ["BRA", "CHL", "COL", "MEX", "KEN", "ZAF", "IND", "IDN", "THA", "PER", "PHL", "EGY"]
CLIMATE = ["ENSO", "Heat", "Dry", "IOD"]          # Heat / Dry replaced HeatDry / HeatDryF (Dec 8 2026)
CF_KEY = {"ENSO": "y_hat_enso0", "IOD": "y_hat_iod0", "Heat": "y_hat_heat0", "Dry": "y_hat_dry0",
          "HeatDry": "y_hat_heat0", "HeatDryF": "y_hat_heat0"}
CF_KEY.update({f"{k}_L2": v for k, v in list(CF_KEY.items())})
THRESH, MAX_EFFECT, MIN_EFFECT, MAX_RMSE, EM_ITER = 0.5, 3.0, 0.1, 10.0, 10
RMSE_FROM, COVID = "2010-01-01", ("2020-01-01", "2021-10-01")
RT_FROM, DM_ALPHA, HORIZON = "2012-10-01", 0.10, 4


def enso_map_from_roni() -> dict[str, float]:
    r = pd.read_csv(ROOT / "analysis" / "ENSO_climate_total.csv", parse_dates=["date"]).set_index("date")["RONI"]
    g = r.groupby(r.index.to_period("Q"))
    q = g.mean()[g.count() == 3]
    return {str(k): float(v) for k, v in q.items()}


def approved_label(country: str) -> str:
    try:
        b = pickle.load(open(ROOT / "Dash_Input" / "country_forecasts" / f"{country}.pkl", "rb"))
        a = b["forecasts"]["approved"]
        s = a.get("approved_settings") or {}
        exo = "+".join(s.get("exo_vars") or a.get("EXO_use") or [])
        p0 = "EM" if s.get("update_P0", True) else "init"
        return f"{exo} | P0={p0} | coeff={s.get('coeff_method') or a.get('selected_coeff_method', '?')}"
    except Exception as exc:                                    # noqa: BLE001
        return f"? ({type(exc).__name__})"


def discount_result(prep, lam):
    """run_discount on the dashboard's standardized y/x, returned in _run_kf_em_trace's layout."""
    r = run_discount(prep.y, prep.x, lags=bid.LAGS, lambdas=(lam,))
    f, s = r["filter"], r["smoother"]
    last = int(np.where(f["valid_mask"])[0][-1])
    pack = {k: f[k] for k in ("theta_filt", "P_filt", "theta_pred", "P_pred", "H_list", "y_list", "valid_mask")}
    pack.update(theta_smooth=s["theta_smooth"], P_smooth=s["P_smooth"], J_hist=s["J"])
    e = f["innovations"]
    return {"status": "ok", "reason": "", "history": pd.DataFrame(), "coeff_by_iter": {},
            "theta0": r["theta0"], "P0": r["P0"], "R": r["R"],
            "Q": (1.0 / lam - 1.0) * f["P_filt"][last],          # forecast-time drift, used for bands only
            "rmse": float(np.sqrt(np.nanmean(e ** 2))), "e_raw": e, "theta_est": f["theta_filt"],
            "Y_pred": prep.y - e, "P_hist": f["P_filt"], "e_step_store": pack,
            "lambda": r["lambda"], "kappa": r["kappa"], "loglik": r["loglik"]}


def fit(country, exo_vars, p0_fixed, panels, enso_map, method="em", lam=0.99):
    cd.MAX_EM_ITER, cd.P0_FIXED = EM_ITER, p0_fixed
    cd._set_bid_globals(country)
    prep = bid._prepare_run("grid", {"data_vintage": "new_panel", "external_variables": list(exo_vars),
                                     "drop_last_n": 0, "append_new_n": 0}, panels)
    res = bid._run_kf_em_trace(prep) if method == "em" else discount_result(prep, lam)
    if res.get("status") != "ok":
        raise RuntimeError(res.get("reason"))
    exo = gkf.build_forecast_exo_df_multi(list(prep.exo_use), country, enso_map=enso_map,
                                          target_quarters=gkf.FORECAST_TARGET_QUARTERS)
    gkf.RAGGED_EDGE_FORECAST_INIT = True
    fc = gkf.forecast_country_from_em(cd._prep_dict(prep), res, exo, country=country, scenario_name="mean")
    if fc is None:
        raise RuntimeError("no forecast")
    return prep, res, exo, fc


def gdp_rmse(prep, res, fc):
    e = np.asarray(res["e_raw"], float)[:, list(prep.endo_use).index("GDP_YoY")]
    j = list(fc["ENDO_use"]).index("GDP_YoY")
    e = e * float(np.asarray(fc["y_sd"])[j])                   # standardized -> pp
    q = pd.to_datetime(pd.Index(prep.quarters))
    keep = (q >= RMSE_FROM) & ~((q >= COVID[0]) & (q <= COVID[1])) & np.isfinite(e)
    return float(np.sqrt(np.mean(e[keep] ** 2))) if keep.any() else np.nan


def realtime_errors(prep, res, coeff, lam):
    """Pseudo real-time GDP errors (pp) by target quarter, h = 1..HORIZON (discount only)."""
    y, z = np.asarray(prep.y, float), np.asarray(prep.x, float)
    q = pd.to_datetime(pd.Index(prep.quarters))
    gdp = pd.to_numeric(prep.g.set_index(pd.to_datetime(prep.g["quarter"]))["GDP_YoY"], errors="coerce")
    sd = float(np.nanstd(gdp.reindex(q).to_numpy(float)) + 1e-8)
    first = int(np.searchsorted(q, pd.Timestamp(RT_FROM)))
    v = kf_vintages(y, z, first_origin=first, horizon=HORIZON, coeff="last" if coeff == "last" else "avg",
                    window=4, refit="filter", lags=bid.LAGS, method="discount", lambdas=(lam,),
                    kappas=(res["kappa"],))
    out = {}
    for h in range(1, HORIZON + 1):
        errs = {}
        for i, origin in enumerate(range(first, len(y))):
            t = origin + h
            if t >= len(y) or not np.isfinite(v[i, h - 1, 0]):
                continue
            if pd.Timestamp(COVID[0]) <= q[t] <= pd.Timestamp(COVID[1]):
                continue
            errs[q[t]] = (v[i, h - 1, 0] - y[t, 0]) * sd
        out[h] = pd.Series(errs, dtype=float)
    return out


def dm_test(e_new, e_base, h):
    """One-sided Diebold-Mariano (squared error): small p = e_new better. Newey-West lag h-1."""
    from math import erf, sqrt
    both = pd.concat([e_new, e_base], axis=1, keys=["n", "b"]).dropna()
    d = (both["n"] ** 2 - both["b"] ** 2).to_numpy()
    n = len(d)
    if n < 8:
        return np.nan, n, np.nan, np.nan
    dc = d - d.mean()
    var = dc @ dc / n
    for lag in range(1, h):
        var += 2 * (1 - lag / h) * (dc[lag:] @ dc[:-lag]) / n
    t = d.mean() / np.sqrt(max(var, 1e-12) / n)
    p = 0.5 * (1 + erf(t / sqrt(2)))
    return float(p), n, float(np.sqrt(np.mean(both["n"] ** 2))), float(np.sqrt(np.mean(both["b"] ** 2)))


def evaluate(country, clim, exo_vars, p0, coeff, prep, res, exo, fc):
    pack = fc if coeff == "last" else fc["forecast_methods"][coeff]
    j = list(fc["ENDO_use"]).index("GDP_YoY")
    sd, mu = float(np.asarray(fc["y_sd"])[j]), float(np.asarray(fc["y_mu"])[j])
    y = np.asarray(pack["y_hat"], float)[:, j] * sd + mu
    y0 = np.asarray(pack[CF_KEY[clim]], float)[:, j] * sd + mu
    fq = pd.to_datetime(pd.Index(fc["fc_quarters"]))
    drv = exo.set_index(pd.to_datetime(exo["target_quarter"]))[clim].reindex(fq).to_numpy(float)
    eff = y - y0
    info = np.isfinite(drv) & (np.abs(drv) >= THRESH)
    if info.any():
        agree = float(np.mean(np.sign(eff[info]) == -np.sign(drv[info])))
        mean_ok = bool(np.sign(eff[info].mean()) == -np.sign(drv[info].mean()))
    else:
        agree, mean_ok = np.nan, None
    maxeff = float(np.nanmax(np.abs(eff))) if np.isfinite(eff).any() else np.nan
    rmse = gdp_rmse(prep, res, fc)
    status = ("diverged" if not (np.isfinite(rmse) and rmse <= MAX_RMSE and np.isfinite(maxeff)) else
              "no_informative_quarter" if not info.any() else
              "negligible" if maxeff < MIN_EFFECT else
              "pass" if (mean_ok and agree >= 0.5 and maxeff <= MAX_EFFECT) else
              "too_large" if (mean_ok and agree >= 0.5) else "wrong_sign")
    row = {"country": country, "climate": clim, "exo": "+".join(exo_vars), "P0": p0, "coeff": coeff,
           "status": status, "agree": agree, "mean_ok": mean_ok, "n_informative": int(info.sum()),
           "mean_driver_info": float(drv[info].mean()) if info.any() else np.nan,
           "mean_effect_info": float(eff[info].mean()) if info.any() else np.nan,
           "max_abs_effect": maxeff, "gdp_rmse_insample": rmse,
           "gdp_fc_mean": float(np.nanmean(y)), "fc_first": f"{fq[0]:%Y-%m}", "fc_last": f"{fq[-1]:%Y-%m}",
           "hist_last": f"{pd.Timestamp(fc['hist_last_quarter']):%Y-%m}"}
    eff_rows = [{"country": country, "exo": row["exo"], "P0": p0, "coeff": coeff, "quarter": f"{q:%Y-%m}",
                 "driver": d, "gdp": a, "gdp_no_climate": b, "effect": c}
                for q, d, a, b, c in zip(fq, drv, y, y0, eff)]
    return row, eff_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--countries", nargs="+", default=COUNTRIES)
    ap.add_argument("--method", choices=["em", "discount"], default="em")
    ap.add_argument("--lam", type=float, default=0.99, help="discount factor (method discount)")
    a = ap.parse_args()
    if a.method == "discount":
        return main_discount(a)
    bid.COUNTRY_SPECIFIC_WRITE_PANEL = False
    panels = {"new_panel": bid._load_panel("new_panel")}
    enso_map = enso_map_from_roni()
    out = ROOT / "analysis" / "diagnose" / "output" / "kf_grid" / f"{dt.date.today():%Y%m%d}"
    out.mkdir(parents=True, exist_ok=True)
    rows, effs, errors = [], [], []
    for c in a.countries:
        for clim in CLIMATE:
            for oil in (False, True):
                exo_vars = [clim] + (["OIL_YoY"] if oil else [])
                for p0, fixed in (("EM", False), ("init", True)):
                    try:
                        prep, res, exo, fc = fit(c, exo_vars, fixed, panels, enso_map)
                    except Exception as exc:                    # noqa: BLE001
                        errors.append({"country": c, "exo": "+".join(exo_vars), "P0": p0, "error": repr(exc)[:200]})
                        continue
                    for coeff in ("last", "avg4"):
                        r, e = evaluate(c, clim, exo_vars, p0, coeff, prep, res, exo, fc)
                        rows.append(r); effs += e
        print(f"{c}: {sum(r['country'] == c for r in rows)} specs", flush=True)
    grid = pd.DataFrame(rows)
    grid.to_csv(out / "grid.csv", index=False, float_format="%.4f")
    pd.DataFrame(effs).to_csv(out / "effects.csv", index=False, float_format="%.4f")
    best = []
    for c in a.countries:
        g = grid[(grid.country == c) & (grid.status == "pass")].sort_values("gdp_rmse_insample")
        b = g.iloc[0].to_dict() if len(g) else {"country": c, "status": "none_pass"}
        b["n_pass"] = int(len(g)); b["n_specs"] = int((grid.country == c).sum())
        b["approved_now"] = approved_label(c)
        best.append(b)
    best = pd.DataFrame(best)
    best.to_csv(out / "best.csv", index=False, float_format="%.4f")
    summary = {"created": dt.datetime.now().isoformat(timespec="seconds"), "out_dir": str(out),
               "rule": {"threshold": THRESH, "max_effect_pp": MAX_EFFECT, "min_effect_pp": MIN_EFFECT,
                        "max_rmse_pp": MAX_RMSE, "rmse_from": RMSE_FROM,
                        "covid_excluded": COVID, "em_iter": EM_ITER},
               "enso_map": {k: round(v, 3) for k, v in enso_map.items() if k >= "2026Q1"},
               "status_counts": grid.groupby(["country", "status"]).size().unstack(fill_value=0).to_dict("index"),
               "best": best[["country", "exo", "P0", "coeff", "agree", "mean_effect_info", "gdp_rmse_insample",
                             "n_pass", "approved_now"]].to_dict("records") if "exo" in best else [],
               "errors": errors}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    cols = ["country", "exo", "P0", "coeff", "agree", "mean_driver_info", "mean_effect_info", "max_abs_effect",
            "gdp_rmse_insample", "n_pass", "n_specs", "approved_now"]
    print(best[[c for c in cols if c in best]].to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    if errors:
        print(f"{len(errors)} fits failed (see summary.json)")
    print(f"wrote {out}")


CORR_FILE = Path("/Users/poppy/Desktop/TRP_Core_Model/inputs/climate/heat_moisture_correlation.csv")
CORR_MAX = 0.6
BAD = {"diverged", "wrong_sign", "too_large"}


def climate_specs(country, corr):
    """Climate parts of the discount grid (Dec 8 2026): every driver at lag 1 or lag 2 ('_L2'),
    plus Heat+Dry (both lag 1 or both lag 2) where |corr(Heat, Moisture)| < CORR_MAX."""
    specs = [(v,) for v in ("ENSO", "IOD", "Heat", "Dry")] + [(f"{v}_L2",) for v in ("ENSO", "IOD", "Heat", "Dry")]
    if abs(corr.get(country, 1.0)) < CORR_MAX:
        specs += [("Heat", "Dry"), ("Heat_L2", "Dry_L2")]
    return specs


def combined_status(statuses):
    if len(statuses) == 1:
        return statuses[0]
    bad = BAD & set(statuses)
    return sorted(bad)[0] if bad else ("pass" if "pass" in statuses else statuses[0])


def main_discount(a):
    """Discount grid (see module docstring). Dec 8 2026 version: lag 1 / lag 2 climate drivers,
    Heat+Dry joint specs, forecast timing fixed (every driver from tq-1, lag 2 from tq-2).
    Selection: OIL only with DM evidence; then among sign-pass specs the lowest pseudo real-time h1
    RMSE (lags compete equally, user Dec 8 2026); if none passes, the lowest h1 RMSE among specs
    whose drivers are not wrong_sign / too_large / diverged (flag)."""
    bid.COUNTRY_SPECIFIC_WRITE_PANEL = False
    corr = pd.read_csv(CORR_FILE).set_index("country")["corr_H_M_1990+"].to_dict()
    lag2 = [f"{v}_L2" for v in ("ENSO", "IOD", "Heat", "Dry")]
    panels = {"new_panel": gkf.add_lag2_columns(bid._load_panel("new_panel"), lag2)}
    enso_map = enso_map_from_roni()
    out = ROOT / "analysis" / "diagnose" / "output" / "kf_grid" / f"{dt.date.today():%Y%m%d}_discount_lag"
    out.mkdir(parents=True, exist_ok=True)
    rows, effs, errors, rt = [], [], [], {}
    for c in a.countries:
        for clim in climate_specs(c, corr):
            for oil in (False, True):
                exo_vars = list(clim) + (["OIL_YoY"] if oil else [])
                try:
                    prep, res, exo, fc = fit(c, exo_vars, False, panels, enso_map, "discount", a.lam)
                except Exception as exc:                        # noqa: BLE001
                    errors.append({"country": c, "exo": "+".join(exo_vars), "error": repr(exc)[:200]})
                    continue
                for coeff in ("last", "avg4"):
                    per = {}
                    for drv in clim:
                        r, e = evaluate(c, drv, exo_vars, "prior", coeff, prep, res, exo, fc)
                        per[drv] = r
                        effs += [dict(x, driver=drv) for x in e]
                    first = per[clim[0]]
                    row = {"country": c, "climate": "+".join(clim), "exo": "+".join(exo_vars), "coeff": coeff,
                           "status": combined_status([r["status"] for r in per.values()]),
                           "drivers": "; ".join(f"{d}:{r['status']}" for d, r in per.items()),
                           "mean_driver_info": "; ".join(f"{r['mean_driver_info']:.2f}" for r in per.values()),
                           "mean_effect_info": "; ".join(f"{r['mean_effect_info']:.2f}" for r in per.values()),
                           "max_abs_effect": max(r["max_abs_effect"] for r in per.values()),
                           "gdp_rmse_insample": first["gdp_rmse_insample"], "gdp_fc_mean": first["gdp_fc_mean"],
                           "fc_first": first["fc_first"], "fc_last": first["fc_last"]}
                    err = realtime_errors(prep, res, coeff, a.lam)
                    rt[(c, row["exo"], coeff)] = err
                    for h in range(1, HORIZON + 1):
                        row[f"rt_rmse_h{h}"] = float(np.sqrt(np.mean(err[h] ** 2))) if len(err[h]) else np.nan
                    row.update(rt_n_h1=int(len(err[1])), kappa=res["kappa"], lam=res["lambda"],
                               train_first=f"{pd.Timestamp(prep.quarters[0]):%Y-%m}")
                    rows.append(row)
        print(f"{c}: {sum(r['country'] == c for r in rows)} specs", flush=True)
    grid = pd.DataFrame(rows)
    grid.to_csv(out / "grid.csv", index=False, float_format="%.4f")
    pd.DataFrame(effs).to_csv(out / "effects.csv", index=False, float_format="%.4f")

    tests, chosen = [], []
    for c in a.countries:
        for clim in climate_specs(c, corr):
            key = "+".join(clim)
            for coeff in ("last", "avg4"):
                base, new = rt.get((c, key, coeff)), rt.get((c, f"{key}+OIL_YoY", coeff))
                if base is None:
                    continue
                if new is None:
                    chosen.append((c, key, coeff)); continue
                p1, n1, r1n, r1b = dm_test(new[1], base[1], 1)
                p4, n4, r4n, r4b = dm_test(new[HORIZON], base[HORIZON], HORIZON)
                use_oil = bool(np.isfinite(p1) and p1 < DM_ALPHA and r4n <= r4b)
                tests.append({"country": c, "climate": key, "coeff": coeff, "n_h1": n1,
                              "rmse_h1_clim": r1b, "rmse_h1_oil": r1n, "dm_p_h1": p1,
                              "rmse_h4_clim": r4b, "rmse_h4_oil": r4n, "dm_p_h4": p4, "use_oil": use_oil})
                chosen.append((c, f"{key}+OIL_YoY" if use_oil else key, coeff))
    tests = pd.DataFrame(tests)
    tests.to_csv(out / "oil_tests.csv", index=False, float_format="%.4f")
    keep = pd.MultiIndex.from_tuples(chosen, names=["country", "exo", "coeff"])
    cand = grid.set_index(["country", "exo", "coeff"]).loc[lambda d: d.index.isin(keep)].reset_index()
    best = []
    for c in a.countries:
        g = cand[cand.country == c]
        ok = g[g.status == "pass"].sort_values("rt_rmse_h1")
        if len(ok):
            b = ok.iloc[0].to_dict(); b["flag"] = ""
        else:
            fb = g[~g.drivers.str.contains("|".join(BAD))].sort_values("rt_rmse_h1")
            b = fb.iloc[0].to_dict() if len(fb) else {"country": c}
            b["flag"] = "no spec passes the sign check" + ("" if len(fb) else "; none usable")
        b["n_pass"] = int(len(ok)); b["n_candidates"] = int(len(g))
        b["runner_up"] = (f"{ok.iloc[1]['exo']} {ok.iloc[1]['coeff']} h1 {ok.iloc[1]['rt_rmse_h1']:.2f}"
                          if len(ok) > 1 else "")
        b["approved_now"] = approved_label(c)
        best.append(b)
    best = pd.DataFrame(best)
    best.to_csv(out / "best.csv", index=False, float_format="%.4f")
    summary = {"created": dt.datetime.now().isoformat(timespec="seconds"), "out_dir": str(out),
               "method": "discount", "lambda": a.lam,
               "rule": {"threshold": THRESH, "max_effect_pp": MAX_EFFECT, "min_effect_pp": MIN_EFFECT,
                        "rt_from": RT_FROM, "covid_targets_excluded": COVID, "dm_alpha": DM_ALPHA,
                        "lags": "each climate driver lag 1 or lag 2 (_L2); Heat+Dry if |corr| < 0.6",
                        "timing": "forecast driver for target tq from tq-1 (lag 2: tq-2), fixed Dec 8 2026",
                        "selection": "OIL only with DM evidence; sign pass, then lowest pseudo real-time h1 "
                                     "GDP RMSE; none pass -> lowest h1 among non-wrong-sign (flag)"},
               "oil_adopted": tests[tests.use_oil][["country", "climate", "coeff", "dm_p_h1"]].to_dict("records")
               if len(tests) else [],
               "status_counts": grid.groupby(["country", "status"]).size().unstack(fill_value=0).to_dict("index"),
               "best": best.to_dict("records"), "errors": errors}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(f"OIL adopted in {int(tests.use_oil.sum()) if len(tests) else 0} of {len(tests)} tests")
    cols = ["country", "exo", "coeff", "drivers", "mean_driver_info", "mean_effect_info", "rt_rmse_h1",
            "rt_rmse_h4", "fc_last", "n_pass", "flag", "runner_up"]
    print(best[[c for c in cols if c in best]].to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    if errors:
        print(f"{len(errors)} fits failed (see summary.json)")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
