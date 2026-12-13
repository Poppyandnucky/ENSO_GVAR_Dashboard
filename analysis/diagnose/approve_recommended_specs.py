"""Write the recommended KF specs (recommendation table) into the dashboard country pickles.

User decision Dec 8 2026: the "approved" forecast in Dash_Input/country_forecasts/<ISO>.pkl is
replaced by the spec in analysis/diagnose/output/kf_grid/20261208_discount_lag/recommendation.csv.
Estimation = the grid's: discount-factor KF (TRP_Core_Model discount.run_discount, Minnesota prior,
lambda 0.99, kappa by predictive likelihood), dashboard data prep (new panel with Heat / Dry) and
dashboard forecast code (ragged edge, RONI-based ENSO path, counterfactuals; timing fixed Dec 8 2026:
target quarter q takes each driver from q-1, '_L2' drivers from q-2). So every number in the
pickle is the one the grid reported for that spec.

Only forecasts["approved"] changes; the mean/min/max entries and all other keys stay. Before writing,
each pickle is copied to Dash_Input/country_forecasts/backup_before_recommended_<time>/ (the existing
backup/ folder, which run_approved_core_country_forecasts reads its specs from, is not touched).
Checks: the sign status of the refit spec must equal the grid's status, otherwise STOP (nothing
written for that country).

Note: gvar_kf_forecast.run_approved_core_country_forecasts refits approved specs with EM; it skips
specs marked estimator="discount" (rerun this script instead).
Usage (from TRP_Dashboard):  python3 analysis/diagnose/approve_recommended_specs.py [--countries CHL ...] [--dry-run]
"""
from __future__ import annotations

import argparse, datetime as dt, pickle, shutil, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kf_grid_search as kg  # noqa: E402

bid, gkf, ROOT = kg.bid, kg.gkf, kg.ROOT
GRID_DIR = ROOT / "analysis" / "diagnose" / "output" / "kf_grid" / "20261208_discount_lag"
REC = GRID_DIR / "recommendation.csv"
PKL_DIR = ROOT / "Dash_Input" / "country_forecasts"
LAMBDA = 0.99
# Dec 8 2026 (second round): specs come from the lag grid's recommendation.csv (timing fixed,
# lag 1 / lag 2 drivers, "_L2" = lag 2). Dec 8 first round used 20261207_discount/recommendation.csv.


def load_specs():
    rec = pd.read_csv(REC).set_index("country")
    specs = {c: (str(r["recommended"]).split("+"), str(r["coeff"])) for c, r in rec.iterrows()}
    return rec, specs


def grid_status(c, exo_vars, coeff):
    """Sign status per climate driver as the lag grid reported it."""
    d = pd.read_csv(GRID_DIR / "grid.csv")
    r = d[(d.country == c) & (d.exo == "+".join(exo_vars)) & (d.coeff == coeff)].iloc[0]
    return dict(x.split(":") for x in str(r["drivers"]).split("; "))


def sign_status(c, exo_vars, coeff, prep, res, exo, fc):
    out = []
    for v in exo_vars:
        if v == "OIL_YoY":
            continue
        r, _ = kg.evaluate(c, v, exo_vars, "prior", coeff, prep, res, exo, fc)
        out.append((v, r["status"], r["mean_effect_info"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--countries", nargs="+", default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    rec, SPECS = load_specs()
    a.countries = a.countries or list(SPECS)
    bid.COUNTRY_SPECIFIC_WRITE_PANEL = False
    lag2 = sorted({v for exo, _ in SPECS.values() for v in exo if v.endswith(gkf.LAG2_SUFFIX)})
    panels = {"new_panel": gkf.add_lag2_columns(bid._load_panel("new_panel"), lag2)}
    enso_map = kg.enso_map_from_roni()
    bak = PKL_DIR / f"backup_before_recommended_{dt.datetime.now():%Y%m%d_%H%M%S}"
    rows = []
    for c in a.countries:
        exo_vars, coeff = SPECS[c]
        prep, res, exo, fc = kg.fit(c, exo_vars, False, panels, enso_map, "discount", LAMBDA)
        st = sign_status(c, exo_vars, coeff, prep, res, exo, fc)
        expected = grid_status(c, exo_vars, coeff)
        if {v: s for v, s, _ in st} != expected:
            raise SystemExit(f"STOP: {c} sign status {st} differs from the grid {expected}; nothing written for {c}")
        fc = gkf._apply_forecast_coeff_method(fc, coeff)
        gdp = list(fc["ENDO_use"]).index("GDP_YoY")
        y = np.asarray(fc["y_hat"], float)[:, gdp] * float(np.asarray(fc["y_sd"])[gdp]) + float(np.asarray(fc["y_mu"])[gdp])
        key = gkf.climate_variant_key(exo_vars)
        fc["scenario_name"] = "approved"
        fc["enso_scenario"] = "approved" if "ENSO" in exo_vars else None
        fc["climate_variant"] = key
        fc["approved_country_spec"] = True
        fc["approved_settings"] = {
            "country": c, "exo_vars": list(exo_vars), "coeff_method": coeff,
            "estimator": "discount", "lambda": LAMBDA, "kappa": float(res["kappa"]),
            "max_em_iter": None, "update_P0": False,
            "counterfactual": "same fitted model, selected climate driver set to raw 0",
            "source": str(REC), "approved_on": f"{dt.date.today():%Y-%m-%d}",
            "recommendation": {k: (v if isinstance(v, str) else float(v)) for k, v in rec.loc[c].items()
                               if pd.notna(v)},
        }
        fc["setting"] = (f"{key} | lag{bid.LAGS} | KF discount lambda={LAMBDA} kappa={res['kappa']:.2f} | "
                         f"coeff={coeff}")
        rows.append({"country": c, "spec": key, "coeff": coeff, "kappa": res["kappa"],
                     "sign": "; ".join(f"{v}:{s} ({e:+.2f}pp)" if np.isfinite(e) else f"{v}:{s}" for v, s, e in st),
                     "gdp_fc": " ".join(f"{v:.1f}" for v in y),
                     "fc_quarters": f"{pd.Timestamp(fc['fc_quarters'][0]):%Y-%m}..{pd.Timestamp(fc['fc_quarters'][-1]):%Y-%m}"})
        if a.dry_run:
            continue
        path = PKL_DIR / f"{c}.pkl"
        bundle = pickle.load(path.open("rb")) if path.exists() else {
            "format": "core_country_forecast_v1", "country": c, "source_pickle": None,
            "source_format": None, "forecasts": {}}
        if path.exists():
            bak.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, bak / path.name)
        forecasts = dict(bundle.get("forecasts") or {})
        forecasts["approved"] = fc
        bundle.update(format="core_country_forecast_v1", country=c, forecasts=forecasts,
                      source_active_scenario="approved")
        with path.open("wb") as f:
            pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    if not a.dry_run:
        print(f"wrote {len(rows)} pickles in {PKL_DIR}; previous versions in {bak}")


if __name__ == "__main__":
    main()
