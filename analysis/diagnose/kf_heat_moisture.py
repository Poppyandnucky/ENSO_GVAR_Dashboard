"""Heat / Moisture (signed, untruncated) vs the panel's HeatDry / HeatDryF in the discount KF. Diagnostic.

Series: TRP_Core_Model/inputs/climate/heat_moisture_quarterly.csv (scripts/build_heat_moisture.py:
  crop-weighted ERA5 + NMME T and P anomalies, same crop-season aggregation as HeatDry, 2q mean).
  The model gets Heat and Dry = -Moisture, so for every driver "positive = adverse" and the
  sign rule of kf_grid_search ("adverse shock -> GDP down") applies unchanged.
Specs per country (discount KF, lambda --lam, no OIL, coeff last / avg4):
  HeatDry, HeatDryF          panel series (baseline, refitted here for common real-time targets)
  Heat, Dry                  new series alone
  Heat+Dry                   both, only where |corr(Heat, Moisture)| < CORR_MAX on ERA5 1990+
                             (inputs/climate/heat_moisture_correlation.csv); pass = no driver has
                             wrong_sign / too_large and at least one driver passes.
How the dashboard code is reused without touching the panel: a temporary panel copy (scratch
  dir) with HeatDry := Heat, IOD := Heat, HeatDryF := Dry is used for the new specs (Heat alone =
  "HeatDry" slot, Dry alone = "HeatDryF" slot, Heat+Dry = "IOD"+"HeatDryF" so the dashboard's two
  counterfactuals y_hat_iod0 / y_hat_heat0 give each driver's own GDP effect). The original panel
  is used for the baseline specs. Nothing is written to the panels or the pickles.
DM tests (one-sided, squared loss, pseudo real-time, common targets): Heat vs HeatDry,
  Dry vs HeatDryF, Heat+Dry vs the better of HeatDry/HeatDryF (by h1 RMSE), same coeff.
Dec 8 2026: the live panel no longer has HeatDry / HeatDryF, so the baseline specs read the
  pre-change panel backup (ORIG_PANEL below); rerunning reproduces the Dec 7 comparison.
Usage (from TRP_Dashboard):  python3 analysis/diagnose/kf_heat_moisture.py [--countries BRA ...]
Output: analysis/diagnose/output/kf_grid/<date>_heat_moisture/{grid.csv, dm_tests.csv, effects.csv}
"""
from __future__ import annotations

import argparse, datetime as dt, json, sys, tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kf_grid_search as kg  # noqa: E402

bid, gkf, ROOT = kg.bid, kg.gkf, kg.ROOT
CORE = Path("/Users/poppy/Desktop/TRP_Core_Model/inputs/climate")
CORR_MAX = 0.6
ORIG_PANEL = Path("/Users/poppy/Desktop/TRP_archive_20261213/files/TRP_Dashboard/analysis") / "gvar_panel_streamlit (8 + EGY + PER).before_heat_moisture_20261208_154337.csv"
# label -> (panel: "orig"/"new", exo_vars in dashboard slots, {driver name: slot used for its effect})
SPECS = {
    "HeatDry": ("orig", ["HeatDry"], {"HeatDry": "HeatDry"}),
    "HeatDryF": ("orig", ["HeatDryF"], {"HeatDryF": "HeatDryF"}),
    "Heat": ("new", ["HeatDry"], {"Heat": "HeatDry"}),
    "Dry": ("new", ["HeatDryF"], {"Dry": "HeatDryF"}),
    "Heat+Dry": ("new", ["IOD", "HeatDryF"], {"Heat": "IOD", "Dry": "HeatDryF"}),
}
DM_PAIRS = [("Heat", "HeatDry"), ("Dry", "HeatDryF"), ("Heat+Dry", "best_old")]


def new_panel(orig: pd.DataFrame) -> pd.DataFrame:
    hm = pd.read_csv(CORE / "heat_moisture_quarterly.csv")
    hm["quarter"] = pd.PeriodIndex(hm["quarter"], freq="Q").to_timestamp()
    hm = hm.set_index(["country", "quarter"])
    p = orig.copy()
    key = pd.MultiIndex.from_arrays([p["country"], pd.to_datetime(p["quarter"])])
    heat = hm["Heat"].reindex(key).to_numpy()
    dry = -hm["Moisture"].reindex(key).to_numpy()
    p["HeatDry"], p["IOD"], p["HeatDryF"] = heat, heat, dry
    return p


def run_spec(c, label, panels, paths, enso_map, lam):
    which, exo_vars, drivers = SPECS[label]
    gkf.gp.PATH = paths[which]
    prep, res, exo, fc = kg.fit(c, exo_vars, False, {"new_panel": panels[which]}, enso_map, "discount", lam)
    rows, effs, rt = [], [], {}
    for coeff in ("last", "avg4"):
        per = {}
        for name, slot in drivers.items():
            r, e = kg.evaluate(c, slot, exo_vars, "prior", coeff, prep, res, exo, fc)
            per[name] = r
            effs += [dict(x, spec=label, driver=name) for x in e]
        st = [r["status"] for r in per.values()]
        if len(st) == 1:
            status = st[0]
        else:
            bad = {"diverged", "wrong_sign", "too_large"} & set(st)
            status = sorted(bad)[0] if bad else ("pass" if "pass" in st else st[0])
        err = kg.realtime_errors(prep, res, coeff, lam)
        rt[coeff] = err
        first = next(iter(per.values()))
        row = {"country": c, "spec": label, "coeff": coeff, "status": status,
               "gdp_rmse_insample": first["gdp_rmse_insample"], "gdp_fc_mean": first["gdp_fc_mean"],
               "kappa": res["kappa"], "rt_n_h1": int(len(err[1]))}
        for name, r in per.items():
            row.update({f"{name}_status": r["status"], f"{name}_mean_driver": r["mean_driver_info"],
                        f"{name}_mean_effect": r["mean_effect_info"], f"{name}_agree": r["agree"],
                        f"{name}_max_abs_effect": r["max_abs_effect"]})
        for h in range(1, kg.HORIZON + 1):
            row[f"rt_rmse_h{h}"] = float(np.sqrt(np.mean(err[h] ** 2))) if len(err[h]) else np.nan
        rows.append(row)
    return rows, effs, rt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--countries", nargs="+", default=kg.COUNTRIES)
    ap.add_argument("--lam", type=float, default=0.99)
    a = ap.parse_args()
    bid.COUNTRY_SPECIFIC_WRITE_PANEL = False
    orig = pd.read_csv(ORIG_PANEL, parse_dates=["quarter"])
    orig["quarter"] = pd.to_datetime(orig["quarter"]).dt.to_period("Q").dt.to_timestamp()
    corr = pd.read_csv(CORE / "heat_moisture_correlation.csv").set_index("country")["corr_H_M_1990+"]
    tmp = Path(tempfile.mkdtemp(prefix="heat_moisture_panel_"))
    panels = {"orig": orig, "new": new_panel(orig)}
    live = gkf.gp.PATH
    paths = {"orig": ORIG_PANEL, "new": tmp / "panel_heat_moisture.csv"}
    panels["new"].assign(quarter=panels["new"]["quarter"].dt.strftime("%Y-%m-%d")).to_csv(paths["new"], index=False)
    enso_map = kg.enso_map_from_roni()
    out = ROOT / "analysis" / "diagnose" / "output" / "kf_grid" / f"{dt.date.today():%Y%m%d}_heat_moisture"
    out.mkdir(parents=True, exist_ok=True)
    rows, effs, errors, rt = [], [], [], {}
    try:
        for c in a.countries:
            for label in SPECS:
                if label == "Heat+Dry" and not abs(corr.get(c, 1.0)) < CORR_MAX:
                    continue
                try:
                    r, e, err = run_spec(c, label, panels, paths, enso_map, a.lam)
                except Exception as exc:                         # noqa: BLE001
                    errors.append({"country": c, "spec": label, "error": repr(exc)[:200]})
                    continue
                rows += r; effs += e
                for coeff, v in err.items():
                    rt[(c, label, coeff)] = v
            print(f"{c}: done", flush=True)
    finally:
        gkf.gp.PATH = live
    grid = pd.DataFrame(rows)
    grid["corr_H_M"] = grid.country.map(corr)
    grid.to_csv(out / "grid.csv", index=False, float_format="%.4f")
    pd.DataFrame(effs).to_csv(out / "effects.csv", index=False, float_format="%.4f")

    tests = []
    g = grid.set_index(["country", "spec", "coeff"])
    for c in a.countries:
        for coeff in ("last", "avg4"):
            old = [s for s in ("HeatDry", "HeatDryF") if (c, s, coeff) in g.index]
            best_old = min(old, key=lambda s: g.loc[(c, s, coeff), "rt_rmse_h1"]) if old else None
            for new, base in DM_PAIRS:
                base = best_old if base == "best_old" else base
                if base is None or (c, new, coeff) not in rt or (c, base, coeff) not in rt:
                    continue
                en, eb = rt[(c, new, coeff)], rt[(c, base, coeff)]
                p1, n1, r1n, r1b = kg.dm_test(en[1], eb[1], 1)
                p4, n4, r4n, r4b = kg.dm_test(en[kg.HORIZON], eb[kg.HORIZON], kg.HORIZON)
                tests.append({"country": c, "coeff": coeff, "new": new, "base": base, "n_h1": n1,
                              "rmse_h1_new": r1n, "rmse_h1_base": r1b, "dm_p_h1": p1,
                              "rmse_h4_new": r4n, "rmse_h4_base": r4b, "dm_p_h4": p4,
                              "status_new": g.loc[(c, new, coeff), "status"],
                              "status_base": g.loc[(c, base, coeff), "status"],
                              "better_h1_p10": bool(np.isfinite(p1) and p1 < kg.DM_ALPHA and r4n <= r4b)})
    tests = pd.DataFrame(tests)
    tests.to_csv(out / "dm_tests.csv", index=False, float_format="%.4f")
    (out / "summary.json").write_text(json.dumps({
        "created": dt.datetime.now().isoformat(timespec="seconds"), "lambda": a.lam, "corr_max": CORR_MAX,
        "status_counts": grid.groupby(["spec", "status"]).size().unstack(fill_value=0).to_dict("index"),
        "n_better": tests.groupby("new").better_h1_p10.sum().to_dict() if len(tests) else {},
        "errors": errors}, indent=1, default=str))
    show = grid[["country", "spec", "coeff", "status", "rt_rmse_h1", "rt_rmse_h4", "gdp_fc_mean"]]
    print(show.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    if len(tests):
        print(tests[["country", "coeff", "new", "base", "rmse_h1_new", "rmse_h1_base", "dm_p_h1",
                     "rmse_h4_new", "rmse_h4_base", "better_h1_p10"]].to_string(
            index=False, float_format=lambda x: f"{x:.3f}"))
    if errors:
        print(errors)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
