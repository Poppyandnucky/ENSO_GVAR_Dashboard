"""Export portable TVP-VARX inputs for the standalone TRP Core Model project.

This is intentionally the only integration file required inside TRP_Dashboard.
It reads the production panel and approved country forecast specifications, then
writes model-ready NPZ arrays with JSON metadata.  The destination project does
not need to import the dashboard or repeat panel preprocessing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DEFAULT_PANEL = ROOT / "analysis" / "gvar_panel_streamlit (8 + EGY + PER).csv"
DEFAULT_SPEC_DIR = ROOT / "Dash_Input" / "country_forecasts" / "backup"
ENDO_NAMES = ["GDP_YoY", "CPI_YoY", "FX_YoY", "EX_YoY"]
CLIMATE_DRIVERS = ("ENSO", "IOD", "Heat", "Dry", "HeatDry", "HeatDryF")   # last two: legacy pickles
FORMAT_VERSION = "trp-core-inputs-v1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (pd.Timestamp, datetime)):
        return pd.Timestamp(value).isoformat()
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _load_approved_forecast(path: Path) -> dict[str, Any]:
    with path.open("rb") as stream:
        bundle = pickle.load(stream)
    approved = (bundle.get("forecasts") or {}).get("approved")
    if not isinstance(approved, dict):
        raise ValueError(f"Missing approved forecast in {path}")
    settings = approved.get("approved_settings")
    if not isinstance(settings, dict):
        raise ValueError(f"Missing approved settings in {path}")
    return approved


def _standardize(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = np.nanmean(values, axis=0)
    scale = np.nanstd(values, axis=0) + 1e-8
    return (values - mean) / scale, mean, scale


def _date_strings(values: Any) -> np.ndarray:
    dates = pd.to_datetime(values, errors="raise")
    return np.asarray([pd.Timestamp(value).date().isoformat() for value in dates], dtype="U10")


def _future_arrays(
    approved: dict[str, Any],
    exo_names: list[str],
    z_mean: np.ndarray,
    z_scale: np.ndarray,
) -> dict[str, Any]:
    future = approved.get("exo_forecast")
    if not isinstance(future, pd.DataFrame) or future.empty:
        raise ValueError("Approved forecast has no exogenous forecast table")
    missing = [name for name in exo_names if name not in future.columns]
    if missing:
        raise ValueError(f"Future exogenous table is missing {missing}")

    z_raw = future[exo_names].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    if not np.isfinite(z_raw).all():
        raise ValueError("Future exogenous table contains non-finite values")
    z = (z_raw - z_mean) / z_scale

    counterfactual_driver = next((name for name in CLIMATE_DRIVERS if name in exo_names), None)
    z_raw_zero = z_raw.copy()
    z_zero = z.copy()
    counterfactual_index = -1
    if counterfactual_driver is not None:
        counterfactual_index = exo_names.index(counterfactual_driver)
        z_raw_zero[:, counterfactual_index] = 0.0
        z_zero[:, counterfactual_index] = (0.0 - z_mean[counterfactual_index]) / z_scale[counterfactual_index]

    source_columns = []
    source_values = []
    for name in exo_names:
        column = f"{name}_source"
        if column in future.columns:
            source_columns.append(column)
            source_values.append(future[column].astype(str).to_numpy(dtype="U32"))

    return {
        "future_z_raw": z_raw,
        "future_z": z,
        "future_z_raw_zero_driver": z_raw_zero,
        "future_z_zero_driver": z_zero,
        "future_quarters": _date_strings(future["target_quarter"]),
        "future_exo_quarters": _date_strings(future.get("exo_quarter", future["target_quarter"])),
        "future_source_columns": np.asarray(source_columns, dtype="U32"),
        "future_source_values": (
            np.column_stack(source_values).astype("U32")
            if source_values
            else np.empty((len(future), 0), dtype="U1")
        ),
        "counterfactual_driver": counterfactual_driver,
        "counterfactual_driver_index": counterfactual_index,
    }


def export_country(
    panel: pd.DataFrame,
    spec_path: Path,
    output_dir: Path,
    panel_path: Path,
) -> dict[str, Any]:
    country = spec_path.stem
    approved = _load_approved_forecast(spec_path)
    settings = dict(approved["approved_settings"])
    exo_names = list(settings.get("exo_vars") or approved.get("EXO_use") or [])
    if not exo_names:
        raise ValueError(f"No approved exogenous variables for {country}")

    required = ENDO_NAMES + exo_names
    missing = [name for name in required if name not in panel.columns]
    if missing:
        raise ValueError(f"Panel is missing {missing} for {country}")

    country_rows = panel.loc[panel["country"].eq(country)].sort_values("quarter").copy()
    finite_mask = np.isfinite(country_rows[required].to_numpy(float)).all(axis=1)
    retained = country_rows.loc[finite_mask].reset_index(drop=True)
    if len(retained) < 7:
        raise ValueError(f"Insufficient complete observations for {country}: {len(retained)}")

    y_raw = retained[ENDO_NAMES].to_numpy(float)
    z_raw = retained[exo_names].to_numpy(float)
    y, y_mean, y_scale = _standardize(y_raw)
    z, z_mean, z_scale = _standardize(z_raw)
    future = _future_arrays(approved, exo_names, z_mean, z_scale)

    arrays = {
        "y": y,
        "z": z,
        "y_raw": y_raw,
        "z_raw": z_raw,
        "quarters": _date_strings(retained["quarter"]),
        "y_mean": y_mean,
        "y_scale": y_scale,
        "z_mean": z_mean,
        "z_scale": z_scale,
        "future_z_raw": future["future_z_raw"],
        "future_z": future["future_z"],
        "future_z_raw_zero_driver": future["future_z_raw_zero_driver"],
        "future_z_zero_driver": future["future_z_zero_driver"],
        "future_quarters": future["future_quarters"],
        "future_exo_quarters": future["future_exo_quarters"],
        "future_source_columns": future["future_source_columns"],
        "future_source_values": future["future_source_values"],
    }

    country_dir = output_dir / "countries"
    country_dir.mkdir(parents=True, exist_ok=True)
    npz_path = country_dir / f"{country}.npz"
    json_path = country_dir / f"{country}.json"
    np.savez_compressed(npz_path, **arrays)

    metadata = {
        "format": FORMAT_VERSION,
        "country": country,
        "endogenous_names": ENDO_NAMES,
        "exogenous_names": exo_names,
        "counterfactual_driver": future["counterfactual_driver"],
        "counterfactual_driver_index": future["counterfactual_driver_index"],
        "training_observations": len(retained),
        "source_country_rows": len(country_rows),
        "dropped_incomplete_rows": int(len(country_rows) - len(retained)),
        "forecast_observations": int(len(future["future_quarters"])),
        "model_defaults": {
            "lags": 1,
            "state_transition": "random_walk",
            "observation_regressor": "[Y[t-1], ..., Y[t-lags], Z[t-1]]",
            "rolling_initialization_window": 40,
            "rolling_initialization_ridge": 1e-6,
            "max_em_iterations": int(settings.get("max_em_iter", 10)),
            "update_initial_covariance": bool(settings.get("update_P0", True)),
            "filter_covariance_mode": "fixed_after_em",
        },
        "forecast_contract": {
            "future_z_alignment": "one row per forecast target quarter",
            "counterfactual": "same future path with the selected climate driver set to raw zero",
            "production_coefficient_method": settings.get("coeff_method", "last"),
            "production_coefficient_method_is_provenance_only": True,
        },
        "scaling": {
            "method": "columnwise population mean and standard deviation",
            "ddof": 0,
            "epsilon_added_to_scale": 1e-8,
            "formula": "standardized = (raw - mean) / scale",
        },
        "source": {
            "panel": str(panel_path),
            "panel_sha256": _sha256(panel_path),
            "approved_spec_pickle": str(spec_path),
            "approved_spec_pickle_sha256": _sha256(spec_path),
            "approved_setting": approved.get("setting"),
        },
        "arrays": {name: {"shape": list(value.shape), "dtype": str(value.dtype)} for name, value in arrays.items()},
    }
    json_path.write_text(json.dumps(_jsonable(metadata), indent=2) + "\n", encoding="utf-8")

    return {
        "country": country,
        "npz": str(npz_path.relative_to(output_dir)),
        "metadata": str(json_path.relative_to(output_dir)),
        "npz_sha256": _sha256(npz_path),
        "metadata_sha256": _sha256(json_path),
        "training_observations": len(retained),
        "forecast_observations": int(len(future["future_quarters"])),
        "endogenous_names": ENDO_NAMES,
        "exogenous_names": exo_names,
        "counterfactual_driver": future["counterfactual_driver"],
    }


def export_all(panel_path: Path, spec_dir: Path, output_dir: Path) -> Path:
    panel = pd.read_csv(panel_path)
    panel["quarter"] = pd.to_datetime(panel["quarter"], errors="coerce")
    panel = panel.dropna(subset=["country", "quarter"]).sort_values(["country", "quarter"])

    spec_paths = sorted(spec_dir.glob("*.pkl"))
    if not spec_paths:
        raise FileNotFoundError(f"No approved country specifications found in {spec_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    countries = [export_country(panel, path, output_dir, panel_path) for path in spec_paths]

    manifest = {
        "format": FORMAT_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "description": "Model-ready production TVP-VARX arrays; no dashboard dependency or preprocessing required.",
        "country_count": len(countries),
        "countries": countries,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(_jsonable(manifest), indent=2) + "\n", encoding="utf-8")
    return manifest_path


# ---------------------------------------------------------------------------
# Climate experiments: each country model with exactly ONE climate series as its
# exogenous variable (no oil or other exogenous variables).
# Dec 8 2026: the panel has Heat and Dry columns (signed, untruncated; TRP_Core_Model
# scripts/build_heat_moisture.py) in place of the truncated HeatDry / HeatDryF.
# HeatDryYoY (the original combined HeatDry index) was removed the same day.
CLIMATE_EXPERIMENTS = {
    "ENSO": "ENSO",
    "IOD": "IOD",
    "Heat": "Heat",
    "Dry": "Dry",
}


def export_experiment_country(
    panel: pd.DataFrame,
    spec_path: Path,
    experiment: str,
    output_dir: Path,
    panel_path: Path,
) -> dict[str, Any]:
    """History and future both come from the panel (latest data); only the
    estimation settings (EM iterations, P0 update, coefficient method) come from the spec."""
    country = spec_path.stem
    approved = _load_approved_forecast(spec_path)
    settings = dict(approved["approved_settings"])
    climate_column = CLIMATE_EXPERIMENTS[experiment]
    panel_columns = [climate_column]
    exo_names = [experiment]
    required = ENDO_NAMES + panel_columns
    missing = [name for name in required if name not in panel.columns]
    if missing:
        raise ValueError(f"Panel is missing {missing} for {country}")

    rows = panel.loc[panel["country"].eq(country)].sort_values("quarter").reset_index(drop=True)
    complete = np.isfinite(rows[required].to_numpy(float)).all(axis=1)
    retained = rows.loc[complete].reset_index(drop=True)
    if len(retained) < 7:
        raise ValueError(f"Insufficient complete observations for {country}/{experiment}: {len(retained)}")
    last_train = retained["quarter"].max()

    later = rows.loc[rows["quarter"] > last_train]
    exo_ok = np.isfinite(later[panel_columns].to_numpy(float)).all(axis=1)
    # forecast runs from the next quarter while the climate value is available
    stop = int(np.argmin(exo_ok)) if not exo_ok.all() else len(later)
    future_rows = later.iloc[:stop]
    if future_rows.empty:
        raise ValueError(f"No future climate values for {country}/{experiment}")

    y_raw = retained[ENDO_NAMES].to_numpy(float)
    z_raw = retained[panel_columns].to_numpy(float)
    y, y_mean, y_scale = _standardize(y_raw)
    z, z_mean, z_scale = _standardize(z_raw)
    fz_raw = future_rows[panel_columns].to_numpy(float)
    fz = (fz_raw - z_mean) / z_scale
    fz_raw_zero = np.zeros_like(fz_raw)
    fz_zero = (fz_raw_zero - z_mean) / z_scale
    quarters_future = _date_strings(future_rows["quarter"])
    arrays = {
        "y": y, "z": z, "y_raw": y_raw, "z_raw": z_raw,
        "quarters": _date_strings(retained["quarter"]),
        "y_mean": y_mean, "y_scale": y_scale, "z_mean": z_mean, "z_scale": z_scale,
        "future_z_raw": fz_raw, "future_z": fz,
        "future_z_raw_zero_driver": fz_raw_zero, "future_z_zero_driver": fz_zero,
        "future_quarters": quarters_future,
        "future_exo_quarters": quarters_future,
        "future_source_columns": np.asarray([f"{experiment}_source"], dtype="U32"),
        "future_source_values": np.full((len(future_rows), 1), "panel", dtype="U32"),
    }
    country_dir = output_dir / "countries"
    country_dir.mkdir(parents=True, exist_ok=True)
    npz_path = country_dir / f"{country}.npz"
    json_path = country_dir / f"{country}.json"
    np.savez_compressed(npz_path, **arrays)
    n_upto = int((rows["quarter"] <= last_train).sum())
    metadata = {
        "format": FORMAT_VERSION,
        "country": country,
        "experiment": experiment,
        "endogenous_names": ENDO_NAMES,
        "exogenous_names": exo_names,
        "panel_columns": panel_columns,
        "counterfactual_driver": experiment,
        "counterfactual_driver_index": 0,
        "training_observations": len(retained),
        "training_last_quarter": pd.Timestamp(last_train).date().isoformat(),
        "source_country_rows": n_upto,
        "dropped_incomplete_rows": n_upto - len(retained),
        "forecast_observations": int(len(future_rows)),
        "model_defaults": {
            "lags": 1,
            "state_transition": "random_walk",
            "observation_regressor": "[Y[t-1], ..., Y[t-lags], Z[t-1]]",
            "rolling_initialization_window": 40,
            "rolling_initialization_ridge": 1e-6,
            "max_em_iterations": int(settings.get("max_em_iter", 10)),
            "update_initial_covariance": bool(settings.get("update_P0", True)),
            "filter_covariance_mode": "fixed_after_em",
        },
        "forecast_contract": {
            "future_z_alignment": "one row per forecast target quarter; values from the panel",
            "counterfactual": f"same future path with {experiment} set to raw zero",
            "production_coefficient_method": settings.get("coeff_method", "last"),
            "production_coefficient_method_is_provenance_only": True,
        },
        "scaling": {
            "method": "columnwise population mean and standard deviation",
            "ddof": 0,
            "epsilon_added_to_scale": 1e-8,
            "formula": "standardized = (raw - mean) / scale",
        },
        "source": {
            "panel": str(panel_path),
            "panel_sha256": _sha256(panel_path),
            "settings_from_spec_pickle": str(spec_path),
        },
        "arrays": {name: {"shape": list(value.shape), "dtype": str(value.dtype)} for name, value in arrays.items()},
    }
    json_path.write_text(json.dumps(_jsonable(metadata), indent=2) + "\n", encoding="utf-8")
    return {
        "country": country,
        "npz": str(npz_path.relative_to(output_dir)),
        "metadata": str(json_path.relative_to(output_dir)),
        "npz_sha256": _sha256(npz_path),
        "metadata_sha256": _sha256(json_path),
        "training_observations": len(retained),
        "training_last_quarter": pd.Timestamp(last_train).date().isoformat(),
        "forecast_observations": int(len(future_rows)),
        "forecast_last_quarter": str(quarters_future[-1]),
        "endogenous_names": ENDO_NAMES,
        "exogenous_names": exo_names,
        "panel_columns": panel_columns,
        "counterfactual_driver": experiment,
    }


def export_experiments(panel_path: Path, spec_dir: Path, output_dir: Path) -> list[Path]:
    panel = pd.read_csv(panel_path)
    panel["quarter"] = pd.to_datetime(panel["quarter"], errors="coerce")
    panel = panel.dropna(subset=["country", "quarter"]).sort_values(["country", "quarter"])
    spec_paths = sorted(spec_dir.glob("*.pkl"))
    if not spec_paths:
        raise FileNotFoundError(f"No approved country specifications found in {spec_dir}")
    written = []
    for experiment in CLIMATE_EXPERIMENTS:
        exp_dir = output_dir / "experiments" / experiment
        exp_dir.mkdir(parents=True, exist_ok=True)
        countries = [export_experiment_country(panel, p, experiment, exp_dir, panel_path) for p in spec_paths]
        manifest = {
            "format": FORMAT_VERSION,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "description": f"Climate experiment '{experiment}' (panel column "
                           f"{CLIMATE_EXPERIMENTS[experiment]}) as the only exogenous variable; "
                           "history and future from the latest panel.",
            "experiment": experiment,
            "country_count": len(countries),
            "countries": countries,
        }
        path = exp_dir / "manifest.json"
        path.write_text(json.dumps(_jsonable(manifest), indent=2) + "\n", encoding="utf-8")
        written.append(path)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, default=DEFAULT_PANEL)
    parser.add_argument("--spec-dir", type=Path, default=DEFAULT_SPEC_DIR)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--experiments", action="store_true",
                        help="Write the 4 climate experiments (ENSO, IOD, Heat, Dry; one "
                             "climate variable each, no oil) to OUTPUT/experiments/<name>/")
    args = parser.parse_args()
    if args.experiments:
        for manifest in export_experiments(args.panel.resolve(), args.spec_dir.resolve(), args.output.resolve()):
            print(f"Exported {manifest}")
        return
    manifest = export_all(args.panel.resolve(), args.spec_dir.resolve(), args.output.resolve())
    print(f"Exported {manifest}")


if __name__ == "__main__":
    main()
