# TRP Time-Varying VAR (TVP-VAR) Application

## Overview

This repository implements a **time-varying parameter VAR (TVP-VAR)** framework using a **Kalman filter**, with an interactive **Streamlit application** as the primary interface.

The application is designed to explore how macroeconomic relationships (e.g., GDP, inflation, exchange rates) respond to **exogenous shocks** (such as climate or ENSO indicators), while allowing those relationships to **evolve over time** in a controlled and interpretable way.

At present:

- The **Streamlit app** is the primary entry point (`streamlit run apps/streamlit_TRP.py`)
- The macro panel **`analysis/gvar_panel_streamlit (8 + EGY + PER).csv`** is a **fixed input** (not rebuilt in this repo)
- VAR / TVP-VAR estimation for the main tabs runs in memory from that CSV
- The ENSO Peak Event Study uses `Dash_Input/enso_event_effects.csv` (written by `analysis/diagnose/export_enso_event_effects.py`); `structural_break/` now only holds the KF/EM engine imported by the forecast code (the Structural Break tab was removed Dec 13 2026)

See `data/README.md` for input file expectations.

---

## Key Features

- Fixed VAR and time-varying VAR (TVP-VAR) estimation
- Kalman-filter–based coefficient evolution
- Strong anchoring of TVP-VAR to a fixed VAR baseline
- Scenario-based impulse response functions (GIRFs) for exogenous shocks
- Interactive comparison of fixed VAR vs TVP-VAR results
- Clear separation between numerical core, analysis logic, and user interface

---

## Project Structure

```
project_root/
│
├── tvp/                     # Core numerical routines (math only)
│   ├── __init__.py
│   ├── kalman_var.py        # Kalman filter / TVP-VAR implementation
│   └── irf.py               # IRF utilities (companion form)
│
├── analysis/                # Model orchestration & analysis logic
│   ├── __init__.py
│   ├── config.py            # Variable definitions & configuration
│   ├── estimate_var.py      # Fixed VAR and TVP-VAR estimation
│   ├── scenario_irf.py      # Scenario-based GIRFs
│   └── results.py           # Result container classes (TVPVARResult)
│   └── rolling_average.py   # compare truth with rolling average
│
├── analysis/validation/
│   ├── __init__.py
│   ├── simulate_data.py      # all synthetic generators
│   ├── run_simulation.py     # all model runners
│   └── compare_betas.py      # all comparisons & plots
│
├── apps/                    # Interactive applications
│   └── streamlit_TRP.py     # Main Streamlit app (entry point)
│
└── README.md
```

### Architectural principles

- `tvp/` contains **only numerical code** (no pandas, no statsmodels, no Streamlit)
- `analysis/` contains orchestration logic (pandas, statsmodels, scenarios)
- `apps/` contains presentation and UI logic only
- Lower layers never import from higher layers (to avoid circular dependencies)

---

## How to Run the Application

### Prerequisites

You will need Python 3.9+ and the following packages:

- numpy
- pandas
- scipy
- statsmodels
- streamlit

(If a `requirements.txt` file is added later, this section can be updated.)

---

### Run the Streamlit App

From the project root directory:

```bash
streamlit run apps/streamlit_TRP.py
```

This launches the interactive application in your browser.

All results are computed dynamically during execution and displayed in the app.

### Adjust the Dashboard Font Size

The app-wide font size is controlled by `baseFontSize` in
`.streamlit/config.toml`:

```toml
[theme]
baseFontSize = 20
```

The Streamlit default is 16 pixels. Use `18` for a subtler increase, `20` for
the current setting, or a larger value for greater accessibility. Save the configuration
file and reload the app to see the change. This setting scales ordinary text,
widget labels, captions, tables, and other interface elements globally while
preserving their relative typographic hierarchy.

Some Streamlit widgets apply smaller component-specific font sizes. The global
styles in `inject_global_control_styles()` enforce a `1rem` minimum for body
text, menus, widget labels, controls, captions, expanders, and tables, plus a
`1.2rem` minimum for tab labels. Because these values use `rem`, changing
`baseFontSize` also changes those minimum sizes.

Users can temporarily override the default for their own browser session with
the **Dashboard text size** slider under **Dashboard Guide → Display settings**.
The slider adjusts interface text and the legends, axis titles, and tick labels
in Plotly charts. **Reset text size** restores the `baseFontSize` value above.

---

## What This Project Does *Not* Do (Yet)

- No CSV or file-based outputs are written to disk
- No automated batch estimation scripts
- No command-line interface
- No scheduled or reproducible pipelines

These may be added in the future, but the current design prioritizes **interactive exploration**.

---

## Design Notes

### Fixed VAR as an Anchor

The TVP-VAR implementation is intentionally **anchored to a fixed VAR**:

- Fixed VAR coefficients are used as the initial state
- The estimated covariance of the VAR coefficients is used as a prior
- Kalman filter hyperparameters are chosen to allow **small, controlled deviations**

This ensures that TVP-VAR results:
- closely resemble fixed VAR results in stable periods
- diverge only when the data consistently support regime-specific changes

---

### Sensitivity to Hyperparameters

TVP-VAR results depend on Kalman filter hyperparameters, including:

- Forgetting factor (`λ`)
- Measurement noise (`R`)
- Prior covariance scaling

This sensitivity is expected and reflects weak identification in near-unit-root macroeconomic systems.  
The application is designed to make this sensitivity **explicit and controllable**, rather than hidden.

---

## Debugging and Development

- The Streamlit app serves as the primary **integration test**
- Some analysis modules are **not intended to be run as standalone scripts**
- Circular-import errors during refactoring are expected until module boundaries stabilize
- If the Streamlit app runs correctly, the overall architecture is functionally consistent

---

## Current Status

- Core Kalman / TVP-VAR implementation complete
- Streamlit app running successfully
- Modular architecture in place
- No persistent outputs yet (by design)
- README is a first-pass and will evolve with the project

---

## Possible Extensions

- Batch scripts that write CSV outputs
- Simulation-based unit tests
- Export of IRFs and forecasts
- Formal documentation of Kalman calibration choices
- Policy-ready reporting outputs

---

## Notes

This repository is under active development.  
The current emphasis is on **correctness, transparency, and architectural clarity**, rather than production automation.
