# SKIT007 — AI-Driven BESS Placement, Sizing and Energy Management

A transparent, adaptable, simulation-backed platform for optimal Battery Energy Storage
System (BESS) placement, sizing and dispatch in electrical distribution networks.
**Nothing about the answer is hardcoded** — change the dataset, the network or an
assumption and the analysis re-runs and can produce a different recommendation.

## Quickstart
    pip install -r requirements.txt
    python -m engine.data      # writes data/synthetic_demand_5y_hourly.csv + SYNTHETIC_DATA_NOTICE.txt
    pytest -q                  # 16 automated tests (~1 minute, first run is slower: pandapower import)
    streamlit run app.py       # open http://localhost:8501

## Architecture
| Module | Responsibility |
|---|---|
| engine/data.py | Ingestion, column mapping, validation, typical-day extraction, synthetic 5-year generator, fingerprints (staleness) |
| engine/networks.py | IEEE 33-bus + synthetic 15-bus feeder, JSON import/export, connectivity & sanity validation |
| engine/powerflow.py | pandapower snapshots, 24-hour time series, loss/voltage/loading metrics |
| engine/dispatch.py | 24-h charge/discharge LP (scipy/HiGHS) with SOC, efficiency, no-export and peak constraints |
| engine/optimize.py | Baseline → search every bus × size → LP dispatch → feasibility → objective ranking |
| engine/economics.py | ₹ NPV / payback; the breakdown sums exactly to the NPV |
| engine/forecast.py | Gradient-boosting forecast vs persistence, chronological split, version tracking |
| engine/report.py | Markdown report, JSON summary, export bundle |
| app.py | Streamlit dashboard: Overview / Dataset / Network / Optimise / Results / Forecast / Scenario / Export |

## Data format
Map your CSV/Excel columns to: timestamp, demand_kw (required);
demand_kvar, tariff_rs_per_kwh, temperature_c (optional).
Feeder-level demand is scaled onto the network's base loads proportionally (documented
assumption). Irregular timestamps, duplicates, non-numeric values and unit anomalies are
reported as clear errors/warnings — never silently fixed.

## Network JSON schema (import on the Network page)
    {"name": "my feeder", "vn_kv": 12.66, "substation_bus": 1,
     "buses": [1, 2, 3],
     "lines": [[1, 2, 0.09, 0.05, 0.4]],          // from, to, R_ohm, X_ohm, max_i_ka
     "loads": {"2": [100, 60]}}                   // bus: [P_kW, Q_kVAr]

**Provenance note (honesty):** the 33-bus table in engine/networks.py is transcribed from
the commonly republished Baran & Wu (1989) benchmark; a few lateral impedances are close
approximations. The pipeline computes everything from whatever data is defined there —
paste exact table values in the Network editor if you need benchmark parity.

## Assumptions & limitations (also shown in the UI)
- The bundled dataset is **synthetic** and labelled as such everywhere.
- Capex, tariff, demand charge, discount rate and degradation are planning assumptions
  (engine/config.py, editable in the UI). **Verify prices before presenting results.**
- Daily savings are extrapolated as typical-day × 365.
- The dispatch LP sees loss-adjusted demand, not a fully coupled power flow (one-pass).
- Degradation affects economics only, not the dispatch LP.
- Renewable generation columns are not yet modelled (documented extension).
- The optimiser is an exhaustive bus × size search with an LP inner loop — suitable for
  benchmark-size networks; mixed-integer search is a documented extension path.

## Automated tests (spec §11, all 12 cases + 4 engineering checks)
| Spec case | Test |
|---|---|
| 1 benchmark dataset | test_case1_synthetic_benchmark_valid |
| 2 modified demand | test_case2_modified_demand_changes_results |
| 3 sixth year | test_case3_append_year |
| 4 missing columns | test_case4_missing_column |
| 5 inconsistent units | test_case5_unit_anomaly |
| 6 different network | test_case6_second_network |
| 7 invalid bus / disconnected | test_case7_invalid_network |
| 8 battery limits | test_case8_battery_limits |
| 9 non-convergence | test_case9_nonconvergence |
| 10 dataset change updates results | test_case10_staleness |
| 11 forecasting vs baseline | test_case11_forecast_vs_persistence |
| 12 reproducibility | test_case12_reproducibility |
| + physics/economics | test_dispatch_respects_physics, test_power_balance, test_no_new_voltage_violations, test_economics_identity |

## Troubleshooting
- First pytest/app start is slow: pandapower import takes several seconds.
- Windows: all commands work in cmd/PowerShell as written (no make needed).
- If a run seems wrong, check the Assumptions & limits tab before the code.
