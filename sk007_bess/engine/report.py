"""Markdown report + JSON-serialisable conversion + bundle export."""
import json
import os

import numpy as np


def jsonable(o):
    if isinstance(o, dict):
        return {k: jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        v = float(o)
        return v if np.isfinite(v) else None
    if isinstance(o, np.ndarray):
        return [jsonable(v) for v in o.tolist()]
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, float) and not np.isfinite(o):
        return None
    if o is None or isinstance(o, (str, int, float, bool)):
        return o
    return str(o)


def build_report(result: dict, data_label: str = "unlabelled") -> str:
    base, best = result["baseline"], result["best"]
    L = ["# BESS optimisation report (SKIT007)", "",
         f"- Network: **{result['network']}** | Objective: **{result['objective']}**",
         f"- Dataset: {data_label}",
         f"- Baseline: losses {base['losses_kwh']:,.0f} kWh/day, peak import "
         f"{base['peak_import_kw']:,.0f} kW, min voltage {base['min_v_pu']:.3f} pu, "
         f"{base['bus_hours_below_vmin']} bus-hours below {result['v_min_pu']} pu", ""]
    if best:
        pb = best["payback_years"]
        L += [f"## Recommendation",
              f"**{best['p_mw']:.2f} MW / {best['e_mwh']:.2f} MWh at bus {best['bus']}.**", "",
              f"| Metric | Baseline | With BESS | Change |",
              f"|---|---|---|---|",
              f"| Feeder losses (kWh/day) | {base['losses_kwh']:,.0f} | {best['losses_kwh']:,.0f} "
              f"| -{best['loss_reduction_pct']:.1f}% |",
              f"| Peak import (kW) | {base['peak_import_kw']:,.0f} | {best['peak_import_kw']:,.0f} "
              f"| -{best['peak_reduction_pct']:.1f}% |",
              f"| Minimum voltage (pu) | {base['min_v_pu']:.3f} | {best['min_v_pu']:.3f} "
              f"| {best['min_v_pu'] - base['min_v_pu']:+.3f} |",
              f"| NPV | - | - | Rs {best['npv_rs']:,.0f} |",
              f"| Payback | - | - | {f'{pb:.1f} years' if pb else 'not within project life'} |", "",
              "## Schedule (best candidate)", "",
              "| Hour | Charge kW | Discharge kW | SOC kWh |", "|---|---|---|---|"]
        sch = best["schedule"]
        for h in range(len(sch["charge_kw"])):
            L.append(f"| {h} | {sch['charge_kw'][h]:.0f} | {sch['discharge_kw'][h]:.0f} "
                     f"| {sch['soc_kwh'][h]:.0f} |")
        L += ["", "## Economics breakdown (planning assumptions)", ""]
        ec = best["economics"]
        L += [f"- Capex: Rs {ec['capex_rs']:,.0f}",
              f"- Annual gross saving: Rs {ec['annual_gross_saving_rs']:,.0f} "
              f"(energy Rs {ec['daily_saving_energy_rs']:,.0f}/day + demand charge "
              f"Rs {ec['daily_saving_demand_charge_rs']:,.0f}/day, x365)",
              f"- Loss saving (informational, already inside the energy term): "
              f"{ec['info_daily_loss_saving_kwh']:.1f} kWh/day",
              f"- NPV (breakdown sums exactly): Rs {ec['npv_rs']:,.0f}"]
    else:
        L += ["## No feasible candidate", "Every option violated a constraint; see the candidate table."]
    L += ["", "## Limitations", "",
          "- Daily savings are extrapolated as typical-day x 365 (approximation).",
          "- The dispatch LP sees loss-adjusted demand, not full power-flow coupling.",
          "- Battery degradation is included in economics only, not in the dispatch LP.",
          "- Demand-charge, capex and tariff figures are unverified planning assumptions.",
          "- The bundled dataset is synthetic and clearly labelled as such.", "",
          f"Reproduce: fingerprint `{result['fingerprint']}`; rerun `run_optimisation` "
          "with the same inputs (tests confirm bit-identical results)."]
    return "\n".join(L)


def export_bundle(result: dict, data_label: str, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    best = result["best"]
    with open(os.path.join(out_dir, "report.md"), "w") as fh:
        fh.write(build_report(result, data_label))
    result["candidates"].to_csv(os.path.join(out_dir, "candidates.csv"), index=False)
    if best:
        import pandas as pd
        pd.DataFrame(best["schedule"]).to_csv(os.path.join(out_dir, "schedule_best.csv"), index=False)
    with open(os.path.join(out_dir, "summary.json"), "w") as fh:
        json.dump(jsonable({k: v for k, v in result.items() if k != "candidates"}), fh, indent=2)
    return out_dir
