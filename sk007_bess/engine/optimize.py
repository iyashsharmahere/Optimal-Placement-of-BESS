"""Stage A baseline -> Stage B/C search every candidate bus x size -> Stage D LP dispatch
-> Stage E rank by the chosen objective. Rejected candidates stay visible with reasons.
Nothing about the answer is hardcoded: change the data or network and the result changes.
"""
import hashlib
import json
from dataclasses import asdict

import numpy as np
import pandas as pd

from .data import dataset_fingerprint
from .dispatch import optimise_dispatch
from .economics import assess_economics
from .networks import validate_network
from .powerflow import FeederSim, summarize_day


def run_fingerprint(day_df, net_def, cfg, objective, r_factor=1.0, demand_scale=1.0) -> str:
    payload = "|".join([
        dataset_fingerprint(day_df), str(net_def.get("name")),
        json.dumps(asdict(cfg), sort_keys=True, default=str),
        str(objective), f"{r_factor:.6f}", f"{demand_scale:.6f}"])
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def is_stale(result: dict, current_fingerprint: str) -> bool:
    return result.get("fingerprint") != current_fingerprint


def evaluate_candidate(net_def, bus, p_mw, e_mwh, load_kw, tariff, base, cfg, r_factor=1.0):
    b, econ = cfg.battery, cfg.econ
    p_kw, e_kwh = p_mw * 1e3, e_mwh * 1e3
    rec = {"bus": int(bus), "p_mw": float(p_mw), "e_mwh": float(e_mwh),
           "dur_h": float(e_mwh / p_mw) if p_mw > 0 else 0.0}
    lp_load = load_kw + np.asarray(base["losses_kw_by_hour"], float)  # loss-adjusted demand
    disp = optimise_dispatch(
        lp_load, tariff, p_kw, e_kwh, b.eta_charge, b.eta_discharge,
        b.soc_min, b.soc_max, b.soc_init, b.soc_final,
        econ.demand_charge_rs_per_kw_month)
    if disp is None:
        rec.update({"feasible": False,
                    "reject_reason": "dispatch LP infeasible (SOC/energy limits inconsistent)"})
        return rec
    net_mw = (disp["charge_kw"] - disp["discharge_kw"]) / 1e3
    sim = FeederSim(net_def, bess_bus=bus, r_factor=r_factor)
    s = summarize_day(sim.run_day(load_kw, net_mw, cfg.v_min_pu, cfg.v_max_pu))
    if not s["converged"]:
        rec.update({"feasible": False, "reject_reason": "power flow did not converge with this candidate"})
        return rec
    viol, base_viol = s["bus_hours_below_vmin"], base["bus_hours_below_vmin"]
    if viol > base_viol:
        rec.update({"feasible": False, "min_v_pu": s["min_v_pu"], "losses_kwh": s["losses_kwh"],
                    "reject_reason": f"would create new low-voltage bus-hours ({viol} vs baseline {base_viol})"})
        return rec
    if s["max_loading_pct"] > 100.0:
        rec.update({"feasible": False, "reject_reason":
                    f"line loading {s['max_loading_pct']:.0f}% would exceed the ampacity limit"})
        return rec
    ec = assess_economics(p_kw, e_kwh, base, s, tariff, econ)
    rec.update({
        "feasible": True, "reject_reason": "",
        "losses_kwh": s["losses_kwh"],
        "loss_reduction_pct": (100.0 * (base["losses_kwh"] - s["losses_kwh"]) / base["losses_kwh"]
                               if base["losses_kwh"] > 0 else 0.0),
        "min_v_pu": s["min_v_pu"], "min_v_hour": s["min_v_hour"],
        "bus_hours_below_vmin": viol, "max_loading_pct": s["max_loading_pct"],
        "peak_import_kw": s["peak_import_kw"],
        "peak_reduction_pct": (100.0 * (base["peak_import_kw"] - s["peak_import_kw"])
                               / base["peak_import_kw"] if base["peak_import_kw"] > 0 else 0.0),
        "energy_cost_rs": ec["daily_energy_cost_rs"],
        "npv_rs": ec["npv_rs"], "payback_years": ec["payback_years"], "economics": ec,
        "schedule": {"charge_kw": disp["charge_kw"].tolist(),
                     "discharge_kw": disp["discharge_kw"].tolist(),
                     "soc_kwh": disp["soc_kwh"].tolist(),
                     "grid_import_kw": s["import_kw_by_hour"],
                     "min_v_by_hour": s["min_v_by_hour"]},
        "import_kw_by_hour": s["import_kw_by_hour"]})
    return rec


def _norm(s: pd.Series) -> pd.Series:
    rng = float(s.max() - s.min())
    return (s - s.min()) / rng if rng > 1e-12 else s * 0.0


def run_optimisation(net_def, day_df, cfg, objective="cost", candidate_buses=None,
                     p_mw_list=None, duration_hours_list=None, weights=None,
                     r_factor=1.0, demand_scale=1.0, progress=None):
    validate_network(net_def)
    load = day_df["demand_kw"].to_numpy(dtype=float) * float(demand_scale)
    if (load <= 0).any():
        raise ValueError("Demand must be positive for every hour of the selected day.")
    tariff = (day_df["tariff_rs_per_kwh"].to_numpy(dtype=float)
              if "tariff_rs_per_kwh" in day_df.columns
              else np.full(len(load), cfg.econ.tariff_rs_per_kwh))

    # Stage A - baseline without BESS
    base = summarize_day(FeederSim(net_def, r_factor=r_factor)
                         .run_day(load, None, cfg.v_min_pu, cfg.v_max_pu))
    if not base["converged"]:
        raise RuntimeError("Baseline power flow did not converge for this network/demand combination.")

    # Stages B & C - every candidate bus x every size
    buses = list(candidate_buses) if candidate_buses else \
        [b for b in net_def["buses"] if b != net_def["substation_bus"]]
    p_list = [float(p) for p in (p_mw_list or cfg.opt.p_mw_candidates)]
    d_list = [float(d) for d in (duration_hours_list or cfg.opt.duration_hours_candidates)]
    combos = [(p, p * d) for p in p_list for d in d_list]
    records, total, k = [], max(1, len(buses) * len(combos)), 0
    for bus in buses:
        for p, e in combos:
            records.append(evaluate_candidate(net_def, bus, p, e, load, tariff, base, cfg, r_factor))
            k += 1
            if progress:
                progress(min(k / total, 1.0),
                         f"candidate {k}/{total}: bus {bus}, {p:.2f} MW / {e:.2f} MWh")

    cdf = pd.DataFrame([{k2: v for k2, v in r.items()
                         if k2 not in ("schedule", "economics", "import_kw_by_hour")}
                        for r in records])
    best = None
    if not cdf.empty and bool(cdf["feasible"].any()):
        feas = cdf[cdf["feasible"] == True].copy()  # noqa: E712
        if objective == "losses":
            feas["score"] = _norm(feas["loss_reduction_pct"])
        elif objective == "voltage":
            feas["score"] = _norm(feas["min_v_pu"]) + _norm(-feas["bus_hours_below_vmin"].astype(float))
        elif objective == "cost":
            feas["score"] = _norm(feas["npv_rs"])
        else:  # multi-objective: weighted, min-max normalised; trade-offs reported, not hidden
            w = weights or {"losses": 1 / 3, "voltage": 1 / 3, "cost": 1 / 3}
            feas["score"] = (w.get("losses", 0) * _norm(feas["loss_reduction_pct"])
                             + w.get("voltage", 0) * _norm(feas["min_v_pu"])
                             + w.get("cost", 0) * _norm(feas["npv_rs"]))
        cdf["score"] = feas["score"]
        best = records[int(feas["score"].idxmax())]
        cdf = cdf.sort_values("score", ascending=False, na_position="last").reset_index(drop=True)

    return {"network": net_def["name"], "objective": objective,
            "baseline": base, "candidates": cdf, "best": best,
            "load_kw": load.tolist(), "tariff": tariff.tolist(),
            "battery": asdict(cfg.battery), "econ": asdict(cfg.econ),
            "v_min_pu": cfg.v_min_pu, "v_max_pu": cfg.v_max_pu,
            "fingerprint": run_fingerprint(day_df, net_def, cfg, objective, r_factor, demand_scale)}
