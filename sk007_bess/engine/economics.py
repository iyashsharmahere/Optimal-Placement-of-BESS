"""NPV / payback in rupees. The breakdown sums exactly to the NPV (shown in the UI).
All prices are config assumptions - the UI labels them as such.
"""
import numpy as np


def assess_economics(p_kw, e_kwh, base, s, tariff, econ):
    price = np.asarray(tariff, dtype=float)
    base_cost = float(np.sum(np.asarray(base["import_kw_by_hour"]) * price))
    bess_cost = float(np.sum(np.asarray(s["import_kw_by_hour"]) * price))
    energy_saving_day = base_cost - bess_cost          # includes loss effects via import
    peak_saving_day = ((base["peak_import_kw"] - s["peak_import_kw"])
                       * econ.demand_charge_rs_per_kw_month / 30.0)
    loss_saving_day_kwh = base["losses_kwh"] - s["losses_kwh"]  # reported, not double-counted
    annual_gross = 365.0 * (energy_saving_day + peak_saving_day)

    capex = p_kw * econ.capex_rs_per_kw + e_kwh * econ.capex_rs_per_kwh
    om = capex * econ.fixed_om_fraction
    r, Y, deg = econ.discount_rate, int(econ.project_life_years), econ.annual_degradation
    npv = -capex + econ.upgrade_deferral_credit_rs
    for y in range(1, Y + 1):
        npv += (annual_gross * (1 - deg) ** (y - 1) - om) / (1 + r) ** y
    net_annual = annual_gross - om
    payback = (capex - econ.upgrade_deferral_credit_rs) / net_annual if net_annual > 0 else None
    return {
        "capex_rs": capex,
        "baseline_energy_cost_rs": base_cost,
        "daily_energy_cost_rs": bess_cost,
        "daily_saving_energy_rs": energy_saving_day,
        "daily_saving_demand_charge_rs": peak_saving_day,
        "info_daily_loss_saving_kwh": loss_saving_day_kwh,
        "annual_gross_saving_rs": annual_gross,
        "annual_net_saving_rs": net_annual,
        "npv_rs": npv,
        "payback_years": payback,
        "method": "typical day x 365; prices are planning assumptions from engine/config.py",
    }
