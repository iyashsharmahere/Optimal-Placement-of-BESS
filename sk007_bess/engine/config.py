"""Every assumption in one place.

ALL economic numbers are PLANNING ASSUMPTIONS, not measured facts.
They are shown in the UI and flagged as assumptions wherever results appear.
"""
from dataclasses import dataclass, field


@dataclass
class BatteryConfig:
    eta_charge: float = 0.95
    eta_discharge: float = 0.95
    soc_min: float = 0.10
    soc_max: float = 0.95
    soc_init: float = 0.50
    soc_final: float = 0.50   # battery ends the schedule where it started


@dataclass
class EconomicsConfig:
    currency: str = "INR"
    capex_rs_per_kw: float = 4000.0        # power conversion + grid connection (assumption)
    capex_rs_per_kwh: float = 12000.0      # cells, enclosure, BMS (assumption)
    fixed_om_fraction: float = 0.015       # of capex, per year
    tariff_rs_per_kwh: float = 7.0         # flat fallback when the dataset has no tariff column
    demand_charge_rs_per_kw_month: float = 400.0   # assumption - verify with the utility
    discount_rate: float = 0.08
    project_life_years: int = 12
    annual_degradation: float = 0.02
    upgrade_deferral_credit_rs: float = 0.0  # one-time credit; 0 = deliberately not claimed


@dataclass
class OptimizerConfig:
    p_mw_candidates: tuple = (0.5, 0.75, 1.0)
    duration_hours_candidates: tuple = (2.0, 4.0)


@dataclass
class AppConfig:
    v_min_pu: float = 0.95
    v_max_pu: float = 1.05
    battery: BatteryConfig = field(default_factory=BatteryConfig)
    econ: EconomicsConfig = field(default_factory=EconomicsConfig)
    opt: OptimizerConfig = field(default_factory=OptimizerConfig)


def default_config() -> AppConfig:
    return AppConfig()
