"""24-hour battery dispatch as a linear program (scipy/HiGHS).

Decision variables per hour t: charge c_t, discharge d_t (kW), stored energy e_t (kWh),
plus one peak-import variable. Net-power formulation: because both efficiencies are < 1
and tariffs are strictly positive, charging and discharging simultaneously is strictly
suboptimal, so the LP optimum never does it (documented justification).
"""
import numpy as np
from scipy.optimize import linprog


def optimise_dispatch(load_kw, tariff_rs_per_kwh, p_max_kw, e_max_kwh,
                      eta_charge=0.95, eta_discharge=0.95,
                      soc_min=0.10, soc_max=0.95, soc_init=0.50, soc_final=0.50,
                      demand_charge_rs_per_kw_month=0.0,
                      grid_import_limit_kw=None):
    load = np.asarray(load_kw, dtype=float)
    price = np.maximum(np.asarray(tariff_rs_per_kwh, dtype=float), 1e-6)
    T = len(load)
    if T == 0 or p_max_kw < 0 or e_max_kwh <= 0:
        return None
    e_lo, e_hi = e_max_kwh * soc_min, e_max_kwh * soc_max
    e0, eT = e_max_kwh * soc_init, e_max_kwh * soc_final
    if e_lo > e_hi + 1e-9 or not (e_lo - 1e-9 <= e0 <= e_hi + 1e-9) \
            or not (e_lo - 1e-9 <= eT <= e_hi + 1e-9):
        return None  # limits are inconsistent -> candidate is infeasible

    n = 3 * T + 1  # c(T) d(T) e(T) peak(1)
    IC, ID, IE, IP = 0, T, 2 * T, 3 * T

    c = np.zeros(n)
    c[IC:IC + T] = price
    c[ID:ID + T] = -price
    c[IP] = demand_charge_rs_per_kw_month / 30.0  # daily share of a monthly charge (approximation)

    Aeq = np.zeros((T + 1, n))
    beq = np.zeros(T + 1)
    for t in range(T):
        Aeq[t, IE + t] = 1.0
        Aeq[t, IC + t] = -eta_charge
        Aeq[t, ID + t] = 1.0 / eta_discharge
        if t == 0:
            beq[t] = e0
        else:
            Aeq[t, IE + t - 1] = -1.0
    Aeq[T, IE + T - 1] = 1.0
    beq[T] = eT  # cyclic schedule: end where you started

    rows, rhs = [], []
    for t in range(T):
        r = np.zeros(n)                       # peak >= load + c - d
        r[IC + t], r[ID + t], r[IP] = 1.0, -1.0, -1.0
        rows.append(r); rhs.append(-load[t])
        r = np.zeros(n)                       # no export: net discharge <= on-site load
        r[ID + t], r[IC + t] = 1.0, -1.0
        rows.append(r); rhs.append(load[t])
        if grid_import_limit_kw is not None:  # optional import cap
            r = np.zeros(n)
            r[IC + t], r[ID + t] = 1.0, -1.0
            rows.append(r); rhs.append(grid_import_limit_kw - load[t])
    Aub, bub = np.array(rows), np.array(rhs)

    bounds = [(0.0, p_max_kw)] * T + [(0.0, p_max_kw)] * T + [(e_lo, e_hi)] * T + [(0.0, None)]
    res = linprog(c, A_ub=Aub, b_ub=bub, A_eq=Aeq, b_eq=beq, bounds=bounds, method="highs")
    if res.status != 0 or res.x is None:
        return None
    x = res.x
    ch, di, en = x[IC:IC + T], x[ID:ID + T], x[IE:IE + T]
    return {
        "charge_kw": ch, "discharge_kw": di, "soc_kwh": en,
        "grid_import_kw": load + ch - di,
        "peak_import_kw": float(x[IP]),
        "energy_cost_rs": float(np.sum(price * (ch - di))),
    }
