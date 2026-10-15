
import copy

import numpy as np
import pandapower as pp

from .networks import validate_network


class FeederSim:
    def __init__(self, net_def: dict, bess_bus=None, r_factor: float = 1.0):
        validate_network(net_def)
        d = copy.deepcopy(net_def)
        if r_factor != 1.0:
            d["lines"] = [(f, t, r * r_factor, x, imax) for f, t, r, x, imax in d["lines"]]
        self.defn = d
        self.net = pp.create_empty_network(sn_mva=100.0, f_hz=50.0)
        for b in d["buses"]:
            pp.create_bus(self.net, vn_kv=float(d["vn_kv"]), name=str(b), index=int(b))
        for f, t, r, x, imax in d["lines"]:
            pp.create_line_from_parameters(
                self.net, from_bus=int(f), to_bus=int(t), length_km=1.0,
                r_ohm_per_km=float(r), x_ohm_per_km=float(x), c_nf_per_km=0.0,
                max_i_ka=float(imax))
        for bus, (pk, qk) in d["loads"].items():
            pp.create_load(self.net, bus=int(bus), p_mw=float(pk) / 1e3, q_mvar=float(qk) / 1e3)
        pp.create_ext_grid(self.net, bus=int(d["substation_bus"]), vm_pu=1.0)
        self.has_bess = bess_bus is not None
        if self.has_bess:
            if int(bess_bus) not in d["buses"]:
                raise ValueError(f"BESS bus {bess_bus} does not exist in this network.")
            pp.create_load(self.net, bus=int(bess_bus), p_mw=0.0, q_mvar=0.0, name="BESS")
        self.base_p = self.net.load.p_mw.to_numpy(dtype=float).copy()
        self.base_q = self.net.load.q_mvar.to_numpy(dtype=float).copy()
        n = len(self.base_p) - 1 if self.has_bess else len(self.base_p)
        self.base_total_kw = float(self.base_p[:n].sum() * 1e3)

    def set_hour(self, demand_kw: float, bess_net_mw: float = 0.0, bess_q_mvar: float = 0.0):
        if demand_kw is None or demand_kw <= 0:
            raise ValueError("Feeder demand must be a positive number of kW.")
        s = demand_kw / self.base_total_kw  # loads scaled proportionally (documented assumption)
        if self.has_bess:
            p = np.append(self.base_p[:-1] * s, bess_net_mw)
            q = np.append(self.base_q[:-1] * s, bess_q_mvar)
        else:
            p, q = self.base_p * s, self.base_q * s
        self.net.load["p_mw"] = p
        self.net.load["q_mvar"] = q

    def solve(self, v_min=0.95, v_max=1.05) -> dict:
        try:
            pp.runpp(self.net, algorithm="nr", init="flat", calculate_voltage_angles=False,
                     tolerance_mva=1e-8, max_iteration=30)
        except Exception:
            return {"converged": False}
        if self.net.converged is not True:
            return {"converged": False}
        vm = self.net.res_bus.vm_pu
        return {
            "converged": True,
            "losses_kw": float(self.net.res_line.pl_mw.sum() * 1e3),
            "min_v_pu": float(vm.min()), "min_v_bus": int(vm.idxmin()),
            "max_loading_pct": float(self.net.res_line.loading_percent.max()),
            "import_kw": float(self.net.res_ext_grid.p_mw.sum() * 1e3),
            "viol_low": int((vm < v_min - 1e-9).sum()),
            "viol_high": int((vm > v_max + 1e-9).sum()),
            "v_profile": {int(k): float(v) for k, v in vm.items()},
        }

    def run_day(self, demand_kw_arr, bess_net_mw_arr=None, v_min=0.95, v_max=1.05):
        load = np.asarray(demand_kw_arr, dtype=float)
        T = len(load)
        bess = np.zeros(T) if bess_net_mw_arr is None else np.asarray(bess_net_mw_arr, dtype=float)
        rows = []
        for t in range(T):
            self.set_hour(float(load[t]), float(bess[t]) if self.has_bess else 0.0)
            r = self.solve(v_min, v_max)
            r["hour"] = t
            rows.append(r)
        return rows


def summarize_day(rows) -> dict:
    if not rows or not all(r.get("converged") for r in rows):
        return {"converged": False}
    losses = [r["losses_kw"] for r in rows]
    imp = [r["import_kw"] for r in rows]
    vs = [r["min_v_pu"] for r in rows]
    return {
        "converged": True,
        "losses_kwh": float(sum(losses)),
        "import_kwh": float(sum(imp)),
        "peak_import_kw": float(max(imp)),
        "min_v_pu": float(min(vs)),
        "min_v_hour": int(np.argmin(vs)),
        "bus_hours_below_vmin": int(sum(r["viol_low"] for r in rows)),
        "max_loading_pct": float(max(r["max_loading_pct"] for r in rows)),
        "import_kw_by_hour": [float(x) for x in imp],
        "losses_kw_by_hour": [float(x) for x in losses],
        "min_v_by_hour": [float(x) for x in vs],
    }
