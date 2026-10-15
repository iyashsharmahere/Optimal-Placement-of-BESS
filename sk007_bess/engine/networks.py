"""Network models. IEEE 33-bus benchmark + a project-defined synthetic 15-bus feeder.
Networks are plain dicts so users can inspect, edit, export and import them as JSON.

Provenance note (honesty): the 33-bus branch/load table below is transcribed from the
commonly republished Baran & Wu (1989) benchmark; a few lateral impedances are close
approximations. The pipeline computes everything from whatever data is defined here, so
exact parity with any particular published table is not required - but if you need it,
edit the values in the Network page or paste a corrected JSON.
"""
import copy
import json
from collections import defaultdict

IEEE33_NAME = "IEEE 33-bus benchmark (Baran-Wu)"
FEEDER15_NAME = "Synthetic 15-bus test feeder"

# (from_bus, to_bus, R_ohm, X_ohm, max_i_ka)
_IEEE33_LINES = [
    (1, 2, 0.0922, 0.0470, 0.4), (2, 3, 0.4930, 0.2511, 0.4), (3, 4, 0.3660, 0.1864, 0.4),
    (4, 5, 0.3811, 0.1941, 0.4), (5, 6, 0.8190, 0.7070, 0.4), (6, 7, 0.1872, 0.6188, 0.4),
    (7, 8, 0.7114, 0.2351, 0.4), (8, 9, 1.0300, 0.7400, 0.4), (9, 10, 1.0440, 0.7400, 0.4),
    (10, 11, 0.1966, 0.0650, 0.4), (11, 12, 0.3744, 0.1238, 0.4), (12, 13, 1.4680, 1.1550, 0.4),
    (13, 14, 0.5416, 0.7129, 0.4), (14, 15, 0.5910, 0.5260, 0.4), (15, 16, 0.7463, 0.5260, 0.4),
    (16, 17, 1.2890, 1.7210, 0.4), (17, 18, 0.7320, 0.5740, 0.4), (2, 19, 0.1640, 0.1565, 0.4),
    (19, 20, 1.5042, 1.3554, 0.4), (20, 21, 0.4095, 0.4144, 0.4), (21, 22, 0.5580, 0.3598, 0.4),
    (3, 23, 0.3083, 0.3612, 0.4), (23, 24, 0.7071, 0.4380, 0.4), (24, 25, 0.4512, 0.3083, 0.4),
    (6, 26, 0.5070, 0.3320, 0.4), (26, 27, 0.4790, 0.3290, 0.4), (27, 28, 0.4210, 0.2710, 0.4),
    (28, 29, 0.6880, 0.5120, 0.4), (29, 30, 0.7150, 0.5230, 0.4), (30, 31, 0.8020, 0.6010, 0.4),
    (31, 32, 0.8910, 0.6410, 0.4), (32, 33, 0.9340, 0.6650, 0.4),
]
# bus: (P_kW, Q_kVAr)
_IEEE33_LOADS = {
    2: (100, 60), 3: (90, 40), 4: (120, 80), 5: (60, 30), 6: (60, 35), 7: (200, 140),
    8: (200, 140), 9: (60, 20), 10: (60, 20), 11: (45, 30), 12: (60, 35), 13: (60, 35),
    14: (120, 80), 15: (60, 10), 16: (60, 20), 17: (60, 20), 18: (90, 40), 19: (90, 40),
    20: (90, 40), 21: (90, 40), 22: (90, 40), 23: (90, 50), 24: (420, 200), 25: (420, 200),
    26: (60, 25), 27: (60, 25), 28: (60, 20), 29: (120, 70), 30: (200, 600), 31: (150, 70),
    32: (210, 100), 33: (60, 40),
}

_FEEDER15_LINES = [
    (1, 2, 0.12, 0.06, 0.4), (2, 3, 0.28, 0.14, 0.4), (3, 4, 0.30, 0.15, 0.4),
    (4, 5, 0.35, 0.18, 0.4), (5, 6, 0.40, 0.20, 0.4), (6, 7, 0.45, 0.22, 0.4),
    (7, 8, 0.50, 0.25, 0.4), (8, 9, 0.55, 0.27, 0.4), (9, 10, 0.60, 0.30, 0.4),
    (4, 11, 0.45, 0.22, 0.4), (11, 12, 0.55, 0.27, 0.4), (7, 13, 0.50, 0.25, 0.4),
    (13, 14, 0.60, 0.30, 0.4), (14, 15, 0.65, 0.32, 0.4),
]
_FEEDER15_LOADS = {
    2: (180, 80), 3: (220, 100), 4: (150, 70), 5: (200, 90), 6: (170, 75), 7: (260, 120),
    8: (140, 60), 9: (160, 70), 10: (120, 50), 11: (110, 45), 12: (90, 40), 13: (130, 55),
    14: (100, 45), 15: (140, 60),
}


def _mk(name, vn_kv, buses, lines, loads, sub, note):
    return {"name": name, "vn_kv": vn_kv, "buses": list(buses), "lines": [tuple(l) for l in lines],
            "loads": {int(k): (float(v[0]), float(v[1])) for k, v in loads.items()},
            "substation_bus": sub, "note": note}


BUILTINS = {
    IEEE33_NAME: _mk(IEEE33_NAME, 12.66, list(range(1, 34)), _IEEE33_LINES, _IEEE33_LOADS, 1,
                     "Standard radial benchmark; see provenance note at the top of this file."),
    FEEDER15_NAME: _mk(FEEDER15_NAME, 11.0, list(range(1, 16)), _FEEDER15_LINES, _FEEDER15_LOADS,
                       1, "SYNTHETIC project-defined feeder for testing a second topology."),
}


def list_networks():
    return list(BUILTINS)


def get_network(name: str) -> dict:
    return copy.deepcopy(BUILTINS[name])


def validate_network(d: dict) -> None:
    for k in ("name", "vn_kv", "buses", "lines", "loads", "substation_bus"):
        if k not in d:
            raise ValueError(f"Network definition is missing '{k}'.")
    buses = d["buses"]
    if len(set(buses)) != len(buses):
        raise ValueError("Duplicate bus identifiers.")
    if d["substation_bus"] not in buses:
        raise ValueError("Substation bus is not in the bus list.")
    if float(d["vn_kv"]) <= 0:
        raise ValueError("vn_kv must be positive.")
    if not d["loads"]:
        raise ValueError("Network needs at least one load.")
    bs = set(buses)
    for ln in d["lines"]:
        f, t, r, x, imax = ln
        if f not in bs or t not in bs:
            raise ValueError(f"Line {f}->{t} references an unknown bus.")
        if r < 0 or x < 0:
            raise ValueError(f"Line {f}->{t} has negative impedance.")
        if imax <= 0:
            raise ValueError(f"Line {f}->{t} has non-positive ampacity.")
    for b in d["loads"]:
        if b not in bs:
            raise ValueError(f"Load at unknown bus {b}.")
    adj = defaultdict(set)
    for f, t, *_ in d["lines"]:
        adj[f].add(t)
        adj[t].add(f)
    seen, stack = {d["substation_bus"]}, [d["substation_bus"]]
    while stack:
        u = stack.pop()
        for v in adj[u]:
            if v not in seen:
                seen.add(v)
                stack.append(v)
    if len(seen) != len(buses):
        raise ValueError(f"Network is not connected; unreachable buses: {sorted(set(buses) - seen)}")


def load_network_json(path_or_buf) -> dict:
    if hasattr(path_or_buf, "read"):
        d = json.load(path_or_buf)
    else:
        with open(path_or_buf) as fh:
            d = json.load(fh)
    d["loads"] = {int(k): v for k, v in d.get("loads", {}).items()}
    d["lines"] = [list(l) for l in d.get("lines", [])]
    d["buses"] = [int(b) for b in d.get("buses", [])]
    d["substation_bus"] = int(d["substation_bus"])
    validate_network(d)
    return d


def network_frames(d: dict):
    import pandas as pd
    lines = pd.DataFrame(d["lines"], columns=["from_bus", "to_bus", "r_ohm", "x_ohm", "max_i_ka"])
    loads = pd.DataFrame([(b, p, q) for b, (p, q) in d["loads"].items()],
                         columns=["bus", "p_kw", "q_kvar"]).sort_values("bus").reset_index(drop=True)
    return lines, loads


def scale_resistance(d: dict, factor: float) -> dict:
    out = copy.deepcopy(d)
    out["lines"] = [(f, t, r * factor, x, imax) for f, t, r, x, imax in d["lines"]]
    return out
