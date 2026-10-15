"""SKIT007 - Streamlit dashboard for optimal BESS placement, sizing and energy management."""
import io
import json
import zipfile
from collections import defaultdict, deque
from dataclasses import replace

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from engine.config import BatteryConfig, EconomicsConfig, OptimizerConfig, default_config
from engine.data import (CANONICAL_FIELDS, apply_mapping, dataset_fingerprint,
                         generate_synthetic, guess_mapping, typical_day, validate)
from engine.forecast import fit_and_compare, forecast_next_hours
from engine.networks import (get_network, list_networks, load_network_json,
                             network_frames, validate_network)
from engine.optimize import run_optimisation
from engine.report import build_report, jsonable

st.set_page_config(page_title="SKIT007 BESS Optimiser", page_icon="🔋", layout="wide")

PAGES = ["Overview", "Dataset Manager", "Network", "Optimise", "Results",
         "Forecasting", "Scenario Testing", "Export"]
NOT_MAPPED = "— not mapped —"


def _init():
    d = {"df": None, "raw": None, "raw_name": "", "issues": [],
         "data_label": "Synthetic (clearly labelled demo data)",
         "net_name": list_networks()[0], "net": None, "result": None, "run_inputs": None,
         "scenario": None, "scenario_desc": "", "forecast": None, "forecast_next": None}
    for k, v in d.items():
        st.session_state.setdefault(k, v)
    if st.session_state.df is None:
        st.session_state.df, _ = generate_synthetic(years=5)
    if st.session_state.net is None:
        st.session_state.net = get_network(st.session_state.net_name)


def _floats(txt):
    try:
        return [float(v) for v in str(txt).replace(";", ",").split(",") if v.strip()]
    except ValueError:
        return []


def _result_status():
    r, ri = st.session_state.result, st.session_state.run_inputs
    if r is None or ri is None:
        return "Not run yet", "Run the optimisation on the Optimise page."
    same = (dataset_fingerprint(st.session_state.df) == ri["df_fp"]
            and st.session_state.net.get("name") == ri["net_name"])
    if same:
        return "Up to date", "Inputs unchanged since the last run."
    return "STALE", "Inputs changed since the last run — re-run the optimisation."


# ---------------------------------------------------------------- figures ----
def fig_day_profile(day):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=day["hour"], y=day["demand_kw"], mode="lines+markers",
                             name="Demand (kW)", line=dict(color="#1f3b57")))
    if "tariff_rs_per_kwh" in day.columns:
        fig.add_trace(go.Scatter(x=day["hour"], y=day["tariff_rs_per_kwh"], mode="lines",
                                 name="Tariff (₹/kWh)", yaxis="y2",
                                 line=dict(color="#ff8c00", dash="dot")))
        fig.update_layout(yaxis2=dict(title="₹/kWh", overlaying="y", side="right"))
    fig.update_layout(yaxis_title="kW", margin=dict(l=10, r=10, t=30, b=10),
                      height=350, legend=dict(orientation="h"))
    return fig


def fig_topology(net):
    adj = defaultdict(list)
    for f, t, *_ in net["lines"]:
        adj[f].append(t)
        adj[t].append(f)
    sub = net["substation_bus"]
    seen, order, q = {sub}, [], deque([sub])
    while q:
        u = q.popleft()
        order.append(u)
        for v in adj[u]:
            if v not in seen:
                seen.add(v)
                q.append(v)
    level = {sub: 0}
    for u in order:
        for v in adj[u]:
            if v not in level:
                level[v] = level[u] + 1
    count, pos = defaultdict(int), {}
    for u in order:
        lv = level[u]
        pos[u] = (lv, count[lv])
        count[lv] += 1
    for u in pos:
        lv, r = pos[u]
        pos[u] = (float(lv), r - (count[lv] - 1) / 2.0)
    fig = go.Figure()
    for f, t, *_ in net["lines"]:
        if f in pos and t in pos:
            x1, y1 = pos[f]
            x2, y2 = pos[t]
            fig.add_trace(go.Scatter(x=[x1, x2], y=[y1, y2], mode="lines",
                                     line=dict(color="#9fb3c8", width=2),
                                     hoverinfo="skip", showlegend=False))
    bs = [b for b in net["buses"] if b in pos]
    xs, ys = [pos[b][0] for b in bs], [pos[b][1] for b in bs]
    colors = ["#ff8c00" if b == sub else "#1f3b57" for b in bs]
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers+text", text=[str(b) for b in bs],
                             textposition="top center", marker=dict(color=colors, size=11),
                             showlegend=False))
    fig.update_layout(title=f"{net['name']} — orange = substation, all other buses are BESS candidates",
                      margin=dict(l=10, r=10, t=50, b=10), height=430,
                      xaxis=dict(visible=False), yaxis=dict(visible=False))
    return fig


def fig_import(res):
    hours = list(range(len(res["baseline"]["import_kw_by_hour"])))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hours, y=res["baseline"]["import_kw_by_hour"],
                             name="Grid import without BESS", line=dict(color="#9fb3c8")))
    if res["best"]:
        fig.add_trace(go.Scatter(x=hours, y=res["best"]["schedule"]["grid_import_kw"],
                                 name="Grid import with BESS", line=dict(color="#1b9e77")))
    fig.update_layout(yaxis_title="kW", xaxis_title="Hour", margin=dict(l=10, r=10, t=30, b=10),
                      height=380, legend=dict(orientation="h"))
    return fig


def fig_schedule(res):
    b, sch = res["best"], res["best"]["schedule"]
    hours = list(range(len(sch["charge_kw"])))
    fig = go.Figure()
    fig.add_bar(x=hours, y=sch["charge_kw"], name="Charging (kW)", marker_color="#d95f02")
    fig.add_bar(x=hours, y=[-v for v in sch["discharge_kw"]],
                name="Discharging (kW)", marker_color="#1b9e77")
    soc = [s / (b["e_mwh"] * 1000.0) * 100.0 for s in sch["soc_kwh"]]
    fig.add_trace(go.Scatter(x=hours, y=soc, name="SOC (%)", yaxis="y2",
                             line=dict(color="#252525", width=2.5)))
    fig.update_layout(barmode="relative", yaxis=dict(title="kW (+charge / −discharge)"),
                      yaxis2=dict(title="SOC (%)", overlaying="y", side="right", range=[0, 100]),
                      legend=dict(orientation="h", y=1.12),
                      margin=dict(l=10, r=10, t=30, b=10), height=380)
    return fig


def fig_voltage(res):
    hours = list(range(len(res["baseline"]["min_v_by_hour"])))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hours, y=res["baseline"]["min_v_by_hour"],
                             name="Without BESS", line=dict(color="#9fb3c8")))
    if res["best"]:
        fig.add_trace(go.Scatter(x=hours, y=res["best"]["schedule"]["min_v_by_hour"],
                                 name="With BESS", line=dict(color="#1f3b57")))
    fig.add_hline(y=res["v_min_pu"], line_dash="dash", line_color="#c0392b",
                  annotation_text=f"limit {res['v_min_pu']} pu")
    fig.update_layout(yaxis_title="Minimum bus voltage (pu)", yaxis_range=[0.85, 1.02],
                      xaxis_title="Hour", margin=dict(l=10, r=10, t=30, b=10),
                      height=380, legend=dict(orientation="h"))
    return fig


def fig_tradeoff(res):
    cdf = res["candidates"]
    if "feasible" not in cdf or not bool(cdf["feasible"].any()):
        return None
    ok = cdf[cdf["feasible"] == True]  # noqa: E712
    fig = go.Figure(go.Scatter(
        x=ok["loss_reduction_pct"], y=ok["npv_rs"], mode="markers",
        marker=dict(size=9 + 2.5 * ok["e_mwh"], color=ok["bus"], colorscale="Viridis",
                    showscale=True, colorbar=dict(title="Bus")),
        text=[f"bus {int(b_)} · {p_:.2f} MW / {e_:.2f} MWh"
              for b_, p_, e_ in zip(ok["bus"], ok["p_mw"], ok["e_mwh"])],
        hovertemplate="%{text}<br>loss reduction %{x:.2f}%<br>NPV ₹%{y:,.0f}<extra></extra>"))
    fig.update_layout(xaxis_title="Loss reduction (%)", yaxis_title="NPV (₹)",
                      margin=dict(l=10, r=10, t=30, b=10), height=430)
    return fig


def fig_forecast(df):
    nxt = st.session_state.forecast_next
    hist = df.tail(168)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist["timestamp"], y=hist["demand_kw"], name="Actual (last 7 days)"))
    if nxt is not None:
        fig.add_trace(go.Scatter(x=nxt["timestamp"], y=nxt["demand_kw_forecast"],
                                 name="Next 24 h forecast", line=dict(color="#ff8c00", dash="dash")))
    fig.update_layout(yaxis_title="Demand (kW)", margin=dict(l=10, r=10, t=30, b=10),
                      height=380, legend=dict(orientation="h"))
    return fig


def _why_this(res):
    b, cdf = res["best"], res["candidates"]
    ok = cdf[cdf["feasible"] == True] if "feasible" in cdf else cdf.iloc[0:0]  # noqa: E712
    out = [f"**Why this design?** Bus {b['bus']} at {b['p_mw']:.2f} MW / {b['e_mwh']:.2f} MWh "
           f"scored highest for the **{res['objective']}** objective among "
           f"{len(ok)} feasible candidates (of {len(cdf)} tested)."]
    if b["peak_reduction_pct"] > 2 * max(b["loss_reduction_pct"], 0.1):
        out.append("Its value is dominated by **peak shaving** (import / demand-charge reduction), "
                   "not by loss reduction.")
    if b["min_v_pu"] - res["baseline"]["min_v_pu"] > 0.002:
        out.append("It also lifts the worst voltage slightly, because it sits near the weak part of the feeder.")
    else:
        out.append("Voltage barely improves — this battery is **not** a voltage-fix asset.")
    if len(ok) >= 2:
        alt = ok.iloc[1]
        out.append(f"Runner-up: bus {int(alt['bus'])}, {alt['p_mw']:.2f} MW / "
                   f"{alt['e_mwh']:.2f} MWh (NPV ₹{alt['npv_rs']:,.0f} vs ₹{b['npv_rs']:,.0f}) "
                   "— see the trade-off chart.")
    out.append("The search covered every non-substation bus; the answer is computed, not assumed.")
    return " ".join(out)


# ------------------------------------------------------------------- pages ----
def page_overview():
    st.header("Overview")
    df, net = st.session_state.df, st.session_state.net
    status, hint = _result_status()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Records", f"{len(df):,}")
    c2.metric("Coverage", f"{df['timestamp'].iloc[0]:%Y-%m-%d} → {df['timestamp'].iloc[-1]:%Y-%m-%d}")
    c3.metric("Network", net.get("name", "?"), f"{len(net['buses'])} buses · {len(net['lines'])} lines")
    c4.metric("Analysis status", status, hint)
    if st.session_state.data_label.lower().startswith("synthetic"):
        st.warning("⚠️ The current dataset is **SYNTHETIC demo data** generated by the engine "
                   "for demonstration and testing — it is not real-world measurements.")
    res = st.session_state.result
    if res is None:
        st.info("No analysis yet — go to **Optimise**, choose a day and an objective, and press Run.")
        return
    base = res["baseline"]
    st.subheader("Baseline (no BESS)")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Feeder losses", f"{base['losses_kwh']:,.0f} kWh/day")
    m2.metric("Peak import", f"{base['peak_import_kw']:,.0f} kW")
    m3.metric("Minimum voltage", f"{base['min_v_pu']:.3f} pu")
    m4.metric("Bus-hours below limit", f"{base['bus_hours_below_vmin']}")
    b = res["best"]
    st.subheader("Recommended BESS")
    if b:
        pb = b["payback_years"]
        st.success(f"**{b['p_mw']:.2f} MW / {b['e_mwh']:.2f} MWh at bus {b['bus']}** — "
                   f"peak −{b['peak_reduction_pct']:.1f}%, losses −{b['loss_reduction_pct']:.1f}%, "
                   f"NPV ₹{b['npv_rs'] / 1e7:.2f} crore, payback "
                   f"{f'{pb:.1f} years' if pb else 'not within project life'}.")
        st.caption("Full detail, schedule and trade-offs on the **Results** page.")
    else:
        st.error("No feasible candidate for the current inputs — see the Results page for reasons.")
    st.caption("Every figure on this page comes from the pandapower engine and the LP scheduler. "
               "Economic values rest on planning assumptions from engine/config.py.")


def page_dataset():
    st.header("Dataset Manager")
    st.caption("Upload, map, validate, edit, append or replace data. "
               "Nothing is overwritten without an explicit button press.")
    df = st.session_state.df

    st.subheader("Current dataset")
    lbl = st.radio("Data source label (shown on every result):",
                   ["Synthetic (clearly labelled demo data)",
                    "Real measurements (you take responsibility for provenance)"],
                   index=0 if st.session_state.data_label.lower().startswith("synthetic") else 1)
    st.session_state.data_label = lbl
    c1, c2, c3 = st.columns(3)
    c1.metric("Records", f"{len(df):,}")
    c2.metric("From", str(df["timestamp"].iloc[0]))
    c3.metric("To", str(df["timestamp"].iloc[-1]))
    st.dataframe(df.tail(200), use_container_width=True)
    st.download_button("Download current dataset (CSV)", df.to_csv(index=False).encode(),
                       file_name="dataset.csv", mime="text/csv")

    st.divider()
    st.subheader("Upload a new dataset (CSV or Excel)")
    up = st.file_uploader("File", type=["csv", "xlsx", "xls"], key="uploader")
    if up is not None:
        try:
            raw = (pd.read_csv(up) if str(up.name).lower().endswith(".csv")
                   else pd.read_excel(up))
            st.session_state.raw, st.session_state.raw_name = raw, up.name
        except Exception as e:
            st.error(f"Could not read the file: {e}")
    raw = st.session_state.raw
    if raw is not None:
        st.markdown(f"**Uploaded:** `{st.session_state.raw_name}` — {len(raw):,} rows")
        st.dataframe(raw.head(25), use_container_width=True)
        guess = guess_mapping(raw)
        cols = [NOT_MAPPED] + [str(c) for c in raw.columns]
        st.subheader("Map columns to the expected schema")
        cc = st.columns(3)
        mapping = {}
        for i, f in enumerate(CANONICAL_FIELDS):
            default = guess.get(f)
            idx = cols.index(str(default)) if default is not None and str(default) in cols else 0
            mapping[f] = cc[i % 3].selectbox(f"{f} — {CANONICAL_FIELDS[f]}", cols,
                                             index=idx, key=f"map_{f}")
        mode = st.radio("Apply as:", ["Replace the current dataset",
                                      "Append to the current dataset"])
        if st.button("Validate & apply mapping", type="primary"):
            sel = {f: s for f, s in mapping.items() if s != NOT_MAPPED}
            issues, out = validate(apply_mapping(raw, sel))
            st.session_state.issues = issues
            if out is None:
                st.error("Validation failed — nothing was applied (messages below).")
            elif mode.startswith("Append"):
                issues2, out2 = validate(pd.concat([df, out], ignore_index=True))
                st.session_state.issues = issues2
                if out2 is None:
                    st.error("Append rejected (e.g. duplicate timestamps). Current dataset unchanged.")
                else:
                    st.session_state.df = out2
                    st.success(f"Appended — dataset now has {len(out2):,} records.")
                    st.rerun()
            else:
                st.session_state.df = out
                st.success(f"Replaced — new dataset has {len(out):,} records.")
                st.rerun()
    if st.session_state.issues:
        st.subheader("Validation messages")
        for sev, msg in st.session_state.issues:
            (st.error if sev == "error" else st.warning if sev == "warning" else st.info)(
                f"{sev.upper()}: {msg}")

    st.divider()
    st.subheader("Edit records (first 200 rows)")
    edited = st.data_editor(df.head(200), num_rows="dynamic", key="editor_200")
    if st.button("Save edits to the first 200 rows"):
        issues, out = validate(pd.concat([edited, df.iloc[200:]], ignore_index=True))
        st.session_state.issues = issues
        if out is None:
            st.error("Edits rejected by validation — nothing was saved.")
        else:
            st.session_state.df = out
            st.success("Edits saved.")
            st.rerun()
    st.caption("For large datasets: download the CSV, edit offline, and re-upload above "
               "(Streamlit is not a spreadsheet).")


def page_network():
    st.header("Network Configuration")
    st.caption("Losses, voltages and line loading come from this network model — "
               "demand data alone cannot determine them.")
    name = st.selectbox("Built-in network", list_networks())
    if st.button("Load selected network"):
        st.session_state.net, st.session_state.net_name = get_network(name), name
        st.success(f"Loaded {name}.")
        st.rerun()
    up = st.file_uploader("…or upload a network JSON", type=["json"], key="net_up")
    if up is not None:
        try:
            d = load_network_json(io.StringIO(up.getvalue().decode()))
            st.session_state.net, st.session_state.net_name = d, d["name"]
            st.success(f"Loaded custom network '{d['name']}'.")
            st.rerun()
        except Exception as e:
            st.error(f"Invalid network file: {e}")
    net = st.session_state.net
    try:
        validate_network(net)
        st.success(f"✅ '{net['name']}' is valid and connected — {len(net['buses'])} buses, "
                   f"{len(net['lines'])} lines, {net['vn_kv']} kV, "
                   f"substation at bus {net['substation_bus']}.")
    except ValueError as e:
        st.error(f"❌ Invalid network: {e}")
    st.plotly_chart(fig_topology(net), use_container_width=True)
    lines_df, loads_df = network_frames(net)
    c1, c2 = st.columns(2)
    c1.subheader("Lines")
    c1.dataframe(lines_df, use_container_width=True)
    c2.subheader("Loads")
    c2.dataframe(loads_df, use_container_width=True)
    tot_p = sum(p for p, _ in net["loads"].values())
    st.caption(f"Total base load {tot_p:,.0f} kW. Hourly demand from the dataset is scaled onto "
               "these loads proportionally — a documented modelling assumption.")
    with st.expander("Edit the network (validated on apply)"):
        el = st.data_editor(lines_df, num_rows="dynamic", key="edit_lines")
        lo = st.data_editor(loads_df, num_rows="dynamic", key="edit_loads")
        if st.button("Apply network edits"):
            try:
                d = dict(net)
                d["lines"] = [tuple(r) for r in el.to_numpy()]
                d["loads"] = {int(r[0]): (float(r[1]), float(r[2])) for r in lo.to_numpy()}
                validate_network(d)
                st.session_state.net = d
                st.success("Applied and validated.")
                st.rerun()
            except Exception as e:
                st.error(f"Rejected: {e}")
    st.download_button("Download network JSON",
                       json.dumps(net, indent=2, default=str).encode(),
                       file_name="network.json", mime="application/json")


def page_optimise():
    st.header("BESS Optimisation")
    st.caption("Stage A: no-BESS baseline → Stages B/C: every candidate bus × every size → "
               "Stage D: LP schedule per candidate → Stage E: rank by your objective. "
               "Nothing is hardcoded.")
    df, net = st.session_state.df, st.session_state.net
    try:
        validate_network(net)
    except ValueError as e:
        st.error(f"Fix the network first: {e}")
        return

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Demand day to optimise")
        d0, d1 = df["timestamp"].min().date(), df["timestamp"].max().date()
        use_range = st.checkbox("Limit the analysis to a period", value=False)
        start = end = None
        if use_range:
            start = st.date_input("From", d0, min_value=d0, max_value=d1)
            end = st.date_input("To", d1, min_value=d0, max_value=d1)
        day_mode = st.selectbox("Profile", ["Average day (mean by hour)", "Peak day", "Specific date"])
        if day_mode == "Specific date":
            start = end = st.date_input("Date", d0, min_value=d0, max_value=d1)
        try:
            day = typical_day(df, mode="peak" if day_mode != "Average day (mean by hour)" else "mean",
                              start=start, end=end)
        except ValueError as e:
            st.error(f"Cannot build a 24-hour profile: {e}")
            return
        st.caption(f"24-h profile — peak {day['demand_kw'].max():,.0f} kW · "
                   f"mean {day['demand_kw'].mean():,.0f} kW")
        st.plotly_chart(fig_day_profile(day), use_container_width=True)
    with right:
        st.subheader("Objective & search space")
        objective = st.selectbox("Objective", ["cost", "losses", "voltage", "multi"])
        weights = None
        if objective == "multi":
            wa, wb, wc = st.columns(3)
            weights = {"losses": wa.slider("Losses", 0.0, 1.0, 0.34, 0.01),
                       "voltage": wb.slider("Voltage", 0.0, 1.0, 0.33, 0.01),
                       "cost": wc.slider("Cost", 0.0, 1.0, 0.33, 0.01)}
        p_txt = st.text_input("Power ratings to try (MW)", "0.5, 0.75, 1.0")
        d_txt = st.text_input("Discharge durations to try (hours)", "2, 4")
        cand = st.multiselect("Candidate buses (empty = all)",
                              [b for b in net["buses"] if b != net["substation_bus"]], default=[])
        st.caption("Tip: fewer ratings = faster. The 33-bus network with the full default grid "
                   "takes roughly 1–2 minutes; the 15-bus feeder is much quicker.")

    with st.expander("Battery settings"):
        eta_c = st.number_input("Charge efficiency", 0.50, 1.00, 0.95, 0.01)
        eta_d = st.number_input("Discharge efficiency", 0.50, 1.00, 0.95, 0.01)
        smin = st.number_input("Minimum SOC", 0.00, 0.90, 0.10, 0.05)
        smax = st.number_input("Maximum SOC", 0.10, 1.00, 0.95, 0.05)
        vmin = st.number_input("Voltage limit, min (pu)", 0.85, 1.00, 0.95, 0.01)
    with st.expander("Economics — planning assumptions (verify before presenting)"):
        cap_kwh = st.number_input("Capex (₹/kWh)", 0.0, 100000.0, 12000.0, 500.0)
        cap_kw = st.number_input("Capex (₹/kW)", 0.0, 100000.0, 4000.0, 250.0)
        dem = st.number_input("Demand charge (₹/kW/month)", 0.0, 5000.0, 400.0, 25.0)
        dr = st.number_input("Discount rate", 0.0, 0.30, 0.08, 0.01)
        life = st.number_input("Project life (years)", 1, 30, 12, 1)
        deg = st.number_input("Annual degradation", 0.0, 0.10, 0.02, 0.005)
        omf = st.number_input("O&M (fraction of capex / year)", 0.0, 0.20, 0.015, 0.005)
        flat = st.number_input("Flat tariff if the dataset has none (₹/kWh)", 0.0, 50.0, 7.0, 0.5)

    if st.button("Run optimisation", type="primary"):
        p_list, d_list = _floats(p_txt), _floats(d_txt)
        if not p_list or not d_list:
            st.error("Enter at least one power rating and one duration.")
            return
        cfg = replace(default_config(), v_min_pu=float(vmin),
                      battery=replace(BatteryConfig(), eta_charge=float(eta_c),
                                      eta_discharge=float(eta_d), soc_min=float(smin),
                                      soc_max=float(smax)),
                      econ=replace(EconomicsConfig(), capex_rs_per_kwh=float(cap_kwh),
                                   capex_rs_per_kw=float(cap_kw),
                                   demand_charge_rs_per_kw_month=float(dem),
                                   discount_rate=float(dr), project_life_years=int(life),
                                   annual_degradation=float(deg),
                                   fixed_om_fraction=float(omf), tariff_rs_per_kwh=float(flat)),
                      opt=replace(OptimizerConfig()))
        bar = st.progress(0.0, text="Running the no-BESS baseline…")
        try:
            res = run_optimisation(net, day, cfg, objective=objective,
                                   candidate_buses=cand or None, p_mw_list=p_list,
                                   duration_hours_list=d_list, weights=weights,
                                   progress=lambda fr, msg: bar.progress(fr, text=msg))
        except Exception as e:
            bar.empty()
            st.error(f"Optimisation failed: {e}")
            return
        bar.empty()
        st.session_state.result = res
        st.session_state.run_inputs = {"df_fp": dataset_fingerprint(df),
                                       "net_name": net.get("name"), "day": day, "cfg": cfg,
                                       "objective": objective, "weights": weights,
                                       "p_list": p_list, "d_list": d_list, "cand": cand}
        st.session_state.scenario = None
        if res["best"]:
            b = res["best"]
            st.success(f"Done. Best: **{b['p_mw']:.2f} MW / {b['e_mwh']:.2f} MWh at bus "
                       f"{b['bus']}** — open the Results page.")
        else:
            st.warning("Done, but no candidate passed every constraint — "
                       "see the Results page for rejection reasons.")


def page_results():
    res = st.session_state.result
    if res is None:
        st.info("Run the optimisation first (Optimise page).")
        return
    base, best = res["baseline"], res["best"]
    st.header(f"Results — objective: {res['objective']}")
    st.caption(f"Network {res['network']} · result fingerprint `{res['fingerprint']}` "
               "(same inputs → identical results, enforced by tests).")
    if best is None:
        st.error("No feasible candidate — every option violated a constraint. "
                 "The table below shows exactly why each was rejected.")
    else:
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Peak import", f"{best['peak_import_kw']:,.0f} kW",
                  f"−{best['peak_reduction_pct']:.1f}%")
        c2.metric("Feeder losses", f"{best['losses_kwh']:,.0f} kWh/d",
                  f"−{best['loss_reduction_pct']:.1f}%")
        c3.metric("Min voltage", f"{best['min_v_pu']:.3f} pu",
                  f"{best['min_v_pu'] - base['min_v_pu']:+.3f}")
        c4.metric("NPV", f"₹{best['npv_rs'] / 1e7:.2f} cr")
        pb = best["payback_years"]
        c5.metric("Payback", f"{pb:.1f} y" if pb else "n/a")
        st.markdown(_why_this(res))
    tabs = st.tabs(["Schedule", "Voltages", "Trade-offs", "All candidates", "Assumptions & limits"])
    with tabs[0]:
        if best:
            st.plotly_chart(fig_import(res), use_container_width=True)
            st.plotly_chart(fig_schedule(res), use_container_width=True)
            st.dataframe(pd.DataFrame(best["schedule"]), use_container_width=True)
        else:
            st.info("No feasible candidate.")
    with tabs[1]:
        st.plotly_chart(fig_voltage(res), use_container_width=True)
        st.caption(f"Baseline bus-hours below {res['v_min_pu']} pu: "
                   f"{base['bus_hours_below_vmin']}. A feasible BESS may never make this worse "
                   "— it is a hard constraint inside the optimiser.")
    with tabs[2]:
        f = fig_tradeoff(res)
        if f:
            st.plotly_chart(f, use_container_width=True)
        st.caption("Multi-objective honesty: the best-loss candidate is usually NOT the best-NPV "
                   "candidate. Use this chart to argue trade-offs instead of claiming one winner.")
    with tabs[3]:
        st.dataframe(res["candidates"], use_container_width=True)
        st.download_button("Download candidates CSV",
                           res["candidates"].to_csv(index=False).encode(), file_name="candidates.csv")
    with tabs[4]:
        st.subheader("Economic assumptions used")
        st.json(jsonable(res["econ"]))
        st.subheader("Battery settings used")
        st.json(jsonable(res["battery"]))
        st.warning("⚠️ Prices are planning assumptions (editable on the Optimise page). "
                   "Savings = typical day × 365. The LP dispatch sees loss-adjusted demand, not a "
                   "fully coupled power flow. Degradation affects economics only. "
                   "The bundled dataset is synthetic unless you uploaded real data.")


def page_forecast():
    st.header("Demand Forecasting")
    st.caption("Chronological train/test split — no shuffling, so future data never leaks into "
               "training. Model: histogram gradient boosting. Baseline: persistence (t = t−24 h).")
    df = st.session_state.df
    f = st.session_state.forecast
    if f is not None and f.get("ok"):
        if f["data_fingerprint"] != dataset_fingerprint(df):
            st.warning("⚠️ The dataset changed after this model was trained — "
                       "retrain before trusting the forecast.")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Model MAE", f"{f['model_mae_kw']:,.0f} kW")
        c2.metric("Persistence MAE", f"{f['persistence_mae_kw']:,.0f} kW",
                  f"{(1 - f['model_mae_kw'] / f['persistence_mae_kw']) * 100:+.0f}%")
        c3.metric("Model RMSE", f"{f['model_rmse_kw']:,.0f} kW")
        c4.metric("Persistence RMSE", f"{f['persistence_rmse_kw']:,.0f} kW")
        st.caption(f"Trained on {f['train_rows']:,} rows · tested on {f['test_rows']:,} rows "
                   f"({f['test_start']} → {f['test_end']}) · data version "
                   f"`{f['data_fingerprint']}` · model version `{f['model_version']}`")
        st.plotly_chart(fig_forecast(df), use_container_width=True)
    else:
        st.info("No trained model yet.")
    if st.button("Train / retrain the forecasting model", type="primary"):
        with st.spinner("Training on the full history…"):
            f = fit_and_compare(df)
        st.session_state.forecast = f
        if f.get("ok"):
            st.session_state.forecast_next = forecast_next_hours(
                df, f["model"], f["feature_columns"], 24)
            st.rerun()
        st.error(f["reason"])
    st.caption("Honest note: on synthetic data the only learnable structure is the seasonal "
               "pattern; on your real data, verify the model actually beats persistence "
               "before using forecasts in any decision.")


def page_scenario():
    st.header("Scenario Testing")
    st.caption("Change demand, line resistance or the voltage rule and re-run. The original "
               "result is kept separately — nothing is overwritten.")
    ri = st.session_state.run_inputs
    if st.session_state.result is None or ri is None:
        st.info("Run the base optimisation first (Optimise page).")
        return
    c1, c2, c3 = st.columns(3)
    dem_mult = c1.slider("Demand multiplier", 0.7, 1.3, 1.1, 0.05)
    r_mult = c2.slider("Line resistance multiplier", 1.0, 1.5, 1.2, 0.05)
    vmin_sc = c3.slider("Voltage limit (pu)", 0.90, 0.98, 0.95, 0.01)
    desc = f"demand ×{dem_mult:.2f}, line R ×{r_mult:.2f}, Vmin {vmin_sc:.2f} pu"
    if st.button(f"Run scenario: {desc}", type="primary"):
        cfg = replace(ri["cfg"], v_min_pu=float(vmin_sc))
        bar = st.progress(0.0, text="Running scenario…")
        try:
            res = run_optimisation(st.session_state.net, ri["day"], cfg,
                                   objective=ri["objective"], candidate_buses=ri["cand"] or None,
                                   p_mw_list=ri["p_list"], duration_hours_list=ri["d_list"],
                                   weights=ri["weights"], r_factor=float(r_mult),
                                   demand_scale=float(dem_mult),
                                   progress=lambda fr, msg: bar.progress(fr, text=msg))
        except Exception as e:
            bar.empty()
            st.error(f"Scenario failed: {e}")
            return
        bar.empty()
        st.session_state.scenario, st.session_state.scenario_desc = res, desc
    sc = st.session_state.scenario
    if sc is not None:
        b0, s0 = st.session_state.result["baseline"], st.session_state.result["best"]
        b1, s1 = sc["baseline"], sc["best"]
        st.subheader(f"Scenario: {st.session_state.scenario_desc}")
        rows = []
        for label, bb, sb in [("Base case", b0, s0), ("Scenario", b1, s1)]:
            rows.append({"Case": label,
                         "Losses (kWh/d)": round(bb["losses_kwh"]),
                         "Peak (kW)": round(bb["peak_import_kw"]),
                         "Min V (pu)": round(bb["min_v_pu"], 3),
                         "Best BESS": (f"{sb['p_mw']:.2f} MW / {sb['e_mwh']:.2f} MWh @ bus {sb['bus']}"
                                       if sb else "none feasible"),
                         "Best NPV (₹)": f"{sb['npv_rs']:,.0f}" if sb else "—"})
        st.table(pd.DataFrame(rows))
        st.caption(f"Separate fingerprints keep the cases independently reproducible — "
                   f"base `{st.session_state.result['fingerprint']}` vs "
                   f"scenario `{sc['fingerprint']}`.")
        if s1 is None and s0 is not None:
            st.warning("Under this scenario no candidate is feasible — a concrete example of "
                       "inputs changing the recommendation.")


def page_export():
    st.header("Export")
    res = st.session_state.result
    if res is None:
        st.info("Run the optimisation first.")
        return
    label = st.session_state.data_label
    report = build_report(res, label)
    summary = json.dumps(jsonable({k: v for k, v in res.items() if k != "candidates"}), indent=2)
    c1, c2 = st.columns(2)
    c1.download_button("report.md", report.encode(), file_name="bess_report.md")
    c1.download_button("candidates.csv", res["candidates"].to_csv(index=False).encode(),
                       file_name="candidates.csv")
    c2.download_button("summary.json", summary.encode(), file_name="summary.json")
    if res["best"]:
        c2.download_button("schedule_best.csv",
                           pd.DataFrame(res["best"]["schedule"]).to_csv(index=False).encode(),
                           file_name="schedule_best.csv")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("report.md", report)
        z.writestr("candidates.csv", res["candidates"].to_csv(index=False))
        if res["best"]:
            z.writestr("schedule_best.csv",
                       pd.DataFrame(res["best"]["schedule"]).to_csv(index=False))
        z.writestr("summary.json", summary)
        z.writestr("data_label.txt", label)
    st.download_button("⬇️ Download everything (zip)", buf.getvalue(),
                       file_name="bess_results.zip", mime="application/zip")
    st.caption("The zip holds the report, the full candidate table, the best schedule, the "
               "machine-readable summary and the data label — everything needed to reproduce the run.")


def main():
    _init()
    st.sidebar.title("🔋 SKIT007 BESS")
    page = st.sidebar.radio("Section", PAGES, label_visibility="collapsed")
    st.sidebar.divider()
    if st.session_state.data_label.lower().startswith("synthetic"):
        st.sidebar.warning("⚠️ Dataset: SYNTHETIC demo data — not real measurements.")
    st.sidebar.caption("Placement · Sizing · Energy management — computed by the engine, "
                       "never hardcoded.")
    {"Overview": page_overview, "Dataset Manager": page_dataset, "Network": page_network,
     "Optimise": page_optimise, "Results": page_results, "Forecasting": page_forecast,
     "Scenario Testing": page_scenario, "Export": page_export}[page]()


main()
