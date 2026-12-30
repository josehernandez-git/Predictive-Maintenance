"""Streamlit dashboard: `streamlit run app.py`. Reads the saved results, so no build is needed."""
import json

import duckdb
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from pdm import models, policy, scheduling
from pdm.config import HORIZON, LEAD_TIME, PLANNED_COST, RESULTS, RUL_CAP, SENSOR_NAMES, SUBSETS, UNPLANNED_COST

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#8a8a8a"
st.set_page_config(page_title="Engine predictive maintenance", layout="wide")


@st.cache_data
def query(sql, params=()):
    """SQL over the saved result files: `predictions` and `drift` are parquet views."""
    with duckdb.connect() as con:
        for t in ("predictions", "drift"):
            con.execute(f"CREATE VIEW {t} AS SELECT * FROM read_parquet('{(RESULTS / t).as_posix()}.parquet')")
        return con.execute(sql, list(params)).df()


def style(fig, x, y, height=320):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), hovermode="x unified",
                      legend=dict(orientation="h", y=1.12, x=0))
    fig.update_xaxes(title=x, showgrid=False)
    fig.update_yaxes(title=y, rangemode="tozero", gridcolor="rgba(128,128,128,0.2)")
    return fig


M = json.loads((RESULTS / "metrics.json").read_text())
st.title("Engine predictive maintenance")
st.caption("Data: NASA C-MAPSS, a public set of simulated turbofan engines. One cycle is one flight. Dollar costs are assumptions.")
fleet_tab, engine_tab, shop_tab, cost_tab, results_tab = st.tabs(["Fleet", "Engine", "Shop schedule", "Policy costs", "Model results"])

fleet = query("""
    SELECT * FROM predictions WHERE split = 'test'
    QUALIFY row_number() OVER (PARTITION BY subset, unit ORDER BY cycle DESC) = 1""")
fleet["action"] = np.select(
    [fleet.pred <= fleet.alert_threshold, (fleet.lo <= fleet.alert_threshold) | (fleet.t2 > 1)],
    ["1 Schedule now", "2 Inspect"], "3 Keep flying")

with fleet_tab:
    pick = st.multiselect("Engine group", SUBSETS, default=SUBSETS)
    f = fleet[fleet.subset.isin(pick)]
    a, b, c, d = st.columns(4)
    a.metric("Engines", len(f))
    b.metric("Schedule now", int(f.action.str.startswith("1").sum()))
    c.metric("Inspect", int(f.action.str.startswith("2").sum()))
    d.metric("Keep flying", int(f.action.str.startswith("3").sum()))
    st.markdown(f"**Schedule now**: predicted life is at or below the alert threshold. **Inspect**: the low end of the "
                f"interval is below it, or the sensors have drifted out of their normal range.")
    show = f.sort_values(["action", "pred"]).assign(p_fail=lambda x: 100 * x.p_fail)[
        ["action", "subset", "unit", "cycle", "pred", "lo", "hi", "p_fail", "t2"]]
    st.dataframe(show, hide_index=True, width="stretch", height=460, column_config={
        "action": "Action", "subset": "Group", "unit": "Engine", "cycle": "Cycles flown",
        "pred": st.column_config.NumberColumn("Predicted cycles left", format="%.0f"),
        "lo": st.column_config.NumberColumn("Low", format="%.0f"), "hi": st.column_config.NumberColumn("High", format="%.0f"),
        "p_fail": st.column_config.NumberColumn(f"Chance of failure in {HORIZON} cycles", format="%.0f%%"),
        "t2": st.column_config.NumberColumn("Drift (1 = limit)", format="%.1f")})

with engine_tab:
    left, right = st.columns(2)
    s = left.selectbox("Group", SUBSETS)
    ids = fleet[fleet.subset == s].sort_values("pred").unit.tolist()
    u = right.selectbox("Engine (shortest predicted life first)", ids)
    e = query("SELECT * FROM predictions WHERE split='test' AND subset=? AND unit=? ORDER BY cycle", (s, int(u)))
    now = e.iloc[-1]
    st.markdown(f"At cycle {now.cycle:.0f}, the model predicts **{now.pred:.0f} cycles left** "
                f"({now.lo:.0f} to {now.hi:.0f}). The true answer was {now.rul:.0f}. "
                f"Predictions stop at {RUL_CAP}, because a healthy engine shows no wear to measure.")
    fig = go.Figure()
    fig.add_scatter(x=e.cycle, y=e.hi, line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=e.cycle, y=e.lo, fill="tonexty", fillcolor="rgba(37,125,224,0.18)", line=dict(width=0), name="90% interval", hoverinfo="skip")
    fig.add_scatter(x=e.cycle, y=e.pred, line=dict(color=BLUE, width=2), name="Predicted", hovertemplate="%{y:.0f}")
    fig.add_scatter(x=e.cycle, y=e.rul, line=dict(color=ORANGE, width=2, dash="dash"), name="Actual", hovertemplate="%{y:.0f}")
    fig.add_hline(y=now.alert_threshold, line=dict(color=GRAY, width=1), annotation_text="Alert threshold")
    st.plotly_chart(style(fig, "Cycles flown", "Cycles left"), width="stretch")
    z = query("SELECT sensor, drift_sd FROM drift WHERE subset=? AND unit=? ORDER BY abs(drift_sd) DESC LIMIT 6", (s, int(u)))
    z["name"] = z.sensor.map(SENSOR_NAMES)
    st.markdown("**What changed:** the six sensors furthest from this engine's own starting point.")
    fig = go.Figure(go.Bar(y=z.name, x=z.drift_sd, orientation="h", width=0.5, marker_color=BLUE,
                           text=[f"{v:+.1f}" for v in z.drift_sd], textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}: %{x:+.1f}<extra></extra>"))
    fig = style(fig, "Drift, in healthy standard deviations", None, 280)
    fig.update_layout(hovermode="closest", margin=dict(l=10, r=50))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    st.plotly_chart(fig, width="stretch")
    fig = go.Figure(go.Scatter(x=e.cycle, y=e.t2, line=dict(color=BLUE, width=2), hovertemplate="%{y:.2f}"))
    fig.add_hline(y=1, line=dict(color=GRAY, width=1), annotation_text="Alarm limit")
    st.plotly_chart(style(fig, "Cycles flown", "Sensor drift (1 = limit)", 240), width="stretch")

with shop_tab:
    a, b = st.columns(2)
    g = a.selectbox("Fleet", SUBSETS, key="shopfleet")
    slots = b.slider(f"Shop openings every {scheduling.PERIOD} cycles", 1, 6, 2)
    f = fleet[fleet.subset == g].reset_index(drop=True)
    dev = query("SELECT unit, cycle, rul, pred FROM predictions WHERE role = 'dev' AND subset = ?", (g,))
    draws = models.life_draws(models.error_table(models.y_reg(dev), dev.pred), f.pred)
    value = PLANNED_COST / dev.groupby("unit").cycle.max().mean()
    visits = np.repeat(np.unique(scheduling.VISITS), slots)
    t = scheduling.optimize(draws, value, visits)
    booked = np.isfinite(t)
    a, b, c = st.columns(3)
    a.metric("Engines", len(f))
    b.metric("Visits booked", int(booked.sum()))
    c.metric("Openings", len(visits))
    st.markdown("The optimizer weighs the risk of failing before a slot against the life lost by going in early, and gives "
                "each opening to the engine where it saves the most. An engine expected to fail before its first possible slot is "
                "marked **Ground now**, because no opening can save it.")
    doomed = (draws <= visits.min()).mean(1) > 0.5
    plan = f.assign(plan=np.where(booked, [f"Visit in {v:.0f} cycles" if np.isfinite(v) else "" for v in t],
                                  np.where(doomed, "Ground now", "No visit in this plan")),
                    when=np.where(booked, t, np.where(doomed, -1, 999)),
                    risk=100 * (draws <= np.where(booked, t, scheduling.END)[:, None]).mean(1)).sort_values(["when", "pred"])
    st.dataframe(plan[["plan", "unit", "pred", "risk"]], hide_index=True, width="stretch", height=420, column_config={
        "plan": "Plan", "unit": "Engine", "pred": st.column_config.NumberColumn("Predicted cycles left", format="%.0f"),
        "risk": st.column_config.NumberColumn("Chance of failing before the visit or the end of the plan", format="%.0f%%")})

with cost_tab:
    st.markdown("Each policy is replayed on 213 engines that were kept out of tuning. When you move a slider, both "
                "policies are tuned again on the other engines, then replayed.")
    a, b, c = st.columns(3)
    planned = a.slider("Planned shop visit ($)", 25_000, 500_000, PLANNED_COST, 25_000)
    unplanned = b.slider("In-service failure ($)", 50_000, 2_000_000, UNPLANNED_COST, 50_000)
    lead = c.slider("Cycles from alert to shop visit", 0, 30, LEAD_TIME)

    @st.cache_data
    def replay(planned, unplanned, lead):
        p = query("SELECT subset, unit, cycle, role, pred FROM predictions WHERE split='train' ORDER BY subset, unit, cycle")
        out = {}
        for _, g in p.groupby("subset"):
            dev, hold = g[g.role == "dev"], g[g.role == "holdout"]
            t, age = policy.tune(dev, dev.pred, planned, unplanned, lead)
            for k, o in policy.policies(hold, hold.pred, t, age, lead).items():
                out.setdefault(k, []).append(o)
        names = {"run_to_failure": "Run to failure", "fixed_interval": "Fixed interval",
                 "predictive": "Predictive", "perfect_foresight": "Perfect foresight"}
        rows = []
        for k, v in out.items():
            o = pd.concat(v, ignore_index=True)
            rows.append({"Policy": names[k], "Cost per 1,000 cycles": policy.rate(o, planned, unplanned),
                         "In-service failures": int((~o.planned).sum()),
                         "Life used (%)": 100 * o.used.sum() / o.life.sum()})
        return pd.DataFrame(rows)

    r = replay(planned, unplanned, lead)
    fig = go.Figure(go.Bar(y=r.Policy, x=r["Cost per 1,000 cycles"], orientation="h", marker_color=BLUE, width=0.5,
                           text=[f"${v / 1000:,.0f}k" for v in r["Cost per 1,000 cycles"]], textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}: $%{x:,.0f}<extra></extra>"))
    fig = style(fig, "Cost per 1,000 cycles ($)", None, 260)
    fig.update_layout(hovermode="closest", margin=dict(r=70))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    st.plotly_chart(fig, width="stretch")
    st.dataframe(r, hide_index=True, width="stretch", column_config={
        "Cost per 1,000 cycles": st.column_config.NumberColumn(format="dollar", step=1),
        "Life used (%)": st.column_config.NumberColumn(format="%.0f%%")})

with results_tab:
    O = M["overall"]
    n = sum(M[s]["test"]["engines"] for s in SUBSETS)
    a, b, c = st.columns(3)
    a.metric(f"Failures within {HORIZON} cycles caught", f"{O['test_caught']} of {O['test_failing_within_30']}")
    b.metric("Alerts that were right", f"{O['test_caught']} of {O['test_flagged']}")
    c.metric("Interval coverage (target 90%)", f"{100 * O['interval_coverage']:.0f}%")
    st.markdown(f"Measured on NASA's {n} official test engines, which were not used for tuning.")
    st.dataframe(pd.DataFrame([{"Group": s, "Engines": M[s]["test"]["engines"], "Typical error (RMSE)": M[s]["test"]["rmse"],
                                f"RMSE, life capped at {RUL_CAP}": M[s]["test"]["rmse_capped"],
                                "RMSE, guessing the average": M[s]["test"]["rmse_guess_mean"],
                                "NASA score": M[s]["test"]["nasa_score"]} for s in SUBSETS]).round(1),
                 hide_index=True, width="stretch")
    fig = go.Figure()
    fig.add_scatter(x=fleet.rul, y=fleet.pred, mode="markers", marker=dict(color=BLUE, size=8, opacity=0.5, line=dict(color="white", width=1)),
                    name="Engine", customdata=fleet[["subset", "unit"]], hovertemplate="%{customdata[0]} engine %{customdata[1]}: actual %{x}, predicted %{y:.0f}<extra></extra>")
    fig.add_scatter(x=[0, RUL_CAP, fleet.rul.max()], y=[0, RUL_CAP, RUL_CAP], mode="lines", line=dict(color=GRAY, width=1.5), name="Perfect (capped)", hoverinfo="skip")
    fig = style(fig, "Actual cycles left", "Predicted cycles left", 420)
    fig.update_layout(hovermode="closest")
    st.plotly_chart(fig, width="stretch")
