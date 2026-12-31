"""
02_eda_diagnostics.py
Integrated Logistics Efficiency Project — Stage 2: EDA & Diagnostics
Author: Rajapandi D
"""
import json, os, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy import stats

os.makedirs("tables", exist_ok=True)
df = pd.read_csv("data/logistics_cleaned.csv", parse_dates=["date"])
df["festival_event"] = df["festival_event"].fillna("None")

hc = df.groupby(["hub", "category"]).agg(
    days=("demand_units", "count"),
    mean_demand=("demand_units", "mean"),
    median_demand=("demand_units", "median"),
    std_demand=("demand_units", "std"),
    max_demand=("demand_units", "max"),
    cv_pct=("demand_units", lambda s: s.std(ddof=1) / s.mean() * 100.0),
    mean_lt_d=("lead_time_days", "mean"),
    p95_lt_d=("lead_time_days", lambda s: np.percentile(s, 95)),
    delay_rate_pct=("is_delayed_2p5", lambda s: s.mean() * 100.0),
).reset_index()
rev_map = df.groupby(["hub", "category"]).apply(lambda g: (g["demand_units"] * g["unit_price_inr"]).sum() / 1e7)
hc["revenue_cr"] = [round(float(rev_map.loc[(r.hub, r.category)]), 2) for r in hc.itertuples()]
for col in ["mean_demand", "median_demand", "std_demand", "cv_pct", "mean_lt_d", "p95_lt_d", "delay_rate_pct"]:
    hc[col] = hc[col].round(2)
hc.to_csv("tables/eda_hub_category_summary.csv", index=False)

df_day = df.groupby(["date", "hub", "month"]).agg(
    rainfall_mm=("rainfall_mm", "first"), heavy_rain=("heavy_rain", "first"),
    port_congestion_idx=("port_congestion_idx", "first"),
    lead_time_days=("lead_time_days", "mean"), delay_rate=("is_delayed_2p5", "mean"),
).reset_index()
seas = df_day.groupby(["hub", "month"]).agg(
    mean_rain_mm=("rainfall_mm", "mean"),
    heavy_rain_prob_pct=("heavy_rain", lambda s: s.mean() * 100.0),
    mean_port_idx=("port_congestion_idx", "mean"),
    mean_lt_d=("lead_time_days", "mean"),
    delay_rate_pct=("delay_rate", lambda s: s.mean() * 100.0),
).round(2).reset_index()
seas.to_csv("tables/eda_seasonal_risk.csv", index=False)

corr_cols = ["demand_units", "unit_price_inr", "discount_pct", "avg_temp_c", "rainfall_mm", "fuel_price_inr", "port_congestion_idx", "lead_time_days", "is_delayed_2p5"]
corr = df[corr_cols].corr().round(4)
corr.to_csv("tables/eda_correlations.csv")

tests = []
lt_dry = df[df["heavy_rain"] == 0]["lead_time_days"]
lt_wet = df[df["heavy_rain"] == 1]["lead_time_days"]
_, p_lt = stats.mannwhitneyu(lt_wet, lt_dry, alternative="greater")
tests.append({"driver": "Heavy Rain (>15 mm) -> Lead Time", "group_a": f"Wet mean {lt_wet.mean():.2f}d (n={len(lt_wet)})", "group_b": f"Dry mean {lt_dry.mean():.2f}d (n={len(lt_dry)})", "effect": f"+{lt_wet.mean()-lt_dry.mean():.2f}d (+{(lt_wet.mean()/lt_dry.mean()-1)*100:.1f}%)", "p_value": "<1e-300" if p_lt < 1e-300 else f"{p_lt:.2e}"})
for grp_lbl, mask in [("Non-Pharma", df["category"] != "Pharma_ColdChain"), ("Pharma_ColdChain", df["category"] == "Pharma_ColdChain")]:
    d_wet, d_dry = df[mask & (df["heavy_rain"] == 1)]["demand_units"], df[mask & (df["heavy_rain"] == 0)]["demand_units"]
    _, p_d = stats.mannwhitneyu(d_wet, d_dry, alternative="two-sided")
    tests.append({"driver": f"Heavy Rain -> {grp_lbl} Demand", "group_a": f"Wet med {d_wet.median():.1f}u (n={len(d_wet)})", "group_b": f"Dry med {d_dry.median():.1f}u (n={len(d_dry)})", "effect": f"{(d_wet.median()/d_dry.median()-1)*100:+.1f}% median shift", "p_value": "<1e-300" if p_d < 1e-300 else f"{p_d:.2e}"})
for cat in sorted(df["category"].unique()):
    c_diw, c_nrm = df[(df["category"] == cat) & (df["is_diwali_window"] == 1)]["demand_units"], df[(df["category"] == cat) & (df["is_diwali_window"] == 0)]["demand_units"]
    _, p_f = stats.mannwhitneyu(c_diw, c_nrm, alternative="greater")
    tests.append({"driver": f"Diwali Window -> {cat}", "group_a": f"Diwali mean {c_diw.mean():.1f}u (n={len(c_diw)})", "group_b": f"Other mean {c_nrm.mean():.1f}u (n={len(c_nrm)})", "effect": f"+{(c_diw.mean()/c_nrm.mean()-1)*100:.1f}% surge", "p_value": "<1e-300" if p_f < 1e-300 else f"{p_f:.2e}"})
q75_p = float(df["port_congestion_idx"].quantile(0.75))
hi_p, lo_p = df[df["port_congestion_idx"] >= q75_p]["is_delayed_2p5"], df[df["port_congestion_idx"] < q75_p]["is_delayed_2p5"]
_, p_pc = stats.mannwhitneyu(hi_p, lo_p, alternative="greater")
tests.append({"driver": f"High Port Congestion (>={q75_p:.2f}) -> Delay >2.5d", "group_a": f"High {hi_p.mean()*100:.1f}% delayed", "group_b": f"Normal {lo_p.mean()*100:.1f}% delayed", "effect": f"{hi_p.mean()/max(lo_p.mean(),1e-6):.2f}× delay risk", "p_value": "<1e-300" if p_pc < 1e-300 else f"{p_pc:.2e}"})
pd.DataFrame(tests).to_csv("tables/eda_driver_tests.csv", index=False)

eda_meta = {
    "total_units_3yr": int(df["demand_units"].sum()),
    "total_revenue_cr_3yr": round(float((df["demand_units"] * df["unit_price_inr"]).sum() / 1e7), 2),
    "mean_daily_demand_lane": round(float(df["demand_units"].mean()), 2),
    "median_daily_demand_lane": round(float(df["demand_units"].median()), 2),
    "std_daily_demand_lane": round(float(df["demand_units"].std(ddof=1)), 2),
    "mean_lt_days": round(float(df["lead_time_days"].mean()), 3),
    "std_lt_days": round(float(df["lead_time_days"].std(ddof=1)), 3),
    "delay_rate_2p5_pct": round(float(df["is_delayed_2p5"].mean() * 100.0), 2),
    "rain_lt_r": float(corr.loc["rainfall_mm", "lead_time_days"]),
    "port_lt_r": float(corr.loc["port_congestion_idx", "lead_time_days"]),
    "fuel_mean": round(float(df["fuel_price_inr"].mean()), 2),
    "fuel_std": round(float(df["fuel_price_inr"].std(ddof=1)), 2),
    "fuel_min": round(float(df["fuel_price_inr"].min()), 2),
    "fuel_max": round(float(df["fuel_price_inr"].max()), 2),
    "mumbai_jul_sep_rain_pct": round(float(seas[(seas["hub"]=="Mumbai_West")&(seas["month"].isin([7,8,9]))]["heavy_rain_prob_pct"].mean()), 1),
    "chennai_oct_dec_rain_pct": round(float(seas[(seas["hub"]=="Chennai_South")&(seas["month"].isin([10,11,12]))]["heavy_rain_prob_pct"].mean()), 1),
}
with open("data/eda_meta.json", "w", encoding="utf-8") as f:
    json.dump(eda_meta, f, indent=2)
print("02 OK!")
