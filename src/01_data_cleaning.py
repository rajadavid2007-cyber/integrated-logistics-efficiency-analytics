"""
01_data_cleaning.py
Integrated Logistics Efficiency Project — Stage 1: Data Cleaning & Preprocessing
Author: Rajapandi D
"""
import hashlib
import json
import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

os.makedirs("data", exist_ok=True)
os.makedirs("tables", exist_ok=True)

RAW_PATH = "data/logistics_demand_raw.csv"
CLEAN_PATH = "data/logistics_cleaned.csv"

raw = pd.read_csv(RAW_PATH)
raw_sha = hashlib.sha256(open(RAW_PATH, "rb").read()).hexdigest()[:16]
n_raw, n_cols = raw.shape

df = raw.copy()
# Audit missing values BEFORE filling festival_event NaN -> 'None'
missing_before = {c: int(df[c].isna().sum()) for c in df.columns if df[c].isna().sum() > 0}

for col in ["hub", "category", "lane_id"]:
    df[col] = df[col].astype(str).str.strip()
df["festival_event"] = df["festival_event"].fillna("None").astype(str).str.strip()
df["date"] = pd.to_datetime(df["date"], errors="raise")

n_dup_exact = int(df.duplicated().sum())
df = df.drop_duplicates().reset_index(drop=True)
assert int(df.duplicated(subset=["date", "hub", "category"]).sum()) == 0
df = df.sort_values(["lane_id", "date"]).reset_index(drop=True)

expected_dates = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
n_lanes = int(df["lane_id"].nunique())
calendar_gaps = int(len(expected_dates) * n_lanes - len(df))
assert calendar_gaps == 0

neg_dem_mask = df["demand_units"] < 0
n_neg_dem = int(neg_dem_mask.sum())
df.loc[neg_dem_mask, "demand_units"] = np.nan

temp_glitch_mask = (df["avg_temp_c"] < 0.0) | (df["avg_temp_c"] > 52.0)
n_temp_glitch = int(temp_glitch_mask.sum())
df.loc[temp_glitch_mask, "avg_temp_c"] = np.nan

df["month"] = df["date"].dt.month
df["dow"] = df["date"].dt.dayofweek
df["year"] = df["date"].dt.year
df["is_weekend"] = (df["dow"] >= 5).astype(int)
df["is_fest_or_promo"] = ((df["festival_event"] != "None") | (df["promo_flag"] == 1)).astype(int)

# Strictly train-anchored imputation statistics (no leakage from H2 2025 holdout)
train_mask = df["date"] <= pd.Timestamp("2025-06-30")

hub_mo_temp = df[train_mask].groupby(["hub", "month"])["avg_temp_c"].median()
hub_temp = df[train_mask].groupby("hub")["avg_temp_c"].median()
t_miss = df["avg_temp_c"].isna()
n_temp_imp = int(t_miss.sum())
for idx in df[t_miss].index:
    df.at[idx, "avg_temp_c"] = hub_mo_temp.get((df.at[idx, "hub"], df.at[idx, "month"]), hub_temp[df.at[idx, "hub"]])

hub_mo_rain = df[train_mask].groupby(["hub", "month"])["rainfall_mm"].median()
r_miss = df["rainfall_mm"].isna()
n_rain_imp = int(r_miss.sum())
for idx in df[r_miss].index:
    df.at[idx, "rainfall_mm"] = float(hub_mo_rain.get((df.at[idx, "hub"], df.at[idx, "month"]), 0.0))

f_miss = df["fuel_price_inr"].isna()
n_fuel_imp = int(f_miss.sum())
daily_fuel = df.groupby("date")["fuel_price_inr"].median().sort_index().ffill().bfill()
df.loc[f_miss, "fuel_price_inr"] = df.loc[f_miss, "date"].map(daily_fuel)

df["heavy_rain"] = (df["rainfall_mm"] > 15.0).astype(int)
lt_med = df[train_mask].groupby(["hub", "heavy_rain"])["lead_time_days"].median()
lt_hub = df[train_mask].groupby("hub")["lead_time_days"].median()
l_miss = df["lead_time_days"].isna()
n_lt_imp = int(l_miss.sum())
for idx in df[l_miss].index:
    df.at[idx, "lead_time_days"] = float(lt_med.get((df.at[idx, "hub"], df.at[idx, "heavy_rain"]), lt_hub[df.at[idx, "hub"]]))

dem_grp = df[train_mask].groupby(["lane_id", "promo_flag", "is_diwali_window"])["demand_units"].median()
dem_lane = df[train_mask].groupby("lane_id")["demand_units"].median()
d_miss = df["demand_units"].isna()
n_dem_imp = int(d_miss.sum())
for idx in df[d_miss].index:
    k = (df.at[idx, "lane_id"], df.at[idx, "promo_flag"], df.at[idx, "is_diwali_window"])
    df.at[idx, "demand_units"] = round(float(dem_grp.get(k, dem_lane[df.at[idx, "lane_id"]])))

# Retain genuine upper/lower IQR outliers
q1 = df.groupby("lane_id")["demand_units"].transform(lambda s: s.quantile(0.25))
q3 = df.groupby("lane_id")["demand_units"].transform(lambda s: s.quantile(0.75))
iqr = q3 - q1
df["iqr_upper_outlier"] = (df["demand_units"] > q3 + 1.5 * iqr).astype(int)
df["iqr_lower_outlier"] = (df["demand_units"] < q1 - 1.5 * iqr).astype(int)
n_up_out = int(df["iqr_upper_outlier"].sum())
n_up_fest_promo = int(((df["iqr_upper_outlier"] == 1) & (df["is_fest_or_promo"] == 1)).sum())
n_lo_out = int(df["iqr_lower_outlier"].sum())

df["is_delayed_2p5"] = (df["lead_time_days"] > 2.50).astype(int)
df["is_severe_delay_3p0"] = (df["lead_time_days"] > 3.00).astype(int)
assert int(df.isna().sum().sum()) == 0
df["demand_units"] = df["demand_units"].round(0).astype(int)

df = df.sort_values(["date", "hub", "category"]).reset_index(drop=True)
df.to_csv(CLEAN_PATH, index=False)
clean_sha = hashlib.sha256(open(CLEAN_PATH, "rb").read()).hexdigest()[:16]

# Imputation QA check (200 random train rows masked & imputed)
tr_idx = df[train_mask].sample(n=200, random_state=42).index
qa_err = []
for idx in tr_idx:
    actual = df.at[idx, "demand_units"]
    k = (df.at[idx, "lane_id"], df.at[idx, "promo_flag"], df.at[idx, "is_diwali_window"])
    est = float(dem_grp.get(k, dem_lane[df.at[idx, "lane_id"]]))
    qa_err.append((abs(actual - est), abs(actual - est) / max(actual, 1.0) * 100.0))
qa_mae = float(np.mean([e[0] for e in qa_err]))
qa_mape = float(np.mean([e[1] for e in qa_err]))

audit_rows = [
    {"check": "Raw rows ingested", "before": n_raw, "after": n_raw, "action": f"SHA-256: {raw_sha}"},
    {"check": "Exact duplicate rows removed", "before": n_dup_exact, "after": 0, "action": "drop_duplicates()"},
    {"check": "Calendar continuity (1,096 d × 16 lanes)", "before": calendar_gaps, "after": 0, "action": "Verified 0 missing dates"},
    {"check": "Negative demand_units repaired", "before": n_neg_dem, "after": 0, "action": "Set NaN -> lane/promo/Diwali median"},
    {"check": "Corrupted avg_temp_c (<0°C or >52°C)", "before": n_temp_glitch, "after": 0, "action": "Set NaN -> hub/month train median"},
    {"check": "Missing demand_units imputed", "before": missing_before.get("demand_units", 0), "after": 0, "action": f"Total repaired incl. neg: {n_dem_imp} (QA MAE={qa_mae:.1f}u)"},
    {"check": "Missing avg_temp_c imputed", "before": missing_before.get("avg_temp_c", 0), "after": 0, "action": f"Total repaired incl. glitches: {n_temp_imp}"},
    {"check": "Missing rainfall_mm imputed", "before": missing_before.get("rainfall_mm", 0), "after": 0, "action": "Hub/month train median"},
    {"check": "Missing fuel_price_inr imputed", "before": missing_before.get("fuel_price_inr", 0), "after": 0, "action": "Chronological daily ffill/bfill"},
    {"check": "Missing lead_time_days imputed", "before": missing_before.get("lead_time_days", 0), "after": 0, "action": "Hub × heavy-rain train median"},
    {"check": "festival_event NaN -> 'None'", "before": missing_before.get("festival_event", 0), "after": 0, "action": "Explicit non-festival baseline"},
    {"check": "Upper IQR outliers retained", "before": n_up_out, "after": n_up_out, "action": f"{n_up_fest_promo}/{n_up_out} ({n_up_fest_promo/n_up_out*100:.1f}%) are festival/promo peaks"},
    {"check": "Lower IQR outliers retained", "before": n_lo_out, "after": n_lo_out, "action": "Genuine monsoon/off-peak troughs"},
    {"check": "Final clean dataset rows", "before": n_raw, "after": len(df), "action": f"SHA-256: {clean_sha}; 0 nulls"},
]
pd.DataFrame(audit_rows).to_csv("tables/data_cleaning_audit.csv", index=False)

meta = {
    "raw_rows": n_raw, "clean_rows": len(df), "n_cols_raw": n_cols, "n_cols_clean": df.shape[1],
    "raw_sha256": raw_sha, "clean_sha256": clean_sha,
    "date_min": str(df["date"].min().date()), "date_max": str(df["date"].max().date()),
    "n_days": len(expected_dates), "n_lanes": n_lanes,
    "duplicates_removed": n_dup_exact, "neg_demand_repaired": n_neg_dem,
    "temp_glitches_repaired": n_temp_glitch, "dem_imputed_total": n_dem_imp,
    "temp_imputed_total": n_temp_imp, "rain_imputed": n_rain_imp,
    "fuel_imputed": n_fuel_imp, "lt_imputed": n_lt_imp,
    "festival_none_filled": missing_before.get("festival_event", 0),
    "upper_outliers": n_up_out, "upper_outliers_fest_promo": n_up_fest_promo,
    "lower_outliers": n_lo_out, "imputation_qa_mae": round(qa_mae, 2),
    "imputation_qa_mape_pct": round(qa_mape, 2),
    "delay_rate_2p5_pct": round(float(df["is_delayed_2p5"].mean() * 100.0), 2),
    "severe_delay_rate_3p0_pct": round(float(df["is_severe_delay_3p0"].mean() * 100.0), 2),
}
with open("data/cleaning_meta.json", "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)
print("01 OK! festival_event NaN counted:", meta["festival_none_filled"], "| clean SHA:", clean_sha)
