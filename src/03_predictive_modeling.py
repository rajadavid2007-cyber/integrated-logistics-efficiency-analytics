import os
os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
"""
03_predictive_modeling.py
Integrated Logistics Efficiency Project — Stage 3: Dual Predictive Modeling
Author: Rajapandi D

Builds TWO connected ML tracks using a strict chronological split:
  Train:        2023-01-01 to 2025-06-30 (after 28-day lag warm-up)
  Holdout Test: 2025-07-01 to 2025-12-31 (184 days x 16 lanes = 2,944 rows)

  Track A — Daily Demand Forecasting (5 models):
    Naive_Lag7, Ridge_Linear, RandomForest, HistGBR_L2, HistGBR_Qopt
    (cost-weighted asymmetric quantile q* = cu / (cu + co) per product category)

  Track B — Shipment Delay Risk (>2.50d) & Continuous Lead-Time Prediction:
    LogReg_Balanced, RandomForest_Clf, HistGBR_Clf + HistGBR Lead-Time Regressor
"""
import json
import os
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

t0 = time.time()
os.makedirs("data", exist_ok=True)
os.makedirs("tables", exist_ok=True)

df = pd.read_csv("data/logistics_cleaned.csv", parse_dates=["date"])
df["festival_event"] = df["festival_event"].fillna("None")
w4_cfg = json.load(open("data/network_config.json", encoding="utf-8"))

cu_map, co_map, q_map = {}, {}, {}
for cat, pr in w4_cfg["products"].items():
    cu_map[cat] = float(pr["cu_inr"])
    co_map[cat] = float(pr["co_inr"])
    q_map[cat] = round(cu_map[cat] / (cu_map[cat] + co_map[cat]), 4)

# Strictly causal lags & rolling statistics (shift >= 1)
df = df.sort_values(["lane_id", "date"]).reset_index(drop=True)
grp = df.groupby("lane_id")["demand_units"]
for lg in [1, 7, 14, 28]:
    df[f"lag_{lg}"] = grp.shift(lg)
df["roll_mean_7"]  = grp.transform(lambda s: s.shift(1).rolling(7).mean())
df["roll_std_7"]   = grp.transform(lambda s: s.shift(1).rolling(7).std(ddof=1))
df["roll_mean_28"] = grp.transform(lambda s: s.shift(1).rolling(28).mean())
df["roll_med_14"]  = grp.transform(lambda s: s.shift(1).rolling(14).median())

doy = df["date"].dt.dayofyear
df["dow_sin"] = np.sin(2.0 * np.pi * df["dow"] / 7.0)
df["dow_cos"] = np.cos(2.0 * np.pi * df["dow"] / 7.0)
df["doy_sin"] = np.sin(2.0 * np.pi * doy / 365.25)
df["doy_cos"] = np.cos(2.0 * np.pi * doy / 365.25)
df["rain_x_pharma"] = df["rainfall_mm"] * (df["category"] == "Pharma_ColdChain").astype(float)

df_m = df.dropna(subset=["lag_28", "roll_mean_28"]).copy().reset_index(drop=True)
split_dt = pd.Timestamp("2025-07-01")
tr = df_m[df_m["date"] < split_dt].copy().reset_index(drop=True)
te = df_m[df_m["date"] >= split_dt].copy().reset_index(drop=True)
assert len(te) == 184 * 16

# ==============================================================================
# TRACK A: Demand Forecasting (5 Models)
# ==============================================================================
cat_cols_a = ["hub", "category", "festival_event"]
num_cols_a = [
    "unit_price_inr", "promo_flag", "discount_pct", "price_index",
    "avg_temp_c", "rainfall_mm", "heavy_rain", "fuel_price_inr",
    "port_congestion_idx", "is_diwali_window", "signed_days_diwali", "is_pongal",
    "month", "dow", "is_weekend", "dow_sin", "dow_cos", "doy_sin", "doy_cos",
    "lag_1", "lag_7", "lag_14", "lag_28",
    "roll_mean_7", "roll_std_7", "roll_mean_28", "roll_med_14", "rain_x_pharma",
]
feat_a = cat_cols_a + num_cols_a
y_tr = tr["demand_units"].values.astype(float)
y_te = te["demand_units"].values.astype(float)

pre_ohe_sc = ColumnTransformer([
    ("num", StandardScaler(), num_cols_a),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols_a),
])
pre_hgb = ColumnTransformer([
    ("num", "passthrough", num_cols_a),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols_a),
])

preds_dem = {"Naive_Lag7": te["lag_7"].values.astype(float)}

ridge = Pipeline([("pre", pre_ohe_sc), ("m", Ridge(alpha=5.0))])
ridge.fit(tr[feat_a], y_tr)
preds_dem["Ridge_Linear"] = np.clip(ridge.predict(te[feat_a]), 1.0, None)

rf_reg = Pipeline([
    ("pre", pre_hgb),
    ("m", RandomForestRegressor(n_estimators=50, max_depth=12, min_samples_leaf=5, n_jobs=1, random_state=42)),
])
rf_reg.fit(tr[feat_a], y_tr)
preds_dem["RandomForest"] = np.clip(rf_reg.predict(te[feat_a]), 1.0, None)

hgb_reg = Pipeline([
    ("pre", pre_hgb),
    ("m", HistGradientBoostingRegressor(
        loss="squared_error", learning_rate=0.055, max_iter=160,
        max_leaf_nodes=35, min_samples_leaf=18, l2_regularization=1.2, random_state=42
    )),
])
hgb_reg.fit(tr[feat_a], y_tr)
preds_dem["HistGBR_L2"] = np.clip(hgb_reg.predict(te[feat_a]), 1.0, None)

# Asymmetric cost-weighted quantile HistGBR fit per category at q* = cu / (cu + co)
q_pred_arr = np.zeros(len(te))
for cat, q_star in q_map.items():
    m_tr = (tr["category"] == cat).values
    m_te = (te["category"] == cat).values
    q_pipe = Pipeline([
        ("pre", ColumnTransformer([
            ("num", "passthrough", num_cols_a),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["hub", "festival_event"]),
        ])),
        ("m", HistGradientBoostingRegressor(
            loss="quantile", quantile=q_star, learning_rate=0.06, max_iter=130,
            max_leaf_nodes=27, min_samples_leaf=16, l2_regularization=1.5, random_state=42
        )),
    ])
    q_pipe.fit(tr.loc[m_tr, feat_a], y_tr[m_tr])
    q_pred_arr[m_te] = np.clip(q_pipe.predict(te.loc[m_te, feat_a]), 1.0, None)
preds_dem["HistGBR_Qopt"] = q_pred_arr

cu_te = te["category"].map(cu_map).values
co_te = te["category"].map(co_map).values

dem_rows = []
for mname, pr in preds_dem.items():
    err = y_te - pr
    nv_cost_lakh = float(np.sum(np.where(err > 0, err * cu_te, (-err) * co_te)) / 1e5)
    dem_rows.append({
        "model": mname,
        "MAE_units": round(float(mean_absolute_error(y_te, pr)), 2),
        "RMSE_units": round(float(np.sqrt(mean_squared_error(y_te, pr))), 2),
        "MAPE_pct": round(float(np.mean(np.abs(err) / np.maximum(y_te, 1.0)) * 100.0), 2),
        "WAPE_pct": round(float(np.sum(np.abs(err)) / np.sum(y_te) * 100.0), 2),
        "R2": round(float(r2_score(y_te, pr)), 4),
        "bias_units": round(float(np.mean(err)), 2),
        "newsvendor_cost_lakh": round(nv_cost_lakh, 2),
    })
df_dem_cmp = pd.DataFrame(dem_rows)
df_dem_cmp.to_csv("tables/ml_demand_model_comparison.csv", index=False)

cat_rows = []
for cat in sorted(te["category"].unique()):
    mk = (te["category"] == cat).values
    def nv(p_arr):
        e = y_te[mk] - p_arr[mk]
        return float(np.sum(np.where(e > 0, e * cu_te[mk], (-e) * co_te[mk])) / 1e5)
    p_h = preds_dem["HistGBR_L2"][mk]
    cat_rows.append({
        "category": cat, "q_star": q_map[cat], "cu_inr": cu_map[cat], "co_inr": co_map[cat],
        "hgb_MAE": round(float(mean_absolute_error(y_te[mk], p_h)), 2),
        "hgb_MAPE_pct": round(float(np.mean(np.abs(y_te[mk] - p_h) / np.maximum(y_te[mk], 1.0)) * 100.0), 2),
        "hgb_R2": round(float(r2_score(y_te[mk], p_h)), 4),
        "nv_naive_lakh": round(nv(preds_dem["Naive_Lag7"]), 2),
        "nv_hgb_lakh": round(nv(preds_dem["HistGBR_L2"]), 2),
        "nv_qopt_lakh": round(nv(preds_dem["HistGBR_Qopt"]), 2),
    })
pd.DataFrame(cat_rows).to_csv("tables/ml_demand_by_category.csv", index=False)

# ==============================================================================
# TRACK B: Delay Risk Classification (>2.50d) & Lead-Time Regression
# ==============================================================================
cat_cols_b = ["hub", "category", "festival_event"]
num_cols_b = [
    "rainfall_mm", "heavy_rain", "port_congestion_idx", "avg_temp_c",
    "fuel_price_inr", "month", "dow", "is_weekend", "is_diwali_window", "promo_flag",
]
feat_b = cat_cols_b + num_cols_b
yb_tr = tr["is_delayed_2p5"].values.astype(int)
yb_te = te["is_delayed_2p5"].values.astype(int)
ylt_tr = tr["lead_time_days"].values.astype(float)
ylt_te = te["lead_time_days"].values.astype(float)

pre_b_sc = ColumnTransformer([
    ("num", StandardScaler(), num_cols_b),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols_b),
])
pre_b_hgb = ColumnTransformer([
    ("num", "passthrough", num_cols_b),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols_b),
])

clf_models = {
    "LogReg_Balanced": Pipeline([("pre", pre_b_sc), ("m", LogisticRegression(C=1.0, max_iter=500, class_weight="balanced"))]),
    "RandomForest_Clf": Pipeline([("pre", pre_b_hgb), ("m", RandomForestClassifier(n_estimators=60, max_depth=10, min_samples_leaf=8, n_jobs=1, random_state=42))]),
    "HistGBR_Clf": Pipeline([("pre", pre_b_hgb), ("m", HistGradientBoostingClassifier(learning_rate=0.05, max_iter=120, max_leaf_nodes=25, min_samples_leaf=25, l2_regularization=1.5, random_state=42))]),
}

clf_rows, roc_store, probs_store = [], {}, {}
for cname, pipe in clf_models.items():
    pipe.fit(tr[feat_b], yb_tr)
    prob = pipe.predict_proba(te[feat_b])[:, 1]
    pred_bin = (prob >= 0.50).astype(int)
    probs_store[cname] = prob
    fpr, tpr, _ = roc_curve(yb_te, prob)
    idx_roc = np.linspace(0, len(fpr) - 1, min(120, len(fpr))).astype(int)
    roc_store[cname] = {"fpr": [round(float(x), 4) for x in fpr[idx_roc]], "tpr": [round(float(x), 4) for x in tpr[idx_roc]]}
    clf_rows.append({
        "model": cname,
        "ROC_AUC": round(float(roc_auc_score(yb_te, prob)), 4),
        "PR_AUC": round(float(average_precision_score(yb_te, prob)), 4),
        "F1": round(float(f1_score(yb_te, pred_bin)), 4),
        "Precision": round(float(precision_score(yb_te, pred_bin)), 4),
        "Recall": round(float(recall_score(yb_te, pred_bin)), 4),
        "Brier": round(float(brier_score_loss(yb_te, prob)), 4),
    })

lt_reg = Pipeline([
    ("pre", pre_b_hgb),
    ("m", HistGradientBoostingRegressor(learning_rate=0.05, max_iter=120, max_leaf_nodes=27, min_samples_leaf=22, l2_regularization=1.2, random_state=42)),
])
lt_reg.fit(tr[feat_b], ylt_tr)
pred_lt_te = np.clip(lt_reg.predict(te[feat_b]), 1.0, 10.0)
lt_mae = float(mean_absolute_error(ylt_te, pred_lt_te))
lt_rmse = float(np.sqrt(mean_squared_error(ylt_te, pred_lt_te)))
lt_r2 = float(r2_score(ylt_te, pred_lt_te))

pd.DataFrame(clf_rows).to_csv("tables/ml_delay_model_comparison.csv", index=False)
with open("data/ml_roc_curves.json", "w", encoding="utf-8") as f:
    json.dump({
        "roc": roc_store,
        "train_rows": len(tr), "test_rows": len(te),
        "lt_reg": {"MAE": round(lt_mae, 3), "RMSE": round(lt_rmse, 3), "R2": round(lt_r2, 4), "test_delay_rate_pct": round(float(yb_te.mean() * 100.0), 2)},
        "q_map": q_map,
    }, f, indent=2)

# Fast permutation importances on H2 test (n_repeats=3, n_jobs=1, sample 1,500)
sub_i = np.random.default_rng(42).choice(len(te), size=min(1000, len(te)), replace=False)
pi_dem = permutation_importance(hgb_reg, te.iloc[sub_i][feat_a], y_te[sub_i], n_repeats=2, random_state=42, scoring="neg_mean_absolute_error", n_jobs=1)
pi_dly = permutation_importance(clf_models["HistGBR_Clf"], te.iloc[sub_i][feat_b], yb_te[sub_i], n_repeats=2, random_state=42, scoring="roc_auc", n_jobs=1)

imp_rows = []
for f_name, m_val in zip(feat_a, pi_dem.importances_mean):
    imp_rows.append({"track": "Demand_HistGBR_L2", "feature": f_name, "importance": round(float(m_val), 4)})
for f_name, m_val in zip(feat_b, pi_dly.importances_mean):
    imp_rows.append({"track": "Delay_HistGBR_Clf", "feature": f_name, "importance": round(float(m_val), 4)})
pd.DataFrame(imp_rows).to_csv("tables/ml_feature_importance.csv", index=False)

out_cols = [
    "date", "hub", "category", "lane_id", "demand_units", "unit_price_inr",
    "rainfall_mm", "heavy_rain", "port_congestion_idx", "fuel_price_inr",
    "festival_event", "is_diwali_window", "lead_time_days", "is_delayed_2p5",
]
hold = te[out_cols].copy()
hold["pred_naive"]      = np.round(preds_dem["Naive_Lag7"], 2)
hold["pred_ridge"]      = np.round(preds_dem["Ridge_Linear"], 2)
hold["pred_rf"]         = np.round(preds_dem["RandomForest"], 2)
hold["pred_hgb"]        = np.round(preds_dem["HistGBR_L2"], 2)
hold["pred_qopt"]       = np.round(preds_dem["HistGBR_Qopt"], 2)
hold["pred_delay_prob"] = np.round(probs_store["HistGBR_Clf"], 4)
hold["pred_lead_time"]  = np.round(pred_lt_te, 3)
hold.to_csv("data/holdout_dual_ml_preds.csv", index=False)

print(f"03_predictive_modeling.py completed in {time.time() - t0:.1f}s! (train={len(tr)}, test={len(te)})")
print("\n--- Track A: Demand Forecasting (H2 2025 Holdout, n=2,944) ---")
print(df_dem_cmp.to_string(index=False))
print("\n--- Track A: By Category ---")
print(pd.DataFrame(cat_rows).to_string(index=False))
print("\n--- Track B: Delay Risk Classifier (>2.50d) ---")
print(pd.DataFrame(clf_rows).to_string(index=False))
print(f"Lead-Time HistGBR: MAE={lt_mae:.3f}d | RMSE={lt_rmse:.3f}d | R2={lt_r2:.4f} | test_delay_rate={yb_te.mean()*100:.2f}%")
print("\nTop 6 Demand Features (Perm MAE):")
print(pd.DataFrame(imp_rows).query("track=='Demand_HistGBR_L2'").sort_values("importance", ascending=False).head(6).to_string(index=False))
print("\nTop 6 Delay Features (Perm AUC):")
print(pd.DataFrame(imp_rows).query("track=='Delay_HistGBR_Clf'").sort_values("importance", ascending=False).head(6).to_string(index=False))
