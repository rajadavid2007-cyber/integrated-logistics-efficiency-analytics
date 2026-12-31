"""
05_simulation_validation_and_figures.py
Integrated Logistics Efficiency Project — Stage 5: Simulation Validation & Figures
Author: Rajapandi D

Closes the data-science loop by stress-testing Stage 3's dual ML predictions
(HistGBR_L2 demand + HistGBR_Qopt + HistGBR_Clf p_delay) and Stage 4's optimal
Chennai_South_DC anchor under realistic uncertainty:

  5A. Dual-ML Inventory Monte Carlo (1,000 CRN reps x 184 days x 16 lanes)
      Compares P1_Static_sQ, P2_HistGBR_sS, P3_Newsvendor_Qopt, and
      P4_DualML_Adaptive (uses ML p_delay + pre-festive ramp!) across E0-E3.
  5B. Chennai_South_DC Dock Scheduling DES (pure-Python heapq, 500 reps x 24h)
  5C. OAT Sensitivity Tornado on P4 under E3 Perfect Storm (300 CRN reps/bound)
  5D. Generates 10 colorblind-safe 200-DPI figures (figures/fig01-fig10.png)
"""
import heapq
import json
import math
import os
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.dates as mdates

t0 = time.time()
os.makedirs("data", exist_ok=True)
os.makedirs("tables", exist_ok=True)
os.makedirs("figures", exist_ok=True)

# Colorblind-safe Okabe-Ito-aligned palette
NAVY   = "#1B365D"
TEAL   = "#2A9D8F"
CORAL  = "#D95F02"
AMBER  = "#E69F00"
SLATE  = "#64748B"
INDIGO = "#456990"
BORDER = "#CBD5E1"
L_TEAL = "#E6F4F1"
L_CORAL = "#FFF2EA"

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 200, "font.family": "DejaVu Sans",
    "axes.edgecolor": BORDER, "axes.linewidth": 0.85,
    "axes.titlesize": 9.8, "axes.titleweight": "bold",
    "axes.labelsize": 8.2, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.0, "axes.spines.top": False, "axes.spines.right": False,
    "grid.color": "#CBD5E1", "grid.linestyle": "--", "grid.alpha": 0.45,
})

def add_footer(fig, txt, y=0.008):
    fig.text(0.5, y, txt, ha="center", va="bottom", fontsize=6.9, color=SLATE, style="italic")

# Load verified outputs from Stages 1-4
cln       = pd.read_csv("data/logistics_cleaned.csv", parse_dates=["date"])
cln["festival_event"] = cln["festival_event"].fillna("None")
hold      = pd.read_csv("data/holdout_dual_ml_preds.csv", parse_dates=["date"])
hold["festival_event"] = hold["festival_event"].fillna("None")
w4_cfg    = json.load(open("data/network_config.json", encoding="utf-8"))
roc_json  = json.load(open("data/ml_roc_curves.json", encoding="utf-8"))
vrp_json  = json.load(open("data/opt_vrp_routes.json", encoding="utf-8"))
df_seas   = pd.read_csv("tables/eda_seasonal_risk.csv")
df_dem_m  = pd.read_csv("tables/ml_demand_model_comparison.csv")
df_dly_m  = pd.read_csv("tables/ml_delay_model_comparison.csv")
df_imp    = pd.read_csv("tables/ml_feature_importance.csv")
df_net    = pd.read_csv("tables/opt_network_scenarios.csv")
df_par    = pd.read_csv("tables/opt_pareto_frontier.csv")
df_vrp    = pd.read_csv("tables/opt_vrp_scenarios.csv")
df_vrp_pt = pd.read_csv("tables/opt_vrp_pairwise_tests.csv")

# ==============================================================================
# STAGE 5A: Dual-ML Inventory Monte Carlo (1,000 CRN reps x 184d x 16 lanes)
# ==============================================================================
# Fit MLE Log-Normal dry vs heavy-rain lead-time distributions on TRAIN period only (<= 2025-06-30)
tr_cln = cln[cln["date"] <= pd.Timestamp("2025-06-30")]
lt_params = {}
for hub in sorted(tr_cln["hub"].unique()):
    lt_params[hub] = {}
    for rf, reg in [(0, "dry"), (1, "heavy_rain")]:
        v = tr_cln[(tr_cln["hub"] == hub) & (tr_cln["heavy_rain"] == rf)]["lead_time_days"].values
        lv = np.log(v[v > 0])
        lt_params[hub][reg] = {
            "mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)),
            "mu_log": float(np.mean(lv)), "sigma_log": float(np.std(lv, ddof=1)),
            "p95": float(np.percentile(v, 95)),
        }

ORDER_FIX = {"FMCG_Express": 6500.0, "Apparel_Retail": 8500.0, "Electronics": 14000.0, "Pharma_ColdChain": 12000.0}
BASE_FR   = {"FMCG_Express": 14.5, "Apparel_Retail": 8.2, "Electronics": 28.0, "Pharma_ColdChain": 22.0}
lanes = sorted(hold["lane_id"].unique())
dates = sorted(hold["date"].unique())
L, T = len(lanes), len(dates)
assert T == 184 and L == 16

mu_hgb      = np.zeros((L, T))
mu_qopt     = np.zeros((L, T))
p_delay_ml  = np.zeros((L, T))
rain_mm     = np.zeros((L, T))
is_diwali   = np.zeros((L, T), dtype=bool)
is_pre_fest = np.zeros((L, T), dtype=bool)
is_oct_out  = np.array([pd.Timestamp("2025-10-12") <= d <= pd.Timestamp("2025-10-25") for d in dates])

cu_a, h_a, k_a, fr_a, rn_a, rd_a = [np.zeros(L) for _ in range(6)]
ld_mu, ld_sig, ld_avg, lw_mu, lw_sig, lw_avg, z4_a = [np.zeros(L) for _ in range(7)]
hubs_l, cats_l = [], []

for li, lid in enumerate(lanes):
    g = hold[hold["lane_id"] == lid].sort_values("date")
    hub, cat = g["hub"].iloc[0], g["category"].iloc[0]
    hubs_l.append(hub); cats_l.append(cat)
    mu_hgb[li]     = g["pred_hgb"].values
    mu_qopt[li]    = g["pred_qopt"].values
    p_delay_ml[li] = g["pred_delay_prob"].values
    rain_mm[li]    = g["rainfall_mm"].values
    fev = g["festival_event"].values
    is_diwali[li]  = np.isin(fev, ["Diwali_Window", "Navratri_Festive"])
    for ti in range(T):
        if is_diwali[li, ti : min(T, ti + 14)].any():
            is_pre_fest[li, ti] = True
    cu_a[li] = float(w4_cfg["products"][cat]["cu_inr"])
    h_a[li]  = float(w4_cfg["products"][cat]["co_inr"]) / 30.0
    k_a[li]  = ORDER_FIX[cat]; fr_a[li] = BASE_FR[cat]
    res = (g["demand_units"] - g["pred_hgb"]).values
    rn = res[~is_diwali[li]]
    rd = res[is_diwali[li]]
    rn_a[li] = float(np.std(rn, ddof=1))
    rd_a[li] = max(float(np.std(rd, ddof=1)), rn_a[li])
    d_p, w_p = lt_params[hub]["dry"], lt_params[hub]["heavy_rain"]
    ld_mu[li], ld_sig[li], ld_avg[li] = d_p["mu_log"], d_p["sigma_log"], d_p["mean"]
    lw_mu[li], lw_sig[li], lw_avg[li] = w_p["mu_log"], w_p["sigma_log"], w_p["mean"]
    z4_a[li] = 2.33 if cat == "Pharma_ColdChain" else 1.88

mean_d = mu_hgb.mean(axis=1)
eoq_a = np.maximum(np.round(np.sqrt(2.0 * k_a * mean_d / np.maximum(h_a, 0.05))), mean_d * 2.0)
static_d_avg = mu_hgb[:, :60].mean(axis=1)
static_d_std = mu_hgb[:, :60].std(axis=1) + rn_a * 0.5
static_s = np.round(static_d_avg * ld_avg + 1.00 * static_d_std * np.sqrt(ld_avg))
south_mask = np.array([h in ("Chennai_South", "Bengaluru_Central") for h in hubs_l])

N_REPS = 1000
rng_inv = np.random.default_rng(20260101)
z_dem_crn  = rng_inv.standard_normal((N_REPS, L, T))
u_rain_crn = rng_inv.random((N_REPS, L, T))
z_lt_crn   = rng_inv.standard_normal((N_REPS, L, T))

ENVS = {
    "E0_Normal_H2":       dict(surge=1.00, rain_m=1.0, lt_wet_m=1.00, sig_m=1.00, out_cap=1.00, fuel_m=1.00),
    "E1_Diwali_Surge30":  dict(surge=1.30, rain_m=1.0, lt_wet_m=1.00, sig_m=1.40, out_cap=1.00, fuel_m=1.00),
    "E2_Monsoon_Spike":   dict(surge=1.00, rain_m=2.5, lt_wet_m=1.35, sig_m=1.40, out_cap=1.00, fuel_m=1.00),
    "E3_Perfect_Storm":   dict(surge=1.30, rain_m=2.5, lt_wet_m=1.35, sig_m=1.40, out_cap=0.50, fuel_m=1.25),
}
POLS = ["P1_Static_sQ", "P2_HistGBR_sS", "P3_Newsvendor_Qopt", "P4_DualML_Adaptive"]

def sim_inventory_crn(env_c, pol, n_reps=N_REPS, zd=z_dem_crn, ur=u_rain_crn, zl=z_lt_crn,
                      cu_m=1.0, co_m=1.0, surge_ov=None, lt_wet_ov=None, out_ov=None, fuel_ov=None, sig_ov=None):
    sg = env_c["surge"] if surge_ov is None else surge_ov
    lw_m = env_c["lt_wet_m"] if lt_wet_ov is None else lt_wet_ov
    oc = env_c["out_cap"] if out_ov is None else out_ov
    fm = env_c["fuel_m"] if fuel_ov is None else fuel_ov
    sm = env_c["sig_m"] if sig_ov is None else sig_ov

    dm = np.where(is_diwali, mu_hgb * sg, mu_hgb)
    if sig_ov is not None:
        # Symmetric scaling relative to E3 baseline sig_m=1.40
        ds = np.where(is_diwali, rd_a[:, None] * sm, rn_a[:, None] * (sm / 1.40))
    else:
        ds = np.where(is_diwali, rd_a[:, None] * sm, rn_a[:, None])
    dem = np.maximum(0.0, np.round(dm[None, :, :] + zd * ds[None, :, :]))

    monsoon_m = np.array([d.month <= 11 for d in dates])[None, :]
    p_w = np.where(rain_mm > 15.0, np.minimum(0.95, 0.70 * env_c["rain_m"]), np.where(monsoon_m, 0.04 * (env_c["rain_m"] - 1.0), 0.0))
    wet = ur < p_w[None, :, :]
    lm  = np.where(wet, lw_mu[None, :, None] + np.log(lw_m), ld_mu[None, :, None])
    ls_ = np.where(wet, lw_sig[None, :, None] * sm, ld_sig[None, :, None])
    lt_d = np.clip(np.rint(np.exp(lm + ls_ * zl)).astype(np.int32), 1, 10)

    oh = np.broadcast_to(np.round(mean_d * 4.5)[None, :], (n_reps, L)).copy()
    pipe = np.zeros((n_reps, L, T + 12))
    intr = np.zeros((n_reps, L))
    t_dem = np.zeros((n_reps, L)); t_srv = np.zeros((n_reps, L)); t_unm = np.zeros((n_reps, L))
    t_oh  = np.zeros((n_reps, L)); t_ord = np.zeros((n_reps, L)); t_ou  = np.zeros((n_reps, L))
    t_sod = np.zeros((n_reps, L))

    for t in range(T):
        arr = pipe[:, :, t]; oh += arr; intr -= arr
        dt = dem[:, :, t]; sv = np.minimum(oh, dt); unm = dt - sv; oh -= sv
        t_dem += dt; t_srv += sv; t_unm += unm; t_oh += oh; t_sod += (unm > 0.5)
        invp = oh + intr

        if pol == "P1_Static_sQ":
            s_t = static_s[None, :]
            qo = np.where(invp <= s_t, eoq_a[None, :], 0.0)
        elif pol == "P2_HistGBR_sS":
            we = min(T, t + 3)
            lfc = mu_hgb[:, t:we].mean(axis=1) * ld_avg
            slt = np.sqrt(ld_avg * rn_a**2 + mu_hgb[:, t]**2 * 0.36**2)
            s_t = np.round(lfc + 1.65 * slt)[None, :]
            qo = np.where(invp <= s_t, np.maximum(eoq_a[None, :] * 0.5, s_t + eoq_a[None, :] - invp), 0.0)
        elif pol == "P3_Newsvendor_Qopt":
            we = min(T, t + 3)
            s_t = np.round(mu_qopt[:, t:we].mean(axis=1) * (ld_avg + 0.35))[None, :]
            qo = np.where(invp <= s_t, np.maximum(eoq_a[None, :] * 0.5, s_t + eoq_a[None, :] - invp), 0.0)
        else:  # P4_DualML_Adaptive: combines Stage 3 HistGBR_L2 demand + HistGBR_Clf p_delay!
            pd_t = p_delay_ml[:, t]
            # Expected lead time blends dry & wet via ML delay risk probability!
            lt_eff = ld_avg + pd_t * (lw_avg - ld_avg) * 1.15
            lt_sd  = 0.36 + pd_t * 0.32
            sde    = np.where(is_diwali[:, t], rd_a, rn_a)
            pm     = np.where(is_pre_fest[:, t], 1.22, 1.00)
            we     = min(T, t + 4)
            fc_lt  = mu_hgb[:, t:we].mean(axis=1) * lt_eff * pm
            ss     = z4_a * np.sqrt(lt_eff * sde**2 + (mu_hgb[:, t] * pm)**2 * lt_sd**2)
            s_t    = np.round(fc_lt + ss)[None, :]
            S_t    = s_t + np.round(eoq_a * np.where(is_pre_fest[:, t], 1.10, 1.00))[None, :]
            qo     = np.where(invp <= s_t, np.maximum(eoq_a[None, :] * 0.5, S_t - invp), 0.0)

        qa = qo.copy()
        if is_oct_out[t] and oc < 1.0:
            qa[:, south_mask] = np.round(qa[:, south_mask] * oc)
        t_ord += (qo > 0.5); t_ou += qa; intr += qa
        for klt in range(1, 11):
            mk = (lt_d[:, :, t] == klt) & (qa > 0)
            if mk.any(): pipe[:, :, t + klt] += np.where(mk, qa, 0.0)

    hc = (t_oh * (h_a * co_m)[None, :]).sum(axis=1) / 1e5
    oc_ = (t_ord * k_a[None, :]).sum(axis=1) / 1e5
    sc = (t_unm * (cu_a * cu_m)[None, :]).sum(axis=1) / 1e5
    fc = (t_ou * (fr_a * fm)[None, :]).sum(axis=1) / 1e5
    tot = hc + oc_ + sc + fc
    fill = (t_srv.sum(axis=1) / np.maximum(t_dem.sum(axis=1), 1.0)) * 100.0
    doi  = t_oh.sum(axis=1) / np.maximum(t_dem.sum(axis=1), 1.0)
    sod  = t_sod.sum(axis=1)
    return tot, hc, oc_, sc, fc, fill, doi, sod

inv_rows, inv_tests, kw_rows = [], [], []
rep_e3 = {}
for en, ec in ENVS.items():
    en_costs = {}
    for pol in POLS:
        tot, hc, oc_, sc, fc, fill, doi, sod = sim_inventory_crn(ec, pol)
        en_costs[pol] = (tot, fill)
        if en == "E3_Perfect_Storm": rep_e3[pol] = tot
        p95 = float(np.percentile(tot, 95))
        cvar = float(tot[tot >= p95].mean())
        inv_rows.append({
            "env": en, "policy": pol,
            "mean_cost_lakh": round(float(tot.mean()), 2),
            "sd_cost_lakh": round(float(tot.std(ddof=1)), 2),
            "p95_lakh": round(p95, 2), "cvar95_lakh": round(cvar, 2),
            "hold_lakh": round(float(hc.mean()), 2), "order_lakh": round(float(oc_.mean()), 2),
            "stockout_lakh": round(float(sc.mean()), 2), "freight_lakh": round(float(fc.mean()), 2),
            "fill_rate_pct": round(float(fill.mean()), 3),
            "avg_doi_days": round(float(doi.mean()), 2),
            "stockout_lane_days": round(float(sod.mean()), 1),
        })
    h_st, p_kw = stats.kruskal(*[en_costs[p][0] for p in POLS])
    kw_rows.append({"env": en, "kruskal_H": round(float(h_st), 1), "p_value": "<1e-300" if p_kw < 1e-300 else f"{p_kw:.2e}"})
    bc, bf = en_costs["P1_Static_sQ"]
    for pol in POLS[1:]:
        cc, cf = en_costs[pol]
        diff = cc - bc
        tt, pt = stats.ttest_rel(cc, bc)
        inv_tests.append({
            "env": en, "policy_vs_P1": pol,
            "cost_diff_lakh": round(float(diff.mean()), 2),
            "cost_diff_pct": round(float(diff.mean() / bc.mean() * 100.0), 2),
            "fill_diff_pp": round(float((cf - bf).mean()), 3),
            "paired_t": round(float(tt), 1),
            "p_ttest": "<1e-300" if pt < 1e-300 else f"{pt:.2e}",
            "cohens_d": round(float(diff.mean() / max(diff.std(ddof=1), 1e-9)), 2),
            "lower_pct": round(float((diff < 0).mean() * 100.0), 1),
        })

df_inv = pd.DataFrame(inv_rows)
df_inv.to_csv("tables/sim_dualml_inventory_matrix.csv", index=False)
pd.DataFrame(inv_tests).to_csv("tables/sim_inventory_pairwise_tests.csv", index=False)
pd.DataFrame(kw_rows).to_csv("tables/sim_kruskal_tests.csv", index=False)

# ==============================================================================
# STAGE 5B: Chennai_South_DC Dock Scheduling DES (pure-Python heapq, 500 reps)
# ==============================================================================
BASE_LAM = np.array([0.7,0.5,0.5,0.6,1.1,1.8, 2.9,3.6,3.4,2.8,2.1,1.7, 1.5,1.6,1.9,2.4,3.1,3.5, 3.2,2.4,1.6,1.2,0.9,0.7])
FLAT_LAM = np.full(24, BASE_LAM.sum() / 24.0)
DOCK_SC = {
    "D0_Base_3Docks":        dict(n=3, slot=False, pri=False, m=52.0, s=16.0, sm=1.00, fx=24000.0, flx=0.0,     tch=0.0),
    "D1_AddBay_4Docks":      dict(n=4, slot=False, pri=False, m=52.0, s=16.0, sm=1.00, fx=32000.0, flx=0.0,     tch=0.0),
    "D2_Slot_PharmaPri":     dict(n=3, slot=True,  pri=True,  m=44.0, s=12.0, sm=1.00, fx=24000.0, flx=0.0,     tch=4500.0),
    "D3_Diwali40_Unprep":    dict(n=3, slot=False, pri=False, m=56.0, s=18.0, sm=1.40, fx=24000.0, flx=0.0,     tch=0.0),
    "D4_Diwali40_FlexSlot":  dict(n=4, slot=True,  pri=True,  m=42.0, s=11.0, sm=1.40, fx=24000.0, flx=12500.0, tch=4500.0),
}

def gen_arrivals(lam_hr, sm, seed_i):
    r = np.random.default_rng(seed_i)
    arr, seq = [], 0
    for hr in range(24):
        n = r.poisson(lam_hr[hr] * sm)
        if n > 0:
            for tm in np.sort(r.uniform(hr * 60.0, (hr + 1) * 60.0, size=n)):
                arr.append((float(tm), bool(r.random() < 0.17), seq)); seq += 1
    return arr

def run_dock_rep(arrivals, sc, seed_i):
    r = np.random.default_rng(seed_i)
    vl = math.log(1.0 + (sc["s"]**2) / (sc["m"]**2))
    sig_l, mu_l = math.sqrt(vl), math.log(sc["m"]) - 0.5 * vl
    ev = [(ta, 2, (ip, sq)) for ta, ip, sq in arrivals]
    heapq.heapify(ev)
    busy, wq, tot_busy = 0, [], 0.0
    wa_all, wa_ph, whr = [], [], [[] for _ in range(24)]
    det_c, ph_br, ph_n = 0.0, 0, 0
    while ev:
        t_now, et, pl = heapq.heappop(ev)
        if et == 1:
            busy -= 1
            if wq:
                _, ta, _, ip = heapq.heappop(wq); busy += 1
                w = max(0.0, t_now - ta); wa_all.append(w); whr[min(23, int(ta // 60.0))].append(w)
                if w > 60.0: det_c += (w - 60.0) * 18.0
                if ip:
                    ph_n += 1; wa_ph.append(w)
                    if w > 30.0: ph_br += 1
                sv = float(np.clip(r.lognormal(mu_l, sig_l), 18.0, 150.0))
                tot_busy += max(0.0, min(1440.0, t_now + sv) - min(1440.0, t_now))
                heapq.heappush(ev, (t_now + sv, 1, None))
        else:
            ip, sq = pl
            if busy < sc["n"]:
                busy += 1; wa_all.append(0.0); whr[min(23, int(t_now // 60.0))].append(0.0)
                if ip: ph_n += 1; wa_ph.append(0.0)
                sv = float(np.clip(r.lognormal(mu_l, sig_l), 18.0, 150.0))
                tot_busy += max(0.0, min(1440.0, t_now + sv) - min(1440.0, t_now))
                heapq.heappush(ev, (t_now + sv, 1, None))
            else:
                heapq.heappush(wq, (0 if (sc["pri"] and ip) else 1, t_now, sq, ip))
    wa = np.array(wa_all) if wa_all else np.array([0.0])
    wp = np.array(wa_ph) if wa_ph else np.array([0.0])
    pp = ph_br * 2500.0
    tc = sc["fx"] + sc["flx"] + sc["tch"] + det_c + pp
    return {
        "mean_wait": float(wa.mean()), "p95_wait": float(np.percentile(wa, 95)),
        "ph_wait": float(wp.mean()), "ph_breach_pct": ph_br / max(1, ph_n) * 100.0,
        "util_pct": tot_busy / (sc["n"] * 1440.0) * 100.0,
        "det_inr": det_c, "ph_pen_inr": pp, "tot_inr": tc,
        "hr_m": [float(np.mean(x)) if x else 0.0 for x in whr],
    }

N_DES, SEED_DES = 500, 20260201
des_rows, des_hr, des_store = [], [], {}
for sn, sc in DOCK_SC.items():
    lv = FLAT_LAM if sc["slot"] else BASE_LAM
    ro, hm = [], np.zeros((N_DES, 24))
    for i in range(N_DES):
        out = run_dock_rep(gen_arrivals(lv, sc["sm"], SEED_DES + i * 31), sc, SEED_DES + 100000 + i * 17)
        hm[i] = out.pop("hr_m"); ro.append(out)
    dfr = pd.DataFrame(ro); des_store[sn] = dfr
    for hr in range(24):
        des_hr.append({"scenario": sn, "hour": hr, "mean_wait": round(float(hm[:, hr].mean()), 2)})
    des_rows.append({
        "scenario": sn, "bays": sc["n"], "mean_wait_min": round(float(dfr["mean_wait"].mean()), 2),
        "p95_wait_min": round(float(dfr["p95_wait"].mean()), 2), "pharma_wait_min": round(float(dfr["ph_wait"].mean()), 2),
        "pharma_breach_pct": round(float(dfr["ph_breach_pct"].mean()), 2), "util_pct": round(float(dfr["util_pct"].mean()), 1),
        "fixed_tech_inr": round(sc["fx"] + sc["flx"] + sc["tch"], 0),
        "detention_inr": round(float(dfr["det_inr"].mean()), 0),
        "pharma_pen_inr": round(float(dfr["ph_pen_inr"].mean()), 0),
        "total_cost_day": round(float(dfr["tot_inr"].mean()), 0),
    })
df_des = pd.DataFrame(des_rows)
df_des_hr = pd.DataFrame(des_hr)
df_des.to_csv("tables/sim_dock_scenarios.csv", index=False)

des_tests = []
for cand, base in [("D1_AddBay_4Docks", "D0_Base_3Docks"), ("D2_Slot_PharmaPri", "D0_Base_3Docks"), ("D4_Diwali40_FlexSlot", "D3_Diwali40_Unprep")]:
    dc = des_store[cand]["tot_inr"].values - des_store[base]["tot_inr"].values
    dw = des_store[cand]["mean_wait"].values - des_store[base]["mean_wait"].values
    tc, pc = stats.ttest_rel(des_store[cand]["tot_inr"], des_store[base]["tot_inr"])
    des_tests.append({
        "comparison": f"{cand} vs {base}", "cost_diff_day": round(float(dc.mean()), 0),
        "wait_diff_min": round(float(dw.mean()), 2), "t_cost": round(float(tc), 2),
        "p_cost": "<1e-300" if pc < 1e-300 else f"{pc:.2e}",
    })
pd.DataFrame(des_tests).to_csv("tables/sim_dock_pairwise_tests.csv", index=False)

# ==============================================================================
# STAGE 5C: OAT Sensitivity Tornado (P4_DualML_Adaptive under E3_Perfect_Storm)
# ==============================================================================
N_S = 300
rng_s = np.random.default_rng(999202)
zd_s = rng_s.standard_normal((N_S, L, T))
ur_s = rng_s.random((N_S, L, T))
zl_s = rng_s.standard_normal((N_S, L, T))

base_s = float(sim_inventory_crn(ENVS["E3_Perfect_Storm"], "P4_DualML_Adaptive", n_reps=N_S, zd=zd_s, ur=ur_s, zl=zl_s, sig_ov=1.40)[0].mean())
specs = [
    ("Diesel / Freight Rate (±20%)",   dict(fuel_ov=1.00),  dict(fuel_ov=1.50)),
    ("Diwali Demand Surge (1.10×–1.50×)",dict(surge_ov=1.10),dict(surge_ov=1.50)),
    ("Heavy-Rain LT Mult (1.15×–1.55×)", dict(lt_wet_ov=1.15),dict(lt_wet_ov=1.55)),
    ("Stockout Penalty cu (±25%)",       dict(cu_m=0.75),    dict(cu_m=1.25)),
    ("Holding Cost co (±25%)",           dict(co_m=0.75),    dict(co_m=1.25)),
    ("South Plant Outage (70%–30% Cap)", dict(out_ov=0.70),  dict(out_ov=0.30)),
    ("Demand Error SD (±20%)",           dict(sig_ov=1.12),  dict(sig_ov=1.68)),
]
s_rows = []
for lbl, lo_k, hi_k in specs:
    cl = float(sim_inventory_crn(ENVS["E3_Perfect_Storm"], "P4_DualML_Adaptive", n_reps=N_S, zd=zd_s, ur=ur_s, zl=zl_s, **({"sig_ov":1.40}|lo_k))[0].mean())
    ch = float(sim_inventory_crn(ENVS["E3_Perfect_Storm"], "P4_DualML_Adaptive", n_reps=N_S, zd=zd_s, ur=ur_s, zl=zl_s, **({"sig_ov":1.40}|hi_k))[0].mean())
    s_rows.append({"driver": lbl, "base_lakh": round(base_s, 2), "low_lakh": round(cl, 2), "high_lakh": round(ch, 2),
                   "delta_low": round(cl - base_s, 2), "delta_high": round(ch - base_s, 2), "swing_lakh": round(abs(ch - cl), 2)})
df_sens = pd.DataFrame(s_rows).sort_values("swing_lakh", ascending=True).reset_index(drop=True)
df_sens.to_csv("tables/sim_sensitivity_tornado.csv", index=False)

# ==============================================================================
# STAGE 5D: 10 Colorblind-Safe 200-DPI Visualizations
# ==============================================================================
# FIG 01: EDA — Monthly Demand Trend by Category & Hub Monsoon Rain Risk
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.9), gridspec_kw={"width_ratios": [1.2, 1.0], "wspace": 0.25})
fig.patch.set_facecolor("white")
cln["ym"] = cln["date"].dt.to_period("M").dt.to_timestamp()
mc = cln.groupby(["ym", "category"])["demand_units"].sum().unstack() / 1000.0
for cat, col, ls in [("FMCG_Express", NAVY, "-"), ("Apparel_Retail", AMBER, "-"), ("Electronics", CORAL, "--"), ("Pharma_ColdChain", TEAL, "-.")]:
    ax1.plot(mc.index, mc[cat], color=col, lw=2.1, ls=ls, label=cat.replace("_", " "))
ax1.set_ylabel("Monthly Total Demand (k Units)"); ax1.set_title("A. 3-Year Monthly Demand Across Categories (2023–2025)", color=NAVY, loc="left", pad=8)
ax1.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", edgecolor=BORDER, fontsize=6.8); ax1.grid(True)
ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y")); ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=6))

piv_r = df_seas.pivot(index="hub", columns="month", values="heavy_rain_prob_pct")
im = ax2.imshow(piv_r.values, cmap="YlGnBu", aspect="auto", vmin=0, vmax=80)
ax2.set_xticks(range(12)); ax2.set_xticklabels(["J","F","M","A","M","J","J","A","S","O","N","D"], fontweight="bold")
ax2.set_yticks(range(4)); ax2.set_yticklabels([h.replace("_", "\n") for h in piv_r.index], fontsize=7.5, fontweight="bold")
for i in range(4):
    for j in range(12):
        v = piv_r.values[i, j]
        if v >= 10:
            ax2.text(j, i, f"{v:.0f}%", ha="center", va="center", fontsize=6.1, fontweight="bold", color="white" if v > 42 else NAVY)
cb = plt.colorbar(im, ax=ax2, shrink=0.82, pad=0.03); cb.set_label("Heavy Rain Prob. (%)", fontsize=7.3)
ax2.set_title("B. Seasonal Heavy-Rain Probability (>15 mm/day)", color=NAVY, loc="left", pad=8)
fig.suptitle("Exploratory Analysis: Recurring Festive Peaks & Asynchronous Monsoon Disruption Windows", fontsize=12.6, fontweight="bold", color=NAVY, y=0.97)
fig.text(0.5, 0.905, "17,536 clean records (3.56M units, ₹377.64 Cr). Mumbai peaks Jul–Sep (58.7%); Chennai peaks Oct–Dec (40.7%).", ha="center", fontsize=8.0, color=SLATE)
add_footer(fig, "Source: data/logistics_cleaned.csv & tables/eda_seasonal_risk.csv (2023–2025). Author: Rajapandi D.")
plt.subplots_adjust(left=0.06, right=0.96, top=0.82, bottom=0.14)
fig.savefig("figures/fig01_eda_demand_and_weather.png", dpi=200, bbox_inches="tight", facecolor="white", pad_inches=0.15); plt.close(fig)

# FIG 02: EDA — Lead-Time Shift (Dry vs Rain) & Port Congestion Delay Risk
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.8), gridspec_kw={"wspace": 0.25})
fig.patch.set_facecolor("white")
for rf, col, lbl in [(0, TEAL, "Dry Days (≤15 mm): μ=2.19d"), (1, CORAL, "Heavy Rain (>15 mm): μ=3.13d")]:
    vals = cln[cln["heavy_rain"] == rf]["lead_time_days"].values
    ax1.hist(vals, bins=32, density=True, alpha=0.42, color=col, edgecolor="white", label=lbl)
ax1.axvline(2.50, color="#991B1B", ls="--", lw=1.4, label="Delay Threshold / Pharma SLA (2.5d)")
ax1.set_xlim(0.9, 5.4); ax1.set_xlabel("Actual Lead Time (Days)"); ax1.set_ylabel("Density")
ax1.set_title("A. Weather Shift in Delivery Lead Time (r = 0.645)", color=NAVY, loc="left", pad=8)
ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=BORDER, fontsize=6.8); ax1.grid(True, axis="y")

cln["port_q"] = pd.qcut(cln["port_congestion_idx"], 5, labels=["Q1\n(Low)", "Q2", "Q3", "Q4", "Q5\n(Peak)"])
pq = cln.groupby("port_q", observed=False)["is_delayed_2p5"].mean() * 100.0
bars = ax2.bar(range(5), pq.values, color=[TEAL, INDIGO, AMBER, CORAL, "#991B1B"], width=0.58, edgecolor="white")
for i, v in enumerate(pq.values):
    ax2.text(i, v + 1.4, f"{v:.1f}%", ha="center", fontsize=7.6, fontweight="bold", color=NAVY)
ax2.set_xticks(range(5)); ax2.set_xticklabels(pq.index, fontweight="bold")
ax2.set_ylim(0, 82); ax2.set_ylabel("Shipments Delayed > 2.50 Days (%)")
ax2.set_title("B. Delay Rate by Port Congestion Quintile (r = 0.559)", color=NAVY, loc="left", pad=8); ax2.grid(True, axis="y")
fig.suptitle("Operational Bottleneck Diagnostics: Rain & Port Congestion Drive SLA Breaches", fontsize=12.6, fontweight="bold", color=NAVY, y=0.97)
fig.text(0.5, 0.905, "28.81% of 3-year shipments exceed 2.50 days. Top-quartile port congestion (≥1.12) raises delay rate 3.24× (59.6% vs. 18.4%).", ha="center", fontsize=8.0, color=SLATE)
add_footer(fig, "Source: data/logistics_cleaned.csv (n=17,536, Mann-Whitney p < 1e-300 for both drivers). Author: Rajapandi D.")
plt.subplots_adjust(left=0.06, right=0.96, top=0.82, bottom=0.14)
fig.savefig("figures/fig02_eda_bottleneck_drivers.png", dpi=200, bbox_inches="tight", facecolor="white", pad_inches=0.15); plt.close(fig)

# FIG 03: Track A ML Demand Benchmark & Sample Diwali Holdout Trace
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.0), gridspec_kw={"width_ratios": [1.0, 1.2], "wspace": 0.25})
fig.patch.set_facecolor("white")
ml_ord = ["Naive_Lag7", "Ridge_Linear", "RandomForest", "HistGBR_L2", "HistGBR_Qopt"]
md = df_dem_m.set_index("model").loc[ml_ord]
xm = np.arange(5)
ax1.bar(xm - 0.19, md["MAPE_pct"], width=0.36, color=NAVY, label="MAPE (%) — Left Axis")
ax1.set_ylabel("MAPE (%)", color=NAVY, fontweight="bold"); ax1.set_ylim(0, 31)
ax1_r = ax1.twinx(); ax1_r.spines["top"].set_visible(False)
ax1_r.bar(xm + 0.19, md["newsvendor_cost_lakh"], width=0.36, color=CORAL, label="Newsvendor Cost (₹L) — Right")
ax1_r.set_ylabel("H2 Newsvendor Cost (₹ Lakhs)", color=CORAL, fontweight="bold"); ax1_r.set_ylim(0, 520)
for i in range(5):
    ax1.text(i - 0.19, md["MAPE_pct"].iloc[i] + 0.6, f"{md['MAPE_pct'].iloc[i]:.1f}%", ha="center", fontsize=6.4, fontweight="bold", color=NAVY)
    ax1_r.text(i + 0.19, md["newsvendor_cost_lakh"].iloc[i] + 9, f"₹{md['newsvendor_cost_lakh'].iloc[i]:.0f}L", ha="center", fontsize=6.3, fontweight="bold", color=CORAL)
ax1.set_xticks(xm); ax1.set_xticklabels(["Naive\nLag-7", "Ridge\nL2", "Random\nForest", "HistGBR\n(L2)", "HistGBR\n(Qopt)"], fontsize=7.2, fontweight="bold")
ax1.set_title("A. Accuracy vs. Asymmetric Cost (H2 2025 Holdout)", color=NAVY, loc="left", pad=8)
l1, lb1 = ax1.get_legend_handles_labels(); l2, lb2 = ax1_r.get_legend_handles_labels()
ax1.legend(l1 + l2, lb1 + lb2, loc="upper right", frameon=True, facecolor="white", edgecolor=BORDER, fontsize=6.5)

de = hold[(hold["lane_id"] == "Delhi_NCR__Electronics") & (hold["date"] >= "2025-09-15") & (hold["date"] <= "2025-11-10")].sort_values("date")
ax2.plot(de["date"], de["demand_units"], color="#0F172A", lw=2.0, label="Actual Demand")
ax2.plot(de["date"], de["pred_hgb"], color=TEAL, lw=1.7, ls="-", label="HistGBR (L2)")
ax2.plot(de["date"], de["pred_qopt"], color=CORAL, lw=1.6, ls="--", label="HistGBR (Qopt, q*=0.872)")
ax2.plot(de["date"], de["pred_naive"], color=SLATE, lw=1.1, ls=":", alpha=0.8, label="Naive Lag-7")
ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
ax2.set_ylabel("Daily Units"); ax2.set_title("B. Delhi NCR Electronics: Festive Peak Tracking", color=NAVY, loc="left", pad=8)
ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=BORDER, fontsize=6.6); ax2.grid(True)
fig.suptitle("Track A Predictive Modeling: Cost-Weighted Quantile Forecasting Cuts Stockout Cost 71.3%", fontsize=12.4, fontweight="bold", color=NAVY, y=0.97)
fig.text(0.5, 0.905, "Strict H2 2025 chronological holdout (n=2,944). HistGBR_L2 hits R²=0.9163; HistGBR_Qopt lowers Newsvendor cost ₹437.64L → ₹125.66L.", ha="center", fontsize=8.0, color=SLATE)
add_footer(fig, "Source: tables/ml_demand_model_comparison.csv & data/holdout_dual_ml_preds.csv. Author: Rajapandi D.")
plt.subplots_adjust(left=0.06, right=0.96, top=0.82, bottom=0.14)
fig.savefig("figures/fig03_ml_demand_benchmark.png", dpi=200, bbox_inches="tight", facecolor="white", pad_inches=0.15); plt.close(fig)

# FIG 04: Track B Delay Classifier ROC Curves + Feature Importances (Both Tracks)
fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.7), gridspec_kw={"wspace": 0.34})
fig.patch.set_facecolor("white")
for cname, col, ls in [("LogReg_Balanced", INDIGO, "--"), ("RandomForest_Clf", AMBER, "-."), ("HistGBR_Clf", TEAL, "-")]:
    rc = roc_json["roc"][cname]
    auc_v = df_dly_m[df_dly_m["model"] == cname]["ROC_AUC"].iloc[0]
    axes[0].plot(rc["fpr"], rc["tpr"], color=col, lw=2.0, ls=ls, label=f"{cname.replace('_',' ')} (AUC={auc_v:.3f})")
axes[0].plot([0, 1], [0, 1], color=SLATE, ls=":", lw=1.0)
axes[0].set_xlabel("False Positive Rate"); axes[0].set_ylabel("True Positive Rate")
axes[0].set_title("A. Delay Risk (>2.5d) ROC Curves", color=NAVY, loc="left", pad=8)
axes[0].legend(loc="lower right", frameon=True, facecolor="white", edgecolor=BORDER, fontsize=6.5); axes[0].grid(True)

im_d = df_imp[df_imp["track"] == "Demand_HistGBR_L2"].sort_values("importance", ascending=False).head(7).iloc[::-1]
axes[1].barh(range(len(im_d)), im_d["importance"], color=NAVY, height=0.62)
axes[1].set_yticks(range(len(im_d))); axes[1].set_yticklabels(im_d["feature"], fontsize=7.0, fontweight="bold")
axes[1].set_xlabel("Permutation MAE Increase (Units)")
axes[1].set_title("B. Top Demand Drivers (HistGBR_L2)", color=NAVY, loc="left", pad=8); axes[1].grid(True, axis="x")

im_l = df_imp[df_imp["track"] == "Delay_HistGBR_Clf"].sort_values("importance", ascending=False).head(7).iloc[::-1]
axes[2].barh(range(len(im_l)), im_l["importance"], color=CORAL, height=0.62)
axes[2].set_yticks(range(len(im_l))); axes[2].set_yticklabels(im_l["feature"], fontsize=7.0, fontweight="bold")
axes[2].set_xlabel("Permutation ROC-AUC Drop")
axes[2].set_title("C. Top Delay Drivers (HistGBR_Clf)", color=NAVY, loc="left", pad=8); axes[2].grid(True, axis="x")

fig.suptitle("Track B Delay Risk ML & Feature Attribution: Rainfall & Port Congestion Dominate Late Risk", fontsize=12.4, fontweight="bold", color=NAVY, y=0.97)
fig.text(0.5, 0.905, "H2 2025 delay rate = 40.39%. HistGBR_Clf achieves best probability calibration (Brier = 0.1328, AUC = 0.8873); lead-time MAE = 0.207 d.", ha="center", fontsize=8.0, color=SLATE)
add_footer(fig, "Source: data/ml_roc_curves.json & tables/ml_feature_importance.csv (H2 2025 holdout). Author: Rajapandi D.")
plt.subplots_adjust(left=0.05, right=0.97, top=0.81, bottom=0.14)
fig.savefig("figures/fig04_ml_delay_classifier.png", dpi=200, bbox_inches="tight", facecolor="white", pad_inches=0.15); plt.close(fig)

# FIG 05: Stage 4A MILP Cost Decomposition & CO2 Pareto Frontier
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.0), gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.25})
fig.patch.set_facecolor("white")
ns_ord = ["S0_Legacy_RoadOnly", "S0b_Legacy_RoadNoSLA", "S1_CostOpt_MILP", "S2_GreenKnee_MILP", "S3a_OctPeak_FrozenS1", "S3b_OctPeak_ReOpt"]
ns_lbl = ["S0 Legacy\n(Road, SLA)", "S0b Legacy\n(No SLA)", "S1 CostOpt\n(3-DC)", "S2 Green\nKnee (4-DC)", "S3a Oct\nFrozen", "S3b Oct\nRe-Opt"]
sn = df_net.set_index("scenario").loc[ns_ord]
xn = np.arange(len(ns_ord))
mfg = sn["mfg_lakh"].values
fix = sn["dc_fixed_lakh"].values + sn["dc_handle_lakh"].values
frt = sn["primary_fr_lakh"].values + sn["lm_fr_lakh"].values
shf = sn["shortfall_lakh"].values
ax1.bar(xn, mfg, width=0.60, color=NAVY, label="Manufacturing")
ax1.bar(xn, fix, bottom=mfg, width=0.60, color=INDIGO, label="DC Fixed + Handle")
ax1.bar(xn, frt, bottom=mfg+fix, width=0.60, color=TEAL, label="Primary + LM Freight")
ax1.bar(xn, shf, bottom=mfg+fix+frt, width=0.60, color=CORAL, label="SLA Shortfall Penalty")
for i in range(len(ns_ord)):
    tot_v = sn["total_cost_lakh"].iloc[i]
    ax1.text(i, tot_v + 16, f"₹{tot_v:.0f}L", ha="center", fontsize=6.7, fontweight="bold", color=NAVY)
ax1.axvline(3.5, color=SLATE, ls="--", lw=1.0)
ax1.set_xticks(xn); ax1.set_xticklabels(ns_lbl, fontsize=6.7, fontweight="bold")
ax1.set_ylim(0, 1340); ax1.set_ylabel("Monthly Total Cost (₹ Lakhs)")
ax1.set_title("A. MILP Cost Breakdown (H2 Avg & Oct Peak)", color=NAVY, loc="left", pad=8)
ax1.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", edgecolor=BORDER, fontsize=6.4); ax1.grid(True, axis="y")

ax2.plot(df_par["co2_actual_t"], df_par["total_cost_lakh"], color=NAVY, lw=2.1, marker="o", markersize=6.5, label="ε-Constraint Pareto Frontier")
pt_s1 = df_par.iloc[-1]; pt_k = df_par.iloc[2]
ax2.scatter([pt_k["co2_actual_t"]], [pt_k["total_cost_lakh"]], s=155, color=TEAL, edgecolor="white", lw=1.5, zorder=5, label="S2 Green Knee (Pt #3)")
ax2.scatter([pt_s1["co2_actual_t"]], [pt_s1["total_cost_lakh"]], s=135, color=CORAL, edgecolor="white", lw=1.5, zorder=5, label="S1 Cost-Optimal")
ax2.annotate(f"Green Knee\n13.48 t | ₹{pt_k['total_cost_lakh']:.2f}L\n(−56.2% CO₂ vs S1)",
             xy=(pt_k["co2_actual_t"], pt_k["total_cost_lakh"]), xytext=(17.0, 801.5),
             fontsize=6.5, fontweight="bold", color=TEAL, arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.0),
             bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor=BORDER, alpha=0.92))
ax2.annotate(f"S1 CostOpt\n30.76 t | ₹{pt_s1['total_cost_lakh']:.2f}L",
             xy=(pt_s1["co2_actual_t"], pt_s1["total_cost_lakh"]), xytext=(24.0, 789.0),
             fontsize=6.5, fontweight="bold", color=CORAL, arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.0),
             bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor=BORDER, alpha=0.92))
ax2.set_xlabel("Monthly Network CO₂ Emissions (Tonnes)"); ax2.set_ylabel("Monthly Total Cost (₹ Lakhs)")
ax2.set_xlim(8.5, 33.0); ax2.set_ylim(778.0, 813.0)
ax2.set_title("B. Cost vs. CO₂ Pareto Trade-Off (H2 2025 Actual)", color=NAVY, loc="left", pad=8)
ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=BORDER, fontsize=6.5); ax2.grid(True)
fig.suptitle("Strategic Network MILP (SciPy HiGHS): Multi-Modal Shifts Cut Cost & Carbon Simultaneously", fontsize=12.4, fontweight="bold", color=NAVY, y=0.97)
fig.text(0.5, 0.905, "S1 saves ₹13.38L/mo vs S0b (No SLA) & ₹145.02L/mo vs S0 (SLA enforced). S2 Green Knee cuts CO₂ 56.2% vs S1 for +₹13.39L/mo.", ha="center", fontsize=7.9, color=SLATE)
add_footer(fig, "Source: tables/opt_network_scenarios.csv & tables/opt_pareto_frontier.csv (fed by Stage 3 H2 2025 outputs). Author: Rajapandi D.")
plt.subplots_adjust(left=0.06, right=0.97, top=0.82, bottom=0.14)
fig.savefig("figures/fig05_opt_milp_pareto.png", dpi=200, bbox_inches="tight", facecolor="white", pad_inches=0.15); plt.close(fig)

# FIG 06: Stage 4B Chennai Last-Mile VRP Route Map
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.5), gridspec_kw={"wspace": 0.16})
fig.patch.set_facecolor("white")
cat_c = {"Pharma": CORAL, "Apparel": AMBER, "FMCG": NAVY, "Electronics": TEAL}
cat_m = {"Pharma": "^", "Apparel": "s", "FMCG": "o", "Electronics": "D"}
rpal  = [NAVY, TEAL, AMBER, "#7C3AED", CORAL]
dl, dlo = vrp_json["depot"]
offsets = {
    "Apollo_Greams":(0.0032,0.0045,"left"), "Nungambakkam_Elec":(-0.0032,0.0060,"right"),
    "Fortis_Malar":(0.0032,0.0055,"left"),  "Adyar_Depot":(0.0032,-0.0075,"left"),
    "T_Nagar_Retail":(-0.0032,-0.0030,"right"), "Velachery_Phoenix":(0.0030,-0.0070,"left"),
    "MIOT_Hospital":(-0.0032,0.0040,"right"), "Anna_Nagar_West":(-0.0032,0.0040,"right"),
    "Porur_Hub":(0.0030,0.0030,"left"), "Ambattur_Estate":(0.0030,0.0025,"left"), "Mylapore_Clinic":(0.0032,0.0020,"left"),
}
for ax, rk, ttl in [(ax1, "R0_Manual_Diesel", "A. R0: Manual Sequential Dispatch (Day 0)"), (ax2, "R2_MixedEV_ColdChain", "B. R2: 2-Opt EV Vans + Dedicated Pharma Van")]:
    for ri, ro in enumerate(vrp_json["routes"][rk]):
        pts = ro["coords"]
        rc = CORAL if ro["type"] == "PHARMA" else rpal[ri % len(rpal)]
        nst = len(ro["stops"]) - 2
        ax.plot([p[1] for p in pts], [p[0] for p in pts], color=rc, lw=2.0 if ro["type"]=="PHARMA" else 1.65,
                ls="--" if ro["type"]=="PHARMA" else "-", alpha=0.84,
                label=f"{'Pharma Van' if ro['type']=='PHARMA' else f'Van {ri+1}'} ({nst} {'stop' if nst==1 else 'stops'})")
    for _, sname, lat, lon, scat, _, _ in vrp_json["stops"]:
        ax.scatter(lon, lat, s=66, color=cat_c[scat], marker=cat_m[scat], edgecolor="white", lw=0.8, zorder=5)
        dx, dy, ha_ = offsets.get(sname, (0.0028, 0.0018, "left"))
        ax.text(lon + dx, lat + dy, sname.replace("_", " ").replace("Sholinganallur", "Sholing.").replace("Nungambakkam Elec", "Nungamb. Elec"),
                fontsize=5.5, color="#0F172A", fontweight="bold", ha=ha_, bbox=dict(facecolor="white", edgecolor="none", alpha=0.72, pad=0.25))
    ax.scatter([dlo], [dl], s=180, color="#991B1B", marker="*", edgecolor="white", lw=1.0, zorder=6)
    ax.text(dlo - 0.004, dl - 0.011, "Guindy DC", fontsize=6.7, color="#991B1B", fontweight="bold", ha="right", bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=0.35))
    ax.set_xlim(80.115, 80.305); ax.set_ylim(12.832, 13.132); ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)" if ax == ax1 else ""); ax.set_title(ttl, color=NAVY, loc="left", pad=8); ax.grid(True, alpha=0.35)
    ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor=BORDER, fontsize=6.3)
fig.suptitle("Chennai Metropolitan Last-Mile Routing: 2-Opt Eliminates Backtracking & Isolates Cold-Chain", fontsize=12.4, fontweight="bold", color=NAVY, y=0.97)
fig.text(0.5, 0.91, "16 real Chennai demand nodes from Guindy/South DC (haversine × 1.35 circuity). Triangles = Pharma Hospitals (1.9h SLA).", ha="center", fontsize=8.0, color=SLATE)
add_footer(fig, "Source: data/opt_vrp_routes.json (Day 0 sample). Day 0 general EV loops span 32.9–61.2 km. Author: Rajapandi D.")
plt.subplots_adjust(left=0.06, right=0.97, top=0.83, bottom=0.11)
fig.savefig("figures/fig06_opt_chennai_vrp_map.png", dpi=200, bbox_inches="tight", facecolor="white", pad_inches=0.15); plt.close(fig)

# FIG 07: Stage 4B Last-Mile VRP KPIs (Cost, CO2, SLA)
fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.9), gridspec_kw={"wspace": 0.28})
fig.patch.set_facecolor("white")
r_ord = ["R0_Manual_Diesel", "R1_2Opt_Diesel", "R2_MixedEV_ColdChain", "R3_Monsoon_StaticDiesel", "R4_Monsoon_EV_Dynamic"]
r_lbl = ["R0\nManual\nDiesel", "R1\n2-Opt\nDiesel", "R2\nMixed EV\n+Cold", "R3\nMonsoon\nStatic", "R4\nMonsoon\nEV+Dyn"]
r_col = [SLATE, INDIGO, TEAL, CORAL, "#0F766E"]
sr = df_vrp.set_index("scenario").loc[r_ord]; xr = np.arange(5)
axes[0].bar(xr, sr["mean_cost_day"]/1000.0, color=r_col, width=0.62, edgecolor="white")
for i, v in enumerate(sr["mean_cost_day"]/1000.0): axes[0].text(i, v+0.45, f"₹{v:.1f}k", ha="center", fontsize=6.9, fontweight="bold", color=r_col[i])
axes[0].set_ylim(0, 27.5); axes[0].set_ylabel("Mean Cost / Day (₹k)"); axes[0].set_title("A. Daily Operating + Penalty Cost", color=NAVY, loc="left", pad=8)

axes[1].bar(xr, sr["mean_co2_kg_day"], color=r_col, width=0.62, edgecolor="white")
for i, v in enumerate(sr["mean_co2_kg_day"]): axes[1].text(i, v+1.5, f"{v:.1f} kg", ha="center", fontsize=6.9, fontweight="bold", color=r_col[i])
axes[1].set_ylim(0, 92); axes[1].set_ylabel("CO₂ / Day (kg)"); axes[1].set_title("B. Daily Last-Mile CO₂ (−68% to −70%)", color=NAVY, loc="left", pad=8)

axes[2].bar(xr - 0.19, sr["all_sla_pct"], width=0.36, color=NAVY, label="All 16 Stops On-Time %")
axes[2].bar(xr + 0.19, sr["pharma_sla_pct"], width=0.36, color=TEAL, label="Pharma 1.9h SLA %")
for i in range(5): axes[2].text(i + 0.19, sr["pharma_sla_pct"].iloc[i]+1.5, f"{sr['pharma_sla_pct'].iloc[i]:.0f}%", ha="center", fontsize=6.3, fontweight="bold", color=TEAL)
axes[2].set_ylim(0, 114); axes[2].set_ylabel("On-Time Rate (%)"); axes[2].set_title("C. Time-Window SLA Compliance", color=NAVY, loc="left", pad=8)
axes[2].legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=True, facecolor="white", edgecolor=BORDER, fontsize=6.5)
for ax in axes:
    ax.axvline(2.5, color=SLATE, ls="--", lw=1.0); ax.set_xticks(xr); ax.set_xticklabels(r_lbl, fontsize=6.8, fontweight="bold"); ax.grid(True, axis="y")
    ax.text(1.0, ax.get_ylim()[1]*0.95, "H2 Normal", ha="center", fontsize=6.2, color=SLATE, fontweight="bold")
    ax.text(3.5, ax.get_ylim()[1]*0.95, "NE Monsoon", ha="center", fontsize=6.2, color=CORAL, fontweight="bold")
fig.suptitle("Chennai Last-Mile Fleet Scenarios: Electrification + Dynamic Rerouting Lead Every KPI", fontsize=12.4, fontweight="bold", color=NAVY, y=0.97)
fig.text(0.5, 0.905, "500 stochastic CRN days. R4 cuts NE Monsoon cost 35.0%, CO₂ 70.0%, & lifts Pharma SLA 39.9% → 71.5% vs R3 (40.7% rain).", ha="center", fontsize=8.0, color=SLATE)
add_footer(fig, "Source: tables/opt_vrp_scenarios.csv. EV indirect CO₂ = 0.068 kg/km; Diesel = 0.245 kg/km. Author: Rajapandi D.")
plt.subplots_adjust(left=0.06, right=0.97, top=0.81, bottom=0.22)
fig.savefig("figures/fig07_opt_vrp_kpis.png", dpi=200, bbox_inches="tight", facecolor="white", pad_inches=0.15); plt.close(fig)

# FIG 08: Stage 5A Dual-ML Inventory Monte Carlo (E0-E3 & E3 Violin/CVaR95)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.0), gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.26})
fig.patch.set_facecolor("white")
eo = ["E0_Normal_H2", "E1_Diwali_Surge30", "E2_Monsoon_Spike", "E3_Perfect_Storm"]
el = ["E0\nNormal H2", "E1\nDiwali+30%", "E2\nMonsoon", "E3\nPerf. Storm"]
pc_map = [CORAL, INDIGO, AMBER, TEAL]
pl_lbl = ["P1: Static (s,Q)", "P2: HistGBR (s,S)", "P3: Newsvendor Qopt", "P4: Dual-ML Adaptive"]
xi = np.arange(4); wi = 0.19
for pi, (pol, plbl, pcol) in enumerate(zip(POLS, pl_lbl, pc_map)):
    sub = df_inv[df_inv["policy"] == pol].set_index("env").loc[eo]
    xp = xi + (pi - 1.5) * wi
    ax1.bar(xp, sub["mean_cost_lakh"], width=wi*0.92, color=pcol, edgecolor="white", label=plbl)
    ax1.errorbar(xp, sub["mean_cost_lakh"], yerr=[np.zeros(4), sub["p95_lakh"].values - sub["mean_cost_lakh"].values],
                 fmt="none", ecolor="#0F172A", lw=0.9, capsize=2.0)
ax1.set_xticks(xi); ax1.set_xticklabels(el, fontsize=7.6, fontweight="bold")
ax1.set_ylim(0, 610); ax1.set_ylabel("184-Day Total Cost (₹ Lakhs, Whisker = P95)")
ax1.set_title("A. Dual-ML Inventory Cost Across 4 Environments", color=NAVY, loc="left", pad=8)
ax1.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", edgecolor=BORDER, fontsize=6.5); ax1.grid(True, axis="y")

e3_arrs = [rep_e3[p] for p in POLS]
vp = ax2.violinplot(e3_arrs, positions=np.arange(4), showmeans=True, showextrema=False, widths=0.66)
for b, col in zip(vp["bodies"], pc_map): b.set_facecolor(col); b.set_edgecolor("white"); b.set_alpha(0.75)
vp["cmeans"].set_color("#0F172A"); vp["cmeans"].set_linewidth(1.8)
for i, arr in enumerate(e3_arrs):
    cv = arr[arr >= np.percentile(arr, 95)].mean()
    ax2.scatter([i], [cv], color="#991B1B", marker="D", s=38, zorder=5, label="CVaR₉₅ Tail Mean" if i==0 else None)
    ax2.text(i, cv + 10, f"CVaR\n₹{cv:.0f}L", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color="#991B1B")
ax2.set_xticks(range(4)); ax2.set_xticklabels(["P1\nStatic", "P2\nHistGBR", "P3\nQopt", "P4\nDual-ML"], fontsize=7.6, fontweight="bold")
ax2.set_ylim(250, 615); ax2.set_ylabel("E3 Cost Distribution (₹ Lakhs)")
ax2.set_title("B. E3 Perfect Storm Spread & CVaR₉₅ (1,000 Reps)", color=NAVY, loc="left", pad=8)
ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=BORDER, fontsize=6.7); ax2.grid(True, axis="y")
p1e3 = df_inv[(df_inv["env"]=="E3_Perfect_Storm")&(df_inv["policy"]=="P1_Static_sQ")].iloc[0]
p4e3 = df_inv[(df_inv["env"]=="E3_Perfect_Storm")&(df_inv["policy"]=="P4_DualML_Adaptive")].iloc[0]
fig.suptitle("Dual-ML Inventory Simulation: Pairing Demand + Delay-Risk ML Cuts Storm Cost Sharply", fontsize=12.4, fontweight="bold", color=NAVY, y=0.97)
fig.text(0.5, 0.905, f"P4 uses HistGBR_L2 demand + HistGBR_Clf p_delay (lower cost in all 1,000 CRN runs). E3 saves ₹{p1e3['mean_cost_lakh']-p4e3['mean_cost_lakh']:.2f}L (Fill: {p1e3['fill_rate_pct']:.1f}% → {p4e3['fill_rate_pct']:.1f}%).", ha="center", fontsize=7.9, color=SLATE)
add_footer(fig, "Source: tables/sim_dualml_inventory_matrix.csv (1,000 CRN reps × 184 days × 16 lanes). Author: Rajapandi D.")
plt.subplots_adjust(left=0.06, right=0.97, top=0.82, bottom=0.14)
fig.savefig("figures/fig08_sim_dualml_inventory.png", dpi=200, bbox_inches="tight", facecolor="white", pad_inches=0.15); plt.close(fig)

# FIG 09: Stage 5B Dock Scheduling DES (Chennai_South_DC)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.0), gridspec_kw={"width_ratios": [1.16, 1.0], "wspace": 0.25})
fig.patch.set_facecolor("white")
for sn, sl, sc, sls in [("D0_Base_3Docks","D0: 3 Docks Unslotted",CORAL,"--"), ("D2_Slot_PharmaPri","D2: 3 Docks + Appt & Priority",TEAL,"-"),
                         ("D3_Diwali40_Unprep","D3: Diwali +40% (Unprep.)","#991B1B","-"), ("D4_Diwali40_FlexSlot","D4: Diwali +40% (Flex+Slot)",NAVY,"-.")]:
    sub = df_des_hr[df_des_hr["scenario"] == sn].sort_values("hour")
    ax1.plot(sub["hour"], sub["mean_wait"], color=sc, ls=sls, lw=2.2, label=sl)
ax1.axhline(60, color=AMBER, ls=":", lw=1.2); ax1.text(0.5, 63, "Detention Trigger (60 min)", fontsize=6.6, color="#B45309", fontweight="bold")
ax1.set_xticks([0,4,8,12,16,20,23]); ax1.set_xticklabels(["00h","04h","08h","12h","16h","20h","23h"])
ax1.set_xlabel("Hour of Day"); ax1.set_ylabel("Mean Truck Wait (Minutes)")
ax1.set_title("A. 24-Hr Truck Congestion Curve (500 Reps)", color=NAVY, loc="left", pad=8)
ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=BORDER, fontsize=6.8); ax1.grid(True)

do = ["D0_Base_3Docks","D1_AddBay_4Docks","D2_Slot_PharmaPri","D3_Diwali40_Unprep","D4_Diwali40_FlexSlot"]
dlb = ["D0\n3-Dock\nBase","D1\n+1 Bay\n(4 Docks)","D2\nAppt+\nPriority","D3\nDiwali\nUnprep.","D4\nDiwali\nFlex+Slot"]
sd = df_des.set_index("scenario").loc[do]; xd = np.arange(5)
fv = sd["fixed_tech_inr"].values/1000; dv = sd["detention_inr"].values/1000; pv = sd["pharma_pen_inr"].values/1000
ax2.bar(xd, fv, width=0.60, color=NAVY, label="Fixed Bays + Tech/Flex")
ax2.bar(xd, dv, bottom=fv, width=0.60, color=AMBER, label="Detention (>60m)")
ax2.bar(xd, pv, bottom=fv+dv, width=0.60, color=CORAL, label="Pharma Breach (>30m)")
for i in range(5):
    tk = fv[i]+dv[i]+pv[i]
    ax2.text(i, tk+2.0, f"₹{tk:.1f}k\n(Ph:{sd['pharma_breach_pct'].iloc[i]:.1f}%)", ha="center", fontsize=6.5, fontweight="bold", color=NAVY)
ax2.set_xticks(xd); ax2.set_xticklabels(dlb, fontsize=6.9, fontweight="bold"); ax2.set_ylim(0, 120); ax2.set_ylabel("Daily Cost (₹k)")
ax2.set_title("B. Dock Cost & Pharma Cold-Chain Breach %", color=NAVY, loc="left", pad=8)
ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=BORDER, fontsize=6.5); ax2.grid(True, axis="y")
fig.suptitle("DES Dock Scheduling (Chennai_South_DC): Slotting Beats Capex; Diwali Needs Flex Capacity", fontsize=12.4, fontweight="bold", color=NAVY, y=0.97)
d0_r, d2_r = df_des.iloc[0], df_des.iloc[2]
d2_sv = -float(pd.read_csv("tables/sim_dock_pairwise_tests.csv").iloc[1]["cost_diff_day"])
fig.text(0.5, 0.905, f"Pure-Python heapq DES (500 reps × 24h). D2 cuts wait {(d0_r['mean_wait_min']-d2_r['mean_wait_min'])/d0_r['mean_wait_min']*100:.1f}% ({d0_r['mean_wait_min']:.2f} → {d2_r['mean_wait_min']:.2f} min) & saves ₹{d2_sv:,.0f}/day vs D0.", ha="center", fontsize=7.9, color=SLATE)
add_footer(fig, "Source: tables/sim_dock_scenarios.csv (Seed 20260201). Author: Rajapandi D.")
plt.subplots_adjust(left=0.06, right=0.97, top=0.82, bottom=0.16)
fig.savefig("figures/fig09_sim_dock_des.png", dpi=200, bbox_inches="tight", facecolor="white", pad_inches=0.15); plt.close(fig)

# FIG 10: OAT Sensitivity Tornado + Integrated Efficiency Levers (Non-Overlapping!)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.0), gridspec_kw={"width_ratios": [1.14, 1.0], "wspace": 0.28})
fig.patch.set_facecolor("white")
ys = np.arange(len(df_sens))
ax1.axvline(0, color=NAVY, lw=1.3)
ax1.barh(ys, df_sens["delta_low"], height=0.58, color=TEAL, label="Favorable Case (−Δ Cost)")
ax1.barh(ys, df_sens["delta_high"], height=0.58, color=CORAL, label="Adverse Case (+Δ Cost)")
for i, r in df_sens.iterrows():
    if r["delta_low"] < -0.5: ax1.text(r["delta_low"]-1.2, i, f"{r['delta_low']:+.1f}L", va="center", ha="right", fontsize=6.5, fontweight="bold", color=TEAL)
    if r["delta_high"] > 0.5: ax1.text(r["delta_high"]+1.2, i, f"{r['delta_high']:+.1f}L", va="center", ha="left", fontsize=6.5, fontweight="bold", color=CORAL)
ax1.set_yticks(ys); ax1.set_yticklabels(df_sens["driver"], fontsize=7.2, fontweight="bold")
ax1.set_xlim(-62, 68); ax1.set_xlabel(f"Δ 184-Day Cost vs. Base (₹{base_s:.1f}L)")
ax1.set_title("A. OAT Sensitivity Tornado (P4 Under E3 Storm)", color=NAVY, loc="left", pad=8)
ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=BORDER, fontsize=6.7); ax1.grid(True, axis="x")

# Compute exact standalone annualized levers (cleanly labeled as partial overlap!)
s0b_c = float(df_net[df_net["scenario"]=="S0b_Legacy_RoadNoSLA"]["total_cost_lakh"].iloc[0])
s1_c  = float(df_net[df_net["scenario"]=="S1_CostOpt_MILP"]["total_cost_lakh"].iloc[0])
e0_p1_c = float(df_inv[(df_inv["env"]=="E0_Normal_H2")&(df_inv["policy"]=="P1_Static_sQ")]["mean_cost_lakh"].iloc[0])
e0_p4_c = float(df_inv[(df_inv["env"]=="E0_Normal_H2")&(df_inv["policy"]=="P4_DualML_Adaptive")]["mean_cost_lakh"].iloc[0])
r2_sv_d = -float(df_vrp_pt[df_vrp_pt["comparison"]=="R2_MixedEV_ColdChain vs R0_Manual_Diesel"]["cost_diff_day"].iloc[0])
l_net = (s0b_c - s1_c) * (365.0 / 30.0)
l_inv = (e0_p1_c - e0_p4_c) * (365.0 / 184.0)
l_dk  = d2_sv * 365.0 / 1e5
l_ev  = r2_sv_d * 365.0 / 1e5
levs = [("MILP Network\n(S1 vs S0b)", l_net, TEAL), ("Dual-ML Inv.\n(P4 vs P1, E0)", l_inv, NAVY),
        ("Dock Slotting\n(D2 vs D0)", l_dk, INDIGO), ("EV + 2-Opt\n(R2 vs R0)", l_ev, AMBER)]
vals_l = [x[1] for x in levs]; tot_l = sum(vals_l)
bots = [0.0, vals_l[0], sum(vals_l[:2]), sum(vals_l[:3])]
for i, (lb, v, col) in enumerate(levs):
    ax2.bar(i, v, bottom=bots[i], width=0.56, color=col, edgecolor="white")
    ax2.text(i, bots[i]+v+7, f"+₹{v:.1f}L", ha="center", fontsize=6.9, fontweight="bold", color=col if col!=AMBER else "#B45309")
ax2.bar(4, tot_l, width=0.56, color=CORAL, edgecolor="white")
ax2.text(4, tot_l+7, f"₹{tot_l:.1f}L/yr\n(~₹{tot_l/100:.2f} Cr)", ha="center", fontsize=7.0, fontweight="bold", color=CORAL)
ax2.set_xticks(range(5)); ax2.set_xticklabels([x[0] for x in levs] + ["Gross Sum*\n(Overlap)"], fontsize=6.5, fontweight="bold")
ax2.set_ylim(0, tot_l + 68); ax2.set_ylabel("Annualized Impact (₹ Lakhs / yr)")
ax2.set_title("B. Indicative Annualized Value Stack (*Partial Overlap)", color=NAVY, loc="left", pad=8); ax2.grid(True, axis="y")
fig.suptitle("Sensitivity & Executive Impact: Fuel, Surge & Monsoon Lead Risk Dominate Cost Exposure", fontsize=12.4, fontweight="bold", color=NAVY, y=0.97)
fig.text(0.5, 0.905, "Tornado uses 300 CRN reps/bound. *Gross stack omits partial freight/holding overlap (net realistic budget target ≈ 68–80% of gross).", ha="center", fontsize=7.8, color=SLATE)
add_footer(fig, f"Source: tables/sim_sensitivity_tornado.csv & pairwise tables (S1 vs S0b excl. ₹164.1L SLA penalty). Author: Rajapandi D.")
plt.subplots_adjust(left=0.14, right=0.97, top=0.82, bottom=0.16)
fig.savefig("figures/fig10_sensitivity_and_roadmap.png", dpi=200, bbox_inches="tight", facecolor="white", pad_inches=0.15); plt.close(fig)

print(f"05_simulation_validation_and_figures.py completed in {time.time()-t0:.1f}s!")
print("\n--- Stage 5A: Dual-ML Inventory (E0 & E3) ---")
print(df_inv[df_inv["env"].isin(["E0_Normal_H2", "E3_Perfect_Storm"])][["env","policy","mean_cost_lakh","cvar95_lakh","hold_lakh","stockout_lakh","fill_rate_pct","avg_doi_days"]].to_string(index=False))
print("\n--- Stage 5A Pairwise vs P1 ---")
print(pd.DataFrame(inv_tests).query("policy_vs_P1=='P4_DualML_Adaptive'").to_string(index=False))
print("\n--- Stage 5B: Dock DES (Chennai_South_DC) ---")
print(df_des[["scenario","bays","mean_wait_min","p95_wait_min","pharma_breach_pct","util_pct","total_cost_day"]].to_string(index=False))
print("DES pairwise:\n", pd.DataFrame(des_tests).to_string(index=False))
print("\n--- Stage 5C: Tornado ---")
print(df_sens.sort_values("swing_lakh", ascending=False).to_string(index=False))
print(f"\nAnnualized Indicative Stack: MILP(S1 vs S0b)={l_net:.2f} + Inv(P4 vs P1,E0)={l_inv:.2f} + Dock={l_dk:.2f} + EV={l_ev:.2f} = {tot_l:.2f} L/yr (~₹{tot_l/100:.2f} Cr/yr)")
print("Figures generated:", len(os.listdir("figures")), sorted(os.listdir("figures")))
