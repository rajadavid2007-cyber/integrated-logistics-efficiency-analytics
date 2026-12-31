"""
04_network_and_routing_optimization.py
Integrated Logistics Efficiency Project — Stage 4: Prescriptive Optimization
Author: Rajapandi D

Connects Stage 3's FRESH H2 2025 ML predictions (data/holdout_dual_ml_preds.csv)
directly into TWO exact/heuristic optimization layers:

  Part 4A — 3-Echelon Multi-Modal Network Flow & DC Selection MILP (SciPy HiGHS)
    4 Plants x 6 Candidate DCs x 4 Market Zones x 4 Products x 3 Freight Modes.
    Solves:
      - S0_Legacy_RoadOnly    (4 legacy DCs fixed, Road_FTL only)
      - S1_CostOpt_MILP       (unconstrained optimal DC selection & multi-modal flow)
      - S2_Pareto_Frontier    (8 epsilon-constraint CO2 caps -> S2_GreenKnee)
      - S3_OctPeak_FrozenS1   vs. S3_OctPeak_ReOpt (stress-test peak demand month!)
      - S4_Value_of_Forecast  (Naive vs HistGBR_L2 vs Qopt vs Oracle actuals)

  Part 4B — Last-Mile CVRP-TW Route Optimization (Chennai Metro, 16 Real Nodes)
    Greedy Nearest-Neighbor + 2-opt local search across 500 stochastic CRN days:
      R0 (Manual Diesel), R1 (2-Opt Diesel), R2 (Mixed EV + Dedicated Pharma),
      R3 (NE Monsoon Static Diesel), R4 (NE Monsoon EV + Dynamic Rerouting).
"""
import json
import math
import os
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import LinearConstraint, Bounds, milp
from scipy.sparse import lil_matrix

t0 = time.time()
os.makedirs("data", exist_ok=True)
os.makedirs("tables", exist_ok=True)

cfg = json.load(open("data/network_config.json", encoding="utf-8"))
p2d_df = pd.read_csv("data/distances_plant_to_dc.csv")
d2m_df = pd.read_csv("data/distances_dc_to_market.csv")
hold = pd.read_csv("data/holdout_dual_ml_preds.csv", parse_dates=["date"])

PLANTS   = list(cfg["plants"].keys())
DCS      = list(cfg["dcs"].keys())
MARKETS  = cfg["markets"]
PRODUCTS = list(cfg["products"].keys())
MODES    = list(cfg["modes"].keys())

P2D = {(r.plant, r.dc): float(r.road_km) for r in p2d_df.itertuples()}
D2M = {(r.dc, r.market): float(r.road_km) for r in d2m_df.itertuples()}

# Build monthly (30-day equivalent) demand dicts directly from Stage 3 holdout_dual_ml_preds.csv!
def make_monthly_dem(df_sub, col):
    days = df_sub["date"].nunique()
    scale = 30.0 / max(1, days)
    out = {}
    for (hub, cat), g in df_sub.groupby(["hub", "category"]):
        out[f"{hub}__{cat}"] = float(g[col].sum() * scale)
    return out

oct_sub = hold[hold["date"].dt.month == 10]
DEMANDS = {
    "H2_Avg_Actual":  make_monthly_dem(hold, "demand_units"),
    "H2_Avg_Naive":   make_monthly_dem(hold, "pred_naive"),
    "H2_Avg_HistGBR": make_monthly_dem(hold, "pred_hgb"),
    "H2_Avg_Qopt":    make_monthly_dem(hold, "pred_qopt"),
    "OctPeak_Actual": make_monthly_dem(oct_sub, "demand_units"),
    "OctPeak_HistGBR":make_monthly_dem(oct_sub, "pred_hgb"),
}

# ==============================================================================
# PART 4A: MILP Formulation Builder (SciPy HiGHS)
# ==============================================================================
# Variable indexing:
#   y[j]            binary: DC j open
#   z[j]            binary: DC j expanded (+exp_cap)
#   x[i,j,p,m]      continuous >=0: units shipped plant i -> DC j, product p, mode m (valid only)
#   w[j,k,p]        continuous >=0: units shipped DC j -> market k, product p
#   u[k,p]          continuous >=0: unmet demand penalty variable at market k, product p

def build_and_solve_milp(
    name, dem_dict,
    fixed_open=None, road_only=False, co2_cap_t=None,
    fuel_mult=1.0, enforce_sla=True,
):
    x_keys = []
    for i in PLANTS:
        for j in DCS:
            dist = P2D[(i, j)]
            for p in PRODUCTS:
                pr = cfg["products"][p]
                if not cfg["plants"][i]["mfg_ok"][p]:
                    continue
                for m in MODES:
                    if road_only and m != "Road_FTL":
                        continue
                    md = cfg["modes"][m]
                    if m == "Rail_Intermodal" and (not pr["rail_ok"] or dist < md["min_km"]):
                        continue
                    if m == "Air_Express" and (not pr["air_ok"] or dist < md["min_km"]):
                        continue
                    # Primary transit check against product SLA (reserve 0.35d minimum for local leg)
                    t_prim = dist / md["km_per_day"] + md["term_days"]
                    if enforce_sla and t_prim + 0.35 > pr["sla_days"] and m != "Air_Express":
                        continue
                    x_keys.append((i, j, p, m))

    w_keys = []
    for j in DCS:
        for k in MARKETS:
            dk = D2M[(j, k)]
            for p in PRODUCTS:
                pr = cfg["products"][p]
                t_lm = dk / cfg["lm"]["km_per_day"] + cfg["lm"]["fixed_days"]
                if enforce_sla and t_lm > pr["sla_days"]:
                    continue
                w_keys.append((j, k, p))

    u_keys = [(k, p) for k in MARKETS for p in PRODUCTS]

    off_y = 0
    off_z = off_y + len(DCS)
    off_x = off_z + len(DCS)
    off_w = off_x + len(x_keys)
    off_u = off_w + len(w_keys)
    n_vars = off_u + len(u_keys)

    idx_x = {k_: off_x + n for n, k_ in enumerate(x_keys)}
    idx_w = {k_: off_w + n for n, k_ in enumerate(w_keys)}
    idx_u = {k_: off_u + n for n, k_ in enumerate(u_keys)}

    c = np.zeros(n_vars)
    lb = np.zeros(n_vars)
    ub = np.full(n_vars, np.inf)
    integrality = np.zeros(n_vars, dtype=int)
    co2_vec = np.zeros(n_vars)  # tonnes CO2 per unit

    for j_i, j in enumerate(DCS):
        c[off_y + j_i] = cfg["dcs"][j]["fixed_inr"]
        c[off_z + j_i] = cfg["dcs"][j]["exp_cost_inr"]
        ub[off_y + j_i] = 1.0; ub[off_z + j_i] = 1.0
        integrality[off_y + j_i] = 1; integrality[off_z + j_i] = 1
        if fixed_open is not None:
            lb[off_y + j_i] = 1.0 if j in fixed_open else 0.0
            ub[off_y + j_i] = 1.0 if j in fixed_open else 0.0

    # Primary flow cost (mfg + freight) & CO2
    x_mfg_c = np.zeros(len(x_keys))
    x_fr_c  = np.zeros(len(x_keys))
    for n, (i, j, p, m) in enumerate(x_keys):
        wt_t = cfg["products"][p]["wt_kg"] / 1000.0
        dist = P2D[(i, j)]
        md = cfg["modes"][m]
        p_cm = cfg["pharma_cost_mult"].get(m, 1.0) if p == "Pharma_ColdChain" else 1.0
        p_em = cfg["pharma_co2_mult"].get(m, 1.0) if p == "Pharma_ColdChain" else 1.0
        fr_m = fuel_mult if m == "Road_FTL" else 1.0
        mfg_u = cfg["plants"][i]["unit_cost"][p]
        fr_u  = wt_t * dist * md["inr_per_tkm"] * p_cm * fr_m
        x_mfg_c[n] = mfg_u; x_fr_c[n] = fr_u
        c[off_x + n] = mfg_u + fr_u
        co2_vec[off_x + n] = (wt_t * dist * md["co2_kg_per_tkm"] * p_em) / 1000.0  # tonnes

    # Secondary flow cost (DC handle + last-mile freight) & CO2
    w_hnd_c = np.zeros(len(w_keys))
    w_lm_c  = np.zeros(len(w_keys))
    for n, (j, k, p) in enumerate(w_keys):
        wt_t = cfg["products"][p]["wt_kg"] / 1000.0
        dk = D2M[(j, k)]
        is_ph = (p == "Pharma_ColdChain")
        hnd_u = cfg["dcs"][j]["cold_handle_inr"] if is_ph else cfg["dcs"][j]["handle_inr"]
        lm_u  = wt_t * dk * cfg["lm"]["inr_per_tkm"] * (cfg["lm"]["pharma_mult"] if is_ph else 1.0) * fuel_mult
        w_hnd_c[n] = hnd_u; w_lm_c[n] = lm_u
        c[off_w + n] = hnd_u + lm_u
        co2_vec[off_w + n] = (wt_t * dk * cfg["lm"]["co2_kg_per_tkm"]) / 1000.0

    for n, (k, p) in enumerate(u_keys):
        c[off_u + n] = cfg["products"][p]["penalty_inr"]

    # Constraints
    rows_A = []
    lb_c, ub_c = [], []

    # 1. Market demand satisfaction: sum_j w[j,k,p] + u[k,p] == dem
    for k in MARKETS:
        for p in PRODUCTS:
            r = np.zeros(n_vars)
            for j in DCS:
                if (j, k, p) in idx_w: r[idx_w[(j, k, p)]] = 1.0
            r[idx_u[(k, p)]] = 1.0
            d_val = dem_dict[f"{k}__{p}"]
            rows_A.append(r); lb_c.append(d_val); ub_c.append(d_val)

    # 2. DC flow conservation: sum_i,m x[i,j,p,m] - sum_k w[j,k,p] == 0
    for j in DCS:
        for p in PRODUCTS:
            r = np.zeros(n_vars)
            for i in PLANTS:
                for m in MODES:
                    if (i, j, p, m) in idx_x: r[idx_x[(i, j, p, m)]] = 1.0
            for k in MARKETS:
                if (j, k, p) in idx_w: r[idx_w[(j, k, p)]] = -1.0
            rows_A.append(r); lb_c.append(0.0); ub_c.append(0.0)

    # 3. Plant capacity
    for i in PLANTS:
        r = np.zeros(n_vars)
        for j in DCS:
            for p in PRODUCTS:
                for m in MODES:
                    if (i, j, p, m) in idx_x: r[idx_x[(i, j, p, m)]] = 1.0
        rows_A.append(r); lb_c.append(-np.inf); ub_c.append(cfg["plants"][i]["cap_units"])

    # 4. DC total capacity <= base_cap*y + exp_cap*z
    for j_i, j in enumerate(DCS):
        r = np.zeros(n_vars)
        for k in MARKETS:
            for p in PRODUCTS:
                if (j, k, p) in idx_w: r[idx_w[(j, k, p)]] = 1.0
        r[off_y + j_i] = -cfg["dcs"][j]["base_cap"]
        r[off_z + j_i] = -cfg["dcs"][j]["exp_cap"]
        rows_A.append(r); lb_c.append(-np.inf); ub_c.append(0.0)

    # 5. DC cold-chain capacity <= cold_cap*y
    for j_i, j in enumerate(DCS):
        r = np.zeros(n_vars)
        for k in MARKETS:
            if (j, k, "Pharma_ColdChain") in idx_w: r[idx_w[(j, k, "Pharma_ColdChain")]] = 1.0
        r[off_y + j_i] = -cfg["dcs"][j]["cold_cap"]
        rows_A.append(r); lb_c.append(-np.inf); ub_c.append(0.0)

    # 6. Expansion only if open: z[j] - y[j] <= 0
    for j_i in range(len(DCS)):
        r = np.zeros(n_vars)
        r[off_z + j_i] = 1.0; r[off_y + j_i] = -1.0
        rows_A.append(r); lb_c.append(-np.inf); ub_c.append(0.0)

    # 7. Optional CO2 cap (epsilon-constraint Pareto)
    if co2_cap_t is not None:
        rows_A.append(co2_vec.copy()); lb_c.append(-np.inf); ub_c.append(co2_cap_t)

    A_mat = lil_matrix(np.vstack(rows_A)).tocsc()
    res = milp(c=c, constraints=LinearConstraint(A_mat, lb_c, ub_c), integrality=integrality, bounds=Bounds(lb, ub))
    if not res.success:
        return {"scenario": name, "success": False}

    sol = res.x
    xs = sol[off_x:off_w]; ws = sol[off_w:off_u]; us = sol[off_u:]
    ys = sol[off_y:off_z]; zs = sol[off_z:off_x]

    tot_dem = sum(dem_dict.values())
    short_u = float(us.sum())
    tot_co2 = float(co2_vec @ sol)

    # Mode share by units
    mode_u = {m: 0.0 for m in MODES}
    for n, (i, j, p, m) in enumerate(x_keys):
        mode_u[m] += float(xs[n])
    sum_mu = max(1.0, sum(mode_u.values()))

    open_dcs = [DCS[j_i] for j_i in range(len(DCS)) if ys[j_i] > 0.5]
    exp_dcs  = [DCS[j_i] for j_i in range(len(DCS)) if zs[j_i] > 0.5]

    return {
        "scenario": name, "success": True,
        "total_cost_lakh": round(float(res.fun) / 1e5, 2),
        "mfg_lakh": round(float((x_mfg_c * xs).sum()) / 1e5, 2),
        "primary_fr_lakh": round(float((x_fr_c * xs).sum()) / 1e5, 2),
        "lm_fr_lakh": round(float((w_lm_c * ws).sum()) / 1e5, 2),
        "dc_handle_lakh": round(float((w_hnd_c * ws).sum()) / 1e5, 2),
        "dc_fixed_lakh": round(float(sum(ys[ji]*cfg["dcs"][DCS[ji]]["fixed_inr"] + zs[ji]*cfg["dcs"][DCS[ji]]["exp_cost_inr"] for ji in range(len(DCS)))) / 1e5, 2),
        "shortfall_lakh": round(float((c[off_u:] * us).sum()) / 1e5, 2),
        "co2_tonnes": round(tot_co2, 2),
        "fill_rate_pct": round((1.0 - short_u / tot_dem) * 100.0, 2),
        "open_dcs": ", ".join([d.replace("_DC", "") for d in open_dcs]),
        "exp_dcs": ", ".join([d.replace("_DC", "") for d in exp_dcs]) if exp_dcs else "None",
        "road_pct": round(mode_u["Road_FTL"] / sum_mu * 100.0, 1),
        "rail_pct": round(mode_u["Rail_Intermodal"] / sum_mu * 100.0, 1),
        "air_pct":  round(mode_u["Air_Express"] / sum_mu * 100.0, 1),
        "_open_list": open_dcs,
    }

legacy_dcs = [d for d in DCS if cfg["dcs"][d]["legacy"] == 1]
s0 = build_and_solve_milp("S0_Legacy_RoadOnly", DEMANDS["H2_Avg_Actual"], fixed_open=legacy_dcs, road_only=True)
s0b = build_and_solve_milp("S0b_Legacy_RoadNoSLA", DEMANDS["H2_Avg_Actual"], fixed_open=legacy_dcs, road_only=True, enforce_sla=False)
s1 = build_and_solve_milp("S1_CostOpt_MILP",    DEMANDS["H2_Avg_Actual"])
s1_fc = build_and_solve_milp("S1_HistGBR_Input", DEMANDS["H2_Avg_HistGBR"])
s1_nv = build_and_solve_milp("S1_Naive_Input",   DEMANDS["H2_Avg_Naive"])
s1_qo = build_and_solve_milp("S1_Qopt_Input",    DEMANDS["H2_Avg_Qopt"])
s3_froz = build_and_solve_milp("S3a_OctPeak_FrozenS1", DEMANDS["OctPeak_Actual"], fixed_open=s1["_open_list"])
s3_reop = build_and_solve_milp("S3b_OctPeak_ReOpt",    DEMANDS["OctPeak_Actual"])

# Pareto frontier (8 epsilon-constraint CO2 caps between 10t and S1's CO2)
co2_caps = np.linspace(min(10.0, s1["co2_tonnes"] * 0.40), s1["co2_tonnes"], 8)
pareto_rows = []
for pi, cap in enumerate(co2_caps):
    pr_res = build_and_solve_milp(f"Pareto_{pi+1}", DEMANDS["H2_Avg_Actual"], co2_cap_t=float(cap))
    if pr_res["success"]:
        pareto_rows.append({
            "point": pi + 1, "co2_cap_t": round(float(cap), 2),
            "co2_actual_t": pr_res["co2_tonnes"],
            "total_cost_lakh": pr_res["total_cost_lakh"],
            "road_pct": pr_res["road_pct"], "rail_pct": pr_res["rail_pct"],
            "open_dcs": pr_res["open_dcs"], "exp_dcs": pr_res["exp_dcs"],
        })
df_par = pd.DataFrame(pareto_rows)
df_par.to_csv("tables/opt_pareto_frontier.csv", index=False)

# Pick Green Knee automatically: min normalized Euclidean distance to utopia (min cost, min CO2)
c_norm = (df_par["total_cost_lakh"] - df_par["total_cost_lakh"].min()) / max(1e-6, df_par["total_cost_lakh"].max() - df_par["total_cost_lakh"].min())
e_norm = (df_par["co2_actual_t"] - df_par["co2_actual_t"].min()) / max(1e-6, df_par["co2_actual_t"].max() - df_par["co2_actual_t"].min())
knee_idx = int(np.argmin(np.sqrt(c_norm**2 + e_norm**2)))
knee_cap = float(df_par.iloc[knee_idx]["co2_cap_t"])
s2_knee = build_and_solve_milp("S2_GreenKnee_MILP", DEMANDS["H2_Avg_Actual"], co2_cap_t=knee_cap)

net_list = [s0, s0b, s1, s2_knee, s1_fc, s1_nv, s1_qo, s3_froz, s3_reop]
df_net = pd.DataFrame([{k: v for k, v in d.items() if k != "_open_list"} for d in net_list])
df_net.to_csv("tables/opt_network_scenarios.csv", index=False)

with open("data/opt_dc_assignments.json", "w", encoding="utf-8") as f:
    json.dump({"s1_open": s1["_open_list"], "s2_knee_open": s2_knee["_open_list"], "knee_point_idx": int(knee_idx + 1), "s2_knee_co2_cap": round(knee_cap, 2)}, f, indent=2)

# ==============================================================================
# PART 4B: Last-Mile CVRP-TW Optimization (Chennai Metro, 16 Real Stops)
# ==============================================================================
DEPOT = (13.0067, 80.2206)  # Chennai_South_DC (Guindy node)
STOPS = [
    (1,  "Apollo_Greams",        13.0630, 80.2512, "Pharma",      28, 1.9),
    (2,  "MIOT_Hospital",        13.0213, 80.1846, "Pharma",      24, 1.9),
    (3,  "Fortis_Malar",         13.0085, 80.2582, "Pharma",      22, 1.9),
    (4,  "T_Nagar_Retail",       13.0418, 80.2341, "Apparel",     32, 3.6),
    (5,  "Velachery_Phoenix",    12.9912, 80.2168, "Apparel",     30, 3.8),
    (6,  "Anna_Nagar_West",      13.0850, 80.2101, "FMCG",        44, 4.0),
    (7,  "Porur_Hub",            13.0382, 80.1565, "FMCG",        38, 4.0),
    (8,  "Tambaram_East",        12.9249, 80.1275, "FMCG",        40, 4.2),
    (9,  "OMR_Sholinganallur",   12.9010, 80.2279, "Electronics", 22, 3.5),
    (10, "Adyar_Depot",          13.0012, 80.2565, "FMCG",        36, 4.0),
    (11, "Chromepet_Store",      12.9516, 80.1462, "Apparel",     26, 3.8),
    (12, "OMR_Navalur",          12.8459, 80.2265, "Electronics", 20, 3.5),
    (13, "Mylapore_Clinic",      13.0368, 80.2676, "Pharma",      20, 1.9),
    (14, "Ambattur_Estate",      13.1143, 80.1548, "FMCG",        42, 4.2),
    (15, "Nungambakkam_Elec",    13.0569, 80.2425, "Electronics", 18, 3.5),
    (16, "Medavakkam_Market",    12.9171, 80.1923, "Apparel",     24, 3.8),
]
WT_CAT = {"FMCG": 4.2, "Apparel": 1.4, "Electronics": 3.5, "Pharma": 1.8}

def haversine_road_km(p1, p2, circuity=1.35):
    la1, lo1, la2, lo2 = map(math.radians, [p1[0], p1[1], p2[0], p2[1]])
    a = math.sin((la2 - la1) / 2)**2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2)**2
    return 6371.0 * 2.0 * math.asin(math.sqrt(a)) * circuity

ALL_PTS = [DEPOT] + [(s[2], s[3]) for s in STOPS]
DIST = np.array([[haversine_road_km(a, b) for b in ALL_PTS] for a in ALL_PTS])

def route_distance(seq):
    if not seq: return 0.0
    d = DIST[0, seq[0]]
    for k in range(len(seq) - 1): d += DIST[seq[k], seq[k + 1]]
    return d + DIST[seq[-1], 0]

def two_opt(seq):
    best = list(seq); improved = True
    while improved:
        improved = False
        for i in range(len(best) - 1):
            for j in range(i + 1, len(best)):
                cand = best[:i] + best[i:j + 1][::-1] + best[j + 1:]
                if route_distance(cand) + 1e-6 < route_distance(best):
                    best = cand; improved = True
    return best

def build_routes_greedy(stop_indices, demands_kg, cap_kg, use_2opt=True, pharma_first=False):
    remaining = set(stop_indices); routes = []
    while remaining:
        cur, load, r = 0, 0.0, []
        while remaining:
            cand = [idx for idx in remaining if load + demands_kg[idx - 1] <= cap_kg]
            if not cand: break
            pool = [idx for idx in cand if STOPS[idx - 1][4] == "Pharma"] if pharma_first else []
            pool = pool if pool else cand
            nxt = min(pool, key=lambda idx: DIST[cur, idx])
            r.append(nxt); load += demands_kg[nxt - 1]; remaining.remove(nxt); cur = nxt
        if not r: r = [remaining.pop()]
        if use_2opt and len(r) >= 3:
            r = two_opt(r)
            if pharma_first and any(STOPS[x - 1][4] == "Pharma" for x in r):
                ph_score = lambda sq: sum(pos for pos, x in enumerate(sq) if STOPS[x - 1][4] == "Pharma")
                if ph_score(r[::-1]) < ph_score(r): r = r[::-1]
        routes.append(r)
    return routes

def build_manual_routes(stop_indices, demands_kg, cap_kg):
    routes, cur_r, load = [], [], 0.0
    for idx in stop_indices:
        if cur_r and load + demands_kg[idx - 1] > cap_kg:
            routes.append(cur_r); cur_r, load = [], 0.0
        cur_r.append(idx); load += demands_kg[idx - 1]
    if cur_r: routes.append(cur_r)
    return routes

VRP_SC = {
    "R0_Manual_Diesel":       dict(mode="manual", use_2opt=False, ev=False, ph_ded=False, dyn=False, rain_p=0.223),
    "R1_2Opt_Diesel":         dict(mode="nn",     use_2opt=True,  ev=False, ph_ded=False, dyn=False, rain_p=0.223),
    "R2_MixedEV_ColdChain":   dict(mode="nn",     use_2opt=True,  ev=True,  ph_ded=True,  dyn=False, rain_p=0.223),
    "R3_Monsoon_StaticDiesel":dict(mode="manual", use_2opt=False, ev=False, ph_ded=False, dyn=False, rain_p=0.407),
    "R4_Monsoon_EV_Dynamic":  dict(mode="nn",     use_2opt=True,  ev=True,  ph_ded=True,  dyn=True,  rain_p=0.407),
}

N_DAYS = 500
rng_v = np.random.default_rng(20251101)
z_vd = rng_v.normal(1.0, 0.16, (N_DAYS, len(STOPS)))
u_vr = rng_v.random(N_DAYS)
z_vs = rng_v.lognormal(0.0, 0.16, N_DAYS)

vrp_rows, vrp_store, sample_rt = [], {}, {}
for rn, rc in VRP_SC.items():
    cs, kms, co2s, ot, phs, vs, evp = [], [], [], [], [], [], []
    for d in range(N_DAYS):
        dkg = np.array([max(10.0, STOPS[k][5] * z_vd[d, k]) * WT_CAT[STOPS[k][4]] for k in range(len(STOPS))])
        wet = u_vr[d] < rc["rain_p"]
        spd = (11.8 if wet else 20.5) / z_vs[d]
        det = 1.22 if (wet and not rc["dyn"]) else (1.07 if wet else 1.00)
        if rc["mode"] == "manual":
            rts = [("MIXED", r) for r in build_manual_routes([s[0] for s in STOPS], dkg, 420.0)]
        elif rc["ph_ded"]:
            ph_r = build_routes_greedy([s[0] for s in STOPS if s[4]=="Pharma"], dkg, 300.0, True, True)
            ot_r = build_routes_greedy([s[0] for s in STOPS if s[4]!="Pharma"], dkg, 400.0, True, False)
            rts = [("PHARMA", r) for r in ph_r] + [("GENERAL", r) for r in ot_r]
        else:
            rts = [("MIXED", r) for r in build_routes_greedy([s[0] for s in STOPS], dkg, 420.0, rc["use_2opt"], True)]
        if d == 0 and rn in ("R0_Manual_Diesel", "R2_MixedEV_ColdChain"):
            sample_rt[rn] = [{"type": rt, "stops": [0]+sq+[0], "coords": [ALL_PTS[0]]+[ALL_PTS[x] for x in sq]+[ALL_PTS[0]]} for rt, sq in rts]
        tk, tc, tco, late, ph_late = 0.0, 0.0, 0.0, 0, 0
        for rt, sq in rts:
            is_ev = rc["ev"] and (rt == "GENERAL")
            km = route_distance(sq) * det
            if is_ev:
                var_c, fix_c, em = km * 3.80, 1720.0, km * 0.068
            else:
                pm = 1.12 if rt == "PHARMA" else 1.00
                var_c, fix_c, em = km * 14.80 * pm, 1650.0 * (1.10 if rt=="PHARMA" else 1.00), km * 0.245 * pm
            cur, clk = 0, 0.0
            for idx in sq:
                eff_s = spd * (1.18 if (wet and rc["dyn"]) else 1.00)
                clk += DIST[cur, idx] * det / max(eff_s, 6.5) + (0.25 if rc["dyn"] else 0.30)
                if clk > STOPS[idx - 1][6]:
                    late += 1
                    if STOPS[idx - 1][4] == "Pharma": ph_late += 1
                cur = idx
            tk += km; tc += fix_c + var_c; tco += em
        tc += (late - ph_late) * 950.0 + ph_late * 2800.0
        cs.append(tc); kms.append(tk); co2s.append(tco)
        ot.append((len(STOPS) - late) / len(STOPS) * 100.0)
        phs.append((4 - ph_late) / 4.0 * 100.0)
        vs.append(len(rts))
        evp.append(((len(rts) - 1.0) / len(rts) * 100.0) if rc["ev"] else 0.0)
    ac = np.array(cs)
    vrp_store[rn] = {"cost": ac, "co2": np.array(co2s), "km": np.array(kms), "ph_sla": np.array(phs)}
    vrp_rows.append({
        "scenario": rn, "mean_vans": round(float(np.mean(vs)), 2), "ev_pct": round(float(np.mean(evp)), 1),
        "mean_km_day": round(float(np.mean(kms)), 2), "mean_cost_day": round(float(ac.mean()), 0),
        "mean_co2_kg_day": round(float(np.mean(co2s)), 2), "all_sla_pct": round(float(np.mean(ot)), 2),
        "pharma_sla_pct": round(float(np.mean(phs)), 2), "ann_cost_lakh": round(float(ac.mean()*365/1e5), 2),
        "ann_co2_t": round(float(np.mean(co2s)*365/1000.0), 2),
    })

pd.DataFrame(vrp_rows).to_csv("tables/opt_vrp_scenarios.csv", index=False)

vrp_tests = []
for cand, base in [
    ("R1_2Opt_Diesel", "R0_Manual_Diesel"),
    ("R2_MixedEV_ColdChain", "R0_Manual_Diesel"),
    ("R2_MixedEV_ColdChain", "R1_2Opt_Diesel"),
    ("R4_Monsoon_EV_Dynamic", "R3_Monsoon_StaticDiesel"),
]:
    dc = vrp_store[cand]["cost"] - vrp_store[base]["cost"]
    dco2 = vrp_store[cand]["co2"] - vrp_store[base]["co2"]
    tc, pc = stats.ttest_rel(vrp_store[cand]["cost"], vrp_store[base]["cost"])
    vrp_tests.append({
        "comparison": f"{cand} vs {base}",
        "cost_diff_day": round(float(dc.mean()), 0),
        "co2_diff_kg_day": round(float(dco2.mean()), 2),
        "co2_diff_pct": round(float(dco2.mean() / vrp_store[base]["co2"].mean() * 100.0), 1),
        "t_cost": round(float(tc), 2),
        "p_cost": "<1e-300" if pc < 1e-300 else f"{pc:.2e}",
    })
pd.DataFrame(vrp_tests).to_csv("tables/opt_vrp_pairwise_tests.csv", index=False)

with open("data/opt_vrp_routes.json", "w", encoding="utf-8") as f:
    json.dump({"depot": DEPOT, "stops": STOPS, "routes": sample_rt}, f, indent=2)

# Print summary
print(f"04_network_and_routing_optimization.py completed in {time.time() - t0:.1f}s!\n")
print("--- Part 4A: MILP Network Scenarios ---")
print(df_net[["scenario","total_cost_lakh","co2_tonnes","fill_rate_pct","road_pct","rail_pct","air_pct","open_dcs"]].to_string(index=False))
print(f"\nGreen Knee selected: Pareto Pt #{knee_idx+1} (cap={knee_cap:.2f}t)")
print(df_par.to_string(index=False))
print("\n--- Part 4B: Chennai Last-Mile VRP (500 CRN Days) ---")
print(pd.DataFrame(vrp_rows).to_string(index=False))
