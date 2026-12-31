# Integrated Data Science for Logistics Efficiency Improvement

![Python](https://img.shields.io/badge/Python-3.10-3776AB?style=flat-square&logo=python&logoColor=white)
![Status](https://img.shields.io/badge/Status-Verified%20%26%20Reproducible-2ea44f?style=flat-square)
![Effort](https://img.shields.io/badge/Effort-34.0%20Hours-0A66C2?style=flat-square)
![Stack](https://img.shields.io/badge/Stack-scikit--learn%20%7C%20SciPy%20HiGHS%20%7C%20heapq-4B5563?style=flat-square)

| Field | Details |
| :--- | :--- |
| **Author** | Rajapandi D — B.E. CSE (2025–2029), Agni College of Technology, Chennai |
| **Program** | Logistics Data Science Analyst Internship (34.0 hrs documented effort) |
| **Report Date** | December 31, 2026 |
| **Primary Deliverable** | [Integrated_Logistics_Efficiency_Report.docx](deliverables/Integrated_Logistics_Efficiency_Report.docx) |
| **Dataset** | 17,564 raw → 17,536 clean daily rows (2023–2025, 16 lanes; Raw SHA-256: `04b6bb962c3384ae`, Clean: `e3aa373ca32c524d`) |
| **Pipeline** | Cleaning → EDA → Dual ML (Demand + Delay) → MILP & VRP → CRN Monte Carlo & `heapq` DES |

---

## Overview

End-to-end Python data science pipeline improving efficiency across four Indian supply-chain zones (`Delhi_NCR`, `Mumbai_West`, `Bengaluru_Central`, `Chennai_South`) and four product categories (`FMCG_Express`, `Apparel_Retail`, `Electronics`, `Pharma_ColdChain`). Each stage feeds the next: cleaned data drives EDA bottleneck tests, weather/port features drive Dual ML forecasting and delay-risk models, H2 2025 predictions feed SciPy HiGHS network MILP optimization, and both ML tracks drive stochastic simulation validation.

## Key Highlights

* **Leakage-Safe Cleaning & EDA (Stages 1–2):** Deduplicated 28 rows, repaired 14 negative demands and 6 corrupted temperatures using train-only medians (`<= 2025-06-30`; QA MAE 34.01 u), and retained 962 upper IQR demand peaks (99.2% festival/promo). Heavy rain (>15 mm) extends lead time +42.7% (2.19 → 3.13 d, *r* = 0.645, *p* < 1e-300); peak port congestion (>=1.12) raises delay risk 3.24× (59.6% vs. 18.4%, *r* = 0.559, *p* < 1e-300).
* **Dual Predictive ML on H2 2025 Holdout (Stage 3, n = 2,944):** `HistGBR_L2` hits MAPE **10.67%** / R² **0.9163** (vs. 24.68% Naive Lag-7). Cost-weighted `HistGBR_Qopt` (*q\** = 0.841–0.916) cuts Newsvendor mismatch cost **71.3%** (₹437.64L → ₹125.66L). `HistGBR_Clf` predicts delays >2.50 d at ROC-AUC **0.8873** and lowest Brier loss (**0.1328**); continuous lead-time `HistGBR` achieves MAE **0.207 d**.
* **MILP & Chennai EV Routing (Stage 4):** SciPy HiGHS 3-echelon MILP (`S1`) cuts monthly cost **₹794.28L → ₹780.90L** (−₹13.38L/mo vs. unconstrained road-only `S0b`; −₹145.02L/mo vs. SLA-enforced `S0`). `S2_GreenKnee_MILP` trims CO₂ **56.2%** vs. `S1` (30.76 → 13.48 t/mo) at 100% fill. In Chennai 16-stop VRP (500 CRN days), `R2` (~79.2% EV + dedicated Pharma) cuts CO₂ **68.3%** and saves **₹5,898/day** vs. manual diesel; NE monsoon `R4` lifts Pharma 1.9h SLA **39.90% → 71.50%** vs. `R3`.
* **Stochastic Simulation Validation (Stage 5):** Feeding demand + `p_delay` into `P4_DualML_Adaptive` (1,000 CRN reps × 184 d) cuts Perfect Storm (`E3`) cost **₹516.55L → ₹295.04L** (−₹221.52L, −42.9%; fill 91.61% → 98.60%, 13.29× stockout payback, lower cost in all 1,000 runs). Pure-Python `heapq` dock DES at `Chennai_South_DC` (500 reps × 24h) shows slotting + Pharma priority (`D2`) cuts wait **83.0%** (15.51 → 2.64 min) and saves **₹1,490/day**.
* **Sensitivity & Value Bridge (300 CRN reps, `P4` under `E3`):** Diesel/freight ±20% leads exposure (₹61.98L swing), ahead of heavy-rain lead-time multiplier (₹40.49L) and Diwali surge (₹39.05L). Gross annualized levers sum to ~₹3.45 Cr/yr (~₹2.35–₹2.75 Cr/yr net after partial freight/handling overlap).

---

## Screenshots & Evidence Links

| Preview | Direct Link | Description |
| :---: | :--- | :--- |
| ![EDA Demand and Weather](figures/fig01_eda_demand_and_weather.png) | [fig01_eda_demand_and_weather.png](figures/fig01_eda_demand_and_weather.png) | 3-year category demand trends with Oct/Nov peaks and Hub × Month heavy-rain heatmap. |
| ![EDA Bottleneck Drivers](figures/fig02_eda_bottleneck_drivers.png) | [fig02_eda_bottleneck_drivers.png](figures/fig02_eda_bottleneck_drivers.png) | Dry vs. heavy-rain lead-time shift and delay rate (>2.50 d) by port congestion quintile. |
| ![ML Demand Benchmark](figures/fig03_ml_demand_benchmark.png) | [fig03_ml_demand_benchmark.png](figures/fig03_ml_demand_benchmark.png) | H2 2025 MAPE (%) vs. Newsvendor mismatch cost (₹L) and Delhi NCR Electronics festive tracking. |
| ![ML Delay Classifier](figures/fig04_ml_delay_classifier.png) | [fig04_ml_delay_classifier.png](figures/fig04_ml_delay_classifier.png) | Delay-risk ROC curves (`LogReg`, `RF`, `HistGBR_Clf`) and permutation feature importances. |
| ![MILP Pareto Frontier](figures/fig05_opt_milp_pareto.png) | [fig05_opt_milp_pareto.png](figures/fig05_opt_milp_pareto.png) | MILP monthly cost breakdown (`S0`, `S0b`, `S1`, `S2`, `S3a/b`) and Cost vs. CO₂ Pareto frontier. |
| ![Chennai VRP Map](figures/fig06_opt_chennai_vrp_map.png) | [fig06_opt_chennai_vrp_map.png](figures/fig06_opt_chennai_vrp_map.png) | Day 0 Chennai 16-stop routes: manual dispatch (`R0`) vs. 2-opt EV + Pharma van (`R2`). |
| ![VRP KPI Comparison](figures/fig07_opt_vrp_kpis.png) | [fig07_opt_vrp_kpis.png](figures/fig07_opt_vrp_kpis.png) | Daily cost, CO₂ emissions, and overall vs. Pharma 1.9h SLA compliance across `R0`–`R4`. |
| ![Dual-ML Inventory MC](figures/fig08_sim_dualml_inventory.png) | [fig08_sim_dualml_inventory.png](figures/fig08_sim_dualml_inventory.png) | Dual-ML inventory expected cost + P95 whiskers and `E3` cost violins with CVaR₉₅ markers. |
| ![DES Dock Scheduling](figures/fig09_sim_dock_des.png) | [fig09_sim_dock_des.png](figures/fig09_sim_dock_des.png) | 24-hour truck congestion curves and daily dock cost with Pharma >30-min breach % (`D0`–`D4`). |
| ![Sensitivity and Roadmap](figures/fig10_sensitivity_and_roadmap.png) | [fig10_sensitivity_and_roadmap.png](figures/fig10_sensitivity_and_roadmap.png) | OAT sensitivity tornado on `P4` (`E3`, 300 CRN reps) and indicative annualized value stack. |

---

## Evidence, Logs & Repository Structure

* **Deliverable & Config:** [deliverables/Integrated_Logistics_Efficiency_Report.docx](deliverables/Integrated_Logistics_Efficiency_Report.docx) | [requirements.txt](requirements.txt) | [.gitignore](.gitignore)
* **Scripts (`src/` — 5 files):** [01_data_cleaning.py](src/01_data_cleaning.py) | [02_eda_diagnostics.py](src/02_eda_diagnostics.py) | [03_predictive_modeling.py](src/03_predictive_modeling.py) | [04_network_and_routing_optimization.py](src/04_network_and_routing_optimization.py) | [05_simulation_validation_and_figures.py](src/05_simulation_validation_and_figures.py)
* **Tables (`tables/` — 19 CSVs):** [data_cleaning_audit.csv](tables/data_cleaning_audit.csv) | [eda_correlations.csv](tables/eda_correlations.csv) | [eda_driver_tests.csv](tables/eda_driver_tests.csv) | [eda_hub_category_summary.csv](tables/eda_hub_category_summary.csv) | [eda_seasonal_risk.csv](tables/eda_seasonal_risk.csv) | [ml_delay_model_comparison.csv](tables/ml_delay_model_comparison.csv) | [ml_demand_by_category.csv](tables/ml_demand_by_category.csv) | [ml_demand_model_comparison.csv](tables/ml_demand_model_comparison.csv) | [ml_feature_importance.csv](tables/ml_feature_importance.csv) | [opt_network_scenarios.csv](tables/opt_network_scenarios.csv) | [opt_pareto_frontier.csv](tables/opt_pareto_frontier.csv) | [opt_vrp_pairwise_tests.csv](tables/opt_vrp_pairwise_tests.csv) | [opt_vrp_scenarios.csv](tables/opt_vrp_scenarios.csv) | [sim_dock_pairwise_tests.csv](tables/sim_dock_pairwise_tests.csv) | [sim_dock_scenarios.csv](tables/sim_dock_scenarios.csv) | [sim_dualml_inventory_matrix.csv](tables/sim_dualml_inventory_matrix.csv) | [sim_inventory_pairwise_tests.csv](tables/sim_inventory_pairwise_tests.csv) | [sim_kruskal_tests.csv](tables/sim_kruskal_tests.csv) | [sim_sensitivity_tornado.csv](tables/sim_sensitivity_tornado.csv)
* **Data (`data/` — 12 files):** [cleaning_meta.json](data/cleaning_meta.json) | [distances_dc_to_market.csv](data/distances_dc_to_market.csv) | [distances_plant_to_dc.csv](data/distances_plant_to_dc.csv) | [eda_meta.json](data/eda_meta.json) | [holdout_dual_ml_preds.csv](data/holdout_dual_ml_preds.csv) | [logistics_cleaned.csv](data/logistics_cleaned.csv) | [logistics_demand_raw.csv](data/logistics_demand_raw.csv) | [ml_roc_curves.json](data/ml_roc_curves.json) | [network_config.json](data/network_config.json) | [opt_dc_assignments.json](data/opt_dc_assignments.json) | [opt_vrp_daily_costs.csv](data/opt_vrp_daily_costs.csv) | [opt_vrp_routes.json](data/opt_vrp_routes.json)

## Reproducibility

```bash
pip install -r requirements.txt
python src/01_data_cleaning.py
python src/02_eda_diagnostics.py
python src/03_predictive_modeling.py
python src/04_network_and_routing_optimization.py
python src/05_simulation_validation_and_figures.py
```

## Scope, Assumptions & Limitations

* **Data Provenance:** Calibrated 3-year Indian educational benchmark dataset (SHA-256 verified); INR costs reflect representative benchmarks rather than audited ERP ledgers.
* **Modeling Simplifications:** Stage 5A models 16 independent lanes without lateral Bengaluru↔Chennai transshipment; Stage 4B covers one metro depot (Chennai, haversine × 1.35 circuity) without live OSRM graphs or EV charging dwell slots; EV emissions use India grid average (0.068 kg CO₂/km).
* **Benchmark & Value-Bridge Notes:** `S0` (₹925.92L/mo) includes ₹164.10L/mo Pharma SLA shortfall penalties, so `S1` vs. unconstrained `S0b` (₹794.28L/mo) isolates true network/mode savings (₹13.38L/mo). Gross annualized levers (~₹3.45 Cr/yr) carry partial freight/handling overlap; ~₹2.35–₹2.75 Cr/yr is a realistic net pilot target.