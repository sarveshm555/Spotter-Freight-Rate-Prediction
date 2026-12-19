# Freight Rate Prediction Challenge

Production-ready, leakage-free CPU machine learning solution for predicting truckload freight rates (`posted_rate`) within an 8 GB RAM memory budget.

---

## 1. Project Overview

This repository contains the end-to-end exploratory analysis, feature engineering pipeline, expanding-window chronological validation suite, tuned ensemble models, generated submission predictions, and evaluation reports for the Spotter Machine Learning Engineer Freight Rate Prediction Challenge.

Two distinct inference tracks were designed without fabricating missing features:
- **Full Validation Pipeline (`predictions/validation_predictions.csv`):** Predicts `posted_rate` for all `12,000` Nov–Dec 2025 validation loads using `Blend_LGBM60_Ridge40`.
- **December Common-Schema Pipeline (`predictions/december_chart_inputs.csv`):** Forecasts all `31` daily fixed-lane loads (`2025-12-01` through `2025-12-31`) using strictly common shipment attributes via `cal_clean_CatBoost_log_rpm_l2_norec`.

---

## 2. Problem Statement

Predict continuous USD truckload linehaul freight rates (`posted_rate`) from shipment metadata (`pickup`, `delivery`, coordinates, `distance`, `equipment`, `weight`, `date`, `market_index`, `quote_signal`) trained on `48,000` historical shipments (`Jan–Oct 2025`), generalizing reliably across:
1. Temporal distribution shift (`market_index` drops from train mean `1.0834` to validation mean `0.9269`).
2. `8` unseen cities appearing exclusively in `validation.csv` (`1,447` rows, `12.06%`).
3. Higher validation missingness (`2.20×` in `weight`, `2.66×` in `market_index`) and doubled negative sign-flipped weights (`1.99×`).
4. Severe regime switching in `quote_signal` (quasi-leakage in 5 training months, sign-inverted in 4 training months, and pure noise in August and Nov–Dec validation).
5. Reduced feature availability in December chart inputs (`{pickup, delivery, distance, equipment, weight, date}` only).

---

## 3. Technology Stack

- **Language & Runtime:** Python `3.12.4` (CPU-only execution tuned for Windows 11, 8 GB RAM, `float32` feature tensors, sequential model execution, explicit `gc.collect()`).
- **Modeling & ML:** `catboost`, `lightgbm`, `scikit-learn` (`Ridge`, `RandomForestRegressor`, `OneHotEncoder`, `StandardScaler`, `KMeans`, `KFold`), `scipy`.
- **Data & Visualization:** `pandas`, `numpy`, `matplotlib`.

---

## 4. Feature Engineering Approach

Implemented in [`src/features.py`](src/features.py) (`FreightFeaturePipeline`), computed strictly within each training fold to eliminate target or temporal leakage:

- **Distance Scaling:** `distance`, `log_distance`, `sqrt_distance`, `inv_distance` (modeling fixed-cost per-mile taper), and `is_min_distance_floor` (`70.0` mi).
- **Non-Destructive Weight Repair:** Preserves all negative-weight records (`[-47,500, -5,000]` lb sign-flips) via `abs_weight_imp` (imputed by fold equipment median), `is_negative_weight`, `weight_is_missing`, `is_weight_clamped_max`, `is_weight_clamped_min`, `log_abs_weight`, and `weight_per_mile`.
- **Equipment & Interactions:** Categorical `equipment`, one-hot flags (`Dry Van`, `Flatbed`, `Reefer`), and interactions with `log_distance`, `inv_distance`, and `abs_weight`.
- **Spatial Generalization (`spatial_compact` — Full Schema):** Pruned `12` collinear/noisy geometric derivatives (`circuity_ratio` spikes up to `78.5×` on nearby cities, `detour_miles`, azimuth bearings, spatial clusters) down to `pickup_lat`, `pickup_lon`, `delivery_lat`, `delivery_lon`, `haversine_miles`, `knn_pickup_rpm_res`, and `knn_delivery_rpm_res` (leave-one-city-out IDW `k=5` spatial priors with `exclude_self_city=True` for unseen-city generalization).
- **Out-of-Fold Residual Encodings:** 5-fold empirical Bayes OOF residuals above distance+equipment Ridge baselines for `pickup`, `delivery`, `route`, and `undirected_route`, defaulting unseen entities to `0.0`.
- **Leakage & Confound Exclusions:** Strictly excludes `load_id` and `quote_signal` across all final models, and uses clean intra-week/intra-month calendar cycles (`dow_sin/cos`, `dom_sin/cos`, `is_weekend`, `is_month_start/end`) in `cal_clean` mode without annual harmonics or unbounded trend blowup.

---

## 5. Model Architecture

### Full Validation Track (`predictions/validation_predictions.csv`)
- **`Blend_LGBM60_Ridge40`** on `spatial_compact` (`55` features):
  - **`0.60 × LightGBM` (`log1p` target + `Huber` loss, `delta=0.12`, training-fold Duan smearing, `90`-day exponential recency weights, `n_estimators=700`, `lr=0.03`, `num_leaves=31`, `min_child_samples=40`)**
  - **`0.40 × Ridge` (`log_rpm = log(posted_rate/distance)` target + `L2`, `alpha=10.0`, Duan smearing, `90`-day recency weights, sparse OHE + scaled numerics)**

### December Common-Schema Track (`predictions/december_chart_inputs.csv`)
- **`cal_clean_CatBoost_log_rpm_l2_norec`** on strict Common Schema (`40` features):
  - **`CatBoostRegressor` (`log_rpm` target + `RMSE` loss + Duan smearing, `iterations=450`, `depth=6`, `lr=0.05`, `l2_leaf_reg=6.0`, unweighted)**

---

## 6. Chronological Validation Methodology

Random splitting leaks future `market_index` regimes and mixes leaky `quote_signal` months into training/validation sets. Model selection relied exclusively on an **expanding-window 3-fold chronological backtest**:

| Fold | Training Window | Validation Window | Structural Purpose |
| :--- | :--- | :--- | :--- |
| `Fold1_MayJun` | Jan–Apr 2025 | May–Jun 2025 | Tests expansion into summer `market_index` peak (`1.280`) |
| `Fold2_JulAug` | Jan–Jun 2025 | Jul–Aug 2025 | Tests steep contraction (`1.280 -> 0.982`) & August regime decouple |
| `Fold3_SepOct` | Jan–Aug 2025 | Sep–Oct 2025 | Exact 2-month forecast horizon & `0.89–0.96` `market_index` closest to Nov–Dec |

This was supplemented by an **August decoupled diagnostic (`Diag_Aug`)** verifying `quote_signal` harm (`+$13.92` MAE on LightGBM) and a **Fold 3 8-City Unseen-City Holdout** (`2,046` unseen-city loads) benchmarking spatial generalization (`$135.00` unseen CatBoost MAE with `spatial_compact` vs `$140.19` with `spatial_none` and `$138.18` with `spatial_all`).

---

## 7. Final Validation Metrics

> **Official All-Row Metrics vs Internal Core Diagnostic:**
> **Overall MAE, RMSE, and R²** are evaluated across **100% of unfiltered validation fold rows** (including `~1.39%` extreme `< $1/mi` or `> $4/mi` rate spikes) and represent the primary optimization and assessment metrics. **Core Metrics (`$1.00 <= rate_per_mile <= $4.00`, `~98.6%` of loads)** are reported purely as an internal diagnostic of typical market pricing accuracy—not as the official score.

### 3-Fold Chronological Means (Phase 2 Baselines vs Phase 3 Optimized)

| Pipeline / Model | Schema / Features | Overall All-Row MAE | Overall All-Row RMSE | Overall All-Row R² | Core MAE *(Diag.)* | Core R² *(Diag.)* |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`Blend_LGBM60_Ridge40`** *(Final Full Model)* | Full (`spatial_compact`, 55) | **`$104.62`** | **`$629.97`** | **`0.8285`** | **`$50.86`** | **`0.9970`** |
| `Blend_CB40_LGBM40_Ridge20` | Full (`spatial_compact`, 55) | `$104.69` | `$630.15` | `0.8284` | `$50.93` | `0.9970` |
| `CB_logrpm_huber_rec90_d6` *(Best Tuned Single)* | Full (`spatial_compact`, 55) | `$106.88` | `$630.77` | `0.8280` | `$53.15` | `0.9967` |
| `LGBM_log1p_huber_rec90` | Full (`spatial_compact`, 55) | `$107.29` | `$630.51` | `0.8282` | `$53.57` | `0.9967` |
| `Ridge_logrpm_rec90` | Full (`spatial_compact`, 55) | `$107.68` | `$630.34` | `0.8283` | `$53.96` | `0.9966` |
| Phase 2 Baseline `CatBoost` (`rpm`, `l2`, `harmonics`) | Full (`all`, 71) | `$125.85` | `$635.70` | `0.8254` | `$72.32` | `0.9936` |
| Phase 2 Baseline `RandomForest` (`rpm`, `l2`) | Full (`all`, 71) | `$157.03` | `$645.15` | `0.8198` | `$103.93` | `0.9846` |
| Phase 2 Baseline `LightGBM` (`rpm`, `l2`) | Full (`all`, 71) | `$160.71` | `$645.00` | `0.8202` | `$107.77` | `0.9857` |
| Phase 2 Baseline `Ridge` (`rpm`, `l2`, `harmonics`) | Full (`all`, 71) | `$260.51` | `$689.07` | `0.7935` | `$208.93` | `0.9512` |
| **`cal_clean_CatBoost_log_rpm_l2_norec`** *(Final Dec Model)* | Common (`cal_clean`, 40) | **`$127.47`** | `$634.49` | `0.8260` | **`$74.02`** | `0.9937` |
| `cal_clean_LightGBM_log_rpm_huber_norec` | Common (`cal_clean`, 40) | `$128.94` | `$634.01` | `0.8263` | `$75.56` | `0.9939` |

Full validation tables and feature importance visualizations are stored in [`results/`](results/) and [`reports/FINAL_MODEL_REPORT.md`](reports/FINAL_MODEL_REPORT.md).

---

## 8. December Prediction Methodology

To generate the 31-day fixed curve (`Lexington` -> `Fort Wayne`, `360` miles, `Dry Van`, `32,000` lb, `2025-12-01` to `2025-12-31`):
1. Restricted strictly to the Common schema (`{pickup, delivery, distance, equipment, weight, date}`) with zero fabricated `market_index`, `quote_signal`, or coordinates.
2. Removed annual Fourier harmonics (which collapse in Fold 2 with `< 1` year training history) and summer-holiday flags (`is_holiday_window`), which caused artificial holiday spikes in tree baselines (`$946.81` Dec 24 spike in Phase 2 `LightGBM`).
3. Selected **`cal_clean_CatBoost_log_rpm_l2_norec`** for winning strict Common 3-fold MAE (`$127.47`), yielding smooth weekly pricing across Dec 1–31 (`min $811.51`, `median $826.57`, `mean $826.70`, `max $848.14`) closely aligned with historical `Lexington -> Fort Wayne` Dry Van shipments (`n=21` Jan–Oct `360`-mi normalized median `$804.04`, Sep–Oct median `$807.01`), plotted in [`reports/candidate_december.png`](reports/candidate_december.png).

---

## 9. Installation Instructions

Requires Python `3.10+` (`3.12` tested) on CPU:

```bash
python -m pip install -r requirements.txt
```

---

## 10. Execution Instructions

### Verify Submission Files With Official Scorer

Place the original Spotter-supplied `score.py` locally in the repository root (it is kept local-only and excluded from this public repository via `.gitignore` pending redistribution permission). Validate the committed prediction files and regenerate [`reports/candidate_december.png`](reports/candidate_december.png) with:

```bash
python score.py --predictions predictions/validation_predictions.csv --december-predictions predictions/december_chart_inputs.csv --output-dir reports
```

### Re-Run Full Training & Validation Pipelines (Requires Local Raw Datasets)

If original development CSVs (`train-test.csv`, `validation.csv`, `validation-predictions-template.csv`, `december-chart-inputs.csv`) are present in the repository root or `data/`:

```bash
# 1. Exploratory data analysis
python src/eda.py

# 2. Expanding-window chronological baselines & ablations (writes results/model_comparison_summary.csv)
python src/validate.py

# 3. Optimization, final model fits, submission export & scorer verification
python -u src/train_pipeline.py
```

---

## 11. Project Structure

```text
Spotter-Freight-Rate-Prediction/
├── README.md
├── requirements.txt
├── .gitignore
│
├── src/
│   ├── eda.py
│   ├── features.py
│   ├── validate.py
│   └── train_pipeline.py
│
├── predictions/
│   ├── validation_predictions.csv
│   └── december_chart_inputs.csv
│
├── reports/
│   ├── FINAL_MODEL_REPORT.md
│   └── candidate_december.png
│
└── results/
    ├── optimization_3fold_summary.csv
    ├── model_comparison_summary.csv
    └── feature_importance.png
```

*(Note: Spotter's original `score.py` and the raw assessment CSVs are intentionally excluded via `.gitignore` and kept locally.)*
