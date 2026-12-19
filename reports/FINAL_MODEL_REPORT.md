# Final Model & Validation Report: Freight Rate Prediction Challenge

**Environment:** Windows 11, 8 GB RAM, CPU-only, Python `3.12.4`, `catboost 1.2.10`, `lightgbm 4.7.0`, `scikit-learn 1.9.1`, `scipy 1.18.1`, `pandas 3.0.5`, `numpy 2.3.3`, `matplotlib 3.10.7`.  
**Data Preservation:** Original input datasets (`train-test.csv`, `validation.csv`, `validation-predictions-template.csv`, and `december-chart-inputs.csv`) are preserved unmodified locally and excluded via `.gitignore`. Final predictions are saved in [`predictions/validation_predictions.csv`](../predictions/validation_predictions.csv) and [`predictions/december_chart_inputs.csv`](../predictions/december_chart_inputs.csv) and verified locally with the unmodified assessment `score.py`.

---

## 1. Problem Statement & Objective

The objective of the Spotter Machine Learning Engineer Freight Rate Prediction Challenge is to predict truckload linehaul freight rates (`posted_rate`, in USD) accurately from shipment characteristics across two inference targets:

1. **Primary Validation Set (`12,000` loads, Nov–Dec 2025):** Predict `posted_rate` for every load in `validation.csv`, aligned strictly by `load_id` (`TE-000001` through `TE-012000`) and formatted per `validation-predictions-template.csv` into `predictions/validation_predictions.csv`.
2. **December Daily Diagnostic Chart (`31` loads, Dec 1–31, 2025):** Predict daily freight rates for a fixed lane (`Lexington` -> `Fort Wayne`, `360` miles, `Dry Van`, `32,000` lb) where only `date` changes, saved to `predictions/december_chart_inputs.csv` and plotted by `score.py` as `reports/candidate_december.png`.

All exploratory analysis, validation, tuning, and inference had to operate reliably within **8 GB RAM on CPU**, prohibit temporal or target leakage, avoid fabricating absent December inputs, and remain strictly justified via chronological out-of-time validation.

---

## 2. Dataset Overview & Schema Mismatch

| Dataset Role | Repository File | Shape (`Rows × Cols`) | Date Span | Notes |
| :--- | :--- | :---: | :--- | :--- |
| Labeled Development Data | `train-test.csv` | `48,000 × 14` | `2025-01-01` – `2025-10-31` | Target `posted_rate`: `$57.22`–`$25,533.00` (mean `$2,373.98`, median `$2,030.76`) |
| Validation Features | `validation.csv` | `12,000 × 13` | `2025-11-01` – `2025-12-31` | Includes coords, `market_index`, `quote_signal`; omits `posted_rate` |
| Validation Output Template | `validation-predictions-template.csv` | `12,000 × 2` | N/A (`TE-000001..012000`) | Blank template preserved untouched |
| December Input Backup | `december-chart-inputs.csv` | `31 × 7` | `2025-12-01` – `2025-12-31` | Original blank template preserved untouched |
| **Final Validation Output** | **`predictions/validation_predictions.csv`** | **`12,000 × 2`** | `TE-000001..012000` | Completed by `Blend_LGBM60_Ridge40` |
| **Final December Output** | **`predictions/december_chart_inputs.csv`** | **`31 × 7`** | `2025-12-01` – `2025-12-31` | Completed by `cal_clean_CatBoost_log_rpm_l2_norec` |

### Feature Availability Across Datasets

Because `predictions/december_chart_inputs.csv` omits coordinates, `market_index`, `quote_signal`, and `load_id`, two separate pipelines were engineered without fabricating missing columns:

| Column | `train-test.csv` | `validation.csv` | `predictions/december_chart_inputs.csv` | Pipeline Handling |
| :--- | :---: | :---: | :---: | :--- |
| `load_id` | Present | Present | **Absent** | Key only; never used as a feature |
| `pickup`, `delivery`, `distance`, `equipment`, `weight`, `date` | Present | Present | Present | Core **Common Schema** (`6` inputs) |
| `pickup_lat`, `pickup_lon`, `delivery_lat`, `delivery_lon`, `market_index` | Present | Present | **Absent** | Used in **Full Schema** (`predictions/validation_predictions.csv`) only |
| `quote_signal` | Present | Present | **Absent** | **Excluded** from all models (regime trap) |
| `posted_rate` / `predicted_rate` | Target | Missing (predict) | Missing (predict) | Continuous USD freight rate |

---

## 3. Exploratory Data Analysis Findings (`src/eda.py`)

Key findings from `src/eda.py` directly shaping the modeling pipeline:

1. **`quote_signal` Is a Three-Regime Trap Across 2025:**
   - **Quasi-target leakage (`Jan, Feb, Mar, Jun, Sep` — `49.47%` of train rows):** `quote_signal * distance` approximates `posted_rate` within `±3%` on `~98%` of rows (`corr(quote_signal, rate_per_mile) = +0.4896`).
   - **Sign-inverted regime (`Apr, May, Jul, Oct` — `40.62%` of train rows):** Correlation reverses (`corr(quote_signal, rate_per_mile) = -0.4581`, `corr(quote_signal, distance) = +0.71` to `+0.72`).
   - **Decoupled noise (`Aug` — `9.91%` of train rows — AND all of `validation.csv` Nov–Dec):** `corr(quote_signal, distance) = +0.0152` in Aug, `+0.0174` in Nov, and `+0.0055` in Dec, with flat mean `~2.05` across equipment types. Phase 2's August diagnostic confirmed that including `quote_signal` damages LightGBM by **`+$13.92` MAE (`+$14.44` Core MAE)**.

2. **Severe Covariate & Data-Quality Shift Between Train (`Jan–Oct`) and Validation (`Nov–Dec`):**
   - **`market_index` Contraction:** Mean drops from `1.0834` (train, max `1.4678`) to `0.9269` (validation, max `1.0990`), with `KS = 0.4832` and `PSI = 5.1047`.
   - **Increased Missingness & Negative Weights:** Missing `weight` increases **2.20×** (`0.625% -> 1.375%`), missing `market_index` increases **2.66×** (`0.779% -> 2.075%`), and negative weights double **1.99×** (`0.608% -> 1.208%`).
   - **Unseen Cities & Routes:** Validation introduces **8 unseen cities** (`Allentown`, `Charlotte`, `Chicago`, `Jackson`, `Knoxville`, `Laredo`, `Norfolk`, `San Diego`) spanning **`1,447` rows (`12.06%`)**, and `736` unseen origin-destination pairs spanning `1,461` rows (`12.18%`).

3. **Negative Weights Represent Sign-Flip Corruption (Not Missing Sentinels):**
   - All `292` negative training weights and `145` negative validation weights fall strictly in `[-47,500, -5,000]` lb (`5,000`–`47,500` lb positive bounds). After sign flip via `abs(weight)`, rate-per-mile (`median $2.157/mi`) and weight correlations (`+0.0510`) match normal shipments (`median $2.145/mi`). Repairing sign via `abs_weight` while keeping `is_negative_weight` cut Fold 3 Ridge MAE on negative-weight rows by **`71.3%` (`$470.35 -> $134.86`)**.

4. **Heavy-Tailed Rate-per-Mile Outliers & Secular Drift:**
   - Core loads follow `median = $2.145/mi` (`p01 = $1.674/mi`, `p99 = $3.177/mi`), while **`~1.39%` of rows** (`329` rows `< $1.00/mi`, `340` rows `> $4.00/mi`, up to `$14.125/mi`) sit far outside normal pricing uniformly across months and equipment types.
   - Controlling for equipment and haul band, unit rates also exhibit a **`~+5%` to `+6%` (`+5.7%`) Jan-to-Oct upward drift** at comparable `market_index`, alongside clear weekly seasonality (Wed–Thu peak, Sun–Mon trough).

5. **Zero Spurious Duplicates & Synthetic City Coordinates:**
   - Exact row duplicates or `(pickup, delivery, distance, equipment, weight, date)` duplicates are `0`. Same-day same-lane rows (`~1.03%`) are distinct shipments; `4,014` routes repeat heavily (`91.64%`). City `(lat, lon)` coordinates are synthetic/regional (e.g., `New York` and `Allentown` sit `0.89` Haversine miles apart), causing extreme `distance / haversine` circuity spikes (`78.5×`) if unpruned.

---

## 4. Metric Definitions: Overall Assessment Metrics vs Core Diagnostic

> [!IMPORTANT]
> **Critical Distinction — Official Unfiltered Distribution vs Internal Core Diagnostic:**  
> All reported **MAE**, **RMSE**, and **R²** values are computed on **100% of unfiltered evaluation records**, including the `~1.39%` extreme outlier rates (`< $1.00/mi` or `> $4.00/mi`). Because Spotter evaluates final validation predictions against the true unfiltered `validation.csv` population, **Overall (All-Row) MAE, RMSE, and R² are the primary metrics used for model selection**.  
> **Core Metrics (`Core MAE`, `Core RMSE`, `Core R²`)** filter evaluation strictly to normal-market loads (`1.0 <= posted_rate / distance <= 4.0`, `~98.6%` of shipments) as an **internal diagnostic** to isolate model signal quality from irreducible outlier variance (`~$630` all-row RMSE ceiling). **Core metrics are NOT the official assessment score.**

---

## 5. Why Chronological Validation Was Selected

Random k-fold cross-validation is invalid for this dataset because:
1. **Temporal & `quote_signal` Leakage:** Random splitting mixes the `5` leaky `quote_signal` months into training/validation folds (`MAE $133.03 -> $132.15`), hiding `quote_signal`'s failure when validation (`Nov–Dec`) switches to the decoupled noise regime.
2. **Same-Week / `market_index` Leakage & Single-Fold Blind Spots:** Random splits interpolate known future dates/market levels, whereas a single October-only holdout covers only a `1`-month horizon and still contains sign-inverted `quote_signal` (`r = -0.434`).

We therefore adopted a **3-fold expanding-window chronological backtest** preserving strict causal temporal ordering:
- **Fold 1 (`Fold1_MayJun`):** Train `Jan–Apr` -> Validate `May–Jun` (captures expansion toward summer peak `market_index`).
- **Fold 2 (`Fold2_JulAug`):** Train `Jan–Jun` -> Validate `Jul–Aug` (captures sharp contraction from June `1.280` to August `0.982`, plus August's decoupled regime).
- **Fold 3 (`Fold3_SepOct`):** Train `Jan–Aug` -> Validate `Sep–Oct` (matches exact `2`-month forecast horizon and lower `0.89–0.96` `market_index` regime closest to `Nov–Dec`).

This suite was reinforced by Phase 2's **`Diag_Aug`** (`Jan–Jul -> Aug`, proving `quote_signal` exclusion) and a **Fold 3 8-City Unseen-City Spatial Holdout** (`8` geographically diverse cities held out from `Jan–Aug`, evaluated on `2,046` unseen-city rows vs `7,477` seen-city rows in `Sep–Oct`) simulating `validation.csv`'s `12.06%` unseen-city load share.

---

## 6. Feature Engineering & Spatial Pruning (`src/features.py`)

`FreightFeaturePipeline` runs strictly fold-inside (`fit` on train fold only, `float32` numeric matrices + native categoricals) across two leak-free configurations:

- **Full Schema (`spatial_compact`, `55` features — used for `predictions/validation_predictions.csv`):**
  - *Distance Scaling (`5`):* `distance`, `log_distance`, `sqrt_distance`, `inv_distance`, `is_min_distance_floor`.
  - *Non-Destructive Weight Repair (`7`):* `abs_weight_imp` (fold equipment-median imputed), `is_negative_weight`, `weight_is_missing`, `is_weight_clamped_max`, `is_weight_clamped_min`, `log_abs_weight`, `weight_per_mile`.
  - *Equipment & Interactions (`10`):* `eq_dry_van`, `eq_flatbed`, `eq_reefer`, `equipment` (category), and interactions with `log_dist`, `inv_dist`, and `abs_weight`.
  - *Clean Calendar (`9`):* `day_of_week`, `dow_sin`, `dow_cos`, `is_weekend`, `day_of_month`, `dom_sin`, `dom_cos`, `is_month_start`, `is_month_end` (omitting unbounded trends, partial-year annual harmonics, and holiday indicators unless validated).
  - *Fold-Only OOF Encodings (`8`):* Empirical Bayes OOF residuals above distance+equipment (`pickup_oof_rpm_res`, `delivery_oof_rpm_res`, `route_oof_rpm_res`, `undirected_route_oof_rpm_res`), `route_train_count_log`, `route_dist_diff`, `pickup`, `delivery` (unseen entities safely receive `0.0` OOF residual).
  - *Compact Spatial Generalization (`7` kept out of `19`):* `pickup_lat`, `pickup_lon`, `delivery_lat`, `delivery_lon`, `haversine_miles`, `knn_pickup_rpm_res`, `knn_delivery_rpm_res` (leave-one-city-out IDW priors using `k=5` nearest training cities with `exclude_self_city=True` for zero-shot parity).
  - *Macro Market (`6`):* `market_index_is_missing`, `market_index_imp` (fold DoW median imputed), `market_index_dev_from_1`, and equipment/`log_dist` interactions.
- **Common Schema (`cal_clean`, `40` features — used for `predictions/december_chart_inputs.csv`):** Strict intersection (`distance`, `weight`, `equipment`, `OOF route/city`, `cal_clean` calendar), omitting coordinates, `market_index`, `quote_signal`, holidays, and harmonics.

### 6.1 Spatial Pruning Study

Pruning `12` collinear/exploding derivatives (`circuity_ratio`, `detour_miles`, `bearing_sin/cos`, `route_mid_*`, `abs_*_diff`, `KMeans` clusters) from `spatial_all` (`67` cols) down to **`spatial_compact` (`55` cols)** improved 3-fold metrics across **every model family** and achieved the lowest 8-city unseen-city error:

| Spatial Mode | Features | CatBoost 3-Fold Overall MAE / RMSE | LightGBM 3-Fold Overall MAE / RMSE | Ridge 3-Fold Overall MAE / RMSE | CatBoost Unseen-City Holdout (`n=2,046`) Overall MAE / RMSE (`Core MAE` Diag.) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `spatial_none` | 48 | `$106.89` / `$630.71` | `$107.06` / `$630.74` | `$109.45` / `$630.65` | `$140.19` / `$657.96` (`$73.62`) |
| **`spatial_compact`** | **55** | **`$105.70` / `$630.39`** | **`$106.69` / `$630.58`** | **`$108.81` / `$630.60`** | **`$135.00` / `$657.61` (`$68.29`)** |
| `spatial_all` | 67 | `$105.77` / `$630.72` | `$106.83` / `$630.71` | `$109.05` / `$630.66` | `$138.18` / `$659.18` (`$71.42`) |

---

## 7. Three-Fold Chronological Validation Results & Model Selection

### 7.1 Target × Loss × Duan Smearing Study (`spatial_compact`, Unweighted)

Evaluating target scaling (`direct`, `rpm = posted_rate/distance`, `log1p`, `log_rpm = log(posted_rate/distance)`), robust vs squared losses (`l2`, `l1`/MAE, `huber`), and training-fold Duan smearing `mean(exp(clipped_resid))` across all 3 expanding folds:

| Config Tag | Model | Target | Loss | Smearing | **All-Row MAE** | **All-Row RMSE** | **All-Row R²** | Core MAE *(Diag.)* | Core RMSE *(Diag.)* | Core R² *(Diag.)* |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `CB_logrpm_mae_smear` | CatBoost | `log_rpm` | `l1` | Yes | **`$113.27`** | `$632.37` | `0.8271` | `$59.63` | `$84.37` | `0.9960` |
| `CB_logrpm_huber_smear` | CatBoost | `log_rpm` | `huber` | Yes | `$113.97` | `$632.70` | `0.8270` | `$60.32` | `$85.04` | `0.9959` |
| `Ridge_logrpm_l2_smear` | Ridge | `log_rpm` | `l2` | Yes | `$114.31` | `$632.29` | **`0.8272`** | `$60.67` | `$87.40` | `0.9958` |
| `LGBM_log1p_huber_smear` | LightGBM | `log1p` | `huber` | Yes | `$114.41` | `$632.40` | `0.8271` | `$60.80` | `$85.64` | `0.9959` |
| `LGBM_logrpm_huber_smear` | LightGBM | `log_rpm` | `huber` | Yes | `$114.50` | `$632.95` | `0.8268` | `$60.86` | `$85.68` | `0.9958` |
| `Ridge_log1p_l2_smear` | Ridge | `log1p` | `l2` | Yes | `$114.88` | **`$632.27`** | **`0.8272`** | `$61.25` | `$88.19` | `0.9957` |
| `CB_logrpm_rmse_smear` | CatBoost | `log_rpm` | `l2` | Yes | `$116.24` | `$633.76` | `0.8264` | `$62.61` | `$93.21` | `0.9952` |
| `CB_rpm_rmse` | CatBoost | `rpm` | `l2` | No | `$117.72` | `$634.13` | `0.8262` | `$64.11` | `$95.36` | `0.9951` |
| `Ridge_rpm_l2` | Ridge | `rpm` | `l2` | No | `$121.07` | `$633.92` | `0.8263` | `$67.52` | `$98.37` | `0.9947` |
| `Ridge_direct_l2` | Ridge | `direct` | `l2` | No | `$127.10` | `$633.64` | `0.8264` | `$73.69` | `$99.20` | `0.9946` |
| `LGBM_log1p_huber_nosmear` | LightGBM | `log1p` | `huber` | No | `$131.29` | `$637.41` | `0.8244` | `$77.90` | `$105.84` | `0.9937` |
| `LGBM_rpm_l2` | LightGBM | `rpm` | `l2` | No | `$157.04` | `$645.64` | `0.8198` | `$103.96` | `$153.33` | `0.9875` |

**Why These Choices Matter:**
- **Duan Smearing Fix:** Predicting on `log1p` / `log_rpm` with Huber loss yields biased conditional medians; applying fold-computed Duan smearing cuts `LGBM_log1p_huber` all-row MAE by **`$16.88`** (`$131.29 -> $114.41`) and RMSE by **`$5.01`**.
- **CatBoost Huber Centering Fix:** Standard `Huber:delta=0.10` on uncentered `log1p(posted_rate)` (`~7.6`) suffers zero-Hessian Newton divergence because predictions start at `0.0`. Using `log_rpm = log(posted_rate / distance)` centered at the training median eliminates divergence cleanly (`$113.97` MAE).

### 7.2 Tuned Recency-Weighted Models & Final Ensemble Selection (All 3 Folds)

To account for the steady `+5.7%` Jan-to-Oct secular rate drift without risking linear trend over-extrapolation, fold-internal exponential recency weights (`exp(-days_ago / 90.0)`) were evaluated across tuned single models and log-space blends:

| Candidate Strategy | Fold 1 (`May–Jun`) All-Row MAE / RMSE | Fold 2 (`Jul–Aug`) All-Row MAE / RMSE | Fold 3 (`Sep–Oct`) All-Row MAE / RMSE | **3-Fold Overall MAE** | **3-Fold Overall RMSE** | **3-Fold Overall R²** | Core MAE / Core R² *(Diag.)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Blend_LGBM60_Ridge40`** *(Selected)* | `$107.77` / `$633.71` | `$92.53` / **`$620.96`** | **`$113.56` / `$635.25`** | **`$104.62`** | **`$629.97`** | **`0.8285`** | **`$50.86` / `0.9970`** |
| `Blend_CB40_LGBM40_Ridge20` | **`$107.19` / `$633.67`** | **`$92.20`** / `$621.21` | `$114.67` / `$635.56` | `$104.69` | `$630.15` | `0.8284` | `$50.93` / **`0.9970`** |
| `Blend_CB50_LGBM50` | `$108.10` / `$633.87` | `$93.22` / `$621.56` | `$116.12` / `$635.78` | `$105.81` | `$630.40` | `0.8282` | `$52.07` / `0.9969` |
| `Blend_CB60_LGBM40` | `$107.99` / `$633.87` | `$93.24` / `$621.59` | `$116.27` / `$635.87` | `$105.83` | `$630.44` | `0.8282` | `$52.09` / `0.9969` |
| `CB_logrpm_huber_rec90_d6` | `$108.61` / `$634.10` | `$94.56` / `$621.85` | `$117.49` / `$636.36` | `$106.88` | `$630.77` | `0.8280` | `$53.15` / `0.9967` |
| `LGBM_log1p_huber_rec90` | `$110.37` / `$634.22` | `$95.00` / `$621.70` | `$116.51` / `$635.59` | `$107.29` | `$630.51` | `0.8282` | `$53.57` / `0.9967` |
| `Ridge_logrpm_rec90` | `$111.75` / `$634.34` | `$97.07` / `$621.00` | `$114.22` / `$635.67` | `$107.68` | `$630.34` | `0.8283` | `$53.96` / `0.9966` |

**Selection Justification:** Compared against Phase 2's best baseline (`CatBoost` Full `MAE $125.85`, `RMSE $635.70`, `RandomForest` `$157.03`, `LightGBM` `$160.71`, `Ridge` `$260.51`), `Blend_LGBM60_Ridge40` wins **#1 on every overall 3-fold chronological metric** (`MAE $104.62`, `RMSE $629.97`, `R² 0.8285`) AND achieves the best `Fold 3 (Sep–Oct)` result (`MAE $113.56`, `RMSE $635.25`) closest to `validation.csv`'s horizon. Pairing Huber `log1p` LightGBM (`4.87s` final fit) with `log_rpm` Ridge (`0.61s` final fit) cancels tree boundary variance while retaining parametric multiplicative scaling (`distance × equipment × market_index`).

### 7.3 Granular Slice Stability & Feature Importance

- **Per-Month Stability (`LGBM_log1p_huber_rec90` / `Ridge_logrpm_rec90`):** Overall MAE remains consistently low across `2025-05` (`$85.11` / `$90.56`), `2025-06` (`$136.32` / `$133.51`), `2025-07` (`$94.97` / `$99.48`), `2025-08` (`$95.03` / `$94.57`), `2025-09` (`$118.20` / `$116.96`), and `2025-10` (`$114.87` / `$111.57`).
- **Low `market_index` Regime (`< 0.95`, matching `validation.csv`'s `0.927` mean):** On `Fold 2 (n=1,955)` and `Fold 3 (n=5,504)`, `Ridge_logrpm_rec90` (`MAE $77.61` and `$109.58`) and `LGBM_log1p_huber_rec90` (`MAE $81.49` and `$111.86`) remain remarkably accurate (`Core MAE $42.50–$63.06`), as well as on `missing market_index` rows (`Fold 3 n=73`: LightGBM `MAE $92.09`, Ridge `$104.04`).
- **Negative-Weight Slices (`weight < 0`):** On `Fold 2 (n=37)` and `Fold 3 (n=59)`, `LGBM` achieves `MAE $43.80` / `$111.60` (`Core MAE $43.80` / `$56.39`) and `Ridge` achieves `$41.67` / `$110.27` (`Core MAE $41.67` / `$54.87`); Fold 1 (`n=70`) all-row `MAE $307–$312` reflects extreme rate outliers inside `2` loads while `Core MAE` stays `$56.13` (`Ridge`) and `$62.12` (`LightGBM`).
- **Feature Importance (`results/feature_importance.png`):** Full-schema `LightGBM` gain is led by `distance` (`7,854.3`), `inv_distance` (`5,955.9`), `haversine_miles` (`3,479.8`), `log_distance` (`1,878.6`), `sqrt_distance` (`414.6`), `eq_dry_van` (`202.9`), `eq_reefer_x_log_dist` (`117.6`), `log_dist_x_weight` (`69.9`), `equipment` (`49.2`), `market_index_x_log_dist` (`29.7`), and OOF route/city residuals. December `CatBoost` relies on `weight_per_mile` (`21.32`), `equipment` (`17.23`), distance scaling (`distance` `10.04`, `log_distance` `6.45`, `sqrt_distance` `5.73`, `inv_distance` `4.63`), `eq_dry_van` (`5.37`), OOF route/city residuals, and weekly/monthly calendar cycles (`dow_cos` `1.21`, `day_of_month` `1.10`, `dow_sin` `0.90`).

![Top 15 Feature Importances](../results/feature_importance.png)

---

## 8. December Forecasting Methodology (`predictions/december_chart_inputs.csv`)

Evaluating strictly Common-schema (`40`–`47` columns) models across Folds 1–3:

| Common-Schema Candidate | 3-Fold Overall MAE | 3-Fold Overall RMSE | 3-Fold Overall R² | Core MAE *(Diag.)* | Findings |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`cal_clean_CatBoost_log_rpm_l2_norec`** *(Selected)* | **`$127.47`** | `$634.49` | `0.8260` | **`$74.02`** | Lowest Common 3-fold MAE; clean weekly cycle |
| `cal_clean_LightGBM_log_rpm_huber_norec` | `$128.94` | `$634.01` | `0.8263` | `$75.56` | Runner-up clean LightGBM |
| `cal_clean_geolookup_LightGBM_log_rpm_huber_rec90` | `$129.16` | **`$632.62`** | **`0.8271`** | `$75.79` | Only `$0.06` better than no geolookup (`$129.22`) |
| `cal_clean_LightGBM_log_rpm_huber_rec90` | `$129.22` | `$632.76` | `0.8270` | `$75.84` | Strong recency variant |
| `cyclical_holiday_CatBoost_log_rpm_huber_rec90` | `$133.37` | `$633.68` | `0.8265` | `$80.05` | Degraded by summer-holiday confounding |
| `harmonics_clean_CatBoost_log_rpm_huber_rec90` | `$133.68` | `$634.11` | `0.8262` | `$80.29` | Partial-year Fourier extrapolation hurts Fold 2 |

**Design Decisions & Historical Comparison (`Lexington` -> `Fort Wayne`, `360` mi, `Dry Van`, `32,000` lb):**
- **Removed Holiday & Annual Harmonic Confounders:** Phase 2 showed annual harmonics (`< 1` year training) fail on Fold 2 (`Ridge MAE $399.81`), linear trends extrapolate too high (`$894.32`), and `is_holiday_window` learns inflated summer `market_index` (`May 26`/`Jul 4`) creating a spurious `$946.81` Dec 24 spike in `LightGBM`. Removing them (`cal_clean`) improved validation accuracy and removed artifacts cleanly without manual smoothing.
- **No Unnecessary Recency Overshoot / No Geolookup Needed:** Static coordinate lookup lifted LightGBM by only `$0.06` MAE (`$129.22 -> $129.16`), and unweighted `cal_clean_CatBoost_log_rpm_l2_norec` achieved the #1 Common 3-fold MAE (`$127.47`) with natural daily curves matching historical `Lexington` -> `Fort Wayne` Dry Van shipments (`n=21` Jan–Oct raw `$757.93–$934.37`, mean `$823.31`; `360`-mi normalized Jan–Oct median `$804.04`, Sep–Oct median `$807.01`).
- **December Output Summary (`31` dates):** `min = $811.51` (`2025-12-01` Mon), `median = $826.57`, `mean = $826.70`, `max = $848.14` (`2025-12-24` Wed).

![Candidate December 2025 Predicted Load Rate](candidate_december.png)

---

## 9. Limitations & Assumptions

1. **Macro Market Unobservability in `predictions/december_chart_inputs.csv`:** Because December inputs exclude `market_index` and we strictly avoid fabricating macro features, the December model reflects January–October empirical seasonality rather than Nov–Dec's `0.927` `market_index` contraction. Phase 2 showed Common-schema models without `market_index` predict slightly higher than `market_index`-aware models during depressed macro periods.
2. **Irreducible Outlier Variance (`~$630` All-Row RMSE Floor):** Approximately `1.39%` of shipments contain extreme target-rate shocks (`< $1/mi` or `> $4/mi`) independent of all observable shipment features; this limits all-row RMSE across linear and GBDT architectures alike.
3. **`quote_signal` Non-Stationarity:** Excluding `quote_signal` assumes Nov–Dec `quote_signal` behavior continues the decoupled regime verified by `corr(quote_signal, distance) = +0.0055–+0.0174` in `validation.csv` (matching August).
4. **Unseen Cities & Synthetic Coordinates:** The `8` unseen validation cities (`12.06%` of `validation.csv`) lack training OOF city priors (`0.0`) and rely on coordinate/LOCO K-NN priors and haul distance (`spatial_compact`), yielding an expected unseen-city MAE premium observed in Phase 3's 8-city audit (`$135.00` unseen vs `$108.24` seen CatBoost MAE).
5. **Secular Trend Stationarity:** Exponential `90`-day recency weighting adapts levels toward late-2025 without asserting unbounded linear drift beyond `Oct 31`.

---

## 10. Verification Status & Reproducibility

### Official Scorer Verification (`score.py`)

Running the unmodified assessment scorer on the finalized submission artifacts exits with status `0`:

```bash
python score.py --predictions predictions/validation_predictions.csv --december-predictions predictions/december_chart_inputs.csv --output-dir reports
```

Observed output:
```text
Validated 12,000 final predictions.
Validated 31 fixed December predictions.
Created chart: reports\candidate_december.png
Final validation metrics are calculated by Spotter after submission.
```

Verified submission summaries:
- `predictions/validation_predictions.csv`: `12,000 × 2` (`load_id,predicted_rate`), `0` nulls, `0` duplicates, exact `TE-000001..TE-012000` match with `validation-predictions-template.csv`, range `[$203.41, $6,833.64]` (`median $2,059.10`, `mean $2,386.77`; Nov mean `$2,388.94`, Dec mean `$2,384.71`; unseen-city mean `$2,434.19` vs seen-city mean `$2,380.26`).
- `predictions/december_chart_inputs.csv`: `31 × 7`, original 6 columns identical to `december-chart-inputs.csv`, exact dates `2025-12-01`..`2025-12-31`, range `[$811.51, $848.14]` (`median $826.57`, `mean $826.70`).

### Full End-to-End Reproduction Steps

```bash
# 1. Install dependencies (CPU, Windows/Linux compatible)
python -m pip install -r requirements.txt

# 2. Run Phase 1 Exploratory Data Analysis (writes local eda_outputs/)
python src/eda.py

# 3. Run Phase 2 Chronological Baselines, quote_signal Ablation & Spatial Audit (writes results/)
python src/validate.py

# 4. Run Phase 3 Optimization, Final Fits & Export (writes results/, predictions/, and reports/)
python -u src/train_pipeline.py

# 5. Validate final submission files & regenerate chart in reports/
python score.py --predictions predictions/validation_predictions.csv --december-predictions predictions/december_chart_inputs.csv --output-dir reports
```
