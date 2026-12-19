"""Chronological validation and model benchmarking harness for the
Freight Rate Prediction Challenge.

Designed strictly for CPU execution within an 8 GB RAM budget:
- Sequential model execution with explicit memory cleanup (`gc.collect()`).
- float32 feature matrices and sparse one-hot encoding for Ridge.
- Expanding-window chronological validation (Folds 1-3) + August decoupled
  regime diagnostic + unseen-city spatial generalization audit.
- Separate benchmarking for Full-feature (validation.csv) and Common-feature
  (december-chart-inputs.csv compatible) pipelines without fabricating features.
- Does NOT generate final submission predictions (`validation_predictions.csv`)
  or overwrite `december-chart-inputs.csv`.
"""

from __future__ import annotations

import argparse
import ctypes
from dataclasses import replace
import gc
from pathlib import Path
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import lightgbm as lgb

try:
    from catboost import CatBoostRegressor

    HAS_CATBOOST = True
except ImportError:  # pragma: no cover - handled cleanly if unavailable
    CatBoostRegressor = None
    HAS_CATBOOST = False

try:
    from src.features import (
        FeatureConfig,
        FreightFeaturePipeline,
        load_freight_dataframe,
        release_memory,
        resolve_dataset_path,
    )
except ImportError:  # Allow running directly as `python src/validate.py`
    from features import (
        FeatureConfig,
        FreightFeaturePipeline,
        load_freight_dataframe,
        release_memory,
        resolve_dataset_path,
    )

PROJECT_ROOT = Path(__file__).resolve().parent.parent

EXPANDING_FOLDS = [
    ("Fold1_MayJun", "2025-05-01", "2025-07-01"),
    ("Fold2_JulAug", "2025-07-01", "2025-09-01"),
    ("Fold3_SepOct", "2025-09-01", "2025-11-01"),
]

AUG_DIAGNOSTIC_FOLD = ("Diag_Aug", "2025-08-01", "2025-09-01")

# 8 geographically diverse cities held out in Spatial-Chronological unseen-city test
HOLDOUT_CITIES = [
    "Albany",
    "Atlanta",
    "Dallas",
    "Houston",
    "Indianapolis",
    "Phoenix",
    "Salt Lake City",
    "San Francisco",
]


def get_process_rss_mb() -> float:
    """Return current process RSS memory in MiB on Windows (or NaN if unavailable)."""
    try:
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return round(counters.WorkingSetSize / (1024.0**2), 2)
    except Exception:
        pass
    return float("nan")


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    distance: np.ndarray,
) -> dict[str, float]:
    """Compute MAE, RMSE, R2 overall and on clean core vs extreme outlier slices."""
    y_true_f = y_true.astype(np.float64)
    y_pred_f = np.maximum(y_pred.astype(np.float64), 1.0)
    rpm_true = y_true_f / np.maximum(distance.astype(np.float64), 1.0)
    core_mask = (rpm_true >= 1.0) & (rpm_true <= 4.0)

    metrics = {
        "mae": round(float(mean_absolute_error(y_true_f, y_pred_f)), 3),
        "rmse": round(float(root_mean_squared_error(y_true_f, y_pred_f)), 3),
        "r2": round(float(r2_score(y_true_f, y_pred_f)), 5),
        "wape_pct": round(float(np.sum(np.abs(y_true_f - y_pred_f)) / np.sum(y_true_f) * 100.0), 3),
    }
    if core_mask.any():
        metrics["core_mae"] = round(float(mean_absolute_error(y_true_f[core_mask], y_pred_f[core_mask])), 3)
        metrics["core_rmse"] = round(float(root_mean_squared_error(y_true_f[core_mask], y_pred_f[core_mask])), 3)
        metrics["core_r2"] = round(float(r2_score(y_true_f[core_mask], y_pred_f[core_mask])), 5)
    else:
        metrics["core_mae"] = float("nan")
        metrics["core_rmse"] = float("nan")
        metrics["core_r2"] = float("nan")
    return metrics


def _prepare_target(
    y_rate: np.ndarray,
    distance: np.ndarray,
    target_mode: str,
) -> np.ndarray:
    if target_mode == "direct":
        return y_rate.astype(np.float32)
    if target_mode == "rpm":
        return (y_rate.astype(np.float64) / np.maximum(distance.astype(np.float64), 1.0)).astype(np.float32)
    if target_mode == "log1p":
        return np.log1p(y_rate.astype(np.float64)).astype(np.float32)
    raise ValueError(f"Unsupported target_mode: {target_mode}")


def _reconstruct_rate(
    raw_pred: np.ndarray,
    distance: np.ndarray,
    target_mode: str,
    smearing_factor: float = 1.0,
) -> np.ndarray:
    if target_mode == "direct":
        return np.maximum(raw_pred.astype(np.float64), 1.0)
    if target_mode == "rpm":
        return np.maximum(raw_pred.astype(np.float64) * distance.astype(np.float64), 1.0)
    if target_mode == "log1p":
        return np.maximum(np.expm1(raw_pred.astype(np.float64)) * smearing_factor, 1.0)
    raise ValueError(f"Unsupported target_mode: {target_mode}")


def fit_predict_model(
    model_name: str,
    X_tr: pd.DataFrame,
    y_tr_rate: np.ndarray,
    dist_tr: np.ndarray,
    X_va: pd.DataFrame,
    dist_va: np.ndarray,
    num_cols: list[str],
    cat_cols: list[str],
    target_mode: str = "rpm",
    loss_mode: str = "l2",
    random_state: int = 42,
) -> tuple[np.ndarray, float]:
    """Fit one CPU-friendly baseline model sequentially and return predictions + runtime."""
    t0 = time.perf_counter()
    y_tr_target = _prepare_target(y_tr_rate, dist_tr, target_mode)

    if model_name == "Ridge":
        scaler = StandardScaler()
        X_tr_num = sparse.csr_matrix(scaler.fit_transform(X_tr[num_cols].fillna(0.0).to_numpy(dtype=np.float32)))
        X_va_num = sparse.csr_matrix(scaler.transform(X_va[num_cols].fillna(0.0).to_numpy(dtype=np.float32)))
        ohe = OneHotEncoder(handle_unknown="ignore", dtype=np.float32)
        X_tr_cat = ohe.fit_transform(X_tr[cat_cols].astype(str))
        X_va_cat = ohe.transform(X_va[cat_cols].astype(str))
        X_tr_sp = sparse.hstack([X_tr_num, X_tr_cat], format="csr")
        X_va_sp = sparse.hstack([X_va_num, X_va_cat], format="csr")

        model = Ridge(alpha=10.0)
        model.fit(X_tr_sp, y_tr_target)
        raw_tr_pred = model.predict(X_tr_sp)
        raw_va_pred = model.predict(X_va_sp)
        release_memory(X_tr_num, X_va_num, X_tr_cat, X_va_cat, X_tr_sp, X_va_sp, model, scaler, ohe)

    elif model_name == "RandomForest":
        # Avoid high-cardinality one-hot for RF on 8 GB RAM; encode low-cardinality cats only
        low_cat_cols = [c for c in cat_cols if c not in ("pickup", "delivery")]
        X_tr_num = X_tr[num_cols].fillna(0.0).to_numpy(dtype=np.float32)
        X_va_num = X_va[num_cols].fillna(0.0).to_numpy(dtype=np.float32)
        if low_cat_cols:
            ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
            X_tr_mat = np.hstack([X_tr_num, ohe.fit_transform(X_tr[low_cat_cols].astype(str))])
            X_va_mat = np.hstack([X_va_num, ohe.transform(X_va[low_cat_cols].astype(str))])
        else:
            ohe = None
            X_tr_mat, X_va_mat = X_tr_num, X_va_num

        model = RandomForestRegressor(
            n_estimators=90,
            max_depth=16,
            min_samples_leaf=10,
            max_samples=0.75,
            n_jobs=2,
            random_state=random_state,
        )
        model.fit(X_tr_mat, y_tr_target)
        raw_tr_pred = model.predict(X_tr_mat)
        raw_va_pred = model.predict(X_va_mat)
        release_memory(X_tr_num, X_va_num, X_tr_mat, X_va_mat, model, ohe)

    elif model_name == "LightGBM":
        obj_map = {"l2": "regression", "huber": "huber", "l1": "regression_l1"}
        objective = obj_map[loss_mode]
        X_tr_lgb = X_tr.copy()
        X_va_lgb = X_va.copy()
        for c in cat_cols:
            cats = pd.Index(X_tr_lgb[c].astype(str).unique()).union(pd.Index(["__UNK__"]))
            X_tr_lgb[c] = pd.Categorical(X_tr_lgb[c].astype(str), categories=cats)
            va_vals = X_va_lgb[c].astype(str).where(X_va_lgb[c].astype(str).isin(cats), "__UNK__")
            X_va_lgb[c] = pd.Categorical(va_vals, categories=cats)

        params: dict[str, Any] = {
            "objective": objective,
            "n_estimators": 350,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "min_child_samples": 30,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "max_bin": 255,
            "n_jobs": 4,
            "random_state": random_state,
            "verbosity": -1,
            "force_col_wise": True,
        }
        if objective == "huber":
            params["alpha"] = 0.5 if target_mode == "rpm" else (0.15 if target_mode == "log1p" else 350.0)

        model = lgb.LGBMRegressor(**params)
        model.fit(X_tr_lgb, y_tr_target, categorical_feature=cat_cols)
        raw_tr_pred = model.predict(X_tr_lgb)
        raw_va_pred = model.predict(X_va_lgb)
        release_memory(X_tr_lgb, X_va_lgb, model)

    elif model_name == "CatBoost":
        if not HAS_CATBOOST or CatBoostRegressor is None:
            raise RuntimeError("CatBoost is not installed; cannot run CatBoost benchmark.")
        loss_map = {"l2": "RMSE", "huber": "Huber:delta=0.5", "l1": "MAE"}
        X_tr_cb = X_tr.copy()
        X_va_cb = X_va.copy()
        for c in cat_cols:
            X_tr_cb[c] = X_tr_cb[c].astype(str)
            X_va_cb[c] = X_va_cb[c].astype(str)

        model = CatBoostRegressor(
            iterations=500,
            depth=6,
            learning_rate=0.05,
            l2_leaf_reg=5.0,
            loss_function=loss_map[loss_mode],
            thread_count=4,
            used_ram_limit="2.5gb",
            random_seed=random_state,
            verbose=0,
        )
        model.fit(X_tr_cb, y_tr_target, cat_features=cat_cols)
        raw_tr_pred = model.predict(X_tr_cb)
        raw_va_pred = model.predict(X_va_cb)
        release_memory(X_tr_cb, X_va_cb, model)

    else:
        raise ValueError(f"Unknown model_name: {model_name}")

    smearing = 1.0
    if target_mode == "log1p":
        # Duan's smearing factor strictly computed on training residuals
        tr_resid = y_tr_target.astype(np.float64) - raw_tr_pred.astype(np.float64)
        smearing = float(np.mean(np.exp(np.clip(tr_resid, -3.0, 3.0))))

    y_va_pred = _reconstruct_rate(raw_va_pred, dist_va, target_mode, smearing_factor=smearing)
    elapsed = round(time.perf_counter() - t0, 2)
    return y_va_pred, elapsed


def evaluate_config_across_folds(
    df: pd.DataFrame,
    folds: list[tuple[str, str, str]],
    config: FeatureConfig,
    models: list[str],
    experiment_label: str,
    target_mode: str = "rpm",
    loss_mode: str = "l2",
) -> list[dict[str, Any]]:
    """Run sequential model evaluation across specified chronological folds."""
    results: list[dict[str, Any]] = []
    for fold_name, val_start, val_end in folds:
        tr_mask = df["date_dt"] < pd.Timestamp(val_start)
        va_mask = (df["date_dt"] >= pd.Timestamp(val_start)) & (df["date_dt"] < pd.Timestamp(val_end))

        df_tr = df.loc[tr_mask].reset_index(drop=True)
        df_va = df.loc[va_mask].reset_index(drop=True)
        y_tr = df_tr["posted_rate"].to_numpy(dtype=np.float32)
        y_va = df_va["posted_rate"].to_numpy(dtype=np.float32)
        dist_tr = df_tr["distance"].to_numpy(dtype=np.float32)
        dist_va = df_va["distance"].to_numpy(dtype=np.float32)

        pipe = FreightFeaturePipeline(config)
        X_tr = pipe.fit_transform(df_tr, y_tr)
        X_va = pipe.transform(df_va)
        num_cols = pipe.numeric_columns_
        cat_cols = pipe.categorical_columns_
        release_memory(df_tr, df_va, pipe)

        for model_name in models:
            y_pred, secs = fit_predict_model(
                model_name=model_name,
                X_tr=X_tr,
                y_tr_rate=y_tr,
                dist_tr=dist_tr,
                X_va=X_va,
                dist_va=dist_va,
                num_cols=num_cols,
                cat_cols=cat_cols,
                target_mode=target_mode,
                loss_mode=loss_mode,
            )
            m = compute_regression_metrics(y_va, y_pred, dist_va)
            row = {
                "experiment": experiment_label,
                "schema": config.schema,
                "fold": fold_name,
                "n_train": int(tr_mask.sum()),
                "n_val": int(va_mask.sum()),
                "model": model_name,
                "target_mode": target_mode,
                "loss_mode": loss_mode,
                "include_quote_signal": config.include_quote_signal,
                "use_abs_weight": config.use_abs_weight,
                "use_spatial_features": config.use_spatial_features,
                "use_known_city_coords_in_common": config.use_known_city_coords_in_common,
                "date_mode": config.date_mode,
                "n_features": int(X_tr.shape[1]),
                "runtime_sec": secs,
                "rss_mb": get_process_rss_mb(),
                **m,
            }
            results.append(row)
            print(
                f"[{experiment_label}] {fold_name} | {model_name:12s} | "
                f"MAE={m['mae']:6.2f} RMSE={m['rmse']:7.2f} R2={m['r2']:.4f} "
                f"(Core MAE={m['core_mae']:6.2f} R2={m['core_r2']:.4f}) | {secs:.1f}s RSS={row['rss_mb']}MB"
            )
        release_memory(X_tr, X_va, y_tr, y_va, dist_tr, dist_va)
    return results


def run_quote_signal_ablation(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Quantify quote_signal impact across random CV, expanding folds, and August."""
    rows: list[dict[str, Any]] = []

    # 1. Random 5-fold CV (for contrast against chronological validation)
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    for inc_qs in (False, True):
        cfg = FeatureConfig(schema="full", include_quote_signal=inc_qs)
        oof_preds = np.zeros(len(df), dtype=np.float64)
        t0 = time.perf_counter()
        for tr_idx, va_idx in kf.split(df):
            df_tr = df.iloc[tr_idx].reset_index(drop=True)
            df_va = df.iloc[va_idx].reset_index(drop=True)
            y_tr = df_tr["posted_rate"].to_numpy(dtype=np.float32)
            d_tr = df_tr["distance"].to_numpy(dtype=np.float32)
            d_va = df_va["distance"].to_numpy(dtype=np.float32)
            pipe = FreightFeaturePipeline(cfg)
            X_tr = pipe.fit_transform(df_tr, y_tr)
            X_va = pipe.transform(df_va)
            preds, _ = fit_predict_model(
                "LightGBM", X_tr, y_tr, d_tr, X_va, d_va, pipe.numeric_columns_, pipe.categorical_columns_
            )
            oof_preds[va_idx] = preds
            release_memory(df_tr, df_va, pipe, X_tr, X_va)
        m = compute_regression_metrics(
            df["posted_rate"].to_numpy(dtype=np.float32),
            oof_preds,
            df["distance"].to_numpy(dtype=np.float32),
        )
        rows.append(
            {
                "experiment": "quote_signal_ablation",
                "schema": "full",
                "fold": "Random_5Fold_CV",
                "n_train": int(len(df) * 0.8),
                "n_val": len(df),
                "model": "LightGBM",
                "target_mode": "rpm",
                "loss_mode": "l2",
                "include_quote_signal": inc_qs,
                "use_abs_weight": True,
                "use_spatial_features": True,
                "use_known_city_coords_in_common": False,
                "date_mode": "harmonics",
                "n_features": -1,
                "runtime_sec": round(time.perf_counter() - t0, 2),
                "rss_mb": get_process_rss_mb(),
                **m,
            }
        )
        print(
            f"[quote_signal_ablation] Random_5Fold_CV | include_qs={str(inc_qs):5s} | "
            f"MAE={m['mae']:6.2f} RMSE={m['rmse']:7.2f} R2={m['r2']:.4f}"
        )

    # 2. Chronological expanding folds + August decoupled diagnostic
    chrono_plus_aug = EXPANDING_FOLDS + [AUG_DIAGNOSTIC_FOLD]
    for inc_qs in (False, True):
        cfg = FeatureConfig(schema="full", include_quote_signal=inc_qs)
        rows.extend(
            evaluate_config_across_folds(
                df,
                chrono_plus_aug,
                cfg,
                ["Ridge", "LightGBM"],
                experiment_label="quote_signal_ablation",
            )
        )
    return rows


def run_spatial_unseen_city_audit(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Simulate 8 unseen validation cities in Fold 3 (Jan-Aug -> Sep-Oct)."""
    tr_mask = df["date_dt"] < pd.Timestamp("2025-09-01")
    va_mask = (df["date_dt"] >= pd.Timestamp("2025-09-01")) & (df["date_dt"] < pd.Timestamp("2025-11-01"))

    df_tr_full = df.loc[tr_mask]
    unseen_tr_touch = df_tr_full["pickup"].isin(HOLDOUT_CITIES) | df_tr_full["delivery"].isin(HOLDOUT_CITIES)
    df_tr = df_tr_full.loc[~unseen_tr_touch].reset_index(drop=True)
    df_va = df.loc[va_mask].reset_index(drop=True)

    va_unseen_mask = (df_va["pickup"].isin(HOLDOUT_CITIES) | df_va["delivery"].isin(HOLDOUT_CITIES)).to_numpy()
    y_tr = df_tr["posted_rate"].to_numpy(dtype=np.float32)
    y_va = df_va["posted_rate"].to_numpy(dtype=np.float32)
    d_tr = df_tr["distance"].to_numpy(dtype=np.float32)
    d_va = df_va["distance"].to_numpy(dtype=np.float32)

    out: list[dict[str, Any]] = []
    for use_spatial in (False, True):
        for use_oof in (True, False):
            if not use_spatial and not use_oof:
                continue
            cfg = FeatureConfig(
                schema="full",
                use_spatial_features=use_spatial,
                use_oof_route_encoding=use_oof,
            )
            pipe = FreightFeaturePipeline(cfg)
            X_tr = pipe.fit_transform(df_tr, y_tr)
            X_va = pipe.transform(df_va)
            for model_name in ("Ridge", "LightGBM"):
                preds, secs = fit_predict_model(
                    model_name, X_tr, y_tr, d_tr, X_va, d_va, pipe.numeric_columns_, pipe.categorical_columns_
                )
                for slice_name, smask in (
                    ("SeenCities", ~va_unseen_mask),
                    ("UnseenCities_8HeldOut", va_unseen_mask),
                ):
                    m = compute_regression_metrics(y_va[smask], preds[smask], d_va[smask])
                    out.append(
                        {
                            "experiment": "spatial_unseen_city_audit",
                            "model": model_name,
                            "use_spatial_features": use_spatial,
                            "use_oof_route_encoding": use_oof,
                            "slice": slice_name,
                            "n_train": len(df_tr),
                            "n_val_slice": int(smask.sum()),
                            "runtime_sec": secs,
                            **m,
                        }
                    )
                    print(
                        f"[spatial_audit] {model_name:8s} spatial={str(use_spatial):5s} oof={str(use_oof):5s} "
                        f"| {slice_name:21s} MAE={m['mae']:6.2f} RMSE={m['rmse']:7.2f} CoreMAE={m['core_mae']:6.2f}"
                    )
            release_memory(pipe, X_tr, X_va)

    release_memory(df_tr, df_va, y_tr, y_va, d_tr, d_va)
    return out


def run_target_outlier_and_weight_ablations(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Compare target formulations, outlier-robust losses, and abs_weight vs raw weight."""
    rows: list[dict[str, Any]] = []
    fold3 = [EXPANDING_FOLDS[2]]  # Jan-Aug -> Sep-Oct

    # 1. Target transformation & loss comparisons on Fold 3
    cfg_full = FeatureConfig(schema="full")
    for target_mode in ("direct", "rpm", "log1p"):
        for loss_mode in ("l2", "huber", "l1"):
            models = ["Ridge", "LightGBM"] if (target_mode in ("direct", "rpm") and loss_mode == "l2") else ["LightGBM"]
            rows.extend(
                evaluate_config_across_folds(
                    df,
                    fold3,
                    cfg_full,
                    models,
                    experiment_label="target_and_loss_ablation",
                    target_mode=target_mode,
                    loss_mode=loss_mode,
                )
            )

    # 2. Weight ablation: raw weight vs abs_weight + flags (overall + negative-weight subset)
    tr_mask = df["date_dt"] < pd.Timestamp("2025-09-01")
    va_mask = (df["date_dt"] >= pd.Timestamp("2025-09-01")) & (df["date_dt"] < pd.Timestamp("2025-11-01"))
    df_tr = df.loc[tr_mask].reset_index(drop=True)
    df_va = df.loc[va_mask].reset_index(drop=True)
    y_tr = df_tr["posted_rate"].to_numpy(dtype=np.float32)
    y_va = df_va["posted_rate"].to_numpy(dtype=np.float32)
    d_tr = df_tr["distance"].to_numpy(dtype=np.float32)
    d_va = df_va["distance"].to_numpy(dtype=np.float32)
    neg_w_mask = (df_va["weight"] < 0).to_numpy()

    for use_abs in (False, True):
        cfg_w = FeatureConfig(schema="full", use_abs_weight=use_abs)
        pipe = FreightFeaturePipeline(cfg_w)
        X_tr = pipe.fit_transform(df_tr, y_tr)
        X_va = pipe.transform(df_va)
        for model_name in ("Ridge", "LightGBM"):
            preds, secs = fit_predict_model(
                model_name, X_tr, y_tr, d_tr, X_va, d_va, pipe.numeric_columns_, pipe.categorical_columns_
            )
            m_all = compute_regression_metrics(y_va, preds, d_va)
            rows.append(
                {
                    "experiment": "weight_ablation_all",
                    "schema": "full",
                    "fold": "Fold3_SepOct",
                    "n_train": len(df_tr),
                    "n_val": len(df_va),
                    "model": model_name,
                    "target_mode": "rpm",
                    "loss_mode": "l2",
                    "include_quote_signal": False,
                    "use_abs_weight": use_abs,
                    "use_spatial_features": True,
                    "use_known_city_coords_in_common": False,
                    "date_mode": "harmonics",
                    "n_features": int(X_tr.shape[1]),
                    "runtime_sec": secs,
                    "rss_mb": get_process_rss_mb(),
                    **m_all,
                }
            )
            if neg_w_mask.any():
                m_neg = compute_regression_metrics(y_va[neg_w_mask], preds[neg_w_mask], d_va[neg_w_mask])
                rows.append(
                    {
                        "experiment": "weight_ablation_neg_subset",
                        "schema": "full",
                        "fold": f"Fold3_NegWeight_n{int(neg_w_mask.sum())}",
                        "n_train": len(df_tr),
                        "n_val": int(neg_w_mask.sum()),
                        "model": model_name,
                        "target_mode": "rpm",
                        "loss_mode": "l2",
                        "include_quote_signal": False,
                        "use_abs_weight": use_abs,
                        "use_spatial_features": True,
                        "use_known_city_coords_in_common": False,
                        "date_mode": "harmonics",
                        "n_features": int(X_tr.shape[1]),
                        "runtime_sec": secs,
                        "rss_mb": get_process_rss_mb(),
                        **m_neg,
                    }
                )
        release_memory(pipe, X_tr, X_va)

    release_memory(df_tr, df_va, y_tr, y_va, d_tr, d_va)
    return rows


def run_december_extrapolation_study(
    df_tr_full: pd.DataFrame,
    df_va: pd.DataFrame,
    df_dec: pd.DataFrame,
    out_dir: Path,
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """Compare date extrapolation modes on Common schema and inspect December diagnostics."""
    chrono_rows: list[dict[str, Any]] = []
    date_modes = ("cyclical", "harmonics", "linear_trend", "piecewise_trend")

    # 1. Chronological backtest across Folds 1-3 for each date_mode under Common schema
    for d_mode in date_modes:
        cfg = FeatureConfig(schema="common", date_mode=d_mode)  # type: ignore[arg-type]
        chrono_rows.extend(
            evaluate_config_across_folds(
                df_tr_full,
                EXPANDING_FOLDS,
                cfg,
                ["Ridge", "LightGBM"],
                experiment_label="december_date_extrapolation",
            )
        )

    # 2. Fit on Jan-Oct 2025 ONLY for diagnostic curve inspection on december-chart-inputs
    #    and compare alignment against Full-feature validation.csv predictions on Nov-Dec
    y_full = df_tr_full["posted_rate"].to_numpy(dtype=np.float32)
    d_full = df_tr_full["distance"].to_numpy(dtype=np.float32)
    d_dec = df_dec["distance"].to_numpy(dtype=np.float32)
    d_va = df_va["distance"].to_numpy(dtype=np.float32)

    dec_diag = df_dec[["date", "pickup", "delivery", "distance", "equipment", "weight"]].copy()
    val_nov_dec_compare: list[dict[str, Any]] = []

    # Full-feature reference predictions on Nov-Dec (for drift alignment check only)
    pipe_full = FreightFeaturePipeline(FeatureConfig(schema="full", date_mode="harmonics"))
    X_tr_f = pipe_full.fit_transform(df_tr_full, y_full)
    X_va_f = pipe_full.transform(df_va)
    va_full_lgb, _ = fit_predict_model(
        "LightGBM", X_tr_f, y_full, d_full, X_va_f, d_va, pipe_full.numeric_columns_, pipe_full.categorical_columns_
    )
    release_memory(pipe_full, X_tr_f, X_va_f)

    # Historical Lexington -> Fort Wayne Dry Van reference bounds
    lane_hist = df_tr_full[
        (df_tr_full["pickup"] == "Lexington")
        & (df_tr_full["delivery"] == "Fort Wayne")
        & (df_tr_full["equipment"] == "Dry Van")
    ]
    lane_360_rpm_med = float((lane_hist["posted_rate"] / lane_hist["distance"]).median())
    lane_360_est = lane_360_rpm_med * 360.0

    for d_mode in date_modes:
        for model_name in ("Ridge", "LightGBM"):
            cfg = FeatureConfig(schema="common", date_mode=d_mode)  # type: ignore[arg-type]
            pipe = FreightFeaturePipeline(cfg)
            X_tr = pipe.fit_transform(df_tr_full, y_full)
            X_dec = pipe.transform(df_dec)
            X_va_c = pipe.transform(df_va)

            pred_dec, _ = fit_predict_model(
                model_name, X_tr, y_full, d_full, X_dec, d_dec, pipe.numeric_columns_, pipe.categorical_columns_
            )
            pred_va_c, _ = fit_predict_model(
                model_name, X_tr, y_full, d_full, X_va_c, d_va, pipe.numeric_columns_, pipe.categorical_columns_
            )
            col_key = f"{model_name}_{d_mode}"
            dec_diag[col_key] = np.round(pred_dec, 2)

            # Check correlation & mean gap vs Full-feature LightGBM on Nov-Dec validation.csv
            val_nov_dec_compare.append(
                {
                    "model_config": col_key,
                    "val_mean_pred": round(float(np.mean(pred_va_c)), 2),
                    "full_lgb_val_mean_pred": round(float(np.mean(va_full_lgb)), 2),
                    "mean_diff_vs_full_lgb": round(float(np.mean(pred_va_c - va_full_lgb)), 2),
                    "corr_vs_full_lgb": round(float(np.corrcoef(pred_va_c, va_full_lgb)[0, 1]), 5),
                    "dec_min_pred": round(float(np.min(pred_dec)), 2),
                    "dec_mean_pred": round(float(np.mean(pred_dec)), 2),
                    "dec_max_pred": round(float(np.max(pred_dec)), 2),
                    "dec_std_pred": round(float(np.std(pred_dec)), 2),
                    "hist_lane_360mi_median": round(lane_360_est, 2),
                }
            )
            release_memory(pipe, X_tr, X_dec, X_va_c)

    dec_diag.to_csv(out_dir / "december_diagnostics.csv", index=False)
    pd.DataFrame(val_nov_dec_compare).to_csv(out_dir / "december_extrapolation_summary.csv", index=False)

    # Diagnostic visualization of December extrapolation curves
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8))
    dates_dt = pd.to_datetime(dec_diag["date"])
    palette = {
        "cyclical": "#455A60",
        "harmonics": "#064A56",
        "linear_trend": "#C85A32",
        "piecewise_trend": "#D99B26",
    }
    for ax, m_name in ((axes[0], "Ridge"), (axes[1], "LightGBM")):
        for d_mode, col in palette.items():
            ax.plot(
                dates_dt,
                dec_diag[f"{m_name}_{d_mode}"],
                marker="o",
                markersize=2.8,
                linewidth=2.0,
                color=col,
                label=d_mode,
            )
        ax.axhline(lane_360_est, color="black", linestyle="--", linewidth=1.2, label=f"Jan-Oct Lane Med (${lane_360_est:.0f})")
        ax.set_title(f"December Common-Feature Extrapolation ({m_name})", fontweight="bold")
        ax.set_ylabel("Diagnostic Predicted Rate ($)")
        ax.tick_params(axis="x", rotation=30)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", color="#D9E2E4", linewidth=0.7)
        ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_dir / "december_extrapolation_diagnostic.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    gc.collect()

    return chrono_rows, dec_diag


def run_all_validation(base_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = resolve_dataset_path(base_dir, ["train-test.csv", "data/train_test.csv"], "train")
    val_path = resolve_dataset_path(base_dir, ["validation.csv", "data/validation.csv"], "validation")
    dec_path = resolve_dataset_path(
        base_dir, ["december-chart-inputs.csv", "data/december_chart_inputs.csv"], "december"
    )

    df_tr = load_freight_dataframe(train_path, is_train=True)
    df_va = load_freight_dataframe(val_path, is_train=False)
    df_dec = load_freight_dataframe(dec_path, is_train=False)

    models_4 = ["Ridge", "RandomForest", "LightGBM"]
    if HAS_CATBOOST:
        models_4.append("CatBoost")
    else:
        print("WARNING: CatBoost not available; running 3-model comparison.")

    all_benchmark_rows: list[dict[str, Any]] = []

    print("\n=== 1. EXPANDING-WINDOW 4-MODEL BENCHMARK: FULL SCHEMA (NO quote_signal) ===")
    all_benchmark_rows.extend(
        evaluate_config_across_folds(
            df_tr,
            EXPANDING_FOLDS,
            FeatureConfig(schema="full", include_quote_signal=False, date_mode="harmonics"),
            models_4,
            experiment_label="benchmark_full_schema",
        )
    )

    print("\n=== 2. EXPANDING-WINDOW 4-MODEL BENCHMARK: COMMON SCHEMA (DECEMBER COMPATIBLE) ===")
    all_benchmark_rows.extend(
        evaluate_config_across_folds(
            df_tr,
            EXPANDING_FOLDS,
            FeatureConfig(schema="common", include_quote_signal=False, date_mode="harmonics"),
            models_4,
            experiment_label="benchmark_common_schema",
        )
    )

    print("\n=== 3. COMMON SCHEMA + STATIC KNOWN-CITY COORDINATE LOOKUP ABLATION ===")
    all_benchmark_rows.extend(
        evaluate_config_across_folds(
            df_tr,
            EXPANDING_FOLDS,
            FeatureConfig(
                schema="common",
                include_quote_signal=False,
                use_known_city_coords_in_common=True,
                date_mode="harmonics",
            ),
            ["Ridge", "LightGBM"],
            experiment_label="benchmark_common_geolookup",
        )
    )

    print("\n=== 4. AUGUST DECOUPLED DIAGNOSTIC (FULL VS COMMON) ===")
    for schema_name in ("full", "common"):
        all_benchmark_rows.extend(
            evaluate_config_across_folds(
                df_tr,
                [AUG_DIAGNOSTIC_FOLD],
                FeatureConfig(schema=schema_name, include_quote_signal=False, date_mode="harmonics"),  # type: ignore[arg-type]
                models_4,
                experiment_label=f"august_diagnostic_{schema_name}",
            )
        )

    print("\n=== 5. QUOTE_SIGNAL CHRONOLOGICAL & RANDOM CV ABLATION ===")
    all_benchmark_rows.extend(run_quote_signal_ablation(df_tr))

    print("\n=== 6. TARGET TRANSFORMATIONS, OUTLIER LOSSES & WEIGHT ABLATION ===")
    all_benchmark_rows.extend(run_target_outlier_and_weight_ablations(df_tr))

    print("\n=== 7. SPATIAL UNSEEN-CITY GENERALIZATION AUDIT ===")
    spatial_rows = run_spatial_unseen_city_audit(df_tr)
    pd.DataFrame(spatial_rows).to_csv(out_dir / "spatial_unseen_city_results.csv", index=False)

    print("\n=== 8. DECEMBER EXTRAPOLATION & TEMPORAL DIAGNOSTIC ===")
    dec_chrono_rows, _ = run_december_extrapolation_study(df_tr, df_va, df_dec, out_dir)
    all_benchmark_rows.extend(dec_chrono_rows)

    bench_df = pd.DataFrame(all_benchmark_rows)
    bench_df.to_csv(out_dir / "chronological_validation_results.csv", index=False)

    # Aggregate 3-fold means for clean summary table
    summary_cols = ["experiment", "schema", "model", "target_mode", "loss_mode", "include_quote_signal", "date_mode"]
    fold_subset = bench_df[bench_df["fold"].isin([f[0] for f in EXPANDING_FOLDS])]
    agg_df = (
        fold_subset.groupby(summary_cols, dropna=False)[
            ["mae", "rmse", "r2", "core_mae", "core_rmse", "core_r2", "runtime_sec"]
        ]
        .mean()
        .round(4)
        .reset_index()
        .sort_values(["experiment", "rmse"])
    )
    agg_df.to_csv(out_dir / "model_comparison_summary.csv", index=False)

    print("\nValidation suite finished cleanly.")
    print(f"- chronological_validation_results: {out_dir / 'chronological_validation_results.csv'}")
    print(f"- model_comparison_summary: {out_dir / 'model_comparison_summary.csv'}")
    print(f"- spatial_unseen_city_results: {out_dir / 'spatial_unseen_city_results.csv'}")
    print(f"- december_diagnostics: {out_dir / 'december_diagnostics.csv'}")
    print(f"- december_extrapolation_summary: {out_dir / 'december_extrapolation_summary.csv'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run chronological validation & model benchmarks.")
    parser.add_argument("--base-dir", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_all_validation(args.base_dir.resolve(), args.output_dir.resolve())
