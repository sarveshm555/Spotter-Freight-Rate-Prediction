"""Phase 3: Model Optimization, Chronological Validation, December Forecasting,
and Verified Submission Generation for the Freight Rate Prediction Challenge.

Strict adherence to Phase 3 rules:
- CPU-only training within 8 GB RAM: float32 features, sequential model runs,
  explicit `gc.collect()` after every fold/model.
- Optimization across ALL THREE expanding-window chronological folds
  (May-Jun, Jul-Aug, Sep-Oct) plus per-month, negative-weight, market_index
  stability, and 8-city unseen-city audits.
- Separate December-compatible pipeline using strictly common columns
  (no fabricated features, no artificial smoothing, no arbitrary multipliers).
- Preserves all original datasets untouched; writes new prediction files
  (`validation_predictions.csv` and `december_predictions.csv`) and validates
  them with the unmodified assessment `score.py`.
"""

from __future__ import annotations

import argparse
import ctypes
import gc
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import lightgbm as lgb
from catboost import CatBoostRegressor

try:
    from src.features import (
        FeatureConfig,
        FreightFeaturePipeline,
        load_freight_dataframe,
        release_memory,
        resolve_dataset_path,
    )
except ImportError:  # Allow running directly as `python src/train_pipeline.py`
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

TUNED_FULL_SPECS: list[tuple[str, str, str, bool, float | None, dict[str, Any], str]] = [
    ("Ridge", "log1p", "l2", True, 90.0, {"alpha": 10.0}, "Ridge_log1p_rec90"),
    ("Ridge", "log_rpm", "l2", True, 90.0, {"alpha": 10.0}, "Ridge_logrpm_rec90"),
    ("LightGBM", "log1p", "huber", True, 90.0, {"n_estimators": 700, "learning_rate": 0.03, "num_leaves": 31, "min_child_samples": 40, "huber_delta": 0.12}, "LGBM_log1p_huber_rec90"),
    ("LightGBM", "log1p", "huber", True, 120.0, {"n_estimators": 800, "learning_rate": 0.03, "num_leaves": 47, "min_child_samples": 40, "huber_delta": 0.12}, "LGBM_log1p_huber_rec120_47l"),
    ("LightGBM", "log_rpm", "huber", True, 90.0, {"n_estimators": 700, "learning_rate": 0.03, "num_leaves": 47, "min_child_samples": 40, "huber_delta": 0.12}, "LGBM_logrpm_huber_rec90_47l"),
    ("CatBoost", "log_rpm", "l2", True, 90.0, {"iterations": 700, "depth": 6, "learning_rate": 0.04, "l2_leaf_reg": 6.0}, "CB_logrpm_rmse_rec90_d6"),
    ("CatBoost", "log_rpm", "l2", True, 120.0, {"iterations": 800, "depth": 7, "learning_rate": 0.035, "l2_leaf_reg": 8.0}, "CB_logrpm_rmse_rec120_d7"),
    ("CatBoost", "log_rpm", "huber", True, 90.0, {"iterations": 800, "depth": 6, "learning_rate": 0.04, "l2_leaf_reg": 6.0, "huber_delta": 0.15}, "CB_logrpm_huber_rec90_d6"),
]

FULL_BLEND_CANDIDATES = [
    ("Blend_CB50_LGBM50", 0.50, 0.50, 0.00),
    ("Blend_CB40_LGBM40_Ridge20", 0.40, 0.40, 0.20),
    ("Blend_CB60_LGBM40", 0.60, 0.40, 0.00),
    ("Blend_LGBM60_Ridge40", 0.00, 0.60, 0.40),
]


def get_process_rss_mb() -> float:
    """Return current Windows process RSS in MiB using kernel32/psapi."""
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
        fn = getattr(ctypes.windll.kernel32, "K32GetProcessMemoryInfo", None)
        if fn is None:
            fn = ctypes.windll.psapi.GetProcessMemoryInfo
        if fn(handle, ctypes.byref(counters), counters.cb):
            return round(counters.WorkingSetSize / (1024.0**2), 2)
    except Exception:
        pass
    return float("nan")


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    distance: np.ndarray,
) -> dict[str, float]:
    """Compute overall and clean-core regression metrics in USD."""
    yt = y_true.astype(np.float64)
    yp = np.maximum(y_pred.astype(np.float64), 1.0)
    rpm = yt / np.maximum(distance.astype(np.float64), 1.0)
    core = (rpm >= 1.0) & (rpm <= 4.0)

    out = {
        "mae": round(float(mean_absolute_error(yt, yp)), 3),
        "rmse": round(float(root_mean_squared_error(yt, yp)), 3),
        "r2": round(float(r2_score(yt, yp)), 5),
        "wape_pct": round(float(np.sum(np.abs(yt - yp)) / np.sum(yt) * 100.0), 3),
    }
    if core.any():
        out["core_mae"] = round(float(mean_absolute_error(yt[core], yp[core])), 3)
        out["core_rmse"] = round(float(root_mean_squared_error(yt[core], yp[core])), 3)
        out["core_r2"] = round(float(r2_score(yt[core], yp[core])), 5)
    else:
        out["core_mae"] = out["core_rmse"] = out["core_r2"] = float("nan")
    return out


def _transform_target(y_rate: np.ndarray, dist: np.ndarray, target_mode: str) -> np.ndarray:
    if target_mode == "direct":
        return y_rate.astype(np.float32)
    if target_mode == "rpm":
        return (y_rate.astype(np.float64) / np.maximum(dist.astype(np.float64), 1.0)).astype(np.float32)
    if target_mode == "log1p":
        return np.log1p(y_rate.astype(np.float64)).astype(np.float32)
    if target_mode == "log_rpm":
        return np.log(np.maximum(y_rate.astype(np.float64) / np.maximum(dist.astype(np.float64), 1.0), 1e-4)).astype(np.float32)
    raise ValueError(f"Unknown target_mode: {target_mode}")


def _invert_target(
    raw_pred: np.ndarray,
    dist: np.ndarray,
    target_mode: str,
    smearing: float = 1.0,
) -> np.ndarray:
    if target_mode == "direct":
        return np.maximum(raw_pred.astype(np.float64), 1.0)
    if target_mode == "rpm":
        return np.maximum(raw_pred.astype(np.float64) * dist.astype(np.float64), 1.0)
    if target_mode == "log1p":
        return np.maximum(np.expm1(raw_pred.astype(np.float64)) * smearing, 1.0)
    if target_mode == "log_rpm":
        return np.maximum(np.exp(raw_pred.astype(np.float64)) * smearing * dist.astype(np.float64), 1.0)
    raise ValueError(f"Unknown target_mode: {target_mode}")


def _compute_recency_weights(dates: pd.Series, half_life_days: float | None) -> np.ndarray | None:
    if half_life_days is None:
        return None
    days_ago = (dates.max() - dates).dt.days.to_numpy(dtype=np.float64)
    return np.exp(-days_ago / float(half_life_days))


def fit_and_predict(
    model_family: str,
    X_tr: pd.DataFrame,
    y_tr_rate: np.ndarray,
    dist_tr: np.ndarray,
    X_va: pd.DataFrame,
    dist_va: np.ndarray,
    num_cols: list[str],
    cat_cols: list[str],
    target_mode: str = "log_rpm",
    loss_mode: str = "huber",
    use_smearing: bool = True,
    sample_weight: np.ndarray | None = None,
    model_params: dict[str, Any] | None = None,
    return_importances: bool = False,
    random_state: int = 42,
) -> tuple[np.ndarray, float, pd.DataFrame | None]:
    """Fit one CPU-bounded model sequentially, predict on X_va, and release memory."""
    t0 = time.perf_counter()
    params = dict(model_params or {})
    y_tr_t = _transform_target(y_tr_rate, dist_tr, target_mode)
    imp_df: pd.DataFrame | None = None

    if model_family == "Ridge":
        scaler = StandardScaler()
        X_tr_num = sparse.csr_matrix(scaler.fit_transform(X_tr[num_cols].fillna(0.0).to_numpy(dtype=np.float32)))
        X_va_num = sparse.csr_matrix(scaler.transform(X_va[num_cols].fillna(0.0).to_numpy(dtype=np.float32)))
        ohe = OneHotEncoder(handle_unknown="ignore", dtype=np.float32)
        X_tr_cat = ohe.fit_transform(X_tr[cat_cols].astype(str))
        X_va_cat = ohe.transform(X_va[cat_cols].astype(str))
        X_tr_sp = sparse.hstack([X_tr_num, X_tr_cat], format="csr")
        X_va_sp = sparse.hstack([X_va_num, X_va_cat], format="csr")

        alpha = float(params.get("alpha", 10.0))
        model = Ridge(alpha=alpha)
        model.fit(X_tr_sp, y_tr_t, sample_weight=sample_weight)
        raw_tr_pred = model.predict(X_tr_sp)
        raw_va_pred = model.predict(X_va_sp)

        if return_importances:
            feat_names = list(num_cols) + list(ohe.get_feature_names_out(cat_cols))
            imp_df = (
                pd.DataFrame({"feature": feat_names, "importance": np.abs(model.coef_)})
                .sort_values("importance", ascending=False)
                .reset_index(drop=True)
            )
        release_memory(X_tr_num, X_va_num, X_tr_cat, X_va_cat, X_tr_sp, X_va_sp, model, scaler, ohe)

    elif model_family == "LightGBM":
        obj_map = {"l2": "regression", "huber": "huber", "l1": "regression_l1"}
        objective = obj_map[loss_mode]
        X_tr_lgb = X_tr.copy()
        X_va_lgb = X_va.copy()
        for c in cat_cols:
            cats = pd.Index(X_tr_lgb[c].astype(str).unique()).union(pd.Index(["__UNK__"]))
            X_tr_lgb[c] = pd.Categorical(X_tr_lgb[c].astype(str), categories=cats)
            va_vals = X_va_lgb[c].astype(str).where(X_va_lgb[c].astype(str).isin(cats), "__UNK__")
            X_va_lgb[c] = pd.Categorical(va_vals, categories=cats)

        default_alpha = 0.12 if target_mode in ("log1p", "log_rpm") else (0.20 if target_mode == "rpm" else 250.0)
        lgb_params: dict[str, Any] = {
            "objective": objective,
            "n_estimators": int(params.get("n_estimators", 550)),
            "learning_rate": float(params.get("learning_rate", 0.04)),
            "num_leaves": int(params.get("num_leaves", 31)),
            "min_child_samples": int(params.get("min_child_samples", 35)),
            "subsample": float(params.get("subsample", 0.8)),
            "subsample_freq": 1,
            "colsample_bytree": float(params.get("colsample_bytree", 0.8)),
            "reg_alpha": float(params.get("reg_alpha", 0.0)),
            "reg_lambda": float(params.get("reg_lambda", 1.0)),
            "max_bin": 255,
            "n_jobs": 4,
            "random_state": random_state,
            "verbosity": -1,
            "force_col_wise": True,
        }
        if objective == "huber":
            lgb_params["alpha"] = float(params.get("huber_delta", default_alpha))

        model = lgb.LGBMRegressor(**lgb_params)
        model.fit(X_tr_lgb, y_tr_t, sample_weight=sample_weight, categorical_feature=cat_cols)
        raw_tr_pred = model.predict(X_tr_lgb)
        raw_va_pred = model.predict(X_va_lgb)

        if return_importances:
            imp_vals = model.booster_.feature_importance(importance_type="gain")
            imp_df = (
                pd.DataFrame({"feature": X_tr_lgb.columns, "importance": imp_vals})
                .sort_values("importance", ascending=False)
                .reset_index(drop=True)
            )
        release_memory(X_tr_lgb, X_va_lgb, model)

    elif model_family == "CatBoost":
        default_delta = 0.15 if target_mode in ("log1p", "log_rpm") else (0.20 if target_mode == "rpm" else 250.0)
        h_delta = float(params.get("huber_delta", default_delta))
        loss_map = {
            "l2": "RMSE",
            "huber": f"Huber:delta={h_delta}",
            "l1": "MAE",
        }
        X_tr_cb = X_tr.copy()
        X_va_cb = X_va.copy()
        for c in cat_cols:
            X_tr_cb[c] = X_tr_cb[c].astype(str)
            X_va_cb[c] = X_va_cb[c].astype(str)

        # Center target around training median so CatBoost Huber avoids 0-init Hessian collapse
        med_offset = float(np.median(y_tr_t)) if loss_mode in ("huber", "l1") else 0.0
        model = CatBoostRegressor(
            iterations=int(params.get("iterations", 600)),
            depth=int(params.get("depth", 6)),
            learning_rate=float(params.get("learning_rate", 0.05)),
            l2_leaf_reg=float(params.get("l2_leaf_reg", 5.0)),
            loss_function=loss_map[loss_mode],
            thread_count=4,
            used_ram_limit="2.5gb",
            allow_writing_files=False,
            random_seed=random_state,
            verbose=0,
        )
        model.fit(X_tr_cb, y_tr_t - med_offset, sample_weight=sample_weight, cat_features=cat_cols)
        raw_tr_pred = model.predict(X_tr_cb) + med_offset
        raw_va_pred = model.predict(X_va_cb) + med_offset

        if return_importances:
            imp_vals = model.get_feature_importance()
            imp_df = (
                pd.DataFrame({"feature": X_tr_cb.columns, "importance": imp_vals})
                .sort_values("importance", ascending=False)
                .reset_index(drop=True)
            )
        release_memory(X_tr_cb, X_va_cb, model)

    else:
        raise ValueError(f"Unsupported model_family: {model_family}")

    smearing = 1.0
    if target_mode in ("log1p", "log_rpm") and use_smearing:
        tr_resid = y_tr_t.astype(np.float64) - raw_tr_pred.astype(np.float64)
        exp_resid = np.exp(np.clip(tr_resid, -2.5, 2.5))
        if sample_weight is None:
            smearing = float(np.mean(exp_resid))
        else:
            smearing = float(np.average(exp_resid, weights=sample_weight))

    y_va_pred = _invert_target(raw_va_pred, dist_va, target_mode, smearing=smearing)
    elapsed = round(time.perf_counter() - t0, 2)
    return y_va_pred, elapsed, imp_df


def prepare_expanding_fold_cache(
    df_tr: pd.DataFrame,
    config: FeatureConfig,
) -> list[dict[str, Any]]:
    """Build fold feature matrices once per FeatureConfig to avoid duplicate work."""
    fold_data: list[dict[str, Any]] = []
    for fold_name, val_start, val_end in EXPANDING_FOLDS:
        tr_mask = df_tr["date_dt"] < pd.Timestamp(val_start)
        va_mask = (df_tr["date_dt"] >= pd.Timestamp(val_start)) & (df_tr["date_dt"] < pd.Timestamp(val_end))

        sub_tr = df_tr.loc[tr_mask].reset_index(drop=True)
        sub_va = df_tr.loc[va_mask].reset_index(drop=True)
        y_tr = sub_tr["posted_rate"].to_numpy(dtype=np.float32)
        y_va = sub_va["posted_rate"].to_numpy(dtype=np.float32)
        d_tr = sub_tr["distance"].to_numpy(dtype=np.float32)
        d_va = sub_va["distance"].to_numpy(dtype=np.float32)

        pipe = FreightFeaturePipeline(config)
        X_tr = pipe.fit_transform(sub_tr, y_tr)
        X_va = pipe.transform(sub_va)

        fold_data.append(
            {
                "fold": fold_name,
                "X_tr": X_tr,
                "X_va": X_va,
                "y_tr": y_tr,
                "y_va": y_va,
                "d_tr": d_tr,
                "d_va": d_va,
                "tr_dates": sub_tr["date_dt"].copy(),
                "va_meta": sub_va[["date_dt", "weight", "market_index"]].copy(),
                "num_cols": list(pipe.numeric_columns_),
                "cat_cols": list(pipe.categorical_columns_),
            }
        )
        release_memory(sub_tr, sub_va, pipe)
    return fold_data


def evaluate_experiment_on_folds(
    fold_cache: list[dict[str, Any]],
    experiment: str,
    model_family: str,
    config_tag: str,
    target_mode: str,
    loss_mode: str,
    use_smearing: bool = True,
    recency_half_life: float | None = None,
    model_params: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], list[np.ndarray]]:
    """Run one model specification across all 3 expanding-window folds."""
    rows: list[dict[str, Any]] = []
    fold_preds: list[np.ndarray] = []

    for fd in fold_cache:
        sw = _compute_recency_weights(fd["tr_dates"], recency_half_life)
        preds, secs, _ = fit_and_predict(
            model_family=model_family,
            X_tr=fd["X_tr"],
            y_tr_rate=fd["y_tr"],
            dist_tr=fd["d_tr"],
            X_va=fd["X_va"],
            dist_va=fd["d_va"],
            num_cols=fd["num_cols"],
            cat_cols=fd["cat_cols"],
            target_mode=target_mode,
            loss_mode=loss_mode,
            use_smearing=use_smearing,
            sample_weight=sw,
            model_params=model_params,
        )
        m = compute_metrics(fd["y_va"], preds, fd["d_va"])
        rss = get_process_rss_mb()
        row = {
            "experiment": experiment,
            "config_tag": config_tag,
            "fold": fd["fold"],
            "model": model_family,
            "target_mode": target_mode,
            "loss_mode": loss_mode,
            "use_smearing": use_smearing,
            "recency_half_life": recency_half_life if recency_half_life is not None else 0.0,
            "n_features": int(fd["X_tr"].shape[1]),
            "runtime_sec": secs,
            "rss_mb": rss,
            **m,
        }
        rows.append(row)
        fold_preds.append(preds)
        print(
            f"[{experiment}] {fd['fold']} | {config_tag:28s} | {model_family:8s} "
            f"| MAE={m['mae']:6.2f} RMSE={m['rmse']:7.2f} R2={m['r2']:.4f} "
            f"(Core MAE={m['core_mae']:5.2f} R2={m['core_r2']:.4f}) | {secs:.1f}s RSS={rss}MB"
        )
    return rows, fold_preds


def run_spatial_pruning_study(df_tr: pd.DataFrame) -> list[dict[str, Any]]:
    """Compare spatial_mode='none' vs 'compact' vs 'all' across all 3 folds + unseen cities."""
    rows: list[dict[str, Any]] = []
    for sp_mode in ("none", "compact", "all"):
        cfg = FeatureConfig(
            schema="full",
            spatial_mode=sp_mode,  # type: ignore[arg-type]
            date_mode="cyclical",
            include_holiday_features=True,
        )
        cache = prepare_expanding_fold_cache(df_tr, cfg)
        for model_name in ("Ridge", "LightGBM", "CatBoost"):
            t_mode = "log_rpm" if model_name in ("LightGBM", "CatBoost") else "log1p"
            l_mode = "huber" if model_name in ("LightGBM", "CatBoost") else "l2"
            sp_params = (
                {"iterations": 350, "learning_rate": 0.06}
                if model_name == "CatBoost"
                else ({"n_estimators": 350, "learning_rate": 0.05} if model_name == "LightGBM" else {"alpha": 10.0})
            )
            r, _ = evaluate_experiment_on_folds(
                cache,
                experiment="spatial_pruning_3fold",
                model_family=model_name,
                config_tag=f"spatial_{sp_mode}",
                target_mode=t_mode,
                loss_mode=l_mode,
                use_smearing=True,
                recency_half_life=90.0,
                model_params=sp_params,
            )
            rows.extend(r)
        release_memory(cache)

    # Unseen-city holdout audit on Fold 3 (8 held-out cities masked from Jan-Aug)
    tr_mask = df_tr["date_dt"] < pd.Timestamp("2025-09-01")
    va_mask = (df_tr["date_dt"] >= pd.Timestamp("2025-09-01")) & (df_tr["date_dt"] < pd.Timestamp("2025-11-01"))
    sub_tr_all = df_tr.loc[tr_mask]
    holdout_tr_touch = sub_tr_all["pickup"].isin(HOLDOUT_CITIES) | sub_tr_all["delivery"].isin(HOLDOUT_CITIES)
    sub_tr = sub_tr_all.loc[~holdout_tr_touch].reset_index(drop=True)
    sub_va = df_tr.loc[va_mask].reset_index(drop=True)
    unseen_mask = (sub_va["pickup"].isin(HOLDOUT_CITIES) | sub_va["delivery"].isin(HOLDOUT_CITIES)).to_numpy()
    y_tr = sub_tr["posted_rate"].to_numpy(dtype=np.float32)
    y_va = sub_va["posted_rate"].to_numpy(dtype=np.float32)
    d_tr = sub_tr["distance"].to_numpy(dtype=np.float32)
    d_va = sub_va["distance"].to_numpy(dtype=np.float32)
    sw = _compute_recency_weights(sub_tr["date_dt"], 90.0)

    for sp_mode in ("none", "compact", "all"):
        cfg = FeatureConfig(schema="full", spatial_mode=sp_mode, date_mode="cyclical")  # type: ignore[arg-type]
        pipe = FreightFeaturePipeline(cfg)
        X_tr = pipe.fit_transform(sub_tr, y_tr)
        X_va = pipe.transform(sub_va)
        for model_name in ("LightGBM", "CatBoost"):
            sp_p = {"iterations": 350, "learning_rate": 0.06} if model_name == "CatBoost" else {"n_estimators": 350, "learning_rate": 0.05}
            preds, secs, _ = fit_and_predict(
                model_name,
                X_tr,
                y_tr,
                d_tr,
                X_va,
                d_va,
                pipe.numeric_columns_,
                pipe.categorical_columns_,
                target_mode="log_rpm",
                loss_mode="huber",
                use_smearing=True,
                sample_weight=sw,
                model_params=sp_p,
            )
            for sl_name, smask in (("SeenCities", ~unseen_mask), ("UnseenCities_8HeldOut", unseen_mask)):
                m = compute_metrics(y_va[smask], preds[smask], d_va[smask])
                rows.append(
                    {
                        "experiment": "spatial_pruning_unseen_audit",
                        "config_tag": f"spatial_{sp_mode}_{sl_name}",
                        "fold": "Fold3_SepOct",
                        "model": model_name,
                        "target_mode": "log_rpm",
                        "loss_mode": "huber",
                        "use_smearing": True,
                        "recency_half_life": 90.0,
                        "n_features": int(X_tr.shape[1]),
                        "runtime_sec": secs,
                        "rss_mb": get_process_rss_mb(),
                        **m,
                    }
                )
        release_memory(pipe, X_tr, X_va)
    release_memory(sub_tr, sub_va, y_tr, y_va, d_tr, d_va)
    return rows


def run_target_loss_and_model_optimization(
    df_tr: pd.DataFrame,
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    """Optimize target, loss, recency, and models across ALL 3 expanding folds."""
    cfg_compact = FeatureConfig(
        schema="full",
        spatial_mode="compact",
        date_mode="cyclical",
        include_holiday_features=True,
    )
    cache = prepare_expanding_fold_cache(df_tr, cfg_compact)
    rows: list[dict[str, Any]] = []

    # 1. Target x Loss matrix across all 3 folds (no recency yet for pure comparison)
    specs = [
        ("Ridge", "direct", "l2", False, {"alpha": 10.0}, "Ridge_direct_l2"),
        ("Ridge", "rpm", "l2", False, {"alpha": 10.0}, "Ridge_rpm_l2"),
        ("Ridge", "log1p", "l2", True, {"alpha": 10.0}, "Ridge_log1p_l2_smear"),
        ("Ridge", "log_rpm", "l2", True, {"alpha": 10.0}, "Ridge_logrpm_l2_smear"),
        ("LightGBM", "rpm", "l2", False, {}, "LGBM_rpm_l2"),
        ("LightGBM", "rpm", "huber", False, {"huber_delta": 0.20}, "LGBM_rpm_huber"),
        ("LightGBM", "rpm", "l1", False, {}, "LGBM_rpm_mae"),
        ("LightGBM", "log1p", "l2", True, {}, "LGBM_log1p_l2_smear"),
        ("LightGBM", "log1p", "huber", True, {"huber_delta": 0.12}, "LGBM_log1p_huber_smear"),
        ("LightGBM", "log1p", "huber", False, {"huber_delta": 0.12}, "LGBM_log1p_huber_nosmear"),
        ("LightGBM", "log1p", "l1", True, {}, "LGBM_log1p_mae_smear"),
        ("LightGBM", "log_rpm", "huber", True, {"huber_delta": 0.12}, "LGBM_logrpm_huber_smear"),
        ("CatBoost", "rpm", "l2", False, {"iterations": 350, "learning_rate": 0.06}, "CB_rpm_rmse"),
        ("CatBoost", "rpm", "l1", False, {"iterations": 350, "learning_rate": 0.06}, "CB_rpm_mae"),
        ("CatBoost", "log1p", "l2", True, {"iterations": 350, "learning_rate": 0.06}, "CB_log1p_rmse_smear"),
        ("CatBoost", "log1p", "l1", True, {"iterations": 350, "learning_rate": 0.06}, "CB_log1p_mae_smear"),
        ("CatBoost", "log_rpm", "l2", True, {"iterations": 350, "learning_rate": 0.06}, "CB_logrpm_rmse_smear"),
        ("CatBoost", "log_rpm", "huber", True, {"iterations": 350, "learning_rate": 0.06, "huber_delta": 0.15}, "CB_logrpm_huber_smear"),
        ("CatBoost", "log_rpm", "l1", True, {"iterations": 350, "learning_rate": 0.06}, "CB_logrpm_mae_smear"),
    ]
    for model_fam, t_mode, l_mode, smear, m_params, tag in specs:
        r, _ = evaluate_experiment_on_folds(
            cache,
            experiment="target_loss_3fold",
            model_family=model_fam,
            config_tag=tag,
            target_mode=t_mode,
            loss_mode=l_mode,
            use_smearing=smear,
            recency_half_life=None,
            model_params=m_params,
        )
        rows.extend(r)

    # 2. Recency & hyperparameter tuning across all 3 folds
    tuned_preds: dict[str, list[np.ndarray]] = {}
    tuned_specs = TUNED_FULL_SPECS
    for model_fam, t_mode, l_mode, smear, hl, m_params, tag in tuned_specs:
        r, fpreds = evaluate_experiment_on_folds(
            cache,
            experiment="model_tuning_3fold",
            model_family=model_fam,
            config_tag=tag,
            target_mode=t_mode,
            loss_mode=l_mode,
            use_smearing=smear,
            recency_half_life=hl,
            model_params=m_params,
        )
        rows.extend(r)
        tuned_preds[tag] = fpreds

    tuned_df = pd.DataFrame([r for r in rows if r["experiment"] == "model_tuning_3fold"])
    best_by_fam = {}
    for fam in ("Ridge", "LightGBM", "CatBoost"):
        sub = tuned_df[tuned_df["model"] == fam]
        best_tag = sub.groupby("config_tag")[["mae", "rmse"]].mean().sort_values(["mae", "rmse"]).index[0]
        best_by_fam[fam] = best_tag

    # Evaluate ensembles strictly across all 3 chronological folds
    cb_tag = best_by_fam["CatBoost"]
    lgb_tag = best_by_fam["LightGBM"]
    rdg_tag = best_by_fam["Ridge"]

    blend_candidates = FULL_BLEND_CANDIDATES
    for btag, wc, wl, wr in blend_candidates:
        bfpreds: list[np.ndarray] = []
        for idx_f, fd in enumerate(cache):
            yp = wc * tuned_preds[cb_tag][idx_f] + wl * tuned_preds[lgb_tag][idx_f] + wr * tuned_preds[rdg_tag][idx_f]
            bfpreds.append(yp)
            m = compute_metrics(fd["y_va"], yp, fd["d_va"])
            rows.append(
                {
                    "experiment": "ensemble_blend_3fold",
                    "config_tag": btag,
                    "fold": fd["fold"],
                    "model": "Ensemble",
                    "target_mode": "log_space_blend",
                    "loss_mode": "recency_weighted",
                    "use_smearing": True,
                    "recency_half_life": 90.0,
                    "n_features": int(fd["X_tr"].shape[1]),
                    "runtime_sec": 0.0,
                    "rss_mb": get_process_rss_mb(),
                    **m,
                }
            )
        tuned_preds[btag] = bfpreds

    # Granular breakdown across per-month, negative-weight, and market_index buckets
    breakdown_rows: list[dict[str, Any]] = []
    inspect_tags = [cb_tag, lgb_tag, rdg_tag, "Blend_CB50_LGBM50", "Blend_CB40_LGBM40_Ridge20"]
    for tag in inspect_tags:
        for idx_f, fd in enumerate(cache):
            yp = tuned_preds[tag][idx_f]
            yt = fd["y_va"]
            dist = fd["d_va"]
            meta = fd["va_meta"]
            months = meta["date_dt"].dt.to_period("M").astype(str)
            for mo in sorted(months.unique()):
                mask = (months == mo).to_numpy()
                m = compute_metrics(yt[mask], yp[mask], dist[mask])
                breakdown_rows.append({"model_tag": tag, "slice_type": "month", "slice_name": mo, "n": int(mask.sum()), **m})

            neg_mask = (meta["weight"] < 0).to_numpy()
            if neg_mask.any():
                m_neg = compute_metrics(yt[neg_mask], yp[neg_mask], dist[neg_mask])
                breakdown_rows.append({"model_tag": tag, "slice_type": "weight_anomaly", "slice_name": f"{fd['fold']}_neg_weight", "n": int(neg_mask.sum()), **m_neg})

            mkt = meta["market_index"].to_numpy()
            mkt_slices = {
                "mkt_lt_0.95": np.isfinite(mkt) & (mkt < 0.95),
                "mkt_0.95_to_1.15": np.isfinite(mkt) & (mkt >= 0.95) & (mkt < 1.15),
                "mkt_ge_1.15": np.isfinite(mkt) & (mkt >= 1.15),
                "mkt_missing": np.isnan(mkt),
            }
            for mk_name, mk_mask in mkt_slices.items():
                if mk_mask.any():
                    m_mk = compute_metrics(yt[mk_mask], yp[mk_mask], dist[mk_mask])
                    breakdown_rows.append({"model_tag": tag, "slice_type": f"market_index_{fd['fold']}", "slice_name": mk_name, "n": int(mk_mask.sum()), **m_mk})

    spec_lookup = {
        tag: {"model": fam, "target_mode": tm, "loss_mode": lm, "use_smearing": sm, "recency_half_life": hl, "params": mp}
        for fam, tm, lm, sm, hl, mp, tag in tuned_specs
    }
    release_memory(cache)
    return rows, {"best_by_fam": best_by_fam, "spec_lookup": spec_lookup, "blend_candidates": blend_candidates}, breakdown_rows


def run_december_pipeline_optimization(
    df_tr: pd.DataFrame,
    df_dec: pd.DataFrame,
    out_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any], pd.DataFrame]:
    """Optimize separate Common-schema model for December across all 3 expanding folds."""
    rows: list[dict[str, Any]] = []
    date_configs = [
        ("cal_clean", "cyclical", False, False),
        ("cal_clean_geolookup", "cyclical", False, True),
        ("cyclical_holiday", "cyclical", True, False),
        ("harmonics_clean", "harmonics", False, False),
    ]

    dec_specs_full: list[tuple[str, str, str, bool, float | None, dict[str, Any]]] = [
        ("Ridge", "log1p", "l2", True, 90.0, {"alpha": 10.0}),
        ("LightGBM", "log_rpm", "huber", True, None, {"n_estimators": 500, "learning_rate": 0.04, "num_leaves": 31, "min_child_samples": 40, "huber_delta": 0.12}),
        ("LightGBM", "log_rpm", "huber", True, 90.0, {"n_estimators": 500, "learning_rate": 0.04, "num_leaves": 31, "min_child_samples": 40, "huber_delta": 0.12}),
        ("CatBoost", "log_rpm", "l2", True, None, {"iterations": 450, "depth": 6, "learning_rate": 0.05, "l2_leaf_reg": 6.0}),
        ("CatBoost", "log_rpm", "l2", True, 90.0, {"iterations": 450, "depth": 6, "learning_rate": 0.05, "l2_leaf_reg": 6.0}),
        ("CatBoost", "log_rpm", "huber", True, 90.0, {"iterations": 450, "depth": 6, "learning_rate": 0.05, "l2_leaf_reg": 6.0, "huber_delta": 0.15}),
    ]
    dec_specs_compact: list[tuple[str, str, str, bool, float | None, dict[str, Any]]] = [
        ("Ridge", "log1p", "l2", True, 90.0, {"alpha": 10.0}),
        ("LightGBM", "log_rpm", "huber", True, 90.0, {"n_estimators": 500, "learning_rate": 0.04, "num_leaves": 31, "min_child_samples": 40, "huber_delta": 0.12}),
        ("CatBoost", "log_rpm", "huber", True, 90.0, {"iterations": 450, "depth": 6, "learning_rate": 0.05, "l2_leaf_reg": 6.0, "huber_delta": 0.15}),
    ]

    spec_registry: dict[str, dict[str, Any]] = {}
    for tag_prefix, d_mode, inc_hol, use_geo in date_configs:
        cfg = FeatureConfig(
            schema="common",
            date_mode=d_mode,  # type: ignore[arg-type]
            include_holiday_features=inc_hol,
            use_known_city_coords_in_common=use_geo,
            spatial_mode="compact",
        )
        cache = prepare_expanding_fold_cache(df_tr, cfg)
        active_specs = dec_specs_full if tag_prefix == "cal_clean" else dec_specs_compact
        for model_fam, t_mode, l_mode, smear, hl, m_params in active_specs:
            hl_tag = f"rec{int(hl)}" if hl is not None else "norec"
            full_tag = f"{tag_prefix}_{model_fam}_{t_mode}_{l_mode}_{hl_tag}"
            spec_registry[full_tag] = {
                "config": cfg,
                "model": model_fam,
                "target_mode": t_mode,
                "loss_mode": l_mode,
                "use_smearing": smear,
                "recency_half_life": hl,
                "params": m_params,
                "uses_external_coords": use_geo,
            }
            r, _ = evaluate_experiment_on_folds(
                cache,
                experiment="december_common_3fold",
                model_family=model_fam,
                config_tag=full_tag,
                target_mode=t_mode,
                loss_mode=l_mode,
                use_smearing=smear,
                recency_half_life=hl,
                model_params=m_params,
            )
            rows.extend(r)
        release_memory(cache)

    dec_df = pd.DataFrame(rows)
    agg = (
        dec_df.groupby(["config_tag", "model", "target_mode", "loss_mode", "recency_half_life"])[
            ["mae", "rmse", "r2", "core_mae", "core_rmse", "core_r2"]
        ]
        .mean()
        .round(4)
        .reset_index()
        .sort_values(["mae", "rmse"])
    )
    print("\n=== DECEMBER COMMON-SCHEMA 3-FOLD SUMMARY (TOP 12) ===")
    print(agg.head(12).to_string(index=False))

    # Strict common-only candidates (no external coordinate lookup) for final December selection
    strict_tags = [t for t, meta in spec_registry.items() if not meta["uses_external_coords"]]
    best_strict_row = agg[agg["config_tag"].isin(strict_tags)].iloc[0].to_dict()
    best_overall_row = agg.iloc[0].to_dict()

    # Historical Lexington -> Fort Wayne Dry Van reference (Jan-Oct)
    lane_hist = df_tr[
        (df_tr["pickup"] == "Lexington")
        & (df_tr["delivery"] == "Fort Wayne")
        & (df_tr["equipment"] == "Dry Van")
    ].copy()
    lane_hist["norm_360_rate"] = (lane_hist["posted_rate"] / lane_hist["distance"]) * 360.0
    lane_hist_sep_oct = lane_hist[lane_hist["date_dt"] >= pd.Timestamp("2025-09-01")]

    # Generate December curves for top representative candidates fitted on Jan-Oct
    y_all = df_tr["posted_rate"].to_numpy(dtype=np.float32)
    d_all = df_tr["distance"].to_numpy(dtype=np.float32)
    d_dec = df_dec["distance"].to_numpy(dtype=np.float32)

    diag_tags = [
        str(best_strict_row["config_tag"]),
        "cal_clean_CatBoost_log_rpm_l2_rec90",
        "cal_clean_LightGBM_log_rpm_huber_rec90",
        "cal_clean_Ridge_log1p_l2_rec90",
        "harmonics_clean_CatBoost_log_rpm_huber_rec90",
    ]
    diag_tags = list(dict.fromkeys(diag_tags))
    diag_table = df_dec[["pickup", "delivery", "distance", "equipment", "weight", "date"]].copy()

    for tag in diag_tags:
        sp = spec_registry[tag]
        pipe = FreightFeaturePipeline(sp["config"])
        X_tr_c = pipe.fit_transform(df_tr, y_all)
        X_dec_c = pipe.transform(df_dec)
        sw = _compute_recency_weights(df_tr["date_dt"], sp["recency_half_life"])
        pred_dec, _, _ = fit_and_predict(
            sp["model"],
            X_tr_c,
            y_all,
            d_all,
            X_dec_c,
            d_dec,
            pipe.numeric_columns_,
            pipe.categorical_columns_,
            target_mode=sp["target_mode"],
            loss_mode=sp["loss_mode"],
            use_smearing=sp["use_smearing"],
            sample_weight=sw,
            model_params=sp["params"],
        )
        diag_table[tag] = np.round(pred_dec, 2)
        release_memory(pipe, X_tr_c, X_dec_c)

    diag_table.to_csv(out_dir / "december_candidates_diagnostic.csv", index=False)

    fig, ax = plt.subplots(figsize=(11.8, 5.0), dpi=170)
    dt_x = pd.to_datetime(diag_table["date"])
    palette = ["#064A56", "#2B6CB0", "#D99B26", "#C85A32", "#6B46C1"]
    for idx_t, tag in enumerate(diag_tags):
        ax.plot(dt_x, diag_table[tag], marker="o", markersize=2.8, linewidth=2.0, color=palette[idx_t % len(palette)], label=tag)

    med_all = float(lane_hist["norm_360_rate"].median())
    med_late = float(lane_hist_sep_oct["norm_360_rate"].median())
    ax.axhline(med_all, color="#455A60", linestyle="--", linewidth=1.3, label=f"Hist Jan-Oct 360mi Med (${med_all:.2f})")
    ax.axhline(med_late, color="black", linestyle=":", linewidth=1.5, label=f"Hist Sep-Oct 360mi Med (${med_late:.2f})")
    ax.set_title("December 2025 Common-Schema Diagnostics (Lexington -> Fort Wayne, 360 mi, Dry Van)", fontweight="bold")
    ax.set_ylabel("Predicted Rate ($)")
    ax.tick_params(axis="x", rotation=30)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#D9E2E4", linewidth=0.7)
    ax.legend(frameon=False, fontsize=8.0, ncol=2)
    fig.tight_layout()
    fig.savefig(out_dir / "december_pipeline_diagnostic.png", bbox_inches="tight")
    plt.close(fig)
    gc.collect()

    chosen_spec = spec_registry[str(best_strict_row["config_tag"])]
    return rows, {"best_strict_row": best_strict_row, "best_overall_row": best_overall_row, "chosen_spec": chosen_spec}, diag_table


def verify_and_write_submissions(
    base_dir: Path,
    out_dir: Path,
    df_tr: pd.DataFrame,
    df_va: pd.DataFrame,
    df_tpl: pd.DataFrame,
    df_dec: pd.DataFrame,
    full_specs: dict[str, Any],
    full_weights: tuple[float, float, float],
    full_strategy_name: str,
    dec_chosen_spec: dict[str, Any],
    dec_strategy_name: str,
) -> dict[str, Any]:
    """Refit selected models on Jan-Oct 2025, verify all checks, write submissions, and run score.py."""
    y_tr = df_tr["posted_rate"].to_numpy(dtype=np.float32)
    d_tr = df_tr["distance"].to_numpy(dtype=np.float32)
    d_va = df_va["distance"].to_numpy(dtype=np.float32)
    d_dec = df_dec["distance"].to_numpy(dtype=np.float32)

    # --- 1. Full Validation Pipeline (Track A) ---
    cfg_full = FeatureConfig(schema="full", spatial_mode="compact", date_mode="cyclical", include_holiday_features=True)
    pipe_full = FreightFeaturePipeline(cfg_full)
    X_tr_f = pipe_full.fit_transform(df_tr, y_tr)
    X_va_f = pipe_full.transform(df_va)

    assert list(X_tr_f.columns) == list(X_va_f.columns), "Train/val column mismatch in Full schema!"
    assert "quote_signal" not in X_tr_f.columns and "load_id" not in X_tr_f.columns

    w_cb, w_lgb, w_rdg = full_weights
    pred_parts: list[np.ndarray] = []
    part_weights: list[float] = []
    imp_cb_df: pd.DataFrame | None = None
    imp_lgb_df: pd.DataFrame | None = None
    fit_times: dict[str, float] = {}

    for fam, w in (("CatBoost", w_cb), ("LightGBM", w_lgb), ("Ridge", w_rdg)):
        sp = full_specs[fam]
        sw = _compute_recency_weights(df_tr["date_dt"], sp["recency_half_life"])
        preds, secs, imp = fit_and_predict(
            fam,
            X_tr_f,
            y_tr,
            d_tr,
            X_va_f,
            d_va,
            pipe_full.numeric_columns_,
            pipe_full.categorical_columns_,
            target_mode=sp["target_mode"],
            loss_mode=sp["loss_mode"],
            use_smearing=sp["use_smearing"],
            sample_weight=sw,
            model_params=sp["params"],
            return_importances=(fam in ("CatBoost", "LightGBM")),
        )
        fit_times[fam] = secs
        if fam == "CatBoost":
            imp_cb_df = imp
        elif fam == "LightGBM":
            imp_lgb_df = imp
        if w > 0.0:
            pred_parts.append(preds)
            part_weights.append(w)

    final_va_preds = np.zeros(len(df_va), dtype=np.float64)
    for p, w in zip(pred_parts, part_weights):
        final_va_preds += w * p

    if imp_cb_df is not None:
        imp_cb_df.to_csv(out_dir / "feature_importance_full_catboost.csv", index=False)
    if imp_lgb_df is not None:
        imp_lgb_df.to_csv(out_dir / "feature_importance_full_lightgbm.csv", index=False)
    release_memory(pipe_full, X_tr_f, X_va_f)

    # --- 2. Common December Pipeline (Track B) ---
    pipe_dec = FreightFeaturePipeline(dec_chosen_spec["config"])
    X_tr_c = pipe_dec.fit_transform(df_tr, y_tr)
    X_dec_c = pipe_dec.transform(df_dec)
    assert list(X_tr_c.columns) == list(X_dec_c.columns), "Train/December column mismatch in Common schema!"
    assert "quote_signal" not in X_tr_c.columns and "market_index" not in X_tr_c.columns

    sw_dec = _compute_recency_weights(df_tr["date_dt"], dec_chosen_spec["recency_half_life"])
    final_dec_preds, dec_secs, imp_dec_df = fit_and_predict(
        dec_chosen_spec["model"],
        X_tr_c,
        y_tr,
        d_tr,
        X_dec_c,
        d_dec,
        pipe_dec.numeric_columns_,
        pipe_dec.categorical_columns_,
        target_mode=dec_chosen_spec["target_mode"],
        loss_mode=dec_chosen_spec["loss_mode"],
        use_smearing=dec_chosen_spec["use_smearing"],
        sample_weight=sw_dec,
        model_params=dec_chosen_spec["params"],
        return_importances=True,
    )
    if imp_dec_df is not None:
        imp_dec_df.to_csv(out_dir / "feature_importance_december.csv", index=False)
    release_memory(pipe_dec, X_tr_c, X_dec_c)

    # Plot feature importances
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.6), dpi=170)
    top_full = imp_lgb_df if (w_lgb >= w_cb and imp_lgb_df is not None) else imp_cb_df
    full_title = "Full-Validation LightGBM" if (w_lgb >= w_cb) else "Full-Validation CatBoost"
    if top_full is not None:
        t15 = top_full.head(15).iloc[::-1]
        axes[0].barh(t15["feature"], t15["importance"], color="#064A56")
        axes[0].set_title(f"Top 15 Features: {full_title}", fontweight="bold")
        axes[0].set_xlabel("Importance")
        axes[0].spines["top"].set_visible(False)
        axes[0].spines["right"].set_visible(False)
    if imp_dec_df is not None:
        d15 = imp_dec_df.head(15).iloc[::-1]
        axes[1].barh(d15["feature"], d15["importance"], color="#C85A32")
        axes[1].set_title(f"Top 15 Features: December {dec_chosen_spec['model']}", fontweight="bold")
        axes[1].set_xlabel("Importance")
        axes[1].spines["top"].set_visible(False)
        axes[1].spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_dir / "feature_importance.png", bbox_inches="tight")
    plt.close(fig)
    gc.collect()

    # --- 3. Pre-Submission Verification Gates ---
    assert len(final_va_preds) == len(df_va) == len(df_tpl) == 12_000
    assert (df_va["load_id"].astype(str).values == df_tpl["load_id"].astype(str).values).all(), "load_id alignment mismatch!"
    assert not df_tpl["load_id"].isna().any() and not df_tpl["load_id"].duplicated().any(), "Duplicate or missing load_id!"
    assert np.isfinite(final_va_preds).all() and (final_va_preds > 0).all(), "Non-finite or non-positive validation predictions!"

    expected_dec_dates = pd.date_range("2025-12-01", "2025-12-31", freq="D")
    dec_dates_parsed = pd.to_datetime(df_dec["date"])
    assert len(final_dec_preds) == len(df_dec) == 31
    assert set(dec_dates_parsed) == set(expected_dec_dates), "December dates mismatch!"
    assert np.isfinite(final_dec_preds).all() and (final_dec_preds > 0).all(), "Non-finite or non-positive December predictions!"

    # Write NEW output files without overwriting original templates/datasets
    pred_dir = base_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    sub_val = df_tpl[["load_id"]].copy()
    sub_val["predicted_rate"] = np.round(final_va_preds, 2)
    val_out_path = pred_dir / "validation_predictions.csv"
    sub_val.to_csv(val_out_path, index=False)

    sub_dec = df_dec[["pickup", "delivery", "distance", "equipment", "weight", "date"]].copy()
    sub_dec["predicted_rate"] = np.round(final_dec_preds, 2)
    dec_out_path = pred_dir / "december_chart_inputs.csv"
    sub_dec.to_csv(dec_out_path, index=False)

    # --- 4. Run Assessment-Provided score.py ---
    scorer_out = base_dir / "reports"
    scorer_out.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(base_dir / "score.py"),
        "--predictions",
        str(val_out_path),
        "--december-predictions",
        str(dec_out_path),
        "--output-dir",
        str(scorer_out),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    print("\n=== SCORE.PY VALIDATION OUTPUT ===")
    print(proc.stdout.strip())

    return {
        "full_strategy": full_strategy_name,
        "december_strategy": dec_strategy_name,
        "val_out_path": "predictions/validation_predictions.csv",
        "dec_out_path": "predictions/december_chart_inputs.csv",
        "scorer_chart": "reports/candidate_december.png",
        "val_pred_min": round(float(sub_val["predicted_rate"].min()), 2),
        "val_pred_median": round(float(sub_val["predicted_rate"].median()), 2),
        "val_pred_mean": round(float(sub_val["predicted_rate"].mean()), 2),
        "val_pred_max": round(float(sub_val["predicted_rate"].max()), 2),
        "dec_pred_min": round(float(sub_dec["predicted_rate"].min()), 2),
        "dec_pred_median": round(float(sub_dec["predicted_rate"].median()), 2),
        "dec_pred_mean": round(float(sub_dec["predicted_rate"].mean()), 2),
        "dec_pred_max": round(float(sub_dec["predicted_rate"].max()), 2),
        "cb_fit_sec": fit_times.get("CatBoost", 0.0),
        "lgbm_fit_sec": fit_times.get("LightGBM", 0.0),
        "ridge_fit_sec": fit_times.get("Ridge", 0.0),
        "dec_fit_sec": dec_secs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 3 optimization and submission generation.")
    parser.add_argument("--base-dir", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument(
        "--from-step3",
        action="store_true",
        help="Resume from completed Step 1 & Step 2 CSVs in output-dir.",
    )
    args = parser.parse_args()

    base_dir = args.base_dir.resolve()
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    train_path = resolve_dataset_path(base_dir, ["train-test.csv", "data/train_test.csv"], "train")
    val_path = resolve_dataset_path(base_dir, ["validation.csv", "data/validation.csv"], "validation")
    tpl_path = resolve_dataset_path(
        base_dir, ["validation-predictions-template.csv", "data/validation_predictions_template.csv"], "template"
    )
    dec_path = resolve_dataset_path(
        base_dir, ["december-chart-inputs.csv", "data/december_chart_inputs.csv"], "december"
    )

    df_tr = load_freight_dataframe(train_path, is_train=True)
    df_va = load_freight_dataframe(val_path, is_train=False)
    df_tpl = pd.read_csv(tpl_path)
    df_dec = load_freight_dataframe(dec_path, is_train=False)

    if args.from_step3:
        opt_summary_path = out_dir / "optimization_3fold_summary.csv"
        if not opt_summary_path.is_file():
            raise FileNotFoundError(f"--from-step3 requested but missing {opt_summary_path}")
        opt_summary = pd.read_csv(opt_summary_path)
        tuned_df = opt_summary[opt_summary["experiment"] == "model_tuning_3fold"]
        best_by_fam = {
            fam: tuned_df[tuned_df["model"] == fam].sort_values(["mae", "rmse"]).iloc[0]["config_tag"]
            for fam in ("Ridge", "LightGBM", "CatBoost")
        }
        spec_lookup = {
            tag: {"model": fam, "target_mode": tm, "loss_mode": lm, "use_smearing": sm, "recency_half_life": hl, "params": mp}
            for fam, tm, lm, sm, hl, mp, tag in TUNED_FULL_SPECS
        }
        meta_info = {
            "best_by_fam": best_by_fam,
            "spec_lookup": spec_lookup,
            "blend_candidates": FULL_BLEND_CANDIDATES,
        }
        print("=== RESUMING FROM STEP 3 USING SAVED STEP 1 & STEP 2 RESULTS ===")
    else:
        print("=== STEP 1: SPATIAL FEATURE PRUNING STUDY (ALL 3 FOLDS + UNSEEN AUDIT) ===")
        spatial_rows = run_spatial_pruning_study(df_tr)
        pd.DataFrame(spatial_rows).to_csv(out_dir / "spatial_pruning_results.csv", index=False)

        print("\n=== STEP 2: TARGET, LOSS, RECENCY & MODEL OPTIMIZATION (ALL 3 FOLDS) ===")
        opt_rows, meta_info, breakdown_rows = run_target_loss_and_model_optimization(df_tr)
        opt_df = pd.DataFrame(opt_rows)
        opt_df.to_csv(out_dir / "optimization_fold_results.csv", index=False)
        pd.DataFrame(breakdown_rows).to_csv(out_dir / "granular_slice_breakdown.csv", index=False)

        opt_summary = (
            opt_df.groupby(["experiment", "config_tag", "model", "target_mode", "loss_mode", "use_smearing", "recency_half_life"])[
                ["mae", "rmse", "r2", "core_mae", "core_rmse", "core_r2", "runtime_sec"]
            ]
            .mean()
            .round(4)
            .reset_index()
            .sort_values(["experiment", "mae", "rmse"])
        )
        opt_summary.to_csv(out_dir / "optimization_3fold_summary.csv", index=False)
        print("\n=== 3-FOLD OPTIMIZATION SUMMARY ===")
        print(opt_summary.to_string(index=False))

    # Select winning Full-schema strategy strictly by 3-fold CV MAE + RMSE
    cand_df = opt_summary[opt_summary["experiment"].isin(["model_tuning_3fold", "ensemble_blend_3fold"])]
    best_by_fam = meta_info["best_by_fam"]
    spec_lookup = meta_info["spec_lookup"]
    full_specs = {fam: spec_lookup[tag] for fam, tag in best_by_fam.items()}

    blend_rows = cand_df[cand_df["model"] == "Ensemble"].sort_values(["mae", "rmse"])
    single_rows = cand_df[cand_df["model"] != "Ensemble"].sort_values(["mae", "rmse"])
    best_blend = blend_rows.iloc[0]
    best_single = single_rows.iloc[0]

    blend_weight_map = {tag: (wc, wl, wr) for tag, wc, wl, wr in meta_info["blend_candidates"]}
    # Choose blend if it achieves <= single RMSE and competitive MAE (or improves overall balance)
    if best_blend["rmse"] <= best_single["rmse"] and best_blend["mae"] <= best_single["mae"] + 1.0:
        chosen_weights = blend_weight_map[str(best_blend["config_tag"])]
        chosen_desc = str(best_blend["config_tag"])
    else:
        fam = str(best_single["model"])
        chosen_weights = (
            1.0 if fam == "CatBoost" else 0.0,
            1.0 if fam == "LightGBM" else 0.0,
            1.0 if fam == "Ridge" else 0.0,
        )
        chosen_desc = str(best_single["config_tag"])
    print(f"\nSelected Full-Schema Final Strategy: {chosen_desc} (CB={chosen_weights[0]}, LGBM={chosen_weights[1]}, Ridge={chosen_weights[2]})")

    print("\n=== STEP 3: DECEMBER COMMON-FEATURE PIPELINE OPTIMIZATION ===")
    dec_rows, dec_info, _ = run_december_pipeline_optimization(df_tr, df_dec, out_dir)
    pd.DataFrame(dec_rows).to_csv(out_dir / "december_3fold_results.csv", index=False)
    dec_best_tag = str(dec_info["best_strict_row"]["config_tag"])
    print(f"Selected Strict Common-Schema December Strategy: {dec_best_tag}")

    print("\n=== STEP 4: FINAL TRAINING, VERIFICATION & SCORE.PY EXECUTION ===")
    sub_summary = verify_and_write_submissions(
        base_dir=base_dir,
        out_dir=out_dir,
        df_tr=df_tr,
        df_va=df_va,
        df_tpl=df_tpl,
        df_dec=df_dec,
        full_specs=full_specs,
        full_weights=chosen_weights,
        full_strategy_name=chosen_desc,
        dec_chosen_spec=dec_info["chosen_spec"],
        dec_strategy_name=dec_best_tag,
    )
    pd.DataFrame([sub_summary]).to_csv(out_dir / "submission_summary.csv", index=False)
    print("Submission summary:", sub_summary)


if __name__ == "__main__":
    main()
