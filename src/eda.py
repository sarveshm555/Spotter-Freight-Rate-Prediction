"""Comprehensive, memory-efficient Exploratory Data Analysis (EDA) for the
Freight Rate Prediction Challenge.

Designed for CPU execution on an 8 GB RAM Windows environment using only
Python standard library, NumPy, Pandas, and Matplotlib.

Outputs written under `eda_outputs/` (or `--output-dir`):
- `data_quality_summary.csv`
- `feature_analysis.csv`
- `chronological_summary.csv`
- `visualizations/*.png`
"""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Palette aligned with Spotter's score.py styling
PRIMARY_TEAL = "#064A56"
ACCENT_CORAL = "#C85A32"
ACCENT_GOLD = "#D99B26"
ACCENT_SLATE = "#455A60"
ACCENT_BLUE = "#2B6CB0"
GRID_GRAY = "#D9E2E4"

UNSEEN_VAL_CITIES_EXPECTED = {
    "Allentown",
    "Charlotte",
    "Chicago",
    "Jackson",
    "Knoxville",
    "Laredo",
    "Norfolk",
    "San Diego",
}


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def resolve_input_path(base_dir: Path, candidates: list[str], label: str) -> Path:
    """Resolve the first existing file path from candidate relative names."""
    for rel in candidates:
        candidate = base_dir / rel
        if candidate.is_file():
            return candidate
    tried = ", ".join(str(base_dir / rel) for rel in candidates)
    raise FileNotFoundError(f"Could not find {label} dataset. Checked: {tried}")


def resolve_all_datasets(base_dir: Path) -> dict[str, Path]:
    """Locate all four assessment CSV files without assuming folder/separator layout."""
    specs = {
        "train": ["train-test.csv", "data/train_test.csv", "train_test.csv", "data/train-test.csv"],
        "validation": ["validation.csv", "data/validation.csv"],
        "template": [
            "validation-predictions-template.csv",
            "data/validation_predictions_template.csv",
            "validation_predictions_template.csv",
            "data/validation-predictions-template.csv",
        ],
        "december": [
            "december-chart-inputs.csv",
            "data/december_chart_inputs.csv",
            "december_chart_inputs.csv",
            "data/december-chart-inputs.csv",
        ],
    }
    return {key: resolve_input_path(base_dir, cands, key) for key, cands in specs.items()}


def optimize_dataframe_memory(df: pd.DataFrame, parse_dates: bool = True) -> tuple[pd.DataFrame, float, float]:
    """Downcast floats and convert low-cardinality string columns to category."""
    raw_mb = float(df.memory_usage(deep=True).sum() / (1024**2))

    for col in df.select_dtypes(include=["float64"]).columns:
        df[col] = df[col].astype(np.float32)

    for col in df.select_dtypes(include=["int64"]).columns:
        c_min, c_max = df[col].min(), df[col].max()
        if np.iinfo(np.int32).min <= c_min and c_max <= np.iinfo(np.int32).max:
            df[col] = df[col].astype(np.int32)

    for col in ("pickup", "delivery", "equipment"):
        if col in df.columns:
            df[col] = df[col].astype("category")

    if parse_dates and "date" in df.columns:
        df["date_dt"] = pd.to_datetime(df["date"], errors="raise")

    opt_mb = float(df.memory_usage(deep=True).sum() / (1024**2))
    return df, raw_mb, opt_mb


def load_all_datasets(paths: dict[str, Path]) -> tuple[dict[str, pd.DataFrame], list[dict[str, Any]]]:
    """Load all CSV files with memory profiling and explicit error propagation."""
    frames: dict[str, pd.DataFrame] = {}
    meta_rows: list[dict[str, Any]] = []

    for name, path in paths.items():
        df = pd.read_csv(path)
        n_rows, n_cols = df.shape
        raw_dtypes = {col: str(dtype) for col, dtype in df.dtypes.items()}
        df, raw_mb, opt_mb = optimize_dataframe_memory(df, parse_dates=("date" in df.columns))
        frames[name] = df
        meta_rows.append(
            {
                "dataset": name,
                "file_path": str(path.name),
                "rows": n_rows,
                "columns": n_cols,
                "raw_memory_mb": round(raw_mb, 3),
                "optimized_memory_mb": round(opt_mb, 3),
                "memory_reduction_pct": round((1.0 - opt_mb / raw_mb) * 100.0, 2) if raw_mb > 0 else 0.0,
                "column_list": "|".join(col for col in df.columns if col != "date_dt"),
                "raw_dtypes": "|".join(f"{k}:{v}" for k, v in raw_dtypes.items()),
            }
        )
    return frames, meta_rows


def haversine_miles(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    """Compute vectorized great-circle distance in statute miles using float64 math."""
    earth_radius_miles = 3958.7613
    p1 = np.radians(lat1.astype(np.float64))
    p2 = np.radians(lat2.astype(np.float64))
    dp = np.radians(lat2.astype(np.float64) - lat1.astype(np.float64))
    dl = np.radians(lon2.astype(np.float64) - lon1.astype(np.float64))
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * earth_radius_miles * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def ks_statistic_2samp(x: np.ndarray, y: np.ndarray) -> float:
    """Compute exact two-sample Kolmogorov-Smirnov statistic using NumPy only."""
    x_clean = np.sort(x[np.isfinite(x)])
    y_clean = np.sort(y[np.isfinite(y)])
    if len(x_clean) == 0 or len(y_clean) == 0:
        return float("nan")
    combined = np.concatenate([x_clean, y_clean])
    cdf_x = np.searchsorted(x_clean, combined, side="right") / len(x_clean)
    cdf_y = np.searchsorted(y_clean, combined, side="right") / len(y_clean)
    return float(np.max(np.abs(cdf_x - cdf_y)))


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) between train (expected) and val (actual)."""
    exp_clean = expected[np.isfinite(expected)]
    act_clean = actual[np.isfinite(actual)]
    if len(exp_clean) == 0 or len(act_clean) == 0:
        return float("nan")
    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(exp_clean, quantiles))
    if len(edges) < 3:
        return float("nan")
    edges[0] = -np.inf
    edges[-1] = np.inf
    exp_counts, _ = np.histogram(exp_clean, bins=edges)
    act_counts, _ = np.histogram(act_clean, bins=edges)
    eps = 1e-6
    exp_pct = np.maximum(exp_counts / len(exp_clean), eps)
    act_pct = np.maximum(act_counts / len(act_clean), eps)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def build_data_quality_summary(
    frames: dict[str, pd.DataFrame],
    meta_rows: list[dict[str, Any]],
) -> pd.DataFrame:
    """Audit quality, anomalies, duplicates, spatial mismatches, and leakage indicators."""
    tr = frames["train"]
    va = frames["validation"]
    tpl = frames["template"]
    dec = frames["december"]

    records: list[dict[str, Any]] = []

    def add_check(dataset: str, category: str, check_name: str, count: Any, pct: Any, details: str) -> None:
        records.append(
            {
                "dataset": dataset,
                "category": category,
                "check_name": check_name,
                "count_or_value": count,
                "percent": round(float(pct), 4) if pct is not None and np.isfinite(float(pct)) else np.nan,
                "details": details,
            }
        )

    # 1. Dataset scale & memory rows
    for m in meta_rows:
        add_check(
            m["dataset"],
            "shape_and_memory",
            "rows_x_columns",
            f"{m['rows']}x{m['columns']}",
            None,
            f"raw_mem={m['raw_memory_mb']} MB, opt_mem={m['optimized_memory_mb']} MB (-{m['memory_reduction_pct']}%)",
        )

    # 2. Missing values across datasets
    for name, df in frames.items():
        n = len(df)
        for col in df.columns:
            if col == "date_dt":
                continue
            na_cnt = int(df[col].isna().sum())
            if na_cnt > 0 or name in ("train", "validation", "december"):
                add_check(name, "missing_values", f"missing_{col}", na_cnt, 100.0 * na_cnt / n, f"null count in {col}")

    # 3. Weight anomalies (negative, clamped bounds, zero, non-integer)
    for name, df in (("train", tr), ("validation", va), ("december", dec)):
        w = df["weight"]
        n = len(df)
        neg_cnt = int((w < 0).sum())
        zero_cnt = int((w == 0).sum())
        floor_cnt = int((w == 5000).sum())
        ceil_cnt = int((w == 47500).sum())
        neg_ceil_cnt = int((w == -47500).sum())
        add_check(name, "weight_anomalies", "negative_weight", neg_cnt, 100.0 * neg_cnt / n, "range [-47500, -5000]" if neg_cnt else "none")
        add_check(name, "weight_anomalies", "zero_weight", zero_cnt, 100.0 * zero_cnt / n, "exact zero weights")
        add_check(name, "weight_anomalies", "clamped_floor_5000", floor_cnt, 100.0 * floor_cnt / n, "positive weights equal to 5,000 lb")
        add_check(name, "weight_anomalies", "clamped_ceiling_47500", ceil_cnt, 100.0 * ceil_cnt / n, "positive weights clamped at 47,500 lb")
        if neg_ceil_cnt > 0:
            add_check(name, "weight_anomalies", "negative_clamped_minus47500", neg_ceil_cnt, 100.0 * neg_ceil_cnt / n, "negative mirror of 47,500 ceiling")

    # 4. Target & rate-per-mile outliers in train
    rpm_tr = tr["posted_rate"].astype(np.float64) / tr["distance"].astype(np.float64)
    pr_tr = tr["posted_rate"].astype(np.float64)
    q1, q3 = pr_tr.quantile([0.25, 0.75])
    iqr = q3 - q1
    iqr_high_cnt = int((pr_tr > q3 + 1.5 * iqr).sum())
    iqr_low_cnt = int((pr_tr < q1 - 1.5 * iqr).sum())
    low_rpm_cnt = int((rpm_tr < 1.0).sum())
    high_rpm_cnt = int((rpm_tr > 4.0).sum())
    nonpos_rate_cnt = int((pr_tr <= 0).sum())
    add_check("train", "target_outliers", "posted_rate_nonpositive", nonpos_rate_cnt, 100.0 * nonpos_rate_cnt / len(tr), "posted_rate <= 0")
    add_check("train", "target_outliers", "posted_rate_iqr_upper_outliers", iqr_high_cnt, 100.0 * iqr_high_cnt / len(tr), f"posted_rate > {q3 + 1.5 * iqr:.2f} (Q3 + 1.5*IQR)")
    add_check("train", "target_outliers", "posted_rate_iqr_lower_outliers", iqr_low_cnt, 100.0 * iqr_low_cnt / len(tr), f"posted_rate < {q1 - 1.5 * iqr:.2f} (Q1 - 1.5*IQR)")
    add_check("train", "target_outliers", "low_rate_per_mile_lt_1", low_rpm_cnt, 100.0 * low_rpm_cnt / len(tr), f"rpm < 1.00 $/mi; range [{rpm_tr[rpm_tr < 1.0].min():.3f}, {rpm_tr[rpm_tr < 1.0].max():.3f}]")
    add_check("train", "target_outliers", "high_rate_per_mile_gt_4", high_rpm_cnt, 100.0 * high_rpm_cnt / len(tr), f"rpm > 4.00 $/mi; range [{rpm_tr[rpm_tr > 4.0].min():.3f}, {rpm_tr[rpm_tr > 4.0].max():.3f}]")

    # 5. Distance & Haversine coordinate checks
    for name, df in (("train", tr), ("validation", va)):
        hav = haversine_miles(
            df["pickup_lat"].to_numpy(),
            df["pickup_lon"].to_numpy(),
            df["delivery_lat"].to_numpy(),
            df["delivery_lon"].to_numpy(),
        )
        ratio = df["distance"].to_numpy(dtype=np.float64) / np.maximum(hav, 1e-6)
        n = len(df)
        floor_d = int((df["distance"] == 70.0).sum())
        same_city = int((df["pickup"].astype(str) == df["delivery"].astype(str)).sum())
        high_ratio = int((ratio > 1.8).sum())
        add_check(name, "spatial_and_distance", "distance_clamped_floor_70", floor_d, 100.0 * floor_d / n, "minimum recorded distance == 70.0 miles")
        add_check(name, "spatial_and_distance", "same_pickup_delivery_city", same_city, 100.0 * same_city / n, "identical pickup and delivery city string")
        add_check(name, "spatial_and_distance", "circuity_ratio_gt_1_8", high_ratio, 100.0 * high_ratio / n, f"distance/haversine > 1.8; max ratio={ratio.max():.2f}")

    # 6. Duplicates & repeated routes
    for name, df in (("train", tr), ("validation", va)):
        n = len(df)
        raw_cols = [c for c in df.columns if c not in ("date_dt",)]
        no_id_cols = [c for c in raw_cols if c != "load_id"]
        full_dups = int(df.duplicated(subset=raw_cols).sum())
        no_id_dups = int(df.duplicated(subset=no_id_cols).sum())
        exact_load_spec = int(df.duplicated(subset=["pickup", "delivery", "distance", "equipment", "weight", "date"]).sum())
        same_lane_eq_day = int(df.duplicated(subset=["pickup", "delivery", "equipment", "date"]).sum())
        same_lane = int(df.duplicated(subset=["pickup", "delivery"]).sum())
        add_check(name, "duplicates_and_routes", "exact_full_row_duplicates", full_dups, 100.0 * full_dups / n, "all columns identical")
        add_check(name, "duplicates_and_routes", "duplicates_excluding_load_id", no_id_dups, 100.0 * no_id_dups / n, "all feature/target columns identical")
        add_check(name, "duplicates_and_routes", "duplicates_route_dist_equip_wt_date", exact_load_spec, 100.0 * exact_load_spec / n, "identical shipment attributes")
        add_check(name, "duplicates_and_routes", "extra_rows_same_lane_equip_date", same_lane_eq_day, 100.0 * same_lane_eq_day / n, "distinct shipments sharing (pickup, delivery, equipment, date)")
        add_check(name, "duplicates_and_routes", "repeated_pickup_delivery_routes", same_lane, 100.0 * same_lane / n, f"unique routes={df.groupby(['pickup', 'delivery'], observed=True).ngroups}")

    # 7. Unseen cities & routes in validation and December
    tr_pickups = set(tr["pickup"].astype(str).unique())
    tr_deliveries = set(tr["delivery"].astype(str).unique())
    va_pickups = set(va["pickup"].astype(str).unique())
    va_deliveries = set(va["delivery"].astype(str).unique())
    unseen_pick = sorted(va_pickups - tr_pickups)
    unseen_del = sorted(va_deliveries - tr_deliveries)
    unseen_city_rows = int((va["pickup"].astype(str).isin(unseen_pick) | va["delivery"].astype(str).isin(unseen_del)).sum())

    tr_routes = set(zip(tr["pickup"].astype(str), tr["delivery"].astype(str)))
    va_routes_series = list(zip(va["pickup"].astype(str), va["delivery"].astype(str)))
    unseen_route_rows = int(sum(r not in tr_routes for r in va_routes_series))
    unseen_unique_routes = len(set(va_routes_series) - tr_routes)

    add_check("validation", "unseen_locations", "unseen_pickup_cities", len(unseen_pick), 100.0 * len(unseen_pick) / len(va_pickups), ", ".join(unseen_pick))
    add_check("validation", "unseen_locations", "unseen_delivery_cities", len(unseen_del), 100.0 * len(unseen_del) / len(va_deliveries), ", ".join(unseen_del))
    add_check("validation", "unseen_locations", "rows_with_unseen_city", unseen_city_rows, 100.0 * unseen_city_rows / len(va), "validation loads touching >=1 unseen city")
    add_check("validation", "unseen_locations", "rows_with_unseen_route", unseen_route_rows, 100.0 * unseen_route_rows / len(va), f"{unseen_unique_routes} unseen OD pairs; {unseen_route_rows - unseen_city_rows} unseen pairs of seen cities")

    dec_routes = set(zip(dec["pickup"].astype(str), dec["delivery"].astype(str)))
    dec_route_in_tr = int(sum((tr["pickup"].astype(str) == "Lexington") & (tr["delivery"].astype(str) == "Fort Wayne")))
    dec_route_in_va = int(sum((va["pickup"].astype(str) == "Lexington") & (va["delivery"].astype(str) == "Fort Wayne")))
    add_check("december", "unseen_locations", "december_route_seen_history", dec_route_in_tr, None, f"routes={dec_routes}; train_count={dec_route_in_tr}, val_count={dec_route_in_va}")

    # 8. Leakage & ID alignment checks
    tr_id_num = tr["load_id"].str.slice(3).astype(np.int32)
    va_id_num = va["load_id"].str.slice(3).astype(np.int32)
    tr_mono = bool(tr["date_dt"].is_monotonic_increasing)
    va_mono = bool(va["date_dt"].is_monotonic_increasing)
    tpl_match = bool((va["load_id"] == tpl["load_id"]).all())
    id_rate_corr = float(tr_id_num.astype(np.float64).corr(pr_tr))
    id_rpm_corr = float(tr_id_num.astype(np.float64).corr(rpm_tr))

    within_day_id_rank = tr.groupby("date", observed=True)["load_id"].rank(method="first", pct=True)
    within_day_rate_rank = tr.groupby("date", observed=True)["posted_rate"].rank(method="first", pct=True)
    within_day_corr = float(within_day_id_rank.corr(within_day_rate_rank))

    add_check("train", "leakage_checks", "load_id_chronological_monotonic", int(tr_mono), None, f"date monotonic increasing with TR-xxxxxx; corr(id_num, posted_rate)={id_rate_corr:.4f}, corr(id_num, rpm)={id_rpm_corr:.4f}")
    add_check("train", "leakage_checks", "load_id_within_day_rate_rank_corr", round(within_day_corr, 6), None, "correlation between within-day row order and within-day posted_rate rank")
    add_check("validation", "leakage_checks", "load_id_chronological_and_template_match", int(va_mono and tpl_match), None, f"date monotonic={va_mono}; exact template alignment={tpl_match}")

    # 9. quote_signal regime breakdown
    qr = pr_tr / (tr["quote_signal"].astype(np.float64) * tr["distance"].astype(np.float64))
    near_exact = int(((qr - 1.0).abs() < 0.03).sum())
    leaky_months = tr["date_dt"].dt.month.isin([1, 2, 3, 6, 9])
    inv_months = tr["date_dt"].dt.month.isin([4, 5, 7, 10])
    aug_months = tr["date_dt"].dt.month == 8
    add_check("train", "leakage_checks", "quote_signal_within_3pct_of_rate", near_exact, 100.0 * near_exact / len(tr), "overall rows where quote_signal*distance is within +-3% of posted_rate")
    add_check("train", "leakage_checks", "quote_signal_leaky_months_corr_rpm", round(float(tr.loc[leaky_months, "quote_signal"].astype(np.float64).corr(rpm_tr[leaky_months])), 4), 100.0 * leaky_months.mean(), "Months Jan,Feb,Mar,Jun,Sep")
    add_check("train", "leakage_checks", "quote_signal_inverted_months_corr_rpm", round(float(tr.loc[inv_months, "quote_signal"].astype(np.float64).corr(rpm_tr[inv_months])), 4), 100.0 * inv_months.mean(), "Months Apr,May,Jul,Oct")
    add_check("train", "leakage_checks", "quote_signal_decoupled_aug_corr_rpm", round(float(tr.loc[aug_months, "quote_signal"].astype(np.float64).corr(rpm_tr[aug_months])), 4), 100.0 * aug_months.mean(), "Aug 2025 decoupled noise regime")
    add_check("validation", "leakage_checks", "quote_signal_val_corr_distance", round(float(va["quote_signal"].astype(np.float64).corr(va["distance"].astype(np.float64))), 4), 100.0, "Nov-Dec validation matches Aug decoupled noise regime (corr with distance ~0)")

    return pd.DataFrame(records)


def build_feature_analysis(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Compare feature availability, summary statistics, drift, and target correlations."""
    tr = frames["train"]
    va = frames["validation"]
    dec = frames["december"]

    all_cols = [
        "load_id",
        "pickup",
        "delivery",
        "pickup_lat",
        "pickup_lon",
        "delivery_lat",
        "delivery_lon",
        "distance",
        "equipment",
        "weight",
        "date",
        "market_index",
        "quote_signal",
        "posted_rate",
        "predicted_rate",
    ]

    rpm_tr = (tr["posted_rate"].astype(np.float64) / tr["distance"].astype(np.float64)).rename("rate_per_mile")
    tr_pr = tr["posted_rate"].astype(np.float64)

    rows: list[dict[str, Any]] = []
    for col in all_cols:
        in_tr = col in tr.columns
        in_va = col in va.columns
        in_dec = col in dec.columns

        row: dict[str, Any] = {
            "feature": col,
            "in_train": in_tr,
            "in_validation": in_va,
            "in_december": in_dec,
            "train_dtype": str(tr[col].dtype) if in_tr else "ABSENT",
            "val_dtype": str(va[col].dtype) if in_va else "ABSENT",
            "dec_dtype": str(dec[col].dtype) if in_dec else "ABSENT",
            "train_missing_cnt": int(tr[col].isna().sum()) if in_tr else np.nan,
            "train_missing_pct": round(float(tr[col].isna().mean() * 100.0), 4) if in_tr else np.nan,
            "val_missing_cnt": int(va[col].isna().sum()) if in_va else np.nan,
            "val_missing_pct": round(float(va[col].isna().mean() * 100.0), 4) if in_va else np.nan,
            "dec_missing_cnt": int(dec[col].isna().sum()) if in_dec else np.nan,
        }

        if in_tr and pd.api.types.is_numeric_dtype(tr[col]):
            s_tr = tr[col].astype(np.float64)
            row.update(
                {
                    "train_mean": round(float(s_tr.mean()), 4),
                    "train_std": round(float(s_tr.std()), 4),
                    "train_min": round(float(s_tr.min()), 4),
                    "train_p01": round(float(s_tr.quantile(0.01)), 4),
                    "train_median": round(float(s_tr.median()), 4),
                    "train_p99": round(float(s_tr.quantile(0.99)), 4),
                    "train_max": round(float(s_tr.max()), 4),
                    "pearson_corr_posted_rate": round(float(s_tr.corr(tr_pr)), 4),
                    "spearman_corr_posted_rate": round(float(s_tr.corr(tr_pr, method="spearman")), 4),
                    "pearson_corr_rpm": round(float(s_tr.corr(rpm_tr)), 4),
                    "spearman_corr_rpm": round(float(s_tr.corr(rpm_tr, method="spearman")), 4),
                }
            )
            if in_va and pd.api.types.is_numeric_dtype(va[col]):
                s_va = va[col].astype(np.float64)
                tr_arr = s_tr.dropna().to_numpy()
                va_arr = s_va.dropna().to_numpy()
                pooled_std = float(np.sqrt(0.5 * (np.var(tr_arr) + np.var(va_arr))))
                smd = (float(np.mean(va_arr)) - float(np.mean(tr_arr))) / pooled_std if pooled_std > 0 else 0.0
                row.update(
                    {
                        "val_mean": round(float(s_va.mean()), 4),
                        "val_std": round(float(s_va.std()), 4),
                        "val_min": round(float(s_va.min()), 4),
                        "val_median": round(float(s_va.median()), 4),
                        "val_max": round(float(s_va.max()), 4),
                        "ks_stat_train_vs_val": round(ks_statistic_2samp(tr_arr, va_arr), 4),
                        "psi_train_vs_val": round(compute_psi(tr_arr, va_arr), 4),
                        "std_mean_diff_val_minus_train": round(smd, 4),
                    }
                )
        elif in_tr:
            row["train_nunique"] = int(tr[col].nunique())
            if in_va:
                row["val_nunique"] = int(va[col].nunique())

        rows.append(row)

    # Add engineered diagnostic columns for completeness
    abs_wt_tr = tr["weight"].abs().astype(np.float64)
    abs_wt_va = va["weight"].abs().astype(np.float64)
    rows.append(
        {
            "feature": "abs_weight (derived)",
            "in_train": True,
            "in_validation": True,
            "in_december": True,
            "train_dtype": "float64",
            "val_dtype": "float64",
            "dec_dtype": "int32",
            "train_missing_cnt": int(abs_wt_tr.isna().sum()),
            "train_missing_pct": round(float(abs_wt_tr.isna().mean() * 100.0), 4),
            "val_missing_cnt": int(abs_wt_va.isna().sum()),
            "val_missing_pct": round(float(abs_wt_va.isna().mean() * 100.0), 4),
            "dec_missing_cnt": 0,
            "train_mean": round(float(abs_wt_tr.mean()), 4),
            "train_std": round(float(abs_wt_tr.std()), 4),
            "train_min": round(float(abs_wt_tr.min()), 4),
            "train_p01": round(float(abs_wt_tr.quantile(0.01)), 4),
            "train_median": round(float(abs_wt_tr.median()), 4),
            "train_p99": round(float(abs_wt_tr.quantile(0.99)), 4),
            "train_max": round(float(abs_wt_tr.max()), 4),
            "pearson_corr_posted_rate": round(float(abs_wt_tr.corr(tr_pr)), 4),
            "spearman_corr_posted_rate": round(float(abs_wt_tr.corr(tr_pr, method="spearman")), 4),
            "pearson_corr_rpm": round(float(abs_wt_tr.corr(rpm_tr)), 4),
            "spearman_corr_rpm": round(float(abs_wt_tr.corr(rpm_tr, method="spearman")), 4),
            "val_mean": round(float(abs_wt_va.mean()), 4),
            "val_std": round(float(abs_wt_va.std()), 4),
            "val_min": round(float(abs_wt_va.min()), 4),
            "val_median": round(float(abs_wt_va.median()), 4),
            "val_max": round(float(abs_wt_va.max()), 4),
            "ks_stat_train_vs_val": round(ks_statistic_2samp(abs_wt_tr.dropna().to_numpy(), abs_wt_va.dropna().to_numpy()), 4),
            "psi_train_vs_val": round(compute_psi(abs_wt_tr.dropna().to_numpy(), abs_wt_va.dropna().to_numpy()), 4),
            "std_mean_diff_val_minus_train": round(
                (float(abs_wt_va.mean()) - float(abs_wt_tr.mean()))
                / float(np.sqrt(0.5 * (abs_wt_tr.var() + abs_wt_va.var()))),
                4,
            ),
        }
    )

    return pd.DataFrame(rows)


def build_chronological_summary(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Summarize monthly dynamics across Jan-Oct (train) and Nov-Dec (validation)."""
    tr = frames["train"]
    va = frames["validation"]

    rows: list[dict[str, Any]] = []
    tr_rpm = tr["posted_rate"].astype(np.float64) / tr["distance"].astype(np.float64)
    tr_qr = tr["posted_rate"].astype(np.float64) / (
        tr["quote_signal"].astype(np.float64) * tr["distance"].astype(np.float64)
    )

    for month, idx in tr.groupby(tr["date_dt"].dt.to_period("M")).groups.items():
        g = tr.loc[idx]
        g_rpm = tr_rpm.loc[idx]
        g_qr = tr_qr.loc[idx]
        rows.append(
            {
                "split": "train",
                "month": str(month),
                "load_count": int(len(g)),
                "avg_loads_per_day": round(float(len(g) / g["date_dt"].nunique()), 2),
                "distance_mean": round(float(g["distance"].mean()), 2),
                "abs_weight_mean": round(float(g["weight"].abs().mean()), 1),
                "weight_missing_pct": round(float(g["weight"].isna().mean() * 100.0), 3),
                "weight_negative_pct": round(float((g["weight"] < 0).mean() * 100.0), 3),
                "market_index_mean": round(float(g["market_index"].mean()), 4),
                "market_index_missing_pct": round(float(g["market_index"].isna().mean() * 100.0), 3),
                "quote_signal_mean": round(float(g["quote_signal"].mean()), 4),
                "quote_signal_std": round(float(g["quote_signal"].std()), 4),
                "corr_quote_signal_distance": round(float(g["quote_signal"].astype(np.float64).corr(g["distance"].astype(np.float64))), 4),
                "corr_quote_signal_rpm": round(float(g["quote_signal"].astype(np.float64).corr(g_rpm)), 4),
                "frac_quote_within_3pct": round(float(((g_qr - 1.0).abs() < 0.03).mean() * 100.0), 2),
                "posted_rate_mean": round(float(g["posted_rate"].mean()), 2),
                "posted_rate_median": round(float(g["posted_rate"].median()), 2),
                "rpm_mean": round(float(g_rpm.mean()), 4),
                "rpm_median": round(float(g_rpm.median()), 4),
                "low_rpm_lt1_pct": round(float((g_rpm < 1.0).mean() * 100.0), 3),
                "high_rpm_gt4_pct": round(float((g_rpm > 4.0).mean() * 100.0), 3),
            }
        )

    for month, idx in va.groupby(va["date_dt"].dt.to_period("M")).groups.items():
        g = va.loc[idx]
        rows.append(
            {
                "split": "validation",
                "month": str(month),
                "load_count": int(len(g)),
                "avg_loads_per_day": round(float(len(g) / g["date_dt"].nunique()), 2),
                "distance_mean": round(float(g["distance"].mean()), 2),
                "abs_weight_mean": round(float(g["weight"].abs().mean()), 1),
                "weight_missing_pct": round(float(g["weight"].isna().mean() * 100.0), 3),
                "weight_negative_pct": round(float((g["weight"] < 0).mean() * 100.0), 3),
                "market_index_mean": round(float(g["market_index"].mean()), 4),
                "market_index_missing_pct": round(float(g["market_index"].isna().mean() * 100.0), 3),
                "quote_signal_mean": round(float(g["quote_signal"].mean()), 4),
                "quote_signal_std": round(float(g["quote_signal"].std()), 4),
                "corr_quote_signal_distance": round(float(g["quote_signal"].astype(np.float64).corr(g["distance"].astype(np.float64))), 4),
                "corr_quote_signal_rpm": np.nan,
                "frac_quote_within_3pct": np.nan,
                "posted_rate_mean": np.nan,
                "posted_rate_median": np.nan,
                "rpm_mean": np.nan,
                "rpm_median": np.nan,
                "low_rpm_lt1_pct": np.nan,
                "high_rpm_gt4_pct": np.nan,
            }
        )

    return pd.DataFrame(rows)


def _style_axis(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#9DAFB3")
    ax.spines["bottom"].set_color("#9DAFB3")
    ax.grid(axis="y", color=GRID_GRAY, linewidth=0.7, alpha=0.8)


def _save_fig(fig: plt.Figure, out_path: Path) -> None:
    fig.tight_layout()
    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    gc.collect()


def generate_visualizations(
    frames: dict[str, pd.DataFrame],
    chrono_df: pd.DataFrame,
    viz_dir: Path,
) -> list[Path]:
    """Generate all required diagnostic charts efficiently with Matplotlib."""
    viz_dir.mkdir(parents=True, exist_ok=True)
    tr = frames["train"]
    va = frames["validation"]
    dec = frames["december"]

    pr = tr["posted_rate"].to_numpy(dtype=np.float64)
    dist_tr = tr["distance"].to_numpy(dtype=np.float64)
    rpm_tr = pr / dist_tr

    saved_paths: list[Path] = []

    # 1. Target variable distribution
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    axes[0].hist(pr, bins=70, color=PRIMARY_TEAL, alpha=0.85, edgecolor="white", linewidth=0.4)
    axes[0].axvline(np.mean(pr), color=ACCENT_CORAL, linestyle="--", linewidth=1.8, label=f"Mean: ${np.mean(pr):,.0f}")
    axes[0].axvline(np.median(pr), color=ACCENT_GOLD, linestyle="-", linewidth=1.8, label=f"Median: ${np.median(pr):,.0f}")
    axes[0].set_title("posted_rate Distribution (Raw USD)", fontweight="bold")
    axes[0].set_xlabel("posted_rate ($)")
    axes[0].set_ylabel("Load Count")
    axes[0].legend(frameon=False)
    _style_axis(axes[0])

    axes[1].hist(np.log1p(pr), bins=70, color=ACCENT_BLUE, alpha=0.85, edgecolor="white", linewidth=0.4)
    axes[1].set_title("log1p(posted_rate) Distribution", fontweight="bold")
    axes[1].set_xlabel("log(1 + posted_rate)")
    axes[1].set_ylabel("Load Count")
    _style_axis(axes[1])
    p = viz_dir / "01_target_distribution.png"
    _save_fig(fig, p)
    saved_paths.append(p)

    # 2. Freight rate boxplot
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6))
    bp0 = axes[0].boxplot(pr, vert=True, patch_artist=True, flierprops=dict(marker=".", markersize=2.2, alpha=0.35, color=ACCENT_CORAL))
    bp0["boxes"][0].set_facecolor("#7FB3BC")
    axes[0].set_title("posted_rate ($) Full Range", fontweight="bold")
    axes[0].set_xticks([1])
    axes[0].set_xticklabels(["All Loads (n=48,000)"])
    axes[0].set_ylabel("posted_rate ($)")
    _style_axis(axes[0])

    bp1 = axes[1].boxplot(rpm_tr, vert=True, patch_artist=True, flierprops=dict(marker=".", markersize=2.5, alpha=0.45, color=ACCENT_CORAL))
    bp1["boxes"][0].set_facecolor("#7FB3BC")
    axes[1].set_title("Rate per Mile ($/mi) Full Range", fontweight="bold")
    axes[1].set_xticks([1])
    axes[1].set_xticklabels(["All Loads"])
    axes[1].set_ylabel("posted_rate / distance ($/mi)")
    _style_axis(axes[1])

    bp2 = axes[2].boxplot(rpm_tr, vert=True, patch_artist=True, showfliers=False)
    bp2["boxes"][0].set_facecolor(PRIMARY_TEAL)
    axes[2].set_title("Rate per Mile ($/mi) Core IQR Zoom", fontweight="bold")
    axes[2].set_xticks([1])
    axes[2].set_xticklabels(["Fliers Hidden (Core Bulk)"])
    axes[2].set_ylabel("posted_rate / distance ($/mi)")
    _style_axis(axes[2])
    p = viz_dir / "02_freight_rate_boxplot.png"
    _save_fig(fig, p)
    saved_paths.append(p)

    # 3. Distance versus posted_rate
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))
    eq_colors = {"Dry Van": PRIMARY_TEAL, "Reefer": ACCENT_CORAL, "Flatbed": ACCENT_GOLD}
    for eq, col in eq_colors.items():
        mask = tr["equipment"].astype(str).to_numpy() == eq
        axes[0].scatter(
            dist_tr[mask],
            pr[mask],
            s=4,
            alpha=0.22,
            color=col,
            label=eq,
            rasterized=True,
        )
    axes[0].set_title("Distance vs posted_rate by Equipment", fontweight="bold")
    axes[0].set_xlabel("Distance (miles)")
    axes[0].set_ylabel("posted_rate ($)")
    axes[0].legend(markerscale=3.0, frameon=False)
    _style_axis(axes[0])

    hb = axes[1].hexbin(dist_tr, np.clip(rpm_tr, 0, 6.0), gridsize=45, cmap="YlGnBu", mincnt=1)
    axes[1].axhline(1.0, color=ACCENT_CORAL, linestyle="--", linewidth=1.2, label="Low outlier cutoff ($1.00/mi)")
    axes[1].axhline(4.0, color=ACCENT_CORAL, linestyle=":", linewidth=1.4, label="High outlier cutoff ($4.00/mi, clipped @ 6)")
    axes[1].set_title("Distance vs Rate per Mile Density", fontweight="bold")
    axes[1].set_xlabel("Distance (miles)")
    axes[1].set_ylabel("Rate per Mile ($/mi, clipped at 6)")
    axes[1].legend(frameon=False, fontsize=8.5)
    fig.colorbar(hb, ax=axes[1], label="Load Count")
    _style_axis(axes[1])
    p = viz_dir / "03_distance_vs_posted_rate.png"
    _save_fig(fig, p)
    saved_paths.append(p)

    # 4. Weight versus posted_rate
    wt = tr["weight"].to_numpy(dtype=np.float64)
    valid_w = np.isfinite(wt)
    neg_w = valid_w & (wt < 0)
    pos_w = valid_w & (wt > 0)

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9))
    axes[0].scatter(wt[pos_w], pr[pos_w], s=4, alpha=0.18, color=PRIMARY_TEAL, label=f"Positive (n={pos_w.sum():,})", rasterized=True)
    axes[0].scatter(wt[neg_w], pr[neg_w], s=14, alpha=0.75, color=ACCENT_CORAL, label=f"Negative (n={neg_w.sum():,})", rasterized=True)
    axes[0].axvline(0, color=ACCENT_SLATE, linestyle="--", linewidth=1.2)
    axes[0].axvline(47500, color=ACCENT_GOLD, linestyle=":", linewidth=1.5, label="Clamped Ceiling (47,500 lb)")
    axes[0].set_title("Weight vs posted_rate (Showing Negative Sign-Flips)", fontweight="bold")
    axes[0].set_xlabel("Weight (lb)")
    axes[0].set_ylabel("posted_rate ($)")
    axes[0].legend(markerscale=1.5, frameon=False, fontsize=8.5)
    _style_axis(axes[0])

    wt_bins = np.linspace(5000, 47500, 10)
    bin_idx = np.digitize(wt[pos_w], wt_bins)
    bin_centers = []
    bin_medians = []
    for b in range(1, len(wt_bins)):
        sel = bin_idx == b
        if sel.any():
            bin_centers.append(0.5 * (wt_bins[b - 1] + wt_bins[b]))
            bin_medians.append(np.median(rpm_tr[pos_w][sel]))
    axes[1].plot(bin_centers, bin_medians, marker="o", color=PRIMARY_TEAL, linewidth=2.2, label="Positive Weight Median $/mi")
    axes[1].axhline(np.median(rpm_tr[neg_w]), color=ACCENT_CORAL, linestyle="--", linewidth=1.8, label=f"Negative Weight Median: ${np.median(rpm_tr[neg_w]):.3f}/mi")
    axes[1].axhline(np.median(rpm_tr[~valid_w]), color=ACCENT_GOLD, linestyle=":", linewidth=1.8, label=f"Missing Weight Median: ${np.median(rpm_tr[~valid_w]):.3f}/mi")
    axes[1].set_title("Binned Weight vs Median Rate per Mile", fontweight="bold")
    axes[1].set_xlabel("Positive Weight Bin Midpoint (lb)")
    axes[1].set_ylabel("Median Rate per Mile ($/mi)")
    axes[1].legend(frameon=False, fontsize=8.5)
    _style_axis(axes[1])
    p = viz_dir / "04_weight_vs_posted_rate.png"
    _save_fig(fig, p)
    saved_paths.append(p)

    # 5. Correlation heatmap
    corr_df = pd.DataFrame(
        {
            "distance": dist_tr,
            "weight_raw": wt,
            "abs_weight": np.abs(wt),
            "market_index": tr["market_index"].to_numpy(dtype=np.float64),
            "quote_signal": tr["quote_signal"].to_numpy(dtype=np.float64),
            "pickup_lat": tr["pickup_lat"].to_numpy(dtype=np.float64),
            "pickup_lon": tr["pickup_lon"].to_numpy(dtype=np.float64),
            "delivery_lat": tr["delivery_lat"].to_numpy(dtype=np.float64),
            "delivery_lon": tr["delivery_lon"].to_numpy(dtype=np.float64),
            "rate_per_mile": rpm_tr,
            "posted_rate": pr,
        }
    )
    corr_mat = corr_df.corr(method="pearson")
    fig, ax = plt.subplots(figsize=(10.2, 8.2))
    im = ax.imshow(corr_mat.values, cmap="RdBu_r", vmin=-1.0, vmax=1.0)
    labels = list(corr_mat.columns)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)
    for i in range(len(labels)):
        for j in range(len(labels)):
            val = corr_mat.iloc[i, j]
            txt_color = "white" if abs(val) > 0.55 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=txt_color, fontsize=8)
    ax.set_title("Pearson Correlation Matrix (Training Numeric & Derived Features)", fontweight="bold", pad=12)
    fig.colorbar(im, ax=ax, fraction=0.045, pad=0.04, label="Pearson r")
    p = viz_dir / "05_correlation_heatmap.png"
    _save_fig(fig, p)
    saved_paths.append(p)
    del corr_df
    gc.collect()

    # 6. Monthly freight rate trends (including Nov-Dec validation market_index)
    fig, axes = plt.subplots(2, 1, figsize=(12.0, 7.6), sharex=True)
    tr_c = chrono_df[chrono_df["split"] == "train"]
    all_months = chrono_df["month"].tolist()
    x_all = np.arange(len(all_months))
    x_tr = np.arange(len(tr_c))

    axes[0].plot(x_tr, tr_c["posted_rate_mean"], marker="o", color=PRIMARY_TEAL, linewidth=2.2, label="Mean posted_rate ($)")
    axes[0].plot(x_tr, tr_c["posted_rate_median"], marker="s", color=ACCENT_BLUE, linewidth=2.0, linestyle="--", label="Median posted_rate ($)")
    axes[0].axvline(9.5, color=ACCENT_CORAL, linestyle=":", linewidth=1.6, label="Train/Val Boundary (Oct -> Nov)")
    axes[0].set_ylabel("posted_rate ($)")
    axes[0].set_title("Monthly Freight Rate & Market Index Trajectory (Jan-Dec 2025)", fontweight="bold")
    axes[0].legend(loc="upper left", frameon=False)
    _style_axis(axes[0])

    ax0_r = axes[0].twinx()
    ax0_r.plot(x_tr, tr_c["rpm_median"], marker="^", color=ACCENT_CORAL, linewidth=2.0, label="Median Rate/Mile ($/mi)")
    ax0_r.set_ylabel("Median Rate per Mile ($/mi)", color=ACCENT_CORAL)
    ax0_r.legend(loc="upper right", frameon=False)

    axes[1].plot(x_all, chrono_df["market_index_mean"], marker="o", color=ACCENT_GOLD, linewidth=2.3, label="Mean market_index (Train + Val)")
    axes[1].axvspan(9.5, 11.4, color="#E2ECEE", alpha=0.6, label="Validation Period (Nov-Dec 2025)")
    axes[1].set_ylabel("Mean market_index")
    axes[1].set_xticks(x_all)
    axes[1].set_xticklabels(all_months, rotation=25)
    axes[1].legend(loc="upper right", frameon=False)
    _style_axis(axes[1])
    p = viz_dir / "06_monthly_freight_rate_trends.png"
    _save_fig(fig, p)
    saved_paths.append(p)

    # 7. Equipment-wise freight rate distribution
    eq_order = ["Dry Van", "Flatbed", "Reefer"]
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.9))
    pr_by_eq = [pr[tr["equipment"].astype(str).to_numpy() == eq] for eq in eq_order]
    rpm_by_eq = [rpm_tr[tr["equipment"].astype(str).to_numpy() == eq] for eq in eq_order]

    bp_a = axes[0].boxplot(pr_by_eq, tick_labels=eq_order, patch_artist=True, showfliers=False)
    for patch, color in zip(bp_a["boxes"], [PRIMARY_TEAL, ACCENT_GOLD, ACCENT_CORAL]):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    axes[0].set_title("posted_rate ($) by Equipment (Core IQR)", fontweight="bold")
    axes[0].set_ylabel("posted_rate ($)")
    _style_axis(axes[0])

    bp_b = axes[1].boxplot(rpm_by_eq, tick_labels=eq_order, patch_artist=True, showfliers=False)
    for patch, color in zip(bp_b["boxes"], [PRIMARY_TEAL, ACCENT_GOLD, ACCENT_CORAL]):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    for idx_e, vals in enumerate(rpm_by_eq, start=1):
        med = np.median(vals)
        axes[1].text(idx_e, med + 0.04, f"Med: ${med:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    axes[1].set_title("Rate per Mile ($/mi) by Equipment (Core IQR)", fontweight="bold")
    axes[1].set_ylabel("Rate per Mile ($/mi)")
    _style_axis(axes[1])
    p = viz_dir / "07_equipment_freight_rate_distribution.png"
    _save_fig(fig, p)
    saved_paths.append(p)

    # 8. Missing-value and quality-anomaly visualization
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9))
    features_check = ["weight", "market_index", "quote_signal", "pickup_lat", "negative_weight"]
    tr_rates = [
        tr["weight"].isna().mean() * 100.0,
        tr["market_index"].isna().mean() * 100.0,
        tr["quote_signal"].isna().mean() * 100.0,
        tr["pickup_lat"].isna().mean() * 100.0,
        (tr["weight"] < 0).mean() * 100.0,
    ]
    va_rates = [
        va["weight"].isna().mean() * 100.0,
        va["market_index"].isna().mean() * 100.0,
        va["quote_signal"].isna().mean() * 100.0,
        va["pickup_lat"].isna().mean() * 100.0,
        (va["weight"] < 0).mean() * 100.0,
    ]
    dec_rates = [
        dec["weight"].isna().mean() * 100.0,
        100.0,  # column absent in December inputs
        100.0,  # column absent in December inputs
        100.0,  # column absent in December inputs
        (dec["weight"] < 0).mean() * 100.0,
    ]

    x_f = np.arange(len(features_check))
    w_bar = 0.27
    axes[0].bar(x_f - w_bar, tr_rates, width=w_bar, color=PRIMARY_TEAL, label="Train (Jan-Oct)")
    axes[0].bar(x_f, va_rates, width=w_bar, color=ACCENT_CORAL, label="Validation (Nov-Dec)")
    axes[0].bar(x_f + w_bar, dec_rates, width=w_bar, color=ACCENT_GOLD, label="December Inputs (100% = Col Absent)")
    axes[0].set_xticks(x_f)
    axes[0].set_xticklabels(features_check, rotation=20, ha="right")
    axes[0].set_ylabel("Unavailable / Anomaly Rate (%)")
    axes[0].set_title("Feature Unavailability & Negative Weights Across Datasets", fontweight="bold")
    axes[0].set_yscale("symlog", linthresh=1.0)
    axes[0].legend(frameon=False, fontsize=8.5)
    _style_axis(axes[0])

    axes[1].plot(x_all, chrono_df["weight_missing_pct"], marker="o", color=PRIMARY_TEAL, label="Missing weight (%)")
    axes[1].plot(x_all, chrono_df["weight_negative_pct"], marker="s", color=ACCENT_CORAL, label="Negative weight (%)")
    axes[1].plot(x_all, chrono_df["market_index_missing_pct"], marker="^", color=ACCENT_GOLD, label="Missing market_index (%)")
    axes[1].axvline(9.5, color=ACCENT_SLATE, linestyle="--", linewidth=1.3, label="Train/Val Split")
    axes[1].set_xticks(x_all)
    axes[1].set_xticklabels(all_months, rotation=28)
    axes[1].set_ylabel("Percentage of Rows (%)")
    axes[1].set_title("Monthly Missingness & Negative-Weight Shift (>2x in Val)", fontweight="bold")
    axes[1].legend(frameon=False, fontsize=8.5)
    _style_axis(axes[1])
    p = viz_dir / "08_missing_values_comparison.png"
    _save_fig(fig, p)
    saved_paths.append(p)

    # 9. Training versus validation feature distributions
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.2))
    dist_va = va["distance"].to_numpy(dtype=np.float64)
    abs_w_tr = np.abs(tr["weight"].dropna().to_numpy(dtype=np.float64))
    abs_w_va = np.abs(va["weight"].dropna().to_numpy(dtype=np.float64))
    mkt_tr = tr["market_index"].dropna().to_numpy(dtype=np.float64)
    mkt_va = va["market_index"].dropna().to_numpy(dtype=np.float64)
    qs_tr = tr["quote_signal"].to_numpy(dtype=np.float64)
    qs_va = va["quote_signal"].to_numpy(dtype=np.float64)

    panels = [
        (axes[0, 0], dist_tr, dist_va, "Distance (miles)", "Distance: Train vs Validation"),
        (axes[0, 1], abs_w_tr, abs_w_va, "|Weight| (lb)", "Absolute Weight: Train vs Validation"),
        (axes[1, 0], mkt_tr, mkt_va, "market_index", "market_index Shift: Train vs Validation"),
        (axes[1, 1], qs_tr, qs_va, "quote_signal", "quote_signal Distribution: Train vs Validation"),
    ]
    for ax, arr_t, arr_v, xlabel, title in panels:
        ax.hist(arr_t, bins=45, density=True, alpha=0.55, color=PRIMARY_TEAL, label=f"Train (mean={np.mean(arr_t):.2f})")
        ax.hist(arr_v, bins=45, density=True, alpha=0.55, color=ACCENT_CORAL, label=f"Val (mean={np.mean(arr_v):.2f})")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Density")
        ax.set_title(title, fontweight="bold")
        ax.legend(frameon=False, fontsize=8.5)
        _style_axis(ax)

    p = viz_dir / "09_train_vs_validation_distributions.png"
    _save_fig(fig, p)
    saved_paths.append(p)

    # 10. Diagnostic chart: quote_signal temporal leakage & decoupling across 2025
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9))
    tr_months = tr_c["month"].tolist()
    x_tm = np.arange(len(tr_months))
    bar_colors = [
        ACCENT_CORAL if c > 0.2 else (ACCENT_GOLD if c < -0.2 else ACCENT_SLATE)
        for c in tr_c["corr_quote_signal_rpm"]
    ]
    axes[0].bar(x_tm, tr_c["corr_quote_signal_rpm"], color=bar_colors, alpha=0.88)
    axes[0].axhline(0.0, color="black", linewidth=0.9)
    axes[0].set_xticks(x_tm)
    axes[0].set_xticklabels(tr_months, rotation=28)
    axes[0].set_ylim(-0.65, 0.65)
    axes[0].set_ylabel("Pearson r(quote_signal, rate_per_mile)")
    axes[0].set_title("quote_signal Regime Switches in Training Data", fontweight="bold")
    _style_axis(axes[0])

    axes[1].plot(x_all, chrono_df["corr_quote_signal_distance"], marker="o", linewidth=2.2, color=PRIMARY_TEAL, label="corr(quote_signal, distance)")
    axes[1].axvspan(9.5, 11.4, color="#E2ECEE", alpha=0.7, label="Validation (Nov-Dec): ~0.00 (Decoupled)")
    axes[1].axhline(0.0, color="black", linestyle="--", linewidth=0.9)
    axes[1].set_xticks(x_all)
    axes[1].set_xticklabels(all_months, rotation=28)
    axes[1].set_ylim(-0.85, 0.85)
    axes[1].set_ylabel("Pearson r(quote_signal, distance)")
    axes[1].set_title("Structural Proof: Validation quote_signal Matches Aug (~0 Corr)", fontweight="bold")
    axes[1].legend(frameon=False, fontsize=8.5)
    _style_axis(axes[1])
    p = viz_dir / "10_quote_signal_leakage_regimes.png"
    _save_fig(fig, p)
    saved_paths.append(p)

    return saved_paths


def run_eda(base_dir: Path, output_dir: Path) -> None:
    """Execute full EDA pipeline and write CSV summaries + visualizations."""
    paths = resolve_all_datasets(base_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    viz_dir = output_dir / "visualizations"

    frames, meta_rows = load_all_datasets(paths)
    dq_df = build_data_quality_summary(frames, meta_rows)
    feat_df = build_feature_analysis(frames)
    chrono_df = build_chronological_summary(frames)

    dq_path = output_dir / "data_quality_summary.csv"
    feat_path = output_dir / "feature_analysis.csv"
    chrono_path = output_dir / "chronological_summary.csv"

    dq_df.to_csv(dq_path, index=False)
    feat_df.to_csv(feat_path, index=False)
    chrono_df.to_csv(chrono_path, index=False)

    saved_viz = generate_visualizations(frames, chrono_df, viz_dir)

    print("EDA execution completed successfully.")
    print(f"- data_quality_summary: {dq_path} ({len(dq_df)} checks)")
    print(f"- feature_analysis: {feat_path} ({len(feat_df)} features)")
    print(f"- chronological_summary: {chrono_path} ({len(chrono_df)} months)")
    print(f"- visualizations ({len(saved_viz)} charts):")
    for vp in saved_viz:
        print(f"    * {vp}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run memory-efficient Freight Rate EDA.")
    parser.add_argument("--base-dir", type=Path, default=PROJECT_ROOT, help="Workspace root containing CSV files.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "eda_outputs",
        help="Directory for EDA outputs.",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    try:
        args = parse_args()
        run_eda(args.base_dir.resolve(), args.output_dir.resolve())
    except Exception as exc:
        print(f"EDA ERROR: {exc}", file=sys.stderr)
        raise
