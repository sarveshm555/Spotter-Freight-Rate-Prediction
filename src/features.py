"""Modular, leakage-free, memory-efficient feature engineering pipeline
for the Freight Rate Prediction Challenge.

Supports two primary feature schemas without fabricating missing inputs:
- "full": Uses all non-leaky validation features (coordinates, market_index,
  distance, equipment, weight, pickup, delivery, date). Excludes quote_signal
  and load_id by default (with an explicit flag for chronological ablation).
- "common": Uses strictly the feature intersection available in both
  validation.csv and december-chart-inputs.csv ({pickup, delivery, distance,
  equipment, weight, date}).

Designed for CPU execution on an 8 GB RAM Windows laptop using float32 arrays
and training-fold-only stateful statistics (OOF target residuals, spatial
K-Means clusters, leave-one-city-out K-NN priors, and imputation medians).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import gc
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

# 2025 US federal / major freight-impacting holidays (observed dates)
US_HOLIDAYS_2025 = pd.to_datetime(
    [
        "2025-01-01",  # New Year's Day
        "2025-01-20",  # MLK Day
        "2025-02-17",  # Presidents' Day
        "2025-05-26",  # Memorial Day
        "2025-06-19",  # Juneteenth
        "2025-07-04",  # Independence Day
        "2025-09-01",  # Labor Day
        "2025-10-13",  # Columbus Day
        "2025-11-11",  # Veterans Day
        "2025-11-27",  # Thanksgiving
        "2025-12-25",  # Christmas Day
    ]
)

EQUIPMENT_LEVELS = ("Dry Van", "Flatbed", "Reefer")


@dataclass(frozen=True)
class FeatureConfig:
    """Configuration controlling schema availability and feature ablations."""

    schema: Literal["full", "common"] = "full"
    include_quote_signal: bool = False
    use_abs_weight: bool = True
    use_spatial_features: bool = True
    spatial_mode: Literal["none", "compact", "all"] = "all"
    use_known_city_coords_in_common: bool = False
    use_oof_route_encoding: bool = True
    include_holiday_features: bool = True
    date_mode: Literal["cyclical", "harmonics", "linear_trend", "piecewise_trend"] = "harmonics"
    n_spatial_clusters: int = 10
    knn_neighbors: int = 5
    oof_folds: int = 5
    smoothing_city: float = 30.0
    smoothing_route: float = 15.0
    random_state: int = 42


def resolve_dataset_path(base_dir: Path, candidates: list[str], label: str) -> Path:
    """Locate a dataset file from candidate relative paths."""
    for rel in candidates:
        p = base_dir / rel
        if p.is_file():
            return p
    tried = ", ".join(str(base_dir / rel) for rel in candidates)
    raise FileNotFoundError(f"Could not find {label}. Checked: {tried}")


def load_freight_dataframe(path: Path, is_train: bool = True) -> pd.DataFrame:
    """Load CSV efficiently with float32 numerical downcasting and parsed dates."""
    df = pd.read_csv(path)
    for col in df.select_dtypes(include=["float64"]).columns:
        df[col] = df[col].astype(np.float32)
    for col in df.select_dtypes(include=["int64"]).columns:
        c_min, c_max = df[col].min(), df[col].max()
        if np.iinfo(np.int32).min <= c_min and c_max <= np.iinfo(np.int32).max:
            df[col] = df[col].astype(np.int32)
    for col in ("pickup", "delivery", "equipment"):
        if col in df.columns:
            df[col] = df[col].astype(str)
    if "date" in df.columns:
        df["date_dt"] = pd.to_datetime(df["date"], errors="raise")
    if is_train and "posted_rate" not in df.columns:
        raise ValueError(f"Training file {path} missing target column posted_rate")
    return df


def haversine_miles(
    lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray
) -> np.ndarray:
    """Compute vectorized great-circle distance in miles."""
    earth_radius = 3958.7613
    p1 = np.radians(lat1.astype(np.float64))
    p2 = np.radians(lat2.astype(np.float64))
    dp = np.radians(lat2.astype(np.float64) - lat1.astype(np.float64))
    dl = np.radians(lon2.astype(np.float64) - lon1.astype(np.float64))
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return (2.0 * earth_radius * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))).astype(np.float32)


def compute_bearing_sin_cos(
    lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Compute cyclical sin/cos azimuth bearing from pickup to delivery."""
    p1 = np.radians(lat1.astype(np.float64))
    p2 = np.radians(lat2.astype(np.float64))
    dl = np.radians(lon2.astype(np.float64) - lon1.astype(np.float64))
    y = np.sin(dl) * np.cos(p2)
    x = np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl)
    theta = np.arctan2(y, x)
    return np.sin(theta).astype(np.float32), np.cos(theta).astype(np.float32)


def release_memory(*objs: Any) -> None:
    """Explicitly drop references and trigger garbage collection for 8 GB RAM."""
    del objs
    gc.collect()


@dataclass
class _FittedState:
    train_start_date: pd.Timestamp
    train_end_date: pd.Timestamp
    weight_global_median: float
    weight_by_eq_median: dict[str, float]
    market_global_median: float
    market_by_dow_median: dict[int, float]
    city_coords: dict[str, tuple[float, float]] = field(default_factory=dict)
    kmeans: KMeans | None = None
    city_pickup_te: dict[str, float] = field(default_factory=dict)
    city_delivery_te: dict[str, float] = field(default_factory=dict)
    route_te: dict[tuple[str, str], float] = field(default_factory=dict)
    undirected_route_te: dict[tuple[str, str], float] = field(default_factory=dict)
    route_count: dict[tuple[str, str], int] = field(default_factory=dict)
    route_mean_dist: dict[tuple[str, str], float] = field(default_factory=dict)
    city_rpm_res: dict[str, float] = field(default_factory=dict)
    train_city_names: list[str] = field(default_factory=list)
    train_city_coords_arr: np.ndarray = field(default_factory=lambda: np.empty((0, 2), dtype=np.float64))
    train_city_res_arr: np.ndarray = field(default_factory=lambda: np.empty((0,), dtype=np.float64))


class FreightFeaturePipeline:
    """Fold-safe feature engineering transformer for freight rate modeling."""

    def __init__(self, config: FeatureConfig) -> None:
        self.config = config
        self.state_: _FittedState | None = None
        self.numeric_columns_: list[str] = []
        self.categorical_columns_: list[str] = []

    def _validate_input_columns(self, df: pd.DataFrame) -> None:
        required_common = {"pickup", "delivery", "distance", "equipment", "weight", "date"}
        missing_common = required_common - set(df.columns)
        if missing_common:
            raise ValueError(f"Missing required columns: {sorted(missing_common)}")
        if self.config.schema == "full":
            required_full = {
                "pickup_lat",
                "pickup_lon",
                "delivery_lat",
                "delivery_lon",
                "market_index",
            }
            missing_full = required_full - set(df.columns)
            if missing_full:
                raise ValueError(
                    f"Full schema requested but missing columns: {sorted(missing_full)}. "
                    "Use schema='common' for feature-limited datasets."
                )
        if self.config.include_quote_signal and "quote_signal" not in df.columns:
            raise ValueError("include_quote_signal=True requested but quote_signal column is absent.")

    @staticmethod
    def _compute_baseline_residuals_oof(
        df: pd.DataFrame, y_rate: np.ndarray, n_splits: int, random_state: int
    ) -> np.ndarray:
        """Compute out-of-fold rate-per-mile residuals relative to distance + equipment."""
        dist = df["distance"].to_numpy(dtype=np.float64)
        rpm = y_rate.astype(np.float64) / np.maximum(dist, 1.0)
        eq = df["equipment"].astype(str).to_numpy()

        X_base = np.column_stack(
            [
                np.log1p(dist),
                1.0 / np.maximum(dist, 1.0),
                (eq == "Flatbed").astype(np.float64),
                (eq == "Reefer").astype(np.float64),
            ]
        )

        oof_res = np.zeros(len(df), dtype=np.float64)
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        for tr_idx, va_idx in kf.split(X_base):
            # Clip extreme target spikes only when fitting the smooth prior curve
            rpm_tr = np.clip(rpm[tr_idx], 1.0, 4.0)
            reg = Ridge(alpha=1.0)
            reg.fit(X_base[tr_idx], rpm_tr)
            oof_res[va_idx] = np.clip(rpm[va_idx], 1.0, 4.0) - reg.predict(X_base[va_idx])
        return oof_res

    @staticmethod
    def _smoothed_oof_encoding(
        keys: pd.Series,
        residuals: np.ndarray,
        folds: np.ndarray,
        n_splits: int,
        smoothing: float,
    ) -> tuple[np.ndarray, dict[Any, float]]:
        """Compute leak-free OOF empirical Bayes mean encoding and full-train lookup."""
        oof_vals = np.zeros(len(keys), dtype=np.float32)
        key_arr = keys.to_numpy()
        for f in range(n_splits):
            tr_mask = folds != f
            va_mask = folds == f
            tmp = pd.DataFrame({"k": key_arr[tr_mask], "r": residuals[tr_mask]})
            agg = tmp.groupby("k", sort=False)["r"].agg(["sum", "count"])
            mapping = (agg["sum"] / (agg["count"] + smoothing)).to_dict()
            oof_vals[va_mask] = pd.Series(key_arr[va_mask]).map(mapping).fillna(0.0).to_numpy(dtype=np.float32)

        full_df = pd.DataFrame({"k": key_arr, "r": residuals})
        full_agg = full_df.groupby("k", sort=False)["r"].agg(["sum", "count"])
        full_map = (full_agg["sum"] / (full_agg["count"] + smoothing)).to_dict()
        return oof_vals, full_map

    @staticmethod
    def _knn_spatial_prior(
        lats: np.ndarray,
        lons: np.ndarray,
        cities: np.ndarray | None,
        ref_names: list[str],
        ref_coords: np.ndarray,
        ref_res: np.ndarray,
        k: int,
        exclude_self_city: bool,
    ) -> np.ndarray:
        """Compute inverse-distance-weighted K-NN rate residual prior from coordinates."""
        n = len(lats)
        out = np.zeros(n, dtype=np.float32)
        if len(ref_coords) == 0:
            return out

        valid = np.isfinite(lats) & np.isfinite(lons)
        if not valid.any():
            return out

        city_to_idx = {c: i for i, c in enumerate(ref_names)}
        # Deduplicate query points by unique (lat, lon, city) for fast CPU computation
        q_df = pd.DataFrame(
            {
                "lat": np.where(valid, np.round(lats, 5), np.nan),
                "lon": np.where(valid, np.round(lons, 5), np.nan),
                "city": cities if cities is not None else np.array(["__unk__"] * n),
            }
        )
        uniq = q_df[valid].drop_duplicates()

        lookup: dict[tuple[float, float, str], float] = {}
        ref_lat = ref_coords[:, 0]
        ref_lon = ref_coords[:, 1]
        for row in uniq.itertuples(index=False):
            d = haversine_miles(
                np.full(len(ref_lat), row.lat, dtype=np.float64),
                np.full(len(ref_lon), row.lon, dtype=np.float64),
                ref_lat,
                ref_lon,
            ).astype(np.float64)
            if exclude_self_city and row.city in city_to_idx:
                d[city_to_idx[row.city]] = np.inf
            order = np.argsort(d)[:k]
            d_top = d[order]
            finite_mask = np.isfinite(d_top)
            if not finite_mask.any():
                lookup[(row.lat, row.lon, row.city)] = 0.0
                continue
            d_top = np.maximum(d_top[finite_mask], 15.0)
            w = 1.0 / d_top
            lookup[(row.lat, row.lon, row.city)] = float(np.sum(w * ref_res[order[finite_mask]]) / np.sum(w))

        valid_indices = np.flatnonzero(valid)
        for idx in valid_indices:
            key = (float(np.round(lats[idx], 5)), float(np.round(lons[idx], 5)), str(q_df["city"].iloc[idx]))
            out[idx] = np.float32(lookup.get(key, 0.0))
        return out

    def fit_transform(self, df: pd.DataFrame, y_rate: np.ndarray) -> pd.DataFrame:
        """Fit all stateful encoders/imputers strictly on training data and transform OOF."""
        self._validate_input_columns(df)
        cfg = self.config
        date_dt = df["date_dt"] if "date_dt" in df.columns else pd.to_datetime(df["date"], errors="raise")

        # 1. Imputation statistics (weight & market_index)
        w_series = df["weight"].abs() if cfg.use_abs_weight else df["weight"]
        w_global = float(w_series.median())
        w_by_eq = (
            pd.DataFrame({"eq": df["equipment"].astype(str), "w": w_series})
            .groupby("eq")["w"]
            .median()
            .fillna(w_global)
            .to_dict()
        )

        if "market_index" in df.columns:
            mkt_global = float(df["market_index"].median())
            mkt_by_dow = (
                pd.DataFrame({"dow": date_dt.dt.dayofweek, "m": df["market_index"]})
                .groupby("dow")["m"]
                .median()
                .fillna(mkt_global)
                .to_dict()
            )
        else:
            mkt_global = 1.0
            mkt_by_dow = {}

        # 2. Known city coordinates lookup (only from training cities)
        city_coords: dict[str, tuple[float, float]] = {}
        if {"pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"}.issubset(df.columns):
            p_c = df[["pickup", "pickup_lat", "pickup_lon"]].drop_duplicates("pickup")
            for r in p_c.itertuples(index=False):
                city_coords[str(r.pickup)] = (float(r.pickup_lat), float(r.pickup_lon))
            d_c = df[["delivery", "delivery_lat", "delivery_lon"]].drop_duplicates("delivery")
            for r in d_c.itertuples(index=False):
                city_coords.setdefault(str(r.delivery), (float(r.delivery_lat), float(r.delivery_lon)))

        # 3. OOF fold assignment for leak-free target encodings
        kf = KFold(n_splits=cfg.oof_folds, shuffle=True, random_state=cfg.random_state)
        folds = np.empty(len(df), dtype=np.int32)
        for fold_id, (_, va_idx) in enumerate(kf.split(df)):
            folds[va_idx] = fold_id

        residuals = self._compute_baseline_residuals_oof(
            df, np.asarray(y_rate, dtype=np.float64), cfg.oof_folds, cfg.random_state
        )

        pick_str = df["pickup"].astype(str)
        deliv_str = df["delivery"].astype(str)
        route_keys = pd.Series(list(zip(pick_str, deliv_str)), index=df.index)
        undir_keys = pd.Series(
            [tuple(sorted((p, d))) for p, d in zip(pick_str, deliv_str)],
            index=df.index,
        )

        oof_pick_te, map_pick_te = self._smoothed_oof_encoding(
            pick_str, residuals, folds, cfg.oof_folds, cfg.smoothing_city
        )
        oof_deliv_te, map_deliv_te = self._smoothed_oof_encoding(
            deliv_str, residuals, folds, cfg.oof_folds, cfg.smoothing_city
        )
        oof_route_te, map_route_te = self._smoothed_oof_encoding(
            route_keys, residuals, folds, cfg.oof_folds, cfg.smoothing_route
        )
        oof_undir_te, map_undir_te = self._smoothed_oof_encoding(
            undir_keys, residuals, folds, cfg.oof_folds, cfg.smoothing_route
        )

        route_counts = route_keys.value_counts().to_dict()
        route_mean_dist = (
            pd.DataFrame({"rk": route_keys, "dist": df["distance"].astype(np.float64)})
            .groupby("rk")["dist"]
            .mean()
            .to_dict()
        )

        # 4. Spatial clusters & city-level OOF residual catalog for K-NN priors
        kmeans: KMeans | None = None
        train_city_names: list[str] = []
        train_city_coords_arr = np.empty((0, 2), dtype=np.float64)
        train_city_res_arr = np.empty((0,), dtype=np.float64)
        city_rpm_res: dict[str, float] = {}

        if city_coords:
            all_city_df = pd.DataFrame(
                {
                    "city": pd.concat([pick_str, deliv_str], ignore_index=True),
                    "res": np.concatenate([residuals, residuals]),
                }
            )
            city_agg = all_city_df.groupby("city")["res"].agg(["sum", "count"])
            city_rpm_res = (city_agg["sum"] / (city_agg["count"] + cfg.smoothing_city)).to_dict()

            train_city_names = sorted(city_coords.keys())
            train_city_coords_arr = np.array([city_coords[c] for c in train_city_names], dtype=np.float64)
            train_city_res_arr = np.array([city_rpm_res.get(c, 0.0) for c in train_city_names], dtype=np.float64)

            n_clusters = min(cfg.n_spatial_clusters, len(train_city_coords_arr))
            if n_clusters >= 2:
                kmeans = KMeans(n_clusters=n_clusters, n_init=10, random_state=cfg.random_state)
                kmeans.fit(train_city_coords_arr)

        self.state_ = _FittedState(
            train_start_date=pd.Timestamp(date_dt.min()),
            train_end_date=pd.Timestamp(date_dt.max()),
            weight_global_median=w_global,
            weight_by_eq_median={str(k): float(v) for k, v in w_by_eq.items()},
            market_global_median=mkt_global,
            market_by_dow_median={int(k): float(v) for k, v in mkt_by_dow.items()},
            city_coords=city_coords,
            kmeans=kmeans,
            city_pickup_te={str(k): float(v) for k, v in map_pick_te.items()},
            city_delivery_te={str(k): float(v) for k, v in map_deliv_te.items()},
            route_te={k: float(v) for k, v in map_route_te.items()},
            undirected_route_te={k: float(v) for k, v in map_undir_te.items()},
            route_count={k: int(v) for k, v in route_counts.items()},
            route_mean_dist={k: float(v) for k, v in route_mean_dist.items()},
            city_rpm_res={str(k): float(v) for k, v in city_rpm_res.items()},
            train_city_names=train_city_names,
            train_city_coords_arr=train_city_coords_arr,
            train_city_res_arr=train_city_res_arr,
        )

        # Build feature matrix using OOF encodings on training rows
        return self._build_features(
            df,
            is_train=True,
            oof_overrides={
                "pickup_oof_rpm_res": oof_pick_te,
                "delivery_oof_rpm_res": oof_deliv_te,
                "route_oof_rpm_res": oof_route_te,
                "undirected_route_oof_rpm_res": oof_undir_te,
            },
        )

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform validation/inference data using training-fitted state."""
        if self.state_ is None:
            raise RuntimeError("FreightFeaturePipeline must be fitted before calling transform().")
        self._validate_input_columns(df)
        return self._build_features(df, is_train=False, oof_overrides=None)

    def _build_features(
        self,
        df: pd.DataFrame,
        is_train: bool,
        oof_overrides: dict[str, np.ndarray] | None,
    ) -> pd.DataFrame:
        assert self.state_ is not None
        st = self.state_
        cfg = self.config
        n = len(df)
        cols: dict[str, Any] = {}

        date_dt = df["date_dt"] if "date_dt" in df.columns else pd.to_datetime(df["date"], errors="raise")
        pick_str = df["pickup"].astype(str)
        deliv_str = df["delivery"].astype(str)
        eq_str = df["equipment"].astype(str)
        dist = df["distance"].to_numpy(dtype=np.float32)

        # --- 1. Distance features ---
        safe_dist = np.maximum(dist, np.float32(1.0))
        log_dist = np.log1p(safe_dist).astype(np.float32)
        sqrt_dist = np.sqrt(safe_dist).astype(np.float32)
        inv_dist = (np.float32(1.0) / safe_dist).astype(np.float32)
        cols["distance"] = dist
        cols["log_distance"] = log_dist
        cols["sqrt_distance"] = sqrt_dist
        cols["inv_distance"] = inv_dist
        cols["is_min_distance_floor"] = (dist <= np.float32(70.0)).astype(np.float32)

        # --- 2. Weight features (preserve original vs abs_weight ablation) ---
        w_raw = df["weight"].to_numpy(dtype=np.float32)
        w_is_na = np.isnan(w_raw).astype(np.float32)
        cols["weight_is_missing"] = w_is_na

        eq_med_fill = eq_str.map(st.weight_by_eq_median).fillna(st.weight_global_median).to_numpy(dtype=np.float32)
        if cfg.use_abs_weight:
            w_clean = np.abs(w_raw)
            cols["is_negative_weight"] = ((~np.isnan(w_raw)) & (w_raw < 0)).astype(np.float32)
            cols["is_weight_clamped_max"] = ((~np.isnan(w_clean)) & (w_clean >= 47500.0)).astype(np.float32)
            cols["is_weight_clamped_min"] = ((~np.isnan(w_clean)) & (w_clean <= 5000.0)).astype(np.float32)
            w_imp = np.where(np.isnan(w_clean), eq_med_fill, w_clean).astype(np.float32)
            cols["abs_weight_imp"] = w_imp
            cols["log_abs_weight"] = np.log1p(np.maximum(w_imp, np.float32(0.0))).astype(np.float32)
            cols["weight_per_mile"] = (w_imp / safe_dist).astype(np.float32)
        else:
            w_imp = np.where(np.isnan(w_raw), eq_med_fill, w_raw).astype(np.float32)
            cols["weight_raw_imp"] = w_imp
            cols["weight_per_mile"] = (w_imp / safe_dist).astype(np.float32)

        # --- 3. Equipment indicators & Equipment x Distance/Weight interactions ---
        is_dry_van = (eq_str == "Dry Van").to_numpy(dtype=np.float32)
        is_flatbed = (eq_str == "Flatbed").to_numpy(dtype=np.float32)
        is_reefer = (eq_str == "Reefer").to_numpy(dtype=np.float32)
        cols["eq_dry_van"] = is_dry_van
        cols["eq_flatbed"] = is_flatbed
        cols["eq_reefer"] = is_reefer

        w_scaled = (w_imp / np.float32(10000.0)).astype(np.float32)
        cols["eq_flatbed_x_log_dist"] = (is_flatbed * log_dist).astype(np.float32)
        cols["eq_reefer_x_log_dist"] = (is_reefer * log_dist).astype(np.float32)
        cols["eq_flatbed_x_inv_dist"] = (is_flatbed * inv_dist).astype(np.float32)
        cols["eq_reefer_x_inv_dist"] = (is_reefer * inv_dist).astype(np.float32)
        cols["eq_flatbed_x_weight"] = (is_flatbed * w_scaled).astype(np.float32)
        cols["eq_reefer_x_weight"] = (is_reefer * w_scaled).astype(np.float32)
        cols["log_dist_x_weight"] = (log_dist * w_scaled).astype(np.float32)

        # --- 4. Date & Temporal features ---
        dow = date_dt.dt.dayofweek.to_numpy(dtype=np.float32)
        dom = date_dt.dt.day.to_numpy(dtype=np.float32)
        doy = date_dt.dt.dayofyear.to_numpy(dtype=np.float32)

        cols["day_of_week"] = dow
        cols["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0).astype(np.float32)
        cols["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0).astype(np.float32)
        cols["is_weekend"] = (dow >= 5.0).astype(np.float32)
        cols["day_of_month"] = dom
        cols["dom_sin"] = np.sin(2.0 * np.pi * (dom - 1.0) / 31.0).astype(np.float32)
        cols["dom_cos"] = np.cos(2.0 * np.pi * (dom - 1.0) / 31.0).astype(np.float32)
        cols["is_month_start"] = (dom <= 3.0).astype(np.float32)
        cols["is_month_end"] = (dom >= 28.0).astype(np.float32)

        if cfg.include_holiday_features:
            holiday_set = set(US_HOLIDAYS_2025.date)
            holiday_win_set = set()
            for h in US_HOLIDAYS_2025:
                for delta in (-1, 0, 1):
                    holiday_win_set.add((h + pd.Timedelta(days=delta)).date())
            dates_only = date_dt.dt.date
            cols["is_us_holiday"] = dates_only.isin(holiday_set).to_numpy(dtype=np.float32)
            cols["is_holiday_window"] = dates_only.isin(holiday_win_set).to_numpy(dtype=np.float32)

        if cfg.date_mode in ("harmonics", "linear_trend", "piecewise_trend"):
            cols["doy_sin"] = np.sin(2.0 * np.pi * doy / 365.25).astype(np.float32)
            cols["doy_cos"] = np.cos(2.0 * np.pi * doy / 365.25).astype(np.float32)
            cols["doy_sin2"] = np.sin(4.0 * np.pi * doy / 365.25).astype(np.float32)
            cols["doy_cos2"] = np.cos(4.0 * np.pi * doy / 365.25).astype(np.float32)

        days_since_start = ((date_dt - st.train_start_date).dt.days.to_numpy(dtype=np.float32))
        if cfg.date_mode == "linear_trend":
            cols["time_trend_years"] = (days_since_start / np.float32(365.25)).astype(np.float32)
        elif cfg.date_mode == "piecewise_trend":
            max_tr_days = float((st.train_end_date - st.train_start_date).days)
            cols["time_log_months"] = np.log1p(np.maximum(days_since_start, 0.0) / 30.4375).astype(np.float32)
            cols["time_clipped_years"] = (np.clip(days_since_start, 0.0, max_tr_days) / 365.25).astype(np.float32)

        # --- 5. Route & City OOF Encodings ---
        route_keys = list(zip(pick_str, deliv_str))
        undir_keys = [tuple(sorted((p, d))) for p, d in route_keys]
        if cfg.use_oof_route_encoding:
            if is_train and oof_overrides is not None:
                cols["pickup_oof_rpm_res"] = oof_overrides["pickup_oof_rpm_res"]
                cols["delivery_oof_rpm_res"] = oof_overrides["delivery_oof_rpm_res"]
                cols["route_oof_rpm_res"] = oof_overrides["route_oof_rpm_res"]
                cols["undirected_route_oof_rpm_res"] = oof_overrides["undirected_route_oof_rpm_res"]
            else:
                cols["pickup_oof_rpm_res"] = pick_str.map(st.city_pickup_te).fillna(0.0).to_numpy(dtype=np.float32)
                cols["delivery_oof_rpm_res"] = deliv_str.map(st.city_delivery_te).fillna(0.0).to_numpy(dtype=np.float32)
                cols["route_oof_rpm_res"] = np.array([st.route_te.get(k, 0.0) for k in route_keys], dtype=np.float32)
                cols["undirected_route_oof_rpm_res"] = np.array(
                    [st.undirected_route_te.get(k, 0.0) for k in undir_keys], dtype=np.float32
                )

        cols["route_train_count_log"] = np.log1p(
            np.array([st.route_count.get(k, 0) for k in route_keys], dtype=np.float32)
        ).astype(np.float32)
        route_hist_dist = np.array([st.route_mean_dist.get(k, np.nan) for k in route_keys], dtype=np.float32)

        # --- 6. Coordinate & Spatial Features (Track A full, or optional lookup in common) ---
        eff_spatial = "none" if not cfg.use_spatial_features else cfg.spatial_mode
        use_coords = False
        if cfg.schema == "full" and eff_spatial != "none":
            p_lat = df["pickup_lat"].to_numpy(dtype=np.float32)
            p_lon = df["pickup_lon"].to_numpy(dtype=np.float32)
            d_lat = df["delivery_lat"].to_numpy(dtype=np.float32)
            d_lon = df["delivery_lon"].to_numpy(dtype=np.float32)
            use_coords = True
        elif cfg.schema == "common" and cfg.use_known_city_coords_in_common and eff_spatial != "none" and st.city_coords:
            p_coords = [st.city_coords.get(c, (np.nan, np.nan)) for c in pick_str]
            d_coords = [st.city_coords.get(c, (np.nan, np.nan)) for c in deliv_str]
            p_lat = np.array([c[0] for c in p_coords], dtype=np.float32)
            p_lon = np.array([c[1] for c in p_coords], dtype=np.float32)
            d_lat = np.array([c[0] for c in d_coords], dtype=np.float32)
            d_lon = np.array([c[1] for c in d_coords], dtype=np.float32)
            use_coords = True

        if use_coords:
            hav = haversine_miles(p_lat, p_lon, d_lat, d_lon)
            cols["pickup_lat"] = p_lat
            cols["pickup_lon"] = p_lon
            cols["delivery_lat"] = d_lat
            cols["delivery_lon"] = d_lon
            cols["haversine_miles"] = hav

            # Fallback for route expected distance when route is unseen
            expected_route_dist = np.where(np.isnan(route_hist_dist), hav * np.float32(1.182), route_hist_dist)
            cols["route_dist_diff"] = (dist - expected_route_dist).astype(np.float32)

            if eff_spatial == "all":
                lat_diff = (d_lat - p_lat).astype(np.float32)
                lon_diff = (d_lon - p_lon).astype(np.float32)
                b_sin, b_cos = compute_bearing_sin_cos(p_lat, p_lon, d_lat, d_lon)
                safe_hav = np.maximum(hav, np.float32(5.0))

                cols["lat_diff"] = lat_diff
                cols["lon_diff"] = lon_diff
                cols["abs_lat_diff"] = np.abs(lat_diff).astype(np.float32)
                cols["abs_lon_diff"] = np.abs(lon_diff).astype(np.float32)
                cols["route_mid_lat"] = (np.float32(0.5) * (p_lat + d_lat)).astype(np.float32)
                cols["route_mid_lon"] = (np.float32(0.5) * (p_lon + d_lon)).astype(np.float32)
                cols["circuity_ratio"] = np.clip(safe_dist / safe_hav, 1.0, 20.0).astype(np.float32)
                cols["detour_miles"] = (dist - hav).astype(np.float32)
                cols["bearing_sin"] = b_sin
                cols["bearing_cos"] = b_cos

                if st.kmeans is not None:
                    p_valid = np.isfinite(p_lat) & np.isfinite(p_lon)
                    d_valid = np.isfinite(d_lat) & np.isfinite(d_lon)
                    p_cl = np.full(n, -1, dtype=np.int32)
                    d_cl = np.full(n, -1, dtype=np.int32)
                    if p_valid.any():
                        p_cl[p_valid] = st.kmeans.predict(np.column_stack([p_lat[p_valid], p_lon[p_valid]]).astype(np.float64))
                    if d_valid.any():
                        d_cl[d_valid] = st.kmeans.predict(np.column_stack([d_lat[d_valid], d_lon[d_valid]]).astype(np.float64))
                    cols["pickup_geo_cluster"] = pd.Series(
                        [f"C{c}" if c >= 0 else "C_UNK" for c in p_cl], index=df.index, dtype="category"
                    )
                    cols["delivery_geo_cluster"] = pd.Series(
                        [f"C{c}" if c >= 0 else "C_UNK" for c in d_cl], index=df.index, dtype="category"
                    )

            # Spatial K-NN residual priors (strictly excluding self-city for zero-shot parity)
            cols["knn_pickup_rpm_res"] = self._knn_spatial_prior(
                p_lat,
                p_lon,
                pick_str.to_numpy(),
                st.train_city_names,
                st.train_city_coords_arr,
                st.train_city_res_arr,
                k=cfg.knn_neighbors,
                exclude_self_city=True,
            )
            cols["knn_delivery_rpm_res"] = self._knn_spatial_prior(
                d_lat,
                d_lon,
                deliv_str.to_numpy(),
                st.train_city_names,
                st.train_city_coords_arr,
                st.train_city_res_arr,
                k=cfg.knn_neighbors,
                exclude_self_city=True,
            )
        else:
            expected_route_dist = np.where(np.isnan(route_hist_dist), dist, route_hist_dist)
            cols["route_dist_diff"] = (dist - expected_route_dist).astype(np.float32)

        # --- 7. Market Index (Full schema only) ---
        if cfg.schema == "full":
            mkt_raw = df["market_index"].to_numpy(dtype=np.float32)
            mkt_na = np.isnan(mkt_raw).astype(np.float32)
            dow_int = date_dt.dt.dayofweek
            mkt_fill = dow_int.map(st.market_by_dow_median).fillna(st.market_global_median).to_numpy(dtype=np.float32)
            mkt_imp = np.where(np.isnan(mkt_raw), mkt_fill, mkt_raw).astype(np.float32)

            cols["market_index_is_missing"] = mkt_na
            cols["market_index_imp"] = mkt_imp
            cols["market_index_dev_from_1"] = (mkt_imp - np.float32(1.0)).astype(np.float32)
            cols["market_index_x_flatbed"] = (mkt_imp * is_flatbed).astype(np.float32)
            cols["market_index_x_reefer"] = (mkt_imp * is_reefer).astype(np.float32)
            cols["market_index_x_log_dist"] = (mkt_imp * log_dist).astype(np.float32)

        # --- 8. Optional Quote Signal (Ablation Only — Excluded by Default) ---
        if cfg.include_quote_signal:
            qs = df["quote_signal"].to_numpy(dtype=np.float32)
            cols["quote_signal"] = qs
            cols["quote_signal_x_distance"] = (qs * dist).astype(np.float32)

        # --- 9. Categorical Identity Columns (used natively by LightGBM/CatBoost/Ridge OHE) ---
        cols["equipment"] = eq_str.astype("category")
        cols["pickup"] = pick_str.astype("category")
        cols["delivery"] = deliv_str.astype("category")

        out_df = pd.DataFrame(cols, index=df.index)
        cat_candidates = [
            "equipment",
            "pickup",
            "delivery",
            "pickup_geo_cluster",
            "delivery_geo_cluster",
        ]
        self.categorical_columns_ = [c for c in cat_candidates if c in out_df.columns]
        self.numeric_columns_ = [c for c in out_df.columns if c not in self.categorical_columns_]
        return out_df
