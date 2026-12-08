# H2-Grid India: Master Model Benchmarking & 6-Fold Seasonal Evaluation Engine
# Compiles head-to-head metrics (R2, RMSE, MAE, MAPE) across SARIMA, BiLSTM, LightGBM, and Quantile P50.
# Runs 6-fold expanding-window walk-forward CV across Indian monsoon, winter, and summer transitions.
# Identifies the champion model per hub and exports unified leaderboard CSV and master JSON reports.

import json
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.models.cross_val import (
    HUBS,
    extract_X_y,
    get_seasonal_expanding_folds,
    load_hub_data,
    train_test_split_timeseries,
)

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent.parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"

MODEL_SPECS = [
    ("SARIMA (Tier 1)", "sarima", "y_pred_sarima"),
    ("BiLSTM (Tier 2)", "bilstm", "y_pred_bilstm"),
    ("LightGBM (Tier 3)", "lightgbm", "y_pred_lightgbm"),
    ("Quantile P50 (Tier 4)", "quantile", "p50"),
]

SEASONS_2023 = {
    "Winter (Jan-Feb)": (1, 2),
    "Summer (Mar-May)": (3, 5),
    "SW Monsoon (Jun-Sep)": (6, 9),
    "Post-Monsoon (Oct-Dec)": (10, 12),
}


@dataclass
class UnifiedMetricRow:
    """Standardized evaluation row for head-to-head model comparison."""
    hub_id: str
    model_name: str
    tier_key: str
    eval_hours: int
    r2_overall: float
    rmse_overall: float
    mae_overall: float
    r2_daytime: float
    rmse_daytime: float
    mae_daytime: float
    active_mape_pct: float


def compute_unified_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    daytime_threshold: float = 5.0,
    mape_threshold: float = 50.0,
) -> Dict[str, float]:
    """
    Computes R2, RMSE, MAE (overall & daytime) and Active MAPE (GHI > 50 W/m2).
    """
    rmse_ov = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae_ov = float(mean_absolute_error(y_true, y_pred))
    r2_ov = float(r2_score(y_true, y_pred))

    day_mask = y_true > daytime_threshold
    if day_mask.sum() > 0:
        rmse_day = float(np.sqrt(mean_squared_error(y_true[day_mask], y_pred[day_mask])))
        mae_day = float(mean_absolute_error(y_true[day_mask], y_pred[day_mask]))
        r2_day = float(r2_score(y_true[day_mask], y_pred[day_mask]))
    else:
        rmse_day, mae_day, r2_day = rmse_ov, mae_ov, r2_ov

    active_mask = y_true > mape_threshold
    if active_mask.sum() > 0:
        active_mape = float(
            np.mean(np.abs(y_true[active_mask] - y_pred[active_mask]) / y_true[active_mask]) * 100.0
        )
    else:
        active_mape = 0.0

    return {
        "r2_overall": round(r2_ov, 4),
        "rmse_overall": round(rmse_ov, 2),
        "mae_overall": round(mae_ov, 2),
        "r2_daytime": round(r2_day, 4),
        "rmse_daytime": round(rmse_day, 2),
        "mae_daytime": round(mae_day, 2),
        "active_mape_pct": round(active_mape, 2),
    }


def load_aligned_predictions(hub_id: str) -> Tuple[pd.DatetimeIndex, Dict[str, pd.DataFrame]]:
    """
    Loads saved 2023 test predictions for all 4 tiers and aligns them on the exact
    common timestamp index (8,736 hours due to BiLSTM's 24-hour sequence lookback).
    """
    dfs: Dict[str, pd.DataFrame] = {}
    common_index = None

    for _, tier_key, _ in MODEL_SPECS:
        pred_path = PROCESSED_DIR / f"{hub_id}_{tier_key}_preds.parquet"
        if not pred_path.exists():
            raise FileNotFoundError(
                f"Missing predictions for {hub_id}/{tier_key} at {pred_path}. Run subphases 3.2-3.5 first."
            )
        df = pd.read_parquet(pred_path)
        dfs[tier_key] = df
        common_index = df.index if common_index is None else common_index.intersection(df.index)

    return common_index, dfs


def build_holdout_leaderboard() -> Tuple[pd.DataFrame, Dict[str, Dict], Dict[str, List[Dict]]]:
    """
    Evaluates all 4 model tiers on identical 2023 holdout timestamps across all 4 hubs,
    computes seasonal breakdowns, and selects the champion model per hub.
    """
    rows: List[Dict] = []
    champions: Dict[str, Dict] = {}
    seasonal_2023: Dict[str, List[Dict]] = {}

    for hub in HUBS:
        common_idx, dfs = load_aligned_predictions(hub)
        hub_rows: List[Dict] = []
        seasonal_2023[hub] = []

        for model_name, tier_key, pred_col in MODEL_SPECS:
            df_aligned = dfs[tier_key].loc[common_idx]
            y_true = df_aligned["y_true"].to_numpy()
            y_pred = df_aligned[pred_col].to_numpy()

            metrics = compute_unified_metrics(y_true, y_pred)
            row = asdict(
                UnifiedMetricRow(
                    hub_id=hub,
                    model_name=model_name,
                    tier_key=tier_key,
                    eval_hours=len(common_idx),
                    **metrics,
                )
            )
            rows.append(row)
            hub_rows.append(row)

            # 2023 Holdout seasonal breakdown
            months = common_idx.month
            for season_label, (m_start, m_end) in SEASONS_2023.items():
                mask = (months >= m_start) & (months <= m_end)
                if mask.sum() > 0:
                    s_metrics = compute_unified_metrics(y_true[mask], y_pred[mask])
                    seasonal_2023[hub].append(
                        {
                            "hub_id": hub,
                            "season": season_label,
                            "model_name": model_name,
                            **s_metrics,
                        }
                    )

        # Select champion based on lowest Daytime RMSE (highest Daytime R2 tie-breaker)
        winner = min(hub_rows, key=lambda r: (r["rmse_daytime"], -r["r2_daytime"]))
        champions[hub] = {
            "champion_model": winner["model_name"],
            "tier_key": winner["tier_key"],
            "r2_daytime": winner["r2_daytime"],
            "rmse_daytime": winner["rmse_daytime"],
            "mae_daytime": winner["mae_daytime"],
            "active_mape_pct": winner["active_mape_pct"],
        }

    leaderboard_df = pd.DataFrame(rows)
    return leaderboard_df, champions, seasonal_2023


def run_six_fold_seasonal_cv() -> pd.DataFrame:
    """
    Executes 6-fold expanding-window walk-forward CV across 2019-2022 training history,
    comparing Tier 1 (SARIMA) vs Tier 3 (LightGBM) across monsoon, winter, and summer folds.
    """
    cv_rows: List[Dict] = []

    for hub in HUBS:
        print(f"\n>>> Running 6-Fold Seasonal Walk-Forward CV on Hub: {hub.upper()}...")
        df = load_hub_data(hub, scaled=False)
        df_train, _ = train_test_split_timeseries(df)
        folds = get_seasonal_expanding_folds(df_train)

        for f in folds:
            tr_df = df_train.loc[f.train_start : f.train_end]
            val_df = df_train.loc[f.val_start : f.val_end]
            X_tr, y_tr = extract_X_y(tr_df)
            X_val, y_val = extract_X_y(val_df)

            # 1. LightGBM (Tier 3)
            m_lgb = lgb.LGBMRegressor(
                n_estimators=400,
                learning_rate=0.04,
                num_leaves=31,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                n_jobs=-1,
                verbose=-1,
            )
            m_lgb.fit(X_tr, y_tr)
            p_lgb = np.clip(m_lgb.predict(X_val), 0.0, None)
            p_lgb[X_val["solar_elevation"] <= 0.0] = 0.0
            lgb_metrics = compute_unified_metrics(y_val.to_numpy(), p_lgb)

            # 2. SARIMA (Tier 1) - recent 8,760 hrs for fast Kalman state-space convergence
            y_sar_tr = y_tr.iloc[-8760:]
            m_sar = SARIMAX(
                y_sar_tr,
                order=(1, 0, 0),
                seasonal_order=(1, 1, 0, 24),
                enforce_stationarity=False,
                enforce_invertibility=False,
            ).fit(disp=False, maxiter=20)
            p_sar = np.clip(m_sar.apply(y_val).fittedvalues.to_numpy(), 0.0, None)
            p_sar[X_val["solar_elevation"] <= 0.0] = 0.0
            sar_metrics = compute_unified_metrics(y_val.to_numpy(), p_sar)

            cv_rows.append(
                {
                    "hub_id": hub,
                    "fold_index": f.fold_index,
                    "fold_name": f.name,
                    "train_hours": f.train_size,
                    "val_hours": f.val_size,
                    "sarima_day_r2": sar_metrics["r2_daytime"],
                    "sarima_day_rmse": sar_metrics["rmse_daytime"],
                    "sarima_active_mape": sar_metrics["active_mape_pct"],
                    "lightgbm_day_r2": lgb_metrics["r2_daytime"],
                    "lightgbm_day_rmse": lgb_metrics["rmse_daytime"],
                    "lightgbm_active_mape": lgb_metrics["active_mape_pct"],
                }
            )
            print(
                f"    {f.name:<36} | SARIMA Day R2={sar_metrics['r2_daytime']:.4f} (RMSE={sar_metrics['rmse_daytime']:.1f})"
                f" | LightGBM Day R2={lgb_metrics['r2_daytime']:.4f} (RMSE={lgb_metrics['rmse_daytime']:.1f})"
            )

    return pd.DataFrame(cv_rows)


def run_master_benchmark() -> Dict:
    """
    Runs the complete Subphase 3.6 Comparative Model Benchmarking & Statistical Evaluation
    and writes master artifacts to data/processed/.
    """
    t0 = time.time()
    print("=" * 94)
    print("H2-Grid India: Subphase 3.6 Master Model Benchmarking & 6-Fold Seasonal Evaluation")
    print("=" * 94)

    # Part A: Unified 2023 Holdout Leaderboard (All 4 Models)
    leaderboard_df, champions, seasonal_2023 = build_holdout_leaderboard()
    leaderboard_csv = PROCESSED_DIR / "model_leaderboard.csv"
    leaderboard_df.to_csv(leaderboard_csv, index=False)

    print("\n>>> [PART A] 2023 HOLDOUT TEST LEADERBOARD (Aligned 8,736 Hours per Hub)")
    print("-" * 94)
    print(f"{'Hub':<15} | {'Model':<21} | {'Ov R2':<7} | {'Day R2':<7} | {'Day RMSE':<9} | {'Day MAE':<8} | {'Active MAPE':<11}")
    print("-" * 94)
    for _, r in leaderboard_df.iterrows():
        print(
            f"{r['hub_id'].capitalize():<15} | {r['model_name']:<21} | "
            f"{r['r2_overall']:<7.4f} | {r['r2_daytime']:<7.4f} | "
            f"{r['rmse_daytime']:<9.2f} | {r['mae_daytime']:<8.2f} | {r['active_mape_pct']:<9.2f}%"
        )
    print("-" * 94)

    print("\n>>> CHAMPION MODEL PER RENEWABLE HUB (Selected by Lowest Daytime RMSE)")
    for hub, info in champions.items():
        print(
            f"  * {hub.capitalize():<15} -> {info['champion_model']:<22} "
            f"(Day R2={info['r2_daytime']:.4f}, RMSE={info['rmse_daytime']:.2f} W/m2, MAPE={info['active_mape_pct']:.2f}%)"
        )

    # Part B: 6-Fold Seasonal Walk-Forward CV (2019-2022)
    print("\n" + "=" * 94)
    print(">>> [PART B] 6-FOLD EXPANDING-WINDOW SEASONAL CROSS-VALIDATION (2019-2022)")
    print("=" * 94)
    cv_df = run_six_fold_seasonal_cv()
    cv_csv = PROCESSED_DIR / "seasonal_cv_results.csv"
    cv_df.to_csv(cv_csv, index=False)

    # Compute average 6-fold summary per hub
    cv_summary = {}
    print("\n>>> 6-FOLD SEASONAL AVERAGE SUMMARY")
    print("-" * 86)
    print(f"{'Hub':<15} | {'SARIMA Avg Day R2':<17} | {'LGBM Avg Day R2':<15} | {'LGBM RMSE Gain':<15}")
    print("-" * 86)
    for hub in HUBS:
        sub = cv_df[cv_df["hub_id"] == hub]
        sar_r2 = float(sub["sarima_day_r2"].mean())
        lgb_r2 = float(sub["lightgbm_day_r2"].mean())
        sar_rmse = float(sub["sarima_day_rmse"].mean())
        lgb_rmse = float(sub["lightgbm_day_rmse"].mean())
        gain_pct = ((sar_rmse - lgb_rmse) / sar_rmse) * 100.0 if sar_rmse > 0 else 0.0
        cv_summary[hub] = {
            "sarima_mean_day_r2": round(sar_r2, 4),
            "sarima_mean_day_rmse": round(sar_rmse, 2),
            "lightgbm_mean_day_r2": round(lgb_r2, 4),
            "lightgbm_mean_day_rmse": round(lgb_rmse, 2),
            "rmse_reduction_pct": round(gain_pct, 2),
        }
        print(
            f"{hub.capitalize():<15} | {sar_r2:<17.4f} | {lgb_r2:<15.4f} | -{gain_pct:.2f}% error"
        )
    print("-" * 86)

    # Build master JSON report
    total_time = round(time.time() - t0, 2)
    master_report = {
        "generated_at_utc": pd.Timestamp.utcnow().isoformat(),
        "total_benchmark_time_sec": total_time,
        "champions_by_hub": champions,
        "holdout_leaderboard_2023": leaderboard_df.to_dict(orient="records"),
        "six_fold_cv_summary": cv_summary,
        "six_fold_cv_details": cv_df.to_dict(orient="records"),
        "seasonal_2023_breakdown": seasonal_2023,
    }

    report_path = PROCESSED_DIR / "master_benchmark_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(master_report, f, indent=2)

    print(f"\n[SUCCESS] Subphase 3.6 completed in {total_time:.1f}s!")
    print(f"  - Leaderboard CSV:  {leaderboard_csv}")
    print(f"  - 6-Fold CV CSV:    {cv_csv}")
    print(f"  - Master Report:    {report_path}")
    return master_report


if __name__ == "__main__":
    run_master_benchmark()
