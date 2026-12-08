# H2-Grid India: Tier 4 Probabilistic Forecasting — Quantile Loss (P10/P50/P90) Engine
# Trains LightGBM quantile regressors (alpha=0.10, 0.50, 0.90) using pinball loss minimization.
# Generates calibrated P10 (worst-case), P50 (median), and P90 (best-case) irradiance bands.
# Evaluates prediction interval coverage (PICP), interval width, pinball loss, and P50 accuracy.

import json
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_pinball_loss,
    mean_squared_error,
    r2_score,
)

from src.models.cross_val import HUBS, get_tabular_splits

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent.parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
QUANTILES = {"p10": 0.10, "p50": 0.50, "p90": 0.90}


@dataclass
class QuantileMetrics:
    """Evaluation metrics for probabilistic P10/P50/P90 quantile forecasting."""
    hub_id: str
    model_type: str
    r2_p50_overall: float
    rmse_p50_overall: float
    mae_p50_overall: float
    r2_p50_daytime: float
    rmse_p50_daytime: float
    mae_p50_daytime: float
    picp_overall_pct: float
    picp_daytime_pct: float
    mean_width_daytime_wm2: float
    pinball_p10: float
    pinball_p50: float
    pinball_p90: float
    mean_pinball_loss: float
    train_time_sec: float
    eval_time_sec: float
    test_hours: int
    daytime_hours: int


def train_quantile_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    quantiles: Dict[str, float] = QUANTILES,
    n_estimators: int = 1000,
    learning_rate: float = 0.03,
    num_leaves: int = 31,
    subsample: float = 0.8,
    colsample_bytree: float = 0.8,
    stopping_rounds: int = 40,
    random_state: int = 42,
) -> Tuple[Dict[str, lgb.LGBMRegressor], float]:
    """
    Trains separate LightGBM models for each quantile level using pinball loss.

    Returns:
        (models_dict, total_train_time_seconds)
    """
    t0 = time.time()
    models: Dict[str, lgb.LGBMRegressor] = {}

    for label, alpha in quantiles.items():
        model = lgb.LGBMRegressor(
            objective="quantile",
            alpha=alpha,
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            num_leaves=num_leaves,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            random_state=random_state,
            n_jobs=-1,
            verbose=-1,
        )
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[
                lgb.early_stopping(stopping_rounds=stopping_rounds, verbose=False),
                lgb.log_evaluation(period=0),
            ],
        )
        models[label] = model

    train_time = time.time() - t0
    return models, train_time


def predict_quantiles(
    models: Dict[str, lgb.LGBMRegressor],
    X_test: pd.DataFrame,
    solar_elevation: Optional[pd.Series] = None,
) -> Tuple[Dict[str, np.ndarray], float]:
    """
    Generates P10, P50, P90 irradiance forecasts with non-crossing enforcement
    and nocturnal zero-clipping.
    """
    t0 = time.time()
    raw_preds: List[np.ndarray] = []

    for label in ("p10", "p50", "p90"):
        pred = np.clip(models[label].predict(X_test), 0.0, None)
        if solar_elevation is not None:
            pred[solar_elevation <= 0.0] = 0.0
        raw_preds.append(pred)

    # Sort across quantile axis to guarantee physical ordering: P10 <= P50 <= P90
    stacked = np.vstack(raw_preds)
    stacked.sort(axis=0)

    quantile_preds = {
        "p10": stacked[0],
        "p50": stacked[1],
        "p90": stacked[2],
    }
    eval_time = time.time() - t0
    return quantile_preds, eval_time


def evaluate_quantile_predictions(
    y_true: pd.Series,
    quantile_preds: Dict[str, np.ndarray],
    daytime_threshold: float = 5.0,
) -> Dict[str, float]:
    """
    Computes P50 deterministic accuracy, 80% interval coverage (PICP),
    daytime interval sharpness (width), and pinball losses.
    """
    y_arr = y_true.to_numpy()
    p10 = quantile_preds["p10"]
    p50 = quantile_preds["p50"]
    p90 = quantile_preds["p90"]

    rmse_ov = float(np.sqrt(mean_squared_error(y_arr, p50)))
    mae_ov = float(mean_absolute_error(y_arr, p50))
    r2_ov = float(r2_score(y_arr, p50))
    picp_ov = float(np.mean((y_arr >= p10) & (y_arr <= p90)) * 100.0)

    day_mask = y_arr > daytime_threshold
    if day_mask.sum() > 0:
        rmse_day = float(np.sqrt(mean_squared_error(y_arr[day_mask], p50[day_mask])))
        mae_day = float(mean_absolute_error(y_arr[day_mask], p50[day_mask]))
        r2_day = float(r2_score(y_arr[day_mask], p50[day_mask]))
        picp_day = float(np.mean((y_arr[day_mask] >= p10[day_mask]) & (y_arr[day_mask] <= p90[day_mask])) * 100.0)
        width_day = float(np.mean(p90[day_mask] - p10[day_mask]))
    else:
        rmse_day, mae_day, r2_day = rmse_ov, mae_ov, r2_ov
        picp_day = picp_ov
        width_day = float(np.mean(p90 - p10))

    pb_10 = float(mean_pinball_loss(y_arr, p10, alpha=0.10))
    pb_50 = float(mean_pinball_loss(y_arr, p50, alpha=0.50))
    pb_90 = float(mean_pinball_loss(y_arr, p90, alpha=0.90))
    pb_mean = (pb_10 + pb_50 + pb_90) / 3.0

    return {
        "r2_p50_overall": round(r2_ov, 4),
        "rmse_p50_overall": round(rmse_ov, 2),
        "mae_p50_overall": round(mae_ov, 2),
        "r2_p50_daytime": round(r2_day, 4),
        "rmse_p50_daytime": round(rmse_day, 2),
        "mae_p50_daytime": round(mae_day, 2),
        "picp_overall_pct": round(picp_ov, 2),
        "picp_daytime_pct": round(picp_day, 2),
        "mean_width_daytime_wm2": round(width_day, 2),
        "pinball_p10": round(pb_10, 2),
        "pinball_p50": round(pb_50, 2),
        "pinball_p90": round(pb_90, 2),
        "mean_pinball_loss": round(pb_mean, 2),
        "test_hours": int(len(y_true)),
        "daytime_hours": int(day_mask.sum()),
    }


def run_quantile_benchmark(
    hub_id: str,
    val_hours: int = 4000,
    save_results: bool = True,
) -> Tuple[QuantileMetrics, Dict[str, np.ndarray]]:
    """Executes the full probabilistic P10/P50/P90 quantile benchmark for a hub."""
    hub_id = hub_id.lower().strip()
    X_tr, y_tr, X_te, y_te, _, df_te = get_tabular_splits(hub_id, scaled=False)

    X_train, y_train = X_tr.iloc[:-val_hours], y_tr.iloc[:-val_hours]
    X_val, y_val = X_tr.iloc[-val_hours:], y_tr.iloc[-val_hours:]

    models, train_time = train_quantile_models(X_train, y_train, X_val, y_val)

    elev_test = X_te["solar_elevation"] if "solar_elevation" in X_te.columns else None
    q_preds, eval_time = predict_quantiles(models, X_te, solar_elevation=elev_test)
    scores = evaluate_quantile_predictions(y_te, q_preds)

    metrics = QuantileMetrics(
        hub_id=hub_id,
        model_type="LightGBM Quantile Regression (P10/P50/P90 Pinball Loss)",
        r2_p50_overall=scores["r2_p50_overall"],
        rmse_p50_overall=scores["rmse_p50_overall"],
        mae_p50_overall=scores["mae_p50_overall"],
        r2_p50_daytime=scores["r2_p50_daytime"],
        rmse_p50_daytime=scores["rmse_p50_daytime"],
        mae_p50_daytime=scores["mae_p50_daytime"],
        picp_overall_pct=scores["picp_overall_pct"],
        picp_daytime_pct=scores["picp_daytime_pct"],
        mean_width_daytime_wm2=scores["mean_width_daytime_wm2"],
        pinball_p10=scores["pinball_p10"],
        pinball_p50=scores["pinball_p50"],
        pinball_p90=scores["pinball_p90"],
        mean_pinball_loss=scores["mean_pinball_loss"],
        train_time_sec=round(train_time, 2),
        eval_time_sec=round(eval_time, 2),
        test_hours=scores["test_hours"],
        daytime_hours=scores["daytime_hours"],
    )

    if save_results:
        model_path = PROCESSED_DIR / f"{hub_id}_quantile_models.joblib"
        joblib.dump(models, model_path)

        metrics_file = PROCESSED_DIR / f"{hub_id}_quantile_metrics.json"
        with open(metrics_file, "w", encoding="utf-8") as f:
            json.dump(asdict(metrics), f, indent=2)

        preds_df = pd.DataFrame(
            {
                "y_true": y_te,
                "p10": q_preds["p10"],
                "p50": q_preds["p50"],
                "p90": q_preds["p90"],
            },
            index=df_te.index,
        )
        preds_file = PROCESSED_DIR / f"{hub_id}_quantile_preds.parquet"
        preds_df.to_parquet(preds_file)

    return metrics, q_preds


def benchmark_all_hubs() -> Dict[str, Dict]:
    """Runs the Tier 4 probabilistic quantile benchmark across all 4 national hubs."""
    print("\n" + "=" * 86)
    print("H2-Grid India: Tier 4 Probabilistic Quantile Loss (P10 / P50 / P90) Benchmark")
    print("=" * 86)

    all_metrics = {}
    for hub in HUBS:
        print(f"\n>>> Training P10/P50/P90 Quantile Models on Hub: {hub.upper()}...")
        metrics, _ = run_quantile_benchmark(hub, save_results=True)
        all_metrics[hub] = asdict(metrics)
        print(f"    Trained 3 quantile ensembles in {metrics.train_time_sec:.2f}s")
        print(f"    P50 Daytime: R2 = {metrics.r2_p50_daytime:.4f} | RMSE = {metrics.rmse_p50_daytime:.2f} W/m2 | MAE = {metrics.mae_p50_daytime:.2f} W/m2")
        print(f"    Uncertainty: Daytime Coverage (PICP) = {metrics.picp_daytime_pct:.2f}% (Target ~80%) | Mean Band Width = {metrics.mean_width_daytime_wm2:.2f} W/m2")
        print(f"    Pinball Loss: P10={metrics.pinball_p10:.2f}, P50={metrics.pinball_p50:.2f}, P90={metrics.pinball_p90:.2f}")

    summary_path = PROCESSED_DIR / "quantile_benchmark_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2)

    print("\n" + "=" * 86)
    print(f"{'Hub':<15} | {'P50 Day R2':<10} | {'Day RMSE':<9} | {'Day PICP':<9} | {'Band Width':<11} | {'Mean Pinball':<12}")
    print("-" * 86)
    for hub, m in all_metrics.items():
        print(
            f"{hub.capitalize():<15} | {m['r2_p50_daytime']:<10.4f} | {m['rmse_p50_daytime']:<9.2f} | "
            f"{m['picp_daytime_pct']:<7.2f}% | {m['mean_width_daytime_wm2']:<9.2f} | {m['mean_pinball_loss']:<12.2f}"
        )
    print("=" * 86)
    print(f"[SUCCESS] Saved quantile benchmark summary -> {summary_path}")
    return all_metrics


if __name__ == "__main__":
    benchmark_all_hubs()
