"""Step 4: RUL with an uncertainty range, using quantile regression + conformal calibration.

We train three gradient boosting models with loss="quantile":
  alpha=0.1 -> low estimate   (true RUL should be above this 90 % of the time)
  alpha=0.5 -> median estimate
  alpha=0.9 -> high estimate  (true RUL should be below this 90 % of the time)
So [low, high] should be an 80 % prediction interval. Coverage tells us if that is true on new batteries.

Problem: the raw band is far too narrow on new batteries. So we calibrate it with
conformalized quantile regression (CQR):
  1. Inside the training batteries, hold out one battery at a time and see how far
     its true RUL falls outside the predicted band  (the "conformity score").
  2. Take the 80th percentile of those scores = the margin we need.
  3. Widen the band on the test battery by that margin on both sides.
The test battery is never used for calibration, so the result stays honest.

Run:  python -m src.quantile_rul
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

from src.tracking import setup_mlflow
from src.train_models import load_task_data, rmse

QUANTILES = {"low": 0.1, "median": 0.5, "high": 0.9}
TARGET_COVERAGE = 0.8
PLOT_BATTERY = "B0005"


def make_quantile_model(alpha):
    return GradientBoostingRegressor(loss="quantile", alpha=alpha, n_estimators=300,
                                     learning_rate=0.05, max_depth=3, random_state=42)


def predict_quantiles(train, test, features):
    """Fit the three quantile models on train, return low / median / high for test."""
    result = pd.DataFrame(index=test.index)
    for name, alpha in QUANTILES.items():
        model = make_quantile_model(alpha)
        model.fit(train[features], train["rul"])
        result[name] = model.predict(test[features])
    return result


def conformal_margin(train, features):
    """How much must we widen the band? Learned only from the training batteries.

    For every training battery: fit on the other training batteries, predict this one,
    and measure how far the true RUL lies outside the band (negative = inside).
    """
    scores = []
    for calibration_battery in train["battery_id"].unique():
        fit_part = train[train["battery_id"] != calibration_battery]
        calibration_part = train[train["battery_id"] == calibration_battery]
        band = predict_quantiles(fit_part, calibration_part, features)
        actual = calibration_part["rul"]
        scores.append(np.maximum(band["low"] - actual, actual - band["high"]))
    scores = np.concatenate(scores)

    # 80th percentile, with the usual small-sample correction (n + 1) / n
    n = len(scores)
    level = min(1.0, np.ceil((n + 1) * TARGET_COVERAGE) / n)
    return np.quantile(scores, level)


def band_scores(actual, low, high):
    inside = (actual >= low) & (actual <= high)
    return inside.mean() * 100, (high - low).mean()   # coverage in %, average width in cycles


def quantile_lobo(df, features):
    """Leave-one-battery-out: raw quantile band and calibrated (conformal) band per test battery."""
    scores, predictions = [], []
    for test_battery in sorted(df["battery_id"].unique()):
        train = df[df["battery_id"] != test_battery]
        test = df[df["battery_id"] == test_battery]

        band = predict_quantiles(train, test, features)
        margin = conformal_margin(train, features)

        result = pd.DataFrame({"battery_id": test_battery,
                               "cycle_number": test["cycle_number"].values,
                               "actual": test["rul"].values,
                               "low": band["low"].values,
                               "median": band["median"].values,
                               "high": band["high"].values})
        result["low_calibrated"] = np.maximum(result["low"] - margin, 0)  # RUL cannot be negative
        result["high_calibrated"] = result["high"] + margin

        raw_coverage, raw_width = band_scores(result["actual"], result["low"], result["high"])
        cal_coverage, cal_width = band_scores(result["actual"], result["low_calibrated"], result["high_calibrated"])
        scores.append({
            "test_battery": test_battery,
            "median_mae": mean_absolute_error(result["actual"], result["median"]),
            "median_rmse": rmse(result["actual"], result["median"]),
            "coverage": raw_coverage,          # % of cycles inside the raw band
            "mean_width": raw_width,           # average raw band width in cycles
            "conformal_margin": margin,
            "coverage_calibrated": cal_coverage,
            "width_calibrated": cal_width,
        })
        predictions.append(result)
    return pd.DataFrame(scores), pd.concat(predictions)


def plot_rul_band(predictions, battery_id, path):
    data = predictions[predictions["battery_id"] == battery_id]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.fill_between(data["cycle_number"], data["low_calibrated"], data["high_calibrated"],
                    color="tab:orange", alpha=0.2, label="calibrated 80 % interval (conformal)")
    ax.fill_between(data["cycle_number"], data["low"], data["high"], color="tab:blue", alpha=0.35,
                    label="raw q10-q90 interval")
    ax.plot(data["cycle_number"], data["median"], linestyle="--", label="median prediction")
    ax.plot(data["cycle_number"], data["actual"], color="black", linewidth=2, label="actual RUL")
    ax.set_xlabel("Discharge cycle")
    ax.set_ylabel("Remaining useful life (cycles)")
    ax.set_title(f"RUL with uncertainty for {battery_id} (never seen in training)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    setup_mlflow()
    df, features = load_task_data("rul")
    with mlflow.start_run(run_name="rul_quantile_gradient_boosting"):
        scores, predictions = quantile_lobo(df, features)
        scores.to_csv("reports/quantile_scores.csv", index=False)
        plot_rul_band(predictions, PLOT_BATTERY, "reports/figures/rul_quantile_band.png")

        mlflow.set_tags({"step": "4_quantile_rul", "target": "rul", "validation": "leave-one-battery-out"})
        mlflow.log_params({"quantiles": "0.1, 0.5, 0.9", "n_estimators": 300, "learning_rate": 0.05,
                           "max_depth": 3, "calibration": "conformal (CQR), battery-level",
                           "features": ", ".join(features)})
        for _, row in scores.iterrows():
            mlflow.log_metric(f"coverage_{row['test_battery']}", row["coverage"])
            mlflow.log_metric(f"width_{row['test_battery']}", row["mean_width"])
            mlflow.log_metric(f"coverage_calibrated_{row['test_battery']}", row["coverage_calibrated"])
            mlflow.log_metric(f"width_calibrated_{row['test_battery']}", row["width_calibrated"])
        mlflow.log_metric("mae_mean", scores["median_mae"].mean())
        mlflow.log_metric("rmse_mean", scores["median_rmse"].mean())
        mlflow.log_metric("coverage_mean", scores["coverage"].mean())
        mlflow.log_metric("width_mean", scores["mean_width"].mean())
        mlflow.log_metric("coverage_calibrated_mean", scores["coverage_calibrated"].mean())
        mlflow.log_metric("width_calibrated_mean", scores["width_calibrated"].mean())
        mlflow.log_artifact("reports/figures/rul_quantile_band.png")

    print(scores.round(1).to_string(index=False))
    print("\nMean:", scores.drop(columns="test_battery").mean().round(1).to_dict())
    print(f"Target coverage: {TARGET_COVERAGE:.0%}")
