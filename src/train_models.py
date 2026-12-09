"""Step 3: predict SOH and RUL with Random Forest and Gradient Boosting.

Leave-one-battery-out (LOBO): train on all batteries except one, test on the one
the model has never seen. Repeat so that every battery is the test battery once.

Run:  python -m src.train_models
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

import mlflow

from src.features import RUL_FEATURES, SOH_FEATURES
from src.tracking import log_model_params, setup_mlflow

FEATURES_FILE = "data/processed/features.csv"
PLOT_BATTERY = "B0005"  # battery shown in the predicted-vs-actual plot


def make_model(name):
    if name == "random_forest":
        return RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=42)
    if name == "gradient_boosting":
        return GradientBoostingRegressor(n_estimators=300, learning_rate=0.05, max_depth=3, random_state=42)
    raise ValueError(name)


def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))


def load_task_data(target):
    """SOH: all cycles of all 4 batteries. RUL: only cycles with a known RUL (B0007 drops out)."""
    df = pd.read_csv(FEATURES_FILE)
    if target == "soh":
        return df, SOH_FEATURES
    return df.dropna(subset=["rul"]), RUL_FEATURES


def leave_one_battery_out(df, features, target, model_name):
    """Return a table with MAE/RMSE per test battery and all test predictions."""
    scores, predictions = [], []
    for test_battery in sorted(df["battery_id"].unique()):
        train = df[df["battery_id"] != test_battery]
        test = df[df["battery_id"] == test_battery]

        model = make_model(model_name)
        model.fit(train[features], train[target])
        predicted = model.predict(test[features])

        scores.append({
            "target": target,
            "model": model_name,
            "test_battery": test_battery,
            "mae": mean_absolute_error(test[target], predicted),
            "rmse": rmse(test[target], predicted),
        })
        predictions.append(pd.DataFrame({
            "battery_id": test_battery,
            "cycle_number": test["cycle_number"].values,
            "actual": test[target].values,
            "predicted": predicted,
            "model": model_name,
            "target": target,
        }))
    return pd.DataFrame(scores), pd.concat(predictions)


def plot_predictions(predictions, target, battery_id, path):
    data = predictions[(predictions["battery_id"] == battery_id) & (predictions["target"] == target)]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    actual = data[data["model"] == data["model"].iloc[0]]
    ax.plot(actual["cycle_number"], actual["actual"], color="black", linewidth=2, label="actual")
    for model_name, group in data.groupby("model"):
        ax.plot(group["cycle_number"], group["predicted"], linestyle="--", label=model_name)
    unit = "SOH (%)" if target == "soh" else "RUL (cycles)"
    ax.set_xlabel("Discharge cycle")
    ax.set_ylabel(unit)
    ax.set_title(f"{target.upper()} of {battery_id} (never seen in training)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_all():
    all_scores, all_predictions = [], []
    for target in ["soh", "rul"]:
        df, features = load_task_data(target)
        for model_name in ["random_forest", "gradient_boosting"]:
            # One MLflow run per (target, model): settings, scores per battery and the mean
            with mlflow.start_run(run_name=f"{target}_{model_name}"):
                scores, predictions = leave_one_battery_out(df, features, target, model_name)
                mlflow.set_tags({"step": "3_train_models", "target": target, "validation": "leave-one-battery-out"})
                mlflow.log_param("features", ", ".join(features))
                log_model_params(make_model(model_name))
                for _, row in scores.iterrows():
                    mlflow.log_metric(f"mae_{row['test_battery']}", row["mae"])
                    mlflow.log_metric(f"rmse_{row['test_battery']}", row["rmse"])
                mlflow.log_metric("mae_mean", scores["mae"].mean())
                mlflow.log_metric("rmse_mean", scores["rmse"].mean())
            all_scores.append(scores)
            all_predictions.append(predictions)
    return pd.concat(all_scores), pd.concat(all_predictions)


if __name__ == "__main__":
    setup_mlflow()
    scores, predictions = run_all()
    scores.to_csv("reports/lobo_scores.csv", index=False)
    predictions.to_csv("reports/lobo_predictions.csv", index=False)

    for target in ["soh", "rul"]:
        plot_predictions(predictions, target, PLOT_BATTERY, f"reports/figures/{target}_predicted_vs_actual.png")

    # A summary run that keeps the plots and the full score table
    with mlflow.start_run(run_name="step3_summary"):
        mlflow.set_tag("step", "3_train_models")
        mlflow.log_artifact("reports/lobo_scores.csv")
        mlflow.log_artifact("reports/figures/soh_predicted_vs_actual.png")
        mlflow.log_artifact("reports/figures/rul_predicted_vs_actual.png")

    print(scores.round(2).to_string(index=False))
    print("\nMean over test batteries:")
    print(scores.groupby(["target", "model"])[["mae", "rmse"]].mean().round(2))
