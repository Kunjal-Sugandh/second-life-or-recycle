"""Step 4: RUL with an uncertainty range, using quantile regression.

We train three gradient boosting models with loss="quantile":
  alpha=0.1 -> low estimate   (true RUL should be above this 90 % of the time)
  alpha=0.5 -> median estimate
  alpha=0.9 -> high estimate  (true RUL should be below this 90 % of the time)
So [low, high] is an 80 % prediction interval. Coverage tells us if that is true on new batteries.

Run:  python -m src.quantile_rul
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

from src.train_models import load_task_data, rmse

QUANTILES = {"low": 0.1, "median": 0.5, "high": 0.9}
PLOT_BATTERY = "B0005"


def make_quantile_model(alpha):
    return GradientBoostingRegressor(loss="quantile", alpha=alpha, n_estimators=300,
                                     learning_rate=0.05, max_depth=3, random_state=42)


def quantile_lobo(df, features):
    """Leave-one-battery-out with three quantile models per test battery."""
    scores, predictions = [], []
    for test_battery in sorted(df["battery_id"].unique()):
        train = df[df["battery_id"] != test_battery]
        test = df[df["battery_id"] == test_battery]

        result = pd.DataFrame({"battery_id": test_battery,
                               "cycle_number": test["cycle_number"].values,
                               "actual": test["rul"].values})
        for name, alpha in QUANTILES.items():
            model = make_quantile_model(alpha)
            model.fit(train[features], train["rul"])
            result[name] = model.predict(test[features])

        inside = (result["actual"] >= result["low"]) & (result["actual"] <= result["high"])
        scores.append({
            "test_battery": test_battery,
            "median_mae": mean_absolute_error(result["actual"], result["median"]),
            "median_rmse": rmse(result["actual"], result["median"]),
            "coverage": inside.mean() * 100,                      # % of cycles inside the band
            "mean_width": (result["high"] - result["low"]).mean(),  # average band width in cycles
        })
        predictions.append(result)
    return pd.DataFrame(scores), pd.concat(predictions)


def plot_rul_band(predictions, battery_id, path):
    data = predictions[predictions["battery_id"] == battery_id]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.fill_between(data["cycle_number"], data["low"], data["high"], alpha=0.3, label="80 % interval (q10-q90)")
    ax.plot(data["cycle_number"], data["median"], linestyle="--", label="median prediction")
    ax.plot(data["cycle_number"], data["actual"], color="black", linewidth=2, label="actual RUL")
    ax.set_xlabel("Discharge cycle")
    ax.set_ylabel("Remaining useful life (cycles)")
    ax.set_title(f"RUL with uncertainty for {battery_id} (never seen in training)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    df, features = load_task_data("rul")
    scores, predictions = quantile_lobo(df, features)
    scores.to_csv("reports/quantile_scores.csv", index=False)
    plot_rul_band(predictions, PLOT_BATTERY, "reports/figures/rul_quantile_band.png")

    print(scores.round(1).to_string(index=False))
    print("\nMean:", scores.drop(columns="test_battery").mean().round(1).to_dict())
    print("Target coverage for a q10-q90 band: 80 %")
