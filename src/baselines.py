"""Step 3b: simple baselines without machine learning, to judge the models in step 3.

SOH:  capacity = current x time. The current is constant, so average current x discharge
      duration already gives the capacity (coulomb counting). No training needed.
RUL:  assume the battery lives as long as the average of the other batteries.

Run:  python -m src.baselines
Output: reports/baseline_scores.csv
"""
import pandas as pd
from sklearn.metrics import mean_absolute_error

from src.load_data import RATED_CAPACITY
from src.train_models import load_task_data, rmse


def soh_from_physics(df):
    """SOH (%) from average current (A, negative) and discharge duration (s)."""
    capacity = -df["average_current"] * df["discharge_duration"] / 3600   # Ah
    return capacity / RATED_CAPACITY * 100


def rul_from_average_life(df, test_battery):
    """Average end-of-life cycle of the OTHER batteries, minus the current cycle."""
    end_of_life = df.groupby("battery_id")["eol_cycle"].first().drop(test_battery)
    cycles = df.loc[df["battery_id"] == test_battery, "cycle_number"]
    return (end_of_life.mean() - cycles).clip(lower=0)


def score_baselines():
    rows = []
    for target in ["soh", "rul"]:
        df, _ = load_task_data(target)
        for battery in sorted(df["battery_id"].unique()):
            test = df[df["battery_id"] == battery]
            predicted = soh_from_physics(test) if target == "soh" else rul_from_average_life(df, battery)
            rows.append({
                "target": target,
                "test_battery": battery,
                "mae": mean_absolute_error(test[target], predicted),
                "rmse": rmse(test[target], predicted),
            })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    scores = score_baselines()
    scores.to_csv("reports/baseline_scores.csv", index=False)
    print(scores.round(2).to_string(index=False))
    print(scores.groupby("target")[["mae", "rmse"]].mean().round(2))
