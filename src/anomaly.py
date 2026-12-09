"""Step 5: flag cycles where the battery ages unusually fast, with Isolation Forest.

"Ageing speed" features per cycle:
  capacity_change  = capacity now - capacity in the previous cycle (negative = lost capacity)
  rolling_slope    = average capacity change over the last 5 cycles
  drop_vs_trend    = how much lower this cycle is than the last-5-cycle average

Isolation Forest isolates points with random splits. Rare, unusual points are isolated
after only a few splits, so they get a high anomaly score.

Run:  python -m src.anomaly
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import pandas as pd
from sklearn.ensemble import IsolationForest

from src.tracking import setup_mlflow

FEATURES_FILE = "data/processed/features.csv"
AGEING_FEATURES = ["capacity_change", "rolling_slope", "drop_vs_trend"]
CONTAMINATION = 0.03  # we expect roughly 3 % of cycles to be unusual


def add_ageing_speed(df):
    df = df.sort_values(["battery_id", "cycle_number"]).copy()
    by_battery = df.groupby("battery_id")["capacity"]
    df["capacity_change"] = by_battery.diff()
    df["rolling_slope"] = df.groupby("battery_id")["capacity_change"].transform(
        lambda s: s.rolling(5, min_periods=1).mean())
    previous_average = by_battery.transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
    df["drop_vs_trend"] = df["capacity"] - previous_average
    return df.dropna(subset=AGEING_FEATURES)  # the first cycle of each battery has no previous cycle


def find_anomalies(df):
    model = IsolationForest(n_estimators=300, contamination=CONTAMINATION, random_state=42)
    model.fit(df[AGEING_FEATURES])
    df = df.copy()
    df["anomaly_score"] = -model.score_samples(df[AGEING_FEATURES])  # higher = more unusual
    is_outlier = model.predict(df[AGEING_FEATURES]) == -1
    # We only care about FAST ageing (capacity going down). Jumps UP are capacity regeneration
    # after a rest period, which is unusual but not dangerous.
    df["fast_ageing"] = is_outlier & (df["capacity_change"] < 0)
    df["regeneration"] = is_outlier & (df["capacity_change"] > 0)
    return df


def plot_anomalies(df, path="reports/figures/anomalies.png"):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharey=True)
    for ax, (battery_id, group) in zip(axes.flat, df.groupby("battery_id")):
        ax.plot(group["cycle_number"], group["capacity"], color="gray", linewidth=1)
        fast = group[group["fast_ageing"]]
        regen = group[group["regeneration"]]
        ax.scatter(fast["cycle_number"], fast["capacity"], color="red", zorder=3, label="unusually fast ageing")
        ax.scatter(regen["cycle_number"], regen["capacity"], color="blue", marker="^", zorder=3,
                   label="capacity jump (regeneration)")
        ax.set_title(battery_id)
        ax.set_xlabel("Discharge cycle")
        ax.set_ylabel("Capacity (Ah)")
    axes.flat[0].legend(fontsize=8)
    fig.suptitle("Isolation Forest: unusual ageing cycles")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    df = add_ageing_speed(pd.read_csv(FEATURES_FILE))
    df = find_anomalies(df)
    plot_anomalies(df)

    flagged = df[df["fast_ageing"] | df["regeneration"]]
    flagged[["battery_id", "cycle_number", "capacity", "capacity_change", "anomaly_score",
             "fast_ageing", "regeneration"]].to_csv("reports/anomalies.csv", index=False)

    print(flagged[["battery_id", "cycle_number", "capacity", "capacity_change", "fast_ageing"]]
          .round(3).to_string(index=False))
    print(f"\nOutliers: {len(flagged)} of {len(df)} cycles  "
          f"(fast ageing: {df['fast_ageing'].sum()}, regeneration jumps: {df['regeneration'].sum()})")
    print(df.groupby("battery_id")["fast_ageing"].sum())

    setup_mlflow()
    with mlflow.start_run(run_name="isolation_forest"):
        mlflow.set_tag("step", "5_anomaly")
        mlflow.log_params({"n_estimators": 300, "contamination": CONTAMINATION,
                           "features": ", ".join(AGEING_FEATURES)})
        mlflow.log_metric("outliers", len(flagged))
        mlflow.log_metric("fast_ageing_cycles", int(df["fast_ageing"].sum()))
        mlflow.log_metric("regeneration_cycles", int(df["regeneration"].sum()))
        mlflow.log_artifact("reports/figures/anomalies.png")
        mlflow.log_artifact("reports/anomalies.csv")
