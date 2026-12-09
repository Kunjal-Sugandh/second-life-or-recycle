"""Step 2: one row per discharge cycle, plus the SOH and RUL labels.

Run:  python -m src.features
Output: data/processed/features.csv and reports/figures/capacity_fade.png
"""
import matplotlib
matplotlib.use("Agg")  # save plots to files, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.load_data import BATTERIES, RATED_CAPACITY, load_all_batteries

END_OF_LIFE_CAPACITY = 1.4  # Ah = 70 % of 2.0 Ah, NASA's end-of-life criterion
VOLTAGE_THRESHOLD = 3.2     # V, used for the "voltage drop time" feature
LOAD_CURRENT = -0.5         # A, below this the battery is really being discharged

# Columns the models may use. Capacity and SOH are NOT here: they are the answer for the SOH model.
SOH_FEATURES = [
    "cycle_number",
    "voltage_drop_time",
    "discharge_duration",
    "max_temperature",
    "time_of_max_temperature",
    "average_current",
    "average_voltage",
]
# For RUL it is fine to also use today's SOH (we can measure it before predicting the future).
RUL_FEATURES = SOH_FEATURES + ["soh"]


def cycle_features(cycle):
    """Turn the time series of one discharge cycle into a few numbers."""
    time = cycle["time"]
    voltage = cycle["voltage"]
    current = cycle["current"]
    temperature = cycle["temperature"]

    # After the cut-off the load is switched off and the battery rests (current ~ 0).
    # We only look at the part where current really flows.
    under_load = current < LOAD_CURRENT
    load_time = time[under_load]
    load_voltage = voltage[under_load]

    # First moment the voltage falls below 3.2 V. Healthy batteries take longer.
    below = np.where(load_voltage < VOLTAGE_THRESHOLD)[0]
    voltage_drop_time = load_time[below[0]] if len(below) > 0 else load_time[-1]

    hottest = np.argmax(temperature)
    return {
        "battery_id": cycle["battery_id"],
        "cycle_number": cycle["cycle_number"],
        "start_time": cycle["start_time"],
        "ambient_temperature": cycle["ambient_temperature"],
        "capacity": cycle["capacity"],
        "voltage_drop_time": voltage_drop_time,
        "discharge_duration": load_time[-1],
        "max_temperature": temperature[hottest],
        "time_of_max_temperature": time[hottest],
        "average_current": current[under_load].mean(),
        "average_voltage": load_voltage.mean(),
    }


def add_labels(df):
    """Add SOH (%) and RUL (cycles left until end of life) for one battery."""
    df = df.copy()
    df["soh"] = df["capacity"] / RATED_CAPACITY * 100

    below_eol = df[df["capacity"] < END_OF_LIFE_CAPACITY]
    if len(below_eol) == 0:
        # Battery never reached end of life during the test -> RUL unknown (censored)
        df["eol_cycle"] = np.nan
        df["rul"] = np.nan
    else:
        eol_cycle = below_eol["cycle_number"].iloc[0]
        df["eol_cycle"] = eol_cycle
        df["rul"] = eol_cycle - df["cycle_number"]
        # After end of life the battery is "dead" for our purpose: no RUL label
        df.loc[df["rul"] < 0, "rul"] = np.nan
    return df


def build_feature_table():
    all_data = load_all_batteries()
    tables = []
    for battery_id in BATTERIES:
        rows = [cycle_features(cycle) for cycle in all_data[battery_id]]
        tables.append(add_labels(pd.DataFrame(rows)))
    return pd.concat(tables, ignore_index=True)


def plot_capacity_fade(df, path="reports/figures/capacity_fade.png"):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for battery_id, group in df.groupby("battery_id"):
        ax.plot(group["cycle_number"], group["soh"], label=battery_id)
    ax.axhline(80, color="green", linestyle="--", linewidth=1, label="80 % (end of first life)")
    ax.axhline(70, color="red", linestyle="--", linewidth=1, label="70 % = 1.4 Ah (NASA end of life)")
    ax.axhline(60, color="gray", linestyle="--", linewidth=1, label="60 % (recycle)")
    ax.set_xlabel("Discharge cycle")
    ax.set_ylabel("State of health (%)")
    ax.set_title("Capacity fade of the four NASA batteries")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    features = build_feature_table()
    features.to_csv("data/processed/features.csv", index=False)
    plot_capacity_fade(features)

    print(features.head())
    print(f"\nSaved {len(features)} rows to data/processed/features.csv")
    summary = features.groupby("battery_id").agg(
        cycles=("cycle_number", "max"),
        first_soh=("soh", "first"),
        last_soh=("soh", "last"),
        eol_cycle=("eol_cycle", "first"),
        rul_rows=("rul", "count"),
        min_drop_time=("voltage_drop_time", "min"),
    )
    print(summary.round(1))
