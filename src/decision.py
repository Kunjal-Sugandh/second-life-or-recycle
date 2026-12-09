"""Step 7: keep, second life or recycle?

Rule (SOH = state of health in %):
  SOH >= 80 %        -> keep         (still fine for its first job, e.g. an electric car)
  60 % <= SOH < 80 % -> second life  (too weak for a car, good enough for home / grid storage)
  SOH < 60 %         -> recycle      (too little capacity left, ageing usually speeds up)

We classify every battery twice: on its last MEASURED SOH, and on the SOH our best
model PREDICTED for that cycle when the battery was held out (step 3).
The second one shows whether the model would lead to the same decision without
measuring capacity.

Run:  python -m src.decision   (needs reports/lobo_predictions.csv from src.train_models)
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

KEEP_THRESHOLD = 80.0
RECYCLE_THRESHOLD = 60.0
BEST_SOH_MODEL = "random_forest"


def decide(soh):
    if soh >= KEEP_THRESHOLD:
        return "keep"
    if soh >= RECYCLE_THRESHOLD:
        return "second life"
    return "recycle"


def first_cycle_below(group, column, threshold):
    below = group[group[column] < threshold]
    return int(below["cycle_number"].iloc[0]) if len(below) > 0 else None


def decision_table():
    predictions = pd.read_csv("reports/lobo_predictions.csv")
    soh = predictions[(predictions["target"] == "soh") & (predictions["model"] == BEST_SOH_MODEL)]

    rows = []
    for battery_id, group in soh.groupby("battery_id"):
        last = group.sort_values("cycle_number").iloc[-1]
        rows.append({
            "battery_id": battery_id,
            "last_cycle": int(last["cycle_number"]),
            "measured_soh": last["actual"],
            "predicted_soh": last["predicted"],
            "decision_measured": decide(last["actual"]),
            "decision_predicted": decide(last["predicted"]),
            "first_cycle_below_80": first_cycle_below(group, "actual", KEEP_THRESHOLD),
            "first_cycle_below_60": first_cycle_below(group, "actual", RECYCLE_THRESHOLD),
        })
    return pd.DataFrame(rows), soh


def decision_agreement(soh):
    """Over ALL cycles: how often does the predicted SOH give the same decision as the measured SOH?"""
    same = soh["actual"].apply(decide) == soh["predicted"].apply(decide)
    return same.mean() * 100


def plot_decisions(soh, path="reports/figures/decision_zones.png"):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.axhspan(KEEP_THRESHOLD, 105, color="green", alpha=0.08, label="keep")
    ax.axhspan(RECYCLE_THRESHOLD, KEEP_THRESHOLD, color="orange", alpha=0.10, label="second life")
    ax.axhspan(50, RECYCLE_THRESHOLD, color="red", alpha=0.08, label="recycle")
    for battery_id, group in soh.groupby("battery_id"):
        line, = ax.plot(group["cycle_number"], group["actual"], label=f"{battery_id} measured")
        ax.plot(group["cycle_number"], group["predicted"], linestyle="--", color=line.get_color(), linewidth=1)
    ax.set_ylim(55, 104)
    ax.set_xlabel("Discharge cycle")
    ax.set_ylabel("SOH (%)   (dashed = predicted, battery held out)")
    ax.set_title("Keep / second life / recycle zones")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    table, soh = decision_table()
    table.to_csv("reports/decisions.csv", index=False)
    plot_decisions(soh)
    print(table.round(1).to_string(index=False))
    print(f"\nSame decision from predicted and measured SOH in {decision_agreement(soh):.1f} % of all cycles")
