"""Step 6: which features matter? Permutation importance on a held-out battery.

Idea: shuffle one feature column in the test data and see how much worse the
model gets. If the error goes up a lot, the model relied on that feature.
We do it on a battery the model never saw, so we measure what generalises.

Run:  python -m src.explain
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import pandas as pd
from sklearn.inspection import permutation_importance

from src.tracking import setup_mlflow
from src.train_models import load_task_data, make_model

# Best models from step 3 (lowest mean MAE): random forest for SOH, gradient boosting for RUL
BEST_MODELS = {"soh": "random_forest", "rul": "gradient_boosting"}
TEST_BATTERY = "B0005"


def importance_on_held_out(target):
    df, features = load_task_data(target)
    train = df[df["battery_id"] != TEST_BATTERY]
    test = df[df["battery_id"] == TEST_BATTERY]

    model = make_model(BEST_MODELS[target])
    model.fit(train[features], train[target])
    result = permutation_importance(model, test[features], test[target],
                                    scoring="neg_mean_absolute_error", n_repeats=20, random_state=42)
    # importance = how much the MAE increases when the feature is shuffled
    return pd.DataFrame({
        "feature": features,
        "mae_increase": result.importances_mean,
        "std": result.importances_std,
    }).sort_values("mae_increase", ascending=False)


def plot_importance(tables, path="reports/figures/permutation_importance.png"):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, (target, table) in zip(axes, tables.items()):
        table = table.sort_values("mae_increase")
        ax.barh(table["feature"], table["mae_increase"], xerr=table["std"], color="steelblue")
        unit = "SOH %-points" if target == "soh" else "cycles"
        ax.set_xlabel(f"Increase in MAE when shuffled ({unit})")
        ax.set_title(f"{target.upper()} – {BEST_MODELS[target]}, test battery {TEST_BATTERY}")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    tables = {target: importance_on_held_out(target) for target in ["soh", "rul"]}
    plot_importance(tables)
    for target, table in tables.items():
        table.to_csv(f"reports/permutation_importance_{target}.csv", index=False)
        print(f"\n{target.upper()}:")
        print(table.round(3).to_string(index=False))

    setup_mlflow()
    with mlflow.start_run(run_name="permutation_importance"):
        mlflow.set_tag("step", "6_explain")
        mlflow.log_params({"test_battery": TEST_BATTERY, "soh_model": BEST_MODELS["soh"],
                           "rul_model": BEST_MODELS["rul"], "n_repeats": 20})
        for target, table in tables.items():
            for _, row in table.iterrows():
                mlflow.log_metric(f"{target}_importance_{row['feature']}", row["mae_increase"])
            mlflow.log_artifact(f"reports/permutation_importance_{target}.csv")
        mlflow.log_artifact("reports/figures/permutation_importance.png")
