"""Step 8: export the MLflow runs to a small CSV table for the README.

Run:  python -m src.export_runs
"""
import mlflow

from src.tracking import EXPERIMENT_NAME, setup_mlflow

if __name__ == "__main__":
    setup_mlflow()
    runs = mlflow.search_runs(experiment_names=[EXPERIMENT_NAME], order_by=["start_time ASC"])
    # Keep only the latest run of each name, and the most useful columns
    runs = runs.drop_duplicates("tags.mlflow.runName", keep="last")
    columns = ["tags.mlflow.runName", "tags.step", "metrics.mae_mean", "metrics.rmse_mean",
               "metrics.coverage_mean", "metrics.coverage_calibrated_mean", "metrics.width_calibrated_mean",
               "metrics.outliers"]
    table = runs[[c for c in columns if c in runs.columns]]
    table.columns = [c.split(".")[-1] for c in table.columns]
    table.round(2).to_csv("reports/mlflow_runs.csv", index=False)
    print(table.round(2).to_string(index=False))
