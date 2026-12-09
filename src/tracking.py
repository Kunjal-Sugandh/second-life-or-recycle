"""Step 8: small helpers for MLflow experiment tracking.

Every model run (steps 3-6) logs its settings (params), its scores (metrics)
and its plots (artifacts). Runs are stored locally in mlflow.db + mlruns/.
Look at them with:   mlflow ui --backend-store-uri sqlite:///mlflow.db
"""
import mlflow

TRACKING_URI = "sqlite:///mlflow.db"
EXPERIMENT_NAME = "second-life-or-recycle"


def setup_mlflow():
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)


def log_model_params(model):
    """Log the main settings of a scikit-learn model (only simple values)."""
    params = {name: value for name, value in model.get_params().items()
              if isinstance(value, (int, float, str, bool)) or value is None}
    mlflow.log_params(params)
