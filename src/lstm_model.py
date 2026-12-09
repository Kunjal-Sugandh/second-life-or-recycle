"""Step 9 (optional): a small PyTorch LSTM for SOH, compared with the best classic model.

The LSTM sees a WINDOW of the last 10 cycles (their features) and predicts the SOH
of the last cycle in the window. Same leave-one-battery-out split as in step 3.
For a fair comparison, the random forest is scored on exactly the same cycles
(cycle 10 onwards, because the first 9 cycles have no full window).

Run:  python -m src.lstm_model
"""
import mlflow
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error
from torch import nn

from src.features import SOH_FEATURES
from src.tracking import setup_mlflow
from src.train_models import make_model, rmse

FEATURES_FILE = "data/processed/features.csv"
WINDOW = 10
HIDDEN_SIZE = 32
EPOCHS = 300
LEARNING_RATE = 0.01

# average_current is left out for the LSTM: the test rig holds the current at 2 A, so it hardly
# varies inside a battery (std 0.0003 A) but differs slightly between batteries (-1.99 vs -2.01 A).
# After standard scaling, B0007 ends up ~13 standard deviations away from the training data,
# and the LSTM extrapolates wildly. (Trees do not care, they just put it in one split.)
LSTM_FEATURES = [f for f in SOH_FEATURES if f != "average_current"]


class SohLSTM(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.lstm = nn.LSTM(input_size=n_features, hidden_size=HIDDEN_SIZE, batch_first=True)
        self.output = nn.Linear(HIDDEN_SIZE, 1)

    def forward(self, x):                 # x: (batch, WINDOW, n_features)
        lstm_out, _ = self.lstm(x)
        last_step = lstm_out[:, -1, :]    # the hidden state after the last cycle
        return self.output(last_step).squeeze(-1)


def make_windows(battery_df, mean, std):
    """Cut one battery's cycles into overlapping windows of WINDOW cycles."""
    x = ((battery_df[LSTM_FEATURES] - mean) / std).values
    y = battery_df["soh"].values
    windows, targets, cycles = [], [], []
    for end in range(WINDOW, len(battery_df) + 1):
        windows.append(x[end - WINDOW:end])
        targets.append(y[end - 1])
        cycles.append(battery_df["cycle_number"].values[end - 1])
    return np.array(windows), np.array(targets), np.array(cycles)


def train_lstm(x_train, y_train):
    torch.manual_seed(42)
    model = SohLSTM(n_features=x_train.shape[2])
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.MSELoss()
    x = torch.tensor(x_train, dtype=torch.float32)
    # Predict SOH scaled to roughly 0..1 so training is stable, scale back afterwards
    y = torch.tensor(y_train / 100, dtype=torch.float32)
    for _ in range(EPOCHS):   # full-batch training: the data set is tiny
        optimizer.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        optimizer.step()
    return model


def compare_on_battery(df, test_battery):
    train = df[df["battery_id"] != test_battery]
    test = df[df["battery_id"] == test_battery]
    mean, std = train[LSTM_FEATURES].mean(), train[LSTM_FEATURES].std()  # scaling from training data only

    x_parts, y_parts = [], []
    for _, battery_df in train.groupby("battery_id"):
        x, y, _ = make_windows(battery_df, mean, std)
        x_parts.append(x)
        y_parts.append(y)
    x_test, y_test, test_cycles = make_windows(test, mean, std)

    lstm = train_lstm(np.concatenate(x_parts), np.concatenate(y_parts))
    with torch.no_grad():
        lstm_pred = lstm(torch.tensor(x_test, dtype=torch.float32)).numpy() * 100

    # Best classic model from step 3, scored on the same cycles
    forest = make_model("random_forest")
    forest.fit(train[SOH_FEATURES], train["soh"])
    same_cycles = test[test["cycle_number"].isin(test_cycles)]
    forest_pred = forest.predict(same_cycles[SOH_FEATURES])

    return [
        {"test_battery": test_battery, "model": "lstm",
         "mae": mean_absolute_error(y_test, lstm_pred), "rmse": rmse(y_test, lstm_pred)},
        {"test_battery": test_battery, "model": "random_forest",
         "mae": mean_absolute_error(same_cycles["soh"], forest_pred), "rmse": rmse(same_cycles["soh"], forest_pred)},
    ]


if __name__ == "__main__":
    df = pd.read_csv(FEATURES_FILE).sort_values(["battery_id", "cycle_number"])
    rows = []
    for battery in sorted(df["battery_id"].unique()):
        rows += compare_on_battery(df, battery)
    scores = pd.DataFrame(rows)
    scores.to_csv("reports/lstm_vs_forest.csv", index=False)

    print(scores.round(2).to_string(index=False))
    summary = scores.groupby("model")[["mae", "rmse"]].mean()
    print("\nMean over test batteries:")
    print(summary.round(2))

    setup_mlflow()
    with mlflow.start_run(run_name="soh_lstm"):
        mlflow.set_tags({"step": "9_lstm", "target": "soh", "validation": "leave-one-battery-out"})
        mlflow.log_params({"window": WINDOW, "hidden_size": HIDDEN_SIZE, "epochs": EPOCHS,
                           "learning_rate": LEARNING_RATE, "features": ", ".join(LSTM_FEATURES)})
        lstm_scores = scores[scores["model"] == "lstm"]
        for _, row in lstm_scores.iterrows():
            mlflow.log_metric(f"mae_{row['test_battery']}", row["mae"])
            mlflow.log_metric(f"rmse_{row['test_battery']}", row["rmse"])
        mlflow.log_metric("mae_mean", lstm_scores["mae"].mean())
        mlflow.log_metric("rmse_mean", lstm_scores["rmse"].mean())
        mlflow.log_artifact("reports/lstm_vs_forest.csv")
