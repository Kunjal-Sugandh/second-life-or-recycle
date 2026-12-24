# 🔋 Second Life or Recycle?

Predicting the **state of health (SOH)** and **remaining useful life (RUL)** of lithium-ion batteries
from the NASA battery ageing data, and deciding whether an aged battery should be **kept**,
given a **second life** (e.g. home or grid storage) or **recycled**.

## Key results

> **Please read first:** the data has only **4 batteries** (3 for remaining life). The results show that the method works
> on this data set. They do not prove that it works for batteries in general.

All models are tested on a battery they have **never seen** (leave-one-battery-out).

| | Result |
|---|---|
| **State of health** (Random Forest) | within **1.2 %-points** MAE (RMSE 1.37) |
| **Remaining useful life** (Gradient Boosting) | within **~11 cycles** MAE (RMSE 12.2), simple baseline: 14 |
| **Simple baseline for SOH** | current x discharge time, without any model: **1.0 %-points** MAE, so at constant current ML is not needed for SOH |
| **RUL uncertainty range** | conformal calibration: coverage **29 % → 79.9 %** (target 80 %) |
| **Abnormal ageing** (Isolation Forest) | 9 fast-ageing cycles + 10 capacity-regeneration jumps flagged |
| **Decision** | B0005, B0007, B0018 → second life · B0006 → recycle (59.3 % SOH) |
| **Model vs. measurement** | predicted SOH gives the same decision in **95.8 % of cycles** (not batteries). At the end of the test, 3 of 4 batteries get the right decision |
| **LSTM vs. Random Forest** | about equal (MAE 1.10 vs 1.13): the simpler model is enough for 4 batteries |

**Tools:** Python · pandas · NumPy · SciPy · scikit-learn · PyTorch · MLflow · Matplotlib

![Decision zones](reports/figures/decision_zones.png)

## Why this matters

An electric-car battery is usually retired when it has lost about 20 % of its capacity, but it can
still store a lot of energy. Knowing *how healthy* a battery is, and *how long* it will last, decides
whether it is reused in a less demanding job or sent to recycling.

## Results

All numbers below come from running the scripts (`reports/*.csv`, MLflow runs in `reports/mlflow_runs.csv`).

### SOH and RUL (step 3, leave-one-battery-out)

| target | model | B0005 | B0006 | B0007 | B0018 | **mean MAE** | **mean RMSE** |
|---|---|---|---|---|---|---|---|
| SOH (%-points) | Random Forest | 0.56 | 2.26 | 1.38 | 0.53 | **1.18** | **1.37** |
| SOH (%-points) | Gradient Boosting | 0.61 | 2.41 | 1.24 | 0.99 | 1.31 | 1.52 |
| RUL (cycles) | Random Forest | 13.12 | 9.89 | – | 11.78 | 11.60 | 13.14 |
| RUL (cycles) | Gradient Boosting | 14.71 | 6.10 | – | 12.27 | **11.03** | **12.15** |

**Compared with simple baselines** (`src/baselines.py`):

| target | baseline | B0005 | B0006 | B0007 | B0018 | **mean MAE** | best model |
|---|---|---|---|---|---|---|---|
| SOH (%-points) | average current x discharge duration | 0.46 | 1.02 | 1.40 | 0.95 | **0.96** | 1.18 |
| RUL (cycles) | average life of the other batteries minus the current cycle | 19.98 | 2.00 | – | 20.00 | **13.99** | 11.03 |

- **SOH:** the physics formula is slightly *better* than the machine learning models. In this lab test every cycle is a
  full discharge at constant current, so capacity can be calculated directly. A model would only become useful with
  partial or irregular discharges, which this data set does not have.
- **RUL:** the model is about 3 cycles better than the baseline on average, but not for every battery (B0006 is worse).
  With only 3 batteries this is a small advantage.

(Per-battery numbers are MAE.) SOH is predicted within about 1 %-point on unseen batteries. B0006 is the hardest:
it starts above 100 % SOH and ends below 60 %, outside what the other batteries show.
RUL is off by about 11 cycles on average. The RUL plot shows why: tree models cannot predict values larger than
anything in the training data, and B0005 lives longer (125 cycles) than B0006 (109) and B0018 (97), so its early RUL
is under-estimated.

![SOH predicted vs actual](reports/figures/soh_predicted_vs_actual.png)
![RUL predicted vs actual](reports/figures/rul_predicted_vs_actual.png)

### RUL with uncertainty (step 4, quantile regression + conformal calibration)

| test battery | median MAE | raw q10–q90 coverage | raw width | **calibrated coverage** | **calibrated width** |
|---|---|---|---|---|---|
| B0005 | 14.1 | 19.2 % | 7.4 cycles | 58.4 % | 34.0 cycles |
| B0006 | 6.3 | 54.1 % | 13.5 cycles | 100.0 % | 55.0 cycles |
| B0018 | 9.3 | 13.4 % | 4.1 cycles | 81.4 % | 32.0 cycles |
| **mean** | **9.9** (RMSE 11.1) | **28.9 %** | **8.3 cycles** | **79.9 %** | **40.3 cycles** |

A q10–q90 band *should* contain the true RUL 80 % of the time. The raw quantile band only does so 29 % of the time:
**it is far too narrow**. The quantile models learn the small cycle-to-cycle noise *inside* the training batteries,
but the real uncertainty is the difference *between* batteries.

**Fix: conformalized quantile regression (CQR).** Inside each training fold, I hold out one training battery at a
time, measure how far its true RUL falls outside the predicted band, and take the 80th percentile of those distances
as a safety margin (17 cycles on average). The band on the test battery is widened by that margin. The test battery is
never used for calibration. Result: **mean coverage 79.9 %**, right at the 80 % target, at the price of a wider band
(40 instead of 8 cycles). Per battery it is still uneven (58 % for B0005, which lives longer than both training
batteries, 100 % for B0006): with only 2 training batteries per fold, the margin itself is uncertain.

![RUL band](reports/figures/rul_quantile_band.png)

### Keep, second life or recycle? (step 7)

| battery | last cycle | measured SOH | predicted SOH (held out) | decision (measured) | decision (predicted) |
|---|---|---|---|---|---|
| B0005 | 168 | 66.3 % | 65.5 % | second life | second life |
| B0006 | 168 | 59.3 % | 64.6 % | **recycle** | second life |
| B0007 | 168 | 71.6 % | 72.8 % | second life | second life |
| B0018 | 132 | 67.1 % | 68.0 % | second life | second life |

**What 95.8 % means.** It counts *cycles*: in 609 of 636 cycles, predicted and measured SOH give the same decision.
Cycles of one battery are very similar to each other, so these are not 636 independent tests. There are really only
4 test cases, one per battery, and the final decision is right for **3 of 4**.

**Why B0006 is wrong.** B0006 is the only battery that falls below 60 % (from cycle 160). When it is the test battery, the
model has only seen the other three, and none of them went below 64 %. A random forest averages values from its training
data, so it cannot predict lower than that: it says about 65 % when the truth is 58 – 60 %. This means the model caught
**none of the 9 "recycle" cycles**. That is the most important class for safety, so in practice I would not use this model
for the recycle decision without more weak batteries in the training data.

**Why 80 % and 60 %?**
- **80 %** is the common end-of-first-life point for EV / automotive batteries (and many warranties): below it the
  range loss becomes noticeable, but the battery is still useful where weight and space matter less.
- **60 %** is a common lower bound for **stationary second-life storage**. Below it the usable energy is small, internal
  resistance and heat go up, ageing often speeds up and safety risks grow, so recycling the materials is the better choice.

![Decision zones](reports/figures/decision_zones.png)

<details>
<summary><b>Unusually fast ageing (step 5, Isolation Forest)</b> (click to open)</summary>

Features: capacity change vs. the previous cycle, 5-cycle rolling slope, and drop vs. the recent average.
With `contamination=0.03`, **19 of 632 cycles** are outliers: **9 fast-ageing cycles** (7 in B0006, 2 in B0018)
and **10 capacity jumps**. The jumps are **capacity regeneration**: after a rest period the battery recovers some
capacity for a few cycles. Most fast-ageing flags come right after such a jump, when the recovered capacity disappears
again; B0006 also has genuinely steep fade early on (cycles 21–25).

![Anomalies](reports/figures/anomalies.png)

</details>

<details>
<summary><b>What drives the predictions (step 6, permutation importance)</b> (click to open)</summary>

| SOH (Random Forest) | MAE increase | RUL (Gradient Boosting) | MAE increase |
|---|---|---|---|
| discharge_duration | 4.47 | cycle_number | 13.84 |
| voltage_drop_time | 3.73 | voltage_drop_time | 1.26 |
| time_of_max_temperature | 0.57 | soh | 1.18 |
| cycle_number | 0.12 | time_of_max_temperature | 0.37 |

SOH is mostly explained by how long the battery lasts under the 2 A load — which makes sense, because
capacity ≈ current × time at constant current. RUL depends mostly on the cycle number (how old the battery is).

![Permutation importance](reports/figures/permutation_importance.png)

</details>

<details>
<summary><b>LSTM vs. Random Forest (step 9)</b> (click to open)</summary>

| test battery | LSTM MAE | Random Forest MAE | LSTM RMSE | Random Forest RMSE |
|---|---|---|---|---|
| B0005 | 0.50 | 0.57 | 0.67 | 0.62 |
| B0006 | 2.24 | 2.04 | 2.71 | 2.47 |
| B0007 | 0.82 | 1.33 | 1.00 | 1.36 |
| B0018 | 0.83 | 0.56 | 1.01 | 0.64 |
| **mean** | **1.10** | **1.13** | **1.35** | **1.27** |

The LSTM (window of 10 cycles, 32 hidden units, 300 epochs, ~8 s on a laptop CPU) is about as good as the
random forest: slightly lower MAE, slightly higher RMSE. With 4 batteries, the extra complexity does not pay off.
Lesson learned: my first LSTM run had a mean MAE of 7.2 because `average_current` is almost constant (std 0.0003 A)
but slightly different per battery, so after scaling B0007 was ~13 standard deviations away from the training data.
Removing that feature fixed it. (Honest note: I found this by looking at the test battery's result, so the LSTM
number is slightly optimistic.)

</details>

Every run is logged with MLflow; the summary is in `reports/mlflow_runs.csv`.

## Limitations

- **Only 4 batteries** (3 for RUL). Leave-one-battery-out means training on 2–3 batteries, so every score has
  large uncertainty, and the models cannot learn much about battery-to-battery differences.
- **Lab conditions:** constant 24 °C, constant 2 A discharge, full charge every cycle. Real EV use has varying
  temperature, current and depth of discharge, so these models will not transfer directly.
- **Same cell type** and the same test rig; the per-battery cut-off voltages (2.7 / 2.5 / 2.2 / 2.5 V) are the main
  difference between batteries.
- **B0007 is right-censored for RUL:** it never reached 1.4 Ah, so it is left out of the RUL models.
- **SOH is "easy" here:** at constant current, capacity ≈ current × discharge time, so discharge duration is almost a
  direct measurement of SOH, and a simple formula does as well as the models. In real life a full discharge is rarely available.
- **Tree models cannot extrapolate:** RUL is under-estimated for a battery that lives longer than the training
  batteries, and SOH below the training range (B0006 < 60 %) is over-estimated.
- **Raw quantile intervals are badly calibrated** (29 % instead of 80 % coverage). Conformal calibration fixes the
  average (79.9 %), but per battery coverage still ranges from 58 % to 100 %, and the band becomes ~40 cycles wide.
- **Capacity regeneration** after rest periods makes the curves jumpy, which affects RUL labels and anomaly flags.
- The data comes from a GitHub mirror because the official NASA link was unavailable.

## Method

**Features (one row per discharge cycle):** cycle number, *voltage drop time* (seconds until the voltage
falls below 3.2 V — defined for every cycle of all four batteries), discharge duration, max temperature,
time of max temperature, average current and average voltage under load.

**Labels:**
- **SOH** = capacity / 2.0 Ah × 100 %.
- **RUL** = cycles left until capacity first drops below **1.4 Ah** (NASA's end of life, 70 % SOH).
  Cycles after end of life have no RUL label. B0007 never reaches 1.4 Ah, so it is **only used for SOH**.

**No leakage:** capacity and SOH are never inputs when predicting SOH. For RUL, today's SOH *is* an input,
because you can measure it before you predict the future.

**Validation: leave-one-battery-out (LOBO).** Train on all batteries except one, test on the battery the
model has never seen, repeat for every battery. A random split would put neighbouring cycles of the same
battery in train and test and give far too optimistic scores.

<details>
<summary><b>How it works: pipeline and files</b> (click to open)</summary>

```
data/raw/B00xx.mat ──► load_data.py ──► features.py ──► data/processed/features.csv  (1 row per discharge cycle)
                                                         │
          ┌──────────────────────────────┬───────────────┼────────────────┬──────────────┬──────────────┐
   train_models.py               quantile_rul.py     anomaly.py        explain.py      decision.py    lstm_model.py
   RF + GB, SOH & RUL            RUL low/median/high  Isolation Forest  permutation     keep / 2nd     PyTorch LSTM
   leave-one-battery-out         (q10 / q50 / q90)    fast ageing       importance      life / recycle vs. forest
          └──────────── all model runs logged with MLflow (tracking.py, export_runs.py) ─────────────┘
```

| Step | File | What it does |
|---|---|---|
| 0 | `scripts/download_data.sh`, `src/explore_data.py` | download the data, look inside the `.mat` files |
| 1 | `src/load_data.py` | load the discharge cycles of a battery |
| 2 | `src/features.py` | per-cycle features, SOH and RUL labels |
| 3 | `src/train_models.py` | Random Forest and Gradient Boosting, leave-one-battery-out |
| 3b | `src/baselines.py` | simple baselines without machine learning |
| 4 | `src/quantile_rul.py` | RUL with a low / high range (quantile regression + conformal calibration) |
| 5 | `src/anomaly.py` | Isolation Forest flags unusually fast ageing |
| 6 | `src/explain.py` | permutation feature importance |
| 7 | `src/decision.py` | keep / second life / recycle |
| 8 | `src/tracking.py`, `src/export_runs.py` | MLflow experiment tracking |
| 9 | `src/lstm_model.py` | small PyTorch LSTM compared with the random forest |

</details>

<details>
<summary><b>Data and source</b> (click to open)</summary>

NASA Ames Prognostics Center of Excellence, *Battery Data Set* (B. Saha and K. Goebel, 2007).
I use batteries **B0005, B0006, B0007 and B0018**: 18650 Li-ion cells, rated **2.0 Ah**, cycled at 24 °C.
Charge: 1.5 A constant current to 4.2 V, then constant voltage. Discharge: 2 A constant current
until 2.7 / 2.5 / 2.2 / 2.5 V. The data structure is explained in [`docs/data_structure.md`](docs/data_structure.md).

**Source used:** the official NASA download (`https://phm-datasets.s3.amazonaws.com/NASA/5.+Battery+Data+Set.zip`,
linked from the [NASA PCoE data set repository](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/))
returned *403 Access Denied* in December 2026. `scripts/download_data.sh` tries it first and then falls back to a GitHub
mirror of the original files ([XiuzeZhou/RUL](https://github.com/XiuzeZhou/RUL), `datasets/NASA/`).
The mirrored files are the original MATLAB files created by NASA in October 2008.

| battery | discharge cycles | first SOH | last SOH | end of life (< 1.4 Ah) at cycle |
|---|---|---|---|---|
| B0005 | 168 | 92.8 % | 66.3 % | 125 |
| B0006 | 168 | 101.8 % | 59.3 % | 109 |
| B0007 | 168 | 94.6 % | 71.6 % | never reached |
| B0018 | 132 | 92.8 % | 67.1 % | 97 |

![Capacity fade](reports/figures/capacity_fade.png)

</details>

## How to run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
bash scripts/download_data.sh

python -m src.explore_data     # step 0: look at the raw data
python -m src.load_data        # step 1
python -m src.features         # step 2 -> data/processed/features.csv
python -m src.train_models     # step 3
python -m src.baselines        # step 3b
python -m src.quantile_rul     # step 4 (takes ~1 minute)
python -m src.anomaly          # step 5
python -m src.explain          # step 6
python -m src.decision         # step 7 (needs step 3)
python -m src.lstm_model       # step 9
python -m src.export_runs      # step 8: MLflow runs -> reports/mlflow_runs.csv

mlflow ui --backend-store-uri sqlite:///mlflow.db   # open http://127.0.0.1:5000
```

## Acknowledgements

B. Saha and K. Goebel (2007). "Battery Data Set", NASA Prognostics Data Repository, NASA Ames Research Center, Moffett Field, CA.
