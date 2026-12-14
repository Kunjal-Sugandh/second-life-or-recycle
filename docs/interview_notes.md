# Interview notes — how I would explain each step

## Step 0 — Data and setup
I used NASA's battery ageing data: four Li-ion cells that were charged and discharged again and again until they had
lost about 30 % of their capacity. Each battery is one MATLAB file, which I load with `scipy.io.loadmat`. Inside is a
list of tests in time order: charge, discharge and impedance measurements. Before processing anything I printed the
structure and wrote it down, so I knew that only the discharge cycles contain the capacity I want to predict.
The official NASA link was blocked, so my download script falls back to a mirror of the original files.

## Step 1 — Loading
I wrote small functions that load one battery and keep only its discharge cycles. Each cycle becomes a simple
dictionary with the time series (voltage, current, temperature) and the measured capacity. Keeping loading separate
from feature engineering makes the code easier to test and reuse.

## Step 2 — Features and labels
Each discharge cycle becomes one row. From the time series I compute things like how long it takes until the voltage
falls below 3.2 V, the discharge duration, the maximum temperature and the average current. SOH is the capacity
divided by the rated 2 Ah. RUL is how many cycles are left until the capacity first drops below 1.4 Ah, NASA's
end-of-life. One battery, B0007, never reaches that point, so it has no RUL label and I only use it for SOH.
I make sure capacity is never an input for SOH, because that would be leakage.

## Step 3 — Models and validation
I compared a Random Forest and Gradient Boosting. The key decision is the validation: leave-one-battery-out. I train
on three batteries and test on the fourth, which the model has never seen, and repeat for every battery. A random
split would leak information because neighbouring cycles of one battery are almost identical. SOH is predicted within
about 1 percentage point; RUL is off by about 11 cycles, partly because trees cannot predict a longer life than they
have seen in training.

## Step 4 — Uncertainty
A single RUL number is not enough for a real decision, so I trained three gradient boosting models with quantile loss:
the 10 %, 50 % and 90 % quantiles. The band between the 10 % and 90 % predictions should contain the true RUL 80 % of
the time. On new batteries it only did so 29 % of the time, so the intervals were too narrow. The reason is that the real
uncertainty comes from differences between batteries, which the model cannot learn from two training batteries.
I fixed it with conformal calibration: inside the training data I hold out one battery at a time, measure how far the
truth falls outside the band, and widen the band by the 80th percentile of those misses. The test battery is never
used for this. Average coverage went from 29 % to 79.9 %, right at the target, but the band is wider (about 40 cycles),
which is the honest price of knowing so little about battery-to-battery differences.

## Step 5 — Anomaly detection
I described how fast each battery ages per cycle: the capacity change, a rolling slope and the drop versus the recent
average. Isolation Forest finds points that are easy to separate from the rest with random splits, which means they are
unusual. It found two kinds: sudden capacity jumps after rest periods, called capacity regeneration, and steep drops,
which mostly happen right after such a jump. I separate the two by the sign of the capacity change, because only fast
loss is a warning sign.

## Step 6 — Explainability
Permutation importance shuffles one feature on the test battery and measures how much worse the model gets. For SOH, the
discharge duration and voltage drop time matter most, which makes physical sense: at constant current, capacity is
current times time. For RUL the cycle number dominates. I do this on a held-out battery so I measure what generalises,
not what the model memorised.

## Step 7 — Decision rule
I turn SOH into an action: keep above 80 %, second life between 60 % and 80 %, recycle below 60 %. 80 % is the usual end
of first life for EV batteries, and 60 % a common lower limit for stationary storage, below which resistance, heat and
safety become a problem. Three batteries end in second life and B0006 in recycle. Using the model's predicted SOH gives
the same decision in about 96 % of cycles, but it misses B0006's recycle decision because no training battery got that weak.

## Step 8 — Experiment tracking
Every model run logs its settings, the error per test battery and its plots to MLflow. That way I can compare runs
later, see exactly which settings produced which result, and reproduce it. I also export a small table of the runs
for the README.

## Step 9 — LSTM
The LSTM looks at the last ten cycles instead of one, to see if the history helps. It reached about the same accuracy as
the random forest, so with only four batteries the simpler model is the better choice. My first run was much worse; the
cause was a nearly constant feature (average current) that became huge after scaling for one battery. Neural networks need
careful scaling, tree models do not.

## Limitations I would mention
Only four batteries from one lab, constant temperature and constant current. SOH is easier here than in real life
because a full constant-current discharge almost measures capacity directly. RUL for B0007 is censored, and the calibrated
uncertainty band is still uneven per battery. With more batteries (e.g. other NASA groups or the Stanford/MIT data set) I would expect
better RUL and better-calibrated intervals.
