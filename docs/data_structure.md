# The NASA battery data, in plain English

Source: NASA Ames Prognostics Center of Excellence, "Battery Data Set"
(B. Saha and K. Goebel, 2007). Four 18650 Li-ion cells, rated capacity **2.0 Ah**,
tested at room temperature (24 °C).

The official download (`https://phm-datasets.s3.amazonaws.com/NASA/5.+Battery+Data+Set.zip`)
returned *403 Access Denied* in December 2026, so `scripts/download_data.sh` falls back to a
GitHub mirror of the original `.mat` files ([XiuzeZhou/RUL](https://github.com/XiuzeZhou/RUL),
folder `datasets/NASA`). The files are MATLAB v5 files created in October 2008, i.e. the original NASA files.

## One file per battery

`scipy.io.loadmat("data/raw/B0005.mat", simplify_cells=True)` gives a dictionary with one key, `"B0005"`.
Inside it, `["cycle"]` is a **list of tests in the order they were run**. Every entry is a dictionary:

| key | meaning |
|---|---|
| `type` | `"charge"`, `"discharge"` or `"impedance"` |
| `ambient_temperature` | room temperature in °C (24 for all four batteries) |
| `time` | start time as a MATLAB date vector `[year, month, day, hour, minute, second]` |
| `data` | the measurements of this test (a dictionary of arrays) |

## What is inside `data`

**Charge** (constant current 1.5 A until 4.2 V, then constant voltage until the current falls to 20 mA):
`Voltage_measured`, `Current_measured`, `Temperature_measured`, `Current_charge`, `Voltage_charge`, `Time` (seconds).

**Discharge** (constant current 2 A until a cut-off voltage):
the same time series with `Current_load` / `Voltage_load` instead of the charge versions, **plus `Capacity`**,
one number in Ah: how much charge the battery delivered in this cycle. This is the number that fades with age.

**Impedance** (EIS measurement):
`Sense_current`, `Battery_current`, `Current_ratio`, `Battery_impedance`, `Rectified_Impedance`,
and two scalars: `Re` (electrolyte resistance) and `Rct` (charge-transfer resistance), both in ohms.

## The real numbers (from `python -m src.explore_data`)

| battery | all tests | charge | discharge | impedance | discharge cut-off (NASA README) | first capacity | last capacity |
|---|---|---|---|---|---|---|---|
| B0005 | 616 | 170 | 168 | 278 | 2.7 V | 1.856 Ah | 1.325 Ah |
| B0006 | 616 | 170 | 168 | 278 | 2.5 V | 2.035 Ah | 1.186 Ah |
| B0007 | 616 | 170 | 168 | 278 | 2.2 V | 1.891 Ah | 1.432 Ah |
| B0018 | 319 | 134 | 132 | 53  | 2.5 V | 1.855 Ah | 1.341 Ah |

A discharge cycle has about 200–370 measurement points (one every ~10–20 seconds).

## What this means for the project

- We only need the **discharge** cycles: each one becomes one row in our feature table.
- **SOH** (state of health) = capacity / 2.0 Ah × 100 %. B0006 starts slightly above 100 % (2.035 Ah).
- **End of life** in NASA's experiment is 30 % fade, i.e. capacity below **1.4 Ah** (70 % SOH).
  B0007 never gets there (last capacity 1.432 Ah), so it has no known remaining useful life (RUL).
- The cut-off voltages differ per battery (2.7 / 2.5 / 2.2 / 2.5 V), so a feature such as
  "time until the voltage drops below 3.2 V" is fairer than "total discharge time".
