"""Step 1: functions to load the NASA battery cycles.

Run:  python -m src.load_data
"""
from datetime import datetime

import scipy.io

DATA_DIR = "data/raw"
BATTERIES = ["B0005", "B0006", "B0007", "B0018"]
RATED_CAPACITY = 2.0  # Ah, from the NASA description


def load_cycles(battery_id):
    """Return the list of all cycles (charge, discharge, impedance) of one battery."""
    mat = scipy.io.loadmat(f"{DATA_DIR}/{battery_id}.mat", simplify_cells=True)
    return mat[battery_id]["cycle"]


def matlab_time_to_datetime(time_vector):
    """MATLAB stores time as [year, month, day, hour, minute, second]."""
    year, month, day, hour, minute, second = time_vector
    return datetime(int(year), int(month), int(day), int(hour), int(minute), int(second))


def load_discharge_cycles(battery_id):
    """Return only the discharge cycles, each as a simple dict.

    Every dict has the battery id, the discharge number (1, 2, 3, ...),
    the start time, the ambient temperature and the measured arrays.
    """
    discharges = []
    for cycle in load_cycles(battery_id):
        if cycle["type"] != "discharge":
            continue
        data = cycle["data"]
        discharges.append({
            "battery_id": battery_id,
            "cycle_number": len(discharges) + 1,
            "start_time": matlab_time_to_datetime(cycle["time"]),
            "ambient_temperature": cycle["ambient_temperature"],
            "time": data["Time"],                    # seconds since start of the discharge
            "voltage": data["Voltage_measured"],     # V
            "current": data["Current_measured"],     # A (negative = discharging)
            "temperature": data["Temperature_measured"],  # °C
            "capacity": data["Capacity"],            # Ah delivered in this cycle
        })
    return discharges


def load_all_batteries(battery_ids=BATTERIES):
    """Dictionary {battery_id: list of discharge cycles}."""
    return {battery_id: load_discharge_cycles(battery_id) for battery_id in battery_ids}


if __name__ == "__main__":
    all_data = load_all_batteries()
    for battery_id, discharges in all_data.items():
        first, last = discharges[0], discharges[-1]
        print(f"{battery_id}: {len(discharges)} discharge cycles, "
              f"{first['start_time']:%Y-%m-%d} to {last['start_time']:%Y-%m-%d}, "
              f"capacity {first['capacity']:.3f} -> {last['capacity']:.3f} Ah")
