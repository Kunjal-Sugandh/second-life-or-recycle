"""Step 0: look inside one NASA battery file before we process anything.

Run:  python -m src.explore_data
"""
from collections import Counter

import scipy.io

BATTERIES = ["B0005", "B0006", "B0007", "B0018"]


def explore_battery(battery_id):
    # simplify_cells=True turns MATLAB structs into normal Python dicts and lists
    mat = scipy.io.loadmat(f"data/raw/{battery_id}.mat", simplify_cells=True)
    cycles = mat[battery_id]["cycle"]  # a list, one entry per charge / discharge / impedance test

    print(f"\n===== {battery_id} =====")
    print("Top-level keys in the file:", [k for k in mat.keys() if not k.startswith("__")])
    print("Number of cycles (all types):", len(cycles))
    print("Cycles by type:", dict(Counter(c["type"] for c in cycles)))

    # Show which measurements each type of cycle contains (first example of each type)
    seen = set()
    for c in cycles:
        if c["type"] in seen:
            continue
        seen.add(c["type"])
        print(f"\n  First '{c['type']}' cycle:")
        print("    keys:", list(c.keys()))
        print("    ambient_temperature:", c["ambient_temperature"], "°C   start time:", c["time"])
        for name, value in c["data"].items():
            shape = getattr(value, "shape", "scalar")
            print(f"    data['{name}']: shape {shape}")

    # Capacity is stored once per discharge cycle
    capacities = [c["data"]["Capacity"] for c in cycles if c["type"] == "discharge"]
    print(f"\n  Discharge cycles: {len(capacities)}")
    print(f"  First capacity: {capacities[0]:.3f} Ah   Last capacity: {capacities[-1]:.3f} Ah")
    print(f"  Min voltage in first discharge: {min(cycles_of(cycles, 'discharge')[0]['data']['Voltage_measured']):.2f} V")


def cycles_of(cycles, cycle_type):
    return [c for c in cycles if c["type"] == cycle_type]


if __name__ == "__main__":
    for battery in BATTERIES:
        explore_battery(battery)
