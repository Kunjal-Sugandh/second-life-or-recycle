# 🔋 Second Life or Recycle?

Predicting lithium-ion battery state of health (SOH) and remaining useful life (RUL) from the
NASA battery ageing data, and deciding whether an aged battery should be kept, reused or recycled.

*Work in progress — built step by step.*

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
bash scripts/download_data.sh
python -m src.explore_data
```

The data structure is explained in [`docs/data_structure.md`](docs/data_structure.md).
