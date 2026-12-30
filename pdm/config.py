from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
DB = ROOT / "data" / "pdm.duckdb"
RESULTS = ROOT / "results"

SUBSETS = ["FD001", "FD002", "FD003", "FD004"]
SENSORS = [f"s{i}" for i in range(1, 22)]
# Sensors that move once operating conditions are removed. The other seven are
# constant or nearly so (checked in tests/test_data.py).
USED = ["s2", "s3", "s4", "s7", "s8", "s9", "s11", "s12", "s13", "s14", "s15", "s17", "s20", "s21"]

RUL_CAP = 125        # cycles. Sensors carry no wear signal far from failure.
HORIZON = 30         # cycles. "Will it fail within the next 30 flights?"
SEED = 20261230
HOLDOUT_FRAC = 0.30  # share of run-to-failure engines never used for tuning
INTERVAL = 0.90      # nominal coverage of the remaining-life interval

# ASSUMED costs, for illustration only. They are not from the dataset.
PLANNED_COST = 100_000
UNPLANNED_COST = 500_000
LEAD_TIME = 10       # cycles needed between an alert and the shop visit

# Shop scheduling: a fleet snapshot and a shop with few openings.
FLEET = 60           # engines per simulated fleet
PERIOD = 5           # cycles per scheduling period
PERIODS = 12         # so the plan covers LEAD_TIME + 55 cycles
SLOTS = 2            # engines the shop can take per period

SENSOR_NAMES = {
    "s2": "Low-pressure compressor outlet temperature", "s3": "High-pressure compressor outlet temperature",
    "s4": "Low-pressure turbine outlet temperature", "s7": "High-pressure compressor outlet pressure",
    "s8": "Fan speed", "s9": "Core speed", "s11": "High-pressure compressor static pressure",
    "s12": "Fuel flow to pressure ratio", "s13": "Corrected fan speed", "s14": "Corrected core speed",
    "s15": "Bypass ratio", "s17": "Bleed enthalpy", "s20": "High-pressure turbine coolant bleed",
    "s21": "Low-pressure turbine coolant bleed"}
