"""Load the raw NASA text files into DuckDB and check them."""
import hashlib

import duckdb
import numpy as np
import pandas as pd

from .config import DB, HOLDOUT_FRAC, RAW, SEED, SENSORS, SUBSETS

COLS = ["unit", "cycle", "op1", "op2", "op3"] + SENSORS


def verify_checksums(raw=RAW):
    """Refuse to run on files that differ from the ones the reported results used."""
    for line in (RAW.parent / "SHA256SUMS").read_text().splitlines():
        want, name = line.split()
        if hashlib.sha256((raw / name).read_bytes()).hexdigest() != want:
            raise ValueError(f"{name} does not match data/SHA256SUMS")


def read_raw(raw=RAW):
    readings, rul = [], []
    for s in SUBSETS:
        for split in ("train", "test"):
            d = pd.read_csv(raw / f"{split}_{s}.txt", sep=r"\s+", header=None, names=COLS)
            d.insert(0, "split", split)
            d.insert(0, "subset", s)
            readings.append(d)
        r = pd.read_csv(raw / f"RUL_{s}.txt", header=None, names=["final_rul"])
        rul.append(pd.DataFrame({"subset": s, "unit": np.arange(1, len(r) + 1), "final_rul": r.final_rul}))
    return pd.concat(readings, ignore_index=True), pd.concat(rul, ignore_index=True)


def assign_roles(readings):
    """Split run-to-failure ENGINES (never rows) into dev and holdout."""
    e = readings[["subset", "split", "unit"]].drop_duplicates().reset_index(drop=True)
    e["role"] = "test"
    rng = np.random.default_rng(SEED)
    for s in SUBSETS:
        idx = e.index[(e.subset == s) & (e.split == "train")].to_numpy()
        held = rng.choice(idx, size=round(len(idx) * HOLDOUT_FRAC), replace=False)
        e.loc[idx, "role"] = "dev"
        e.loc[held, "role"] = "holdout"
    return e


def build(db=DB, raw=RAW, verify=True):
    if verify:
        verify_checksums(raw)
    readings, rul = read_raw(raw)
    engines = assign_roles(readings)
    db.parent.mkdir(parents=True, exist_ok=True)
    db.unlink(missing_ok=True)
    con = duckdb.connect(str(db))
    con.register("readings_df", readings)
    con.register("engines_df", engines.merge(rul.assign(split="test"), how="left", on=["subset", "split", "unit"]))
    con.execute("""
        CREATE TABLE engines AS SELECT subset, split, CAST(unit AS INT) unit, role,
               CAST(final_rul AS INT) final_rul FROM engines_df;
        ALTER TABLE engines ADD PRIMARY KEY (subset, split, unit);
        -- Six flight conditions sit at op1 = 0, 10, 20, 25, 35 and 42 (altitude, thousand ft).
        CREATE TABLE readings AS SELECT *, CAST(round(op1) AS INT) regime FROM readings_df;
        ALTER TABLE readings ADD PRIMARY KEY (subset, split, unit, cycle);
    """)
    checks(con)
    return con


CHECKS = {
    "missing values": "SELECT count(*) FROM readings WHERE " + " OR ".join(f"{c} IS NULL" for c in COLS),
    "gaps in cycle sequence": """SELECT count(*) FROM (SELECT max(cycle) - count(*) d, min(cycle) m
                                 FROM readings GROUP BY subset, split, unit) WHERE d <> 0 OR m <> 1""",
    "test engines without a true remaining life": "SELECT count(*) FROM engines WHERE split='test' AND final_rul IS NULL",
    "unknown flight condition": "SELECT count(*) FROM readings WHERE regime NOT IN (0,10,20,25,35,42)",
}


def checks(con):
    for name, sql in CHECKS.items():
        n = con.execute(sql).fetchone()[0]
        if n:
            raise ValueError(f"data check failed: {name} ({n} rows)")
