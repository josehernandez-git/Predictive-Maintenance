"""A small synthetic fleet in NASA's file format, so the tests need no download."""
import numpy as np
import pytest

from pdm import ingest
from pdm.config import SENSORS, SUBSETS, USED

REGIMES = np.array([[0, 0, 100], [10, 0.25, 100], [20, 0.7, 100], [25, 0.62, 60], [35, 0.84, 100], [42, 0.84, 100]])


def engine(rng, unit, life, seen, many):
    t = np.arange(1, seen + 1)
    ops = REGIMES[rng.integers(0, 6, seen) if many else np.zeros(seen, int)]
    wear = np.exp((t - life) / 25)
    cols = [500 + 3 * ops[:, 0] + (4 * wear + rng.normal(0, 0.5, seen) if s in USED else 0) for s in SENSORS]
    return np.column_stack([np.full(seen, unit), t, ops, *cols])


@pytest.fixture(scope="session")
def con(tmp_path_factory):
    raw, rng = tmp_path_factory.mktemp("raw"), np.random.default_rng(0)
    for s in SUBSETS:
        many, rul = s in ("FD002", "FD004"), []
        train = [engine(rng, u, n, n, many) for u, n in enumerate(rng.integers(120, 200, 12), 1)]
        test = []
        for u, n in enumerate(rng.integers(120, 200, 6), 1):
            seen = int(n * rng.uniform(0.3, 0.9))
            test.append(engine(rng, u, n, seen, many)), rul.append(n - seen)
        np.savetxt(raw / f"train_{s}.txt", np.vstack(train), fmt="%.4f")
        np.savetxt(raw / f"test_{s}.txt", np.vstack(test), fmt="%.4f")
        np.savetxt(raw / f"RUL_{s}.txt", rul, fmt="%d")
    return ingest.build(raw / "t.duckdb", raw, verify=False)
