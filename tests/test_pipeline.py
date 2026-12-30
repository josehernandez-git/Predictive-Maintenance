import json

import numpy as np
import pandas as pd
import pytest

from pdm import anomaly, features, ingest, models, policy, scheduling
from pdm.config import RAW, RESULTS


@pytest.mark.skipif(not (RAW / "train_FD001.txt").exists(), reason="NASA data not downloaded")
def test_counts_match_nasa():
    ingest.verify_checksums()
    r, rul = ingest.read_raw()
    n = r.groupby("split").apply(lambda d: d.groupby(["subset", "unit"]).ngroups)
    assert (n["train"], n["test"], len(rul), len(r)) == (709, 707, 707, 265256)


def test_holdout_is_split_by_engine(con):
    n = con.execute("SELECT role, count(*) FROM engines GROUP BY role").df().set_index("role").iloc[:, 0].to_dict()
    assert n == {"dev": 32, "holdout": 16, "test": 24}


def test_data_checks_catch_a_gap(con):
    con.execute("BEGIN")
    con.execute("DELETE FROM readings WHERE unit=1 AND cycle=5")
    with pytest.raises(ValueError, match="gaps"):
        ingest.checks(con)
    con.execute("ROLLBACK")


def test_no_future_leakage(con):
    """Deleting everything after cycle 60 must not change any feature at cycle 60 or before."""
    F = features.feature_names()
    q = features.sql(["holdout"])  # norms from other engines, so the cut cannot move them
    pickd = "subset='FD002' AND role='dev' AND cycle<=60"
    before = con.execute(f"SELECT * FROM ({q}) WHERE {pickd}").df()
    con.execute("BEGIN")
    con.execute("""DELETE FROM readings r USING engines e WHERE r.subset=e.subset AND r.split=e.split
                   AND r.unit=e.unit AND e.role='dev' AND r.cycle>60""")
    after = con.execute(f"SELECT * FROM ({q}) WHERE {pickd}").df()
    con.execute("ROLLBACK")
    assert len(before) == len(after) > 0
    np.testing.assert_allclose(before[F], after[F], atol=1e-7)


def test_folds_never_share_an_engine():
    class Spy:
        def fit(self, X, y):
            self.seen = set(X[:, 0]); return self
        def predict(self, X):
            assert not self.seen & set(X[:, 0]); return np.zeros(len(X))
    F = features.feature_names()
    d = pd.DataFrame(np.repeat(np.arange(20), 9)[:, None] * np.ones(len(F)), columns=F)
    d["unit"] = d.cycle.astype(int)
    models.oof(d, Spy, np.zeros(len(d)))


def test_nasa_score_punishes_late_more():
    assert models.nasa_score([50], [60]) > models.nasa_score([50], [40]) > 0
    assert models.nasa_score([50], [60]) == pytest.approx(np.e - 1)


def test_policy_arithmetic():
    d = pd.DataFrame({"unit": [1] * 100 + [2] * 50, "cycle": [*range(1, 101), *range(1, 51)]})
    pred = d.groupby("unit").cycle.transform("max") - d.cycle      # a perfect forecast
    o = policy.predictive(d, pred, 20, lead=10)
    assert o.planned.all() and o.used.tolist() == [90, 40]
    assert policy.rate(o, 1, 5) == pytest.approx(1000 * 2 / 130)
    late = policy.predictive(d, pred, 5, lead=10)                  # alert too late to act on
    assert not late.planned.any() and late.used.tolist() == [100, 50]


def test_alarm_needs_three_cycles_in_a_row():
    d = pd.DataFrame({"unit": 1, "cycle": range(1, 31)})
    t2 = np.zeros(30); t2[[14, 15]] = 9; t2[20:] = 9
    assert anomaly.alarm_cycle(d, t2, 1).loc[1] == 23


def test_interval_margin_counts_engines_equally():
    """99 rows of an easy engine must not hide one row each of nine hard ones."""
    d = pd.DataFrame({"unit": [0] * 99 + list(range(1, 10)), "cycle": 1, "rul": 50.0})
    lo, hi = np.full(108, 40.0), np.full(108, 60.0)
    lo[99:] = 57.0
    assert models.interval_margins(d, np.full(108, 50.0), lo, hi, 0.9)[0, 0] == pytest.approx(7)


def test_schedule_triage():
    """One slot: it goes to the engine it can save, not the doomed one or the healthy one."""
    first = scheduling.VISITS.min()
    life = np.array([[first - 5.0], [first + 5.0], [120.0]])
    t = scheduling.optimize(life, value=500, visits=np.array([first]))
    assert t.tolist() == [np.inf, first, np.inf]
    assert scheduling.urgent_first(life[:, 0], 95)[0] == first       # the common rule wastes it
    assert np.isinf(scheduling.reachable_first(life[:, 0], 95)[0])


def test_optimizer_never_loses_when_it_knows_the_truth():
    rng = np.random.default_rng(1)
    for _ in range(20):
        R = rng.integers(1, 150, 40).astype(float)
        cost = {n: scheduling.excess(R, t, 500).sum() for n, t in {
            "opt": scheduling.optimize(R[:, None], 500), "a": scheduling.reachable_first(R, 100),
            "b": scheduling.just_in_time(R, 1), "c": scheduling.urgent_first(R, 100)}.items()}
        assert cost["opt"] == min(cost.values())


def test_reported_results_are_consistent():
    m = json.loads((RESULTS / "metrics.json").read_text())
    p = {k: v["cost_per_1000_cycles"] for k, v in m["overall"]["policies"].items()}
    assert p["perfect_foresight"] <= p["predictive"] < p["fixed_interval"] < p["run_to_failure"]
