"""Compare maintenance policies by replaying engines that ran to failure."""
import numpy as np
import pandas as pd

from .config import LEAD_TIME, PLANNED_COST, SEED, UNPLANNED_COST

THRESHOLDS = np.arange(10, 101, 2)


def first_alert(d, pred, threshold):
    """First cycle where predicted remaining life is at or below the threshold."""
    hit = d[np.asarray(pred) <= threshold]
    return hit.groupby("unit").cycle.min().reindex(d.unit.unique()).astype(float)


def outcomes(life, action):
    """action = cycle of the planned shop visit (NaN: none). Fails first if action >= life."""
    planned = (action < life).to_numpy()
    return pd.DataFrame({"life": life.to_numpy(), "planned": planned,
                         "used": np.where(planned, action, life)}, index=life.index)


def rate(o, planned=PLANNED_COST, unplanned=UNPLANNED_COST):
    """Long-run cost per 1,000 cycles (renewal reward: total cost / total cycles)."""
    return float(1000 * np.where(o.planned, planned, unplanned).sum() / o.used.sum())


def predictive(d, pred, threshold, lead=LEAD_TIME):
    life = d.groupby("unit").cycle.max()
    return outcomes(life, first_alert(d, pred, threshold).reindex(life.index) + lead)


def fixed(life, age):
    return outcomes(life, pd.Series(float(age), index=life.index))


def tune(d, pred, planned=PLANNED_COST, unplanned=UNPLANNED_COST, lead=LEAD_TIME):
    """Pick the best alert threshold and the best fixed interval on dev engines."""
    life = d.groupby("unit").cycle.max()
    t = min(THRESHOLDS, key=lambda k: rate(predictive(d, pred, k, lead), planned, unplanned))
    a = min(range(50, int(life.max()) + 1, 5), key=lambda k: rate(fixed(life, k), planned, unplanned))
    return int(t), int(a)


def policies(d, pred, threshold, age, lead=LEAD_TIME):
    life = d.groupby("unit").cycle.max()
    return {"run_to_failure": outcomes(life, pd.Series(np.nan, index=life.index)),
            "fixed_interval": fixed(life, age),
            "predictive": predictive(d, pred, threshold, lead),
            "perfect_foresight": outcomes(life, life - 1.0)}


def saving_ci(a, b, n=5000, **cost):
    """Percent cost-rate reduction of b versus a, with a bootstrap over engines."""
    rng, k = np.random.default_rng(SEED), len(a)
    draws = []
    for _ in range(n):
        i = rng.integers(0, k, k)
        draws.append(1 - rate(b.iloc[i], **cost) / rate(a.iloc[i], **cost))
    return [float(x) for x in (1 - rate(b, **cost) / rate(a, **cost), *np.quantile(draws, [0.025, 0.975]))]
