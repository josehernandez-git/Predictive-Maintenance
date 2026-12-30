"""Unsupervised health monitoring: Hotelling T-squared on each engine's drift from
its own first ten cycles. No failure labels are used to fit it."""
import numpy as np

from .config import RUL_CAP, USED

DRIFT = [f"{s}_drift" for s in USED]
PERSIST = 3               # consecutive cycles over the limit before an alarm
MAX_EARLY_ALARMS = 0.05   # share of dev engines allowed to alarm with > RUL_CAP cycles left


def fit(d):
    ref = d[d.cycle.between(11, 40)][DRIFT].to_numpy()   # assumed healthy
    return ref.mean(0), np.linalg.pinv(np.cov(ref.T))


def score(model, d):
    mu, inv = model
    x = d[DRIFT].to_numpy() - mu
    return np.einsum("ij,jk,ik->i", x, inv, x)


def by_sensor(d):
    """Drift of each sensor in healthy standard deviations, to explain an alarm."""
    ref = d[d.cycle.between(11, 40)][DRIFT]
    mu, sd = ref.mean(), ref.std()
    return lambda rows: ((rows[DRIFT] - mu) / sd).set_axis(USED, axis=1)


def alarm_cycle(d, t2, limit):
    """First cycle of a sustained alarm per engine (NaN if never)."""
    over = (t2 > limit) & (d.cycle > 10).to_numpy()
    runs = over.astype(int)
    run = d.assign(o=runs).groupby("unit").o.transform(lambda s: s.rolling(PERSIST).sum())
    hit = d[(run == PERSIST).to_numpy()]
    return hit.groupby("unit").cycle.min().reindex(d.unit.unique())


def summary(d, t2, limit):
    first, life = alarm_cycle(d, t2, limit), d.groupby("unit").cycle.max()
    lead = life - first
    return {"engines": int(len(life)), "detected": int(first.notna().sum()),
            "early_alarms": int((lead > RUL_CAP).sum()),
            "median_lead_cycles": float(lead.median()),
            "detected_10_or_more_cycles_ahead": int((lead >= 10).sum())}


def tune_limit(d, t2):
    for lim in np.quantile(t2, np.arange(0.40, 0.996, 0.005)):
        s = summary(d, t2, lim)
        if s["early_alarms"] <= MAX_EARLY_ALARMS * s["engines"]:
            return float(lim)
    return float(t2.max())
