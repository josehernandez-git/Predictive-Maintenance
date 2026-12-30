"""Give scarce shop slots to the right engines at the right time.

Every engine needs a shop visit eventually, so only the EXCESS cost matters:
  serviced at cycle t while still healthy -> the life thrown away, (R - t) * value per cycle
  fails before its visit                  -> unplanned cost minus planned cost
  not serviced and survives the plan      -> nothing
R is remaining life. The optimizer sees only its predicted distribution."""
import numpy as np
from scipy.optimize import linear_sum_assignment

from .config import LEAD_TIME, PERIOD, PERIODS, PLANNED_COST, SLOTS, UNPLANNED_COST

VISITS = np.repeat(LEAD_TIME + PERIOD * np.arange(PERIODS), SLOTS)  # cycle of each slot
END = LEAD_TIME + PERIOD * PERIODS                                  # plan horizon


def excess(R, t, value, extra=UNPLANNED_COST - PLANNED_COST):
    """Cost of a visit at t (np.inf: no visit) for remaining life R."""
    R, t = np.asarray(R, float), np.asarray(t, float)
    none = np.isinf(t)
    wasted = np.where(none, 0.0, (R - np.where(none, 0.0, t)) * value)
    return np.where(np.where(none, R <= END, R <= t), extra, wasted)


def optimize(draws, value, visits=VISITS):
    """Minimum expected excess cost: a linear assignment of engines to slots or to 'wait'."""
    n = len(draws)
    slot = np.stack([excess(draws, t, value).mean(1) for t in visits], axis=1)
    wait = np.repeat(excess(draws, np.inf, value).mean(1)[:, None], n, axis=1)
    _, col = linear_sum_assignment(np.hstack([slot, wait]))
    return np.append(visits, np.full(n, np.inf))[col]


def urgent_first(pred, cutoff):
    """Common rule: shortest predicted life first, into the earliest open slot."""
    t = np.full(len(pred), np.inf)
    queue = [i for i in np.argsort(pred) if pred[i] <= cutoff][:len(VISITS)]
    t[queue] = VISITS[:len(queue)]
    return t


def reachable_first(pred, cutoff):
    """Stronger rule: the same queue, but skip engines predicted to fail before the slot,
    so a visit is never booked for an engine that cannot be saved."""
    t, queue = np.full(len(pred), np.inf), [i for i in np.argsort(pred) if pred[i] <= cutoff]
    for v in VISITS:
        while queue and pred[queue[0]] <= v:
            queue.pop(0)
        if not queue:
            break
        t[queue.pop(0)] = v
    return t


def just_in_time(pred, margin):
    """Strongest rule tried: most urgent first, latest open slot at least `margin` cycles
    before predicted failure, skipping engines with no such slot."""
    t, open_ = np.full(len(pred), np.inf), list(VISITS)
    for i in np.argsort(pred):
        ok = [v for v in open_ if v <= pred[i] - margin]
        if ok and pred[i] <= END + margin:
            t[i] = max(ok)
            open_.remove(t[i])
    return t
