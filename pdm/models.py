"""Remaining-life regression, 30-cycle failure classifier and prediction intervals."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import HORIZON, INTERVAL, RUL_CAP, SEED
from .features import feature_names

HGB = dict(max_iter=250, learning_rate=0.04, max_leaf_nodes=15, min_samples_leaf=100,
           l2_regularization=1.0, max_features=0.3, early_stopping=False, random_state=SEED)
BINS = np.array([0, 15, 30, 60, 90, 110])


def regressors():
    return {"ridge": make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
            "boosting": HistGradientBoostingRegressor(**HGB)}


def classifier():
    return HistGradientBoostingClassifier(**HGB)


def y_reg(d):
    return d.rul.clip(upper=RUL_CAP).to_numpy(float)


def y_clf(d):
    return (d.rul <= HORIZON).to_numpy(int)


def oof(d, model_fn, y, proba=False, folds=5, cols=None):
    """Out-of-fold predictions. Folds split by engine, so no engine is in both sides."""
    X, out = d[cols or feature_names()].to_numpy(), np.empty(len(d))
    for tr, va in GroupKFold(folds, shuffle=True, random_state=SEED).split(X, y, d.unit):
        m = model_fn().fit(X[tr], y[tr])
        out[va] = m.predict_proba(X[va])[:, 1] if proba else m.predict(X[va])
    return out


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def nasa_score(y, p):
    """PHM08 challenge score. Late predictions cost more than early ones. Lower is better."""
    e = np.asarray(p) - np.asarray(y)
    return float(np.sum(np.where(e < 0, np.exp(-e / 13), np.exp(e / 10)) - 1))


def quantile_model(q):
    return HistGradientBoostingRegressor(**{**HGB, "max_iter": 150, "learning_rate": 0.07}, loss="quantile", quantile=q)


def weighted_quantile(v, w, q):
    i = np.argsort(v)
    return float(v[i][min(np.searchsorted(np.cumsum(w[i]) / w.sum(), q), len(v) - 1)])


def interval_margins(d, pred, lo, hi, level=INTERVAL):
    """Conformal step: how far out-of-fold intervals must widen (or shrink, if negative) to
    cover `level`. Done separately by size of prediction, so ranges near failure are not
    padded to pay for misses far from it, and separately for the low and high end. Every ENGINE counts equally in each group."""
    y, b, side = y_reg(d), np.digitize(pred, BINS), (1 + level) / 2
    out = np.empty((len(BINS) + 1, 2))
    for k in range(len(out)):
        m = b == k if (b == k).sum() > 200 else np.ones(len(d), bool)
        w = (1 / d[m].groupby("unit").cycle.transform("size")).to_numpy()
        out[k] = [weighted_quantile((lo - y)[m], w, side), weighted_quantile((y - hi)[m], w, side)]
    return out


def apply_margins(margins, pred, lo, hi):
    m = margins[np.digitize(pred, BINS)]
    lo, hi = lo - m[:, 0], hi + m[:, 1]
    return np.clip(np.minimum(lo, hi), 0, RUL_CAP), np.clip(np.maximum(lo, hi), 0, RUL_CAP)


def error_table(true, pred, n=200):
    """Out-of-fold error quantiles by size of prediction: a simple predictive distribution."""
    err, b = np.asarray(true, float) - np.asarray(pred), np.digitize(pred, BINS)
    q = (np.arange(n) + 0.5) / n
    return np.array([np.quantile(err[b == k] if (b == k).sum() > 200 else err, q) for k in range(len(BINS) + 1)])


def life_draws(table, pred):
    """One row per engine: equally likely values of remaining life."""
    pred = np.asarray(pred, float)
    return np.clip(pred[:, None] + table[np.digitize(pred, BINS)], 0, RUL_CAP)
