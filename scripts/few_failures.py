"""Real fleets rarely run engines to failure. How well does the failure classifier do
when only a few engines have failed, and do the survivors help? `python -m scripts.few_failures`

Survivors are cut at a random moment. A survivor's row is usable when we know the engine
lived at least HORIZON more cycles (label 0). Later rows are unknown and are dropped."""
import json

import duckdb
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score

from pdm import features, models
from pdm.config import DB, HORIZON, RESULTS, SEED

FAILED, REPEATS, SUBSET = [3, 5, 10, 20, 50, 100], 8, "FD004"


def main():
    with duckdb.connect(str(DB), read_only=True) as con:
        d = con.execute(f"SELECT * FROM ({features.sql(['dev'])}) WHERE subset = '{SUBSET}' AND split = 'train'").df()
    F = features.feature_names()
    dev, hold = d[d.role == "dev"], d[d.role == "holdout"]
    units, Xh, yh = dev.unit.unique(), hold[F].to_numpy(), models.y_clf(hold)
    life = dev.groupby("unit").cycle.max()
    rng, rows = np.random.default_rng(SEED), []
    for rep in range(REPEATS):
        order, frac = rng.permutation(units), pd.Series(rng.uniform(0.2, 0.95, len(units)), index=units)
        cut = (life * frac).astype(int)
        for k in FAILED:
            failed = dev[dev.unit.isin(order[:k])]
            alive = dev[dev.unit.isin(order[k:])]
            alive = alive[alive.cycle + HORIZON <= alive.unit.map(cut)]
            for name, tr in (("failed engines only", failed), ("failed engines and survivors", pd.concat([failed, alive]))):
                m = HistGradientBoostingClassifier(max_iter=80, learning_rate=0.08, max_leaf_nodes=15, max_features=0.3,
                                                   min_samples_leaf=20, l2_regularization=1.0, early_stopping=False, random_state=rep)
                p = m.fit(tr[F].to_numpy(), models.y_clf(tr)).predict_proba(Xh)[:, 1]
                rows.append({"failed": k, "data": name, "rep": rep, "ap": average_precision_score(yh, p),
                             "brier": float(np.mean((p - yh) ** 2))})
    o = pd.DataFrame(rows)
    t = o.groupby(["failed", "data"])[["ap", "brier"]].agg(["mean", "std"])
    print(t.round(3))
    out = [{"failed": int(k), "data": n, "average_precision": float(g.ap.mean()), "ap_sd": float(g.ap.std()), "brier": float(g.brier.mean())}
           for (k, n), g in o.groupby(["failed", "data"])]
    (RESULTS / "few_failures.json").write_text(json.dumps({"subset": SUBSET, "engines": len(units), "repeats": REPEATS, "rows": out}, indent=2))


if __name__ == "__main__":
    main()
