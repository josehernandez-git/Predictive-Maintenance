"""Raw files -> DuckDB -> features -> models -> measured results. `python run_pipeline.py`"""
import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

from pdm import anomaly, features, ingest, models, policy, scheduling
from pdm.config import FLEET, HORIZON, INTERVAL, PLANNED_COST, RESULTS, RUL_CAP, SEED, SUBSETS

RATIOS = [2, 3, 5, 10]    # unplanned cost as a multiple of planned cost
KEY = ["subset", "split", "unit", "cycle", "role", "rul"]
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:4.0f}s]", *a, flush=True)


def matrix(d):
    return d[features.feature_names()].to_numpy()


def tune_and_replay(dev, hold):
    """Everything here is fitted and tuned on dev engines, then replayed on holdout engines."""
    cv = {n: models.oof(dev, lambda n=n: models.regressors()[n], models.y_reg(dev)) for n in models.regressors()}
    score = {n: models.rmse(models.y_reg(dev), p) for n, p in cv.items()}
    best = min(score, key=score.get)
    dev["pred"] = cv[best]
    hold["pred"] = models.regressors()[best].fit(matrix(dev), models.y_reg(dev)).predict(matrix(hold))
    thr, age = policy.tune(dev, dev.pred)
    am = anomaly.fit(dev)
    lim = anomaly.tune_limit(dev, anomaly.score(am, dev))
    hold["t2"] = anomaly.score(am, hold) / lim
    info = {"cv_rmse": score, "chosen_model": best, "policy": {"alert_threshold": thr, "fixed_interval": age},
            "anomaly_holdout": anomaly.summary(hold, hold.t2.to_numpy(), 1.0)}
    return info, am, lim, policy.policies(hold, hold.pred, thr, age)


def official_test(tr, te, best):
    """Refit on every run-to-failure engine and predict NASA's test engines."""
    alpha = (1 - INTERVAL) / 2
    clf_oof = models.oof(tr, models.classifier, models.y_clf(tr), proba=True)
    p, r, th = precision_recall_curve(models.y_clf(tr), clf_oof)
    te["cut"] = float(th[np.argmax((2 * p * r / (p + r + 1e-12))[:-1])])
    lo, hi = (models.oof(tr, lambda q=q: models.quantile_model(q), models.y_reg(tr)) for q in (alpha, 1 - alpha))
    margins = models.interval_margins(tr, models.oof(tr, lambda: models.regressors()[best], models.y_reg(tr)), lo, hi)
    X, Z = matrix(tr), matrix(te)
    te["pred"] = models.regressors()[best].fit(X, models.y_reg(tr)).predict(Z)
    te["p_fail"] = models.classifier().fit(X, models.y_clf(tr)).predict_proba(Z)[:, 1]
    te["lo"], te["hi"] = models.apply_margins(margins, te.pred.to_numpy(), *(
        models.quantile_model(q).fit(X, models.y_reg(tr)).predict(Z) for q in (alpha, 1 - alpha)))
    last = te.groupby("unit").tail(1)
    y, y30, flag = models.y_reg(last), models.y_clf(last), (last.p_fail >= last.cut).to_numpy()
    return {"engines": len(last), "rmse": models.rmse(last.rul, last.pred), "rmse_capped": models.rmse(y, last.pred),
            "rmse_guess_mean": models.rmse(last.rul, np.full(len(last), models.y_reg(tr).mean())),
            "nasa_score": models.nasa_score(last.rul, last.pred),
            "interval_covered": int(((y >= last.lo) & (y <= last.hi)).sum()),
            "interval_mean_width": float((last.hi - last.lo).mean()),
            "interval_covered_near_failure": int(((y >= last.lo) & (y <= last.hi) & (last.pred <= 30)).sum()),
            "predicted_near_failure": int((last.pred <= 30).sum()),
            "failing_within_30": int(y30.sum()), "flagged": int(flag.sum()), "caught": int((flag & (y30 == 1)).sum()),
            "average_precision": float(average_precision_score(y30, last.p_fail))}


def snapshots(d, rng):
    """A random fleet: FLEET engines, each seen at one random moment of its life."""
    d = d[d.cycle >= 20]
    keys = d.key.unique()
    d = d[d.key.isin(rng.choice(keys, min(FLEET, len(keys)), replace=False))]
    return d.iloc[rng.permutation(len(d))].drop_duplicates("key")


def schedule_study(dev, hold, n_tune=60, n_eval=400):
    rng = np.random.default_rng(SEED)
    value = PLANNED_COST / dev.groupby("key").cycle.max().mean()
    table = models.error_table(models.y_reg(dev), dev.pred)
    tune = [snapshots(dev, rng) for _ in range(n_tune)]
    cost = lambda f, t: scheduling.excess(f.rul, t, value).sum()  # noqa: E731
    pick = lambda rule, grid: int(min(grid, key=lambda g: np.mean([cost(f, rule(f.pred.to_numpy(), g)) for f in tune])))  # noqa: E731
    rules = {"urgent_first": (scheduling.urgent_first, range(20, 126, 5)), "reachable_first": (scheduling.reachable_first, range(20, 126, 5)),
             "just_in_time": (scheduling.just_in_time, range(0, 41, 2))}
    best = {k: pick(*v) for k, v in rules.items()}
    rows = []
    for i in range(n_eval):
        f = snapshots(hold, rng)
        pred, R = f.pred.to_numpy(), f.rul.to_numpy()
        plans = {"no_visits": np.full(len(f), np.inf), **{k: rule(pred, best[k]) for k, (rule, _) in rules.items()},
                 "optimized": scheduling.optimize(models.life_draws(table, pred), value),
                 "perfect_foresight": scheduling.optimize(R[:, None], value)}
        for k, t in plans.items():
            rows.append({"fleet": i, "plan": k, "excess_cost": cost(f, t), "visits": int(np.isfinite(t).sum()),
                         "failures": int(np.where(np.isinf(t), R <= scheduling.END, R <= t).sum())})
    o = pd.DataFrame(rows)
    c = o.pivot(index="fleet", columns="plan", values="excess_cost")
    out = {"fleets": n_eval, "engines_per_fleet": FLEET, "slots": len(scheduling.VISITS), "tuned": best,
           "plans": o.groupby("plan")[["excess_cost", "failures", "visits"]].mean().to_dict("index")}
    for k in rules:
        out[f"saving_vs_{k}"] = float(1 - c.optimized.mean() / c[k].mean())
        out[f"fleets_better_than_{k}"] = float((c.optimized < c[k]).mean())
    return out, o


def sensitivity(devs, holds, ratio):
    """Retune both policies on dev for a different cost ratio, then replay holdout."""
    cost = dict(planned=PLANNED_COST, unplanned=ratio * PLANNED_COST)
    fx, pr = [], []
    for dev, hold in zip(devs, holds):
        thr, age = policy.tune(dev, dev.pred, **cost)
        p = policy.policies(hold, hold.pred, thr, age)
        fx.append(p["fixed_interval"]), pr.append(p["predictive"])
    s = policy.saving_ci(pd.concat(fx, ignore_index=True), pd.concat(pr, ignore_index=True), **cost)
    return {"unplanned_to_planned": ratio, "saving_vs_fixed_interval": s}


def main():
    con = ingest.build()
    dev_norm = con.execute(features.sql(["dev"])).df()              # tuning and replay
    full_norm = con.execute(features.sql(["dev", "holdout"])).df()  # final models
    con.close()
    log("features ready")
    res, tests, devs, holds, drift, replay = {}, [], [], [], [], {}
    for s in SUBSETS:
        dev, hold = (dev_norm[(dev_norm.subset == s) & (dev_norm.role == r)].reset_index(drop=True) for r in ("dev", "holdout"))
        tr, te = (full_norm[(full_norm.subset == s) & (full_norm.split == r)].reset_index(drop=True) for r in ("train", "test"))
        res[s], am, lim, outcomes = tune_and_replay(dev, hold)
        for k, o in outcomes.items():
            replay.setdefault(k, []).append(o.assign(subset=s).reset_index())
        res[s]["test"] = official_test(tr, te, res[s]["chosen_model"])
        te["t2"] = anomaly.score(am, te) / lim
        te["alert_threshold"] = res[s]["policy"]["alert_threshold"]
        last = te.groupby("unit").tail(1)
        z = anomaly.by_sensor(dev)(last).assign(subset=s, unit=last.unit)
        drift.append(z.melt(["subset", "unit"], var_name="sensor", value_name="drift_sd"))
        for d in (dev, hold):
            d["key"] = s + "-" + d.unit.astype(str)
        tests.append(te), devs.append(dev), holds.append(hold)
        log(s, json.dumps(res[s]["test"]))

    O = {k: pd.concat(v, ignore_index=True) for k, v in replay.items()}
    T, A = [res[s]["test"] for s in SUBSETS], [res[s]["anomaly_holdout"] for s in SUBSETS]
    total = lambda rows, k: sum(r[k] for r in rows)  # noqa: E731
    res["overall"] = {
        "policies": {k: {"cost_per_1000_cycles": policy.rate(o), "in_service_failures": int((~o.planned).sum()), "engines": len(o),
                         "share_of_life_used": float(o.used.sum() / o.life.sum())} for k, o in O.items()},
        "saving_vs_run_to_failure": policy.saving_ci(O["run_to_failure"], O["predictive"]),
        "saving_vs_fixed_interval": policy.saving_ci(O["fixed_interval"], O["predictive"]),
        "test_engines": total(T, "engines"), "test_failing_within_30": total(T, "failing_within_30"),
        "test_flagged": total(T, "flagged"), "test_caught": total(T, "caught"),
        "interval_nominal": INTERVAL, "interval_coverage": total(T, "interval_covered") / total(T, "engines"),
        "interval_covered_near_failure": total(T, "interval_covered_near_failure"), "predicted_near_failure": total(T, "predicted_near_failure"),
        "anomaly": {k: total(A, k) for k in ("engines", "detected", "early_alarms", "detected_10_or_more_cycles_ahead")},
        "horizon": HORIZON}
    res["sensitivity"] = [sensitivity(devs, holds, k) for k in RATIOS]
    res["scheduling"], sched = schedule_study(pd.concat(devs, ignore_index=True), pd.concat(holds, ignore_index=True))

    RESULTS.mkdir(exist_ok=True)
    cols = KEY + ["pred"]
    pred = pd.concat([t[cols + ["t2", "p_fail", "lo", "hi", "alert_threshold"]] for t in tests]
                     + [h[cols + ["t2"]] for h in holds] + [d[cols] for d in devs], ignore_index=True)
    pred = pred.astype({c: "float32" for c in ("pred", "t2", "p_fail", "lo", "hi", "alert_threshold")})
    pred.to_parquet(RESULTS / "predictions.parquet", index=False, compression="zstd")
    pd.concat(drift, ignore_index=True).to_parquet(RESULTS / "drift.parquet", index=False)
    sched.to_parquet(RESULTS / "schedules.parquet", index=False)
    (RESULTS / "metrics.json").write_text(json.dumps(res, indent=2))
    log(json.dumps({k: res[k] for k in ("overall", "scheduling")}, indent=2))


if __name__ == "__main__":
    main()
