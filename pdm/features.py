"""Feature engineering in SQL. Every window looks backwards only."""
from .config import USED


def feature_names():
    return (["cycle"] + [f"{s}_m5" for s in USED] + [f"{s}_m20" for s in USED]
            + [f"{s}_sd20" for s in USED] + [f"{s}_slope" for s in USED] + [f"{s}_drift" for s in USED])


def sql(stat_roles):
    """stat_roles: engine roles allowed to define 'normal' for each flight condition."""
    roles = ",".join(f"'{r}'" for r in stat_roles)
    stats = ", ".join(f"avg({s}) {s}_mu, stddev_samp({s}) {s}_sd" for s in USED)
    z = ", ".join(f"CASE WHEN n.{s}_sd > 1e-6 THEN (r.{s} - n.{s}_mu) / n.{s}_sd ELSE 0 END {s}" for s in USED)
    feats = ", ".join(
        f"avg({s}) OVER w5 {s}_m5, avg({s}) OVER w20 {s}_m20, "
        f"coalesce(stddev_samp({s}) OVER w20, 0) {s}_sd20, "
        f"CASE WHEN cycle >= 5 THEN regr_slope({s}, cycle) OVER w20 ELSE 0 END {s}_slope, "
        f"avg({s}) OVER w5 - avg(CASE WHEN cycle <= 10 THEN {s} END) OVER sofar {s}_drift" for s in USED)
    return f"""
    WITH norms AS (            -- what each sensor reads in each flight condition
        SELECT subset, regime, {stats}
        FROM readings JOIN engines USING (subset, split, unit)
        WHERE role IN ({roles}) GROUP BY subset, regime),
    z AS (                     -- same units for every sensor and condition
        SELECT r.subset, r.split, r.unit, r.cycle, e.role,
               max(r.cycle) OVER (PARTITION BY r.subset, r.split, r.unit)
                 + coalesce(e.final_rul, 0) - r.cycle AS rul, {z}
        FROM readings r JOIN engines e USING (subset, split, unit)
        JOIN norms n ON n.subset = r.subset AND n.regime = r.regime)
    SELECT subset, split, unit, cycle, role, rul, {feats}
    FROM z
    WINDOW w5  AS (PARTITION BY subset, split, unit ORDER BY cycle ROWS 4 PRECEDING),
           w20 AS (PARTITION BY subset, split, unit ORDER BY cycle ROWS 19 PRECEDING),
           sofar AS (PARTITION BY subset, split, unit ORDER BY cycle ROWS UNBOUNDED PRECEDING)
    ORDER BY subset, split, unit, cycle"""
