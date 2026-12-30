"""Which feature groups earn their place? Cross-validated on dev engines only, so the
official test engines are not used to make design choices. `python -m scripts.ablation`"""
import json

import duckdb

from pdm import features, models
from pdm.config import DB, RESULTS, SUBSETS


def main():
    con = duckdb.connect(str(DB), read_only=True)
    d = con.execute(features.sql(["dev"])).df()
    con.close()
    F = features.feature_names()
    groups = {"all features": F, "without engine age": F[1:],
              "without drift from own baseline": [f for f in F if not f.endswith("_drift")],
              "5-cycle averages only": [f for f in F if f.endswith("_m5")], "engine age only": ["cycle"]}
    out = {}
    for s in SUBSETS:
        x = d[(d.subset == s) & (d.role == "dev")].reset_index(drop=True)
        y = models.y_reg(x)
        out[s] = {k: models.rmse(y, models.oof(x, lambda: models.regressors()["boosting"], y, cols=f)) for k, f in groups.items()}
        print(s, {k: round(v, 2) for k, v in out[s].items()}, flush=True)
    (RESULTS / "ablation.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
