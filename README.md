# Engine predictive maintenance

[![tests](../../actions/workflows/tests.yml/badge.svg)](../../actions/workflows/tests.yml)

When should you service an engine? Too early wastes life. Too late means a failure in service. This project predicts how many flights each engine has left, says how sure it is, and books scarce shop time where it saves the most.

![One engine: predicted life, uncertainty and the sensors that changed](docs/engine.png)

**Data:** NASA C-MAPSS, a public set of *simulated* turbofan engines (1,416 engines, 265,256 readings). One cycle is one flight. **Dollar costs are assumptions**, and you can change the main ones in the dashboard.

## Results

| Question | Answer | Tested on |
|---|---|---|
| Does it catch engines about to fail? | **154 of 159** engines with 30 or fewer cycles left, and 154 of its 163 alerts were right | 707 official test engines |
| Can you trust its 90% range? | The range held the true value for **91%** of engines | same |
| Is it cheaper than a fixed schedule? | **40% lower cost per cycle** than the best fixed interval (95% interval: 35% to 45%). Between 32% and 40% across the four cost ratios tried | 213 engines kept out of tuning |
| Does optimizing the shop schedule help? | **8% lower cost** than the best simple rule, and 51% lower than plain "most urgent first" | 400 random fleets drawn from the same 213 engines |

RMSE for remaining life is 12.1, 23.5, 12.2 and 24.4 cycles on NASA's four engine groups. Guessing the average gives 43 to 55. The two larger errors come mostly from healthy engines: predictions stop at 125 cycles, and those groups include engines with up to 195 left.

## See it

Shop schedule: which engine gets which opening, and which cannot wait for one.

![Shop schedule](docs/schedule.png)

Policy costs: move the assumptions and both policies are tuned again.

![Policy costs](docs/costs.png)

## How it works

```mermaid
flowchart LR
  A[NASA text files] --> B[DuckDB<br/>checked tables]
  B --> C[SQL window features<br/>looking backwards only]
  C --> D[Life left<br/>+ 90% range]
  C --> E[Drift alarm<br/>no failure labels]
  D --> F[When to service<br/>cost replay]
  D --> G[Who gets the shop<br/>assignment optimizer]
  E --> H[Dashboard]
  F --> H
  G --> H
```

- **Features** ([`pdm/features.py`](pdm/features.py)). Each sensor is standardized within its flight condition, so altitude is not mistaken for wear. The strongest feature group is drift from the engine's own first ten flights. Without it, cross-validated error rises by 3 to 5 cycles.
- **Forecast** ([`pdm/models.py`](pdm/models.py)). Gradient boosting, with ridge regression as the baseline. Ranges use conformalized quantile regression, calibrated separately by distance from failure.
- **Drift alarm** ([`pdm/anomaly.py`](pdm/anomaly.py)). Hotelling's T-squared on sensor drift. It alarmed at least 10 cycles ahead on 210 of 213 engines, and more than 125 cycles early on 12.
- **Cost replay** ([`pdm/policy.py`](pdm/policy.py)). Total cost over total cycles, compared across run to failure, a fixed interval and predictive maintenance.
- **Shop schedule** ([`pdm/scheduling.py`](pdm/scheduling.py)). A linear assignment of engines to openings that minimizes expected cost over the predicted range of outcomes.

## What I learned

- **Triage matters more than optimization.** "Most urgent first" spends openings on engines that will fail before they reach the shop. Skipping those closes most of the gap. The optimizer adds the last 8%, and beat that better rule in 60% of fleets.
- **Ranges need care.** My first method covered 87% instead of 90%, because it was too confident about healthy-looking engines. I revised it after seeing that, so 91% is not a blind test. Engines predicted above 110 cycles are still covered only 85% of the time.
- **A few failures go a long way.** On the hardest group, a classifier trained on 10 failed engines reached an average precision of 0.90, against 0.94 with 100. Adding engines that had not failed yet made no clear difference.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py               # opens on the saved results
```

To rebuild everything from the raw data:

```bash
python -m scripts.fetch_data       # downloads from NASA and checks every file
python run_pipeline.py             # about 2 minutes
python -m scripts.few_failures     # optional study
python -m scripts.ablation         # optional: which features matter
pip install pytest && python -m pytest
```

The tests use a small synthetic fleet, so they need no download. One of them deletes the future and confirms that no past feature changes.

## Limits

- The data is simulated, and every training engine fails. Real sensors drop out and get replaced.
- Engine age helps here (error rises by 2 to 3 cycles without it) and may help less in a fleet with mixed histories.
- Savings depend on assumed costs, a 10-cycle lead time and shop size.

## Data and license

NASA states no license for the dataset, so the raw files are not included. `results/` holds this project's predictions. The files come from [NASA's dataset page](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data). Reference: A. Saxena, K. Goebel, D. Simon and N. Eklund, "Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation", PHM08, 2008.

The code is under the [MIT License](LICENSE).
