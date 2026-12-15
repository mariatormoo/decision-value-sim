# Accuracy vs. decision value

A small, fully reproducible Monte Carlo experiment on one question:

> If a model's forecasts get more accurate, how many portfolio decisions actually change, and where does the decision value come from?

![Where accuracy improves vs where decisions improve](figures/decision_value_profile.png)

## Headline result (base case, 2M draws, seed 42)

| Metric | Value |
|---|---|
| Forecast error (RMSE), model A to B | 3.00% to 2.50% (-16.7%) |
| Correlation between the two models' errors | 0.96 |
| Hold/act decisions changed | 6.7% |
| Net decision value, A to B | 0.847 to 0.919 (+8.6%; oracle: 1.197) |
| Cases within 1 pt of the threshold | 18.6% of cases, **77.6%** of the decision-value gain |
| Squared-error reduction beyond 4 pts from the threshold | **62.9%** of it, where 0.0% of decisions change |

The improvement does add value, but almost all of it comes from a narrow zone around the hold/act boundary. Most of the accuracy gain happens where no decision can change.

**Important:** the 6.7% depends on the models' errors being highly correlated (0.96), i.e. model B is an incremental update of model A. With less correlated errors, more decisions change (see the sensitivity table).

## Setup

All quantities are annual excess return, in %.

- True edge: `alpha ~ N(2, 3)`
- Model A forecast: `alpha + e_A`, `sd(e_A) = 3.0`
- Model B forecast: `alpha + e_B`, `sd(e_B) = 2.5`, `corr(e_A, e_B) = 0.96`
- Rule: act if the decision score exceeds 2%, else hold. The threshold stands in for costs, constraints and mandate limits.
- Decision score: the raw forecast (default) or, with `--shrink`, the Bayesian posterior mean `E[alpha | forecast]` under the N(2, 3) prior.

## Definitions

- **Decision value** (per opportunity): if the rule says act, the realised value is `alpha - threshold`; if it says hold, 0. Utility is linear and risk-neutral.
- **Benchmarks**: model A is the baseline; the *oracle* (acts exactly when `alpha > threshold`) is the upper bound.
- **Decision-value gain** = mean value under B's decisions minus mean value under A's decisions, on the same draws.
- **Attribution by zone**: each opportunity is assigned to a zone by `|score_A - threshold|`, how close the old model's score was to the boundary. A zone's gain is the sum of the per-opportunity value differences in it, divided by the total gain. The squared-error reduction (`err_A^2 - err_B^2`) is attributed the same way.
- **Chart**: the same attribution using the signed distance `score_A - threshold` in 0.5-pt bins. Cases beyond +/-10 pts fall outside the bins.

## Robustness

### Many seeds (base case, 1M draws each)

| Metric (base case, 20 seeds) | Mean | SD across seeds | Min | Max |
|---|---|---|---|---|
| RMSE reduction | 16.66% | 0.018 | 16.64% | 16.69% |
| Decisions changed | 6.71% | 0.023 | 6.68% | 6.76% |
| Value gain vs A | 8.63% | 0.068 | 8.52% | 8.76% |
| Cases within 1 pt | 18.64% | 0.037 | 18.58% | 18.72% |
| Value gain within 1 pt | 77.64% | 0.349 | 77.16% | 78.34% |
| Error reduction beyond 4 pts | 62.98% | 0.098 | 62.75% | 63.12% |

### One-at-a-time sensitivity (1M draws each)

| Scenario | RMSE reduction | Decisions changed | Value gain vs A | Cases within 1 pt | Value gain within 1 pt | Error reduction beyond 4 pts |
|---|---|---|---|---|---|---|
| Base case | 16.7% | 6.7% | 8.7% | 18.6% | 77.8% | 63.0% |
| Error correlation 0.90 | 16.7% | 10.1% | 8.8% | 18.6% | 66.6% | 69.1% |
| Error correlation 0.80 | 16.7% | 14.0% | 8.8% | 18.6% | 65.2% | 78.4% |
| Error correlation 0.60 | 16.7% | 19.7% | 8.8% | 18.6% | 73.1% | 93.8% |
| Bigger improvement (sd_b = 2.0) | 33.3% | 8.5% | 17.8% | 18.6% | 66.6% | 60.2% |
| Smaller improvement (sd_b = 2.8) | 6.7% | 6.3% | 3.5% | 18.6% | 84.8% | 71.5% |
| Threshold 0% | 16.7% | 6.1% | 3.7% | 16.7% | 77.9% | 61.9% |
| Threshold 4% | 16.7% | 6.1% | 64.6% | 16.7% | 77.7% | 61.8% |
| Noisier models (sd 4.0 -> 3.3) | 17.5% | 7.5% | 12.0% | 15.8% | 65.1% | 77.0% |
| Bayesian shrinkage, threshold 2% (= prior mean)* | 9.5% | 6.7% | 8.7% | 36.3% | 98.3% | 5.5% |
| Bayesian shrinkage, threshold 4%* | 9.5% | 4.7% | 24.6% | 24.0% | 96.5% | 17.2% |

\* With shrinkage the decision score is compressed towards the prior mean, so distances to the threshold are measured in compressed units and the "beyond 4 pts" column is not comparable to the other rows. With threshold = prior mean (2%), shrinkage does not move the decision boundary, so decisions are identical to the unshrunk case.

**Reading the table:** the share of the decision-value gain that comes from cases within 1 pt of the threshold stays between 65% and 85% in all non-shrinkage variants, and is above 95% with shrinkage. The share of decisions that change is more sensitive: from about 6% to about 20%, mainly through the error correlation.

## Run

```bash
pip install -r requirements.txt
python simulate.py --plot figures/decision_value_profile.png
python simulate.py --rho 0.6 --sd-b 2.0          # any parameter can be changed
python simulate.py --shrink --threshold 4        # Bayesian decision score
python experiments.py                            # seeds + sensitivity tables
pytest -q
```

## Tests

13 tests check: reproducibility; realised RMSE and error correlation match the inputs; value ordering (A < B < oracle) with the gain well above Monte Carlo error; the headline pattern; that shares sum to 1 and the chart profile matches the zone table; that identical models change nothing; that lower error correlation changes more decisions; that invalid parameters are rejected; and that the concentration holds under other settings, including shrinkage.

## Limitations

- **Binary decisions.** Real portfolios size positions continuously, which spreads accuracy gains more smoothly. The result relies on a hold/act boundary, as costs and no-trade bands create.
- **The threshold is given, not derived** from an explicit cost model.
- **Normal errors**, no fat tails or regime changes.
- **No portfolio effects**: no correlations between assets, no risk budget, no turnover dynamics.
- **No retraining or feedback** between decisions and data.
- Results are for these synthetic parameters. They are not a claim about any real model or fund.

## Context

The idea is not new. It follows from the value of information in decision theory, no-trade regions under transaction costs, and the fundamental law of active management (Grinold and Kahn). The "decision-focused learning" literature also studies models trained for decision quality rather than raw accuracy (for example, Elmachtoub and Grigas, "Smart Predict, then Optimize"). Verify the references before citing. This repository only puts numbers on the idea in a minimal setting.

## Possible next steps

- Continuous position sizing with explicit transaction costs.
- A decision-weighted error metric: weight each error by the probability that it flips the decision.
- Correlated assets and a risk budget.

## License

MIT. All data is synthetic; no data from any employer is used.
