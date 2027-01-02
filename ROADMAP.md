# Roadmap

This project asks when a single Bradley-Terry score stops describing preference. Preference data are shaped before they are summarised:

1. **Select** — who gets compared, how often, and under what exposure rule.
2. **Compress** — why the winner won, including reasons and cycles that one scalar cannot retain.
3. **Drift** — when the underlying preference changes over time, annotators or deployment context.

## Done

- [x] Reproducible simulation of cyclic preferences and self-selected exposure (`simulation.py`).
- [x] Interactive Space: https://huggingface.co/spaces/nanditatomar/bradley-terry-miscalibration
- [x] Synthetic dataset: https://huggingface.co/datasets/nanditatomar/preference-feedback-synthetic
- [x] Drift simulation (`drift.py`): static vs recency-weighted vs rolling-window estimators over 20 periods of linear drift, with tests and CI.
- [x] Reason-aware model (`reasons.py`): per-reason Bradley-Terry vs scalar BT on held-out pairs, cycle mass and reason disagreement reported, shuffled-label failure mode, with tests.
- [x] Exposure/graph simulation (`exposure.py`): naive vs IPW vs ridge Bradley-Terry over a cross-community density sweep, calibration and ranking reported separately, Fisher-information SE checked against empirical SD, IPW effective-sample-size failure mode, with tests.
- [x] Endogenous-drift simulation (`feedback.py`): greedy vs exploration vs uniform leaderboard exposure with preference feedback, final Bradley-Terry fit scored against both current and uniform-exposure-counterfactual strengths, no-feedback ablation, wrong-early-leader lock-in rate, with tests.
- [x] Shelf-life simulation (`shelf_life.py`): analytic calibration expiry vs drift rate (shelf life scales as 1/rate, expiring after roughly a third of a logit of cumulative drift) and the zero-drift variance premium of recency weighting and rolling windows, with tests.

## Next

### Select: who gets compared
- [x] Add exposure-aware estimators (inverse-propensity weighting and ridge shrinkage), reporting calibration and ranking metrics separately (`exposure.py`).
- [x] Sweep comparison-graph density; report where rankings become graph artefacts (`exposure.py`). Community structure beyond two equal communities remains open.
- [ ] Publish selection diagnostics as a reusable checklist for preference datasets.

### Compress: why the winner won
- [x] Add a reason-aware / multi-dimensional preference model and compare it with scalar Bradley-Terry on held-out pairs (`reasons.py`).
- [x] Report cycle mass and reason disagreement alongside accuracy.
- [x] Failure mode documented: shuffled reason labels are worse than scalar BT, most clearly with thin data.
- [ ] Release reason-tagged examples with a data card stating what the tags do not capture.

### Drift: when preference moves
- [x] Simulate drifting preferences and stale comparison pools (`drift.py`).
- [x] Compare static, recency-weighted and rolling-window estimators.
- [x] Measure how long a fitted score stays calibrated as drift rate varies, including the variance cost of recency weighting when preferences are stable (`shelf_life.py`).
- [x] Simulate endogenous drift: exposure allocated by the leaderboard shifts true preference itself, so the final fit is calibrated for the manufactured present but not for the uniform-exposure counterfactual (`feedback.py`).
- [ ] Add drift diagnostics to the dashboard.

## Reproducibility bar

Every experiment should state its seed, data-generating process, exposure rule, estimator, metric and failure mode. A result that cannot be rerun from the repository is a claim, not evidence.

## Labels

`select`, `compress`, `drift`, `roadmap`, `experiment` and `reproducibility` track the three mechanisms and the work around them.
