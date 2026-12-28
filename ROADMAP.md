# Roadmap

This project asks when a single Bradley-Terry score stops describing preference. Preference data are shaped before they are summarised:

1. **Select** — who gets compared, how often, and under what exposure rule.
2. **Compress** — why the winner won, including reasons and cycles that one scalar cannot retain.
3. **Drift** — when the underlying preference changes over time, annotators or deployment context.

## Done

- [x] Reproducible simulation of cyclic preferences and self-selected exposure (`simulation.py`).
- [x] Interactive Space: https://huggingface.co/spaces/nanditatomar/bradley-terry-preference-miscalibration
- [x] Synthetic dataset: https://huggingface.co/datasets/nanditatomar/bradley-terry-preference-miscalibration-synthetic
- [x] Write-up: *When Bradley-Terry Lies*.

## Next

### Select: who gets compared
- [ ] Add exposure-aware estimators (inverse-propensity weighting and graph-aware corrections), reporting calibration and ranking metrics separately.
- [ ] Sweep comparison-graph density and community structure; report where rankings become graph artefacts.
- [ ] Publish selection diagnostics as a reusable checklist for preference datasets.

### Compress: why the winner won
- [ ] Add a reason-aware / multi-dimensional preference model and compare it with scalar Bradley-Terry on held-out pairs.
- [ ] Report cycle mass and reason disagreement alongside accuracy.
- [ ] Release reason-tagged examples with a data card stating what the tags do not capture.

### Drift: when preference moves
- [ ] Simulate drifting preferences and stale comparison pools; measure how long a fitted score stays calibrated.
- [ ] Compare static, recency-weighted and rolling-window estimators.
- [ ] Add drift diagnostics to the dashboard.

## Reproducibility bar

Every experiment should state its seed, data-generating process, exposure rule, estimator, metric and failure mode. A result that cannot be rerun from the repository is a claim, not evidence.

## Labels

`select`, `compress`, `drift`, `roadmap`, `experiment` and `reproducibility` track the three mechanisms and the work around them.
