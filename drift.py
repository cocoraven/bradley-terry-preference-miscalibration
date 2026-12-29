#!/usr/bin/env python3
"""
Case C -- Drifting preferences and stale comparison pools.

Companion to simulation.py (Cases A and B). Illustrative artefact only:
synthetic data, fixed seed, standard library only. Not a peer-reviewed
research result, and no claim about any real system or effect size.

Setup
-----
Five items whose true Bradley-Terry strengths drift linearly over
20 periods. The item that starts strongest ends weakest and vice versa,
so a score fitted on the pooled history is a confident answer to a
question nobody is asking any more: it describes the average past,
not the present.

Three estimators are fitted at the end of period 20 and scored against
the *current* true strengths, plus log loss on fresh comparisons drawn
under the current strengths:

- static:          all 20 periods pooled, equal weight (the stale pool)
- recency-weighted: all periods, weight halving every 4 periods of age
- rolling window:  only the last 4 periods

Run:  python3 drift.py
"""

import math
import random

SEED = 20261229
N_ITEMS = 5
N_PERIODS = 20
COMPARISONS_PER_PERIOD = 1500
N_TEST = 20000
HALF_LIFE_PERIODS = 4.0
WINDOW_PERIODS = 4

# True strengths at period 0 and period N_PERIODS - 1. Linear in between.
THETA_START = [1.2, 0.6, 0.0, -0.6, -1.2]
THETA_END = [-1.2, -0.6, 0.0, 0.6, 1.2]


def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


def true_theta(period):
    """True strengths in `period` (0-indexed), linear drift."""
    frac = period / (N_PERIODS - 1)
    return [s + frac * (e - s) for s, e in zip(THETA_START, THETA_END)]


def draw_comparisons(rng, theta, n):
    comparisons = []
    for _ in range(n):
        i, j = rng.sample(range(N_ITEMS), 2)
        winner = i if rng.random() < sigmoid(theta[i] - theta[j]) else j
        comparisons.append((i, j, winner))
    return comparisons


def fit_weighted_bradley_terry(periods, weights, lr=0.5, epochs=3000):
    """Fit BT scores by full-batch gradient ascent on weighted log-likelihood.

    periods: list of comparison lists, one per period.
    weights: per-period weight, parallel to `periods`. Zero-weight periods
             are skipped. Scores are centred to mean zero (identifiability).
    """
    cells = {}
    total_weight = 0.0
    for comparisons, w in zip(periods, weights):
        if w == 0.0:
            continue
        total_weight += w * len(comparisons)
        for i, j, winner in comparisons:
            wins_i, total = cells.get((i, j), (0.0, 0.0))
            cells[(i, j)] = (wins_i + w * (1 if winner == i else 0),
                             total + w)
    cell_list = [(i, j, wins_i, total)
                 for (i, j), (wins_i, total) in cells.items()]

    theta = [0.0] * N_ITEMS
    for epoch in range(epochs):
        grad = [0.0] * N_ITEMS
        for i, j, wins_i, total in cell_list:
            err = wins_i - total * sigmoid(theta[i] - theta[j])
            grad[i] += err
            grad[j] -= err
        step = lr / (1.0 + epoch / 500.0)
        for t in range(N_ITEMS):
            theta[t] += step * grad[t] / total_weight * 10.0
        mean = sum(theta) / N_ITEMS
        theta = [t - mean for t in theta]
    return theta


def mean_abs_error(theta, truth):
    return sum(abs(a - b) for a, b in zip(theta, truth)) / len(truth)


def log_loss(comparisons, theta):
    total = 0.0
    for i, j, winner in comparisons:
        p = min(max(sigmoid(theta[i] - theta[j]), 1e-9), 1.0 - 1e-9)
        total += -math.log(p) if winner == i else -math.log(1.0 - p)
    return total / len(comparisons)


def run(seed=SEED):
    """Run the simulation; return a dict of results (used by tests)."""
    rng = random.Random(seed)
    periods = [draw_comparisons(rng, true_theta(p), COMPARISONS_PER_PERIOD)
               for p in range(N_PERIODS)]
    truth_now = true_theta(N_PERIODS - 1)
    test = draw_comparisons(rng, truth_now, N_TEST)

    estimators = {
        "static (all 20 periods pooled)": [1.0] * N_PERIODS,
        "recency-weighted (half-life 4)": [
            0.5 ** ((N_PERIODS - 1 - p) / HALF_LIFE_PERIODS)
            for p in range(N_PERIODS)
        ],
        "rolling window (last 4 periods)": [
            1.0 if p >= N_PERIODS - WINDOW_PERIODS else 0.0
            for p in range(N_PERIODS)
        ],
    }

    results = {}
    for name, weights in estimators.items():
        theta = fit_weighted_bradley_terry(periods, weights)
        results[name] = {
            "theta": theta,
            "mae": mean_abs_error(theta, truth_now),
            "log_loss": log_loss(test, theta),
        }
    results["_truth_now"] = truth_now
    results["_oracle_log_loss"] = log_loss(test, truth_now)
    return results


def main():
    results = run()
    truth_now = results.pop("_truth_now")
    oracle_ll = results.pop("_oracle_log_loss")
    items = ["V", "W", "X", "Y", "Z"]

    print("=" * 72)
    print("CASE C -- Drifting preferences (the stale comparison pool)")
    print("=" * 72)
    print(f"\n{N_PERIODS} periods, {COMPARISONS_PER_PERIOD} comparisons each. "
          f"True strengths drift")
    print("linearly from [+1.2, +0.6, 0, -0.6, -1.2] to its exact reverse,")
    print("so the strongest item ends weakest. Estimators are fitted at the")
    print("end and scored against the current truth.\n")

    header = f"{'item':<6}{'true now':>10}"
    for name in results:
        header += f"{name.split(' (')[0]:>20}"
    print(header)
    for k, item in enumerate(items):
        row = f"{item:<6}{truth_now[k]:>+10.2f}"
        for res in results.values():
            row += f"{res['theta'][k]:>+20.3f}"
        print(row)

    print()
    for name, res in results.items():
        print(f"{name:<38} MAE vs current truth {res['mae']:.3f}   "
              f"test log loss {res['log_loss']:.3f}")
    print(f"{'oracle (true current strengths)':<38} "
          f"{'':>23}test log loss {oracle_ll:.3f}")

    print("\nReading: the pooled fit is not noisy, it is *stale*. It averages")
    print("twenty periods of a moving target and reports strengths close to")
    print("zero for items whose current gap is 2.4 logits. Recency weighting")
    print("and a rolling window trade sample size for currency and recover")
    print("most of the current ranking. A held-out split drawn from the same")
    print("stale pool would not catch this: it would reward the pooled fit")
    print("for describing the past. Validation has to be time-split, and the")
    print("age of the comparison pool is part of the model, whether it is")
    print("logged or not.")


if __name__ == "__main__":
    main()
