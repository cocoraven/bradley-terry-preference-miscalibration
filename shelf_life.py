#!/usr/bin/env python3
"""
Case G -- How long does a fitted score stay calibrated?

Companion to drift.py (Case C). Illustrative artefact only: synthetic
data, fixed seed, standard library only. Not a peer-reviewed research
result, and no claim about any real system or effect size.

Case C showed a pooled fit going stale under one fast drift. Case G
asks the operational questions that leaves open:

1. Shelf life. A score fitted perfectly today is deployed and never
   refitted. How many periods until its mean absolute calibration
   error against the *current* truth crosses 0.05, as a function of
   drift rate? (Analytic: no sampling noise, so this isolates drift
   from estimation error.)

2. The variance cost of staying current. Three estimators fitted on
   20 periods of history (static pooled, recency-weighted with a
   4-period half-life, rolling last-4-period window) are scored
   against current truth across drift rates, including zero drift.
   Recency weighting is insurance: what is the premium when nothing
   is drifting, and at what drift rate does it start paying out?

Drift model: strengths start at [+1.2, +0.6, 0, -0.6, -1.2] and move
proportionally toward reversal, theta_k(t) = theta_k(0) * (1 -
rate * t / 1.2), so `rate` is the strongest item's velocity in
logits per period. Case C's full reversal over 19 periods is
rate ~= 0.126.

Run:  python3 shelf_life.py
"""

import random
import statistics

from drift import (
    THETA_START,
    draw_comparisons,
    fit_weighted_bradley_terry,
    mean_abs_error,
    sigmoid,
)

SEED = 20270102
DRIFT_RATES = [0.0, 0.01, 0.03, 0.06, 0.12]
CALIBRATION_THRESHOLD = 0.05
MAX_HORIZON = 200
N_PERIODS = 20
COMPARISONS_PER_PERIOD = 1000
REPLICATIONS = 30
HALF_LIFE_PERIODS = 4.0
WINDOW_PERIODS = 4


def true_theta_at(period, rate):
    """True strengths `period` periods after fitting, at drift `rate`."""
    scale = 1.0 - rate * period / abs(THETA_START[0])
    return [theta * scale for theta in THETA_START]


def calibration_error(fitted, truth):
    """Mean |predicted - true| win probability over all ordered pairs."""
    errors = [
        abs(sigmoid(fitted[i] - fitted[j]) - sigmoid(truth[i] - truth[j]))
        for i in range(len(truth))
        for j in range(len(truth))
        if i != j
    ]
    return sum(errors) / len(errors)


def shelf_life(rate, threshold=CALIBRATION_THRESHOLD):
    """First horizon where a perfect fit's calibration error exceeds
    `threshold`, or None if it never does within MAX_HORIZON."""
    for horizon in range(MAX_HORIZON + 1):
        if calibration_error(THETA_START, true_theta_at(horizon, rate)) > threshold:
            return horizon
    return None


def estimator_weights():
    return {
        "static": [1.0] * N_PERIODS,
        "recency": [
            0.5 ** ((N_PERIODS - 1 - p) / HALF_LIFE_PERIODS)
            for p in range(N_PERIODS)
        ],
        "rolling": [
            1.0 if p >= N_PERIODS - WINDOW_PERIODS else 0.0
            for p in range(N_PERIODS)
        ],
    }


def run(replications=REPLICATIONS, seed=SEED):
    """Return {'shelf_life': {rate: periods|None},
    'estimators': {rate: {name: {'mae_mean', 'mae_sd'}}}}.

    The same seed is reused for every drift rate within a replication
    (paired design), so differences across rates are drift, not luck.
    """
    shelf = {rate: shelf_life(rate) for rate in DRIFT_RATES}
    weights = estimator_weights()
    estimators = {}
    for rate in DRIFT_RATES:
        maes = {name: [] for name in weights}
        truth_now = true_theta_at(N_PERIODS - 1, rate)
        for rep in range(replications):
            rng = random.Random(seed + rep)
            periods = [
                draw_comparisons(
                    rng, true_theta_at(p, rate), COMPARISONS_PER_PERIOD
                )
                for p in range(N_PERIODS)
            ]
            for name, w in weights.items():
                theta = fit_weighted_bradley_terry(periods, w)
                maes[name].append(mean_abs_error(theta, truth_now))
        estimators[rate] = {
            name: {
                "mae_mean": statistics.mean(values),
                "mae_sd": statistics.pstdev(values),
            }
            for name, values in maes.items()
        }
    return {"shelf_life": shelf, "estimators": estimators}


def main():
    results = run()

    print("=" * 72)
    print("CASE G -- Shelf life of a fitted score, and the cost of currency")
    print("=" * 72)
    print("\nDrift rate is the strongest item's velocity, logits per period.")
    print("Case C's full reversal is rate ~= 0.126.\n")

    print(f"1. Shelf life: periods until a perfect fit's mean calibration")
    print(f"   error crosses {CALIBRATION_THRESHOLD:.2f} (analytic, no sampling noise)\n")
    print(f"{'drift rate':>12}{'shelf life':>14}{'cumulative drift':>20}")
    for rate, life in results["shelf_life"].items():
        if life is None:
            print(f"{rate:>12.2f}{'>' + str(MAX_HORIZON):>14}{'--':>20}")
        else:
            print(f"{rate:>12.2f}{life:>14}{rate * life:>17.2f} lg")
    print("\n   Shelf life scales as 1/rate: what expires a score is cumulative")
    print("   drift, roughly a third of a logit for the strongest item here,")
    print("   not calendar time. A refit cadence chosen without a drift-rate")
    print("   estimate is a guess wearing a schedule.")

    print(f"\n2. Estimators fitted on {N_PERIODS} periods x "
          f"{COMPARISONS_PER_PERIOD} comparisons,")
    print(f"   scored vs current truth, {REPLICATIONS} paired replications "
          f"(seed {SEED}).")
    print("   MAE mean (SD across replications).\n")
    print(f"{'drift rate':>12}{'static':>18}{'recency hl=4':>18}{'rolling 4':>18}")
    for rate, est in results["estimators"].items():
        row = f"{rate:>12.2f}"
        for name in ("static", "recency", "rolling"):
            row += f"{est[name]['mae_mean']:>11.3f} ({est[name]['mae_sd']:.3f})"
        print(row)
    print("\n   At zero drift the pooled fit is best and the rolling window")
    print("   pays roughly 2-3x its error for currency it did not need: that")
    print("   gap is the insurance premium. The premium is worth paying")
    print("   almost immediately once drift is real, recency weighting wins")
    print("   first at slow drift, and the hard window wins once drift is")
    print("   fast. There is no universally right window, only a window")
    print("   matched to a measured drift rate, and the zero-drift row is")
    print("   the price of guessing wrong in the cautious direction.")


if __name__ == "__main__":
    main()
