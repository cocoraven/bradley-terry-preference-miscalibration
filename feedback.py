#!/usr/bin/env python3
"""
Case F -- Endogenous drift: the leaderboard manufactures the preference.

Companion to simulation.py (Cases A and B), drift.py (Case C),
reasons.py (Case D) and exposure.py (Case E). Illustrative artefact
only: synthetic data, fixed seed, standard library only. Not a
peer-reviewed research result, and no claim about any real system or
effect size.

Setup
-----
Six items whose initial true Bradley-Terry strengths are close together
(+0.25 down to -0.25, a total spread of 0.5 logits). For 20 periods the
comparison design is deliberately balanced -- every pair is compared
exactly 50 times per period -- so nothing here is selection on which
pairs exist (Case E) or how a pair is presented (Case B).

What differs between arms is *exposure outside the comparisons*: the
share of impressions each item receives, allocated by a leaderboard
policy, and whether exposure feeds back into true preference itself
(mere exposure / familiarity: theta moves toward the exposed item).

- greedy leaderboard: the current leader (shrunk cumulative win rate)
  receives 60% of impressions, the rest split evenly.
- exploration: the leader receives 40% (half greedy, half uniform).
- uniform exposure: every item receives 1/6. This is also the
  counterfactual the other arms are scored against: under uniform
  exposure true strengths never move.
- greedy, no feedback: the greedy policy runs, but exposure does not
  change preference (alpha = 0). The ablation that separates "the
  policy allocated exposure unevenly" from "exposure changed what
  users prefer".

Between periods, theta_i += alpha * (share_i - 1/6) with alpha = 0.12.
The final leaderboard is a Bradley-Terry fit on the last 4 periods.

The estimand is the point. The final fit is scored twice: against the
*current* true strengths (the preference the system has manufactured,
which it should describe well) and against the *uniform-exposure
counterfactual* strengths (what preference would have been had the
leaderboard never intervened, which is the initial strengths). A fit
can be calibrated for the first and badly wrong for the second, and
held-out data from the same policy cannot tell the two apart.

Run:  python3 feedback.py
"""

import itertools
import math
import random

SEED = 20270101
N_ITEMS = 6
N_PERIODS = 20
COMPARISONS_PER_PAIR = 50
WINDOW_PERIODS = 4
ALPHA = 0.12
REPLICATIONS = 400

# Initial (and uniform-exposure counterfactual) true strengths.
THETA_INITIAL = [0.25, 0.15, 0.05, -0.05, -0.15, -0.25]
PAIRS = list(itertools.combinations(range(N_ITEMS), 2))

# arm name -> (leader impression share, feedback strength alpha)
ARMS = {
    "greedy leaderboard": (0.60, ALPHA),
    "exploration": (0.40, ALPHA),
    "uniform exposure": (1.0 / N_ITEMS, ALPHA),
    "greedy, no feedback": (0.60, 0.0),
}


def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


def binomial(rng, n, p):
    """Binomial draw; binomialvariate is Python 3.12+, fall back if absent."""
    if hasattr(rng, "binomialvariate"):
        return rng.binomialvariate(n, p)
    return sum(1 for _ in range(n) if rng.random() < p)


def fit_bradley_terry(cells, epochs=120):
    """Fit BT scores by gradient ascent on aggregated pair counts.

    cells: dict (i, j) -> (wins_i, total). Scores centred to mean zero.
    """
    theta = [0.0] * N_ITEMS
    total = sum(t for _, t in cells.values())
    cell_list = [(i, j, w, t) for (i, j), (w, t) in cells.items()]
    for _ in range(epochs):
        grad = [0.0] * N_ITEMS
        for i, j, wins_i, n in cell_list:
            err = wins_i - n * sigmoid(theta[i] - theta[j])
            grad[i] += err
            grad[j] -= err
        for k in range(N_ITEMS):
            theta[k] += N_ITEMS * grad[k] / total
        mean = sum(theta) / N_ITEMS
        theta = [t - mean for t in theta]
    return theta


def mean_abs_error(theta, truth):
    return sum(abs(a - b) for a, b in zip(theta, truth)) / len(truth)


def run_replication(rng, leader_share, alpha):
    """One 20-period run of one arm. Returns a dict of raw outcomes."""
    theta = list(THETA_INITIAL)
    wins = [0] * N_ITEMS
    games = [0] * N_ITEMS
    window = {}
    early_leader = None

    for period in range(N_PERIODS):
        for i, j in PAIRS:
            wins_i = binomial(rng, COMPARISONS_PER_PAIR,
                              sigmoid(theta[i] - theta[j]))
            wins[i] += wins_i
            wins[j] += COMPARISONS_PER_PAIR - wins_i
            games[i] += COMPARISONS_PER_PAIR
            games[j] += COMPARISONS_PER_PAIR
            if period >= N_PERIODS - WINDOW_PERIODS:
                w, t = window.get((i, j), (0, 0))
                window[(i, j)] = (w + wins_i, t + COMPARISONS_PER_PAIR)

        # Leaderboard: shrunk cumulative win rate (prior of 20 games).
        leader = max(range(N_ITEMS),
                     key=lambda k: (wins[k] + 10) / (games[k] + 20))
        if period == 0:
            early_leader = leader
        if period == N_PERIODS - 1:
            break

        shares = [(1.0 - leader_share) / (N_ITEMS - 1)] * N_ITEMS
        shares[leader] = leader_share
        theta = [theta[k] + alpha * (shares[k] - 1.0 / N_ITEMS)
                 for k in range(N_ITEMS)]

    estimate = fit_bradley_terry(window)
    final_top = max(range(N_ITEMS), key=lambda k: theta[k])
    estimated_top = max(range(N_ITEMS), key=lambda k: estimate[k])
    return {
        "final_theta": theta,
        "estimate": estimate,
        "spread": max(theta) - min(theta),
        "mae_current": mean_abs_error(estimate, theta),
        "mae_counterfactual": mean_abs_error(estimate, THETA_INITIAL),
        "estimated_top_is_initial_best": estimated_top == 0,
        "early_leader": early_leader,
        "early_leader_wrong": early_leader != 0,
        "early_leader_became_final_top": early_leader == final_top,
        "manufactured_gain": theta[final_top] - THETA_INITIAL[final_top],
    }


def run(seed=SEED, replications=REPLICATIONS):
    """Run all arms; return {arm: summary dict}. Used by tests.

    Each replication uses the same seed in every arm, so the first
    period (and therefore the early leader) is identical across arms:
    differences afterwards are the policy, not different luck.
    """
    results = {}
    for arm, (leader_share, alpha) in ARMS.items():
        reps = [run_replication(random.Random(seed + r), leader_share, alpha)
                for r in range(replications)]
        wrong = [r for r in reps if r["early_leader_wrong"]]
        results[arm] = {
            "spread": sum(r["spread"] for r in reps) / replications,
            "mae_current": sum(r["mae_current"] for r in reps) / replications,
            "mae_counterfactual":
                sum(r["mae_counterfactual"] for r in reps) / replications,
            "top_is_initial_best":
                sum(r["estimated_top_is_initial_best"] for r in reps)
                / replications,
            "wrong_early_leader_rate": len(wrong) / replications,
            "wrong_early_leader_became_top":
                (sum(r["early_leader_became_final_top"] for r in wrong)
                 / len(wrong)) if wrong else 0.0,
            "manufactured_gain":
                sum(r["manufactured_gain"] for r in reps) / replications,
        }
    return results


def main():
    print("=" * 72)
    print("CASE F -- Endogenous drift (the leaderboard manufactures")
    print("          the preference it later measures)")
    print("=" * 72)
    print(f"\n{N_ITEMS} items, initial strengths +0.25 to -0.25 "
          f"(spread 0.500). {N_PERIODS} periods, every pair compared "
          f"{COMPARISONS_PER_PAIR} times per period (balanced by design).\n"
          f"Exposure feeds back into true preference with "
          f"alpha = {ALPHA} per period. {REPLICATIONS} replications "
          f"per arm, seed {SEED}, same seed across arms.\n"
          f"Final leaderboard: Bradley-Terry fit on the last "
          f"{WINDOW_PERIODS} periods.\n")
    results = run()
    print(f"  {'arm':<22}{'final':>7}{'BT MAE vs':>11}{'BT MAE vs':>11}"
          f"{'BT top =':>10}{'wrong early leader':>20}{'manufactured':>14}")
    print(f"  {'':<22}{'spread':>7}{'current':>11}{'counterf.':>11}"
          f"{'init. best':>10}{'became true top':>20}{'leader gain':>14}")
    for arm in ARMS:
        s = results[arm]
        print(f"  {arm:<22}{s['spread']:>7.3f}{s['mae_current']:>11.3f}"
              f"{s['mae_counterfactual']:>11.3f}"
              f"{s['top_is_initial_best']:>10.1%}"
              f"{s['wrong_early_leader_became_top']:>20.1%}"
              f"{s['manufactured_gain']:>+14.3f}")
    print("\nReading: the greedy leaderboard more than triples the true")
    print("spread, and the final Bradley-Terry fit describes that")
    print("manufactured present well (MAE vs current strengths barely")
    print("moves across arms). Scored against the uniform-exposure")
    print("counterfactual, the same fit is far off, because the leader's")
    print("advantage was largely created by the exposure the leaderboard")
    print("itself allocated. When the first-period leader was the wrong")
    print("item, greedy exposure makes it the genuinely most-preferred")
    print("item about half the time; exploration roughly halves that,")
    print("and with no feedback it never happens. None of this is visible")
    print("in held-out data from the same policy: the labels really do")
    print("favour the leader by the end. Whether that is a success or an")
    print("artefact depends on the estimand -- current preference, or")
    print("preference under neutral exposure -- and only a randomised")
    print("exposure holdout can measure the second.")


if __name__ == "__main__":
    main()
