#!/usr/bin/env python3
"""
Where Bradley-Terry miscalibrates: two small, reproducible simulations.

Illustrative artefact only -- synthetic data, fixed seed, standard library
only. Not a peer-reviewed research result.

Case A -- Reason-compressed cyclic preferences.
    A beats B on price, B beats C on speed, C beats A on trust. Each pairwise
    preference is strong (75%), but no scalar score per item can represent a
    cycle. A Bradley-Terry (BT) fit is forced to predict ~50% everywhere,
    erasing real, predictable structure. The winner label compressed away
    *why* the winner won.

Case B -- Self-selected exposure.
    Five items have known true strengths. The serving system decides which
    item gets the prominent first slot (worth +0.9 logits) and, exploring,
    gives that slot mostly to weaker items. A naive BT fit that ignores
    exposure/position attributes the slot boost to the items themselves:
    weak items are inflated, the ranking compresses, and predictions are
    miscalibrated on balanced exposure. Logging the exposure and fitting a
    position term recovers the truth.

Run:  python3 simulation.py
"""

import math
import random

SEED = 20261228


def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


def fit_bradley_terry(n_items, comparisons, position=None, lr=0.5, epochs=3000):
    """Fit BT scores by full-batch gradient ascent on the log-likelihood.

    comparisons: list of (i, j, winner) with winner in {i, j}.
    position:    optional list parallel to comparisons giving the index of
                 the item shown in the prominent slot; when provided, one
                 extra parameter (the slot boost) is fitted jointly.
    Returns (theta, gamma) where gamma is None if position was not fitted.
    Scores are centred to mean zero for identifiability.
    """
    # Aggregate identical cells first: the gradient only depends on counts,
    # so this is exact and turns 20k rows into a handful of weighted cells.
    cells = {}
    for k, (i, j, winner) in enumerate(comparisons):
        first = position[k] if position is not None else None
        key = (i, j, first)
        wins_i, total = cells.get(key, (0, 0))
        cells[key] = (wins_i + (1 if winner == i else 0), total + 1)
    cell_list = [(i, j, first, wins_i, total)
                 for (i, j, first), (wins_i, total) in cells.items()]

    theta = [0.0] * n_items
    gamma = 0.0
    n = len(comparisons)
    for epoch in range(epochs):
        grad = [0.0] * n_items
        grad_gamma = 0.0
        for i, j, first, wins_i, total in cell_list:
            logit = theta[i] - theta[j]
            if position is not None:
                logit += gamma if first == i else -gamma
            p_i = sigmoid(logit)
            err = wins_i - total * p_i
            grad[i] += err
            grad[j] -= err
            if position is not None:
                grad_gamma += err if first == i else -err
        step = lr / (1.0 + epoch / 500.0)
        for t in range(n_items):
            theta[t] += step * grad[t] / n * 10.0
        if position is not None:
            gamma += step * grad_gamma / n * 10.0
        mean = sum(theta) / n_items
        theta = [t - mean for t in theta]
    return theta, (gamma if position is not None else None)


def log_loss(comparisons, predict):
    """Mean log loss; predict(i, j) -> P(i beats j)."""
    total = 0.0
    for i, j, winner in comparisons:
        p = min(max(predict(i, j), 1e-9), 1.0 - 1e-9)
        total += -math.log(p) if winner == i else -math.log(1.0 - p)
    return total / len(comparisons)


def accuracy(comparisons, predict):
    correct = sum(
        1 for i, j, winner in comparisons
        if (predict(i, j) >= 0.5) == (winner == i)
    )
    return correct / len(comparisons)


# --------------------------------------------------------------------------
# Case A: reason-compressed cycle
# --------------------------------------------------------------------------

def case_a(rng):
    print("=" * 72)
    print("CASE A -- Reason-compressed cyclic preferences (price/speed/trust)")
    print("=" * 72)
    items = ["A", "B", "C"]
    # True pairwise win probabilities. Each pair is decided on a different
    # reason, and the reasons cycle: no item is simply "best".
    true_p = {(0, 1): 0.75, (1, 2): 0.75, (2, 0): 0.75}  # P(first beats second)
    reason = {(0, 1): "price", (1, 2): "speed", (2, 0): "trust"}
    n_per_pair = 3000

    comparisons = []
    wins = {pair: 0 for pair in true_p}
    for (i, j), p in true_p.items():
        for _ in range(n_per_pair):
            winner = i if rng.random() < p else j
            comparisons.append((i, j, winner))
            if winner == i:
                wins[(i, j)] += 1

    theta, _ = fit_bradley_terry(3, comparisons)

    print(f"\n{n_per_pair} comparisons per pair, {len(comparisons)} total. "
          f"True win probability is 0.75 in the cyclic direction.\n")
    print(f"{'pair':<8}{'reason':<9}{'true P':>8}{'observed':>10}"
          f"{'BT predicts':>13}{'abs. error':>12}")
    errors = []
    for (i, j), p in true_p.items():
        observed = wins[(i, j)] / n_per_pair
        bt_p = sigmoid(theta[i] - theta[j])
        errors.append(abs(bt_p - p))
        print(f"{items[i]} vs {items[j]:<5}{reason[(i, j)]:<9}{p:>8.2f}"
              f"{observed:>10.3f}{bt_p:>13.3f}{abs(bt_p - p):>12.3f}")

    print("\nFitted BT scores (scalar strength per item):")
    for name, t in zip(items, theta):
        print(f"  {name}: {t:+.3f}")

    bt_predict = lambda i, j: sigmoid(theta[i] - theta[j])
    def oracle_predict(i, j):
        return true_p[(i, j)] if (i, j) in true_p else 1.0 - true_p[(j, i)]
    print(f"\nMean calibration error of BT vs true pairwise probabilities: "
          f"{sum(errors) / len(errors):.3f}")
    print(f"Log loss on the observed comparisons:  BT {log_loss(comparisons, bt_predict):.3f}"
          f"   reason-aware oracle {log_loss(comparisons, oracle_predict):.3f}")
    print(f"Winner-prediction accuracy:            BT {accuracy(comparisons, bt_predict):.3f}"
          f"   reason-aware oracle {accuracy(comparisons, oracle_predict):.3f}")
    print("\nReading: every pairwise preference is strong and predictable, yet")
    print("BT -- one scalar per item -- must call all three pairs coin flips.")
    print("The label recorded *who* won and compressed away *why*; the cycle")
    print("lives in the reasons, so a reason-free model cannot see it.")


# --------------------------------------------------------------------------
# Case B: self-selected exposure
# --------------------------------------------------------------------------

def case_b(rng):
    print("\n" + "=" * 72)
    print("CASE B -- Self-selected exposure (the system picks the prominent slot)")
    print("=" * 72)
    items = ["V", "W", "X", "Y", "Z"]
    true_theta = [1.2, 0.6, 0.0, -0.6, -1.2]
    slot_boost = 0.9          # logits, for the item shown first/prominently
    weak_first_prob = 0.85    # exploration policy: weaker item usually first
    n_train = 20000
    n_test = 20000

    def draw(n, policy):
        comparisons, positions = [], []
        for _ in range(n):
            i, j = rng.sample(range(len(items)), 2)
            if policy == "exploration":
                weaker, stronger = (i, j) if true_theta[i] < true_theta[j] else (j, i)
                first = weaker if rng.random() < weak_first_prob else stronger
            else:  # balanced exposure
                first = i if rng.random() < 0.5 else j
            logit = true_theta[i] - true_theta[j] + (
                slot_boost if first == i else -slot_boost)
            winner = i if rng.random() < sigmoid(logit) else j
            comparisons.append((i, j, winner))
            positions.append(first)
        return comparisons, positions

    train, train_pos = draw(n_train, "exploration")
    test, test_pos = draw(n_test, "balanced")

    naive_theta, _ = fit_bradley_terry(len(items), train)
    aware_theta, aware_gamma = fit_bradley_terry(
        len(items), train, position=train_pos)

    print(f"\nTrue strengths span {true_theta[0]:+.1f} to {true_theta[-1]:+.1f}. "
          f"The prominent slot is worth\n+{slot_boost} logits and the exploration "
          f"policy gives it to the weaker item {weak_first_prob:.0%} of the time.")
    print(f"{n_train} training comparisons under that policy; "
          f"{n_test} test comparisons under balanced exposure.\n")
    print(f"{'item':<6}{'true':>7}{'naive BT':>11}{'naive err':>11}"
          f"{'exposure-aware':>16}{'aware err':>11}")
    for k, name in enumerate(items):
        print(f"{name:<6}{true_theta[k]:>+7.2f}{naive_theta[k]:>+11.3f}"
              f"{naive_theta[k] - true_theta[k]:>+11.3f}"
              f"{aware_theta[k]:>+16.3f}{aware_theta[k] - true_theta[k]:>+11.3f}")
    print(f"\nFitted slot boost (exposure-aware model): {aware_gamma:+.3f} "
          f"(true value +{slot_boost})")

    naive_mae = sum(abs(naive_theta[k] - true_theta[k])
                    for k in range(len(items))) / len(items)
    aware_mae = sum(abs(aware_theta[k] - true_theta[k])
                    for k in range(len(items))) / len(items)
    print(f"Mean absolute strength error:  naive BT {naive_mae:.3f}   "
          f"exposure-aware {aware_mae:.3f}")

    # Calibration on balanced exposure: compare each model's predicted
    # P(first-listed item wins) against what actually happens, per matchup.
    # The naive model never saw balanced exposure.
    def naive_predict(i, j, first):
        return sigmoid(naive_theta[i] - naive_theta[j])

    def aware_predict(i, j, first):
        return sigmoid(aware_theta[i] - aware_theta[j]
                       + (aware_gamma if first == i else -aware_gamma))

    def mean_abs_calibration_error(predict):
        # Bucket by the exact matchup and slot assignment, so errors in
        # opposite directions cannot cancel each other out.
        buckets = {}
        for (i, j, winner), first in zip(test, test_pos):
            buckets.setdefault((i, j, first), []).append(
                (predict(i, j, first), 1.0 if winner == i else 0.0))
        errs, weights = [], []
        for gap, rows in buckets.items():
            mean_pred = sum(r[0] for r in rows) / len(rows)
            mean_outcome = sum(r[1] for r in rows) / len(rows)
            errs.append(abs(mean_pred - mean_outcome))
            weights.append(len(rows))
        return sum(e * w for e, w in zip(errs, weights)) / sum(weights)

    print(f"Calibration error on balanced-exposure test data:  "
          f"naive BT {mean_abs_calibration_error(naive_predict):.3f}   "
          f"exposure-aware {mean_abs_calibration_error(aware_predict):.3f}")

    naive_ll = log_loss(test, lambda i, j: naive_predict(i, j, None))
    # log_loss has no position argument; compute aware loss directly.
    aware_ll = 0.0
    for (i, j, winner), first in zip(test, test_pos):
        p = min(max(aware_predict(i, j, first), 1e-9), 1.0 - 1e-9)
        aware_ll += -math.log(p) if winner == i else -math.log(1.0 - p)
    aware_ll /= len(test)
    print(f"Log loss on balanced-exposure test data:           "
          f"naive BT {naive_ll:.3f}   exposure-aware {aware_ll:.3f}")

    print("\nReading: the comparisons were not neutral evidence. Because the")
    print("system chose the exposure, the naive fit credited the slot boost")
    print("to weaker items and compressed the true ranking. Logging *what was")
    print("shown, and how* -- and fitting it -- recovers the strengths.")


def main():
    rng = random.Random(SEED)
    print("Bradley-Terry miscalibration: two synthetic simulations")
    print(f"Fixed seed {SEED}; standard library only; illustrative, "
          f"not peer-reviewed.\n")
    case_a(rng)
    case_b(rng)
    print("\n" + "=" * 72)
    print("Takeaway: preference data is produced by a system -- it selects")
    print("which pairs get compared, compresses why the winner won into one")
    print("bit, and shifts what users prefer next. Models that treat the")
    print("labels as neutral evidence inherit all three distortions.")
    print("=" * 72)


if __name__ == "__main__":
    main()
