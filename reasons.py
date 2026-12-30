#!/usr/bin/env python3
"""
Case D -- Reason-aware preference models vs scalar Bradley-Terry.

Companion to simulation.py (Cases A and B) and drift.py (Case C).
Illustrative artefact only: synthetic data, fixed seed, standard library
only. Not a peer-reviewed research result, and no claim about any real
system or effect size.

Setup
-----
Six items, three reasons a comparison can be decided on (price, speed,
trust). Each item has a separate true strength per reason, and the
reasons disagree: the item that wins on price loses on speed. Every
comparison records a pair, the reason it was decided on, and the winner.

Case A showed a scalar Bradley-Terry fit reporting coin flips over a
pure 3-cycle. This case asks the follow-up: if the reason is logged,
does a reason-aware model (one Bradley-Terry score per item per reason)
actually recover the structure on held-out pairs, and when does it stop
helping?

Three estimators, scored on held-out comparisons:

- scalar BT:        one strength per item, reasons pooled away
- reason-aware BT:  one strength per item per reason
- shuffled reasons: reason-aware fit, but reason labels permuted in
                    training. The failure mode: extra dimensions fed
                    noise. If this matched the true reason-aware fit,
                    the gain would be capacity, not information.

The whole comparison is run at two training sizes, because the honest
answer is conditional: reason-aware wins with enough data per reason
and pays variance for its extra parameters when data is thin.

Also reported: how much the reasons disagree (pairwise direction
disagreement across reasons) and the cycle mass in the
majority-of-reasons pairwise directions, which no scalar score can
represent regardless of sample size.

Run:  python3 reasons.py
"""

import math
import random
from itertools import combinations

SEED = 20261230
ITEMS = ["A", "B", "C", "D", "E", "F"]
REASONS = ["price", "speed", "trust"]
N_ITEMS = len(ITEMS)
N_TEST = 20000
TRAIN_SIZES = [300, 12000]

# True strength per reason. Rows are reasons, columns are items.
# Deliberately disagreeing: A is best on price and worst on speed.
THETA = {
    "price": [1.2, 0.8, 0.2, -0.2, -0.8, -1.2],
    "speed": [-1.2, 1.2, 0.8, 0.2, -0.2, -0.8],
    "trust": [0.2, -0.8, 1.2, -1.2, 0.8, -0.2],
}


def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


def draw_comparisons(rng, n):
    """Comparisons as (reason_index, i, j, winner)."""
    comparisons = []
    for _ in range(n):
        r = rng.randrange(len(REASONS))
        i, j = rng.sample(range(N_ITEMS), 2)
        theta = THETA[REASONS[r]]
        winner = i if rng.random() < sigmoid(theta[i] - theta[j]) else j
        comparisons.append((r, i, j, winner))
    return comparisons


def fit_bradley_terry(cells, n_params, l2=1.0, lr=0.5, epochs=3000):
    """Gradient ascent on log-likelihood with a small L2 prior.

    cells: aggregated (a, b, wins_a, total) over parameter indices, so a
    scalar model uses item indices and a reason-aware model uses
    reason * N_ITEMS + item. The L2 prior keeps thin-data fits finite
    instead of running off to infinity on separable cells.
    """
    total_weight = sum(total for _, _, _, total in cells)
    theta = [0.0] * n_params
    for epoch in range(epochs):
        grad = [0.0] * n_params
        for a, b, wins_a, total in cells:
            err = wins_a - total * sigmoid(theta[a] - theta[b])
            grad[a] += err
            grad[b] -= err
        step = lr / (1.0 + epoch / 500.0)
        for t in range(n_params):
            grad[t] -= l2 * theta[t]
            theta[t] += step * grad[t] / total_weight * 10.0
    return theta


def aggregate(comparisons, key):
    cells = {}
    for r, i, j, winner in comparisons:
        a, b = key(r, i), key(r, j)
        wins_a, total = cells.get((a, b), (0.0, 0.0))
        cells[(a, b)] = (wins_a + (1 if winner == i else 0), total + 1)
    return [(a, b, w, t) for (a, b), (w, t) in cells.items()]


def fit_scalar(train):
    return fit_bradley_terry(
        aggregate(train, lambda r, i: i), N_ITEMS)


def fit_reason_aware(train):
    return fit_bradley_terry(
        aggregate(train, lambda r, i: r * N_ITEMS + i),
        len(REASONS) * N_ITEMS)


def shuffled(train, rng):
    """Same comparisons, reason labels permuted: capacity without signal."""
    labels = [r for r, _, _, _ in train]
    rng.shuffle(labels)
    return [(labels[k], i, j, w) for k, (_, i, j, w) in enumerate(train)]


def predict(model, kind, r, i, j):
    if kind == "scalar":
        return sigmoid(model[i] - model[j])
    return sigmoid(model[r * N_ITEMS + i] - model[r * N_ITEMS + j])


def metrics(model, kind, test):
    """Log loss, accuracy and calibration error, reported separately."""
    log_loss = 0.0
    correct = 0
    bins = [[0.0, 0.0, 0] for _ in range(10)]  # pred sum, outcome sum, n
    for r, i, j, winner in test:
        p = min(max(predict(model, kind, r, i, j), 1e-9), 1.0 - 1e-9)
        y = 1 if winner == i else 0
        log_loss += -math.log(p) if y else -math.log(1.0 - p)
        correct += 1 if (p >= 0.5) == bool(y) else 0
        bucket = bins[min(int(p * 10), 9)]
        bucket[0] += p
        bucket[1] += y
        bucket[2] += 1
    ece = sum(abs(pred - outcome) for pred, outcome, n in bins if n)
    return {
        "log_loss": log_loss / len(test),
        "accuracy": correct / len(test),
        "calibration_error": ece / len(test),
    }


def reason_disagreement():
    """Fraction of item pairs where two reasons favour opposite items."""
    pairs = list(combinations(range(N_ITEMS), 2))
    disagreements = 0
    comparisons = 0
    for i, j in pairs:
        directions = [THETA[reason][i] > THETA[reason][j]
                      for reason in REASONS]
        for a, b in combinations(directions, 2):
            comparisons += 1
            disagreements += 1 if a != b else 0
    return disagreements / comparisons


def cycle_mass():
    """Fraction of item triples whose majority-of-reasons directions cycle.

    A scalar score induces a total order, so its cycle mass is zero by
    construction. Any positive mass here is structure scalar BT cannot
    represent at any sample size.
    """
    def majority_beats(i, j):
        votes = sum(1 for reason in REASONS
                    if THETA[reason][i] > THETA[reason][j])
        return votes > len(REASONS) / 2

    triples = list(combinations(range(N_ITEMS), 3))
    cycles = 0
    for a, b, c in triples:
        forward = majority_beats(a, b) and majority_beats(b, c) \
            and majority_beats(c, a)
        backward = majority_beats(b, a) and majority_beats(c, b) \
            and majority_beats(a, c)
        cycles += 1 if (forward or backward) else 0
    return cycles / len(triples), cycles, len(triples)


def run(seed=SEED):
    """Run the simulation; return a dict of results (used by tests)."""
    rng = random.Random(seed)
    test = draw_comparisons(rng, N_TEST)
    results = {
        "reason_disagreement": reason_disagreement(),
        "cycle_mass": cycle_mass(),
        "by_train_size": {},
    }
    for n_train in TRAIN_SIZES:
        train = draw_comparisons(rng, n_train)
        models = {
            "scalar BT": (fit_scalar(train), "scalar"),
            "reason-aware BT": (fit_reason_aware(train), "reason"),
            "shuffled reasons": (
                fit_reason_aware(shuffled(train, rng)), "reason"),
        }
        results["by_train_size"][n_train] = {
            name: metrics(model, kind, test)
            for name, (model, kind) in models.items()
        }
    return results


def main():
    results = run()
    mass, cycles, triples = results["cycle_mass"]

    print("=" * 72)
    print("CASE D -- Reason-aware models vs scalar Bradley-Terry")
    print("=" * 72)
    print(f"\n{N_ITEMS} items, {len(REASONS)} reasons "
          f"({', '.join(REASONS)}), true strengths disagree by design:")
    for reason in REASONS:
        row = "  ".join(f"{v:+.1f}" for v in THETA[reason])
        print(f"  {reason:<6} {row}")
    print(f"\nReason disagreement: {results['reason_disagreement']:.1%} of "
          f"pairwise directions differ between two reasons.")
    print(f"Cycle mass: {cycles} of {triples} item triples cycle under "
          f"majority-of-reasons")
    print("directions. A scalar score has cycle mass zero by construction, "
          "so that")
    print("structure is unrepresentable for scalar BT at any sample size.\n")

    for n_train, scores in results["by_train_size"].items():
        print(f"Training comparisons: {n_train:,}   "
              f"(held-out test: {N_TEST:,})")
        print(f"  {'estimator':<18}{'log loss':>10}{'accuracy':>10}"
              f"{'calib. err':>12}")
        for name, m in scores.items():
            print(f"  {name:<18}{m['log_loss']:>10.3f}"
                  f"{m['accuracy']:>10.3f}{m['calibration_error']:>12.3f}")
        print()

    print("Reading: with enough comparisons per reason, logging *why* the")
    print("winner won recovers structure the winner bit alone compresses")
    print("away, and the shuffled-label control shows the gain is the")
    print("information in the labels, not the extra parameters: fed noise,")
    print("the same model is worse than scalar BT, most clearly when data")
    print("is thin and the variance cost of extra parameters bites. The")
    print("true-label advantage also shrinks at small training sizes.")
    print("Reasons are not free:")
    print("they help when they are real, logged accurately, and backed by")
    print("enough comparisons per reason. Mislabeled or post-hoc reasons")
    print("are the shuffled control with better marketing.")


if __name__ == "__main__":
    main()
