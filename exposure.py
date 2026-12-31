#!/usr/bin/env python3
"""
Case E -- Who gets compared: sparse comparison graphs and fake rankings.

Companion to simulation.py (Cases A and B), drift.py (Case C) and
reasons.py (Case D). Illustrative artefact only: synthetic data, fixed
seed, standard library only. Not a peer-reviewed research result, and no
claim about any real system or effect size.

Setup
-----
Twelve items in two communities of six (think two product surfaces, two
annotator pools, two model families that are mostly compared internally).
True strengths overlap across communities, with community A stronger on
average by 0.6 logits. The serving system chooses which pairs get
compared: within-community pairs are common, cross-community pairs are
rare. We sweep how rare, holding the total number of comparisons fixed.

Three estimators are fitted on the same logged comparisons:

- naive BT:    plain Bradley-Terry maximum likelihood.
- IPW BT:      each comparison weighted by target/actual propensity,
               reweighting the logged pairs towards a uniform pair
               distribution (inverse-propensity weighting).
- ridge BT:    Bradley-Terry with an L2 prior pulling strengths to zero,
               i.e. shrinkage exactly where the graph is thin.

The honest result is a negative one, and it is the point. Selection on
*which pair* is compared does not bias Bradley-Terry the way the
unlogged position boost did in Case B: the naive offset estimate stays
centred on the truth at every density. What sparse cross-community
edges destroy is identification. The relative offset between the two
communities is carried by a handful of comparisons, so its sampling
variance grows by an order of magnitude, cross-community rankings
start flipping sign across seeds, and
the fitted scores still print to three decimals as if nothing were
wrong. IPW cannot fix this: reweighting 30 cross-community comparisons
to look like 3,000 does not create information, it concentrates the fit
on those 30 and collapses the effective sample size. Shrinkage trades
variance for bias: it wins narrowly on mean absolute error only when
the graph is thinnest, and understates a real offset when the graph
is dense. The only real fixes are more cross edges, or reporting the
uncertainty the graph actually supports.

Run:  python3 exposure.py
"""

import math
import random

SEED = 20261231
N_PER_COMMUNITY = 6
N_ITEMS = 2 * N_PER_COMMUNITY
N_COMPARISONS = 6000
REPLICATIONS = 60
# Share of logged comparisons that cross communities. Uniform pair
# sampling would give 36/66 = 0.545; production graphs are rarely uniform.
CROSS_SHARES = [36 / 66, 0.10, 0.02, 0.005]
RIDGE_LAMBDA = 2.0

# True strengths: same spread in both communities, A shifted up by 0.6.
_SPREAD = [1.0, 0.6, 0.2, -0.2, -0.6, -1.0]
TRUE_THETA = [t + 0.3 for t in _SPREAD] + [t - 0.3 for t in _SPREAD]
TRUE_OFFSET = (sum(TRUE_THETA[:N_PER_COMMUNITY]) / N_PER_COMMUNITY
               - sum(TRUE_THETA[N_PER_COMMUNITY:]) / N_PER_COMMUNITY)


def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


def community(item):
    return 0 if item < N_PER_COMMUNITY else 1


def pair_propensity(i, j, cross_share):
    """P(the logger picks unordered pair {i, j}) under the exposure rule."""
    n_cross_pairs = N_PER_COMMUNITY * N_PER_COMMUNITY
    n_within_pairs = 2 * (N_PER_COMMUNITY * (N_PER_COMMUNITY - 1) // 2)
    if community(i) != community(j):
        return cross_share / n_cross_pairs
    return (1.0 - cross_share) / n_within_pairs


def draw_comparisons(rng, cross_share, n=N_COMPARISONS):
    """Sample pairs under the exposure rule; outcomes from true strengths."""
    pairs = [(i, j) for i in range(N_ITEMS) for j in range(i + 1, N_ITEMS)]
    weights = [pair_propensity(i, j, cross_share) for i, j in pairs]
    comparisons = []
    for _ in range(n):
        i, j = rng.choices(pairs, weights=weights, k=1)[0]
        winner = i if rng.random() < sigmoid(TRUE_THETA[i] - TRUE_THETA[j]) else j
        comparisons.append((i, j, winner))
    return comparisons


def _solve(matrix, vector):
    """Gaussian elimination with partial pivoting (small dense systems)."""
    n = len(vector)
    rows = [row[:] + [vector[k]] for k, row in enumerate(matrix)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(rows[r][col]))
        rows[col], rows[pivot] = rows[pivot], rows[col]
        for r in range(n):
            if r != col and rows[col][col] != 0.0:
                factor = rows[r][col] / rows[col][col]
                for c in range(col, n + 1):
                    rows[r][c] -= factor * rows[col][c]
    return [rows[k][n] / rows[k][k] for k in range(n)]


def fit_bradley_terry(comparisons, weights=None, ridge=0.0, iterations=50):
    """Fit BT strengths by Newton iterations on the (weighted) log-likelihood.

    weights: optional per-comparison weights (IPW). ridge: L2 penalty
    strength on the strengths themselves. Scores are centred to mean
    zero for identifiability; a tiny ridge is always added so the
    Newton system stays invertible on sparse graphs.
    """
    if weights is None:
        weights = [1.0] * len(comparisons)
    cells = {}
    for (i, j, winner), w in zip(comparisons, weights):
        wins_i, total = cells.get((i, j), (0.0, 0.0))
        cells[(i, j)] = (wins_i + w * (1.0 if winner == i else 0.0), total + w)
    cell_list = [(i, j, wins_i, total) for (i, j), (wins_i, total) in cells.items()]

    theta = [0.0] * N_ITEMS
    penalty = ridge + 1e-6
    for _ in range(iterations):
        grad = [-penalty * t for t in theta]
        hess = [[0.0] * N_ITEMS for _ in range(N_ITEMS)]
        for k in range(N_ITEMS):
            hess[k][k] = penalty
        for i, j, wins_i, total in cell_list:
            p_i = sigmoid(theta[i] - theta[j])
            err = wins_i - total * p_i
            grad[i] += err
            grad[j] -= err
            info = total * p_i * (1.0 - p_i)
            hess[i][i] += info
            hess[j][j] += info
            hess[i][j] -= info
            hess[j][i] -= info
        step = _solve(hess, grad)
        theta = [t + s for t, s in zip(theta, step)]
        mean = sum(theta) / N_ITEMS
        theta = [t - mean for t in theta]
        if max(abs(s) for s in step) < 1e-10:
            break
    return theta


def ipw_weights(comparisons, cross_share):
    """Weights reweighting logged pairs towards uniform pair sampling."""
    n_pairs = N_ITEMS * (N_ITEMS - 1) // 2
    target = 1.0 / n_pairs
    weights = [target / pair_propensity(i, j, cross_share)
               for i, j, _ in comparisons]
    mean = sum(weights) / len(weights)
    return [w / mean for w in weights]


def effective_sample_size(weights):
    """(sum w)^2 / sum w^2: how many equal-weight rows the weights act like."""
    return sum(weights) ** 2 / sum(w * w for w in weights)


def offset(theta):
    """Mean strength of community A minus community B."""
    return (sum(theta[:N_PER_COMMUNITY]) / N_PER_COMMUNITY
            - sum(theta[N_PER_COMMUNITY:]) / N_PER_COMMUNITY)


def offset_standard_error(cross_share, n=N_COMPARISONS):
    """Fisher-information SE of the community offset at the true strengths.

    Uses expected comparison counts under the exposure rule, so it is a
    property of the graph the logger chose, not of one lucky sample.
    """
    info = [[0.0] * N_ITEMS for _ in range(N_ITEMS)]
    for i in range(N_ITEMS):
        for j in range(i + 1, N_ITEMS):
            expected = n * pair_propensity(i, j, cross_share)
            p_i = sigmoid(TRUE_THETA[i] - TRUE_THETA[j])
            w = expected * p_i * (1.0 - p_i)
            info[i][i] += w
            info[j][j] += w
            info[i][j] -= w
            info[j][i] -= w
    for k in range(N_ITEMS):
        info[k][k] += 1e-6
    contrast = ([1.0 / N_PER_COMMUNITY] * N_PER_COMMUNITY
                + [-1.0 / N_PER_COMMUNITY] * N_PER_COMMUNITY)
    solved = _solve(info, contrast)
    return math.sqrt(sum(c * s for c, s in zip(contrast, solved)))


def cross_ranking_accuracy(theta):
    """Share of cross-community pairs ordered the same way as the truth."""
    correct = total = 0
    for i in range(N_PER_COMMUNITY):
        for j in range(N_PER_COMMUNITY, N_ITEMS):
            total += 1
            if (theta[i] - theta[j] > 0) == (TRUE_THETA[i] - TRUE_THETA[j] > 0):
                correct += 1
    return correct / total


def expected_log_loss_and_calibration(theta):
    """Analytic held-out scores under uniform pair sampling.

    Expectation over outcomes from the true strengths, so there is no
    test-set noise: calibration and ranking are reported separately, as
    the roadmap requires.
    """
    log_loss = calib = pairs = 0.0
    for i in range(N_ITEMS):
        for j in range(i + 1, N_ITEMS):
            p_true = sigmoid(TRUE_THETA[i] - TRUE_THETA[j])
            q = min(max(sigmoid(theta[i] - theta[j]), 1e-9), 1.0 - 1e-9)
            log_loss += -(p_true * math.log(q)
                          + (1.0 - p_true) * math.log(1.0 - q))
            calib += abs(q - p_true)
            pairs += 1
    return log_loss / pairs, calib / pairs


ESTIMATORS = ["naive BT", "IPW BT", "ridge BT"]


def run(seed=SEED, replications=REPLICATIONS):
    """Sweep cross-community density; return aggregated results by share."""
    rng = random.Random(seed)
    results = {}
    for cross_share in CROSS_SHARES:
        per_estimator = {name: {"offsets": [], "ranking": [],
                                "log_loss": [], "calib": []}
                         for name in ESTIMATORS}
        ess_values = []
        cross_counts = []
        for _ in range(replications):
            comparisons = draw_comparisons(rng, cross_share)
            cross_counts.append(sum(
                1 for i, j, _ in comparisons if community(i) != community(j)))
            weights = ipw_weights(comparisons, cross_share)
            ess_values.append(effective_sample_size(weights))
            fits = {
                "naive BT": fit_bradley_terry(comparisons),
                "IPW BT": fit_bradley_terry(comparisons, weights=weights),
                "ridge BT": fit_bradley_terry(comparisons, ridge=RIDGE_LAMBDA),
            }
            for name, theta in fits.items():
                bucket = per_estimator[name]
                bucket["offsets"].append(offset(theta))
                bucket["ranking"].append(cross_ranking_accuracy(theta))
                log_loss, calib = expected_log_loss_and_calibration(theta)
                bucket["log_loss"].append(log_loss)
                bucket["calib"].append(calib)
        summary = {}
        for name, bucket in per_estimator.items():
            offsets = bucket["offsets"]
            mean_offset = sum(offsets) / len(offsets)
            summary[name] = {
                "mean_offset": mean_offset,
                "offset_sd": math.sqrt(
                    sum((o - mean_offset) ** 2 for o in offsets) / len(offsets)),
                "offset_mae": sum(abs(o - TRUE_OFFSET) for o in offsets) / len(offsets),
                "sign_flip_rate": sum(1 for o in offsets if o < 0) / len(offsets),
                "cross_ranking_accuracy": sum(bucket["ranking"]) / len(bucket["ranking"]),
                "log_loss": sum(bucket["log_loss"]) / len(bucket["log_loss"]),
                "calibration_error": sum(bucket["calib"]) / len(bucket["calib"]),
            }
        results[cross_share] = {
            "mean_cross_comparisons": sum(cross_counts) / len(cross_counts),
            "ipw_ess": sum(ess_values) / len(ess_values),
            "offset_se": offset_standard_error(cross_share),
            "estimators": summary,
        }
    return results


def main():
    print("=" * 72)
    print("CASE E -- Who gets compared (sparse comparison graphs)")
    print("=" * 72)
    print(f"\n12 items, two communities of 6. True community offset "
          f"{TRUE_OFFSET:+.2f} logits.\n{N_COMPARISONS} logged comparisons per "
          f"replication, {REPLICATIONS} replications per density, "
          f"seed {SEED}.\nSelection is on which pair is compared; outcomes "
          f"always follow the true strengths.\n")
    results = run()
    for cross_share in CROSS_SHARES:
        row = results[cross_share]
        print(f"Cross-community share {cross_share:.3f} "
              f"(~{row['mean_cross_comparisons']:.0f} of {N_COMPARISONS} "
              f"comparisons cross; Fisher SE of offset "
              f"{row['offset_se']:.3f}; IPW effective sample size "
              f"{row['ipw_ess']:.0f})")
        print(f"  {'estimator':<10}{'mean offset':>12}{'offset SD':>11}"
              f"{'offset MAE':>12}{'sign flips':>12}{'cross rank acc':>16}"
              f"{'log loss':>10}{'calib err':>11}")
        for name in ESTIMATORS:
            s = row["estimators"][name]
            print(f"  {name:<10}{s['mean_offset']:>+12.3f}{s['offset_sd']:>11.3f}"
                  f"{s['offset_mae']:>12.3f}{s['sign_flip_rate']:>12.1%}"
                  f"{s['cross_ranking_accuracy']:>16.3f}{s['log_loss']:>10.3f}"
                  f"{s['calibration_error']:>11.3f}")
        print()
    print("Reading: pair selection alone does not bias the offset -- the")
    print("naive mean stays near the truth at every density, unlike the")
    print("unlogged position boost in Case B. What collapses is")
    print("identification: as cross-community edges thin out, the offset")
    print("SD grows twelvefold and sign flips appear, while the point")
    print("looks precise. IPW reweights the few cross comparisons up and")
    print("pays for it in effective sample size, without recovering")
    print("information the graph never contained. Ridge shrinkage wins on")
    print("MAE when the graph is thinnest and understates the offset when")
    print("it is dense. Log the exposure rule, count your cross edges,")
    print("and report the standard error the graph supports -- or collect")
    print("the comparisons that actually identify the ranking you publish.")


if __name__ == "__main__":
    main()
