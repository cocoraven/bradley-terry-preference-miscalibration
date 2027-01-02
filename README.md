# Where Bradley-Terry miscalibrates

**Your preference data is lying to you. Here is the smallest runnable proof.**

Seven reproducible simulations of how preference learning breaks when the
data is produced by a system: it selects which pairs get compared,
compresses *why* the winner won into one bit, and shifts what users prefer
next.

> **Status:** illustrative artefact, synthetic data only. Not peer-reviewed.
> No claim about any real system or effect size. The mechanism is the point,
> and the mechanism is checkable.

**Try it without installing anything:**
[interactive Space](https://huggingface.co/spaces/nanditatomar/bradley-terry-miscalibration)
(move the cycle-strength and exposure-skew sliders) ·
[synthetic dataset](https://huggingface.co/datasets/nanditatomar/preference-feedback-synthetic)
(same generative process, full provenance)

## Quickstart

```bash
git clone https://github.com/cocoraven/bradley-terry-preference-miscalibration
cd bradley-terry-preference-miscalibration
python3 simulation.py   # Cases A and B
python3 drift.py        # Case C
python3 reasons.py      # Case D
python3 exposure.py     # Case E
python3 feedback.py     # Case F
python3 shelf_life.py   # Case G
python3 -m unittest discover -s tests
```

Python 3, standard library only, fixed seeds, identical output every run. Captured output: [`output.txt`](output.txt).

## The question

Bradley-Terry (BT) models, one scalar strength per item with win
probability from the strength difference, sit underneath a lot of
preference learning, from reward models to recommender ranking. They
assume, roughly, that preferences are transitive, that observed comparisons
are neutral evidence, and that a winner label is all you need.

Production systems violate all three, routinely, by design. What breaks,
and by how much?

## Case A: reason-compressed cyclic preferences

Three items, each pair decided on a different reason:

- A beats B on **price** (true win probability 0.75)
- B beats C on **speed** (0.75)
- C beats A on **trust** (0.75)

3,000 comparisons per pair. Every pairwise preference is strong and
predictable, but they cycle, so no scalar score can represent them. The BT
fit is forced to call all three pairs coin flips:

| pair | reason | true P | observed | BT predicts | abs. error |
|---|---|---|---|---|---|
| A vs B | price | 0.75 | 0.763 | 0.504 | 0.246 |
| B vs C | speed | 0.75 | 0.747 | 0.487 | 0.263 |
| C vs A | trust | 0.75 | 0.769 | 0.509 | 0.241 |

- Mean calibration error vs true pairwise probabilities: **0.250**
- Log loss: BT **0.693** vs reason-aware oracle **0.552**
- Winner-prediction accuracy: BT **0.595** vs oracle **0.760**

The label recorded *who* won and compressed away *why*. The cycle lives in
the reasons, so a reason-free model cannot see it, and reports "no
preference" where users have strong, structured ones.

## Case B: self-selected exposure

Five items with known true strengths (+1.2, +0.6, 0, -0.6, -1.2). The
serving system gives one item the prominent first slot, worth +0.9 logits,
and its exploration policy gives that slot to the *weaker* item 85% of the
time. 20,000 training comparisons under that policy; 20,000 test
comparisons under balanced exposure.

A naive BT fit that ignores exposure credits the slot boost to the items:

| item | true | naive BT | naive err | exposure-aware | aware err |
|---|---|---|---|---|---|
| V | +1.20 | +0.587 | -0.613 | +1.203 | +0.003 |
| W | +0.60 | +0.303 | -0.297 | +0.597 | -0.003 |
| X | +0.00 | -0.010 | -0.010 | +0.001 | +0.001 |
| Y | -0.60 | -0.280 | +0.320 | -0.588 | +0.012 |
| Z | -1.20 | -0.600 | +0.600 | -1.214 | -0.014 |

- Mean absolute strength error: naive BT **0.368** vs exposure-aware **0.006**
- Fitted slot boost: **+0.904** (true value +0.9)
- Calibration error on balanced-exposure test data: naive **0.161** vs aware **0.012**
- Test log loss: naive **0.585** vs aware **0.500**

The naive ranking is compressed to roughly half its true spread. Not
because users changed their minds, but because the system chose the
exposure and the model treated the resulting labels as neutral evidence.
Logging *what was shown, and how*, and fitting it, recovers the truth.


## Case C: drifting preferences, stale comparison pool

Five items, true strengths drifting linearly over 20 periods
(1,500 comparisons each) from (+1.2, +0.6, 0, -0.6, -1.2) to the exact
reverse, so the strongest item ends weakest. Three estimators fitted at
the end, scored against the *current* truth ([`drift.py`](drift.py),
seed `20261229`):

| estimator | MAE vs current truth | test log loss |
|---|---|---|
| static (all 20 periods pooled) | 0.719 | 0.693 |
| recency-weighted (half-life 4 periods) | 0.390 | 0.574 |
| rolling window (last 4 periods) | 0.118 | 0.538 |
| oracle (true current strengths) | 0.000 | 0.535 |

The pooled fit is not noisy, it is stale: it averages twenty periods of
a moving target and reports near-zero strengths for items whose current
gap is 2.4 logits. A held-out split drawn from the same stale pool would
reward it for describing the past, so validation has to be time-split.
The trade-off is real in the other direction too: recency weighting and
rolling windows discard data, so on a stable preference they pay variance
for currency they did not need. The age of the comparison pool is part
of the model, whether it is logged or not.

## Case D: logging why the winner won

Case A showed the winner bit compressing away the reason. Case D asks
whether logging the reason actually helps. Six items, three reasons
(price, speed, trust) with deliberately disagreeing true strengths:
the best item on price is the worst on speed. Reasons disagree on
44.4% of pairwise directions, and 3 of 20 item triples cycle under
majority-of-reasons directions, structure a scalar score cannot
represent at any sample size. Held-out results
([`reasons.py`](reasons.py), seed `20261230`):

| training comparisons | estimator | log loss | accuracy | calib. err |
|---|---|---|---|---|
| 300 | scalar BT | 0.651 | 0.629 | 0.024 |
| 300 | reason-aware BT | 0.559 | 0.727 | 0.019 |
| 300 | shuffled reasons | 0.726 | 0.553 | 0.109 |
| 12,000 | scalar BT | 0.645 | 0.631 | 0.017 |
| 12,000 | reason-aware BT | 0.537 | 0.744 | 0.009 |
| 12,000 | shuffled reasons | 0.647 | 0.615 | 0.031 |

The shuffled-label control is the point: the same model with the same
parameter count, fed permuted reason labels, is worse than scalar BT,
most clearly when data is thin. The gain is the information in the
labels, not the extra capacity, and the true-label advantage shrinks
as training data thins. Reasons help when they are real, logged
accurately, and backed by enough comparisons per reason. Mislabeled
or post-hoc reasons are the shuffled control with better marketing.

## Case E: who gets compared, and how rarely

Case B was about *how* a pair is shown. Case E is about *which* pairs
exist at all. Twelve items in two communities of six, true strengths
overlapping with community A stronger by 0.6 logits on average. The
logger mostly compares within communities; we sweep the share of
comparisons that cross, holding 6,000 logged comparisons fixed, over
60 replications ([`exposure.py`](exposure.py), seed `20261231`):

| cross share | cross comparisons | naive offset SD | IPW eff. sample size | cross rank acc (naive / IPW) | calib. err (naive / IPW) |
|---|---|---|---|---|---|
| 0.545 (uniform) | ~3,276 | 0.032 | 6,000 | 0.996 / 0.996 | 0.015 / 0.015 |
| 0.100 | ~602 | 0.092 | 1,873 | 0.988 / 0.968 | 0.017 / 0.027 |
| 0.020 | ~119 | 0.223 | 398 | 0.944 / 0.905 | 0.028 / 0.060 |
| 0.005 | ~30 | 0.393 | 101 | 0.909 / 0.835 | 0.040 / 0.114 |

The honest result is a negative one. Selection on which pair is
compared does **not** bias the offset: the naive mean stays near the
true +0.6 at every density, unlike Case B's unlogged position boost.
What collapses is identification. The community offset is carried by
the cross edges, so at 30 cross comparisons its standard deviation is
0.39 logits, the estimated offset flips sign in 3.3% of replications,
and the point estimate still prints to three decimals. The Fisher
information standard error computed from the exposure rule alone
(0.41 at the sparsest density) predicts this before any outcome is
seen. Inverse-propensity weighting cannot fix it: reweighting 30
comparisons to stand in for 3,000 collapses the effective sample size
to 101 and makes cross-community ranking and calibration *worse* than
naive BT. Ridge shrinkage trades variance for bias, winning narrowly
on offset MAE only when the graph is thinnest (0.303 vs 0.310) while
understating the offset (mean +0.31 vs true +0.60). Log the exposure
rule, count your cross edges, and report the standard error the graph
supports, or collect the comparisons that identify the ranking you
publish.

## Case F: endogenous drift, or the leaderboard manufactures preference

Cases B and E were about exposure distorting the *evidence*. Case F is
about exposure changing the *preference itself*. Six items with close
initial strengths (+0.25 down to -0.25, spread 0.500). The comparison
design is balanced by construction (every pair compared exactly 50
times per period for 20 periods), so selection cannot explain anything
here. What varies is impressions: a leaderboard policy gives the
current leader a large share, and exposure feeds back into true
preference (familiarity), shifting strengths toward the exposed item
each period. 400 replications per arm, same seed across arms so the
first-period leader is identical in every arm
([`feedback.py`](feedback.py), seed `20270101`). The final leaderboard
is a BT fit on the last 4 periods, scored against two different truths:

| arm | final true spread | BT MAE vs current | BT MAE vs counterfactual | BT top = initial best | wrong early leader became true top | manufactured leader gain |
|---|---|---|---|---|---|---|
| greedy leaderboard (leader 60% of impressions) | 1.653 | 0.052 | 0.302 | 84.2% | 51.3% | +0.972 |
| exploration (leader 40%) | 1.112 | 0.046 | 0.159 | 90.0% | 28.6% | +0.516 |
| uniform exposure | 0.500 | 0.042 | 0.042 | 88.5% | 0.0% | +0.000 |
| greedy, no feedback (ablation) | 0.500 | 0.042 | 0.042 | 88.5% | 0.0% | +0.000 |

The counterfactual is preference under uniform exposure, where true
strengths never move. The greedy fit describes the manufactured
present about as well as the uniform fit describes its present (MAE
0.052 vs 0.042): by the end, users really do prefer the leader, and
held-out labels from the same policy will confirm it. Scored against
the counterfactual, the same fit is seven times further off, because
roughly a logit of the leader's advantage was created by the exposure
the leaderboard itself allocated. When the first-period leader was
the wrong item (29.8% of replications), greedy exposure makes it the
genuinely most-preferred item 51.3% of the time; exploration roughly
halves that lock-in but still more than doubles the spread. The
no-feedback ablation is identical to uniform exposure, which isolates
the mechanism: uneven exposure alone does nothing here, preference
formation does all of it. Whether the manufactured preference counts
as success or artefact is an estimand choice, current preference
versus preference under neutral exposure, and only a randomised
exposure holdout can measure the second.

## Case G: shelf life of a fitted score, and the cost of currency

Case C used one fast drift. Case G sweeps the drift rate
([`shelf_life.py`](shelf_life.py), seed `20270102`), where rate is the
strongest item's velocity in logits per period and Case C's full
reversal is rate about 0.126. First, a score fitted perfectly today
and never refitted: how long until its mean calibration error against
current truth crosses 0.05?

| drift rate | 0 | 0.01 | 0.03 | 0.06 | 0.12 |
|---|---|---|---|---|---|
| shelf life (periods) | never | 31 | 11 | 6 | 3 |

Shelf life scales as 1/rate, because what expires a score is
cumulative drift, roughly a third of a logit for the strongest item
here, not calendar time. A refit cadence chosen without a drift-rate
estimate is a guess wearing a schedule. Second, the three Case C
estimators fitted on 20 periods of 1,000 comparisons and scored
against current truth over 30 paired replications (MAE):

| drift rate | static pooled | recency (half-life 4) | rolling (last 4) |
|---|---|---|---|
| 0.00 | **0.016** | 0.025 | 0.042 |
| 0.01 | 0.060 | **0.038** | 0.042 |
| 0.03 | 0.168 | 0.088 | **0.048** |
| 0.06 | 0.325 | 0.165 | **0.067** |
| 0.12 | 0.681 | 0.365 | **0.119** |

At zero drift the pooled fit wins and the rolling window pays about
2.6x its error for currency it did not need. That gap is the
insurance premium, and it is worth paying almost immediately once
drift is real: recency weighting wins first at slow drift, the hard
window wins once drift is fast. There is no universally right window,
only a window matched to a measured drift rate, and the zero-drift row
is the price of guessing wrong in the cautious direction.


## Interpretation: select, compress, drift

Preference data is not found; it is produced. Three distortions follow:

1. **Select (exposure selection).** The system chose which pairs were
   compared, and under what presentation. Unlogged, that choice is
   absorbed into the estimated preferences (Case B), and a sparse
   comparison graph makes cross-community rankings unidentified
   while still looking precise (Case E).
2. **Compress (label compression).** The winner bit hides the reason.
   Multi-reason preferences can cycle while looking like indifference
   (Case A).
3. **Drift (endogenous drift).** Past rankings shift future preferences,
   so the system partly manufactures what it later "satisfies". Case C
   simulates the estimation side of drift: even with exogenous drift, a
   pooled fit over a stale comparison pool confidently reports the
   average past as the present. Case F simulates the feedback itself:
   the final fit is calibrated for the preference the leaderboard
   manufactured and far from the uniform-exposure counterfactual, and
   no same-policy held-out split can separate the two. Case G prices
   the response: a fitted score expires after a fixed amount of
   cumulative drift, and staying current costs measurable variance
   when preferences are in fact stable.

Practical upshot: log exposure and presentation at decision time, capture
reasons where you can, and audit reward/preference models against the
exposure policy that generated their training data, not just against
held-out labels from the same policy. Same-policy held-out accuracy is the
system grading its own exam.

## Limitations

- Synthetic and deliberately minimal: three and five items, clean
  generative processes, no noise beyond Bernoulli sampling.
- Case A's oracle knows the true probabilities; it is an upper bound on
  what reason-aware modelling could recover, not a proposed method.
- Case B's exposure effect is a single additive slot boost; real position
  and presentation effects are richer and interact with content.
- Case E's communities are clean and static, and selection depends
  only on the pair, never on the outcome; outcome-dependent logging
  (escalating only close calls, say) can bias estimates in ways pair
  selection alone does not.
- Case G's drift is proportional across items (every strength scales
  by the same factor), so the 1/rate shelf-life scaling is partly
  built into the model; item-specific drift would expire different
  pairs at different times. The 0.05 calibration threshold is a
  chosen tolerance, not a natural constant.
- Case F's feedback is a single linear familiarity term with no
  saturation, decay or negative exposure effects, and impressions are
  allocated by a simple win-rate leaderboard; real preference formation
  is slower, heterogeneous and sometimes reverses. The counterfactual
  scoring also takes a stance: it treats uniform-exposure preference as
  the reference, which is a choice, not a fact.
- Nothing here estimates effect sizes in any real product.

## Roadmap

- [x] Interactive Space with cycle/exposure sliders
- [x] Synthetic dataset release with schema and provenance card
- [x] Drift simulation: static vs recency-weighted vs rolling-window
      estimators over a drifting preference (`drift.py`)
- [x] Endogenous drift: leaderboard exposure shifts true strengths,
      final fit calibrated for the manufactured present but not the
      uniform-exposure counterfactual (`feedback.py`)
- [x] Reason-aware model comparison vs scalar BT on held-out pairs,
      with shuffled-label control (`reasons.py`)
- [x] Exposure-aware estimators (IPW, ridge) and comparison-graph
      density sweep, calibration and ranking reported separately
      (`exposure.py`)
- [x] Shelf-life sweep: calibration expiry vs drift rate, plus the
      variance cost of recency weighting at zero drift (`shelf_life.py`)
- [ ] Reason-tagged example release with a data card

Issues and counterexamples welcome. If you can break the claim, that is
the most useful contribution possible.

## Citation

```bibtex
@misc{tomar2026bradleyterry,
  author = {Tomar, Nandita},
  title  = {Where Bradley-Terry Miscalibrates: Preference Data Is Produced, Not Found},
  year   = {2026},
  url    = {https://github.com/cocoraven/bradley-terry-preference-miscalibration},
  note   = {Synthetic simulation artefact, fixed seed 20261228}
}
```

## Licence

MIT. Synthetic data; reuse freely with attribution.

---

*Built by [Nandita Tomar](https://github.com/cocoraven) ·
[Hugging Face](https://huggingface.co/nanditatomar) ·
[ORCID 0009-0006-8355-7411](https://orcid.org/0009-0006-8355-7411)*
