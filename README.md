# Where Bradley–Terry miscalibrates

Two small, reproducible simulations of how preference learning breaks when
the data is produced by a system — it selects which pairs get compared,
compresses *why* the winner won into one bit, and shifts what users prefer
next.

> **Status:** illustrative artefact, synthetic data only. This is not a
> peer-reviewed research result and makes no claim about any real system.

## The question

Bradley–Terry (BT) models — one scalar strength per item, win probability
from the strength difference — sit underneath a lot of preference learning,
from reward models to recommender ranking. They assume, roughly, that
preferences are transitive, that the comparisons you observe are neutral
evidence, and that a winner label is all you need.

What happens when those assumptions fail in the two ways production systems
routinely make them fail?

## How to run

```bash
python3 simulation.py
```

Python 3, standard library only, fixed seed (`20261228`). Runs in under a
second and prints identical output every time. Full captured output is in
[`output.txt`](output.txt).

## Case A — Reason-compressed cyclic preferences

Three items, each pair decided on a different reason:

- A beats B on **price** (true win probability 0.75)
- B beats C on **speed** (0.75)
- C beats A on **trust** (0.75)

3,000 comparisons per pair. Every pairwise preference is strong and
predictable — but they cycle, so no scalar score per item can represent
them. The BT fit is forced to call all three pairs coin flips:

| pair | reason | true P | observed | BT predicts | abs. error |
|---|---|---|---|---|---|
| A vs B | price | 0.75 | 0.763 | 0.504 | 0.246 |
| B vs C | speed | 0.75 | 0.747 | 0.487 | 0.263 |
| C vs A | trust | 0.75 | 0.769 | 0.509 | 0.241 |

- Mean calibration error vs the true pairwise probabilities: **0.250**
- Log loss: BT **0.693** vs reason-aware oracle **0.552**
- Winner-prediction accuracy: BT **0.595** vs oracle **0.760**

The label recorded *who* won and compressed away *why*. The cycle lives in
the reasons, so a reason-free model cannot see it — and reports "no
preference" where users have strong, structured ones.

## Case B — Self-selected exposure

Five items with known true strengths (+1.2, +0.6, 0, −0.6, −1.2). The
serving system gives one item the prominent first slot, worth +0.9 logits,
and its exploration policy gives that slot to the *weaker* item 85% of the
time. 20,000 training comparisons under that policy; 20,000 test
comparisons under balanced exposure.

A naive BT fit that ignores exposure credits the slot boost to the items:

| item | true | naive BT | naive err | exposure-aware | aware err |
|---|---|---|---|---|---|
| V | +1.20 | +0.587 | −0.613 | +1.203 | +0.003 |
| W | +0.60 | +0.303 | −0.297 | +0.597 | −0.003 |
| X | +0.00 | −0.010 | −0.010 | +0.001 | +0.001 |
| Y | −0.60 | −0.280 | +0.320 | −0.588 | +0.012 |
| Z | −1.20 | −0.600 | +0.600 | −1.214 | −0.014 |

- Mean absolute strength error: naive BT **0.368** vs exposure-aware **0.006**
- Fitted slot boost: **+0.904** (true value +0.9)
- Calibration error on balanced-exposure test data: naive **0.161** vs aware **0.012**
- Test log loss: naive **0.585** vs aware **0.500**

The naive ranking is compressed to roughly half its true spread — not
because users changed their minds, but because the system chose the
exposure and the model treated the resulting labels as neutral evidence.
Logging *what was shown, and how*, and fitting it, recovers the truth.

## Interpretation

Preference data is not found; it is produced. Three distortions follow:

1. **Exposure selection** — the system chose which pairs were compared, and
   under what presentation. Unlogged, that choice is absorbed into the
   estimated preferences (Case B).
2. **Label compression** — the winner bit hides the reason. Multi-reason
   preferences can cycle while looking like indifference (Case A).
3. **Endogenous drift** — past rankings shift future preferences, so the
   system partly manufactures what it later "satisfies". (Not simulated
   here; it is the third leg of the formulation this artefact accompanies.)

Practical upshot: log exposure and presentation at decision time, capture
reasons where you can, and audit reward/preference models against the
exposure policy that generated their training data — not just against
held-out labels from the same policy.

## Limitations

- Synthetic and deliberately minimal: three and five items, clean
  generative processes, no noise beyond Bernoulli sampling.
- Case A's oracle knows the true probabilities; it is an upper bound on
  what reason-aware modelling could recover, not a proposed method.
- Case B's exposure effect is a single additive slot boost; real position
  and presentation effects are richer and interact with content.
- Nothing here estimates effect sizes in any real product. The point is
  the direction and mechanism of the bias, made checkable in 300 lines.

## Relation to the wider thread

This is the toy counterexample for a formulation of preference learning
under self-selected, compressed, and drifting feedback — the same spine as
the author's workshop work on human-centred recommender systems (agency vs
preference satisfaction), LLM/agents-for-recommendation instrumentation and
offline-to-online evaluation, and preference-learning formulation. The
simulation exists so the claim can be run, not just read.

## Licence

MIT. Synthetic data; reuse freely with attribution.
