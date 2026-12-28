<!-- Improved README for cocoraven/bradley-terry-preference-miscalibration.
     Replace the existing README with this file. Numbers are from output.txt,
     seed 20261228. Update Space/dataset links once those are live. -->

# Where Bradley-Terry miscalibrates

**Your preference data is lying to you. Here is the smallest runnable proof.**

Two reproducible simulations of how preference learning breaks when the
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
(same generative process, full provenance) ·
[write-up: When Bradley-Terry lies](#) <!-- TODO: blog URL -->

## Quickstart

```bash
git clone https://github.com/cocoraven/bradley-terry-preference-miscalibration
cd bradley-terry-preference-miscalibration
python3 simulation.py
```

Python 3, standard library only, fixed seed (`20261228`), under a second,
identical output every run. Captured output: [`output.txt`](output.txt).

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

## Interpretation: select, compress, drift

Preference data is not found; it is produced. Three distortions follow:

1. **Select (exposure selection).** The system chose which pairs were
   compared, and under what presentation. Unlogged, that choice is
   absorbed into the estimated preferences (Case B).
2. **Compress (label compression).** The winner bit hides the reason.
   Multi-reason preferences can cycle while looking like indifference
   (Case A).
3. **Drift (endogenous drift).** Past rankings shift future preferences,
   so the system partly manufactures what it later "satisfies". Not
   simulated here; it is the third leg of the formulation this artefact
   accompanies.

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
- Nothing here estimates effect sizes in any real product.

## Roadmap

- [ ] Interactive Space with cycle/exposure sliders (in this artefact set)
- [ ] Synthetic dataset release with schema and provenance card
- [ ] Drift simulation: repeated exposure shifts true strengths, naive fit
      chases its own tail
- [ ] Reason-aware model comparison (multi-objective / context-dependent)
      against the oracle bound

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
