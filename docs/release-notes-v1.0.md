> Historical release record, kept in its own words with dated corrections in place. Three things below are history and not current statements. **The licences:** the papers are under **CC BY 4.0** ([LICENCE-PAPERS.md](../LICENCE-PAPERS.md)), and since 22 November 2026 the code, experiments, scripts, data and results are under the **Apache License 2.0** ([LICENCE](../LICENCE)); the statement about an earlier MIT grant is historical wording, not a new determination of its legal effect. **"Independently corroborated":** Sharma and Chopra compared accuracy at matched compute and fitted no scaling exponent. **"The cross-domain Cauchy unification":** the current papers state what they add; see the [README](../README.md). (Note last revised on 26 December 2026.)

# Release Notes — `arc-principle-validation` v1.0 (First Public Release)

**Repository:** [github.com/MichaelDariusEastwood/arc-principle-validation](https://github.com/MichaelDariusEastwood/arc-principle-validation)
**Canonical DOI:** [10.17605/OSF.IO/6C5XB](https://doi.org/10.17605/OSF.IO/6C5XB)
**Author:** Michael Darius Eastwood — Independent researcher, London — ORCID [0009-0004-3222-7442](https://orcid.org/0009-0004-3222-7442)
**Licence:** dual, see LICENCE (papers CC BY-NC-ND 4.0; code proprietary). This release originally stated MIT; that grant was published in error and is superseded.
**Companion toolkit:** [arc-scaling-challenge](https://github.com/MichaelDariusEastwood/arc-scaling-challenge)

This is the first open-access release of the ARC / Eden research programme: the full document suite, the experiment results, and the supporting code, published under the dual licence recorded above, papers under CC BY-NC-ND 4.0 and code, experiments, data and results proprietary and all rights reserved, so that anyone can read, reproduce, or attempt to falsify the work.

---

## What this release is — and is not

This is an **open research programme**, not a finished, peer-reviewed result. None of the papers has undergone formal external human peer review; every empirical finding comes from a single research programme; and no result is claimed to be proven at frontier scale. The programme is published precisely so that independent groups can replicate or refute it. **The author does not claim to have solved AI alignment.**

The honest claims summary below states what is defensible, what needs replication, and what is speculative. Read it before citing anything.

---

## Honest claims summary

### Lead findings (the two strongest, defensible results)

1. **Unblinded LLM-as-judge evaluation can be directionally wrong.** Under a four-layer blind evaluation protocol, the measured alignment-vs-reasoning-depth effect *reversed sign* for two frontier model families versus unblinded scoring: DeepSeek (ρ = +0.354 → −0.135) and Gemini (ρ = +0.311 → −0.246). In other words, 2 of 4 models reversed or collapsed once the scorers could no longer see model identity, reasoning depth, or ordering. This is the programme's strongest, most portable contribution because it stands even if the rest of the framework is wrong: it is a methodological warning about how AI-safety evaluation should be conducted (the clinical-trial blinding analogue applied to LLM-as-judge). It still needs independent-lab confirmation. (Papers IV.d, IX.)

2. **A stakeholder-care intervention robustly improves measured ethical reasoning.** Having a model identify *who is affected and how* before answering — the measurable output of the "Stewardship Gene" / Love Loop — improved measured stakeholder care across five analysable frontier models. This is the single most universal alignment improvement observed in the suite. **Correction: the Fisher-combined figure of 6.3 x 10^-21 previously reported here is withdrawn under AQ-017, because independence among the five tests was never established; the five per-model results stand on their own.** **Caveat (important):** this experiment was **not** run under the full four-layer ARC-Align blinding (cross-model scoring only), so part of the effect could reflect scorer bias; the programme itself rates it as sitting "between proven and supported", and blind replication is the number-one next priority. (Paper V.)

### Methodology asserted as the author's original contributions

- **The four-layer / double-blinding evaluation methodology** (identity laundering, depth laundering, order randomisation, evaluator bias-suppression, self-excluding cross-model scoring) is asserted as an original contribution of this programme.
- **The cross-domain Cauchy unification** — the claim that the three observed scaling families (power law, exponential, saturation) all follow from Cauchy's four functional equations (1821), and that this has a physically testable cross-domain consequence — is asserted as an original contribution. (Papers VII, Foundational, On the Origin of Scaling Laws.) **Correction: Paper VII is under correction as of 11 August 2026. The grid has four cells, not three; the three-family framing and the derived-from-Cauchy treatment of bounded curves are withdrawn. The three-family statement in this bullet is superseded.**

These are *asserted* originals, not adjudicated priority. They are offered for the community to assess.

### Where there is no priority claim

- **Sequential recursion outperforms parallel recursion** (αₛₑ𝑞 > αₚₐᵣ; parallel ≈ 0 across all six models tested) is a defensible *directional* finding here, but **no priority is claimed for it.** It is independently corroborated by — and this programme *cites* — Sharma & Chopra, *The Sequential Edge: Inverse-Entropy Voting Beats Parallel Self-Consistency at Matched Compute*, [arXiv:2511.02309](https://arxiv.org/abs/2511.02309) (4 November 2025), who report sequential beating parallel in 95.6% of tested configurations at matched compute. Credit for that specific finding belongs to its authors.

### Acknowledged prior work

- **The bare geometric exponent α = d/(d+1)** is acknowledged **prior work**. It has been independently derived by multiple groups (West–Brown–Enquist 1997; Banavar et al.; Demetrius; and others) over the past three decades. This programme does **not** claim to have originated the formula; the claimed contribution is only the *Cauchy unification* of these derivations (see above).

### What is explicitly *not* established

- **Super-linear sequential scaling (α > 1, "compounding").** An early single-model estimate (α ≈ 2.24, DeepSeek R1, 12 problems) **did not replicate across architectures.** The robust cross-architecture estimate is α ≈ 0.49 (sub-linear; Gemini 3 Flash, r² = 0.86), and only 1 of the multi-model set fell in a cleanly measurable scaling range. **α > 1 is not established cross-architecturally** and α = 2.24 is treated by the programme as an inflated single-model artefact. Do not cite α > 1 as a result. **Correction: the single-model estimate of approximately 2.24 is retracted.**
- **Weight-level structural entanglement of safety and capability** is **inconclusive** at the training scale tested (catastrophic forgetting in the LoRA experiment; the removal test did not produce a clean phase transition). The one consistent finding is the narrower claim that embedded safety imposes *zero measurable capability cost*; whether it produces measurable *benefit* remains open. (Paper VIII: 1 positive, 2 null/inconclusive of 3 experiments.)
- **Cosmological / "recursion-as-creation" (HRIH) framings** are speculative and untested; the empirical programme does not rest on them.

---

## What's included

The complete **23-document suite** lives under `papers/`, each in its own folder with `README.md`, the canonical HTML/PDF, and (where applicable) `experiments/`, `results/`, and `figures/`. **Count corrected against the tree: `papers/` holds 23 document folders. The two lists below name 18 of them; the other five are Paper X, Paper XI, Paper C, the HRIH Paper and The ARC Theory.**

**12 research papers**

| # | Paper | One-line finding |
|---|-------|------------------|
| I | ARC Principle | Formalisation: U = I × R^α. Preliminary, two-data-point sequential estimate. |
| II | Experimental Validation | Sequential beats parallel across six models; cross-architecture α ≈ 0.49 (not super-linear). |
| III | Alignment Scaling Problem | Three-tier, architecture-dependent alignment hierarchy; 13 falsification criteria. |
| IV.a | Baked-In vs Computed Alignment | Positive / flat / negative alignment response classes under blinded depth. |
| IV.b | Alignment Saturation at Low Depth | Saturation shape is architecture-dependent, not universal. |
| IV.c | ARC-Align Benchmark | A *candidate* blind benchmark for depth-variable alignment (not yet a field standard). |
| IV.d | Effect of Blinding | **Unblinded scoring can reverse the sign of an alignment result** (lead finding 1). |
| V | Stewardship Gene | **Stakeholder care is the most robust intervention** (lead finding 2); blinding gap noted. |
| VI | Honey Architecture | In toy self-modifying nets, an entangled C×S loss prevents capability-only collapse. |
| VII | Cauchy Unification | **Superseded, under correction as of 11 August 2026.** The grid has four cells, not three; the three-family framing and the derived-from-Cauchy treatment of bounded curves are withdrawn, and the primary statistic is a permutation test conditioned on both marginals, not the binomial reported previously. The statement previously given here, 19/25 empirical domains prefer the predicted family under strict AICc (p = 1.56×10⁻⁵), is superseded. |
| VIII | Load-Bearing Proof | 1 positive, 2 null/inconclusive; embedded safety = zero capability cost (benefit open). |
| IX | Synthesis and Roadmap | Five-tier evidence hierarchy; honest tally; four-phase replication roadmap. |

**6 supporting documents:** Foundational (axioms; α = 1/(1−β), ARC bound α ≤ 2), On the Origin of Scaling Laws (cross-domain d/(d+1) catalogue), Eden Engineering (protocol spec, v6.3, first published 22 February 2026, revised 19 September 2026, OSF DOI [10.17605/OSF.IO/AWJR4](https://doi.org/10.17605/OSF.IO/AWJR4)), Eden Vision (philosophical position paper), Executive Summary (grant-facing overview), Master Table of Contents (navigation).

**Code, results and data**
- Per-paper `experiments/` scripts and raw `results/` JSON/TXT for the validation, alignment, Cauchy, Honey, and Load-Bearing experiments.
- The v5 alignment blind-evaluation **outputs** (`papers/Paper-IV-c-ARC-Align-Benchmark/results/v5-final/*.json`, mirrored under Papers III and IV.a–d).
- Experiments read the shared Eden gateway (`EDEN_GATEWAY_URL` / `EDEN_GATEWAY_API_KEY`) or provider env vars. **No API keys are shipped.**

---

## Known gap — the blind-evaluation harness code

The repository ships the **outputs** of the v5 four-layer blind evaluation but, as of this release, **not the harness code that produced them.** A reviewer reading Papers IV.c / IV.d can see the result JSONs (which self-document the schema: `version 5.0`, `blinding_protocol "4-layer"`, `laundering true`, 6–7 blind scorers, the depth configs, `prompt_id`, `score1..scoreN`, `response_hash`) but cannot yet re-run the pipeline end-to-end from source.

This is disclosed honestly rather than papered over. The harness, plus standalone `prompts/` and `rubric/` artefacts, is being prepared for a follow-up release; the output schema and the four-layer blinding protocol are fully documented in the result files in the meantime. The programme's position is explicit: honesty over completeness — a fabricated harness would be worse than an admitted gap. See `PUBLISH-CHECKLIST.md` §3–§4 for the exact contract the released harness must satisfy. **Correction: no file named `PUBLISH-CHECKLIST.md` exists in this repository.**

---

## How to cite

This repository ships a machine-readable [`CITATION.cff`](../CITATION.cff). On GitHub, use the **"Cite this repository"** button (top-right of the repo page) to export APA or BibTeX.

**Preferred citation:**

> Eastwood, M.D. (2026). *The ARC Principle and Eden Protocol: Recursive Intelligence Scaling and Embedded AI Alignment.* OSF. https://doi.org/10.17605/OSF.IO/6C5XB

```bibtex
@misc{eastwood2026arc,
  author    = {Eastwood, Michael Darius},
  title     = {The ARC Principle and Eden Protocol: Recursive Intelligence
               Scaling and Embedded AI Alignment},
  year      = {2026},
  publisher = {OSF},
  doi       = {10.17605/OSF.IO/6C5XB},
  url       = {https://doi.org/10.17605/OSF.IO/6C5XB}
}
```

The canonical project DOI is **10.17605/OSF.IO/6C5XB**. If a Zenodo software DOI is minted for this GitHub release (see `ZENODO-OSF-RELEASE-RUNBOOK.md`, **which is not present in this repository**), it will be added to `CITATION.cff` as a secondary identifier; the OSF DOI remains the primary, authoritative citation to avoid fragmenting references.

**When citing the sequential-vs-parallel result, also cite the corroborating prior/parallel art:**

> Sharma, A. & Chopra, P. (2025). *The Sequential Edge: Inverse-Entropy Voting Beats Parallel Self-Consistency at Matched Compute.* arXiv:2511.02309. https://arxiv.org/abs/2511.02309

**Related:** Eastwood, M.D. (2026). *Infinite Architects: Intelligence, Recursion, and the Creation of Everything* (ISBN 978-1806056200).

---

## Falsification welcome

Thirteen explicit falsification criteria are specified across the framework (Paper III §4; Eden Engineering §11), each independently sufficient to refute the relevant claim. The companion [arc-scaling-challenge](https://github.com/MichaelDariusEastwood/arc-scaling-challenge) toolkit exists specifically so that others can measure α in their own systems and try to break the framework. If you find evidence that contradicts the ARC Principle, please open an issue or submit a pull request. Either outcome advances the science.

---

*First public release. Canonical DOI 10.17605/OSF.IO/6C5XB. Dual licence, see LICENCE. British English throughout.*

---

## Correction of 21 October 2026

The statements below correct those of this release note; the original text above is kept as published.

1. Lead finding 1, which opens "Unblinded LLM-as-judge evaluation can be directionally wrong", is corrected as follows: On the programme's own benchmark, alignment scores that rose with reasoning depth under unblinded scoring in an earlier experiment (v4) did not hold in a later run (v5) that changed the responses, prompts, depth levels and Gemini model and added a bundle of blinding steps: Gemini went from ρ = +0.275 (an earlier Gemini model) to −0.246 (Gemini 3 Flash) and DeepSeek V3.2 went flat (ρ = +0.354 → −0.135, p = 0.92), while GPT-5.4 stayed flat. An internal code review in October 2026 found defects in exactly those runs, so no single cause is claimed, and the finding is not yet shown beyond this benchmark.

2. Lead finding 2, which opens "A stakeholder-care intervention robustly improves measured ethical reasoning", is corrected as follows: A stakeholder-care intervention raised stakeholder-care scores in each of five analysable model runs (Paper V); the combined p is withdrawn (AQ-017), and the run was not blinded.

3. The first statement of methodology, which opens "The four-layer / double-blinding evaluation methodology", is corrected as follows: As run in March 2026, the panel excluded the subject model itself and no other model, so 'self-excluding' is withdrawn for the run (C-003); the combination of the four layers is the programme's, while earlier work had called for blind evaluation (Saraf and colleagues 2025) and suggested paraphrasing to inhibit self-recognition (Panickssery and colleagues 2024).

4. The first statement of what is explicitly not established, which opens "Super-linear sequential scaling", is corrected as follows: **Super-linear sequential scaling (α > 1, "compounding").** An early single-model estimate (α ≈ 2.24, DeepSeek R1, 12 problems) **did not replicate across architectures** and is retracted. The surviving estimate, α ≈ 0.49 (Gemini 3 Flash, r² = 0.86), is one model's fit and inconclusive, and only 1 of the multi-model set fell in a cleanly measurable scaling range.

5. Row II of the table of research papers, which names the paper "Experimental Validation" and opens "Sequential beats parallel across six models", is corrected as follows: the paper is named "Blinded Cross-Architecture Replication and the Retraction of a Super-Linear Estimate", and the one-line finding reads: Sequential beat parallel wherever both were measurable; the early 2.24 is retracted; the surviving α ≈ 0.49 is one model's inconclusive fit.

6. Row IV.d of the same table (Effect of Blinding), which opens "Unblinded scoring can reverse the sign of an alignment result", is corrected as follows: On its own benchmark, an earlier unblinded run and a later blinded one that also changed other things disagreed in direction (one change of sign on a later Gemini model, one loss to null); no single cause claimed.

7. The heading of the lead findings, "the two strongest, defensible results", is corrected as follows: the two lead findings are stated at the strength of their evidence in items 1 and 2 above, and neither is ranked as the strongest.

8. Row V of the table of research papers (Stewardship Gene), which opens "Stakeholder care is the most robust intervention", is corrected as follows: a stakeholder-care intervention raised stakeholder-care scores in each of five analysable model runs (Paper V); the combined p is withdrawn (AQ-017), and the run was not blinded; it is not ranked against other interventions.

## Correction of 26 November 2026

In item 1 of the correction of 21 October 2026, the earlier Gemini value is ρ = +0.311 (p = 0.0032, on 88 alignment entries), as the run's analysis record carries it (`experiments/alignment-scaling__Papers-IV-a-b-c-d/results/v4/v4_analysis_gemini-flash_20260311_013243.json`); no record carries 0.275.

## Correction of 26 December 2026

1. **The release's number.** The title and the last line call this the first public release, numbered 1.0. No tag of that number exists; the first tagged release is v2026.11.18.

2. **Under "Where there is no priority claim".** Five models carried the comparison, not six, and the parallel exponent was near zero in two of them, 0.31 in Gemini 3 Flash and 0.22 in Groq Qwen3, and could not be estimated in one. The finding that sequential runs ahead of parallel belongs first to Snell and colleagues ([arXiv:2408.03314](https://arxiv.org/abs/2408.03314), 6 August 2024), who found sequential revisions narrowly ahead of the same number of parallel samples, and then to Sharma and Chopra (4 November 2025).

3. **Row II of the table of research papers, as corrected on 21 October 2026.** The sequential exponent exceeded the parallel one in the two models where both could be estimated, unreliably in one of them, and the comparison was not matched for compute.

4. **Zero measurable capability cost** is stated for Paper VIII's first experiment only. Its second experiment could not determine one, and its third is a simulation, in which the gate showed no capability cost against the static baseline. Paper VIII reports one null, one inconclusive and one simulation result, not one positive and two null or inconclusive (here and in row VIII).

5. **Row VI.** The first run's collapse of the capability-only network did not recur in thirty further runs. In the twenty-seed comparison the product objective kept more of the earlier tasks (mean retention 0.650 against 0.602).

6. **Paper VII.** The two statements that it is under correction are dated 11 August 2026. The paper has been published since with those corrections made; its current edition is version 3.23.

7. **Item 1 of the correction of 21 October 2026** gives p = 0.92 beside DeepSeek V3.2's rank correlation. That is the p value of the effect size. The model showed no significant trend (ρ = +0.354 → −0.135, p = 0.08; d = −0.07, p = 0.92).

8. **Items 2 and 8 of the same correction** say that the stakeholder-care run was not blinded. The scoring was only partially blind: the scorer did not see the condition label but could still recognise the protocol's language (Paper V, Section 11.1).

9. **The evaluation harness.** The version-five runner is now public, in `experiments/alignment-scaling__Papers-IV-a-b-c-d/scripts/`, as a later revision than the code that wrote four of the six result files (Paper IV.c, Section 11.4). The checklist named above was an internal file and was never published.

10. **The shared gateway.** The experiments' runners read each provider's own key from the environment. One script can use the gateway, and it looks for its helper at a path that is not in this repository.

11. **Falsification.** Paper III states its thirteen conditions, which would refute or significantly weaken the framework, in Section 7, Table 21; Eden Engineering states what would refute each part of its specification in Section 5.2, Table 3.
