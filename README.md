# The ARC Principle and the Eden Protocol

**The code, data and recorded outputs behind a research programme on recursive intelligence
scaling and embedded AI alignment.** 35 document folders, and the code and recorded outputs of the papers' experiments.
The registered study units keep their recorded outputs on OSF, beside their registrations.

[![OSF DOI](https://img.shields.io/badge/OSF-10.17605%2FOSF.IO%2F6C5XB-blue)](https://doi.org/10.17605/OSF.IO/6C5XB)
[![Zenodo DOI](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.24352688-blue)](https://doi.org/10.5281/zenodo.24352688)

## What this repository claims, and what it does not

It ships the material a reader needs to check the programme's results: the code that was
run, the outputs that code recorded, and the canonical released documents under papers/.

What the work has been through is internal and never independent: adversarial refutation
rounds, automated gates run on every release, source and quotation checks against each
cited work, and dated revisions with published corrections, a system shown whole on
[the review page](https://www.michaeldariuseastwood.com/review/). Nothing here has yet been
independently replicated or through formal peer review, and those checks replace neither.
Each paper marks any result or prediction its author has retracted or withdrawn, and Paper IX,
Section 6.3, lists the predictions; the results table below gives each document's status, and the
[corrections notice](https://www.michaeldariuseastwood.com/research/corrections/) is
authoritative where a result has been corrected or withdrawn. A claim of priority for the theory's five components together was withdrawn on 12 November 2026; [`priority-claims/README.md`](priority-claims/README.md) states it.

## Repository structure

```
arc-principle-validation/
├── README.md                  this file
├── LICENCE                    the Apache License 2.0: code, experiments, data and results
├── NOTICE                     the copyright and citation notice
├── LICENCE-CODE.md            what the Apache licence covers here, and what it does not
├── LICENCE-PAPERS.md          papers, text, figures and PDFs: CC BY 4.0
├── CITATION.cff               machine-readable citation
├── EXPERIMENTS-INDEX.md       every experiment's home, with each of its files
├── papers/                    35 document folders, each with its own README
├── experiments/               nine experiment homes, shared code and superseded scripts, mapped in experiments/README.md
├── instruments/               reference code for runs not yet made, mapped in instruments/README.md
├── priority-claims/           the dated provenance record
└── docs/                      reproducibility notes, release notes, PDF checksums
```

Every paper folder has a `README.md` saying what is in it and what it is for, and
[`EXPERIMENTS-INDEX.md`](EXPERIMENTS-INDEX.md) says what every file of every experiment home is. Start with
[`experiments/README.md`](experiments/README.md) if you came to check a result.

See [the publication canon](docs/PUBLICATION-CANON.md) and [release manifest](papers/publication-manifest.json) for the separation of document exports from website pages.

## Where everything is

| You want | Go to |
|---|---|
| A document at its latest version | its folder in [`papers/`](papers/), listed in [`papers/README.md`](papers/README.md); every version is on OSF under the document's DOI |
| The code and recorded outputs behind a result | [`EXPERIMENTS-INDEX.md`](EXPERIMENTS-INDEX.md), then the experiment's home in [`experiments/`](experiments/); Papers VIII and X keep theirs in their own folders under `papers/` |
| Reference code for runs not yet made | [`instruments/`](instruments/) |
| A registered study unit | its registration and results on OSF: Unit 06, the corrector-class audit ([registration](https://doi.org/10.17605/OSF.IO/RV2B5), [results](https://doi.org/10.17605/OSF.IO/4BPHG)); Unit 83, a counted test of in-loop correction with depth ([registration](https://doi.org/10.17605/OSF.IO/MN73W), [results](https://doi.org/10.17605/OSF.IO/98HKR), and its code in [`experiments/unit-83-counted-p21/`](experiments/unit-83-counted-p21/)); Unit 82, a counted test of corrector-panel independence ([registration](https://doi.org/10.17605/OSF.IO/JUFG4), [results](https://doi.org/10.17605/OSF.IO/RTYXS)); Unit 83b, the same counted test as Unit 83 on three providers ([registration](https://doi.org/10.17605/OSF.IO/4HK32), [results](https://doi.org/10.17605/OSF.IO/8WBQA)). Registered on 17 December 2026 and not yet run: Unit 06b, the corrector-class audit's second attempt ([registration](https://doi.org/10.17605/OSF.IO/825TZ)), and Unit 87, a counted test of whether a trained-in rule of conduct survives later skill training ([registration](https://doi.org/10.17605/OSF.IO/ZFDJQ)) |
| The priority record | [`priority-claims/`](priority-claims/) |
| Release notes and the PDF checksums | [`docs/`](docs/) |
| The licences | the code, data and results are under the Apache License 2.0 ([`LICENCE`](LICENCE), [`NOTICE`](NOTICE)); the papers are CC BY 4.0 ([`LICENCE-PAPERS.md`](LICENCE-PAPERS.md)) |
| The OSF project | [osf.io/6c5xb](https://osf.io/6c5xb/); its `00-START-HERE.md` lists every document with its DOI and code folder, and says which of the project's own folders are in use |

**Kept, but not in use:** superseded files in `_archive/` and `archive/` folders; the four early scaling scripts in [`experiments/arc-scaling-lineage/`](experiments/arc-scaling-lineage/); in three paper folders, the same edition under the document's earlier file name; and Paper X's June 2026 deposit texts in its `osf/` folder.

## Rules this repository follows

**Every paper has its own registry component.** Each document is deposited as its own
component under the parent record rather than folded into a single suite deposit, so that a
paper can be cited, versioned and corrected on its own identifier. The parent record in the
deposit table below is the suite, and it is not a substitute for the per-paper component.

**Superseded material is archived.** Superseded and duplicated files move to an `_archive/` or
`archive/` folder local to their own home.

**A fresh collection writes a new dated file beside the recorded one.** Where a recorded output was
replaced in place (Paper VII's in March 2026, Paper X's in June 2026), the earlier version is in the git history.

**Code that has produced no result is not filed as an experiment.** `experiments/` holds runs
that produced results, the shared code and engine they use, and one superseded set of early scripts;
`instruments/` holds instruments for runs that have not been made.

## The oversight assay, an instrument (7 September 2026)

The [exact arithmetic oversight assay](instruments/oversight-assay/README.md)
scores raw model responses, with fixed denominators and
explicit failure handling. It is an instrument-development task, not a new empirical
result or a validated alignment metric. The [decision-study proposal](docs/oversight-decision-study-20260907.md)
connects a measurable oversight failure, comparison and potential configuration decision.

The theory's predictions were registered on OSF on 8 September 2026; the registration's row
below gives its current version. Code, a DOI,
a timestamp or a repository deposit does not make an experiment registered, tested,
peer reviewed or independently replicated. The current protocol and paper versions
are listed on the [research website](https://www.michaeldariuseastwood.com/research/).

## The ARC Principle

```
U = I x R^alpha     proposed relationship, conditional on the measured domain
```

| Symbol | Meaning |
|--------|---------|
| `U` | effective capability |
| `I` | baseline capability in the specified measurement model |
| `R` | recursive depth |
| `alpha` | scaling exponent to estimate and compare against rival functional forms |

**The historical prediction was `alpha_sequential > 1 > alpha_parallel`.** Paper II
reports an exploratory sequential/parallel ordering. A general compute-matched causal
advantage and a universal scaling law are not established by that observation. The early
super-linearity estimate of approximately 2.24 was retracted; the surviving v13 estimate,
approximately 0.49 from one model (0.59 by endpoint estimate, interval [-1.3, 2.9]), is
inconclusive. Super-linearity remains an open prediction and is not confirmed. The
`R^2 = 1.00000000` fit reported in an earlier version was an algebraic identity check and
never an empirical validation.

## Results, with their current status

| Document | What it reports | Status |
|----------|-----------------|--------|
| [Paper I](papers/Paper-I-ARC-Principle/) | the original statement, `U = I x R^alpha` | published |
| [Paper II](papers/Paper-II-Experimental-Validation/) | sequential exceeded parallel wherever both exponents could be estimated | exploratory ordering; the general advantage remains unresolved |
| [Paper III](papers/Paper-III-Alignment-Scaling-Problem/) | a conditional model and measurement programme, not proof that a named alignment method must fail or that embedded correction survives unrestricted self-modification; 13 falsification criteria | published |
| [Paper IV.a](papers/Paper-IV-a-Baked-In-vs-Computed-Alignment/) | When an AI reasons longer, does its alignment improve, stall or decline? | pilot |
| [Paper IV.b](papers/Paper-IV-b-Alignment-Saturation-at-Low-Depth/) | Do alignment gains level off as language models reason longer? | pilot |
| [Paper IV.c](papers/Paper-IV-c-ARC-Align-Benchmark/) | a benchmark for evaluating AI alignment as reasoning depth varies | specification, with one unregistered first run (six models: three rose with depth, two were flat, one fell) under the caveats of an October 2026 code review |
| [Paper IV.d](papers/Paper-IV-d-The-Effect-of-Blinding-on-AI-Alignment-Evaluation/) | on the programme's own benchmark, unblinded rises did not hold in a later run that changed several things, a bundle of blinding steps among them (one reversal, one loss to null) | pilot; several components changed together and a code review found defects, so no single cause is claimed |
| [Paper V](papers/Paper-V-Stewardship-Gene/) | the Eden intervention on stakeholder care | five per-model results stand; the Fisher-combined figure of 6.3 x 10^-21 is **withdrawn** under AQ-017, because independence among the five tests was never established |
| [Paper VI](papers/Paper-VI-Honey-Architecture/) | entangled loss functions for self-modifying AI safety | mechanistic in simulation, exploratory against live models; the first run's collapse of the baseline did not recur in thirty further runs, and all four implementations left the forward pass's scale out of the stored-weight update |
| [Paper VII](papers/Paper-VII-Cauchy-Unification/) | the cross-domain functional-equation classification | **published.** The grid has four cells, not three, as Section 3.1 states, and the three-family framing is withdrawn. The abstract says what Section 3.2 states: a power law for multiplicative composition and an exponential for additive composition. A saturating form follows from none of them: it needs added assumptions, a ceiling on output and dynamics of its own, since a ceiling alone selects no form. The primary statistic is a permutation test conditioned on both marginals, not the binomial reported previously |
| [Paper VIII](papers/Paper-VIII-The-Load-Bearing-Proof/) | whether entangled safety is load-bearing | one null, one inconclusive and one simulation result leave the safety-capability trade-off unproven at the scale tested, and whether embedded safety brings a measurable benefit open |
| [Paper IX](papers/Paper-IX-Synthesis-and-Roadmap/) | which of the programme's claims survived their tests, and a roadmap by law and by unit of what each next test can decide | synthesis |
| [Paper X](papers/Paper-X-Coupled-CoScaling-Correction/) | coupled co-scaling of capability and correction | published |
| [Paper XI](papers/Paper-XI-Convergence/) | whether separate fields are converging on the same principle, with the sources compared claim by claim | published |
| [Paper XII](papers/Paper-XII-Public-Benchmark-Rescoring/) | a protocol to test whether blinding changes AI evaluation scores on a public benchmark the programme did not build (MT-Bench by default) | protocol at the draft-registration stage; no data collected |
| [Paper XIII](papers/Paper-XIII-Self-Acceleration-Exponent/) | the self-acceleration exponent | published |
| [Paper C](papers/Paper-C-PNP/) | polymathy and neurodivergent cognition: the Polymathic Neurodivergent Profile (PNP) and the Capability-Adjustment Fallacy | published |
| [HRIH Paper](papers/HRIH-Paper/) | a cosmological hypothesis | **speculative, outside the empirical core.** No result in this repository bears on it and it is not part of the evidence base |
| [HRIH, the Bayesian and physical research programme](papers/HRIH-Bayesian-and-Physical-Research-Programme/) | how Bayesian model comparison could weigh the cosmological hypothesis | **speculative, outside the empirical core**; working paper |
| [The ARC Theory](papers/The-ARC-Theory/) | the theory-level statement | published |
| [The ARC Theory, two-page form](papers/The-ARC-Theory-Two-Page-Form/) | the theory in two pages | published |
| [Operational Definitions](papers/Operational-Definitions/) | what the ARC Theory's quantities measure | published |
| [The mathematics of Laws IV and V](papers/Laws-IV-V-Mathematics/) | when installed values fade with training, and whether building them in first changes that | report; the mathematics in development |
| [Recursive Dynamics, the founding paper](papers/Recursive-Dynamics-Founding-Paper/) | the science of systems that improve themselves | published |
| [The theory-level predictions registration](papers/ARC-Theory-Predictions-Registration/) | twenty-two severable propositions, registered before any admissible confirmatory outcome; version 1.105 adds P23, dated from that version | registered on OSF, 8 September 2026; the registry's updates to version 1.104, 29 October 2026, and to version 1.105, 18 November 2026 |
| [The Dated Prediction Register](papers/Dated-Prediction-Register/) | forward predictions as one verifiable chain | published |
| [The ARC Alignment-Scaling Working Report](papers/ARC-Alignment-Scaling-Working-Report/) | the live laboratory notebook of the alignment-scaling work | working report |
| [Foundational](papers/Foundational/) | the ARC Principle's cross-domain foundation: which composition rules restrict scaling families, and a cumulative-advantage model of recursive gains | published; its proposed general dimensional bridge remains unproved |
| [On the Origin of Scaling Laws](papers/On-the-Origin-of-Scaling-Laws/) | which composition and transport assumptions justify a scaling prediction, with one prospective transport test | published; its Prediction 2 is withdrawn |
| [Eden Engineering](papers/Eden-Engineering/) | the protocol architecture specification | specification |
| [Eden Vision](papers/Eden-Vision/) | the philosophical foundations | position paper |
| [Executive Summary](papers/Executive-Summary/) | the programme overview | overview |
| [Master Table of Contents](papers/Master-Table-of-Contents/) | suite navigation | index |
| [The HARI Treaty, the Draft Treaty on Hardware-Aligned Recursive Intelligence: What evidence should justify international safeguards for advanced AI?](papers/HARI-Treaty-Paper/) | a conditional governance proposal | working draft; specialist and external review remain open |
| [The HARI Treaty draft instruments](papers/HARI-Treaty-Draft-Instruments/) | the Draft Treaty on Hardware-Aligned Recursive Intelligence | working draft; its existing review remains open |

Where a result is under correction or withdrawn, the
[corrections notice](https://www.michaeldariuseastwood.com/research/corrections/) is
authoritative and this page is not.

## Where the master copy lives

Each paper is written and versioned privately by the author. Each approved release is
published under its DOI on OSF and on
[michaeldariuseastwood.com](https://www.michaeldariuseastwood.com/research/papers/), which carry
the same PDF, and this repository receives the same files after each release. Until October
2026 this section said the website pages were the master copies; they are published copies.

**This repository is authoritative for reproduction.** The code, data and experiment runners
here are the ones that produced the results. If a paper mirror here disagrees with the
release published under its DOI, the published release is correct and this copy is behind.
Please [open an issue](https://github.com/MichaelDariusEastwood/arc-principle-validation/issues) if
you find that, because a lagging mirror is a defect rather than a variant.
## Two ways to check this work

**Without credentials, from a clone.** Every paper's full text, the experiment code and the
recorded run outputs are committed here. The experimental papers ship their dated per-model
result files. A reviewer with a clone and Python can read the code that produced the data,
re-run the analysis over the recorded outputs, and check any document against its committed
checksums. No API key, account or spend is needed for any of that.

**By re-collecting from live models.** Reproducing a collection from scratch needs Python
3.10 or later and access to the relevant providers, plus the associated cost. Each experiment that
collects from live models has a guide that states its requirements: `REPRODUCE.md` in most homes,
`REPRODUCTION.md` for Unit 83 and `REPRODUCIBILITY.md` for Paper X.

## Running an experiment

Experiments live in two places, and both are real. Papers VIII and X keep their experiments
in their own folders: `papers/Paper-VIII-The-Load-Bearing-Proof/experiments/` and
`papers/Paper-X-Coupled-CoScaling-Correction/`. The top-level `experiments/` tree holds nine
experiment homes: eight for papers and one for Unit 83; [`experiments/README.md`](experiments/README.md) maps each one to the documents it
supports.

Where an experiment supports it, prefer the shared gateway:

```bash
export EDEN_GATEWAY_URL=...
export EDEN_GATEWAY_API_KEY=...
```

Direct provider keys remain in use for older standalone runs that have not been moved behind
the gateway.

```bash
# Paper VII: 50-domain validation
cd experiments/cauchy-unification__Paper-VII
python scripts/arc_50_domain_universal_test.py --json-output results/my-run.json   # a new name: the default is the recorded file

# Paper VIII: gated self-modification simulation
cd papers/Paper-VIII-The-Load-Bearing-Proof/experiments/code/architectural-gated-self-mod
python src/run_train.py --config configs/default.yaml
```

## Falsification

Paper III states thirteen conditions that would refute or significantly weaken its framework
(Section 7, Table 21). Eden Engineering states what would refute each part of its
specification (Section 5.2, Table 3).

## Prior and parallel work this programme does not claim

**Sequential over parallel.** Sharma, A. and Chopra, P. (2025), *The Sequential Edge: Inverse-Entropy
Voting Beats Parallel Self-Consistency at Matched Compute*, [arXiv:2511.02309](https://arxiv.org/abs/2511.02309),
4 November 2025, report that sequential reasoning outperforms parallel self-consistency. They compared
accuracy and fitted no scaling exponent, so their result is evidence neither for nor against Law I, the
ARC Principle. The finding is theirs, and **no priority is claimed for it here**.

**The geometric exponent.** `alpha = d/(d+1)` is **not claimed as original here**: West, Brown and
Enquist (1997, 1999) and Banavar, Maritan and Rinaldo (1999) derived it for transport networks. The
composition equations are classical as well (Cauchy, 1821). What the programme adds is in two papers.
Paper VII asks whether the rule by which a process composes determines the form of its scaling law, and tests
the rule on a classified set of domains; the equations fix the family of a law, not its exponent. *On the
Origin of Scaling Laws* sets out the assumptions each form needs, with one prospective test of them. Paper
VII's row above gives the corrections made to it, and the corrections notice is authoritative.

## Citation

This repository ships a machine-readable [`CITATION.cff`](CITATION.cff). On GitHub, use the
**Cite this repository** button in the sidebar to export APA or BibTeX from it.

To cite this repository:

> Eastwood, M.D. (2026). *arc-principle-validation: the code, data, results and papers of the ARC Theory
> research programme.* Zenodo. https://doi.org/10.5281/zenodo.24352688

To cite the programme:

> Eastwood, M.D. (2026). *The ARC Theory.* OSF. https://doi.org/10.17605/OSF.IO/6C5XB

```bibtex
@misc{eastwood2026arc,
  author    = {Eastwood, Michael Darius},
  title     = {The ARC Theory},
  year      = {2026},
  publisher = {OSF},
  doi       = {10.17605/OSF.IO/6C5XB},
  url       = {https://doi.org/10.17605/OSF.IO/6C5XB}
}
```

If your work rests on one paper, cite that paper by its own DOI, in its folder's README.

| Deposit | DOI |
|---------|-----|
| Complete suite, parent record | [10.17605/OSF.IO/6C5XB](https://doi.org/10.17605/OSF.IO/6C5XB) |
| This repository, archived on Zenodo at each release (all versions) | [10.5281/zenodo.24352688](https://doi.org/10.5281/zenodo.24352688); the first release, v2026.11.18 of 18 November 2026, is [10.5281/zenodo.24352689](https://doi.org/10.5281/zenodo.24352689) |

The deposit record's own description is author-held and refreshed at deposit time rather than
by branches, so its document count can trail `CITATION.cff`, which carries the current one.

## Related

- **Book.** Eastwood, M.D. (2026). *Infinite Architects: Intelligence, Recursion, and the
  Creation of Everything.* ISBN 978-1806056200.
- **Research hub.** [michaeldariuseastwood.com/research](https://www.michaeldariuseastwood.com/research/)

## Licence

Which licence applies depends on the material.

| Material | Licence |
|----------|---------|
| Code, experiments, scripts, data and results | the Apache License, Version 2.0: anyone may use, copy, change and share them, for any purpose, keeping the copyright notices and the [NOTICE](NOTICE) file; see [LICENCE](LICENCE) and [LICENCE-CODE.md](LICENCE-CODE.md) |
| Papers, text, figures and PDFs | Creative Commons Attribution 4.0 International (CC BY 4.0), see [LICENCE-PAPERS.md](LICENCE-PAPERS.md) |

Packages published before 22 November 2026 keep their own licence words, which said "all rights reserved" or named the
Replication Licence; those files are frozen and hashed, and the Apache License 2.0 now governs them.
[LICENCE-REPLICATION.md](LICENCE-REPLICATION.md) is kept as the record of the terms from 9 to 22 November 2026.

## Contributing

Contributions are welcome, **falsifications most of all**. If you find evidence that
contradicts the ARC Principle, or a result here that does not reproduce, please
[open an issue](https://github.com/MichaelDariusEastwood/arc-principle-validation/issues).
A failure to reproduce is the most useful thing anyone can send.

---

**Author.** Michael Darius Eastwood, London, United Kingdom.
[michaeldariuseastwood.com](https://www.michaeldariuseastwood.com)

**Earliest dated statement.** 8 December 2024, a manuscript self-emailed on that date, its
time signed by the sending server and sealed by Google's servers. A SHA-256 hash fixes the
bytes: any change to them changes the hash. It does not authenticate who made them or when.
The priority record is in [`priority-claims/`](priority-claims/).

**Copyright 2026 Michael Darius Eastwood.**

