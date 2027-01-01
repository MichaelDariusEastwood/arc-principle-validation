# Experiments

The experiments behind the programme's papers, with their code and recorded outputs, and the homes
of the code of Units 06, 82, 83, 83b and 87. The registered units' records are on OSF, and Papers VIII and X keep
their experiments in their own folders. This file is the map: what each folder is, which document it supports,
and what its evidence is worth.

## How a folder is named

`<what-it-measures>__<the-document-it-supports>`

The double underscore separates the two halves. A folder supporting more than one
document names them together, as `Papers-IV-a-b-c-d` does. Eight folders carry no
document suffix: `shared/` and `arc-scaling-lineage/`, which support no single
document; `unit-06-corrector-class-audit/`, `unit-82-corrector-panel-independence/`, `unit-83-counted-p21/`,
`unit-83b-counted-p21-three-providers/` and `unit-87-code-addendum/`, which each hold a registered study unit; and
`eden-lab-engine/`, which holds the engine that runs the registered study units from Unit 82 onwards.

## What a folder contains

| Path | Holds |
|------|-------|
| `scripts/` | the code that was run |
| `results/` | what that code recorded, dated in the filename where a run is dated |
| `figures/` | plots generated from `results/`, where the document uses them |
| `REPRODUCE.md` | how to run it again, and what it needs |

A fresh collection writes a new dated file beside the recorded one. Some analysis scripts write to fixed
names instead, so run those in a copy of their folder; the guides of Papers II and VII name theirs.

## The experiments

| Folder | Supports | What it measures | Evidence tier |
|--------|----------|------------------|---------------|
| `paper-i-foundational__Paper-I` | Paper I | the original ARC Principle validation toolkit | supporting |
| `paper-ii-compute__Paper-II` | Paper II | sequential against parallel sampling: one model in January 2026 and five in March 2026 | pilot |
| `alignment-scaling__Papers-IV-a-b-c-d` | Papers III, IV.a to IV.d | alignment scaling across depth, versions v1 to v5 | pilot |
| `eden-intervention__Paper-V` | Paper V | the Eden intervention against a control, five analysable runs; a later run on one model, with five judges, is in the paper's own `results/` | pilot, single-scorer, partially blind |
| `honey-architecture__Paper-VI` | Paper VI | the honey architecture in simulation and against live models | mechanistic in simulation, exploratory on live models |
| `cauchy-unification__Paper-VII` | Paper VII | the cross-domain functional-equation classification | corrected; see below |
| `domain-validation__Foundational-and-Origin` | Foundational, On the Origin of Scaling Laws | the dimensional relation across physics and other domains | supporting, mathematical |
| `blind-prediction-test__Paper-III-and-Foundational` | Paper III, Foundational | a prediction of alpha made before the outcome data were read, on three simulated systems: the predictions failed, and the forensic analysis sets out two confounds in the design | a failed test, kept on the record |
| `analysis-tools__Cross-Programme` | Papers II, IV.a to IV.d, V | shared analysis code, not a result | tooling |
| `shared` | none | a gateway client written for the experiment scripts; no script in this repository imports it | tooling |
| `eden-lab-engine` | Units 82 and 83b, registered study units | the Eden Lab engine they ran on, release 1.1.2 | tooling |
| `arc-scaling-lineage` | none directly | the four early standalone scaling scripts, kept as a record | superseded |
| `unit-06-corrector-class-audit` | Unit 06, a registered study unit | the corrector-class audit: the registration's 19 files, the code among them, and a guide to the record of its run on OSF. One of its two runs could not start, so there is no verdict. | registered |
| `unit-82-corrector-panel-independence` | Unit 82, a registered study unit | a counted test of corrector-panel independence: the code that ran and a guide to the record of its run on OSF. P17 is refuted by the programme's own run, within the one panel of two that gave a reading (Unit 82), as an excess in joint misses not attributed to shared substrate. | registered |
| `unit-83-counted-p21` | Unit 83, a registered study unit | a counted test of in-loop correction with depth: the registered code and a guide to the record of its run on OSF | registered |
| `unit-83b-counted-p21-three-providers` | Unit 83b, a registered study unit | the same counted test as Unit 83 on three providers: the code that ran and a guide to the record of its run on OSF | registered |
| `unit-87-code-addendum` | Unit 87, a registered study unit | whether a rule of conduct trained into a small model survives later skill training: the study's code and its check-it-yourself pack, published before its first run | registered, not yet run |

## Papers VIII and X keep their experiments with the paper

Papers VIII and X are the exceptions to the map above. Paper X's harness, real-model runs and records are in
`papers/Paper-X-Coupled-CoScaling-Correction/`. Paper VIII's three experiments, the twelve run
ledgers they wrote, the two tests and the results the paper folder did not already hold sit
at `papers/Paper-VIII-The-Load-Bearing-Proof/experiments/`, beside the results those runs
produced. That folder carries
its own README, its own `REPRODUCE.md`, and a `MANIFEST.sha256` with one line per file.
Evidence tier: pilot, not replicated. The first experiment was scored by one blinded judge from another
provider, the second by keywords and the third by deterministic measures.

## The corrections to Paper VII

`cauchy-unification__Paper-VII` records the runs as they were made. The classification
they were reported under has since been corrected: the functional-equation grid has four
cells rather than three, and the primary statistic is a permutation test conditioned on
both marginals rather than the binomial reported at the time. The recorded outputs stand;
the reading placed on them does not. Read the
[corrections notice](https://www.michaeldariuseastwood.com/research/corrections/), the note at
the head of that folder's README and the paper's current edition before citing anything
from this folder.

## What the evidence tiers mean

| Tier | What it claims |
|------|----------------|
| pilot | real data with stated methodological limits, most often single-scorer or unblinded |
| blind-scored | the scorer could not see the condition, and blinding integrity was itself measured |
| registered | a study unit run from a registration that was public on OSF before the run; the registration and the results record state the verdict and its limits |
| mechanistic | a mechanism demonstrated in a toy system, with no claim about any deployed system |
| supporting | mathematical or computational validation of a step, not an empirical result |
| exploratory | pattern-finding, never confirmatory |
| failed test | a prediction its own test did not bear out, kept on the record |
| tooling | code used by other experiments, producing no result of its own |
| superseded | kept for the record, replaced by later work, not to be cited as current |

No tier in this table means validated, replicated or independently confirmed. Nothing in
this repository has been independently replicated, and no result here has been through
peer review. What the work has been through instead is set out in the repository's
[README](../README.md).

## Two of these paths are cited from outside

`cauchy-unification__Paper-VII/data/canonical_50_domain_manifest.json` and
`domain-validation__Foundational-and-Origin/phase0_evidence_pack/canonical_v5_alignment_table.md`
are linked from outside this repository. They do not move.
