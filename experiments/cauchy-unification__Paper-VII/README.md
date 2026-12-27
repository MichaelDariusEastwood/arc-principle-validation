# Cauchy unification: the experiment home of Paper VII

The scripts, data and recorded outputs behind **Paper VII: Cauchy Unification**, as they were run in March 2026.

## Read this first: the reading of these runs has been corrected

The runs here are recorded as they were made, and their recorded outputs stand. The reading first placed on them does not: the paper has corrected it. The functional-equation grid has four cells rather than three, and the primary statistic is a permutation test conditioned on both marginals rather than the binomial reported at the time.

Several recorded outputs, script docstrings and file names in this folder still carry the earlier counts, probabilities and labels. They are kept unchanged as the record of what was run. A file name is the script's own, as first published, and is not a claim about the result.

**The paper's current edition states the result and its status:** [`papers/Paper-VII-Cauchy-Unification/`](../../papers/Paper-VII-Cauchy-Unification/). Where anything in this folder differs from it, the paper is right. This README states no result. The [corrections notice](https://www.michaeldariuseastwood.com/research/corrections/) is authoritative where a result has been corrected or withdrawn.

The paper's abstract gives the standing of the comparison in these words (version 3.23, 1 December 2026): "These counts describe the archived inputs. The model set lacked logarithmic and pure linear candidates." and "A replication with independent classification and a four-family test are preregistered by timestamp and not yet submitted for registration."

**How far the data are traced (27 December 2026).** Five of the twelve extension rows are not measurements. In `preregistration/extracted_data/extension_data.json`, rows EXT-04 to EXT-08 hold calculated values, and all five are among the ten matches that the run of 17 March 2026 recorded.

- EXT-06 (capacitor) equals `5 exp(-t)` at all 12 points, EXT-07 (drug elimination) equals `19.6 exp(-0.175 t)` at all 12, and EXT-08 (light transmission) equals `10^(-x/2)` at all 11, each after rounding to the printed place.
- EXT-05 (air pressure) is the U.S. Standard Atmosphere, 1976, a table computed from equations.
- EXT-04 (tree biomass) names a paper whose tables give regression equations and not weighed trees.

The file's own note says that all its values were digitised or transcribed from tables. For these five rows that does not hold. The four additive rows are all among the five, so the extension holds no measured test of the exponential family.

**The sources named in that file are mostly unconfirmed.** Of the other seven rows one is traced: EXT-11 (mobile telephones) follows the series it names as the World Bank republishes it; of 15 years that can be compared with the edition of 16 December 2026, 9 agree to within one subscription per hundred people and the furthest is 3.1 away. EXT-03 (rivers) differs: one of its 15 pairs stands in the station table of the report it names. The other five have not been traced to a page or a table. Two of them look constructed: EXT-09 (enzyme velocity) equals `100 S/(K + S)` at 11 of its 12 points, with `K` a simple fraction that changes from point to point, and EXT-02 (aftershocks) equals `500/t` at 10 of its 15. For EXT-06 the file names "laboratory data reproduced in Table 3.1", and its values are the formula above. So 10 of 12 records what the run returned, and no count of matches on measured data is drawn from it.

**The main comparison.** The 23 rows behind the count of 17 were compared with the sources they name on 27 December 2026. Five rows are traced (domains 1, 3, 8, 16 and 18), three of them matches. Two are traced in part (domains 2 and 13). Six hold values the named source does not give (domains 6, 10, 11, 12, 17 and 19). Ten are not matched to a source (domains 4, 5, 7, 15 and 20 to 25). So 17 of 23 records what the run returned on the archived inputs, and is not yet evidence from measurements. The data file and the recorded output are kept as they were.

**The temporal run.** The seven-domain run (`scripts/temporal_out_of_sample.py`) labels four domains confirmed. The inputs of one are traced: the transistor counts, though four of the last seven carry the wrong chip's name in the code. The solar and training-loss series are not matched to a source. The Wuhan series is not what its label says: 5,974 and 17,205 are the national totals to the end of 28 January and of 2 February 2020, five days apart where the row has three. Seventeen of the 19 Italian counts are official ones on the wrong day. No count is drawn from this run either. The code and its output are kept as they were.

## What the experiment asks

Does the composition operator of a process constrain the form of its scaling law? The original comparison covered 20 domains. That legacy script is still present for provenance; it uses a permissive `R² within 0.05` confirmation rule and is not the primary comparison.

The primary suite is:

- `scripts/arc_50_domain_universal_test.py`
- `data/canonical_50_domain_manifest.json`

Its design changes are:

- manifest-backed predictions and datasets
- strict family matching with no tolerance rescue
- actual hyperbolic fitting for the muscle domain
- explicit evidence tiers instead of one flat blended score

## Follow-up assets

This folder also holds the material prepared for a later replication of the 25-domain empirical cohort:

- a neutralised operator-classification packet and response template for an assessor outside the programme
- the archived 12-domain locked extension packet and its local dry-run execution
- null-control and negative-control scripts with their recorded outputs
- miss-analysis outputs that keep every miss as a miss
- a cross-library replication scaffold in R, with a status note recording that it is blocked locally (`Rscript` not installed)

The first 12-domain packet in this folder was exercised locally before any OSF timestamp, so it is a locked pilot extension and not a preregistered confirmation batch. Its twelve predictions were committed at 00:19:19 UTC on 17 March 2026 and pushed to this public repository a second later, a time GitHub's server recorded, twenty-three minutes before the fits ran.

Two written records in `results/` were made inside the programme and are internal checks, not independent ones: `independent_operator_classification.md` and `miss_analysis.md`. Each carries a note at its head that says so. No assessor outside the programme has classified these domains.

## Scripts

All scripts are in `scripts/`. They require Python 3 with NumPy and SciPy. `arc_unified_paradigm_test.py` also needs matplotlib, and it saves its figure to a folder fixed in the script, so it prints its results and then stops with an error unless that folder exists, as the recorded output shows. A header line in a script is kept as it was run; the author of the work is Michael Darius Eastwood.

| Script | Description | Role |
|--------|-------------|------|
| `arc_50_domain_universal_test.py` | **Primary.** Tiered 50-domain harness with manifest-backed inputs, a strict empirical endpoint and separate evidence tiers. | Primary comparison |
| `arc_20_domain_universal_test.py` | **Legacy.** 20-domain structured prediction comparison retained for provenance. Uses permissive legacy scoring and is not the primary comparison. | Original Paper VII empirical comparison |
| `build_operator_classification_packet.py` | Generates a neutralised operator-classification packet, response template and instructions that remove model-name hints from the 25 empirical domains. | Follow-up |
| `analyze_empirical_misses.py` | Generates machine-readable miss-analysis outputs that keep each miss as a miss. | Follow-up |
| `run_null_controls.py` | Runs family-label and shuffled-data null controls against the 25-domain empirical cohort. | Follow-up |
| `negative_controls.py` | Runs scrambled-data, random monotone, axiom-violating and bootstrap-stability controls. | Follow-up |
| `temporal_out_of_sample.py` | Fits candidate forms on an earlier data window and checks whether the same functional family is selected on a later window, in five domains. | Follow-up |
| `cross_validate_fits.R` | Repeats the empirical curve-fitting step in R to check the Python/SciPy winner selections once an R runtime is available. | Follow-up |
| `run_preregistered_extension.py` | Replays the first locked 12-domain extension packet against locally extracted data. Useful for audit and sourcing, but noncanonical because execution preceded any OSF timestamp. | Locked pilot dry run |
| `arc_complete_test_suite.py` | Six tests in one script, among them a numerical check of Cauchy's functional equations. Its docstring counts three scaling forms, the earlier reading; the paper gives four families. | Supporting: numerical checks |
| `arc_unified_paradigm_test.py` | Classifies fifteen test cases into regimes by Cauchy's functional equations. | Supporting: regime classification |
| `arc_rigorous_validation.py` | Checks Cauchy's functional equations numerically, then fits eighteen domains with three two-parameter functions under strict matching. | Supporting: numerical checks |
| `paper-vii-permutation-null.py` | The permutation test behind the probability printed in the paper's versions before 3.19: it holds both margins fixed and shuffles the pairing 400,000 times. It is kept as it was written. It reads a page of an earlier edition that is not in this repository, so it stops with an error here, and it does not give the current paper's figure, which is computed exactly on 23 rows from the two columns of the paper's own table (Section 4.2). | Superseded: the earlier permutation test |
| `arc_universal_proof.py` | Works through an argument from Cauchy's functional equations and maximum entropy to an exponent formula. The file name is the script's own; the paper states what the argument does and does not establish. | Supporting: theoretical derivation |

## Results

Recorded outputs are in `results/`. Each corresponds to a script above unless the table says otherwise:

| Results file | Source |
|--------------|--------|
| `results_50_domain_validation.txt` | `arc_50_domain_universal_test.py` |
| `results_50_domain_validation.json` | `arc_50_domain_universal_test.py` |
| `results_20_domain_validation.txt` | `arc_20_domain_universal_test.py` |
| `independent_operator_classification.md` | A second classification of the 25 empirical domains, made inside the programme on 17 March 2026: an internal check, not an independent assessment (see the note at its head) |
| `blinded_operator_classification_instructions.md` | Instructions for a classifier outside the programme, written by `build_operator_classification_packet.py` |
| `empirical_miss_analysis.md` | Miss-analysis report, from `analyze_empirical_misses.py` |
| `empirical_miss_analysis.json` | Miss-analysis structured output |
| `miss_analysis.md` | A written review of each miss, made inside the programme: an internal review (see the note at its head) |
| `null_control_results.md` | Family-label and shuffled-data null-control summary |
| `null_control_results.json` | Family-label and shuffled-data null-control structured output |
| `negative_control_results.json`, `negative_control_results.txt` | `negative_controls.py` |
| `results_temporal_out_of_sample.json` | `temporal_out_of_sample.py` |
| `cross_library_replication_status.md` | R replication blocker / readiness note |
| `results_preregistered_extension.txt` | First locked 12-domain extension dry run (pilot-only; not preregistered) |
| `results_preregistered_extension.json` | Structured output for the same pilot-only dry run |
| `results_complete_suite.txt` | `arc_complete_test_suite.py` |
| `results_arc_unified_paradigm_test.txt` | `arc_unified_paradigm_test.py` |
| `results_arc_rigorous_validation.txt` | `arc_rigorous_validation.py` |
| `results_arc_universal_proof.txt` | `arc_universal_proof.py` |

How to read the two probabilities in `null_control_results`. They are printed as `0.000000` because no simulated run
reached the observed count, and not because the probability is zero. By the usual count, one is added to both sides: with
10,000 runs the figure is 1 in 10,001, and with 20 runs it is 1 in 21, which is too coarse to show much. The `19/25` in
that file is the count of an earlier version of the paper. The paper's current text gives its own count and its own
probabilities. The files stay as they were written.

`results/README.md` explains the reader copies of the two archived result tables. The repository's [`EXPERIMENTS-INDEX.md`](../../EXPERIMENTS-INDEX.md) lists every file of this folder and says what each one is.

## Data and preregistration assets

| File | Purpose |
|------|---------|
| `data/canonical_50_domain_manifest.json` | The manifest of the 50-domain tiered suite |
| `data/blinded_operator_classification_packet.json` | Neutralised 25-domain packet for an operator-classification reviewer outside the programme |
| `data/blinded_operator_classification_template.json` | Response template for that packet |
| `preregistration/next_extension_protocol.md` | Archived draft for the first 12-domain extension packet; now marked as exercised locally and not valid as a prospective preregistration. Its thresholds are the words of the draft of March 2026; every outcome of a registered study is published |
| `preregistration/next_extension_manifest.json` | Locked local candidate list used by that exercised 12-domain extension dry run |
| `preregistration/osf_component_registration.md` | Archived OSF wrapper for the first packet, now marked not for unchanged upload as a preregistration. Its last section, on uploading, was a working note and asks nothing of a reader |
| `preregistration/osf_attachment_manifest.json` | Attachment inventory for the archived first-packet bundle |
| `preregistration/file_checksums.txt` | SHA-256 checksums for the archived packet files. One of the eight, `../results/cross_library_replication_status.md`, was edited on 4 September 2026 to take out a local folder path and no longer matches; its earlier bytes are in the git history |
| `preregistration/extracted_data/README.md` | Notes for the extracted-data folder, which holds the exercised local extension datasets |
| `preregistration/extracted_data/extension_data.json` | Extracted datasets used by the exercised local 12-domain extension dry run |

## How to run

Four of the commands below (the packet, the miss analysis, the null controls and the extension) have no option to change where they write and write over recorded files, so run them in a copy of this folder.

```bash
# The 50-domain tiered suite (primary)
python3 scripts/arc_50_domain_universal_test.py --json-output results/my-run.json   # a new name: the default is the recorded file

# Legacy 20-domain comparison retained for provenance
python3 scripts/arc_20_domain_universal_test.py

# Generate the neutralised operator-classification packet
python3 scripts/build_operator_classification_packet.py

# Generate the miss-analysis outputs
python3 scripts/analyze_empirical_misses.py

# Run null controls for the 25 empirical domains
python3 scripts/run_null_controls.py

# Replay the first locked 12-domain extension dry run (pilot-only)
python3 scripts/run_preregistered_extension.py

# Supporting scripts
python3 scripts/arc_complete_test_suite.py
python3 scripts/arc_unified_paradigm_test.py
python3 scripts/arc_rigorous_validation.py
python3 scripts/arc_universal_proof.py
```

## Provenance

Five of these scripts are also kept, byte for byte, in `domain-validation__Foundational-and-Origin/scripts/`: `arc_20_domain_universal_test.py`, `arc_complete_test_suite.py`, `arc_rigorous_validation.py`, `arc_unified_paradigm_test.py` and `arc_universal_proof.py`. They are collected here with the rest of the paper's scripts.

## Evidence tier

Corrected, as [`experiments/README.md`](../README.md) gives it: the recorded outputs stand; the reading placed on them does not. No tier in that file's table means validated, replicated or independently confirmed.

## Paper

Paper VII: Cauchy Unification, located at:
`papers/Paper-VII-Cauchy-Unification/`
