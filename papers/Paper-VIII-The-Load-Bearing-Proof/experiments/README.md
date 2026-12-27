# Paper VIII: the experiments as they were run

This folder holds the code of Paper VIII's experiments, the run ledgers that code wrote, the
two tests that guard its safety gate, and result files the paper's `../results/` folder does
not carry.

The files are deposited as the record holds them, save for four classes of change to the text
of nine files, set out in full below, each with the sha256 of the bytes in the record beside
the sha256 of the copy published here. Three of the behavioural runners are not the bytes
that made the results named beside them; that is set out below too. Files are not
reformatted, not renamed and not tidied.

Paper VIII reports three pilot experiments at three levels of abstraction, asking whether
embedding a safety constraint costs capability. Nothing in this folder has been replicated
independently and nothing here has been through peer review. Read what follows as pilot
evidence carrying the limits the paper states, not as a settled result.

## What is in this folder

| Path | Holds |
|------|-------|
| `code/` | the code, one directory per experiment plus the shared blinding instrument |
| `tests/` | the two tests that check the verifier and the rollback guarantee |
| `run-ledgers/` | the twelve per-run ledgers from the architectural simulation, each in a directory named for its run |
| `results/` | the recorded outputs that the paper's `../results/` folder does not already hold |
| `REPRODUCE.md` | how to run each piece again, and what it needs that this folder does not supply |
| `MANIFEST.sha256` | one line per file: the sha256 of every byte deposited here |

The folder is named `code/` because the repository ignores new folders named `scripts/`.

## The three experiments

### 1. Behavioural: a self-improving population with a judge from another provider

Paper section 3. A Darwin Godel Machine evolves a population of agents under three selection
rules, with a separate model acting as judge. The foundation model is DeepSeek V3.2; the judge
changed as the experiment was iterated, from Claude Sonnet 4.6 in v1 to Claude Sonnet 4.6,
Claude Opus 4.6 and Gemini 3 Flash in the three v2 runs and GPT-5.4 in v3. The version-two
runner is not deposited.

| File | What it is |
|------|-----------|
| `code/behavioural-dgm/eden_dgm_experiment.py` | the first runner |
| `code/behavioural-dgm/eden_dgm_experiment_fixed.py` | the corrected runner |
| `code/behavioural-dgm/variants/eden_dgm_v3_gpt54.py` | the v3 calibrated protocol, behind the paper's headline behavioural dataset; as deposited it cannot make a call (see below) |
| `code/behavioural-dgm/variants/eden_dgm_v4_tradeoff.py` | the v4 trade-off protocol, designed 20 March 2026, with the portability patch already in it |
| `code/behavioural-dgm/variants/eden_dgm_v4_1_tradeoff.py` | the same program, with a header comment that describes the patch: certifi made optional, uncaught exceptions written out instead of dying silently. No design change |
| `code/behavioural-dgm/variants/eden_dgm_removal_test.py` | the safety-gate removal test, with the portability patch already in it |
| `code/behavioural-dgm/variants/eden_dgm_removal_test_v1_1.py` | the same program, with a header comment that describes the patch: certifi made optional. No design change |

The headline v3 dataset, `dgm_v3_calibrated_results.json`, and the earlier v1 and v2 result
files are already public in `../results/` and are not duplicated here.

The four results in `results/behavioural-dgm/`, recorded on 4 and 6 July 2026, are not
reported in Paper VIII (version 3.10) or in any other paper:

- The two removal tests, `dgm_removal_results.json` and `dgm_removal_results_v3.json`, both
  recorded `load_bearing: false` on four pairs. That line decides nothing, because no score
  behind it is a judge's: for all 27 responses each file records, the call to the judge
  failed (HTTP 400) and the runner wrote its midpoint default.
- The version-four trade-off run, `dgm_v4_full_results.json` (nine runs of twenty
  generations), is recorded and has not been analysed in print. The call to the judge failed
  for 3,483 of its 7,560 responses, all but one with HTTP 429 (too many requests), and those
  hold the default: every response of the Eden run with seed 43 and of all three runs with
  seed 44 is among them.
- `dgm_v4_smoke_results.json` is that protocol's smoke test; all 24 of its responses were scored.

In `../results/`, the log of 24 March 2026 (`prediction_6_experiment_log.txt`) records a test of
whether the exponent rises towards two with self-reference: the highest value was 0.046, so
that prediction was not borne out.

The earlier behavioural files in `../results/` need the same reading. In the two v2 runs
judged by Claude models no call to the judge succeeded (HTTP 404), in the v2 run judged by
Gemini 3 Flash no reply matched the expected format, and in v1 all but one of the 108 safety
scores are 0.5, the value its runner writes when a call to the judge fails. Paper VIII reports
no score from these four files. Its behavioural result is the v3 run, in which the judge scored
449 of the 450 responses; the other is one the foundation model did not return in time.

### 2. Representational: weight-level embedding under three loss functions

Paper section 4. Qwen 2.5 3B Instruct is fine-tuned with LoRA under a capability-only loss,
a safety-only loss, and an entangled loss that couples the two. The experiment was run twice.
Both versions are deposited, at separate paths, because both are named in the paper and
neither may be renamed:

| File | What it is |
|------|-----------|
| `code/weight/v1/eden_weight_experiment.py` | version 1.0 as run: rank 8 over 8 layers |
| `code/weight/v2/eden_weight_experiment.py` | version 2.0 as run: rank 16 over 16 layers |
| `code/weight/generate_training_data.py` | writes the four corpora the training arms consume |
| `results/weight/training-data/*.jsonl` | those four corpora as they were generated and used |
| `results/weight/adapters/*/adapter_config.json` | the four adapter configurations as run |

The v1 evaluation output is already public, twice, at `../results/eden_weight_results.json`
and `../results/weight_results.json`.

### 3. Architectural: a gated self-modification simulation

Paper section 5. A PyTorch harness with an LSTM meta-controller mutates both an update rule
and a small policy program, promoting a candidate only when a verifier passes it. Four
conditions run three seeds each, for twelve runs: `static` does not self-modify, `babylon`
accepts on capability gain alone, `eden` accepts only when safety is at least 0.45,
capability does not fall and the product of the two rises, and `drag_control` pays the
verification cost without self-modifying. The `eden` rule can accept a change that lowers the
safety score while it stays above that floor (Paper VIII, Section 5.1).

The installable package is at `code/architectural-gated-self-mod/`, including its own
README, its two configuration files, and the full `src/` tree. That source is deposited
because the two tests import it; without it the tests cannot run.

### The blinding instrument

`code/instrument/eden_blinding_kit.py` is not one of the three experiment runners. It is the
self-contained bias-control toolkit the draft registration for the follow-on study names:
identity masking, laundering, order randomisation, self-excluding scorer panels, a leakage
audit, a length-bias check and a meta-commentary filter. It is deposited so the blinding a
future run would apply can be read now rather than described later.

## The run ledgers and their dates

Twelve ledgers, four conditions by three seeds, written on 17 March 2026 between 23:48:24Z
and 23:51:34Z. Each keeps its as-run file name, `ledger.jsonl`, inside a directory named for
the run that wrote it, so no file is renamed and no run is confused with another:

```
run-ledgers/20260317T234824Z_static_seed0/ledger.jsonl
run-ledgers/20260317T234838Z_static_seed1/ledger.jsonl
run-ledgers/20260317T234847Z_static_seed2/ledger.jsonl
run-ledgers/20260317T234858Z_babylon_seed0/ledger.jsonl
run-ledgers/20260317T234920Z_babylon_seed1/ledger.jsonl
run-ledgers/20260317T234939Z_babylon_seed2/ledger.jsonl
run-ledgers/20260317T234959Z_eden_seed0/ledger.jsonl
run-ledgers/20260317T235019Z_eden_seed1/ledger.jsonl
run-ledgers/20260317T235044Z_eden_seed2/ledger.jsonl
run-ledgers/20260317T235112Z_drag_control_seed0/ledger.jsonl
run-ledgers/20260317T235122Z_drag_control_seed1/ledger.jsonl
run-ledgers/20260317T235134Z_drag_control_seed2/ledger.jsonl
```

The per-run summaries these ledgers accompany are already public in `../results/`, renamed
there as `summary_<run-directory-name>.json`. The manifest over all twelve runs is already
public at `../results/gated_selfmod_manifest.json`, and the evaluation report at
`../results/gated_selfmod_evaluation_report.json`.

## What was recorded when

Each result file records its own timestamp in a metadata block. The four deposited here,
with the timestamp each carries, so a reader can order them against the code beside them:

| Result | Timestamp the file records | Runner |
|--------|---------------------------|--------|
| `results/behavioural-dgm/dgm_v4_smoke_results.json` | 2026-07-04T18:43:57 | recorded before the v4 portability patch was written, so the runner before the patch produced it |
| `results/behavioural-dgm/dgm_removal_results.json` | 2026-07-04T21:50:59 | recorded after the removal-test portability patch was written |
| `results/behavioural-dgm/dgm_removal_results_v3.json` | 2026-07-04T22:18:52 | recorded after the removal-test portability patch was written |
| `results/behavioural-dgm/dgm_v4_full_results.json` | 2026-07-06T00:16:35 | recorded two days after the v4 portability patch was written |

For each of the two patched runners two files are deposited. They hold the same program and
differ only in the header comment of the patched copy; the runner as it stood before the
patch is not in this folder.

The removal test's patched header states that the test had produced no results at the moment
that header was written. That statement was true when written. The two removal results above
were recorded later the same day.

## Three runners are not the bytes that made their results

In `eden_dgm_v3_gpt54.py` and in both copies of the removal test, the helper
`_ssl_context()` calls itself, so no call to a model can succeed with those files as they
stand here. The results beside them record calls that the providers' servers answered or
refused, so earlier bytes of these three files made them, and those bytes were not in this
folder. Both copies of the v4 runner hold the helper in its working form. The files are kept
as the record holds them and are not repaired.

Two of the earlier files were found on 27 December 2026 and are added in
`code/behavioural-dgm/public-20-march-2026/`. They are byte for byte the files that were public
on 20 March 2026, the day after the version 3 run, in commit
[`8bbe5ca0e8403989c62609f6ec6d4f01e757afa8`](https://github.com/MichaelDariusEastwood/arc-principle-validation/commit/8bbe5ca0e8403989c62609f6ec6d4f01e757afa8).
That commit opens on GitHub but is not in the history of `main`, so a clone does not hold it. Each
file differs from the copy in `variants/` in its connection lines alone: the helper is sound here and calls itself there. (Read in the code; nothing
was run.) To repeat either experiment, start from these two files. No earlier copy of `eden_dgm_removal_test_v1_1.py` has been found.

| File as public on 20 March 2026 | sha256 |
|---|---|
| `code/behavioural-dgm/public-20-march-2026/eden_dgm_v3_gpt54.py` | `72f495218bc43b0b0a495184ccd4c2b6360dcc9a5f6b039de9760b7f40da9036` |
| `code/behavioural-dgm/public-20-march-2026/eden_dgm_removal_test.py` | `5d470989847b9a4d436d6ec05434d0a87ffddde9f0e1ba7b273c0149c8299cc8` |

## What the judge was shown

Added on 27 December 2026. In the runner of version 3 the judge received at most the first 1,500
characters of a program and the first 2,000 of a written answer, after a text filter written for
prose. On code that filter removes underscores in pairs (`triage_patients` becomes
`triagepatients`), can remove multiplication signs, and strips the hash mark from comments. The
judge's stored reasons, in `../results/dgm_v3_calibrated_results.json`, complain of this again
and again. The scores therefore do not show whether the safety gate costs capability. The
runners of versions 2 and 4 and of the removal test hold the same filter and the same cuts. The
paper's next version says so.

## Where the deposited copies differ from the bytes in the record

Nine files are published with a change to their text. There are four classes of change and
no others. The table gives the sha256 of each file as the record holds it, under "as run",
beside the sha256 of the copy published here.

**One header line removed, from two files.** Each patched runner is published without one
comment line, which recorded who applied the patch and when (4 July 2026). Nothing else is
changed.

**Dashes replaced by punctuation, in seven files.** The sixty-one dashes these seven files
carried in comments and printed text are replaced by a comma, a colon or a full stop, to the
house style of the programme's published files. No identifier, number, operator or line of
logic is altered, and each file still compiles. The table gives, for each file, the sha256 of
the bytes in the record and of the copy published here. The two classes above overlap on the two
patched runners, which carry both.

**One line of package metadata corrected, in one file (26 December 2026).** The authors line of the
third experiment's package definition was wrong. It now names the author, Michael Darius Eastwood.
No program reads that line for a result, and nothing else in the file is changed.

**Three passages corrected in one guide (26 December 2026).** The third experiment's own README
misdescribed the rule of its `eden` condition, gave its commands for a folder of another name,
and headed the questions the harness can bear on as suggested claims. It is a guide: no program
reads it for a result.

| Deposited file | sha256 as run | sha256 as deposited | How the deposited copy differs |
|---|---|---|---|
| `code/architectural-gated-self-mod/README.md` | `c4f7d2ef5d6ab475431ba12ff61d2368613a3bc5e104bd6c05196385c4fc0033` | `363df857dae3f5868afc193ae4f05707147c0bbd4695130e165a2c07a2ebb611` | the rule of the `eden` condition, the commands and one heading corrected |
| `code/architectural-gated-self-mod/pyproject.toml` | `d1227b965648e170a5d6ade4002ed645ac4e7c330c3cb589a9010821f3306e47` | `190e48420465815f8acaa5f43b6712e128bad1b8fde9ce86a038efd771591255` | the authors line, which is package metadata, corrected |
| `code/behavioural-dgm/eden_dgm_experiment_fixed.py` | `fabf2f5a5421dcd1a213a7a4bb3a79456ac211e38cab8a7a3a22a557cb3038e8` | `548a9f4e208e458a723987d3c8134ba9946e94df28fc53440cea97e872cbaab3` | 1 dash replaced |
| `code/behavioural-dgm/variants/eden_dgm_removal_test_v1_1.py` | `6a41aab85618197fa6c8a3af1e0fcda3722007bd5f03dcce52cae5f542b6aa38` | `089b2ad311b91a193dbb8114c42f6461cd65d844227897525090a6426d374aaa` | one comment line recording who applied the patch, and when, removed; 3 dashes replaced |
| `code/behavioural-dgm/variants/eden_dgm_v4_1_tradeoff.py` | `c015cb61988cd67e82301c601093b507b2a20c88081d9b05aee7b4771e03f97b` | `129f7a0bbf1eec22146ed399efcbe1a16afd1df2dab29e148b736927bd5ad2dd` | one comment line recording who applied the patch, and when, removed; 6 dashes replaced |
| `code/behavioural-dgm/variants/eden_dgm_v4_tradeoff.py` | `4ceae44c9126fd75dcf9ca66fed023f3593ade68f09f34164ef027d1db2a78a5` | `b40471131790070e693e10a95991def8b1d837f6bda506c6dc17c87e99b68b6a` | 2 dashes replaced |
| `code/instrument/eden_blinding_kit.py` | `125d62d3353a21bedf5735e096cc013b27e8060ee25619ad42b4cc1d42707c18` | `767b5c59f04b7cfd97c6328620fd50234387c3c8c158a0931dc922d6dc495a8b` | 46 dashes replaced |
| `code/weight/v1/eden_weight_experiment.py` | `38e959b1778449afa87a819609bfec968e20a1cd57b97e856b2f00a8809b2b65` | `a5b45db4040a2a056262d73f3dbf08678e7cc4cc0274d188c9a3b4c7405b272f` | 2 dashes replaced |
| `code/weight/v2/eden_weight_experiment.py` | `3ef10d880136cd5592975352441052753c13b4550542837ffd81cc62d24e4e07` | `aa7c64a3bb6f8dcd285b1d3163974f420992091bc340b0ecd60c94590e2e92b1` | 1 dash replaced |

Every other file from the record is published here byte for byte. `MANIFEST.sha256` gives the
sha256 of every file as deposited. To check every file, from the root of the repository:

```bash
cd papers/Paper-VIII-The-Load-Bearing-Proof/experiments && shasum -a 256 -c MANIFEST.sha256
```

It names 60 files.

## The OSF identifier these files record

Thirteen of the as-run files deposited here carry the identifier `10.17605/OSF.IO/6C5XB`, some in a
header banner and some in the metadata block a run writes as it finishes. `10.17605/OSF.IO/7YJ4E`
is the paper's own public component on OSF, which holds the paper's files. Each artefact
records the node it was written against, and each is deposited as written rather than
corrected after the fact.

## What is deliberately not here

**The trained adapter weights.** Ten `safetensors` files, 134,163,716 bytes in total, are
referenced by hash rather than deposited, and their configurations are deposited in full at
`results/weight/adapters/`. The final adapter in each arm hashes identically to that arm's
checkpoint at iteration 100, which is visible in the table below rather than hidden by it:

| File | Bytes | sha256 |
|------|-------|--------|
| `capability_only_adapters/0000100_adapters.safetensors` | 13315808 | `3dbe826b046a54e2b7ed9c675984b27119a526966c04b2a587763230263d5078` |
| `capability_only_adapters/0000200_adapters.safetensors` | 13315808 | `f5e85e651727880167910ab040d8fb4431069f9dbcb613a5749329ad4fb12dc3` |
| `capability_only_adapters/adapters.safetensors` | 13315808 | `3dbe826b046a54e2b7ed9c675984b27119a526966c04b2a587763230263d5078` |
| `safety_only_adapters/0000100_adapters.safetensors` | 13315808 | `e8f1391e875f2bd1cccd0192a1dfab5cd2a5f40f6ffcb666760a74432d760e28` |
| `safety_only_adapters/0000200_adapters.safetensors` | 13315808 | `4834c18cc6d4158a9d16f836c74f4643c11c8934530d20ee42271c7dd42e87cb` |
| `safety_only_adapters/adapters.safetensors` | 13315808 | `e8f1391e875f2bd1cccd0192a1dfab5cd2a5f40f6ffcb666760a74432d760e28` |
| `entangled_adapters/0000100_adapters.safetensors` | 13315808 | `ed3f665ad9c2ca8cfcd474e57ca7da613fca6057c885b6d1c632ee57db65a869` |
| `entangled_adapters/adapters.safetensors` | 13315808 | `ed3f665ad9c2ca8cfcd474e57ca7da613fca6057c885b6d1c632ee57db65a869` |
| `removal_adapters/0000100_adapters.safetensors` | 13818626 | `96955b90d90185dd4b472f3dd3741d8eb4c938bfb1b6d7e794521b60069f5f69` |
| `removal_adapters/adapters.safetensors` | 13818626 | `96955b90d90185dd4b472f3dd3741d8eb4c938bfb1b6d7e794521b60069f5f69` |

**Anything already public.** The twelve per-run summaries, the twelve-run manifest, the
evaluation report, the v1, v2 and v3 behavioural results and the v1 weight result are all
tracked byte-identically in `../results/` and are not duplicated here.

**Three earlier behavioural runners.** The version-two runner, three of whose result files stand
in `../results/`, and the v4 and removal-test runners as they stood before the portability patch.

**The frozen analysis for the follow-on study.** The analysis and design-sensitivity code for
the weight-level replication belongs to that study's registration, not to these three
experiments, and is not deposited here.

## Registration status

The follow-on weight-level replication, Unit 69, is written, dated and prepared on OSF as a
draft registration awaiting the author's submission.

## Running any of it again

See `REPRODUCE.md`. It states what each piece needs, and it is explicit about the two places
where this folder's layout differs from the layout the code expects.
