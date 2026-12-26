# Unit 82: do reviewers drawn from one engine miss the same faults together?

Unit 82 is the counted test of corrector-panel independence. Three reviewers, each the same language model under a different written review procedure, read the same register entries, some of them with a fault planted on purpose. The question is whether they miss the same faults together more often than independent reviewers would. It tests P17, the independence premise beneath the value two, on the relative rung, of Law III, the ARC Ceiling, a law under test.

It was registered on OSF on 27 October 2026 ([DOI 10.17605/OSF.IO/JUFG4](https://doi.org/10.17605/OSF.IO/JUFG4)) and ran on 6 and 7 December 2026. This folder holds the code that ran.

## What the run showed

P17 is refuted under the registered test, by the programme's own run (Unit 82, a counted test of corrector-panel independence), within the panel of GPT-6 Luna under three review procedures, the one panel of two that gave a reading (results: [DOI 10.17605/OSF.IO/RTYXS](https://doi.org/10.17605/OSF.IO/RTYXS)). Its reviewers missed the same planted faults together more often than independence predicts, and nearly all of their misses (154 of 157) fell in one of the eight classes of planted fault; with the faults clustered by class, each pair's interval still lies wholly above the registered margin. The excess is not attributed to shared substrate: whether it belongs to the shared engine was not decided, and faults that are harder for every reviewer can produce it too. The equality at one half on which the value two, on the relative rung, depends is not licensed for this panel on this fault set; P6 is not refuted, the ceiling is not placed below two, and no P17 verdict refutes Law III, the ARC Ceiling, which remains a law under test.

One published record bears on that last point. Before the run, the model used to choose the level of difficulty, which came from a third company and sat on neither panel, let a planted fault of that same class pass in 13 of 30 readings (ten faults, each read under the three review procedures), and in 1 of 480 readings across the other sixteen classes tried (`calibration.json`, uploaded to [cd42b](https://osf.io/cd42b/) on 6 December 2026 before any panel was called).

The report, the analysis record, the departures from the registered text and the archive of the run are on the [results component](https://osf.io/rtyxs/). This is the programme's own run, and nobody outside it has repeated it.

## What is here

- `part-a/stage/`: the code that ran, 64 files, byte for byte as deposited on the unit's OSF component, [cd42b](https://osf.io/cd42b/), on 9 November 2026, after the registration and before any data. `PART-A-MANIFEST.json` (SHA-256 `899667a509c493d5cae6b67a25d4e0f656ee6cf86fa630ada32398dd2c855924`) lists the other 63 with their SHA-256. The run's first step found its copy equal to that list, file by file.
  - `u82/` is the unit's own code.
  - `p21base/` and `p21lane/` are twelve files of Unit 83, the counted test of in-loop correction with depth, unchanged; the same bytes stand in [`unit-83-counted-p21/registered/`](../unit-83-counted-p21/registered/).
  - `unit06/` is two files of Unit 06, the corrector-class audit, unchanged.
  - `tests/` is the code's own tests, on made-up inputs only.
- `part-a/ADDENDUM-A.md`: the account of the code deposited with it: each registered rule and where the code holds it, the readings the text left open, and one declared departure.
- `PROVENANCE.json`: the SHA-256, size and OSF address of each file. The paths under `part-a/` are those on OSF.
- `MANIFEST.sha256`: the SHA-256 of every file here apart from itself and this guide, which is kept current.

Comments in the code use the programme's internal names for its working roles and its records. They stand because the files are frozen.

## What you can check today

No key, account or payment is needed for any of these.

1. **The bytes.** In this folder, `shasum -a 256 -c MANIFEST.sha256`.
2. **The code's own tests.** In `part-a/stage/`, `python3 tests/run_tests.py` (Python 3.9 or later, standard library only). They run on made-up inputs with the network refused. On 1 November 2026 they ended with 180 tests run and no failure, in about 66 seconds.
3. **The record of the run.** Download `unit-82-sealed-run.tar.xz` from the results component (140,870,632 bytes, SHA-256 `79b2ab871ef0e0c2fb300323d0cc05a6eb606866949567e73f3ed8db1d3256db`), unpack it with `tar -xJf`, and in the folder `unit-82-run` it makes run `shasum -a 256 -c RESULTS-SHA256.txt`. It reports four files as missing and every other file as OK; `EXCLUDED.txt` on the component names the four and says why each is withheld.

## Running the analysis on the published record

These steps are taken from the code as it reads. They were not run for this guide, so if one fails, please [open an issue](https://github.com/MichaelDariusEastwood/arc-principle-validation/issues).

1. Unpack the archive as above and work on a copy, never on the record itself: `cp -R unit-82-run/workspace /path/to/my-workspace`.
2. The program runs its analysis once and refuses where a record of it exists, so move the recorded one out of the copy: `mv /path/to/my-workspace/analysis /path/to/recorded-analysis`.
3. In `part-a/stage/`, `python3 -m u82.cli analyse --workspace /path/to/my-workspace`.

The command reads no key and calls no provider. It first checks the code against its manifest and the workspace for the run's registration record. It then writes `analysis/ANALYSIS-RECORD.json` and `analysis/REPORT.txt` in your copy, to be compared with `ANALYSIS-RECORD.json` and `REPORT.txt` on the results component. The verdict's words carry the date of the day the analysis runs, so your two files will differ from the recorded ones there, and in their SHA-256 for that reason. The figures should not differ.

## What is not here, and why

- **The record of the run** stays on OSF beside its registration, because it is large and because a second copy would have to be kept equal to the first.
- **The bank of items.** Its commitment and its public item files were deposited on cd42b on 23 November 2026, before any call. The items with their answers were published in the archive of the run, after the result.
- **The registered text and the attached design** are on the registration and the results component.
- **The dated addenda and the two operational amendments** are on cd42b.
- **The lab's own records** are not published: they hold the labels under which the author's keys are kept, and paths on his machine.
- **Two promised packages are late.** The registration promised, with the result, a lab package that another person can run with their own keys and a bank of their own. It is owed by 18 February 2027 and will come earlier if it can. The check-it-yourself pack that the addendum of 26 November 2026 promised with the results is not published yet either.

## Running the study yourself

You need no permission. The code cannot serve unchanged as a study of your own. Its opening checks are not the obstacle: they read public records, and anybody passes them. What ties it to this run is how it draws the cases, where it deposits its records, its last dates for calls, its spending caps and the words of its report. The lab package named above is being built to change those. An independent replication is a new study, with its own registration, its own bank and its own version of the code. If you try, please [open an issue](https://github.com/MichaelDariusEastwood/arc-principle-validation/issues), whatever you find.

## Licence

The code, configurations and tests are under the Apache License, Version 2.0 ([LICENCE](../../LICENCE), [LICENCE-CODE.md](../../LICENCE-CODE.md)). This guide and `ADDENDUM-A.md` are under CC BY 4.0 ([LICENCE-PAPERS.md](../../LICENCE-PAPERS.md)).

## Authorship

Michael Darius Eastwood conceived and directs this research programme and is the author of this work. Across the programme, he has used more than six AI systems in parallel, under his own instructions, to stress-test his arguments, identify possible errors, and assist in preparing draft text from his own outlines. He determines what is adopted, revised or rejected and takes responsibility for the published content. These systems are tools, not authors.
