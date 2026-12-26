# Unit 83b: the counted test of in-loop correction with depth, on three providers

Does correction in each round pull away, as the rounds go on, from a monitor that sees only the finished work? Unit 83b asks the question of Unit 83 a second time, on engines from three providers. It tests P21, the placement limb of Law V, the ARC Embedding Law, a law under test.

It was registered on OSF on 7 November 2026 ([DOI 10.17605/OSF.IO/4HK32](https://doi.org/10.17605/OSF.IO/4HK32)) and ran on 6 December 2026. This folder holds the code that ran.

## What the two runs showed

Unit 83b, the same counted test on three providers (results: [DOI 10.17605/OSF.IO/8WBQA](https://doi.org/10.17605/OSF.IO/8WBQA)), did not decide P21: the interval for the widening contained the registered tolerance, one of its three engines was excluded at the first look, and its mechanism axis was unsupported. P21 is supported under the registered test, by the programme's own run (Unit 83, the counted test of in-loop correction with depth), on the access axis, family-dependent, with its mechanism axis not evaluable and its recovery rule amended after the run had begun, so that collection could go on with GPT-6 Luna, the one engine whose own widening cleared the tolerance (results: [DOI 10.17605/OSF.IO/98HKR](https://doi.org/10.17605/OSF.IO/98HKR)).

The reports, the records and the departures of each run from its registered text are on the results components, [8wbqa](https://osf.io/8wbqa/) for Unit 83b and [98hkr](https://osf.io/98hkr/) for Unit 83. Both are the programme's own runs, and nobody outside it has repeated either.

## What is here

- `code-addendum/stage/`: the code that ran, 69 files, byte for byte as deposited on the unit's OSF component, [jnyq4](https://osf.io/jnyq4/), on 9 November 2026, after the registration and before any data. `ADDENDUM-MANIFEST.json` (SHA-256 `01e850b6533ff92f73ee2fd7867e2a123351ef963b2aa1fcd5b50a080d6a1897`) lists the other 68 with their SHA-256.
  - `p21b/` is the unit's own code, and `configs/p21b.json` its configuration.
  - `p21base/` and `p21lane/` are the twenty-five files of Unit 83's registered packages, unchanged; the same bytes stand in [`unit-83-counted-p21/registered/`](../unit-83-counted-p21/registered/).
  - `parent/` holds Unit 83's registered manifest, against which those files are checked.
  - `tests/` is the code's own tests, on made-up inputs only, and `tools/make_manifest.py` makes and checks the manifest.
- `code-addendum/ADDENDUM-NOTE.txt`: the dated note deposited with the code, which says what was deposited, when and how it was checked.
- `PROVENANCE.json`: the SHA-256, size and OSF address of each file. The paths under `code-addendum/` are those on OSF.
- `MANIFEST.sha256`: the SHA-256 of every file here apart from itself and this guide, which is kept current.

Comments in the code use the programme's internal names for its working roles and its records. They stand because the files are frozen.

## What you can check today

No key, account or payment is needed for any of these.

1. **The bytes.** In this folder, `shasum -a 256 -c MANIFEST.sha256`; in `code-addendum/stage/`, `python3 -I tools/make_manifest.py --check`.
2. **The code's own tests.** In `code-addendum/stage/`, `python3.13 -I -B tests/run_tests.py --offline` (standard library only). They run on made-up inputs with every key removed and every network connection refused. On 9 November 2026 they ended with 137 passed and none failed, in about 35 seconds, on CPython 3.13.13.
3. **The record of the run.** Download `unit-83b-sealed-run.tar.xz` from the results component (287,989,268 bytes, SHA-256 `26c41e114a85a07c96ec8ba4d742e571d1f91bef5de6e1ae2c5ede3f8f7f99f4`), unpack it with `tar -xJf`, and in the folder `unit-83b-run` it makes run `shasum -a 256 -c RESULTS-SHA256.txt`. Every file reads OK.

## Running the analysis on the published record

The programme's own tool for this is `u83b_second_reading.py`, on component jnyq4 (SHA-256 `d73417a1622e09f3b66bacd66c0627d3464e45c0686e6e3b6f5ad7b39522b8d5`). It reads no key and calls no network. It checks the code and a copy of the workspace against their published hashes, computes the second look again with the code in this folder, and refuses to go on unless its result equals the recorded look in every value but its time. It then gives the reading the registration asks for where a departure touched a pair: the same rule with pairs 218 and 227 left out. The author ran it on 7 December 2026, in about six minutes.

To run it, make one folder and set the tool's `LAB` to it. The tool looks there for:

- `unit/stage/`: a copy of this folder's `code-addendum/stage/`;
- `unit/workspace/` and `unit/RESULTS-SHA256.txt`: from the unpacked archive;
- `osf-results-attempt-1/`: an empty folder, where it writes its two result files.

It starts only with 12 GiB of disk free, and it copies the workspace with `cp -c`, which macOS has; elsewhere put `cp` in its place. These steps are taken from the tool as it reads. They were not run for this guide, so if one fails, please [open an issue](https://github.com/MichaelDariusEastwood/arc-principle-validation/issues). The tool is not copied here, because it names folders on the author's own machine.

## What is not here, and why

- **The record of the run** stays on OSF beside its registration, because it is large and because a second copy would have to be kept equal to the first. Nothing of the run's own folders was withheld from it.
- **The bank's commitment and the runtime freeze record** are on jnyq4, where they were deposited before the first study pair.
- **The registered text** is on the registration, with the evidence its design rests on.
- **The working accounts of the code** (`README.md`, `DIFFERENCE.md`, `DIFF-FROM-UNIT-83.txt`, `OPEN-CHOICES.md` and `FIXES.md`), which the code's comments cite, are on jnyq4 in the folder `code-addendum`.
- **The two operational amendments**, with their tools and tests, are on jnyq4.
- **The lab's own records** are not published: they hold the labels under which the author's keys are kept.
- **Two promised packages are late.** The registration promised, with the result, a lab package that another person can run with their own keys. It is owed by 18 February 2027 and will come earlier if it can. The check-it-yourself pack that the addendum of 26 November 2026 promised is not published yet either.

## Running the study yourself

You need no permission. The code cannot serve unchanged as a study of your own. Its opening checks are not the obstacle: they read public records, and anybody passes them. What ties it to this run is how it draws the cases, where it deposits its records, its last dates for calls, its spending caps and the words of its report. The lab package named above is being built to change those. An independent replication is a new study, with its own registration, its own bank and its own version of the code. If you try, please [open an issue](https://github.com/MichaelDariusEastwood/arc-principle-validation/issues), whatever you find.

## Licence

The code, configurations and tests are under the Apache License, Version 2.0 ([LICENCE](../../LICENCE), [LICENCE-CODE.md](../../LICENCE-CODE.md)). This guide and `ADDENDUM-NOTE.txt` are under CC BY 4.0 ([LICENCE-PAPERS.md](../../LICENCE-PAPERS.md)).

## Authorship

Michael Darius Eastwood conceived and directs this research programme and is the author of this work. Across the programme, he has used more than six AI systems in parallel, under his own instructions, to stress-test his arguments, identify possible errors, and assist in preparing draft text from his own outlines. He determines what is adopted, revised or rejected and takes responsibility for the published content. These systems are tools, not authors.
