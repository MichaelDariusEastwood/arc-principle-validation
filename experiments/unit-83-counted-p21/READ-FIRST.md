# Read this first: Unit 83's public code

*Added 23 December 2026, corrected 24 and 26 December 2026. This note is not part of the package beside it.*

Unit 83 is the programme's counted test of in-loop correction with depth (registration: [DOI 10.17605/OSF.IO/MN73W](https://doi.org/10.17605/OSF.IO/MN73W); results: [DOI 10.17605/OSF.IO/98HKR](https://doi.org/10.17605/OSF.IO/98HKR)). The package's files, apart from the two in `publication-guide/`, are hashed in `MANIFEST.sha256` and keep the words they were published with on 1 November 2026; since 26 December 2026 `README.md` and `REPRODUCTION.md` open with a dated note. Some of those words are out of date, and one promise is late. `publication-guide/` holds the guide to the results as it stands on OSF (version 4, 24 December 2026); it gives a check of the registration as the reason the code cannot be run unchanged, and the reasons are those given below.

## You do not need permission

`README.md`, `REPRODUCTION.md` and `PROVENANCE.json` say that the code is all rights reserved, and the first two that a live run needs the author's permission. That was so when they were written. Since 22 November 2026 the code, configurations, tests and data in this folder are under the Apache License, Version 2.0. You may use, copy, change, run and share them, and no further permission is needed. [LICENCE-CODE.md](../../LICENCE-CODE.md) gives the terms.

## What you can do today

- Read and check the registered code and its tests, as `README.md` describes under "What can be checked now".
- Read the record of the run on OSF: the report, the counts, the diagnostics, the deviations and the archive of the run (results DOI above).
- Read how the result was recomputed. On 15 November 2026 the programme wrote a second program from the registered text, the unit's frozen design and its configuration, froze it before opening the published figures, and rebuilt all 175,958 prompts as sent; it returned the report's widening, 0.0099552 a round (printed +0.0100). `TEXT-GAPS-2026-11-15.md`, on the results component, lists the 24 places where those words left a choice, and deviation 6 of `DEVIATION-ADDENDUM-2026-12-23.md` gives the widening with one reply read as the registered words stand, 0.0099497.

## What you cannot do yet

You cannot run this code unchanged as a study of your own. Its opening checks are not the obstacle: they read public records, and anybody passes them. What ties it to the author's run is how it draws the cases, where it deposits its records, its last date for calls (31 December 2026), its spending caps and the words of its report. An independent replication is a new study: its own registration, its own question bank and its own version of the code.

One fault to mend if you build on it. The code draws questions at three levels of difficulty and lets a calibration choose one. A question's identifier does not say its level (`p21lane/generate.py`, `draw_case`), and the scorer loads the sealed answers of all three levels into one table (`p21lane/score.py`, `run`), so the third level's answers replace the others'. The author's run used the third level, and Unit 83b draws that level alone, so neither result is touched. A run whose calibration chose the first or second level would be scored against the wrong answers: load the chosen level's answers alone.

The registration said that the result would be published with "a lab package another person can run for the same money with two keys, which draws its own bank from the registered generator and a public value the runner fixes before the first call". That package was not published with the result. It is being built, is owed by 18 February 2027, and will come earlier if it can. It will be deposited on OSF and named in this note.

## What the result says

On Unit 83's run, P21 is supported under the registered test, by the programme's own run, on the access axis, family-dependent, with its mechanism axis not evaluable and its recovery rule amended after the run had begun, so that collection could go on with GPT-6 Luna, the one engine whose own widening cleared the tolerance. The programme's own assessment of that amendment is `ASSESSMENT-OF-RECOVERY-AMENDMENT-RA01.md` on OSF. Unit 83b, the same counted test on three providers (results: [DOI 10.17605/OSF.IO/8WBQA](https://doi.org/10.17605/OSF.IO/8WBQA)), did not decide P21: the interval for the widening contained the registered tolerance, one of its three engines was excluded at the first look, and its mechanism axis was unsupported. Both were the programme's own runs. Independent confirmation needs someone else, and if you try, please [open an issue](https://github.com/MichaelDariusEastwood/arc-principle-validation/issues), whatever you find.
