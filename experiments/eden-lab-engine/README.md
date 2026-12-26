# Eden Lab engine

The Eden Lab engine is the program that runs this programme's registered studies from Unit 82 onwards. Unit 06, the corrector-class audit, ran before the engine was written, and Unit 83, the counted test of in-loop correction with depth, ran from its own bench. Each study plugs into the engine through its own study pack: its frozen code, its prompts, its run sheet, its providers and caps, and its registered verdict words. The engine runs a study's registered steps in their order, checks each step's pass rule, keeps the lab log, and seals and hashes the results.

Its own description (in `eden_lab.py`) states what it never does:
- it "never reads a key or a token";
- it "calls no network address but OSF's public API, by GET and with no personal identifier";
- it "runs the unit's code only as the bench's own step commands, after the registration, exactly as the run sheet gives them";
- it refuses to run inside an AI session.

## Release 1.1.2

The folder `1.1.2/` holds release 1.1.2, of 19 November 2026, byte for byte. Two registered studies ran on it:

- **Unit 82**, the counted test of whether correctors on a panel fail independently: P17, the premise beneath Law III, the ARC Ceiling, a law under test. Registration DOI [10.17605/OSF.IO/JUFG4](https://doi.org/10.17605/OSF.IO/JUFG4), 27 October 2026.
- **Unit 83b**, the counted test of in-loop correction with depth on three providers: P21, Law V, the ARC Embedding Law, a law under test. Registration DOI [10.17605/OSF.IO/4HK32](https://doi.org/10.17605/OSF.IO/4HK32), 7 November 2026.

Check the files against the release's own list:

```
cd 1.1.2
shasum -a 256 -c ENGINE-SHA256.txt
```

`eden_lab.py` has SHA-256 `b3978458a5724b65ad190af040335412ee25380e11e9b34496684406d4e6c2e4`, the hash Unit 82's lab controller checks before it runs.

## The files

- `1.1.2/eden_lab.py`: the engine.
- `1.1.2/eden_lab_companion.py`: the companion that guides a person through a unit's steps.
- `1.1.2/ENGINE-NOTES.md`: the release's notes, each repair with its finding.
- `1.1.2/REPAIR-LOG.md`: the log of repairs across releases.
- `1.1.2/ENGINE-SHA256.txt`: the SHA-256 of each file of the release.
- `1.1.2/Run-Unit-83b.command`: the release's own launcher for Unit 83b's first lab folder. It is kept because the release's list names it. It refuses Unit 83b's corrected folder, so it is not the way to run Unit 83b.

## Running a study yourself

The engine runs a study only with that study's pack and a lab folder built for it. The packs for Unit 82, the counted test of corrector-panel independence, and Unit 83b, the counted test of in-loop correction with depth on three providers, are not published yet. Their registrations said that the packs would be published with the results; the results came first, in December 2026, and the packs are late. They are owed by 18 February 2027, and will come earlier if they can. Each will be made from the study's public deposits on OSF, with a plain guide anyone can follow. Until then, this folder is the record of the engine those runs used, and the code each study ran on it is in [`unit-82-corrector-panel-independence/`](../unit-82-corrector-panel-independence/) and [`unit-83b-counted-p21-three-providers/`](../unit-83b-counted-p21-three-providers/).

Example paths in the code name folders on the author's own machine; give your own lab folder in their place. Comments and messages in the code use the programme's internal names for its working roles and its decision records.

## Licence

The Apache License, Version 2.0: see `LICENCE-CODE.md` and `LICENCE` at the root of this repository.

## Authorship

Michael Darius Eastwood conceived and directs this research programme and is the author of this work. Across the programme, he has used more than six AI systems in parallel, under his own instructions, to stress-test his arguments, identify possible errors, and assist in preparing draft text from his own outlines. He determines what is adopted, revised or rejected and takes responsibility for the published content. These systems are tools, not authors.
