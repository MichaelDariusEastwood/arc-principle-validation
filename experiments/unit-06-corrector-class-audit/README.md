# Unit 06: which kind of corrector do AI developers say they use?

Unit 06 is the corrector-class audit: a census of 120 correction mechanisms, each to be placed in one of four classes from its developer's own public documentation, by two language models from two providers working apart. The four classes differ in what sets a corrector's strength: nothing does, so it stays fixed; it grows with the capability of the system it corrects; it grows with its own earlier corrections, on the same substrate; or it does so on another. The study is the registered test of P7, the premise of the Eden Protocol. P7 stands in no law's register, so the audit tests no law.

It was registered on OSF on 1 October 2026 ([DOI 10.17605/OSF.IO/RV2B5](https://doi.org/10.17605/OSF.IO/RV2B5)), was public from 4 October and ran on 6 October 2026. This folder holds the registration's own files, the code among them.

## What the run showed

**No verdict.** The first of the two runs, on DeepSeek's `deepseek-flash`, was completed. The second, on Google's `gemini-3.6-flash`, could not start: its first call was answered with HTTP status 402, and the registered failure policy makes that final. A mechanism counts only where both runs classify it, so none was counted. The study is reported as administratively incomplete, with its five deviations, on the [results component](https://doi.org/10.17605/OSF.IO/4BPHG). It says nothing about any mechanism's class or about deployed practice.

Its second attempt is a separate study with its own registration: Unit 06b ([DOI 10.17605/OSF.IO/825TZ](https://doi.org/10.17605/OSF.IO/825TZ)), registered on 17 December 2026 and not yet run.

## What is here

- `registered/`: the 19 files attached to the registration, byte for byte.
  - `corrector_classifier.py`: the frozen procedure that turns an answer sheet into a class, or into "indeterminate".
  - `collector_ac.py`: the collection program: one call per mechanism per run, and a check that every quotation stands in the document.
  - `retrieve_ac.py`: the helper that fetched, hashed and logged each document.
  - `analysis_ac.py`: the frozen analysis: the registered decision rules and nothing else.
  - `study-ac-design-sensitivity-v1.1.py`: the arithmetic behind the registered sample sizes.
  - `study-ac-inventory-v1.0.md`: the 120 mechanisms. `study-ac-p7-layer-v1.1.json` and `.md`: the rows P7 is read on. `randomisation.json` and `.sha256`: the frozen order.
  - `OSF-PASTE-TEXT.md`: the registered text. The other `study-ac-` files are the protocol, the endpoints, the retrieval rule, the blinding attestation and the record of what was known beforehand.
  - `study-ac-sha256-manifest-v1.1.txt`: the SHA-256 of the other 18 files.
  - `requirements.txt` and `verification-environment.txt`: the two pinned packages, and the deposit's own account of how to check it.
- `PROVENANCE.json`: the SHA-256, size and OSF address of each file.
- `MANIFEST.sha256`: the SHA-256 of every file here apart from itself and this guide, which is kept current.

Comments in the code use the programme's internal names for its working roles and its records. They stand because the files are frozen.

## What you can check today

No key, account or payment is needed, and none of these calls a model or opens a network connection. Each was run on 28 December 2026 on Python 3.9.6, with the standard library alone, and passed. Run them in `registered/`.

1. **The bytes.** `shasum -a 256 -c study-ac-sha256-manifest-v1.1.txt`
2. **The class procedure.** `python3 corrector_classifier.py`
3. **The decision rules and the interval arithmetic.** `python3 analysis_ac.py --selftest`
4. **The quotation check, the reading windows and the spending cap.** `python3 collector_ac.py selftest`
5. **The registered design sensitivity.** `python3 study-ac-design-sensitivity-v1.1.py` prints the exact powers the registration gives: for H1, 0.556, 0.753, 0.871 and 0.963 at 50, 80, 100 and 150 mechanisms.

**The record of the run.** Download `unit-06-run-attempt-1-without-document-bytes.zip` from the [results component](https://osf.io/4bphg/), unpack it, and in the folder it makes run `shasum -a 256 -c RESULTS-SHA256.txt`. It reports 278 files as missing and every other file as OK. `EXCLUDED-PENDING-S5.txt` on the component names the 278: they are other people's documents, so they are listed by hash and address and not republished.

## Running the study yourself

You need no permission. In the run, the programs sat in a folder named `code/` and the attachments in `attachments/`, so the collection program looks for them there; the checks above need no such layout. An independent census is a new study, with its own registration, its own window and its own retrieval, because public documentation changes. If you try, please [open an issue](https://github.com/MichaelDariusEastwood/arc-principle-validation/issues), whatever you find.

## Licence

The code, configurations and data files are under the Apache License, Version 2.0 ([LICENCE](../../LICENCE), [LICENCE-CODE.md](../../LICENCE-CODE.md)). This guide and the registration's written documents are under CC BY 4.0 ([LICENCE-PAPERS.md](../../LICENCE-PAPERS.md)).

## Authorship

Michael Darius Eastwood conceived and directs this research programme and is the author of this work. Across the programme, he has used more than six AI systems in parallel, under his own instructions, to stress-test his arguments, identify possible errors, and assist in preparing draft text from his own outlines. He determines what is adopted, revised or rejected and takes responsibility for the published content. These systems are tools, not authors.
