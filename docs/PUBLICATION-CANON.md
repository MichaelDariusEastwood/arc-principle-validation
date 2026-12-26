# Released research documents

The released documents are carried in this repository's `papers/` directory. The release
published under each document's DOI is the record, and this copy follows it.
Each document keeps one folder and one filename per format. Its Git history records
each released version. Private working sources remain private.

The document HTML and PDF are a pair from the same export. The HTML contains the
paper or instrument, its figures, references and contents, without website navigation,
menus or other website controls. The text companion holds the full document text;
the citation file carries that document's version and date.

A document typeset in LaTeX also carries its LaTeX source package in the same folder, under the
name the export gives it, `<Folder>-latex-source.tar.gz`: the source files, bibliography and
figures of its PDF of record, with the working comments taken out. Each new version of the package
is committed onto the same file name, so the file's git history holds every version. The
release check selects a document whenever a file in its folder other than its README changes,
so a package goes in with or after that document's export release, never before it. Working
drafts and their notes remain private.

The website has its own presentation pages and receives the released PDF bytes.
OSF receives the document HTML and that same PDF, retaining the oldest file identity
and version history. A website page is never an OSF export merely because it is HTML.

`papers/publication-manifest.json` records versions, files, hashes and representations.
Rows awaiting document exports are explicitly marked and cannot pass a release check.
Existing public copies remain available while replacements are prepared. Importing a
release does not close any outstanding scientific, legal or source review.

Before a document release or deposit, run:

```
python3 scripts/check_document_release.py --slug <document-slug>
```

This verifies recorded bytes, formats, citation versions, the full-text floor and HTML
representation. It does not prove the science or replace visual PDF review. It imports
no study code and performs no experiment.

Then run `python3 scripts/check_paper_records.py`. It confirms that `papers/README.md`
states each document's manifest version and date, and that `docs/paper-pdf-sha256sums.txt`
lists every paper PDF with its current hash. A release updates both records in the same
pull request.

**Where the checks run.** The hosted workflows in `.github/workflows/` last completed on
10 October 2026. Their jobs have not started since, so a failed mark on a commit made after that
date is a job that did not start and not a check that failed. Until they start again, the same checks
are run by hand before each merge, from the root of a clone:

```
python3 -m pip install -r scripts/requirements-documents.txt
python3 -m unittest discover -s scripts -p 'test_document*.py'
python3 scripts/check_document_release.py
python3 scripts/check_document_release.py --changed-since origin/main
python3 scripts/check_paper_records.py
python3 .github/scripts/check_requirements.py
python3 scripts/check_documents.py
```

and, in `papers/Paper-X-Coupled-CoScaling-Correction/`, after `python3 -m pip install -r requirements.txt`:

```
python3 -m pytest -q code/test_theorems_independent.py
```

Published registrations remain frozen. A text correction requires a successor version
approved and registered by the author. Historical files and licence grants retain their
history. Releases are prepared, reviewed and merged under the checks this file names, and the
matching files are carried to the website.

## Document metadata before release

Before local checks, provide the document-only dependencies with `python3 -m pip install -r scripts/requirements-documents.txt` in the chosen environment.

After exporting a document, apply its recorded metadata with `python3 scripts/document_pdf_metadata.py --slug <document-slug> --apply`. Check the citation identity first; a metadata revision must not relabel an old document. This tool refuses changes to existing content objects and preserves the original render dates. Record the resulting PDF hash in `papers/publication-manifest.json`, then run `python3 scripts/check_document_release.py`. Its default checks all current document exports.
