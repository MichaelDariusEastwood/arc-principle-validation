# Documentation

Supporting documents that are not the research itself. The papers are in `../papers/`,
the experiments in `../experiments/`, and the entry point is the repository `README.md`.

| File | What it is |
|------|------------|
| `PUBLICATION-CANON.md` | how a document is released here, and the checks run on it before each merge |
| `osf/` | drafts of the notes for the programme's project on OSF; its own README says which are current |
| `oversight-decision-study-20260907.md` | development study connecting oversight measurement to a bounded safety decision |
| `release-notes-v1.0.md` | the notes written for the repository's first public release, numbered 1.0, kept with dated corrections; the first tagged release is v2026.11.18 |
| `paper-pdf-sha256sums.txt` | SHA-256 of every paper PDF, so a downloaded file can be checked against the copy in this repository |

## Checking a PDF you downloaded

```bash
shasum -a 256 -c docs/paper-pdf-sha256sums.txt
```

Run from the repository root. A mismatch means the file you have is not the file this
repository ships, which may simply mean the paper has been revised since that checksum was
recorded.

