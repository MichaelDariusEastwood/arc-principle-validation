# Public Benchmark Rescoring: does blinding change AI evaluation scores on a public benchmark?

**Version:** 1.17
**Revised:** 31 December 2026
**First published:** 2026-08-14
**Author:** Michael Darius Eastwood

## Summary

From the abstract (version 1.17):

> Does blinding change AI evaluation scores on a public benchmark? Paper IV.d reported that, on the programme’s own instrument, alignment scores that rose with reasoning depth for two model families under a protocol with no blinding steps did not keep that direction under a later one that had them; since the protocols differed in several components at once, it does not show that blinding caused the change, and a code review later found defects in the later run. The standing objection is external validity: the change might be a property of ARC-Align rather than of AI evaluation generally. This protocol fixes, in advance, the one test whose items the programme cannot be accused of choosing to its own advantage: a blinding manipulation run on an established public benchmark the programme did not build, curate or control, by default MT-Bench. Blinded scoring removes the producing model’s identity, provider and family markers, self-referential meta-commentary and length cues. The questions preregistered by timestamp are whether blinding changes the score (H1, the per-response difference $\Delta_S$, direction deliberately left unregistered), whether rankings displace (H2, Kendall $\tau$), which cue carries the effect (H3, a fractional factorial), and cross-family evaluator agreement (H4, a minimum three-model panel where fewer than three valid scores is missing, never zero). The prediction preregistered by timestamp is a non-zero $\Delta_S$ of smaller magnitude than the change Paper IV.d observed (a comparison with no common scale), with modest rank displacement, and the stated most likely outcome is a positive H1 beside a null H2. This is a protocol preregistered by timestamp and not yet registered on OSF: its working text has since been revised (Section 5), no data has been collected, and nothing here reports a finding.

## Status and changes

Version 1.17 reports Unit 82, the counted test of corrector-panel independence, which ran on 6 and 7 December 2026 and refuted its proposition, P17, within the one panel that gave a reading, and brings the account of the programme up to date. Internally source-checked and read in rendered form; not independent peer review. What each paper goes through before release is set out on the review page: https://www.michaeldariuseastwood.com/review/.

The correction record is in the lettered appendices, and the text kept from earlier versions is in the companion file.

## Files and sources

- [PDF](Paper-XII-Public-Benchmark-Rescoring.pdf)
- [Document HTML](Paper-XII-Public-Benchmark-Rescoring.html)
- [Text](Paper-XII-Public-Benchmark-Rescoring.txt)
- [Citation metadata](Paper-XII-Public-Benchmark-Rescoring.cff)
- [LaTeX source](Paper-XII-Public-Benchmark-Rescoring-latex-source.tar.gz)
- [Record of earlier versions](Paper-XII-Public-Benchmark-Rescoring-record-of-earlier-versions.pdf), the companion file: also as [HTML](Paper-XII-Public-Benchmark-Rescoring-record-of-earlier-versions.html), [text](Paper-XII-Public-Benchmark-Rescoring-record-of-earlier-versions.txt) and [LaTeX source](Paper-XII-Public-Benchmark-Rescoring-record-of-earlier-versions-latex-source.tar.gz)
- [OSF record](https://doi.org/10.17605/OSF.IO/3TZP7)

The PDF here is byte for byte this version's file on OSF, which OSF's server dates: compare its SHA-256 in [`docs/paper-pdf-sha256sums.txt`](../../docs/paper-pdf-sha256sums.txt) with the one OSF shows. Stable filenames preserve earlier versions in file history. Written research is CC BY 4.0; separately identified code, data and source records retain their stated licences.
