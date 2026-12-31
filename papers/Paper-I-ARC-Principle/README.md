# The ARC Equation: does intelligence compound when each step builds on the last, or merely accumulate?

**Version:** 1.24
**Revised:** 31 December 2026
**First published:** 2026-01-17
**Author:** Michael Darius Eastwood

## Summary

From the abstract (version 1.24):

> Does intelligence compound when each step builds on the last, or merely accumulate? Under the ARC Theory the answer is a question of safety: the rate at which capability grows with each revision, set against the rate at which correction improves, decides whether a self-improving system stays correctable. This paper formalises Law I of the ARC Theory, the ARC Principle (Artificial Recursive Creation): usable capability $U=I R^{\alpha}$, with its exponent measured rather than assumed. Its stronger hypothesis is that sequential recursion scales super-linearly and faster than parallel sampling. Published reasoning-model data give error-decay slopes of about 0.1 to 0.3 for parallel sampling and 1.34 from two sequential points (1.22 to 1.49 under the rounding of the published token averages alone). These measure how error falls with samples or average tokens at inference, not how capability grows with recursive depth (counted in completed revision rounds); the series also differ in model and benchmark, and the sequential points are two model versions. Reading any of them as the law’s exponent needs a capability metric and a depth instrument that this paper does not yet supply. The later five-model study, Paper II, has one interpretable sequential fit, on Gemini 3 Flash: error-decay regression 0.49 (three points; 1.45 with all five levels kept) and endpoint estimate 0.59 (bootstrap 95 per cent interval $-1.3$ to $2.9$). That one-model result is inconclusive. The paper states the ARC Bound, the conjectured value two, on the relative rung, of the stability ceiling of Law III, the ARC Ceiling, for correctors of the system’s own class, with its conditions and falsification criteria, each decided by a three-outcome rule fixed in advance: supported, refuted or insufficient precision. Super-linear capability growth remains unresolved; Law I, the ARC Principle, remains a law under test.

## Status and changes

Version 1.24 reports Unit 82, which ran on 6 and 7 December 2026 and refuted P17, one ground for a ceiling at exactly two, within the one panel that gave a reading; it brings the paper’s account of the programme up to date. Internally source-checked and read in rendered form; not independent peer review. What each paper goes through before release is set out on the review page: https://www.michaeldariuseastwood.com/review/.

The correction record is in the lettered appendices, and the text kept from earlier versions is in the companion file.

## Files and sources

- [PDF](Paper-I-ARC-Principle.pdf)
- [Document HTML](Paper-I-ARC-Principle.html)
- [Text](Paper-I-ARC-Principle.txt)
- [Citation metadata](Paper-I-ARC-Principle.cff)
- [LaTeX source](Paper-I-ARC-Principle-latex-source.tar.gz)
- [Record of earlier versions](Paper-I-ARC-Principle-record-of-earlier-versions.pdf), the companion file: also as [HTML](Paper-I-ARC-Principle-record-of-earlier-versions.html), [text](Paper-I-ARC-Principle-record-of-earlier-versions.txt) and [LaTeX source](Paper-I-ARC-Principle-record-of-earlier-versions-latex-source.tar.gz)
- [OSF record](https://doi.org/10.17605/OSF.IO/B6N27)

The PDF here is byte for byte this version's file on OSF, which OSF's server dates: compare its SHA-256 in [`docs/paper-pdf-sha256sums.txt`](../../docs/paper-pdf-sha256sums.txt) with the one OSF shows. Stable filenames preserve earlier versions in file history. Written research is CC BY 4.0; separately identified code, data and source records retain their stated licences.
