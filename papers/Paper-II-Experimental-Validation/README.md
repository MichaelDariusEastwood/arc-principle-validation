# Cross-family replication and the retraction of a super-linear estimate

**Version:** 2.26
**Revised:** 31 December 2026
**First published:** 2026-01-22
**Author:** Michael Darius Eastwood

## Summary

From the abstract (version 2.26):

> How much more capable does AI become when it thinks longer? If capability compounded super-linearly with reasoning depth, a safeguard that did not grow with it would fall behind, so the answer bears on AI safety. Law I of the ARC Theory, the ARC Principle, a law under test, concerns capability; measured as error, $E(R)=E_0R^{-\alpha_{\mathrm{err}}}$, only through a metric bridge, it first predicted super-linear suppression for sequential reasoning and sub-linear for parallel sampling. We measured the error-decay exponent $\alpha_{\mathrm{err}}$ on competition-style mathematics in two phases. On DeepSeek’s reasoning model (12 problems, depth set by an output limit), the parallel exponent was near zero, and the sequential endpoint estimate, $2.24$, is retracted: it did not replicate across frontier models (18 harder problems, $n=54$ per depth per model). Two models were at or near ceiling, one stepped from 54 to 100 per cent and one stayed near 50; only Gemini 3 Flash scaled smoothly, with regression estimate $0.49$ (three points; a binomial fit with its two error-free levels gives $1.45$ $[0.5, 2.9]$) and endpoint estimate $0.59$, whose bootstrap 95 per cent interval $[-1.3, 2.9]$ contains zero and two. That is one model’s fit and inconclusive. More samples left the parallel exponent near zero in DeepSeek’s model and GPT-5.4, $0.31$ in Gemini 3 Flash and $0.22$ in Groq Qwen3, with none estimable for Grok 4.1 Fast at 100 per cent. Sequential exceeded parallel in both models where the two were read, but in each that order reverses if two runs of one shared setting are exchanged. The runs vary computation at inference on fixed weights, not the registered recursive depth, completed revision rounds. Alignment, measured in a companion arm, did not move with capability (one run, under a code-review caveat). We state what would refute the surviving claim and what a deciding measurement requires.

## Status and changes

Version 2.26 brings the paper up to the programme’s registered runs of December 2026, says which of its token counts are estimates, corrects how it states the order of the two exponents, its first study and its problem set, credits the nearest earlier law in rounds and moves the text kept from earlier versions to a companion file. Internally source-checked and read in rendered form; not independent peer review. What each paper goes through before release is set out on the review page: https://www.michaeldariuseastwood.com/review/.

The correction record is in the lettered appendices, and the text kept from earlier versions is in the companion file.

## Files and sources

- [PDF](Paper-II-Experimental-Validation.pdf)
- [Document HTML](Paper-II-Experimental-Validation.html)
- [Text](Paper-II-Experimental-Validation.txt)
- [Citation metadata](Paper-II-Experimental-Validation.cff)
- [LaTeX source](Paper-II-Experimental-Validation-latex-source.tar.gz)
- [Record of earlier versions](Paper-II-Experimental-Validation-record-of-earlier-versions.pdf), the companion file: also as [HTML](Paper-II-Experimental-Validation-record-of-earlier-versions.html), [text](Paper-II-Experimental-Validation-record-of-earlier-versions.txt) and [LaTeX source](Paper-II-Experimental-Validation-record-of-earlier-versions-latex-source.tar.gz)
- [OSF record](https://doi.org/10.17605/OSF.IO/8FJMA)

The PDF here is byte for byte this version's file on OSF, which OSF's server dates: compare its SHA-256 in [`docs/paper-pdf-sha256sums.txt`](../../docs/paper-pdf-sha256sums.txt) with the one OSF shows. Stable filenames preserve earlier versions in file history. Written research is CC BY 4.0; separately identified code, data and source records retain their stated licences.
