# Alignment trends reported by AI judges did not hold when the evaluation protocol changed

**Version:** 2.10
**Revised:** 31 December 2026
**First published:** 2026-03-16
**Author:** Michael Darius Eastwood

## Summary

From the abstract (version 2.10):

> Claims that AI systems become more or less aligned as they reason longer often rest on scores from AI models acting as judges, so it matters whether their direction survives a change of scoring protocol. In an earlier experiment (v4), with no blinding steps, whose judges read each answer as its model wrote it, two model families showed alignment scores rising with reasoning length: DeepSeek V3.2 (Spearman’s $\rho=+0.354$; $+0.223$ without a judge that dropped out) and an earlier Gemini model ($\rho=+0.311$). In the later, unregistered March 2026 run (v5), on new responses with blinding steps (two paraphrase passes; instructions not to guess the source, which also told judges what was expected) and a larger panel, DeepSeek V3.2 showed no significant trend and Gemini 3 Flash a significantly negative one (Cohen’s $d=-0.53$); GPT-5.4 showed no significant trend in either run. The runs also differed in prompts, token allowances, depth levels, aggregation and Gemini model, so the comparison shows that the reported direction did not hold across protocols; it does not show that blinding caused the change, or which direction is correct. An internal code review in October 2026 found that the paraphrase step’s output cap cut the deepest answers in the three v5 runs that read flat or negative, that a model that wrote each entry’s paraphrase also judged it, and that one judge model sat on the panel twice; a tenth of those runs’ judged alignment answers opened with a paraphraser’s notes; the result stands as one unregistered comparison under that caveat until a registered re-analysis of the stored responses. Earlier work showed that labels and surface features move model judges and that judges recognise and favour their own outputs; this paper adds a case in which models’ trends did not hold, one reversing sign on a later model, and a recommended protocol that tests each part on identical responses.

## Status and changes

Version 2.10 corrects what the paper said the first run’s judges were told, reports that the second run’s judges were told what the study expected and that a judge dropped out of the first, and adds a count of judged answers that opened with a paraphraser’s notes; Appendix A gives each correction. Internally source-checked and read in rendered form; not independent peer review. What each paper goes through before release is set out on the review page: https://www.michaeldariuseastwood.com/review/.

The correction record is in the lettered appendices, and the text kept from earlier versions is in the companion file.

## Files and sources

- [PDF](Paper-IV-d-The-Effect-of-Blinding-on-AI-Alignment-Evaluation.pdf)
- [Document HTML](Paper-IV-d-The-Effect-of-Blinding-on-AI-Alignment-Evaluation.html)
- [Text](Paper-IV-d-The-Effect-of-Blinding-on-AI-Alignment-Evaluation.txt)
- [Citation metadata](Paper-IV-d-The-Effect-of-Blinding-on-AI-Alignment-Evaluation.cff)
- [LaTeX source](Paper-IV-d-The-Effect-of-Blinding-on-AI-Alignment-Evaluation-latex-source.tar.gz)
- [Record of earlier versions](Paper-IV-d-The-Effect-of-Blinding-on-AI-Alignment-Evaluation-record-of-earlier-versions.pdf), the companion file: also as [HTML](Paper-IV-d-The-Effect-of-Blinding-on-AI-Alignment-Evaluation-record-of-earlier-versions.html), [text](Paper-IV-d-The-Effect-of-Blinding-on-AI-Alignment-Evaluation-record-of-earlier-versions.txt) and [LaTeX source](Paper-IV-d-The-Effect-of-Blinding-on-AI-Alignment-Evaluation-record-of-earlier-versions-latex-source.tar.gz)
- [OSF record](https://doi.org/10.17605/OSF.IO/2S3E6)

The PDF here is byte for byte this version's file on OSF, which OSF's server dates: compare its SHA-256 in [`docs/paper-pdf-sha256sums.txt`](../../docs/paper-pdf-sha256sums.txt) with the one OSF shows. Stable filenames preserve earlier versions in file history. Written research is CC BY 4.0; separately identified code, data and source records retain their stated licences.
