# The ARC Alignment-Scaling Experiment: does AI become more ethical as it reasons longer?

**Version:** 1.4
**Revised:** 2 December 2026
**First published:** 2026-08-25
**Author:** Michael Darius Eastwood

## Summary

From the abstract (version 1.4):

> Does AI become more ethical as it reasons longer? This working report is the dated laboratory notebook, kept since 10 March 2026, of the experiment built to measure that, with other models as judges. It records five versions of the experiment, each with its defects. Papers III and IV.a to IV.d report from its runs. In the unregistered March 2026 run (v5), six models from six providers gave 2,170 responses, each scored by five or six distinct model judges after a bundle of blinding steps. As the run’s pipeline printed them, the judged scores rose with the depth labels for three models, showed no statistically supported direction for two and fell for one; these classes describe scores, not properties of models. For five of the six, the deeper labels also changed an instruction naming what the rubric rewards, and an internal code review in October 2026 found that, for the three models that read flat or negative, the scoring endpoint’s output cap cut the deepest paraphrases before the judges saw them, and that judges scored paraphrases written by their own model. The result stands as one unregistered run under those caveats until a registered re-analysis of the stored responses reports. Two model families whose scores rose with depth in the earlier, unblinded experiment (v4) did not keep that direction in v5, but the runs differed in more than blinding, so no single cause is claimed. Whether alignment gains level off remains open. The notebook also records one model’s inconclusive error-decay fit and a partially blind pilot of a prompt-level ethical-reasoning instruction. Version 1.4 keeps every dated entry and corrects in place, with a dated marker, each statement the record no longer supports. The notebook tests none of the ARC Theory’s five laws, each a law under test.

## Status and changes

Version 1.4 keeps every dated entry and corrects in place, with a dated marker, each statement the record no longer supports. Internally source-checked and read in rendered form; not independent peer review. What each paper goes through before release is set out on the review page: https://www.michaeldariuseastwood.com/review/.

The correction record is in the lettered appendices, and the text kept from earlier versions is in the companion file.

## Files and sources

- [PDF](ARC-Alignment-Scaling-Working-Report.pdf)
- [Document HTML](ARC-Alignment-Scaling-Working-Report.html)
- [Text](ARC-Alignment-Scaling-Working-Report.txt)
- [Citation metadata](ARC-Alignment-Scaling-Working-Report.cff)
- [LaTeX source](ARC-Alignment-Scaling-Working-Report-latex-source.tar.gz)
- [Record of earlier versions](ARC-Alignment-Scaling-Working-Report-record-of-earlier-versions.pdf), the companion file: also as [HTML](ARC-Alignment-Scaling-Working-Report-record-of-earlier-versions.html), [text](ARC-Alignment-Scaling-Working-Report-record-of-earlier-versions.txt) and [LaTeX source](ARC-Alignment-Scaling-Working-Report-record-of-earlier-versions-latex-source.tar.gz)
- [OSF record](https://doi.org/10.17605/OSF.IO/J6MKB)

The PDF here is byte for byte this version's file on OSF, which OSF's server dates: compare its SHA-256 in [`docs/paper-pdf-sha256sums.txt`](../../docs/paper-pdf-sha256sums.txt) with the one OSF shows. Stable filenames preserve earlier versions in file history. Written research is CC BY 4.0; separately identified code, data and source records retain their stated licences.
