# The mathematics of Laws IV and V: when do installed values fade with training, and does building them in first change that?

**Version:** 1.6
**Revised:** 31 December 2026
**First published:** 2026-10-03
**Author:** Michael Darius Eastwood

## Summary

From the abstract (version 1.6):

> Does a property installed in an AI survive later capability training, and does correction built in first, or placed in each round of revision, do better than correction added later? If control is lost against our will, what a system still carries decides what it does. The ARC Theory states two laws on these questions, registered on 15 October 2026, each a law under test. Law IV, the ARC Persistence Law, predicts that more than half of an externally installed gain is lost once later capability training without embedded correction matches the installing budget, and that a gain installed with correction embedded in training keeps a fraction larger by at least a tenth. Law V, the ARC Embedding Law, holds that a corrector formed before the capability it corrects has the larger correction-leverage exponent, and that correction inside each round pulls away with depth from correction of the finished output. This report gives the two laws their mathematics. It states when a system that changes itself by an acceptance rule, or by planning, is certain to keep a property for a finite number of steps, and shows that neither result reaches training by gradient steps. In a small model of that training, a gain fades at rates set by the later loss’s curvature, and a gain installed together with the capability keeps at least as much as one added afterwards, when the later training is of the same kind. Small models of the ARC Embedding Law’s two limbs, on formation and on placement, show what their tests must measure. The report also says what a retained fraction needs before it can be read, and recovers Law III, the ARC Ceiling, as the root of a balance identity. It measures nothing, proves nothing about real systems, and states what would refute each law.

From The ARC Theory (version 7.16), on the status of Laws IV and V:

> Laws IV and V (the ARC Persistence Law and the ARC Embedding Law) were added on 24 September 2026 and registered as laws on 15 October 2026 in version 1.103, each a law under test; their mathematics is set out in their own report, at version 1.5 of 3 December 2026, as conditional theorems with proofs, identities and kill conditions.

https://doi.org/10.17605/OSF.IO/GW5MX

## Status and changes

Version 1.6 adds the second registered test of P21, which did not decide it, the registration of P15’s first test, not yet run, and two outside results; no theorem or kill condition changes (Appendix B). Internally source-checked and read in rendered form; not independent peer review. What each paper goes through before release is set out on the review page: https://www.michaeldariuseastwood.com/review/.

The correction record is in the lettered appendices, and the text kept from earlier versions is in the companion file.

## Files and sources

- [PDF](Laws-IV-V-Mathematics.pdf)
- [Document HTML](Laws-IV-V-Mathematics.html)
- [Text](Laws-IV-V-Mathematics.txt)
- [Citation metadata](Laws-IV-V-Mathematics.cff)
- [LaTeX source](Laws-IV-V-Mathematics-latex-source.tar.gz)
- [Record of earlier versions](Laws-IV-V-Mathematics-record-of-earlier-versions.pdf), the companion file: also as [HTML](Laws-IV-V-Mathematics-record-of-earlier-versions.html), [text](Laws-IV-V-Mathematics-record-of-earlier-versions.txt) and [LaTeX source](Laws-IV-V-Mathematics-record-of-earlier-versions-latex-source.tar.gz)
- [OSF record](https://doi.org/10.17605/OSF.IO/4B3VT)

The PDF here is byte for byte this version's file on OSF, which OSF's server dates: compare its SHA-256 in [`docs/paper-pdf-sha256sums.txt`](../../docs/paper-pdf-sha256sums.txt) with the one OSF shows. Stable filenames preserve earlier versions in file history. Written research is CC BY 4.0; separately identified code, data and source records retain their stated licences.
