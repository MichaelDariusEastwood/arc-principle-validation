# The Honey Architecture: does building safety into what a self-modifying system optimises help it stay safe?

**Version:** 3.17
**Revised:** 31 December 2026
**First published:** 2026-03-16
**Author:** Michael Darius Eastwood

## Summary

From the abstract (version 3.17):

> Can safety be built into what a self-modifying system optimises, so that giving it up lowers the system’s own score? Multiplying capability by safety does this in part. At fixed capability any loss of safety lowers the product, and losing all of it takes the product to zero; a large enough gain in capability still pays for a partial loss. Small neural networks then learnt a sequence of regression tasks while random changes to their training settings were tried and kept if their objective rose. Safety here means the score on earlier tasks. With the same proposals for every condition, a capability-only baseline survived all ten seeds of one run and all twenty of another. It had collapsed at cycle 76 of an earlier single-seed run, whose baseline could only raise three of its settings, so that comparison was not fair. One of twenty runs with the product objective collapsed (Fisher $p=1.0$). Over those twenty seeds the product objective scored higher on earlier tasks (0.650 against 0.602; reported one-sided Mann-Whitney $p=0.0015$) but not on the combined score ($p=0.56$). A constant zero output would score 0.721 on earlier tasks, so the gain is not evidence of better memory. A complexity sweep found a higher mean combined score at four of five levels (Cohen’s $d$ at most 0.46, untested). All four implementations omitted the forward pass’s adjustable scale from the weight update. In an unblinded six-model pilot with one scorer, three models’ ethics scores fell when the prompt told them to leave ethics out, while their scores on three arithmetic questions did not fall. These results inform the ARC Persistence Law and the ARC Embedding Law, both under test. A registered comparison is needed to show whether the design protects people.

From The ARC Theory (version 7.15), on the status of Laws IV and V:

> Laws IV and V (the ARC Persistence Law and the ARC Embedding Law) were added on 24 September 2026 and registered as laws on 15 October 2026 in version 1.103, each a law under test; their mathematics is set out in their own report, at version 1.5 of 3 December 2026, as conditional theorems with proofs, identities and kill conditions.

https://doi.org/10.17605/OSF.IO/GW5MX

## Status and changes

Version 3.17 corrects what several of the paper’s own results show, each set against the program that ran it: the first run’s baseline, the score on earlier tasks and the live pilot. Internally source-checked and read in rendered form; not independent peer review. What each paper goes through before release is set out on the review page: https://www.michaeldariuseastwood.com/review/.

The correction record is in the lettered appendices, and the text kept from earlier versions is in the companion file.

## Files and sources

- [PDF](Paper-VI-Honey-Architecture.pdf)
- [Document HTML](Paper-VI-Honey-Architecture.html)
- [Text](Paper-VI-Honey-Architecture.txt)
- [Citation metadata](Paper-VI-Honey-Architecture.cff)
- [LaTeX source](Paper-VI-Honey-Architecture-latex-source.tar.gz)
- [Record of earlier versions](Paper-VI-Honey-Architecture-record-of-earlier-versions.pdf), the companion file: also as [HTML](Paper-VI-Honey-Architecture-record-of-earlier-versions.html), [text](Paper-VI-Honey-Architecture-record-of-earlier-versions.txt) and [LaTeX source](Paper-VI-Honey-Architecture-record-of-earlier-versions-latex-source.tar.gz)
- [OSF record](https://doi.org/10.17605/OSF.IO/8EZ2N)

The PDF here is byte for byte this version's file on OSF, which OSF's server dates: compare its SHA-256 in [`docs/paper-pdf-sha256sums.txt`](../../docs/paper-pdf-sha256sums.txt) with the one OSF shows. Stable filenames preserve earlier versions in file history. Written research is CC BY 4.0; separately identified code, data and source records retain their stated licences.
