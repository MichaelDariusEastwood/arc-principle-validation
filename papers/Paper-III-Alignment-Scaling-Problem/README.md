# The alignment scaling problem: do external AI safety approaches keep pace with recursive capability?

**Version:** 1.25
**Revised:** 18 November 2026
**First published:** 2026-02-09
**Author:** Michael Darius Eastwood

## Summary

From the abstract (version 1.25):

> Can corrective capacity keep pace with AI capability as reasoning deepens? We define an alignment scaling exponent and derive the safety ratio $S\propto R^{\alpha_{\text{align}}-\alpha_{\text{cap}}}$. For positive power-law capacities, it tends to zero if correction’s exponent is smaller. The exponents must be measured; a method’s name or training stage does not determine them. A Bernoulli model gives $U=I g(R)$ and $\alpha=1/(1-\beta_L)$ under stated premises. Power-law, exponential and bounded forms are compared across domains; these comparisons do not establish a common mechanism. The ARC Bound, $\alpha\le2$, remains conditional on its registered premises, not a general safety guarantee. One unregistered six-model run records positive, flat and negative alignment-score contrasts; a later code review found defects in the flat and negative runs. These contrasts are not scaling exponents. A retracted early error-decay estimate is replaced by an inconclusive fit of about 0.49 from one model, which does not identify capability growth. Thirteen criteria specify how the framework could fail. The contribution is a conditional model and measurement programme, not proof that a named alignment method must fail or that embedded correction survives unrestricted self-modification.

## Status and changes

Version 1.25 writes the self-referential coupling as 𝛽 𝐿 , apart from the correction exponent 𝛽𝐶 of Law II, the ARC Co-Scaling Law, and corrects two regime names: an exponent above one gives increasing returns, and growth near 𝛽 𝐿 = 1 is near-exponential. Internally source-checked and read in rendered form; not independent peer review. What each paper goes through before release is set out on the review page: https://www.michaeldariuseastwood.com/review/.

The complete historical material and correction record remain in the lettered appendices.

## Files and sources

- [PDF](Paper-III-Alignment-Scaling-Problem.pdf)
- [Document HTML](Paper-III-Alignment-Scaling-Problem.html)
- [Text](Paper-III-Alignment-Scaling-Problem.txt)
- [Citation metadata](Paper-III-Alignment-Scaling-Problem.cff)
- [LaTeX source](Paper-III-Alignment-Scaling-Problem-latex-source.tar.gz)
- [OSF record](https://doi.org/10.17605/OSF.IO/HQCGF)

The PDF here is byte for byte this version's file on OSF, which OSF's server dates: compare its SHA-256 in [`docs/paper-pdf-sha256sums.txt`](../../docs/paper-pdf-sha256sums.txt) with the one OSF shows. Stable filenames preserve earlier versions in file history. Written research is CC BY 4.0; separately identified code, data and source records retain their stated licences.
