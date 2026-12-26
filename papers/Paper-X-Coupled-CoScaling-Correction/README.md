# Correction That Out-Scales Drift: when does correction keep pace with a system that improves itself?

**Version:** 1.19
**Revised:** 23 December 2026
**First published:** 2026-07-04
**Author:** Michael Darius Eastwood

## Summary

From the abstract (version 1.19):

> Can correction keep pace with a system that improves itself? I analyse a minimal model in which misalignment $D$ arrives in proportion to capability $C$ gained and is removed in proportion to its size, so the fraction $d=D/C$ behaves as a feedback loop whose gain is correction strength $A$ over the specific growth rate $r$; the proofs are elementary. With positive gain drift $\gamma_1>0$, $d$ tends to zero when $A/r$ grows without bound and, for $A=A_0C^{\beta_C}$ and $r=bC^{k}$, if and only if $\beta_C>k$; along the trajectory $d\sim(\gamma_1 b/A_0)C^{-(\beta_C-k)}$. At $\beta_C=k$ it settles at $\gamma_1 b/(A_0+b)$, so the coefficients decide whether a tolerance is met, and at $\gamma_1$ when $\beta_C<k$. Absolute misalignment $D=Cd$ is bounded only when $\beta_C\ge k+1$. The verdict is set by $\beta_C-k$, not by the growth prefactor $b$, and without compounding it holds through a finite-time blow-up of capability. Under the power laws, after its transient, $d$ depends on capability only through $A/r$, so a change in the level of correction shifts every tolerance crossing equally, a change of $\beta_C-k$ unequally. Unless correction and the growth rate both decay with capability, unbounded $d$ needs self-amplifying misalignment, $\gamma_3\ge1$, with a constant-coefficient threshold $(\gamma_3-1)r/A<1$ of the epidemic and branching kind; its mapping onto the quantum error-correction threshold is a hypothesis. Extensions cover vector drift, Ornstein-Uhlenbeck noise and a saturating corrector, under which, with accelerating growth, the fraction vanishes only if capacity scales with $\beta_{\mathrm{cap}}>k$. The theorems concern a modelled index, not a guarantee of AI safety. The open test is to predict, from separately measured terms, where $d$ crosses stated tolerances on held-out systems, before and after one corrective mechanism is changed; an estimator and a blind protocol are given.

## Status and changes

Version 1.19 adds the misalignment magnitude weighted by capability, with how this paper’s criteria meet the two rungs of Law III, the ARC Ceiling, under each reading of its exponent; states Corollary 1 for every margin; adds the weakest-link rule for several uncoupled risks and the magnitude’s bound under level drift; writes the correction exponent 𝛽𝐶 ; and moves the text kept from earlier versions to a companion file. Internally source-checked and read in rendered form; not independent peer review. What each paper goes through before release is set out on the review page: https://www.michaeldariuseastwood.com/review/.

The correction record is in the lettered appendices, and the text kept from earlier versions is in the companion file.

## Check it yourself

From this folder, `python3 -m pip install -r requirements.txt`, then `make verify` (ten checks of the numerical harness against the paper's closed forms) and `make test-independent` (187 regression cases, written separately from the harness, on the theorem statements). Both run offline and need no key. They check the mathematics, not any AI system. The proofs are in the paper's Appendix A; the archived model runs and their limits are in Section 9.1.

## Files and sources

- [PDF](Paper-X-Coupled-CoScaling-Correction.pdf)
- [Document HTML](Paper-X-Coupled-CoScaling-Correction.html)
- [Text](Paper-X-Coupled-CoScaling-Correction.txt)
- [Citation metadata](Paper-X-Coupled-CoScaling-Correction.cff)
- [LaTeX source](Paper-X-Coupled-CoScaling-Correction-latex-source.tar.gz)
- [Record of earlier versions](Paper-X-Coupled-CoScaling-Correction-record-of-earlier-versions.pdf), the companion file: also as [HTML](Paper-X-Coupled-CoScaling-Correction-record-of-earlier-versions.html), [text](Paper-X-Coupled-CoScaling-Correction-record-of-earlier-versions.txt) and [LaTeX source](Paper-X-Coupled-CoScaling-Correction-record-of-earlier-versions-latex-source.tar.gz)
- [OSF record](https://doi.org/10.17605/OSF.IO/BSE2Q)

The PDF here is byte for byte this version's file on OSF, which OSF's server dates: compare its SHA-256 in [`docs/paper-pdf-sha256sums.txt`](../../docs/paper-pdf-sha256sums.txt) with the one OSF shows. Stable filenames preserve earlier versions in file history. Written research is CC BY 4.0; separately identified code, data and source records retain their stated licences.
