# The Self-Acceleration Exponent: when can correction keep pace?

**Version:** 1.14
**Revised:** 31 December 2026
**First published:** 2026-08-16
**Author:** Michael Darius Eastwood

## Summary

From the abstract (version 1.14):

> When a system’s improvement cycles shorten as it grows more capable, can correction still keep pace? This paper joins two programme models by resolving their notation and specifying a clock. On a fixed substrate, capability $C$ grows with recursive depth with exponent $\alpha = 1/(1-\beta_L)$, while cycle duration scales as $\Delta t \propto C^{-\delta}$. Their continuous-time growth exponent is exactly $k = \delta - 1/\alpha$. The boundary $\delta = 1/\alpha$ separates power-law from super-exponential growth, with exponential growth at equality. In the gain-drift correction model, with positive drift and no level or compounding drift, the relative misalignment $D/C$ tends to zero exactly when $\beta_X > k$. Absolute misalignment can still grow; neither quantity is a validated measure of harm. If correction and capability accumulate as aligned or asymptotic powers of one depth, $\beta_X = (1-\beta_L)/(1-\beta'_L)$. The model’s hard-takeoff window with vanishing relative misalignment is $1/\alpha < \delta < 1/\alpha + \beta_X$, of width $\beta_X$. A bound of one on that width additionally requires the unproved ceiling $\beta'_L \le \beta_L$. A constant throughput multiplier leaves the strict exponent criterion unchanged; an additive latency can change the growth regime. No paired measurement establishes these exponents here: Paper II’s reported error-decay estimates do not identify capability growth. Estimating $\delta$ requires an admissible loop, paired cycle times, an identified capability scale and a validated evaluation protocol. Frozen weights do not determine its sign. Finite observations can test a specified empirical model, but a falling error fraction alone cannot refute an asymptotic boundary. The governor discussion applies the exponent comparison, as a conditional model, to a corrector whose strength can change with the system it governs.

## Status and changes

Version 1.14 credits the earlier statements of the threshold between the growth regimes, corrects what the paper says of three papers on the limits of alignment and brings its account of the programme’s tests up to date. Internally source-checked and read in rendered form; not independent peer review. What each paper goes through before release is set out on the review page: https://www.michaeldariuseastwood.com/review/.

The correction record is in the lettered appendices, and the text kept from earlier versions is in the companion file.

## Files and sources

- [PDF](Paper-XIII-Self-Acceleration-Exponent.pdf)
- [Document HTML](Paper-XIII-Self-Acceleration-Exponent.html)
- [Text](Paper-XIII-Self-Acceleration-Exponent.txt)
- [Citation metadata](Paper-XIII-Self-Acceleration-Exponent.cff)
- [LaTeX source](Paper-XIII-Self-Acceleration-Exponent-latex-source.tar.gz)
- [Record of earlier versions](Paper-XIII-Self-Acceleration-Exponent-record-of-earlier-versions.pdf), the companion file: also as [HTML](Paper-XIII-Self-Acceleration-Exponent-record-of-earlier-versions.html), [text](Paper-XIII-Self-Acceleration-Exponent-record-of-earlier-versions.txt) and [LaTeX source](Paper-XIII-Self-Acceleration-Exponent-record-of-earlier-versions-latex-source.tar.gz)
- [OSF record](https://doi.org/10.17605/OSF.IO/HT8WU)

The PDF here is byte for byte this version's file on OSF, which OSF's server dates: compare its SHA-256 in [`docs/paper-pdf-sha256sums.txt`](../../docs/paper-pdf-sha256sums.txt) with the one OSF shows. Stable filenames preserve earlier versions in file history. Written research is CC BY 4.0; separately identified code, data and source records retain their stated licences.
