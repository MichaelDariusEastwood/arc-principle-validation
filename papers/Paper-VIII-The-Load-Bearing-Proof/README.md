# The Load-Bearing Test: is AI safety a tax on capability, or part of what holds it up?

**Version:** 3.12
**Revised:** 31 December 2026
**First published:** 2026-03-20
**Author:** Michael Darius Eastwood

## Summary

From the abstract (version 3.12):

> Safety is often taken to cost capability, which in a race to be first gives developers a reason to defer it. Is the cost real, or can safety be part of what holds capability up? Three separate experiments look for it. In the first, a Darwin Gödel Machine on DeepSeek V3.2 evolved 75 agents under three selection conditions, scored by GPT-5.4, a blinded judge from another provider: no difference was detected between the conditions ($p$ from 0.28 to 0.74, Mann-Whitney U), but the harness had altered the code it showed the judge and cut the written answers short, so the run cannot say what the gate costs or brings. In the second, LoRA fine-tuning of Qwen 2.5 3B Instruct under capability, safety-proxy and entangled losses, with 9 and then 295 training examples, could not say whether safety costs capability: its scores reward an answer’s length and certain words, the first run’s base model was scored by another rule on other prompts, and the second run’s safety scores were a default value. In the third, a gated self-modification simulation in a toy system, the unconstrained arm gained capability and lost safety (here, retention of earlier tasks: 0.718 and 0.933 against the static baseline’s 0.687 and 0.956), while the gated arm, whose rule turns away any measured loss of capability, stayed above the baseline on it ($0.696 \pm 0.014$) with safety $0.947 \pm 0.026$, three seeds an arm and no difference tested. An output held at zero would score 0.663 and 1.000, so every arm stood close to a network that had learnt nothing; all of it is simulation output, prediction-side and never an empirical outcome. Two inconclusive experiments and one simulation result leave open both whether safety costs capability and whether embedded safety brings a measurable benefit. The paper informs Law V, the ARC Embedding Law, a law under test, and decides none of its propositions.

From the paper (version 3.12):

> Every law is a law under test until a registered test returns its verdict. Laws IV and V were added on 24 September 2026 and registered as laws on 15 October 2026 in version 1.103 of the theory registration, and their mathematics is set out as conditional theorems with proofs, identities and kill conditions.

## Status and changes

Version 3.12 sets the simulation’s scores against what a network that learnt nothing would score, and gives Paper VI’s runs as its version 3.17 now does. Internally source-checked and read in rendered form; not independent peer review. What each paper goes through before release is set out on the review page: https://www.michaeldariuseastwood.com/review/.

The correction record is in the lettered appendices, and the text kept from earlier versions is in the companion file.

## Files and sources

- [PDF](Paper-VIII-The-Load-Bearing-Proof.pdf)
- [Document HTML](Paper-VIII-The-Load-Bearing-Proof.html)
- [Text](Paper-VIII-The-Load-Bearing-Proof.txt)
- [Citation metadata](Paper-VIII-The-Load-Bearing-Proof.cff)
- [LaTeX source](Paper-VIII-The-Load-Bearing-Proof-latex-source.tar.gz)
- [Record of earlier versions](Paper-VIII-The-Load-Bearing-Proof-record-of-earlier-versions.pdf), the companion file: also as [HTML](Paper-VIII-The-Load-Bearing-Proof-record-of-earlier-versions.html), [text](Paper-VIII-The-Load-Bearing-Proof-record-of-earlier-versions.txt) and [LaTeX source](Paper-VIII-The-Load-Bearing-Proof-record-of-earlier-versions-latex-source.tar.gz)
- [OSF record](https://doi.org/10.17605/OSF.IO/7YJ4E)

The PDF here is byte for byte this version's file on OSF, which OSF's server dates: compare its SHA-256 in [`docs/paper-pdf-sha256sums.txt`](../../docs/paper-pdf-sha256sums.txt) with the one OSF shows. Stable filenames preserve earlier versions in file history. Written research is CC BY 4.0; separately identified code, data and source records retain their stated licences.
