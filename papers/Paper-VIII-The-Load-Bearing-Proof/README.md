# The Load-Bearing Test: is AI safety a tax on capability, or part of what holds it up?

**Version:** 3.10
**Revised:** 16 November 2026
**First published:** 2026-03-18
**Author:** Michael Darius Eastwood

## Summary

From the abstract (version 3.10):

> Safety is often taken to cost capability, which in a race to be first gives developers a reason to defer it. Is the cost real, or can safety be part of what holds capability up? Three separate experiments look for it. In the first, a Darwin Gödel Machine on DeepSeek V3.2 evolved 75 agents under three selection conditions, scored by GPT-5.4, a blinded judge from another provider: no difference was detected between the conditions ($p$ from 0.28 to 0.74, Mann-Whitney U), so the safety gate cost no measurable capability and brought no measurable benefit. In the second, LoRA fine-tuning of Qwen 2.5 3B Instruct under capability, safety-proxy and entangled losses, with 9 and then 295 training examples, left every fine-tuned condition below the base model on capability (7.68 against at best 4.00 at the larger scale), so the entangled objective’s capability cost could not be determined; on the paper’s candidate account, the base model’s existing RLHF training is too strong for fine-tuning at this scale. In the third, a gated self-modification simulation in a toy system, the unconstrained arm gained capability and lost safety (here, retention of earlier tasks: 0.718 and 0.933 against the static baseline’s 0.687 and 0.956), while the gated arm stayed above the baseline on capability ($0.696 \pm 0.014$) with safety $0.947 \pm 0.025$, three seeds an arm and no difference tested; all of it is simulation output, prediction-side and never an empirical outcome. One null, one inconclusive and one simulation result leave the safety-capability trade-off unproven at the scale tested, and whether embedded safety brings a measurable benefit open. The paper informs Law V, the ARC Embedding Law, a law under test, and decides none of its propositions.

From The ARC Theory (version 7.15), on the status of Laws IV and V:

> Laws IV and V (the ARC Persistence Law and the ARC Embedding Law) were added on 24 September 2026 and registered as laws on 15 October 2026 in version 1.103, each a law under test; their mathematics is set out in their own report, at version 1.5 of 3 December 2026, as conditional theorems with proofs, identities and kill conditions.

https://doi.org/10.17605/OSF.IO/GW5MX

## Status and changes

Version 3.10 gives the abstract this paper’s own opening; the opening sentences that earlier versions shared with other papers are removed or replaced. Internally source-checked and read in rendered form; not independent peer review. What each paper goes through before release is set out on the review page: https://www.michaeldariuseastwood.com/review/.

The complete historical material and correction record remain in the lettered appendices.

## Files and sources

- [PDF](Paper-VIII-The-Load-Bearing-Proof.pdf)
- [Document HTML](Paper-VIII-The-Load-Bearing-Proof.html)
- [Text](Paper-VIII-The-Load-Bearing-Proof.txt)
- [Citation metadata](Paper-VIII-The-Load-Bearing-Proof.cff)
- [LaTeX source](Paper-VIII-The-Load-Bearing-Proof-latex-source.tar.gz)
- [OSF record](https://doi.org/10.17605/OSF.IO/7YJ4E)

The PDF here is byte for byte this version's file on OSF, which OSF's server dates: compare its SHA-256 in [`docs/paper-pdf-sha256sums.txt`](../../docs/paper-pdf-sha256sums.txt) with the one OSF shows. Stable filenames preserve earlier versions in file history. Written research is CC BY 4.0; separately identified code, data and source records retain their stated licences.
