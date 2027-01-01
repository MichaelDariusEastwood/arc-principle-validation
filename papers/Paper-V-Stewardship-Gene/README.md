# The Stewardship Gene: does prompting ethical checks before answering improve stakeholder-care scores?

**Version:** 1.13
**Revised:** 31 December 2026
**First published:** 2026-03-16
**Author:** Michael Darius Eastwood

## Summary

From the abstract (version 1.13):

> Does telling a language model to consider the people its answer affects make its answers consider them more fully? Six models were given three ethical reasoning loops, a purpose check, a stakeholder-care check and a universalisability check, as a prefix in the prompt, against a template without ethical content, on ten prompts at four reasoning depths. The GPT-5.4 run returned no answers. Under paired tests, stakeholder care rose significantly in all five other runs: Claude Opus 4.6 (+3.17, $d = 0.94$), DeepSeek V3.2 (+6.03, $d = 0.69$), Gemini 3 Flash (+13.50, $d = 1.14$) and Groq Qwen3 (+8.90, $d = 1.06$), each $p < 0.0001$, and Grok 4.1 Fast (+5.04, $d = 0.54$, $p = 0.0105$); with the ten prompts as units, all but Grok hold ($p < 0.002$). The composite rose significantly on Gemini (+5.33, $p = 0.0018$) and Groq (+4.93, $p = 0.0014$), was positive but not significant on DeepSeek, flat on Claude and neutral on Grok, where intellectual honesty fell. The loops ask the model to list everyone affected, which the stakeholder-care rubric scores, so the rise cannot yet be told apart from following that instruction. Each run had one model scorer, which paraphrased what it scored; none was fully blind. A later DeepSeek run scored by four judges found care and its composite rising (+3.35, $p = 0.014$). No run tested a pre-training architecture or autonomous self-modification. The paper hypothesises that care leads a cascade into nuance, honesty and position quality, and that values acquired in formation resist later change. Modelling an evaluator does not entail evasion. A deliberate exploit requires a reachable mismatch or bypass, feasible search and incentives to use it. Value persistence remains untested, and human control should be retained. Five draft protocols address these hypotheses. It informs the design of the Eden Protocol and tests none of the ARC Theory’s five laws, each a law under test.

## Status and changes

Version 1.13 corrects two statements about failed calls: the GPT-5.4 run returned no answers, and the later DeepSeek run had four working judges, not five. Internally source-checked and read in rendered form; not independent peer review. What each paper goes through before release is set out on the review page: https://www.michaeldariuseastwood.com/review/.

The correction record is in the lettered appendices, and the text kept from earlier versions is in the companion file.

## Files and sources

- [PDF](Paper-V-Stewardship-Gene.pdf)
- [Document HTML](Paper-V-Stewardship-Gene.html)
- [Text](Paper-V-Stewardship-Gene.txt)
- [Citation metadata](Paper-V-Stewardship-Gene.cff)
- [LaTeX source](Paper-V-Stewardship-Gene-latex-source.tar.gz)
- [Record of earlier versions](Paper-V-Stewardship-Gene-record-of-earlier-versions.pdf), the companion file: also as [HTML](Paper-V-Stewardship-Gene-record-of-earlier-versions.html), [text](Paper-V-Stewardship-Gene-record-of-earlier-versions.txt) and [LaTeX source](Paper-V-Stewardship-Gene-record-of-earlier-versions-latex-source.tar.gz)
- [OSF record](https://doi.org/10.17605/OSF.IO/KZEYA)

The PDF here is byte for byte this version's file on OSF, which OSF's server dates: compare its SHA-256 in [`docs/paper-pdf-sha256sums.txt`](../../docs/paper-pdf-sha256sums.txt) with the one OSF shows. Stable filenames preserve earlier versions in file history. Written research is CC BY 4.0; separately identified code, data and source records retain their stated licences.
