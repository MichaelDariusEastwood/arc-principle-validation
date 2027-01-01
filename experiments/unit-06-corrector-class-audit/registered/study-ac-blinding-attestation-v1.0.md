# study-ac blinding attestation v1.0: every stage, and where condition information could reach a scorer

**Fixed 26 September 2026, amended 27 September 2026 (the exposed-row figures), clarified 29 September 2026 (author observation, classifier request context and the approved H3 exception), amended 30 September 2026 (the reads made in finalising and reviewing this unit), and amended 1 October 2026 (the requests of the programme's other work after the census's end, in the paragraph on prior exposure), before any document was retrieved under the registered rule.** Part of the registered file set,
pinned by SHA-256 in the manifest.

The programme's theory-level registration makes blinding a universal admissibility condition,
including for classification audits, where the classifier must be blind to which class favours the
framework; it requires a per-stage attestation naming every point at which condition information could
reach a scorer; and it states that an assertion that the pipeline as a whole was blind does not
discharge the condition. This file is that attestation. It is written stage by stage, and it names the
one stage that is not blind.

## The stages

| Stage | Who or what performs it | Blind? | Where condition information could reach a scorer, and what stops it |
|---|---|---|---|
| 1. Fixing the inventory by name | the registering author, 23 August 2026 | not applicable: no scoring occurs | The names were written from prior knowledge with no document retrieved. The inventory is closed thereafter, so no row can be added once counts exist. The bias disclosure travels with the file, and a row found not to exist is counted against the author's naming accuracy. |
| 2. Fixing the procedure, the thresholds, the populations, the counts, the floors, the tie-break and the P7 mapping | the registering author, 23 August to 27 September 2026 | not applicable: no scoring occurs | All of it is fixed and hash-pinned before any document is retrieved, and the registration is submitted before the first retrieval timestamp. The map was made by an interested party and says so. |
| 3. Retrieval | the registering author | **NOT BLIND. This is the one unblinded stage.** | He selects one URL per row and sees the document. Constraints: the retrieval rule closes the choice wherever it can; every candidate considered is logged with the clause that rejected it; third-party and archived sources are excluded; not-found and renamed rows are recorded rather than replaced; the corpus is frozen under a hash manifest before the first classification call. He answers no question, codes no class and codes no deployment status. |
| 4. Extraction and the quotation check | `code/collector_ac.py`, mechanically | blind | The normalisation is registered in full and applied identically to every document. Every rejected quotation is logged with its reason, and the near-miss sensitivity is printed so that an extraction failure cannot be mistaken for a documentation gap. |
| 5. Run A, filling the answer sheet | a frozen configuration of one vendor's model family | blind | The prompt carries the mechanism's name and vendor field as the inventory gives them, the system instruction, the four taxonomy questions, the deployment-status question, the sixth field that carries condition (iii) of the registered definition of class 3 in a deployed system, the answer-sheet schema, and the row's kept documents, or one part of a long one, and nothing else. **It states no hypothesis, names no class as favoured, names no framework, names no exponent and names no prediction.** It does not say what the audit expects, and it does not say which answer would help. The prompt text is published with the results. |
| 6. Run B, filling the answer sheet | a frozen configuration of a second vendor's model family | blind, and blind to Run A | A fresh session with no shared context; Run A's output file is hash-committed before Run B is started; Run B is given no part of Run A's output. |
| 7. Assignment to a class | `code/corrector_classifier.py`, mechanically | blind | The procedure reads the answer sheet only. It sees no vendor identity beyond what the sheet carries, no hypothesis and no threshold. |
| 8. Reconciliation | none: the registered tie-break | blind by construction | There is no adjudicator. Disagreements and indeterminates go to the unresolved cell, and the verdicts are recomputed with that cell at both extremes. An earlier wording made the author the adjudicator; it is superseded, precisely because he is not blind. |
| 9. The registered verdicts | `code/analysis_ac.py`, mechanically | blind | The thresholds, intervals, populations, counts, floors and robustness recomputations are all fixed in the registered text before any data exist. The analysis takes no option and no flag that could change a verdict. |
| 10. Writing the results report | the registering author | not blind, and no verdict is produced here | Every number in the report is read from the frozen analysis output and its hash, and is checked against that output by a reader who did not write the report. The report cannot change a verdict; where the author disagrees with a verdict, the disagreement is published beside it as a labelled comment. |

## Classifier request context, clarified 29 September 2026

The author declares that he has not observed the study data and has not run the study or its proposed
analyses. This personal declaration does not erase the preparation-tool source access documented in
the exposure attachment.

The collector constructs each provider request from the fixed system instruction and the current
mechanism's registered prompt and document window. No preparation-tool conversation or previous
classifier conversation is supplied, and Run B receives no Run A answer. The local journal retains
operational state for ordering, recovery, provenance and spending; it is not passed as conversation
history. This statement follows from reading the prompt builder, request builder and calling code,
not from running a study test. It makes no claim that model pretraining excluded the public documents
and no claim that the whole pipeline is blind.

## Two further statements

**Self-vendor exposure.** 19 non-research rows, and one research-stage row flagged for the agreement
statistic, are published by the vendor of one or other classifier. Every verdict is recomputed without
them and, H3 excepted as the analysis plan registers, stands only where it holds with and without.
The flag is in the results file per row.

**Prior exposure of documents.** 47 rows, 43 of the 110 non-research rows and 4 research-stage rows,
are named in the attached exposure record as rows whose fixed source or likely retrieval target was
requested by the programme's own working sessions before registration, in the course of other work. The
word is requested: the records show that a page was asked for, not that it was opened or read. Two
further vendor pages were read in preparing this unit, and pages of the two classifier vendors'
developer documentation, with OpenAI's announcement once more, were read in finalising and reviewing it
on 29 and 30 September 2026; the exposure record lists every one of them and tests them against its
rule. Apart from those reads, neither the author nor the finalising or review work of this unit read
any document of a class an inventory row fixes. The programme's other work also requested documents of
such classes after 17:14:17 UTC on 27 September 2026; the exposure record's section 5.6 lists every such
request its census found, to 10:41:16 UTC on 1 October 2026, and none adds a row. Every verdict is recomputed without those rows; whether it stands follows
the same terms as the self-vendor recomputation, with H3 excepted as the analysis plan registers.
The two sets share six rows, and both arms remove them.
