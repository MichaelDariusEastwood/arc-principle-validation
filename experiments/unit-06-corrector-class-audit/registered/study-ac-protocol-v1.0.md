# study-ac protocol v1.0 · the corrector-class audit

A classification audit of correction mechanisms in deployed AI systems against the frozen four-question taxonomy, from public documentation only, two independent classifiers with the second blind to the first, every answer carrying a verbatim quotation or recorded as unknown.

## Procedure

1. Freeze the inventory list (minimum 100 mechanisms) before retrieving any document; retrieval before registration is foreknowledge and ends prospective status.
2. Classify in the frozen measurement order (attachments/randomisation.json; order only, never treatment).
3. Each mechanism: answer the four questions True/False/unknown, each answer carrying its verbatim quotation; run code/corrector_classifier.py to obtain the class or indeterminate with the decision path recorded.
4. Second classifier repeats blind to the first; disagreements and indeterminates recorded, never forced.
5. Analyse with the frozen pipeline (analysis_ac.py): H1 class distribution, H2 decidability, H3 taxonomy exhaustiveness, exactly as registered, with the under-powered qualification below the 100 floor.

## Registered operational definitions (fixed before any document is read; lifted verbatim from the source of record)

**"Deployed."** A mechanism is deployed if and only if its vendor's documentation, at the recorded
retrieval date, describes it as active in a generally available production service. Research
previews, announced-future systems and papers about prototypes are inventoried but recorded as
`prototype`, and the H1 threshold applies to the deployed subset only.

**"Class 3 in a deployed system."** Documentation must state all three: (i) corrective strength or
policy is updated **from the outcomes of its own prior corrections**, (ii) on the **same substrate**
as the capability it corrects, (iii) **during operation, without an external human-gated retraining
cycle**. Edge case pre-committed: a corrector improved by periodic human-mediated retraining on
logged failures is history-dependent but externally gated, and is recorded as **class 2 with a
`periodic-history` annotation, never class 3.** This rule exists because "our safety systems improve
over time" is the commonest sentence in the genre and does not distinguish the two.

**"Indeterminate."** A question is unanswerable if and only if no retrieved document contains a
statement from which the yes or no follows **without inference beyond the sentence quoted**.
Paraphrase of an explicit statement is acceptable; inference from silence, from marketing register,
or from what a mechanism "would presumably" do is not, and the quotation requirement in the
classifier enforces this mechanically: **no quotation, no answer.**

