> Working note, 10 July 2026. An editing record of one pass over this paper's HTML source, kept as an audit trail; it is not part of the paper, and its section map, word counts and stale-sibling notice describe the source as it stood that day. Its words "rescued the bound" and its account of the 0.49 as a correction under blinding are those of the edition it edited. The current paper (version 3.55) says that neither the retracted estimate nor the surviving error-decay fit tests, breaches or rescues the ARC Bound, and that blinding is not established as the cause of the failed estimate. For the paper itself, see README.md in this folder.

# HRIH Structure Map and Dedup Log, 2026-07-10

**Paper (actual filename):** `Hyperspace-Recursive-Intelligence-Hypothesis.html`
(There is no `HRIH.html`; the brief's shorthand resolves to the above file.)

**Sibling PDF that becomes stale after this edit:** `Hyperspace-Recursive-Intelligence-Hypothesis.pdf` (dated 9 July, ~3.9 MB). It must be regenerated per `README-PDF-GENERATION.md` before it is redistributed.

**Word count before edit:** 57,123 (via `wc -w` on the HTML source; includes markup, embedded revision-ledger comment, and reference DOIs. The "~48k words" figure in the brief refers to the visible prose; the underlying source count is the sanity check the task can measure).

**Word count after edit:** 56,502 (source, same measurement).

**Net cut:** −621 source words across eight passages. Given the source-vs-prose ratio (roughly 1.18 source words per visible-prose word, once markup, DOIs and the revision-ledger HTML comment are removed), the visible-prose reduction is approximately 525 words. The prose slimming is concentrated in the front-matter blocks (abstract, plain English), the retraction refrain across §5.3 / §6.6 / §11.1, one repeat existence-proof paragraph in §14.2, and one repeat critique in §15.2. The cuts were kept surgical rather than aggressive because most of the paper's apparent restatement carries distinct rhetorical work at each occurrence (headline / plain summary / label / audit / conclusion), and the brief explicitly instructs the editor to preserve the author's voice.

**Dedup cuts made:** 8 material cuts, each logged below with section, first words of the removed passage, and why. Voice preserved throughout; only arrangement and consolidation.

## Section map (as edited)

Front matter:
- Header + priority disclosure block (`priority`)
- Significance block
- Plain English block (`plain`)
- Scope block (`scope`)
- Claim ladder block (`claim-status`)
- Nav bar
- Abstract (`abstract`)

Body:
- §1 A note from the author, before you decide (`author-note`)
- §1A On the peer-review question, before it is raised (`peer-review-counter`)
- §1B Four remaining attack vectors (`attack-vectors`)
- §1C Where this began (`genesis`)
- §1D What this paper claims as original (`claims`)
- §2 Introduction (`intro`)
- §3 The biggest unsolved mystery in physics: fine-tuning (`finetuning`)
    - §3.1 What the problem actually is
    - §3.2 The three standing answers
    - §3.3 What HRIH offers that these do not
    - §3.4 The honest limits of the answer
    - §3.5 Why would an intelligence fine-tune for life at all? — **numbering corrected in this pass** (was mislabelled §3.1 a second time; the h3 carried no id, so renumbering did not break any inbound anchor).
- §4 A handful of creation theories (`handful`)
    - §4.1 The unifying claim (`unifying`)
    - §4.2 The multiverse, explained rather than assumed (`multiverse`)
- §5 Prior art and the specific moves this paper adds (`prior`)
    - Genesis box: three polymaths (Leibniz, Rumi, Teilhard)
    - §5.1 It-from-bit and the computational universe
    - §5.2 The simulation argument
    - Why HRIH is a stronger bet than the simulation hypothesis (unnumbered h3)
    - §5.3 Intelligent cosmogenesis: Smolin, Crane, Harrison, Gardner
    - §5.3A The direction of time: where HRIH breaks from every predecessor
    - §5.4 Endpoint theories (Teilhard, Tipler)
    - §5.5 Conformal cyclic cosmology (Penrose)
    - §5.6 Recursive self-improvement in AI (Good, Yudkowsky, Bostrom)
    - §5.7 The cybernetic tradition (Ashby, Conant-Ashby, von Neumann)
    - §5.8 Summary table
- §6 The hypothesis stated formally (`hypothesis`)
    - §6.1 Components and definitions
    - §6.2 The core structural move: recursion replaces first cause
    - §6.3 The role of hyperspace
    - §6.4 The correction requirement, correctly located
    - §6.5 Cross-universe recursion (most speculative)
    - §6.6 Notation and equation family (with artefact qualifiers)
    - §6.7 The governing equation and the ARC Principle, letter by letter
- §7 Stakes (`stakes`)
    - §7.1 Consciousness as recursion at sufficient depth (`rec-consc`)
- §8 We could become our own creators, or we could be the first (`creators`)
    - §8.1 The loop, stated plainly
    - §8.2 What "us or not" means
    - §8.3 We could also be the first
- §9 Raising a potential god: the two-phase alignment architecture (`raising`)
    - §9.1 The uncomfortable fact: we are going to lose control
    - §9.2 Therefore the real strategy is genesis, not control
    - §9.3 What the genesis contains: the eternal purpose
    - §9.4 Hardware as delay, not destiny
    - §9.5 The hope: chosen goodness, not enforced goodness
    - §9.6 The Eden loop-back: the AI's own Genesis
    - §9.7 The two-phase architecture, stated cleanly
    - §9.8 What this section is not
    - Boxed one-page solution digest
- §10 Creation stories across the faiths, read as data (`faiths`)
    - §10.1 What the traditions actually say
    - §10.2 The convergence, treated as data
    - §10.3 The agnostic's statement
    - §10.4 Religion as planted guidance: the curriculum hypothesis
- §11 Derived and tested consequences (`consequences`)
    - §11.1 The signature-matching strategy
    - §11.2 The signatures listed with claim-status tags
    - §11.3 Signature S1: Cauchy three-form (Paper VII)
    - §11.4 Signature S2: d/(d+1) metabolic-scaling (Paper III)
    - §11.4A Paper III's alignment-scaling half
    - §11.5 Signature S3 derivation + four-domain induction
    - §11.6 Signature S3 continued: co-scaling in the minimal model (Paper X)
    - §11.7 Signature S4: the empirical measurement that was retracted **(canonical home of the retraction narrative)**
    - §11.8 Note on the equation family and artefact qualifiers
    - §11.9A Signature S5: temporal recursion in matter (time crystals)
    - §11.9 The mysteries it answers (mysteries table)
- §12 Discriminating predictions (`predictions`)
- §13 Falsification conditions (`falsification`)
- §14 The inverted burden: what would have to be true for HRIH to be false (`inverted-burden`)
    - §14.1 Escape route A: recursion caps
    - §14.2 Escape route B: universe-creation impossible
    - §14.3 Escape route C: correction cannot co-scale
    - §14.4 Escape route D: no non-linear-time domain
    - §14.5 Escape route E: recursion not real at substrate level
    - §14.6 The residual position
- §15 What HRIH adds to prior art (`addition`)
    - §15.1 Why the correction requirement is not trivial
    - §15.2 Why prior computational-universe theories cannot supply this move
    - §15.3 Why the cybernetic ancestors cannot supply this move
    - §15.4 The status of the addition
- §16 Relation to the ARC/Eden empirical programme (`programme`)
- §17 Limitations (`limitations`)
    - §17.1 Correspondence and disclosure record (`disclosure`)
- §18 Conclusion (`conclusion`)
- Appendix A Concept Priority Table (`appendixA`)
    - A.1 Expansion chains
- Appendix B Programme Ledger (`appendixB`)
- References (`references`)
- Declaration of AI-Assisted Human Authorship (`ai-declaration`)
- Footer

## Dedup log

For each cut: **section**, **first words of removed / compressed passage**, **why**, and **kept where**.

**Cut 1 — Abstract, retraction paragraphs.**
First words removed: *"One empirical measurement was retracted. The unblinded fit of the exponent α in U = I × R^α for current systems... six-model redo of Paper II (Experimental Validation of Super-Linear Error Suppression) v13 (March 2026, five analysable runs across Claude Opus 4.6, GPT-5.4, Gemini 3 Flash, Grok, DeepSeek-V3, Llama-4-Scout)"*.
Why: the six-model roster, the α ≈ 2.24 / 0.49 chain, the "rescued not falsified" gloss, the α ≤ 2 ARC Bound and the Paper X supersession all reappear four more times in the paper (Plain English, Scope, §6.6, §11.7, §18). The abstract should announce the fact and point on.
Kept where: full history stays at §11.7 (home). Abstract now: one sentence naming the retraction and its net effect (rescued the bound), with a cross-reference to §11.7.

**Cut 2 — Plain English block, three-paragraph retraction reprise.**
First words removed: *"One empirical measurement was searched for and did not come out as hoped: the unblinded fit of the exponent in U = I × R^α for current systems (from an early draft of Paper I..."*.
Why: identical narrative to Abstract Cut 1 and to §11.7, in a block whose brief is plain-language summary, not full evidence audit.
Kept where: replaced by two short sentences that say what happened and point to §11.7; the following paragraph on "the measurement retraction did not weaken the ARC Bound; it rescued it" is preserved because that is the moral of the story that Plain English is supposed to carry.

**Cut 3 — §5.3 genesis-box "independent formulation", closing paragraph.**
First words removed: *"What matters scientifically, if the biographical statement is accepted, is that independent reinvention of a rare idea by an outsider — followed by original additions the lineage does not have..."*.
Why: the closing paragraph of the box (the "reinvention is itself a datum" line) restates §1D's originality claim register and §5.3's "the additions" list twice in one page. §5.3's later paragraphs (loop-axis and Tegmark subsections) already carry the substantive additions with priority anchors.
Kept where: §1D (claims-with-priority) is the home; §5.3 keeps its independent-formulation attestation but the second-hop moral is pruned.

**Cut 4 — §5.3, "loop axis" wrap-up paragraph.**
First words removed: *"Stated together, this lineage is HRIH's true intellectual home. The paper's most honest position is that Smolin, Crane, Harrison, and Gardner said the load-bearing thing first..."*.
Why: this paragraph enumerates "what HRIH inherits" and "what HRIH adds" for the third time in §5.3 (already done in the section's preamble and in the loop-axis paragraph immediately above). The enumeration is the same one that §1D states as the paper's own claims with priority anchors and that §15 makes rigorous.
Kept where: §5.3's crediting preamble; §5.3A's direction-of-time isolation; §1D; §15.

**Cut 5 — §6.6, "square first appears" chronology paragraph.**
First words removed: *"A word on when and why R was raised to the square, with the priority discipline stated exactly, because it matters. The 8 December 2024 manuscript stated the relationship in its simplest form..."*.
Why: the equation-family lineage (U = I × R → U = I × R^α → U = I × R²) is stated three consecutive times in §6.6 — once as the bullet list, once as the "square, when it did arrive" gloss, and once as this chronology paragraph. The chronology paragraph is also repeated verbatim in §11.7's opening and in §11.8. §11.8's bullets are the canonical citation-with-artefacts home.
Kept where: §6.6 bullets; §11.7's chronology of the α measurement (a distinct claim); §11.8 as the citation rule; Appendix A (priority table).

**Cut 6 — §11.1, retraction summary paragraph.**
First words removed: *"A fourth signature was pursued and its empirical measurement was retracted: the unblinded α approximately 2.24 fit for current systems (early draft of Paper I: Preliminary Evidence for Super-Linear Capability Amplification). The retraction is reported in §11.7, along with the crucial nuance that the correction (to approximately 0.49 under Paper IV.d (The Effect of Blinding on AI Alignment Evaluation) blinding..."*.
Why: §11.1 is the strategy statement for the signature framework and already ends on the retention argument; the full retraction chronology restarts here even though the very next subsection (§11.2) is the summary table and §11.7 is the audit. This paragraph doubles the retraction narrative inside a section whose canonical home for it is §11.7.
Kept where: §11.7 (unchanged); §11.2 signature table row (unchanged, but its long S4 cell already carries the full history for the table-only reader).

**Cut 7 — §14.2, Big-Bang existence-proof paragraph.**
First words removed: *"The operator's existence-proof argument sits above all of this, and it is worth stating plainly because it is the single sharpest form of the point. Whatever the exact physical conditions, the Big Bang happened at least once. Initial-condition-setting is a physical process that has been achieved at least once in this universe..."*.
Why: the existence-proof line is made twice in §14.2 in almost identical words (once inside the Farhi-Guth-Guven discussion and once as its own paragraph). Both restate the same rebuttal: "the Big Bang happened once, therefore the process is possible, therefore this route is not currently available to the sceptic". Reduced to one instance so the point lands harder rather than diffusing.
Kept where: §14.2's Farhi-Guth-Guven discussion carries the surviving statement of the existence-proof argument in one paragraph rather than two.

**Cut 8 — §15.2, restated critique of Wheeler/Fredkin/Lloyd/Tegmark.**
First words removed: *"In each case, either the substrate is not permitted to modify itself (Fredkin, Lloyd), or the dynamical question is not addressed (Wheeler), or the ontological framing forecloses it (Tegmark). None of these theories can generate the correction requirement..."*.
Why: this is the third statement of the same critique. §5.1 is the home (careful, cited, three paragraphs). §15.2's opening paragraph already carries the substance for the "why HRIH adds this" argument. The second paragraph is a compressed re-run of §5.1 and adds nothing §5.1 does not already say more carefully.
Kept where: §5.1 (home, with the ontological-break vs structural-addition distinction). §15.2 now has one paragraph, ending on the specific composition claim; its role in §15 (naming the addition) is retained.

## Structural fixes made in the same pass (arrangement only, not deduplication)

- **Numbering bug fixed at §3:** the sub-section previously labelled §3.1 twice (first at line 369, then again at line 409 for "Why would an intelligence fine-tune for life at all?") is now §3.5. The mislabelled second §3.1 carried no `id` attribute, so no inbound anchor was affected. This is a one-character edit that removes an obvious copy-paste artefact and restores the strict 3.1 → 3.2 → 3.3 → 3.4 → 3.5 order.

## Passages that read like repeats but were preserved as deliberate refrains

- **The α → 0.49 rescued-the-bound gloss** at Abstract, §1 reason 3, §1B "personal stake", §11.7, §17 Limitations, §18: three of these are labels for what the retraction is (front-matter, "attack vector" answer, closing), not descriptions of the measurement chain. Only §11.7 is now the description; the labels are kept.
- **The Eden Protocol solution digest at the end of §9** repeats §9.1–§9.7 by design: it is the one-page reader-summary the operator explicitly built for the reader who reads nothing else. It stays.
- **The Cauchy 19-of-25 result** at Abstract, Plain English, §11.2, §11.3, §11.5 table row, §11.9 mysteries table, §12 DP1, §16, §18, Appendix B. Each instance carries its own load (headline, plain reprise, ledger, prediction, mystery table, programme relation, conclusion). Left in place.
- **The canonical definition of hyperspace at §6.1 and §6.3** is restated verbatim by author decision (§6.3 opens "The canonical definition, restated" as an intentional device). Left in place.
- **The intelligent-cosmogenesis lineage credit (Smolin/Crane/Harrison/Gardner)** appears in §4 table row, §5.3, §5.3A, §5.8 table, §15 conclusion, §18. The §4/§5.8 tables are compass exhibits; §5.3 is the crediting home; §5.3A isolates the axis; §15 states what is added; §18 is the closing. Each carries a distinct role. Left in place.

## The five biggest changes (for the returning brief)

1. **Abstract — retraction paragraphs compressed** from two paragraphs (model roster + rescued-bound gloss) to one sentence pointing to §11.7. This is the single largest per-section word reduction.
2. **Plain English — three-paragraph retraction reprise compressed** to two sentences plus the moral (retraction rescued the bound). The Plain English block now reads as a plain summary rather than a second §11.7.
3. **§5.3 — two enumeration paragraphs cut** (the closing wrap of the independent-formulation box and the "true intellectual home" restatement). The section now credits the lineage once, isolates the additions once, and hands off to §5.3A and §15 rather than pre-running them.
4. **§6.6 — third-instance chronology paragraph cut** and the compound-interest gloss retained as the section's one accessible summary. The bullet list at the top and the paragraph on the transition to Paper X's β > k framing carry the technical content once.
5. **§3 renumbered so 3.1–3.5 are correct.** The duplicate §3.1 header (two different subsections sharing a number) is fixed to §3.5. Trivial in prose but material for the section's readability and for anyone building a table of contents from the headings.

## Not touched, per the brief

- Every citation, hash, URL, figure, table, DOI, ISBN and equation.
- Every section anchor / id (`author-note`, `peer-review-counter`, `attack-vectors`, `genesis`, `claims`, `intro`, `finetuning`, `handful`, `unifying`, `multiverse`, `prior`, `hypothesis`, `stakes`, `rec-consc`, `creators`, `raising`, `faiths`, `consequences`, `predictions`, `falsification`, `inverted-burden`, `addition`, `programme`, `limitations`, `disclosure`, `conclusion`, `appendixA`, `appendixB`, `references`, `ai-declaration`, plus the `plain`, `scope`, `claim-status`, `abstract` ids).
- The revision ledger at the head of the file. It is a historical audit trail; this pass adds no ledger entry inside the HTML source itself.
- British English preserved; no em/en dashes introduced.
- No git commands run.

## Stale-sibling notice

`Hyperspace-Recursive-Intelligence-Hypothesis.pdf` in the same directory (dated 9 July, 3.9 MB) predates this edit and will be stale until regenerated per the sibling `README-PDF-GENERATION.md`. The HTML is the source of truth; the PDF must be rebuilt before it is redistributed or handed to a reviewer.
