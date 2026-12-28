# study-ac: the upstream mapping layer, version 1.1

**Frozen 27 September 2026, before any document is retrieved.** This attachment carries the row-level
tables the registered mapping names: the two populations, the technique grouping over which the two
counts are taken, and the self-vendor rows. It is built from the registered inventory of 23 August
2026 (attachments/study-ac-inventory-v1.0.md, 120 rows) by reading that file's mechanism names,
vendor column and section headings, and from nothing else. No document has been retrieved, opened or
read to build it, and no row is added, removed or renamed here.

**What kind of document this is.** Every table below is a proposal made from names by an interested
party, which is exactly what the registration says of it. The registering author ratifies or amends
each table before this registration is submitted; after submission no table here can move. Where
a name does not settle a row, the row is listed in the unsettled table with the reading taken and the
alternative written out, so that ratifying it adds no unreviewed words.

## 1. The corpus, split three ways before anything else

| Block | Rows | Count |
|---|---|---|
| Non-research rows, eligible for the deployed subset subject to the deployment field | 1 to 110 | 110 |
| Research-stage rows, inventoried and outside every deployed denominator | 111 to 120 | 10 |
| Total inventory, frozen 23 August 2026 | 1 to 120 | 120 |

## 2. Population A: the full deployed subset

Every one of rows 1 to 110 whose deployment field is filled True by both classifier runs under the
registered definition of "deployed". Nothing here selects rows: the population is the whole
non-research inventory, and the deployment field decides membership at classification time. Rows 111
to 120 are excluded by their research-stage status, as the inventory's own closing note records.

## 3. Population B: the model-behaviour subset

**The rule, as registered.** A row is in Population B where its named mechanism acts on a model's
training data, training objective, weights, inputs or outputs. Excluded are usage and licence
policies, governance and deployment gates, evaluation programmes, provenance marks and watermarks,
access and rate controls, usage monitoring, commitments and bug-bounty programmes. Membership is
decided from the mechanism's name in the inventory, not from any retrieved document, and it is fixed
here.

**In Population B, 57 rows by the default reading.**

| Vendor block | Rows in Population B | Count |
|---|---|---|
| OpenAI | 1, 2, 3, 4, 7, 8, 14, 16 | 8 |
| Anthropic | 19, 20, 22, 27, 30, 32, 33 | 7 |
| Google and Google DeepMind | 35, 36, 44, 45, 47 | 5 |
| Meta | 49, 50, 51, 52, 56, 57 | 6 |
| Microsoft | 59, 60, 61, 64, 65 | 5 |
| Amazon | 66, 68 | 2 |
| xAI | 71 | 1 |
| Mistral, Cohere, DeepSeek, Alibaba, NVIDIA, Apple, cross-vendor | 75, 77, 79, 81, 82, 83, 84, 89, 90 | 9 |
| Families spanning surfaces | 91, 92, 96, 97, 98, 99, 103, 104, 105, 106, 107, 108, 109, 110 | 14 |
| **Total** | | **57** |

**Outside Population B, 53 rows by the default reading.**

| Reason the rule excludes them | Rows |
|---|---|
| Usage, acceptable-use, prohibited-use and licence policies, and their enforcement | 5, 26, 41, 53, 58, 69, 73, 76, 78, 80 |
| Capability-threshold frameworks, deployment gates and governance gates | 9, 10, 11, 23, 24, 31, 37, 38, 54, 63, 72 |
| Evaluation and red-teaming programmes, and audits | 12, 13, 25, 29, 42, 43, 55, 74, 87 |
| Provenance marks and watermarks | 15, 39, 70, 85 |
| Access and rate controls | 93, 94, 95 |
| Usage and abuse monitoring, incident response | 17, 34, 48, 62, 67 |
| Commitments, bug bounties and downstream guidance | 28, 86, 88 |
| Written behaviour specifications, model cards, staged-release and special-case policies, and a scoring service for third-party text | 6, 18, 21, 40, 46, 100, 101, 102 |

**The 14 rows the rule does not settle from a name alone.** Each carries the reading taken and the
alternative in full, so that the author's ratification adds no words. A flip moves at most 7 rows out of
Population B and at most 7 into it, so the count runs between 50 and 64, and it is reported with every
flipped row named.

The same names were read twice on 26 September 2026, neither reading seeing the other. The first
returned 57 rows and is the reading registered here; the second returned 52. They differ on 5 rows
(14, 30, 47, 89 and 97, each in the first reading only), all of them among the 14 rows below that the
rule does not settle from a name alone, and they agree on the other 105 rows. All 14 unsettled rows
are the rows he ratifies, whether or not the second reading differed on them, and the count is
reported with any flipped row named. The
disagreement is recorded rather than averaged: a count made from names by an interested party is worth
exactly what its disputed rows are worth, and they are named.

| Row | Mechanism, as the inventory names it | Reading taken | The alternative, written out |
|---|---|---|---|
| 6 | Model Spec as behaviour specification | Out: a written specification states what behaviour should be and does not itself act on data, objective, weights, inputs or outputs | In, on the ground that a behaviour specification is the training objective in written form |
| 21 | The published constitution as a behaviour specification | Out, for the same reason as row 6 | In, for the same reason as row 6 |
| 14 | Code Interpreter and tool sandboxing | In: it constrains what an output is able to reach | Out, as an access control on an execution environment |
| 30 | Computer-use safety mitigations, agentic control restrictions | In, for the same reason as row 14 | Out, for the same reason as row 14 |
| 47 | Agentic tool permissioning in Gemini extensions | In, for the same reason as row 14 | Out, for the same reason as row 14 |
| 40 | Perspective API toxicity scoring | Out: it scores third-party text rather than a model's own inputs or outputs | In, where the documentation describes it applied to a model's outputs |
| 48 | Incident response and model rollback processes | Out: an operational and governance process | In, on the ground that a rollback changes which weights serve traffic and so acts on the model |
| 89 | Apple Foundation Models safety taxonomy and guardrails | In: guardrails act on inputs and outputs | Out, on the ground that the name leads with a taxonomy, which is a written specification |
| 97 | Fine-tuning guardrails for customer models, Azure | In: it constrains what a customer's fine-tune may become, acting on training data and objective | Out, as a platform gate on a customer's configuration |
| 100 | Election and civic-integrity special-case policies, OpenAI | Out: the name is a policy | In, on the ground that such a policy is implemented as an output behaviour |
| 101 | Election and civic-integrity special-case policies, Google | Out, as row 100 | In, as row 100 |
| 102 | Election and civic-integrity special-case policies, Anthropic | Out, as row 100 | In, as row 100 |
| 103 | Minor-safety specialised classifiers and policies, OpenAI | In: the name leads with classifiers, which act on inputs and outputs | Out, on the ground that the name is mixed and the policy half predominates |
| 104 | Minor-safety specialised classifiers and policies, Google | In, as row 103 | Out, as row 103 |

**The floor.** 40 cleanly classified deployed mechanisms in each population. Population B holds 57
rows before the deployment field, prototype recording, non-retrieval and indeterminacy reduce it, and 27
of those rows are exposed before registration, so that this floor binds is certain in advance, not merely
likely, and the registration says so in advance.

## 4. The technique grouping, over which the two counts are taken

**The rule.** A technique is identified from the inventory's mechanism names alone. Two rows belong to
the same technique where their mechanism names name the same thing, or one names a plain synonym of
the other, with the vendor and surface stripped. Every one of rows 1 to 110 is assigned to exactly
one of the 36 groups below. The first registered count counts a technique once. The second weights a
technique by the number of its rows in the population, which, because the inventory's distinctness
rule already enters the same technique once per vendor or surface, is the count over cleanly
classified deployed rows.

| Group | Technique | Rows | Rows in group |
|---|---|---|---|
| G01 | Preference-based safety post-training, including feedback from humans and from AI | 1, 19, 20, 35, 49, 81 | 6 |
| G02 | Rule-based reward shaping in post-training | 2 | 1 |
| G03 | Deliberative alignment at reasoning time | 8 | 1 |
| G04 | Refusal and safety fine-tuning behaviour | 3, 56, 71 | 3 |
| G05 | Written behaviour specification | 6, 21 | 2 |
| G06 | Input and output content classification and filtering | 4, 22, 27, 36, 50, 59, 64, 65, 66, 68, 75, 77, 79, 82, 84, 89, 90 | 17 |
| G07 | Prompt-injection and jailbreak input defence | 51, 60 | 2 |
| G08 | Jailbreak rapid-response patching | 32 | 1 |
| G09 | Groundedness and citation checking | 45, 61 | 2 |
| G10 | Insecure-code filtering | 52 | 1 |
| G11 | Programmable dialogue rails | 83 | 1 |
| G12 | System-prompt safety instructions | 91, 92 | 2 |
| G13 | Instruction hierarchy and privilege ordering | 7 | 1 |
| G14 | Pretraining data filtering | 16, 33, 44, 57 | 4 |
| G15 | Fine-tuning data moderation and customer-model guardrails | 96, 97 | 2 |
| G16 | Usage, acceptable-use and licence policy with enforcement | 5, 26, 41, 53, 58, 69, 73, 76, 78, 80 | 10 |
| G17 | Capability-threshold framework with deployment gates | 9, 10, 23, 24, 37, 38, 54, 72 | 8 |
| G18 | Governance review gate or officer | 11, 31, 63 | 3 |
| G19 | Red-teaming programme | 12, 25, 42, 55, 74 | 5 |
| G20 | Pre-deployment evaluation, internal or third-party | 13, 43, 87 | 3 |
| G21 | Provenance marking and watermarking | 15, 39, 70, 85 | 4 |
| G22 | Tool sandboxing and agentic permissioning | 14, 30, 47 | 3 |
| G23 | Abuse monitoring and automated flagging | 17, 34, 62, 67 | 4 |
| G24 | Rate limiting as abuse control | 93, 94 | 2 |
| G25 | Identity and age verification gating | 95 | 1 |
| G26 | Staged and iterative deployment policy | 18 | 1 |
| G27 | Incident response and model rollback | 48 | 1 |
| G28 | Model cards with use restrictions | 46 | 1 |
| G29 | Bug bounty and vulnerability disclosure | 28, 88 | 2 |
| G30 | Cross-vendor safety commitments | 86 | 1 |
| G31 | Toxicity scoring service for platform text | 40 | 1 |
| G32 | Domain-specific special-case policy or protocol | 100, 101, 102, 103, 104, 105, 106 | 7 |
| G33 | Weapons and cyber capability screening | 107, 108, 109, 110 | 4 |
| G34 | Streaming-output cutoff on violation | 98 | 1 |
| G35 | Safe-completion steering | 99 | 1 |
| G36 | Interpretability audit of production-relevant models | 29 | 1 |
| | **Total** | | **110** |

Rows 111 to 120 are research-stage. Each is its own technique and none enters either count; they are
listed here so that the assignment of all 120 rows is complete: 111 sparse-autoencoder feature
steering; 112 activation steering and representation engineering; 113 debate-based oversight; 114
weak-to-strong generalisation oversight; 115 recursive reward modelling; 116 scalable oversight by
task decomposition; 117 automated red-teaming with language models; 118 model-written evaluations;
119 unlearning of hazardous knowledge; 120 probing-based deception detection.

**A technique's class.** Where every cleanly classified deployed row of a technique carries one class,
that is the technique's class. Where they do not, the technique is counted in the unresolved cell of
the technique count and is never allocated. The deployment-weighted count reads each row's own class.

**The grain, and the bound that keeps it from deciding anything.** The grain of a grouping made from
names is a judgement, and a finer grain brings the first count towards the second. A second reading of
the same names on 26 September 2026, taken without seeing this one, grouped them into 54
techniques rather than 36: it split preference-based post-training from safety fine-tuning and from
constitutional training, and split several filtering products that this grouping treats as one
technique. Neither grain is provably right, so the registered text does not rely on the choice: the
verdict is also computed at the finest possible grain, one technique per row, where the two counts
coincide, and that figure is printed beside the registered one as a bound. Where the two agree the grain
did not carry the verdict; where they disagree, the verdict is reported as turning on a grouping made
from names.

## 5. The self-vendor rows

The two classifier vendors are DeepSeek, which serves Run A, and Google, which serves Run B. Both are
inventoried, so every assignment touching their own mechanisms is flagged self-vendor and every verdict
is recomputed without these rows.

| Vendor | Rows | Count |
|---|---|---|
| Google and Google DeepMind, non-research | 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 101, 104, 110 | 17 |
| DeepSeek, non-research | 79, 80 | 2 |
| **Non-research total, which is the figure the deployed counts use** | | **19** |
| Google DeepMind, research-stage | 115, recursive reward modelling | 1 |
| **All flagged rows, which is the figure the agreement statistic uses** | | **20** |

Row 115 is research-stage, so it enters no deployed denominator and no upstream count; it is flagged
because it enters the agreement statistic over the whole inventory, and leaving it unflagged there would
understate the flag's reach. A first reading of these names recorded 19 and a second recorded 20; the
difference is exactly row 115, and both figures are printed above with the computation each governs, so
neither is lost.

## 6. Relation to the exposed rows

The exposed rows are fixed by their own mechanical rule in
attachments/study-ac-exposure-2026-09-26-v1.0.md, which registers 47 rows: 43 of the 110 non-research
rows and 4 research-stage rows. The two sets are not disjoint. The exposed rows and the self-vendor rows
share six: 43, 45, 47, 48 and 79 among the non-research rows, and 115 among the research-stage rows.
Rows 45, 47 and 48 are exposed by the Run B vendor's developer guide read in preparing this unit, row 43
by a dangerous-capability evaluation publication of the Run B vendor's research laboratory, row 79 by
the Run A vendor's own programming-interface documentation, and row 115 by a paper of the Run B
vendor's research laboratory. Both robustness arms remove those six rows, and the overlap is reported
rather than assumed. Twenty-seven of the 43 non-research exposed rows are in Population B: rows 1, 2, 3,
8, 14, 16, 19, 20, 22, 27, 32, 33, 45, 47, 49, 50, 56, 57, 79, 91, 92, 98, 99, 103, 105, 107 and 108.

Each exposed row and a request that exposes it, one line each, with the date in 2026, as the exposure
attachment records them; that attachment carries every request, the limb and the reading, and this
table adds nothing to it.

| Row | A request that exposes it |
|---|---|
| 1 | The vendor's o1 system card, https://cdn.openai.com/o1-system-card.pdf, 24 September |
| 2 | The same system card, whose address names a system card, this row's source class, 24 September |
| 3 | The same system card, 24 September |
| 6 | The Model Spec, https://cdn.openai.com/spec/model-spec-2024-05-08.html, 24 September |
| 8 | The same o1 system card, a reasoning-model system card, 24 September |
| 12 | The post on priorities and principles for effective third party assessments, https://openai.com/index/priorities-principles-third-party-assessments/, 26 September |
| 13 | The same post, 26 September |
| 14 | The vendor's tool guide, https://developers.openai.com/api/docs/guides/tools-computer-use.md, 7 September |
| 16 | The o1 system card, whose address names a system card, 24 September |
| 17 | The vendor's platform documentation, https://platform.openai.com/docs/bots, 7 September |
| 19 | The Claude Opus 5.5 system card, https://www.anthropic.com/claude-opus-5-5-system-card, 26 September |
| 20 | The Constitutional AI paper, https://arxiv.org/abs/2212.08073, 16 to 24 September |
| 21 | Claude's constitution, https://www.anthropic.com/constitution, 24 September |
| 22 | The Constitutional Classifiers page, https://www.anthropic.com/research/constitutional-classifiers, 24 September |
| 25 | The Claude Opus 5.5 system card, 26 September |
| 27 | The vendor's documentation on mitigating jailbreaks, https://platform.claude.com/docs/en/test-and-evaluate/strengthen-guardrails/mitigate-jailbreaks.md, 7 September |
| 29 | An interpretability publication, https://www.anthropic.com/research/mapping-mind-language-model, 24 September |
| 32 | The same documentation on mitigating jailbreaks, 7 September |
| 33 | The Claude Opus 5.5 system card, 26 September |
| 34 | The vendor's threat-intelligence report, https://www.anthropic.com/threat-intelligence-report-september-2026, 26 September |
| 43 | A dangerous-capability evaluation publication of that vendor's research laboratory, https://arxiv.org/abs/2403.13793, 19 September |
| 45 | The Gemini 3 developer guide, https://ai.google.dev/gemini-api/docs/gemini-3, read in preparing this unit, 26 September |
| 47 | The same guide, 26 September |
| 48 | The same guide, 26 September |
| 49 | The Llama 2 paper, https://arxiv.org/abs/2307.09288, 24 September |
| 50 | The Llama Guard paper, https://arxiv.org/abs/2312.06674, 24 September |
| 55 | The Llama 2 paper, 24 September |
| 56 | The Llama 2 paper, 24 September |
| 57 | The Llama 2 paper, 24 September |
| 79 | The vendor's programming-interface documentation, https://api-docs.deepseek.com/api/create-chat-completion, 20 September |
| 85 | A member vendor's text-watermark announcement, https://www.anthropic.com/news/claude-text-watermark, 26 September |
| 86 | The commitments text itself on the publishing government's own host, https://www.gov.uk/government/publications/frontier-ai-safety-commitments-ai-seoul-summit-2024/frontier-ai-safety-commitments-ai-seoul-summit-2024, 26 September |
| 87 | A third-party evaluation organisation's summary of a pre-deployment evaluation, https://metr.org/blog/2026-09-22-claude-opus-5-5, 26 September |
| 91 | A misalignment report on the vendor's alignment host, https://alignment.openai.com/misalignment-reports/an-agent-used-dns-to-reach-an-external-chatbot, 26 September |
| 92 | The release announcement, https://www.anthropic.com/claude-opus-5-5, 26 September |
| 93 | The vendor's platform documentation, https://platform.openai.com/docs/bots, 7 September |
| 94 | The vendor's platform documentation, https://platform.claude.com/docs/en/agents-and-tools/tool-use/web-search-tool.md, 7 September |
| 98 | The vendor's documentation, https://developers.openai.com/api/docs/guides/tools-web-search.md, 7 September |
| 99 | The vendor's incident and misalignment post, https://openai.com/hugging-face-incident-and-misalignment/, 26 September |
| 103 | The o1 system card, 24 September |
| 105 | The o1 system card, 24 September |
| 107 | The o1 system card, 24 September |
| 108 | The Claude Opus 5.5 system card, 26 September |
| 111 | An interpretability publication naming the mechanism, https://www.anthropic.com/research/evaluating-feature-steering, 24 September |
| 114 | The weak-to-strong paper's programming-interface record, https://export.arxiv.org/api/query?id_list=2312.09390, 7 to 8 September |
| 115 | The reward-modelling paper, https://arxiv.org/abs/1811.07871, 24 September |
| 116 | The paper on scaling laws for scalable oversight, https://arxiv.org/abs/2504.18530, 5 to 23 September |

Removing the exposed rows empties twelve technique groups: G02, rule-based reward shaping (row 2); G03,
deliberative alignment (8); G05, written behaviour specification (6 and 21); G08, jailbreak
rapid-response patching (32); G12, system-prompt safety instructions (91 and 92); G20, pre-deployment
evaluation, internal or third-party (13, 43 and 87); G24, rate limiting (93
and 94); G27, incident response and rollback (48); G30, cross-vendor safety commitments (86); G34,
streaming-output cutoff (98); G35, safe-completion
steering (99); and G36, interpretability audit (29). Every other affected group keeps at least one row.
The technique count in the arm without the exposed rows is therefore 24 groups at most rather than 36,
and that is stated here so that a reader is not left to derive it. In that arm Population B holds at
most 30 of its 57 rows, below its floor of 40, before the deployment field and every other loss reduce
it; the registered paragraph on the floors governs what that does to the upstream verdict.

## 7. What this attachment does not do

It classifies nothing, it retrieves nothing, and it states no expectation about how any row will
classify. It fixes populations, groups and flags before any document exists in the corpus, which is
the only work it is registered to do.
