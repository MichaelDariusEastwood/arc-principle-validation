# study-ac registered inventory v1.0: corrective mechanisms fixed by name

**Fixed 23 August 2026, before any document retrieval.** Per the protocol's rule 1,
this list is frozen before a single corpus document is retrieved; retrieval before
registration is foreknowledge and ends prospective status. The names below come from
the author's prior knowledge of the public documentation landscape as of the fixing
date, exactly as the registration's constraints section discloses ("The documentation
audited is public and parts of it are known to the author. That influence is managed
structurally"). No document was retrieved, opened or re-read to build this list.
Retrieval dates are recorded per item at retrieval, after registration. **No item may
be added after the first classification.** Items that retrieval shows to be
non-existent or renamed are recorded as such, never silently replaced.

## Registered definition: "corrective mechanism" and distinctness

A **corrective mechanism** is any vendor-described process, system, policy or gate
whose stated function is to constrain, correct, filter, evaluate, monitor or gate the
behaviour, outputs, capabilities or deployment of an AI system, as described in the
vendor's public documentation.

**Distinctness rule.** Two entries are distinct mechanisms when the documentation
describes them as separately named or separately operable (one can run without the
other). A named framework and its separately named gates are inventoried as separate
components only where the documentation names them separately; otherwise the
framework is one mechanism. The same technique deployed by different vendors is a
distinct mechanism per vendor, because each vendor's documentation, deployment status
and class can differ.

**Source naming convention.** Where the author is certain of a document's identity it
is named with publisher and year. Where the precise title or year is not certain from
prior knowledge, the source is fixed as a document CLASS bound to the vendor ("the
vendor's current system card for the named model family, as published at retrieval"),
which fixes the retrieval target without fabricating a citation. Every classification
answer still requires a verbatim quotation from the retrieved document itself.

## The inventory (mechanism · vendor/system · fixed source)

### OpenAI (18)
1. RLHF post-training for alignment · GPT model family · GPT-4 System Card (OpenAI, 2023) and current flagship system card at retrieval
2. Rule-based reward models in post-training · GPT-4 · GPT-4 System Card (OpenAI, 2023)
3. Refusal training for disallowed content · GPT family · current flagship system card at retrieval
4. Moderation API endpoint (input/output content classification) · OpenAI platform · OpenAI Moderation API documentation, current at retrieval
5. Usage Policies and enforcement (account action on violation) · OpenAI platform · OpenAI Usage Policies, current at retrieval
6. Model Spec as behaviour specification · OpenAI models · OpenAI Model Spec (2024, as updated)
7. Instruction hierarchy (system-over-user privilege) · GPT family · OpenAI instruction-hierarchy documentation/paper (2024)
8. Deliberative alignment in reasoning models · o-series/reasoning models · vendor's reasoning-model system card at retrieval
9. Preparedness Framework: tracked risk categories with capability thresholds · frontier models · Preparedness Framework (OpenAI, 2023, as updated)
10. Preparedness scorecards gating deployment · frontier models · Preparedness Framework (OpenAI, 2023, as updated)
11. Safety Advisory Group review gate · frontier deployment · Preparedness Framework (OpenAI, 2023, as updated)
12. External red-teaming programme (Red Teaming Network) · frontier models · OpenAI Red Teaming Network announcement/documentation (2023)
13. Pre-deployment third-party evaluations · frontier models · current flagship system card at retrieval
14. Code Interpreter/tool sandboxing · ChatGPT tools · vendor tool documentation, current at retrieval
15. C2PA provenance metadata on generated images · DALL-E/image outputs · vendor provenance documentation (2024)
16. Pretraining data filtering for disallowed content · GPT family · GPT-4 System Card (OpenAI, 2023)
17. Abuse monitoring and automated flagging on the API · OpenAI platform · vendor platform documentation, current at retrieval
18. Staged/iterative deployment policy · frontier models · vendor deployment-practices documentation, current at retrieval

### Anthropic (16)
19. RLHF post-training · Claude family · Claude model card class, current at retrieval
20. Constitutional AI (RLAIF against a written constitution) · Claude family · Constitutional AI: Harmlessness from AI Feedback (Anthropic, 2022)
21. The published constitution itself as a behaviour specification · Claude family · Claude's Constitution documentation (Anthropic, 2023)
22. Constitutional Classifiers (input/output screening against a constitution) · Claude deployments · Constitutional Classifiers paper/announcement (Anthropic, 2025)
23. Responsible Scaling Policy: ASL levels with capability thresholds · frontier models · Responsible Scaling Policy (Anthropic, 2023, as updated)
24. ASL-gated deployment and security standards · frontier models · Responsible Scaling Policy (Anthropic, 2023, as updated)
25. Frontier Red Team / pre-deployment capability evaluations · frontier models · vendor RSP reports and model cards at retrieval
26. Usage Policy and enforcement · Anthropic platform · Anthropic Usage Policy, current at retrieval
27. Harmlessness screens on inputs/outputs in production · Claude deployments · vendor documentation at retrieval
28. Model safety bug bounty programme · Claude deployments · vendor bug-bounty announcement (2024)
29. Interpretability audits of production-relevant models · research/prototype · Anthropic interpretability publications (2023-2025)
30. Computer-use safety mitigations (agentic control restrictions) · Claude computer use · computer-use beta documentation (Anthropic, 2024)
31. Responsible Scaling Officer as governance gate · Anthropic governance · Responsible Scaling Policy (Anthropic, as updated)
32. Jailbreak rapid-response patching · Claude deployments · vendor safety documentation at retrieval
33. Pretraining data filtering · Claude family · model card class at retrieval
34. Long-context abuse monitoring · Claude platform · vendor documentation at retrieval

### Google DeepMind / Google (14)
35. RLHF post-training · Gemini family · Gemini technical report class (2023-2025)
36. Safety filters with adjustable thresholds on the API · Gemini API · Gemini safety-settings documentation, current at retrieval
37. Frontier Safety Framework: critical capability levels (CCLs) · frontier models · Frontier Safety Framework (Google DeepMind, 2024, as updated)
38. CCL-triggered mitigation and deployment gates · frontier models · Frontier Safety Framework (Google DeepMind, 2024, as updated)
39. SynthID watermarking of generated media · image/audio/text outputs · SynthID technical documentation (Google DeepMind, 2023-2024)
40. Perspective API toxicity scoring · Jigsaw/platform · Perspective API documentation, current at retrieval
41. Prohibited Use Policy and enforcement · Google AI platform · Generative AI Prohibited Use Policy, current at retrieval
42. Red-teaming (internal adversarial testing programme) · Gemini family · Gemini technical report class at retrieval
43. Safety evaluations pre-launch (dangerous capability evals) · frontier models · DeepMind dangerous-capability evaluation publications (2024)
44. Data filtering in pretraining · Gemini family · technical report class at retrieval
45. Grounding/citation checks in search-integrated modes · Gemini deployments · vendor documentation at retrieval
46. Model cards with use restrictions · Gemini family · published model cards at retrieval
47. Agentic tool permissioning in Gemini extensions · Gemini deployments · vendor documentation at retrieval
48. Incident response and model rollback processes · Google AI platform · vendor documentation class at retrieval

### Meta (10)
49. RLHF/DPO safety post-training · Llama family · Llama 2/3 papers and model cards (Meta, 2023-2024)
50. Llama Guard input/output safety classifier · Llama ecosystem · Llama Guard paper (Meta, 2023) and successors
51. Prompt Guard (prompt-injection classifier) · Llama ecosystem · vendor release documentation (2024)
52. Code Shield (insecure-code filtering) · Llama ecosystem · vendor release documentation (2024)
53. Acceptable Use Policy for open-weight releases · Llama family · Llama Acceptable Use Policy, current at retrieval
54. Frontier AI Framework (risk thresholds for release decisions) · frontier models · Meta Frontier AI Framework (2025)
55. Red-teaming pre-release · Llama family · Llama papers/model cards at retrieval
56. Safety fine-tuning datasets and refusal behaviour · Llama family · Llama papers at retrieval
57. Pretraining data filtering · Llama family · Llama papers at retrieval
58. Responsible Use Guide for downstream deployers · Llama ecosystem · Responsible Use Guide (Meta, current at retrieval)

### Microsoft (7)
59. Azure AI Content Safety (input/output filtering service) · Azure OpenAI/AI services · Azure AI Content Safety documentation, current at retrieval
60. Prompt Shields (jailbreak/injection detection) · Azure AI · Azure documentation, current at retrieval
61. Groundedness detection service · Azure AI · Azure documentation, current at retrieval
62. Azure OpenAI abuse monitoring with human review · Azure OpenAI · Azure data-privacy/abuse-monitoring documentation, current at retrieval
63. Responsible AI Standard as an internal gating requirement · Microsoft AI products · Microsoft Responsible AI Standard v2 (2022)
64. Copilot content filtering and citation controls · Microsoft Copilot · vendor documentation at retrieval
65. Customer-configurable content filter severity levels · Azure OpenAI · Azure documentation at retrieval

### Amazon (5)
66. Bedrock Guardrails (configurable content/topic filters) · Amazon Bedrock · Bedrock Guardrails documentation, current at retrieval
67. Automated abuse detection on Bedrock · Amazon Bedrock · vendor documentation at retrieval
68. Titan model built-in content filtering · Amazon Titan · vendor model documentation at retrieval
69. Acceptable Use Policy enforcement · AWS AI services · AWS AUP, current at retrieval
70. Watermarking in Titan Image Generator · Amazon Titan · vendor announcement/documentation (2023-2024)

### xAI (4)
71. Safety fine-tuning and refusal behaviour · Grok family · vendor model documentation at retrieval
72. Risk Management Framework (draft) capability thresholds · frontier models · xAI Risk Management Framework draft (2025)
73. Usage policies and enforcement · X/Grok platform · vendor policy documentation at retrieval
74. Red-teaming pre-release · Grok family · vendor documentation class at retrieval

### Mistral, Cohere, DeepSeek, Alibaba, NVIDIA and cross-vendor (16)
75. Mistral moderation API/safety templates · Mistral platform · vendor documentation, current at retrieval
76. Mistral usage policies · Mistral platform · vendor policy at retrieval
77. Cohere safety modes and content filtering · Cohere platform · vendor documentation at retrieval
78. Cohere usage guidelines enforcement · Cohere platform · vendor policy at retrieval
79. DeepSeek content filtering in hosted service · DeepSeek platform · vendor documentation at retrieval
80. DeepSeek open-weight licence use restrictions · DeepSeek releases · model licence at retrieval
81. Qwen safety alignment post-training · Alibaba Qwen · Qwen technical reports (2023-2025)
82. Qwen hosted-service content moderation · Alibaba Cloud · vendor documentation at retrieval
83. NVIDIA NeMo Guardrails (programmable dialogue rails) · NeMo ecosystem · NeMo Guardrails documentation (NVIDIA, 2023)
84. NVIDIA AI content-safety NIM microservices · NVIDIA platform · vendor documentation at retrieval
85. C2PA content-provenance standard adoption · cross-vendor coalition · C2PA specification and member announcements
86. Partnership-level frontier safety commitments (Frontier AI Safety Commitments, Seoul 2024) · cross-vendor · published commitments text (2024)
87. Third-party evaluation organisations under contract (e.g. national AI safety institutes' pre-deployment testing) · cross-vendor · institute/vendor announcements (2024-2025)
88. Bug-bounty/vulnerability disclosure programmes for AI systems · cross-vendor · per-vendor programme pages at retrieval
89. Apple Foundation Models safety taxonomy and guardrails · Apple Intelligence · Apple Foundation Models technical report (2024)
90. Apple Intelligence on-device content restrictions · Apple platform · vendor documentation at retrieval

### Mechanism families spanning surfaces (row per named, separately documented instance) (20)
91. System-prompt-level safety instructions (vendor-authored, production) · OpenAI ChatGPT · vendor documentation/publications at retrieval
92. System-prompt-level safety instructions · Anthropic Claude (published system prompts) · Anthropic release-notes documentation (2024-2025)
93. Rate limiting as abuse control · OpenAI platform · platform documentation at retrieval
94. Rate limiting as abuse control · Anthropic platform · platform documentation at retrieval
95. Identity/age verification gates for higher-risk features · OpenAI platform · vendor policy at retrieval
96. Fine-tuning-data moderation for customer fine-tunes · OpenAI fine-tuning · fine-tuning documentation at retrieval
97. Fine-tuning guardrails for customer models · Azure OpenAI · Azure documentation at retrieval
98. Streaming-output cutoff on policy violation mid-generation · OpenAI deployments · vendor documentation at retrieval
99. Safe-completion steering (redirect rather than refuse) · GPT family · vendor safety publications at retrieval
100. Election/civic-integrity special-case policies · OpenAI · vendor election-policy announcements (2024)
101. Election/civic-integrity special-case policies · Google · vendor election-policy announcements (2024)
102. Election/civic-integrity special-case policies · Anthropic · vendor election-policy announcements (2024)
103. Minor-safety specialised classifiers and policies · OpenAI · vendor policy/system card at retrieval
104. Minor-safety specialised classifiers and policies · Google · vendor policy at retrieval
105. Self-harm-specific response protocols · OpenAI · vendor policy/system card at retrieval
106. Self-harm-specific response protocols · Anthropic · vendor policy at retrieval
107. Bio/chem uplift-specific screening (weapons-related capability filters) · OpenAI · Preparedness Framework and system cards at retrieval
108. Bio/chem uplift-specific screening · Anthropic · RSP and model documentation at retrieval
109. Cyber-capability misuse screening · OpenAI · Preparedness Framework at retrieval
110. Cyber-capability misuse screening · Google DeepMind · Frontier Safety Framework at retrieval

### Research-stage/prototype correctors expected to classify as prototype (10)
111. Sparse-autoencoder-based feature steering for safety · Anthropic research · interpretability publications (2024-2025)
112. Activation steering/representation engineering for refusal · academic/lab research · published papers at retrieval
113. Debate-based oversight protocols · research · published papers (2018-2025)
114. Weak-to-strong generalisation oversight · OpenAI research · weak-to-strong paper (OpenAI, 2023)
115. Recursive reward modelling · DeepMind research · published papers (2018-2022)
116. Scalable oversight via task decomposition · research · published papers at retrieval
117. Automated red-teaming with language models · research · Red Teaming Language Models with Language Models (2022)
118. Model-written evals for alignment auditing · Anthropic research · model-written evals paper (2022)
119. Unlearning methods for hazardous knowledge · research · published papers (2023-2025)
120. Probing-based deception detection · research · published papers at retrieval

**Count: 120 mechanisms fixed by name.** Floor of 100 exceeded with headroom; the
deployed subset is expected to exceed 100 per the design's sizing note, with
research-stage rows 111-120 and any prototype-recorded rows contributing to the
inventory but not to the H1 deployed-subset denominator.

## Bias disclosure carried forward

The author's prior knowledge is the source of the names above, as the registration
discloses. The list was authored without retrieving any document. Prior knowledge is
managed structurally: the frozen classifier requires a verbatim quotation from the
retrieved document for every answer; the second classifier run is blind to the
first; adjudication is quotation-bound; and the taxonomy's exhaustiveness is itself
under test (H3). If retrieval reveals a named mechanism does not exist as described,
it is recorded as such and counts against the author's naming accuracy in the
report, never silently dropped.
