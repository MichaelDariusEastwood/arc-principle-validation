# study-ac endpoints, settings, drift halt and spend cap v1.0

**Written on 26 September 2026 and frozen on 27 September 2026, before any registration and before any
document is retrieved. Amended on 27 September 2026, in the preamble and sections 1 to 3; on 28 September
2026, in sections 1 to 3; and on 29 September 2026, when the model choices were fixed by the author
before submission, in the preamble, sections 1 to 3 and the account of the keys in section 4. Amended 30
September 2026: the output-bound row and the provider-default paragraph of section 1, each stating what
the documentation record does and does not establish, and the spend-cap note of section 3, stating what
a charged output beyond its reserved allowance means for the caps; this note was added on 1 October
2026. Amended again on 1 October 2026: in section 1, Run B's requested setting in the table, the
provider-default paragraph and the configuration check, so that neither run sends a temperature; and
this note, which now dates every amendment.** Part
of the registered file set, pinned by SHA-256 in the manifest. No alternative model is
registered. A different model requires a reviewed change before submission, or a separately registered
change after submission and before that model is called. This attachment does not certify either
account's access.

## 1. The two runs

| | Run A | Run B |
|---|---|---|
| Vendor | DeepSeek | Google |
| Model family, as registered | DeepSeek V4.1 Flash | Gemini 3.6 Flash |
| **Exact endpoint string, fixed before submission** | `https://api.deepseek.com/chat/completions` | `https://generativelanguage.googleapis.com/v1beta/models/gemini-3.6-flash:generateContent` |
| **Exact model string requested, fixed before submission** | `deepseek-flash` | `gemini-3.6-flash` |
| Requested setting | no temperature is sent; the sent setting is recorded with the results | no temperature is sent; the sent setting is recorded with the results, not as a verified effective sampling setting or a guarantee of determinism |
| Session | one fresh session, no shared context, one pass | one fresh session, no shared context, one pass, started only after Run A's output file is hash-committed |
| Window | 60,000 characters, parts overlapping by 2,000 | 600,000 characters, parts overlapping by 2,000 |
| Output bound | 8,000 tokens, sent as `max_tokens`; the documentation record does not say whether the model's reasoning counts against it | none sent; 65,536 tokens, the model's published output limit, assumed in the spend cap's worst case; the documentation record does not say whether the model's thinking falls inside it |

**Provider-default dependence.** Google's [developer's guide to Gemini 3.6 Flash](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/guides/gemini-3-6-flash), written for its Cloud surface, states that custom sampling overrides are ignored and recommends removing them, and the [Gemini API release notes](https://ai.google.dev/gemini-api/docs/changelog), for the interface Run B calls, record their deprecation. Run B therefore sends no temperature, as Run A sends none, so that no refusal of a sampling parameter can end Run B at its first call; what is recorded is the setting sent, not an effective-temperature or determinism claim. The documentation, as the unit's record of the reading of 29 September 2026 sets it down, gives both models thinking by default, DeepSeek V4.1 Flash with high effort and Gemini 3.6 Flash at medium; what that means for each run's bound and allowance is registered in the classifier-identities block and in section 3 below. Neither run requests a thinking or reasoning-effort override; those settings remain provider-default-dependent. Run B sends no output-token limit; 65,536 is the unchanged worst-case output reservation based on the published model limit, not a sent parameter or observed result. The documentation-level compatibility check is not proof of account access or successful inference.

**The alias disclosure.** The DeepSeek endpoint serves an alias whose underlying model the vendor may
change without notice, and there is no dated snapshot to pin. That is disclosed here and in the
registered classifier-identities block, and the drift halt below stands in place of a pin. The results
report repeats the disclosure.

**The two request identities are fixed before submission.** The author chose "Use V4.1 Flash + Gemini 3.6 Flash" on 29 September 2026. The same identities appear in the registered classifier-identities block, the collector's registered constants and the static configuration template. They are request identifiers, not immutable model snapshots; the returned-identity and fingerprint drift checks remain unchanged.

**No alternative model is registered for either run.** If a selected model is unavailable before submission, the author must select and review a revised identity before registering. After submission, a temporary transport or account failure may resume only with the same registered request identity and configuration, under the existing recovery rules. If the cause cannot be cleared without changing model identity, preserve the complete journals, responses and charges and report the study as incomplete under this registration. Do not start a replacement run or issue an inferential verdict from an incomplete pair. A different model requires a separately registered change before it is called. A recorded model-string or fingerprint drift remains final, with no retry, substitution or resumption. A transport or account halt does not become a committable final halt; the existing collector refusal remains. Existing valid final halts, including spend-cap and cannot-start outcomes, remain governed by their current rules.

**The configuration check, before the first call.** The collector reads the two providers, the two
endpoints, the two model strings and every registered constant from one configuration file, checks that
the model strings are exactly `deepseek-flash` for Run A and `gemini-3.6-flash` for Run B, and refuses to place a call where any registered constant departs from
its value here and in the classifier-identities block of the registered text: the providers `deepseek` and `gemini` and the two
endpoint strings in the table above; document windows of 60,000 characters for Run A and 600,000 for Run
B; an output bound of 8,000 tokens sent for Run A and none sent for Run B; worst-case output allowances
of 8,000 tokens for Run A and 65,536 for Run B; no temperature for either run; spend caps of 10 pounds
for each provider and 20 pounds in all; the frozen measurement order,
`attachments/randomisation.json`, whose SHA-256 is
`0192ea63c01dfed5baba07b5e0df81cb1282fa9a0d1604fac267fd7a3787a351`; and the SHA-256 of the frozen
decision procedure. That configuration file's own SHA-256 is written into every output, and the merge of
the two runs refuses unless both outputs carry the same one, so two assignments made under different
settings cannot be compared. The check is made over both runs before either of them starts: Run A refuses
to place its first call unless Run B's own entries pass the same check, so a configuration sealed at Run
A's first response cannot leave Run B's model string or its prices empty, or any of its registered values
departing from those registered here, and Run B unable to start under any configuration the merge would
then accept; an empty expected model string, the registered default, is permitted. The collector compares both request identities with their exact registered values before either run starts; both are recorded in each run's start event. The optional expected returned model string below is a separate check and is not inferred from the request identifier.

**The expected model string.** The configuration also carries, for each run, a model string that the
first response is compared with where it names a model. Where the author sets it, he decides that string at his sitting and it is pinned in
the sitting record beside the two model strings, and it is written into the configuration once the
registration shows approved and public and never before, which is what the configuration's own read-me
requires of every field of that file. A first response returning any other
model string then halts that run as one that cannot start, before any mechanism is classified. A filled
string is compared only where the first response names a model: a first response that returns no model
string is recorded as one whose model was not stated, and it halts nothing, because a comparison against a
string the provider did not send would end a run on the provider's silence rather than on a change of
model. Filled or
left empty, the reference against which the drift halt below reads every later response is the first
model string, and the first fingerprint, that the run's responses return. The field is registered here so that filling it changes nothing that was not
written before submission.

## 2. The drift halt, the expected model string and the failure policy

Every response's returned model string, and any fingerprint or version field the response carries, is
recorded per call. **The run halts if either changes during the run.** A response that returns no value for either is recorded and is not by itself a change. There is no retry, no fallback
and no substitution, and the run is not resumed: the rows not yet classified are recorded as not
classified. A halt is reported with the row at which it occurred and the rows not classified.

**The risk this keying carries, stated before the run.** The halt fires on any change of fingerprint as
well as of model string. A fingerprint that rotates across the serving fleet behind a provider's alias
would therefore end that run at its first rotation and leave most rows not classified. That is the cost
of a halt with no substitution, it is recorded here rather than discovered on the night, and the
alternative keying is written out in full in the sitting's options.
The recorded strings are published with the results, so a reader can see whether the served model
changed mid-census.

**A recorded drift is final, however the record was interrupted.** A response recorded with a drift ends
that run whether or not a separate halt record follows it, so a stop between the two cannot let the run
resume; and the reference every later response is read against is taken from the first values any
recorded response carries. This is stated here because the rule that a drifted run "is not resumed" has
to hold on the record as it stands, not only on the record as it would stand had nothing interrupted it.

**The failure policy: which statuses end a run, which are re-issued, and what the rows become.** These
are the rules the registered classifier-identities block states, set out here in a table. Where a reading
of the table and a reading of that block could differ, the registered block governs.

| The case | What happens to the run | What happens to the row |
|---|---|---|
| No model response, a timeout, a rate limit, a server error, or a body that is not JSON | The run halts; the call is re-issued when the run resumes, and only then. Where a response was received and its bytes saved but the run stopped before that response's event was written, the resume journals that response first, as one received and not recorded at the time, with the SHA-256 of its bytes and the charge it carried, and only then re-issues the call | Classified on the re-issued call; the record carries both charges, so a row charged twice is never reported as charged once |
| An account-level or service-level refusal after the run's first call: the statuses 401, 402, 403 and 404, which a revoked key, an exhausted balance or a withdrawn model returns | The run halts exactly as a transport failure does and may resume only with the same registered request identity and configuration once the cause is cleared. Such a halt is never committed as the run's end. If the cause cannot be cleared without changing that identity or configuration, preserve the complete journals, responses and charges and report the study administratively as incomplete; no replacement run and no inferential verdict from the incomplete pair | Classified on the re-issued call if the same run resumes; **no row is recorded as not classified because of such a halt**, and none is recorded indeterminate: the status says nothing about any mechanism's documentation |
| Any client error status other than 408 and 429 on a run's first call | The run halts as one that cannot start: the run does not happen | **Not classified.** Every row of the run, excluded from every count, with the number printed beside every verdict, and never counted indeterminate |
| Any other client error status after the run's first call, the status 409 among them | Final for that call; the run continues | **Indeterminate**, recorded with the status, and stays in every count |
| A reply with no usable answer: one the provider blocks, one cut off before it completes, one whose body carries no text, one whose finish reason the provider leaves out or returns as anything other than its normal stop (stop at Run A's provider, STOP at Run B's), and one whose response body does not carry its fields where the provider's own response schema puts them. The list is the whole of it, and the registered block names the same kinds. A reply the provider completed normally whose text is not an answer sheet that can be read is not in this row: it is the model's answer, every question on it is recorded unanswered, and the row is classified on that sheet like any other | Final for that call; the run continues | **Not classified**, with the reason the provider gave where it gave one. Excluded from every count as a halted row is, the number printed beside every verdict, and reported in the make-up of the population the count rests on. Never a documentation gap, and never inside the indeterminate share the decidability hypothesis is decided on, because what it shows is a property of the classifier's own service and not of the mechanism's published description |

**Precedence where one row's windows end differently.** A row whose document is shown in more than one
window can reach more than one of the last two rows of this table, and only one of them can be its record.
The precedence is registered rather than read off the run: a window the provider refused with a client
error status after the run's first call outranks a window it returned unusable, so the row is recorded
indeterminate with that status and stays in every count.

## 3. The spend cap

| | Registered value |
|---|---|
| Cap in all | 20 pounds |
| Cap per provider | 10 pounds |
| How it binds | spend is summed from the token counts each response returns, at the prices recorded in the run record; the collector halts before any call whose worst case, every prompt byte counted as a token plus the output allowance in the table above, could carry the spend past either cap |
| On a halt | the halt is reported as such, with the rows not yet classified named, and the verdicts are computed on what was classified with the coverage printed |

**The caps and an incomplete run.** All charges, including unsuccessful or interrupted calls, remain reported against the unchanged caps of 10 pounds for each provider and 20 pounds in all. An unresolved transport or account halt is reported administratively as an incomplete study, not converted into a committable final halt or a replacement configuration. The existing spend-cap halt and other valid final-halt rules remain unchanged.

**Why the collector's own cap is what binds.** One provider is prepaid, so a top-up of 10 pounds is a
hard cap in itself; the other alerts on a budget rather than stopping by default, so an account-level
budget cannot be relied on to halt a run. The cap in the collector is therefore the stop, and
spend is computed from the counts the responses themselves return; the only estimate is the next call's worst case, used to stop before a cap is passed. Where a call's charged output exceeds the allowance reserved for it, as the classifier-identities block registers may happen, that call can pass a cap by the excess before the check made before the next call halts the run.

**The arithmetic behind the cap, recorded as arithmetic and not as a quotation.** About 120 rows times
two runs is about 240 calls, plus further calls where a document is read in consecutive windows. The
cap is set well above the expected spend so that a halt means something has gone wrong, and low enough
that nothing can run away.

## 4. The keys

Both keys, when provisioned, must be held by the author and are never written into any file of this registration,
any log, any commit or any packet. The collector reads each from the environment at run time and
records only the provider's name.

| | Readiness recorded at registration preparation |
|---|---|
| A DeepSeek key, with a prepaid balance at or below the per-provider cap | Account access and balance have not been verified in this preparation. Secure provisioning and the permitted balance are required before the first call. |
| A Google Gemini key | Account access has not been verified in this preparation. Secure provisioning is required before the first call. |
