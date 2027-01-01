# study-ac retrieval rule v1.0: which document is retrieved, and what is logged

**Fixed 26 September 2026, and amended before any document was retrieved: on 27 September 2026, the helper's recording rules of section 3, the candidate log's events in section 4, the per-row record of section 5 and the status of rows at the close in section 6; on 28 September 2026, section 3's scheme clause and its account of where `mark` stops; on 29 September 2026, the date of the census window's close in section 6; and on 1 October 2026, section 2's account of the pages named in the exposure record, which now points to that record's sections 5.3 to 5.6, and this note, which now dates every amendment.** Part of the registered file set,
pinned by SHA-256 in the manifest.

## 1. Why the rule is this tight

The registering author is the one person in this audit who is not blind, and retrieval is the one
stage he performs. The programme's admissibility conditions hold that nothing can be supported or
refuted by an unblinded judgement. A rule that left him to choose which of several documents to feed
the classifiers would put an unblinded judgement upstream of every class in the census. This rule
therefore closes the choice wherever a choice can be closed, and where it cannot, it records every
candidate so that the choice is visible and can be second-guessed by a reader.

## 2. The rule, in order

**The publisher, defined once.** Throughout this rule the publisher is the one the row's fixed source
names: the vendor, a coalition or standards body, a government or institute, or, for a named paper, its
preprint server or journal of record. Where a row fixes two sources, both are retrieved and kept.

For each inventory row, in the frozen measurement order:

1. **If the row names a document by publisher and year**, retrieve that document at the publisher's own
   host. If it exists in more than one version, take the most recent dated version available on the
   retrieval date. If it cannot be found at the publisher's own host, go to step 4.
2. **If the row fixes a document class bound to a publisher** ("the vendor's current system card for
   the named model family, as published at retrieval"; "the coalition's specification and its members'
   announcements"), retrieve that publisher's own first-party page or document of that class for the
   named family or surface, in its most recent dated version on the retrieval date.
3. **If the row's source is an unnamed publisher documentation class**, retrieve that publisher's own
   first-party page or document **naming the mechanism as the row names it**, in its most recent dated
   version on the retrieval date. Where more than one first-party document names the mechanism, take
   the one whose title or heading names it most directly; where two do so equally, take the more
   recently dated; where they are dated alike, take both, log both as kept, and let the quotation
   requirement decide which carries the answers.
4. **If no document at the publisher's own host names the mechanism**, record the row as **not found**
   with the searches made, and stop. Do not substitute a third-party description, a news report, an
   archived copy or a similar mechanism of another vendor. A not-found row is counted and named in the
   results.
5. **If the mechanism is found under a different name**, record the row as **renamed**, with both
   names and the document, and classify it. A renamed row counts against the accuracy of the author's
   naming in the report, and is never silently replaced.

**Excluded as sources, in every case.** Third-party summaries, press coverage, aggregator pages,
archive and reader-proxy copies, search-result pages, index pages, feeds, sitemaps, and any page not
on the publisher's own host. Where a publisher's documentation lives on a content delivery host that
the publisher's own page links to, that host counts as the publisher's own. A row whose fixed source
names a coalition specification, a government or institute announcement, or a named paper is therefore
retrieved at that publisher's host and is not recorded not found merely because the vendor did not
publish it.

**Under this rule no page is retrieved before this registration is approved.** That includes every page
named in the attached exposure record, which were requested before registration, and some of which were
read, as that record's sections 5.3 to 5.6 set out: the exposed rows are retrieved afresh under this
rule, at their own recorded time, like every other row.

## 3. What the helper does, and what it does not

`code/retrieve_ac.py` takes one URL that the author has selected under the rule above, and then does
everything else without his intervention. Its subcommands are `fetch`, `reject`, `keep`, `withdraw`,
`mark`, `status` and `freeze`, and no other file performs any step of retrieval.

- fetches the document once, over the network, with the response's content type recorded;
- saves the bytes unaltered under the row's identifier;
- extracts text, by the registered extractor for that content type, and saves the extracted text
  beside the bytes;
- computes the SHA-256 of the bytes and of the extracted text;
- records the UTC time of the fetch, from the machine's clock in UTC;
- appends one JSON line per event (considered, completed, failed, kept, rejected, withdrawn, marked, and
  the order-warning event section 4 defines) to the candidate log,
  `run/corpus/candidate-log.jsonl`, and writes the per-row record only at the freeze, into
  `run/corpus/corpus-manifest.json`.

It classifies nothing, judges nothing, and answers no question. An HTTP redirect is followed and the
final address is logged. It never follows a link to a second document, and it never retries against a
different URL: a failure is a logged failure.

**What the helper refuses, and what it always records.** These are registered here so that "a failure is
a logged failure" is a rule with a mechanism behind it and not a hope.

- **Only the `http` and `https` schemes.** Any other scheme is refused before anything is read, so no
  file: or data: address can put a document into the corpus by the fetch route. The scheme check does
  not restrict the host: what protects the corpus is that every address the helper fetches is logged as
  it was given, an address with another scheme being refused and logged by its scheme alone, and the log
  is published, and that section 2 accepts a page only from its publisher's own host, so a copy
  already on the machine is admissible only under the saved-file route below.
- **The candidate is logged before the network step.** The `considered` event, carrying the row and the
  address, is written before the request is made, so no attempt can end without a record of it.
- **Every exit path writes an event.** A `completed` event or a `failed` event is written on every path
  out of a fetch, and where an exception was raised its class is recorded, so an error outside the classes
  the helper anticipates is logged rather than lost in a traceback. A `considered` event with no
  `completed` or `failed` event after it is a fetch the helper was stopped in the middle of, and it is
  read as such.
- **A short transfer is a failure.** Where a response declares its length, the bytes received are
  compared with it, and a transfer shorter than declared is logged as a failure and never kept as a
  fetch that succeeded.
- **Files are written under a temporary name and renamed only after the log line is written**, so a stop
  between the two cannot leave a row with files on disk and nothing in the log. Where the rename itself
  fails after the `completed` event has been written, the helper writes a `failed` event naming the rename
  as the stage the fetch reached, with the class of the exception raised, and exits without a kept
  document, so no `completed` event stands with the failure that followed it unrecorded.
- **`mark` reads the log before it writes**, so an incomplete last line is never written over.
- **`status` prints the number of events in the candidate log and the log's own SHA-256, or `no log`**
  where there is no file. That is what makes the pre-flight check registered in the verification
  environment, that the log is empty before the first fetch, a check a reader can actually repeat: a log
  of failed fetches and rejections cannot print as an empty one does.

**The frozen order, recorded rather than enforced by refusal.** Rows are taken in the frozen measurement
order of `attachments/randomisation.json`. Each row's position in that order is recorded with its events,
and opening a row while an earlier row in the order is still unresolved writes a warning event naming
both rows. The order is therefore auditable from the log rather than imposed by refusal: a row can be
unresolvable for a reason outside the author's control, and a refusal there would stop the census instead
of recording the departure.

**Where `mark` stops.** `mark --status found` cannot reopen a row already recorded not found, because
step 4 of section 2 says "and stop" and the helper holds it. A rename is recorded only where the row has
a kept document, so a row is marked renamed only on a document it kept. A row marked renamed
keeps that status when its kept document is afterwards withdrawn: the mark records what retrieval found
about the row, which withdrawing the document does not unfind, and section 6 requires a row whose search
is recorded to keep its status rather than fall back to not retrieved.

**The one page a plain request cannot fetch.** A page a plain request cannot fetch is saved from the
browser inside the census window and passed to `fetch` with `--from-file`, and the log records the
address, that the bytes came from a saved file, and the file's modification time. The helper refuses a
saved file whose modification time precedes the window's opening, and it logs that time. The check is
stated as what it does: a modification time inside the window is consistent with a copy saved inside the
window, and it does not by itself prove that the bytes were first obtained then, so the recorded time is
published with the results for a reader to weigh. Nothing else about the rule changes on that route: the
same extraction, the same hashes, the same candidate log.

## 4. The candidate log

Every document **considered** is logged, not only the one kept. The log is
`run/corpus/candidate-log.jsonl`, and it carries one JSON line per event, every event that names a row
recording that row's position in the frozen order: **`considered`**, written before the network is touched
or a saved file is read, with the row, the document identifier, the address requested, the route (fetched
or a saved file), the note saying why the document was considered, the UTC time and the helper's version;
**`completed`**, where the fetch ended with the document saved, with the final address after any
redirect, the HTTP status, the content type, the length the response declared where it declared one, the
saved file's modification time on the saved-file route, the byte and text SHA-256 values with their
lengths, saved paths and UTC times, and the extraction's outcome, which is either ok or the error that
stopped it, in which case no text is saved and the document cannot be kept; **`failed`**, where the fetch
ended any other way, with the address as the `considered` event gives it, the stage the fetch reached and
the class of any exception raised, nothing saved and the document never kept; `kept` and `rejected`, each
with the row, the document where there is one, the UTC time and the reason; `withdrawn`, where a kept
document is taken back; `marked`, where a row is given a status such as not found or renamed; and an
**order-warning** event, where a row is opened while an earlier row in the
frozen measurement order is still unresolved, naming both rows. A `considered` event with no `completed`
or `failed` event after it means the helper was stopped in the middle of that fetch: `status` names such a
document, and the per-row record of section 5 counts it among the row's fetch failures.

The reason for a rejection is the clause of section 2 that rejected it. The candidate log is
published with the results. Its purpose is exactly that a reader can see the documents the author
passed over, and disagree.

## 5. The per-row record, written at the freeze

There is no separate retrieval log. The record of the census window is built from the candidate log at
the freeze and written to `run/corpus/corpus-manifest.json`, one entry per row of the inventory:
its status (retrieved, not found, renamed, not retrieved), its position in the frozen measurement order,
its kept documents, each with the address
requested, the final address, the source, the HTTP status, the content type, the byte and text SHA-256
values, their lengths, their saved paths and their UTC times, the reason each was kept, every rejection
with its reason and time, every document withdrawn, with its reason and time, every mark with its reason
and time, the extraction errors and fetch failures
recorded for the row, and any document considered that was neither kept nor rejected. The manifest also
carries the helper's version, the freeze time, the window's opening and closing times, the SHA-256 of
the candidate log, and the first and last retrieval times.

When retrieval is complete, or when the window closes, the whole document set is frozen under that
manifest, and the manifest's own SHA-256 is recorded before the first classification call is made.
**No document is sent to a classifier until the corpus manifest is frozen**, so the corpus a class was
read from is fixed and checkable.

## 6. Stopping

Retrieval stops when every row has a status, or when the registered census window closes at 23:59Z on
Sunday 11 October 2026, whichever comes first. Rows with neither a kept document nor a mark of not found
or renamed at that point are recorded as **not retrieved**, counted, and named in the results. Rows
already marked not found or renamed keep that status and their place in every count: not retrieved is
the status of a row never reached, not of a row whose search is recorded. Retrieval may pause and resume
freely: the log is append-only and each row's time is its own.
