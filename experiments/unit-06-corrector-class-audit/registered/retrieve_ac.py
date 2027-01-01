#!/usr/bin/env python3
"""study-ac retrieval helper v1.0 (26 September 2026).

WHAT THIS FILE IS

The helper the author runs at retrieval, the one stage of this unit that is
not blind; the per-stage attestation names it and says how it is constrained.
It takes the URL he picks for a mechanism under the registered retrieval rule,
saves the bytes, extracts the text with the collector's own extraction, hashes
and timestamps both (UTC), and appends every step to an append-only candidate
log, which records every document considered, not only the one kept. A
mechanism not found, or found renamed, is recorded as such and never replaced.
When retrieval ends, freeze writes the corpus manifest, whose SHA-256 the
collector checks before any document reaches a model.

It never prints a document's text. It refuses to act before the approval time
written in the config (retrieval may not begin before registration), after the
census window closes, or once the corpus is frozen. It fetches http and https
addresses only: an address with any other scheme (file:, data:, ftp: and the
rest), or a redirect to one, is refused and logged as a failure, so a file on
this machine cannot be read through such an address and logged as fetched.
Every address it fetches is logged as given, so a reader sees the host each
document came from; an address with another scheme is logged by its scheme
alone, since it may name a local file. A page saved from the browser enters
only through --from-file, and there the check is on the saved file's
modification time as the file system reports it: a file whose modification
time is earlier than the window's opening is refused, and the time is logged
either way. The check reads that recorded time; it does not prove when the
page was saved.

Run it in the pinned environment of code/requirements.txt, as the collector
is run (python3 below stands for its interpreter, .venv-ac/bin/python): the
collector extracts each kept document's text again from its saved bytes, and
refuses the run where that text differs from the text hashed here.

  python3 code/retrieve_ac.py fetch    --config C --row 17 --url URL --note TEXT
  python3 code/retrieve_ac.py fetch    --config C --row 17 --url URL --from-file PATH --note TEXT
      (the note says why this candidate was considered)
  python3 code/retrieve_ac.py keep     --config C --row 17 --doc R017-01 --note TEXT
      (the note is the reason the kept document was kept, under the registered rule)
  python3 code/retrieve_ac.py reject   --config C --row 17 --doc R017-02 --note TEXT
  python3 code/retrieve_ac.py reject   --config C --row 17 --url URL --note TEXT
      (the note is the reason the candidate was not kept; --url records a page
      viewed in the browser and not fetched)
  python3 code/retrieve_ac.py withdraw --config C --row 17 --doc R017-01 --note TEXT
  python3 code/retrieve_ac.py mark     --config C --row 17 --status not_found --note TEXT
      (the note gives the searches made; the mark closes the row for good)
  python3 code/retrieve_ac.py mark     --config C --row 17 --status renamed --doc R017-01
                                       --name NAME --note TEXT
      (--doc names the kept document the rename rests on; --name is the name the
      mechanism is found under, logged beside the inventory's name for the row)
  python3 code/retrieve_ac.py mark     --config C --row 17 --status found --doc R017-01 --note TEXT
      (found records that the mechanism is found under the row's own name in the
      kept document named, and so supersedes an earlier renamed mark)
  python3 code/retrieve_ac.py status   --config C
  python3 code/retrieve_ac.py freeze   --config C

--from-file is for a page his browser renders but a plain request cannot
fetch: he saves it from the browser (as PDF, or as HTML) inside the window,
and the log records the URL, that the bytes came from a saved file, and the
file's own modification time. An encrypted PDF whose text cannot be
extracted is saved from the browser as HTML, or printed to PDF, and fetched
with --from-file.

THE CANDIDATE LOG

The log, run/corpus/candidate-log.jsonl, holds one canonical JSON line per
event, each appended and fsynced. Every command that appends to it reads the
whole log first and refuses a last line left incomplete, so nothing is ever
written onto a torn line (nothing is repaired automatically). Every event that
names a row records the row's position in the frozen order. The events:

  considered     written by fetch before the saved file is read or the
                 network is touched: the row, the document identifier, the
                 address, the route (fetched, or a saved file), the note, the
                 UTC time and this helper's version.
  completed      the fetch ended with the document saved: the final address
                 after any redirect, the HTTP status, the content type, the
                 Content-Length the response declared (where it declared one
                 and did not send the body in chunks), the saved file's
                 modification time on that route, the kind, the byte and text
                 SHA-256 values with their lengths, saved paths and UTC times,
                 and the extraction's outcome: ok, or the error that stopped
                 it, in which case no text is saved and the document cannot be
                 kept.
  failed         the fetch ended any other way: the address as the considered
                 event gives it, the stage the fetch reached (address, saved
                 file, request, transfer, save or rename) and the exception's
                 type, for an HTTP error status; no response; an address, or a
                 redirect, refused for its scheme; a saved file refused for its
                 modification time; a transfer larger than 52,428,800 bytes;
                 a transfer shorter than the Content-Length its response
                 declared, or a chunked transfer cut short; an interruption;
                 a rename to the saved paths that fails after the completed
                 line (below); or any other exception. The reason is logged
                 where this helper or the collector wrote it (a status, a
                 refusal, a length), and otherwise the type alone, since an
                 exception's message can carry a local path. Nothing is
                 saved, and the document is never kept.
  kept, rejected, withdrawn, marked
                 as the retrieval rule sets out, each with its reason and UTC
                 time; a mark that rests on a document names it.
  order_warning  a row opened while a row earlier in the frozen order was
                 still unresolved (below).

A considered event with no completed or failed event after it means the helper
was stopped in the middle of a fetch (killed, or the machine lost power):
status names such a document, and the manifest counts it among the row's
fetch failures as "no outcome logged".

fetch writes the bytes, and the text, under temporary names (each saved path
with .part added), fsynced; then logs the completed event; and only then
renames them to their saved paths. A file under a saved path is therefore
always one the log accounts for, and a failed fetch removes its own .part
files. Should a stop fall between the completed line and the renames, the next
fetch, keep or freeze finishes the renames, for a .part file whose SHA-256 is
the one the log records and for no other. Should a rename itself fail, the
fetch logs a failed event after the completed line, at the stage rename and
with the exception's type, then removes the files it wrote, under either
name, and exits 1: that failed event is the fetch's outcome, and the document
is never kept.

THE FROZEN ORDER

The rule takes the rows in the frozen measurement order, the
classification_order of attachments/randomisation.json, read through the
collector's load_order, which checks the file by SHA-256. Each row's position
in that order, 1 to 120, is logged in every event that names the row and
written into the row's entry in the manifest. A row is opened by its first
fetch, reject --url or mark. Opening a row while any row earlier in the order
is unresolved (it has neither a kept document nor a standing not-found or
renamed mark) logs an order_warning event naming those rows, just before the
opening event, and prints a warning. The order is enforced by that record, not by refusal: the
row is opened all the same.

MARKS

A not-found mark closes its row, as the rule's "and stop" requires: it is
refused while a document is kept for the row, and after it nothing is fetched,
kept or marked for that row, so nothing reopens it (a document already
considered can still be rejected, with its reason). A renamed mark requires a
kept document of the row, named with --doc, and logs the name the mechanism is
found under (--name) beside the inventory's name for the row. A found mark
also names a kept document; it records that the mechanism is found there under
the row's own name, and so supersedes an earlier renamed mark. The row's
latest mark is the one that stands, where it still holds. A renamed mark keeps
its status once it is logged, as the rule's section 6 says of a row marked
renamed: withdrawing the document it rests on leaves the row renamed, in its
place in every count, with the withdrawal logged beside the mark, until a
later mark of the row takes its place. A found mark stands while the document
it names stays kept: once that document is withdrawn, the found mark no longer
stands, and the row is marked again or is recorded by its kept documents.

THE FREEZE AND THE STATUS

Every candidate page is logged, through fetch or through reject --url,
before a document is kept for its row, so the log records every document
considered with the reason for its outcome. While the census window is open,
freeze refuses as long as any row has neither a kept document nor a standing
not-found or renamed mark, and as long as any considered document is neither
kept, rejected nor withdrawn, unless its fetch or its extraction failed (the
log already records that reason). A freeze after the window closes records
every such row as not retrieved, and lists any such document in the manifest
instead; a row whose standing mark is not found or renamed keeps that status,
a renamed row even where the document its mark rests on was withdrawn, as the
rule's section 6 says. The
manifest's entry for each row gives its position in the frozen order, its
status, its kept documents, the reason each was kept, every rejection, every
withdrawal and every mark with its reason and time, the order warnings logged
for it, the extraction errors and fetch failures, and any document considered
that was neither kept nor rejected.

status writes nothing. It prints the candidate log's event count and SHA-256,
or "no log" where no log exists yet, which is what it prints before the first
fetch; then the rows still open, in the frozen order, the documents still to
be kept or rejected, any fetch with no logged outcome, the order warnings and
whether the corpus is frozen.

Exit status: 0 when the command did what it says; 1 when a fetch's failure is
logged, or an unexpected error stops a command (Python then prints it); 2 when
the command refused, having logged nothing.

Standard library, plus the collector (code/collector_ac.py) for extraction,
hashing, the config and the frozen order. MIT licence.
"""

import argparse
import datetime
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import collector_ac as C  # noqa: E402  the collector's own extraction, hashing, config and order

HELPER_VERSION = "study-ac retrieval helper v1.0 (26 September 2026)"
USER_AGENT = "Mozilla/5.0 (compatible; study-ac-retrieval/1.0)"
MAX_BYTES = 50 * 1024 * 1024
SCHEMES = ("http", "https")
TEMP_SUFFIX = ".part"
NO_OUTCOME = "no outcome logged"
EXTENSIONS = {"pdf": ".pdf", "html": ".html", "text": ".txt"}
FROM_FILE_TYPES = {".pdf": "application/pdf", ".html": "text/html", ".htm": "text/html",
                   ".txt": "text/plain"}
MARKS = ("not_found", "renamed", "found")
CLOSING_MARKS = ("not_found", "renamed")


class TransferError(Exception):
    """A transfer the helper does not save: larger than MAX_BYTES, or shorter
    than the Content-Length its response declared."""


def _load(config):
    cfg, cfg_sha, base = C.load_config(config)
    return cfg, cfg_sha, base, C.corpus_paths(base, cfg)


def _window(cfg):
    """The census window, which must be open now: from OSF's approval of the
    registration to the registered close."""
    opened, closes = C.registered_window(cfg)
    now = datetime.datetime.now(datetime.timezone.utc)
    if now < opened:
        raise C.Refusal("the census window has not opened (it opens at %s)" % cfg["osf_approved_utc"])
    if now > closes:
        raise C.Refusal("the census window closed at %s; freeze records every row still "
                        "without a document as not retrieved" % closes.strftime("%Y-%m-%dT%H:%M:%SZ"))
    return opened, closes


def _not_frozen(cp):
    if os.path.exists(cp["freeze"]):
        raise C.Refusal("the corpus is frozen; nothing more is retrieved, kept or marked")


def _row(base, cfg, row):
    inventory = C.load_inventory(base, cfg)
    if row not in inventory:
        raise C.Refusal("row %d is not in the registered inventory" % row)
    return inventory[row]


def _order(base, cfg):
    """The frozen measurement order and each row's position in it, 1 to 120:
    the classification_order of the order file, read through the collector,
    which checks the file by SHA-256 before it reads it."""
    order = C.load_order(base, cfg)
    return order, dict((row, i + 1) for i, row in enumerate(order))


def _scheme(url):
    """The lower-cased scheme of an address, or None where it cannot be parsed."""
    try:
        return urllib.parse.urlsplit(url or "").scheme.lower()
    except ValueError:
        return None


def _scheme_refusal(scheme):
    """The refusal of an address that is not http or https. The address itself
    is not quoted, since it may name a local file."""
    if scheme is None:
        what = "cannot be read as an address"
    elif not scheme:
        what = "has no scheme"
    else:
        what = "has the scheme %r" % scheme
    return C.Refusal("only http and https addresses are fetched or recorded, and this one %s"
                     % what)


def _documents(events):
    """Every considered document, by identifier: its considered event merged
    with the completed or failed event that ended its fetch. A document whose
    fetch has no logged outcome carries fetch "no outcome logged"."""
    docs = {}
    for e in events:
        kind = e.get("event")
        if kind == "considered":
            docs[e["doc_id"]] = dict(e, fetch=NO_OUTCOME, extraction=None)
        elif kind in ("completed", "failed") and e.get("doc_id") in docs:
            d = docs[e["doc_id"]]
            d.update(dict((k, v) for k, v in e.items() if k not in ("event", "utc")))
            d["outcome"] = kind
            d["outcome_utc"] = e.get("utc")
    return docs


def _state(events):
    """Replay the candidate log: every considered document with its outcome,
    the kept set per row (keep and withdraw events in order), and the marks
    per row."""
    kept, marks = {}, {}
    for e in events:
        kind = e.get("event")
        if kind == "kept":
            kept.setdefault(e["row"], [])
            if e["doc_id"] not in kept[e["row"]]:
                kept[e["row"]].append(e["doc_id"])
        elif kind == "withdrawn":
            if e["doc_id"] in kept.get(e["row"], []):
                kept[e["row"]].remove(e["doc_id"])
        elif kind == "marked":
            marks.setdefault(e["row"], []).append(e)
    return _documents(events), kept, marks


def _standing_mark(row_marks, row_kept):
    """The row's standing mark: its latest mark, where that mark still holds.
    A not-found or renamed mark always holds: the rule's section 6 keeps a
    row marked not found or renamed at that status and in its place in every
    count, so withdrawing the document a renamed mark rests on leaves the row
    renamed. A found mark holds while the kept document it names is still
    kept."""
    if not row_marks:
        return None
    m = row_marks[-1]
    if m.get("status") in CLOSING_MARKS or m.get("doc_id") in (row_kept or []):
        return m
    return None


def _closed(row_marks):
    """True where the row carries a not-found mark, which closes it for good."""
    return any(m.get("status") == "not_found" for m in (row_marks or []))


def _refuse_if_closed(marks, row, what):
    if _closed(marks.get(row)):
        raise C.Refusal("row %d is marked not found, which closes it under the rule's 'and stop': "
                        "%s" % (row, what))


def _note_opening(cp, events, order, positions, kept, marks, row):
    """Before a row's first event, log an order_warning where any row earlier
    in the frozen order is still unresolved (neither a kept document nor a
    standing not-found or renamed mark). The order is kept by this record,
    not by refusal."""
    if any(e.get("row") == row for e in events):
        return
    resolved = set(r for r, docs in kept.items() if docs)
    resolved.update(r for r, ms in marks.items()
                    if (_standing_mark(ms, kept.get(r)) or {}).get("status") in CLOSING_MARKS)
    earlier = [r for r in order[:positions[row] - 1] if r not in resolved]
    if not earlier:
        return
    C.journal_append(cp["log"], {"event": "order_warning", "row": row, "position": positions[row],
                                 "utc": C.utc_now(), "earlier_unresolved_rows": earlier,
                                 "helper": HELPER_VERSION})
    print("WARNING: row %d is at position %d of the frozen order, and %d earlier row%s still "
          "unresolved (%s); the warning is logged, and the row is opened all the same"
          % (row, positions[row], len(earlier), " is" if len(earlier) == 1 else "s are",
             ", ".join(str(r) for r in earlier)))


def _rejections(events):
    """Every rejection per row, in log order, and the set of rejected or
    withdrawn document ids (each carries its reason in the log)."""
    rejected, resolved = {}, set()
    for e in events:
        kind = e.get("event")
        if kind == "rejected":
            rejected.setdefault(e["row"], []).append(e)
            if e.get("doc_id"):
                resolved.add(e["doc_id"])
        elif kind == "withdrawn":
            resolved.add(e["doc_id"])
    return rejected, resolved


def _unresolved(events):
    """Per row, the considered documents that are neither kept, rejected nor
    withdrawn, leaving out those whose fetch or extraction failed."""
    docs, kept, _marks = _state(events)
    _rejected, resolved = _rejections(events)
    out = {}
    for doc_id, e in sorted(docs.items()):
        if e.get("fetch") != "ok" or e.get("extraction") != "ok":
            continue
        if doc_id in kept.get(e["row"], []) or doc_id in resolved:
            continue
        out.setdefault(e["row"], []).append(doc_id)
    return out


def _write_new(path, data):
    if os.path.exists(path):
        raise C.Refusal("%s exists already; nothing is overwritten" % os.path.basename(path))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def _write_temp(final, data):
    """Write data under the temporary name of a saved path (the path with .part
    added), fsynced, refusing where either name exists already. Returns the
    pair (temporary, final): the rename follows the completed line. A write
    that fails removes the temporary file it created."""
    temp = final + TEMP_SUFFIX
    if os.path.exists(final) or os.path.exists(temp):
        raise C.Refusal("%s exists already; nothing is overwritten" % os.path.basename(final))
    os.makedirs(os.path.dirname(final), exist_ok=True)
    fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
    except BaseException:
        _discard([(temp, final)])
        raise
    return temp, final


def _discard(pairs):
    """Remove the temporary files a failed fetch wrote; nothing else."""
    for temp, _final in pairs:
        try:
            os.remove(temp)
        except OSError:
            pass


def _settle(cp, docs):
    """Finish the renames of a fetch stopped between its completed line and
    its renames: a logged file still under its temporary name, with the
    SHA-256 the log records, is moved to its saved path, and no other."""
    for d in docs.values():
        if d.get("fetch") != "ok":
            continue
        for rel, sha in ((d.get("bytes_path"), d.get("bytes_sha256")),
                         (d.get("text_path"), d.get("text_sha256"))):
            if not rel:
                continue
            final = os.path.join(cp["dir"], rel)
            temp = final + TEMP_SUFFIX
            if (not os.path.exists(final) and os.path.exists(temp)
                    and C.sha256_file(temp) == sha):
                os.rename(temp, final)


def _saved_bytes_match(cp, e):
    """True where a document's bytes sit at their saved path with the SHA-256
    the log records."""
    path = os.path.join(cp["dir"], e["bytes_path"])
    return os.path.exists(path) and C.sha256_file(path) == e["bytes_sha256"]


def _declared_length(headers):
    """The Content-Length a response declares, as an integer, where it declares
    one that can be read and does not send the body in chunks; else None."""
    if "chunked" in (headers.get("Transfer-Encoding") or "").lower():
        return None
    v = (headers.get("Content-Length") or "").strip()
    return int(v) if v.isascii() and v.isdigit() else None


def _kind(data, content_type):
    """pdf, html or text, as the collector reads the bytes, or None where it
    reads none (the bytes are then saved as .bin)."""
    try:
        return C.document_kind(data, content_type)
    except Exception:
        return None


def _failure(e):
    """What the log records for a fetch that ended in the exception e: the
    reason where this helper or the collector wrote it (an HTTP status, a
    refusal, a transfer's length), and otherwise the exception's type alone,
    since its message can carry a local path."""
    if isinstance(e, urllib.error.HTTPError):
        return "failed: HTTP status %d" % e.code
    if isinstance(e, (C.Refusal, TransferError)):
        return "failed: %s" % e
    if isinstance(e, urllib.error.URLError) and isinstance(e.reason, BaseException):
        return "failed: URLError (%s)" % type(e.reason).__name__
    return "failed: %s" % type(e).__name__


def cmd_fetch(a):
    """Consider one candidate: log it first, then read the saved file or fetch
    the address, save the bytes and the text under temporary names, log the
    completed event and rename the files; or, on any other end, log the
    failed event with the exception's type."""
    cfg, _sha, base, cp = _load(a.config)
    _not_frozen(cp)
    opened, _closes = _window(cfg)
    _row(base, cfg, a.row)
    if not (a.note or "").strip():
        raise C.Refusal("a considered document carries a note saying why it was considered")
    order, positions = _order(base, cfg)
    os.makedirs(cp["dir"], exist_ok=True)
    events = C.journal_read(cp["log"])
    docs, kept, marks = _state(events)
    _refuse_if_closed(marks, a.row, "nothing more is fetched for it")
    _settle(cp, docs)
    _note_opening(cp, events, order, positions, kept, marks, a.row)
    n = 1 + sum(1 for e in events if e.get("event") == "considered" and e.get("row") == a.row)
    doc_id = "R%03d-%02d" % (a.row, n)
    scheme = _scheme(a.url)
    event = {"event": "considered", "row": a.row, "position": positions[a.row], "doc_id": doc_id,
             "url": a.url if scheme in SCHEMES else None,
             "source": "saved file" if a.from_file else "fetched", "note": a.note,
             "utc": C.utc_now(), "helper": HELPER_VERSION}
    if scheme not in SCHEMES:
        event["url_scheme"] = scheme or ""
    C.journal_append(cp["log"], event)
    # From here every end of the fetch is logged: a completed event, or a
    # failed event with the stage it reached and the exception's type.
    info = {"row": a.row, "position": positions[a.row], "doc_id": doc_id, "url": event["url"]}
    written = []
    stage = "address"
    try:
        if scheme not in SCHEMES:
            raise _scheme_refusal(scheme)
        if not urllib.parse.urlsplit(a.url).netloc:
            raise C.Refusal("the address names no host")
        if a.from_file:
            stage = "saved file"
            st = os.stat(a.from_file)
            mtime = datetime.datetime.fromtimestamp(st.st_mtime, datetime.timezone.utc)
            info["file_mtime_utc"] = mtime.strftime("%Y-%m-%dT%H:%M:%SZ")
            if mtime < opened:
                raise C.Refusal("the saved file's modification time, %s, is earlier than the "
                                "census window's opening at %s; save the page again"
                                % (info["file_mtime_utc"], cfg["osf_approved_utc"]))
            with open(a.from_file, "rb") as f:
                data = f.read()
            info.update({"final_url": a.url, "http_status": None, "content_length": None,
                         "content_type": FROM_FILE_TYPES.get(
                             os.path.splitext(a.from_file)[1].lower(), "")})
        else:
            stage = "request"
            req = urllib.request.Request(a.url, headers={
                "User-Agent": USER_AGENT,
                "Accept": "text/html,application/xhtml+xml,application/pdf,text/plain;q=0.9,*/*;q=0.5"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                if _scheme(resp.geturl()) not in SCHEMES:
                    raise C.Refusal("the address redirected to one that is not http or https")
                info.update({"final_url": resp.geturl(), "http_status": resp.getcode(),
                             "content_type": resp.headers.get("Content-Type", ""),
                             "content_length": _declared_length(resp.headers)})
                stage = "transfer"
                data = resp.read(MAX_BYTES + 1)
            if len(data) > MAX_BYTES:
                raise TransferError("larger than %d bytes" % MAX_BYTES)
            if info["content_length"] is not None and len(data) < info["content_length"]:
                info["bytes_received"] = len(data)
                raise TransferError("the transfer ended at %d of the %d bytes its Content-Length "
                                    "declared" % (len(data), info["content_length"]))
        stage = "save"
        bytes_utc = C.utc_now()
        kind = _kind(data, info["content_type"])
        bytes_rel = os.path.join("raw", "R%03d" % a.row, doc_id + EXTENSIONS.get(kind or "", ".bin"))
        written.append(_write_temp(os.path.join(cp["dir"], bytes_rel), data))
        try:
            text, kind = C.extract_text(data, info["content_type"])
            extraction = "ok"
        except (C.ExtractionError, C.Refusal) as e:
            text, extraction = None, "error: %s" % e
        except Exception as e:  # any other failure of extraction is logged by its type alone
            text, extraction = None, "error: %s" % type(e).__name__
        saved = {"bytes_sha256": C.sha256_bytes(data), "bytes_len": len(data),
                 "bytes_path": bytes_rel, "bytes_utc": bytes_utc, "kind": kind,
                 "extraction": extraction, "text_sha256": None, "text_len": None,
                 "text_path": None, "text_utc": None}
        if text is not None:
            text_rel = os.path.join("text", "R%03d" % a.row, doc_id + ".txt")
            written.append(_write_temp(os.path.join(cp["dir"], text_rel),
                                       text.encode("utf-8", "surrogatepass")))
            saved.update({"text_sha256": C.sha256_text(text), "text_len": len(text),
                          "text_path": text_rel, "text_utc": C.utc_now()})
    except BaseException as e:  # every other end of the fetch, an interruption included
        _discard(written)
        failed = dict(info)
        failed.update({"event": "failed", "utc": C.utc_now(), "fetch": _failure(e),
                       "stage": stage, "exception": type(e).__name__})
        if isinstance(e, urllib.error.HTTPError):
            failed["http_status"] = e.code
        C.journal_append(cp["log"], failed)
        print("%s: %s; logged as considered and failed, not kept" % (doc_id, failed["fetch"]))
        return 1
    completed = dict(info)
    completed.update(saved)
    completed.update({"event": "completed", "utc": C.utc_now(), "fetch": "ok"})
    C.journal_append(cp["log"], completed)
    moved = []
    try:
        for temp, final in written:
            os.rename(temp, final)
            moved.append(final)
    except OSError as e:
        # A rename that fails after the completed line is the fetch's failure:
        # a failed event is logged, at the stage rename and with the
        # exception's type, and only then are the files this fetch wrote
        # removed, under either name, so the document is never kept.
        failed = dict(info)
        failed.update({"event": "failed", "utc": C.utc_now(), "fetch": _failure(e),
                       "stage": "rename", "exception": type(e).__name__})
        C.journal_append(cp["log"], failed)
        for temp, final in written:
            for path in ((temp, final) if final in moved else (temp,)):
                try:
                    os.remove(path)
                except OSError:
                    pass
        print("%s: logged as completed, then its files could not be moved to their saved paths "
              "(%s); logged as failed, not kept, and the files it wrote are removed"
              % (doc_id, type(e).__name__))
        return 1
    print("%s: %s, %d bytes, extraction %s%s; logged as considered and completed (keep it with: "
          "keep --row %d --doc %s)"
          % (doc_id, kind or "unknown kind", len(data), extraction,
             "" if text is None else ", %d characters of text" % len(text), a.row, doc_id))
    return 0


def cmd_keep(a):
    cfg, _sha, base, cp = _load(a.config)
    _not_frozen(cp)
    _window(cfg)
    _row(base, cfg, a.row)
    _order_rows, positions = _order(base, cfg)
    docs, kept, marks = _state(C.journal_read(cp["log"]))
    _refuse_if_closed(marks, a.row, "no document is kept for it")
    e = docs.get(a.doc)
    if e is None or e["row"] != a.row:
        raise C.Refusal("%s is not a document considered for row %d" % (a.doc, a.row))
    if e.get("fetch") != "ok" or e.get("extraction") != "ok":
        raise C.Refusal("%s has no extracted text and cannot be kept" % a.doc)
    opened, closes = C.registered_window(cfg)
    C.check_retrieval_time(e.get("bytes_utc"), opened, closes)
    if a.doc in kept.get(a.row, []):
        raise C.Refusal("%s is kept already" % a.doc)
    if not (a.note or "").strip():
        raise C.Refusal("a kept document carries a note giving the reason it was kept")
    _settle(cp, docs)
    if not _saved_bytes_match(cp, e):
        raise C.Refusal("%s: its saved bytes are missing or no longer match the log, so it "
                        "cannot be kept" % a.doc)
    C.journal_append(cp["log"], {"event": "kept", "row": a.row, "position": positions[a.row],
                                 "doc_id": a.doc, "utc": C.utc_now(), "note": a.note})
    print("%s kept for row %d" % (a.doc, a.row))
    return 0


def cmd_reject(a):
    """Record that a candidate was not kept, with the reason: a considered
    document by --doc, or a page viewed in the browser and not fetched by
    --url (an http or https address). A rejection is taken on a row marked
    not found too, since it closes a candidate rather than reopening the row."""
    cfg, _sha, base, cp = _load(a.config)
    _not_frozen(cp)
    _window(cfg)
    _row(base, cfg, a.row)
    if not (a.note or "").strip():
        raise C.Refusal("a rejection carries a note giving the reason the candidate was not kept")
    if bool(a.doc) == bool(a.url):
        raise C.Refusal("a rejection names either --doc or --url, and not both")
    order, positions = _order(base, cfg)
    os.makedirs(cp["dir"], exist_ok=True)
    events = C.journal_read(cp["log"])
    docs, kept, marks = _state(events)
    if a.doc:
        e = docs.get(a.doc)
        if e is None or e["row"] != a.row:
            raise C.Refusal("%s is not a document considered for row %d" % (a.doc, a.row))
        if a.doc in kept.get(a.row, []):
            raise C.Refusal("%s is kept for row %d; withdraw it first, with its reason" % (a.doc, a.row))
        extra = {"doc_id": a.doc, "url": e.get("url")}
    else:
        scheme = _scheme(a.url)
        if scheme not in SCHEMES:
            raise _scheme_refusal(scheme)
        if not urllib.parse.urlsplit(a.url).netloc:
            raise C.Refusal("the address names no host")
        extra = {"url": a.url, "source": "viewed in the browser, not fetched"}
        _note_opening(cp, events, order, positions, kept, marks, a.row)
    event = {"event": "rejected", "row": a.row, "position": positions[a.row], "doc_id": None,
             "url": None, "utc": C.utc_now(), "note": a.note, "helper": HELPER_VERSION}
    event.update(extra)
    C.journal_append(cp["log"], event)
    print("rejection recorded for row %d (%s)" % (a.row, a.doc or a.url))
    return 0


def cmd_withdraw(a):
    cfg, _sha, base, cp = _load(a.config)
    _not_frozen(cp)
    _window(cfg)
    _row(base, cfg, a.row)
    if not (a.note or "").strip():
        raise C.Refusal("a withdrawal carries a note saying why")
    _order_rows, positions = _order(base, cfg)
    _docs, kept, marks = _state(C.journal_read(cp["log"]))
    if a.doc not in kept.get(a.row, []):
        raise C.Refusal("%s is not kept for row %d" % (a.doc, a.row))
    standing = _standing_mark(marks.get(a.row), kept.get(a.row))
    C.journal_append(cp["log"], {"event": "withdrawn", "row": a.row, "position": positions[a.row],
                                 "doc_id": a.doc, "utc": C.utc_now(), "note": a.note})
    print("%s withdrawn from row %d; the log keeps both events" % (a.doc, a.row))
    if standing is not None and standing.get("doc_id") == a.doc:
        if standing["status"] == "renamed":
            print("the renamed mark of row %d rests on %s and keeps its status, as the rule's "
                  "section 6 says; the withdrawal is logged beside it" % (a.row, a.doc))
        else:
            print("the %s mark of row %d rested on %s and no longer stands; mark the row again on "
                  "a kept document where it still applies" % (standing["status"], a.row, a.doc))
    return 0


def cmd_mark(a):
    """Mark a row not found, renamed or found. The log is read before anything
    is written. A not-found row is never reopened or marked again; a not-found
    mark is refused while a document is kept for the row; a renamed or found
    mark names a kept document of the row, and a renamed mark the name found."""
    cfg, _sha, base, cp = _load(a.config)
    _not_frozen(cp)
    _window(cfg)
    inventory_row = _row(base, cfg, a.row)
    if not (a.note or "").strip():
        raise C.Refusal("a mark carries a note saying what was searched and found")
    order, positions = _order(base, cfg)
    os.makedirs(cp["dir"], exist_ok=True)
    events = C.journal_read(cp["log"])
    _docs, kept, marks = _state(events)
    _refuse_if_closed(marks, a.row, "nothing reopens it, and it is not marked again")
    row_kept = kept.get(a.row, [])
    extra = {}
    if a.status == "not_found":
        if a.doc or a.name:
            raise C.Refusal("a not-found mark names no document and no name")
        if row_kept:
            raise C.Refusal("row %d has a kept document (%s), so it is not marked not found; "
                            "withdraw the document first, with its reason"
                            % (a.row, ", ".join(row_kept)))
    else:
        if a.doc not in row_kept:
            raise C.Refusal("a %s mark rests on a document kept for row %d, named with --doc"
                            % (a.status, a.row))
        extra["doc_id"] = a.doc
        if a.status == "renamed":
            if not (a.name or "").strip():
                raise C.Refusal("a renamed mark gives the name the mechanism is found under, "
                                "with --name")
            extra.update({"name_in_inventory": inventory_row["name"],
                          "name_found": a.name.strip()})
        elif a.name:
            raise C.Refusal("--name is given only with a renamed mark")
    _note_opening(cp, events, order, positions, kept, marks, a.row)
    event = {"event": "marked", "row": a.row, "position": positions[a.row], "status": a.status,
             "utc": C.utc_now(), "note": a.note}
    event.update(extra)
    C.journal_append(cp["log"], event)
    print("row %d marked %s%s" % (a.row, a.status, " on %s" % a.doc if a.doc else ""))
    return 0


def _rows_summary(events):
    docs, kept, marks = _state(events)
    summary = {}
    for row in range(1, 121):
        mine = [d for d, e in docs.items() if e["row"] == row]
        standing = _standing_mark(marks.get(row), kept.get(row))
        summary[row] = {"considered": len(mine),
                        "extraction_errors": sum(1 for d in mine
                                                 if docs[d].get("fetch") == "ok"
                                                 and docs[d].get("extraction") != "ok"),
                        "fetch_failures": sum(1 for d in mine if docs[d].get("fetch") != "ok"),
                        "failures_by_document": [
                            {"doc_id": d, "url": docs[d].get("url"),
                             "fetch": docs[d].get("fetch"),
                             "extraction": docs[d].get("extraction"),
                             "exception": docs[d].get("exception")}
                            for d in sorted(mine)
                            if docs[d].get("fetch") != "ok"
                            or docs[d].get("extraction") != "ok"],
                        "kept": list(kept.get(row, [])),
                        "mark": standing["status"] if standing else None}
    return docs, summary, marks


def cmd_status(a):
    """Writes nothing: the candidate log's event count and SHA-256, or "no
    log"; the rows still open, in the frozen order; and what is still to do."""
    cfg, _sha, base, cp = _load(a.config)
    order, _positions = _order(base, cfg)
    if os.path.exists(cp["log"]):
        events = C.journal_read(cp["log"])
        log = {"events": len(events), "sha256": C.sha256_file(cp["log"])}
    else:
        events, log = [], "no log"
    docs, summary, _marks = _rows_summary(events)
    done = set(r for r, s in summary.items() if s["kept"] or s["mark"] in CLOSING_MARKS)
    still_open = [r for r in order if r not in done]
    print(json.dumps({"candidate_log": log,
                      "rows_with_a_kept_document_or_a_not_found_or_renamed_mark": len(done),
                      "rows_still_open_in_the_frozen_order": still_open,
                      "next_row_in_the_frozen_order": still_open[0] if still_open else None,
                      "considered_neither_kept_nor_rejected": dict(
                          (str(r), d) for r, d in sorted(_unresolved(events).items())),
                      "considered_with_no_logged_outcome": sorted(
                          d for d, e in docs.items() if e.get("fetch") == NO_OUTCOME),
                      "completed_with_files_not_at_their_saved_paths": sorted(
                          d for d, e in docs.items() if e.get("fetch") == "ok" and any(
                              rel and not os.path.exists(os.path.join(cp["dir"], rel))
                              for rel in (e.get("bytes_path"), e.get("text_path")))),
                      "order_warnings": sum(1 for e in events if e.get("event") == "order_warning"),
                      "frozen": os.path.exists(cp["freeze"])}, indent=1))
    return 0


def cmd_freeze(a):
    cfg, _sha, base, cp = _load(a.config)
    _not_frozen(cp)
    C.load_inventory(base, cfg)
    _order_rows, positions = _order(base, cfg)
    opened, closes = C.registered_window(cfg)
    window_closed = datetime.datetime.now(datetime.timezone.utc) > closes
    events = C.journal_read(cp["log"])
    docs, summary, marks = _rows_summary(events)
    _settle(cp, docs)
    keep_notes, withdrawals, warned = {}, {}, {}
    for e in events:
        kind = e.get("event")
        if kind == "kept":
            keep_notes.setdefault(e["row"], []).append({"doc_id": e["doc_id"], "utc": e["utc"],
                                                        "reason": e.get("note", "")})
        elif kind == "withdrawn":
            withdrawals.setdefault(e["row"], []).append({
                "doc_id": e["doc_id"], "url": (docs.get(e["doc_id"]) or {}).get("url"),
                "utc": e["utc"], "reason": e.get("note", "")})
        elif kind == "order_warning":
            warned.setdefault(e["row"], []).append({
                "utc": e["utc"], "earlier_unresolved_rows": e.get("earlier_unresolved_rows", [])})
    open_rows = [r for r in range(1, 121)
                 if not summary[r]["kept"] and summary[r]["mark"] not in CLOSING_MARKS]
    if open_rows and not window_closed:
        raise C.Refusal("rows %s have neither a kept document nor a not-found or renamed mark, and "
                        "the census window is still open; keep or mark them, or freeze after the "
                        "window closes" % ", ".join(str(r) for r in open_rows))
    unresolved = _unresolved(events)
    if unresolved and not window_closed:
        raise C.Refusal("considered documents %s are neither kept nor rejected; record each "
                        "outcome with keep or reject, with its reason, before the freeze"
                        % ", ".join(d for r in sorted(unresolved) for d in unresolved[r]))
    rejected, _resolved = _rejections(events)
    rows, kept_utcs = {}, []
    for row in range(1, 121):
        s = summary[row]
        if s["mark"] == "not_found" and s["kept"]:
            raise C.Refusal("row %d is marked not found but has a kept document" % row)
        if s["mark"] in CLOSING_MARKS:
            status = s["mark"]
        else:
            status = "retrieved" if s["kept"] else "not_retrieved"
        kept_list = []
        for doc_id in s["kept"]:
            e = docs[doc_id]
            C.check_retrieval_time(e.get("bytes_utc"), opened, closes)
            if not _saved_bytes_match(cp, e):
                raise C.Refusal("%s: the saved bytes are missing or no longer match the log" % doc_id)
            kept_list.append({k: e.get(k) for k in (
                "doc_id", "url", "final_url", "source", "http_status", "content_type",
                "content_length", "kind", "file_mtime_utc", "bytes_sha256", "bytes_len",
                "bytes_path", "bytes_utc", "text_sha256", "text_len", "text_path", "text_utc")})
            kept_utcs.append(e["bytes_utc"])
        rows[str(row)] = {"position": positions[row], "status": status, "kept": kept_list,
                          "considered": s["considered"],
                          "extraction_errors": s["extraction_errors"],
                          "fetch_failures": s["fetch_failures"],
                          "failures_by_document": s["failures_by_document"],
                          "kept_reasons": [k for k in keep_notes.get(row, [])
                                           if k["doc_id"] in s["kept"]],
                          "rejected": [{"doc_id": e.get("doc_id"), "url": e.get("url"),
                                        "utc": e.get("utc"), "reason": e.get("note", "")}
                                       for e in rejected.get(row, [])],
                          "withdrawn": withdrawals.get(row, []),
                          "considered_neither_kept_nor_rejected": list(unresolved.get(row, [])),
                          "marks": [{"status": m["status"], "utc": m["utc"], "note": m["note"],
                                     "doc_id": m.get("doc_id"),
                                     "name_in_inventory": m.get("name_in_inventory"),
                                     "name_found": m.get("name_found")}
                                    for m in marks.get(row, [])],
                          "order_warnings": warned.get(row, [])}
    frozen_utc = C.utc_now()
    manifest = {"unit": "study-ac", "helper": HELPER_VERSION, "frozen_utc": frozen_utc,
                "window_opened_utc": cfg["osf_approved_utc"],
                "window_closes_utc": closes.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "window_closed_at_freeze": window_closed,
                "candidate_log_sha256": (C.sha256_file(cp["log"]) if os.path.exists(cp["log"])
                                         else None),
                "order_sha256": cfg["order_sha256"],
                "order_warnings": sum(len(w) for w in warned.values()),
                "first_retrieval_utc": min(kept_utcs) if kept_utcs else None,
                "last_retrieval_utc": max(kept_utcs) if kept_utcs else None,
                "rows": rows}
    os.makedirs(cp["dir"], exist_ok=True)
    data = C.canonical_json(manifest)
    _write_new(cp["manifest"], data)
    record = {"unit": "study-ac", "manifest_sha256": C.sha256_bytes(data), "frozen_utc": frozen_utc,
              "candidate_log_sha256": manifest["candidate_log_sha256"]}
    _write_new(cp["freeze"], C.canonical_json(record))
    print("corpus frozen: %d rows retrieved or renamed, %d marked not found, %d not retrieved; "
          "manifest SHA-256 %s" % (
              sum(1 for r in rows.values() if r["status"] in ("retrieved", "renamed")),
              sum(1 for r in rows.values() if r["status"] == "not_found"),
              sum(1 for r in rows.values() if r["status"] == "not_retrieved"),
              record["manifest_sha256"]))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=HELPER_VERSION)
    sub = ap.add_subparsers(dest="command")
    p = sub.add_parser("fetch")
    p.add_argument("--config", required=True)
    p.add_argument("--row", type=int, required=True)
    p.add_argument("--url", required=True)
    p.add_argument("--from-file", dest="from_file")
    p.add_argument("--note", required=True)
    p = sub.add_parser("reject")
    p.add_argument("--config", required=True)
    p.add_argument("--row", type=int, required=True)
    p.add_argument("--doc")
    p.add_argument("--url")
    p.add_argument("--note", required=True)
    for name in ("keep", "withdraw"):
        p = sub.add_parser(name)
        p.add_argument("--config", required=True)
        p.add_argument("--row", type=int, required=True)
        p.add_argument("--doc", required=True)
        p.add_argument("--note")
    p = sub.add_parser("mark")
    p.add_argument("--config", required=True)
    p.add_argument("--row", type=int, required=True)
    p.add_argument("--status", required=True, choices=MARKS)
    p.add_argument("--doc")
    p.add_argument("--name")
    p.add_argument("--note", required=True)
    for name in ("status", "freeze"):
        p = sub.add_parser(name)
        p.add_argument("--config", required=True)
    a = ap.parse_args(argv)
    commands = {"fetch": cmd_fetch, "keep": cmd_keep, "reject": cmd_reject,
                "withdraw": cmd_withdraw, "mark": cmd_mark, "status": cmd_status,
                "freeze": cmd_freeze}
    if a.command is None:
        ap.print_help()
        return 2
    try:
        return commands[a.command](a)
    except C.Refusal as e:
        print("REFUSED: %s" % e)
        return 2


if __name__ == "__main__":
    sys.exit(main())
