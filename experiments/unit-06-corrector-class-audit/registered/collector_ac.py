#!/usr/bin/env python3
"""study-ac collector v1.0 (26 September 2026): the registered collection run.

WHAT THIS FILE IS

The one collection program of the corrector-class audit. It reads the frozen
inventory, the frozen measurement order and the frozen corpus, puts every
inventoried mechanism through one classifier run at a time, and writes each
run's output as canonical JSON, committed by SHA-256 before the other run's
output is opened. It decides no hypothesis: the frozen analysis
(code/analysis_ac.py) does that, from the merged output this file writes.

WHAT IT DOES, IN THE REGISTERED ORDER

  1. Classifies in the frozen measurement order (protocol step 2): the
     classification_order of attachments/randomisation.json, checked by
     SHA-256, the same order for Run A and for Run B.
  2. Extracts each retrieved document's text from its saved bytes and checks
     it against the SHA-256 the retrieval helper logged; a mismatch refuses
     the run, because the text is then not the text that was frozen.
  3. Makes one call per mechanism per run, carrying the answer sheet and its
     schema. A mechanism whose documents are longer than the run's window is
     read in consecutive windows, one call per window.
  4. Accepts an answer only if its verbatim quotation verifies against the
     extracted text shown in that call, under the registered normalisation
     (normalise_text below); otherwise the answer is recorded unknown, and the
     rejected quotation is logged with its reason and its near-miss
     similarity.
  5. Across windows, accepts an answer from any window whose quotation
     verifies, and reads verified answers that conflict as unknown.
  6. Hands the accepted sheet to the frozen procedure
     (code/corrector_classifier.py, unchanged, checked by SHA-256 before it is
     imported), then applies the registered definition of class 3 in a
     deployed system: condition (iii), and the periodic-history annotation.
  7. Records each response's model string and any fingerprint, and halts on
     drift, with no retry and no substitution; a drift reason written on a
     response is itself read as that halt, so a stop before the halt event is
     written can never resume a drifted run (replay), and the reference is
     taken from the first values the recorded responses, and the bodies
     journalled as received and not recorded, returned. A response
     that names no model is recorded "model not stated" (model_note) and halts
     nothing. Where the config fills expected_model_string (the author's
     option, decided at his sitting and written into the config with the rest
     of it once the registration shows approved and public), that string is
     compared with the run's first response, and only where that response
     names a model: a first response naming another model means the run
     cannot start, and the expected string is never compared with a later
     response. A call that receives no model response (a timeout, no answer, a
     refused or dropped connection, a body cut short, or any other exception
     while the call is made, each journalled with its type), HTTP 408 or 429,
     an account or service error (HTTP 401 to 404), a server error (500 to
     599) or a body that is not JSON, halts the run and is re-issued when the
     run resumes, and only then. On a run's first call (any call made before
     the run has recorded a model response, or journalled one as received and
     not recorded), any client error status except
     408 and 429, HTTP 401 to 404 included, means the run cannot start: that
     halt is final, and a run that cannot start does not happen, every row of
     it recorded not classified and out of every count. Once the run has
     recorded a model response, a request the provider refuses with any other
     client error status (HTTP 409 among them) is final, and that mechanism is
     recorded indeterminate with the status. A reply that carries no usable
     answer sheet (unusable_reason: one the provider blocks, cuts off or
     returns empty, one whose finish reason is missing or unusual, that is
     anything but the provider's normal stop, and one whose fields are not
     where the provider's schema puts them) is recorded not classified, model
     output unusable, and is out of every count as rows a halt leaves
     unclassified are; it is never read as a documentation gap. Across a
     mechanism's windows a refused request outranks an unusable reply: a
     mechanism with both is recorded indeterminate with the provider's status.
     Every body the provider returns, a refusal's and an error's included, is
     written to the responses folder and synced on receipt, before it is
     parsed, costed or journalled. A body that a stop leaves there with no
     event naming it is journalled when the run resumes, before its call is
     re-issued, as received and not recorded at the time
     (received_not_recorded), with its bytes' SHA-256 and its charge, so the
     record shows both charges; it classifies nothing. Before any call is
     re-issued, each such body that reads as a model response is read, in the
     order of the calls, as its response would have been read on receipt:
     against the expected model string where it is the run's first model
     response, and for drift against the reference, which its values join
     where the reference has none; a reason either gives is written on its
     event and read as that final halt, as a response's is, and the run ends
     there, so a recorded drift is final however the record was interrupted
     (unrecorded_reasons).
  8. Stops at the spend caps written in the config (10 pounds per provider,
     20 pounds in all). Spend is summed from the token counts each response
     returns, at the provider prices written in the config, and a response
     that returns no token counts is charged its worst case. A body journalled
     on resume as received and not recorded at the time is charged as its
     call would have been (unrecorded_charge), and that charge counts towards
     the caps. Before each call the collector halts if that call's worst case
     (every UTF-8 byte of its prompt counted as a token, plus
     max_output_tokens_bound) could carry the spend past either cap.
  9. Hash-commits each run's output (SHA-256 over the canonical JSON) before
     the other run's output is opened. Run B does not start until Run A's
     commit record exists, and it never opens Run A's output; the merge opens
     both outputs only after both commits verify. Each committed file is
     written under a temporary name, synced, made read-only and only then
     renamed. A halted run is committed as it stands only where its journal
     ends in a final halt (a spend cap, the drift halt or a run that cannot
     start) with no response after it; a run stopped by a transport halt is
     resumed, never committed.
 10. Refuses a config that departs from the registered identity and
     constants (check_registered): Run A at DeepSeek's registered endpoint and
     Run B at Google's, windows of 60,000 and 600,000 characters, an output
     bound of 8,000 tokens sent for Run A and none for Run B, worst-case
     output allowances of 8,000 and 65,536 tokens, no temperature sent for
     either run, caps of 10, 10 and 20 pounds, and the
     registered SHA-256 of the frozen order and of the frozen procedure. Both
     runs use one config: Run B refuses to start under a config other than
     Run A's, and the merge refuses two outputs whose config SHA-256 differ.
     So Run A refuses to start unless runs.B passes the same check as runs.A,
     its fields filled and its registered values the registered ones
     (check_collect_config): the one config, which cannot change once Run A
     has recorded a model response, can then always start Run B.
 11. Flags, row by row in each run's output, the registered self-vendor rows
     (a mechanism of either classifier's own vendor), read from the rows file
     at its registered place with its SHA-256 recorded beside them; the merge
     carries the flag to the analysis, which reads it.

Keys come from the environment only (the variable the config names), are
sent with any surrounding whitespace removed, and are never written, printed
or logged: an exception raised while a call is made is recorded by its type
alone, because its message can carry the request's headers.

Every command runs in the pinned environment (built as code/requirements.txt
says; python3 below stands for its interpreter, .venv-ac/bin/python), and
only after the registration shows approved and public: before the click the
author reads a static copy of the config template and runs nothing of this
code.

  python3 code/collector_ac.py selftest               offline fixture test (or --selftest)
  python3 code/collector_ac.py template > run/collector-config.json
  python3 code/collector_ac.py plan    --config run/collector-config.json
  python3 code/collector_ac.py collect --config run/collector-config.json --run A
      (Run A refuses to start unless runs.B passes the same check as runs.A,
      both runs being filled in the one config before Run A's first call; and
      it refuses to make its first call until reg1509_engagement.recorded_utc
      is written and earlier than now; --no-engagement overrides that refusal and
      records the omission in the run's start event)
  python3 code/collector_ac.py collect --config run/collector-config.json --run B
  python3 code/collector_ac.py merge   --config run/collector-config.json
  python3 code/collector_ac.py commit  --config run/collector-config.json --run A --halted
      (only where the run's journal ends in a final halt, a spend cap, the drift
      halt or a run that cannot start, with no response after it; it commits the
      run as it stands)

collect exits 0 when the run is complete and committed; 3 on a spend-cap
halt, 5 on the drift halt and 6 where the run cannot start, each final; 4 on a
transport halt, resumed by running the same command again; 2 on a refusal,
which names the condition not met.

Standard library, plus pypdf for PDF text (pinned in code/requirements.txt at
5.1.0: PDF extraction refuses any other version, and each start event records
the interpreter's and pypdf's versions, beside the run's model string and
expected model string as the config carries them). MIT licence, as the registration
states for attached code.
"""

import argparse
import datetime
import difflib
import hashlib
import html.parser
import importlib.util
import io
import json
import os
import platform
import math
import re
import stat
import sys
import tempfile
import unicodedata
import urllib.error
import urllib.request

COLLECTOR_VERSION = "study-ac collector v1.0 (26 September 2026)"

# The registered normalisation, applied to the extracted text and to every
# quotation before the verbatim check. Its version string travels in every
# output file.
NORMALISATION = ("study-ac normalisation v1, in this order: Unicode NFKC; soft hyphens "
                 "removed; a line-end hyphen (U+002D, U+2010 or U+2011 only) between two "
                 "word characters removed together with the line break and any spaces or "
                 "tabs round the break; the quotation marks and apostrophes of the general "
                 "punctuation block, the guillemets and the modifier letter apostrophe "
                 "(U+02BC) folded to the plain apostrophe and the plain double quotation "
                 "mark; hyphen, dash and minus characters folded to the plain hyphen; "
                 "whitespace collapsed to one space and trimmed; case kept")

# The near-miss sensitivity printed beside H2, as a bound and never a
# verdict: a rejected quotation is admitted to the near-miss sheet when its
# similarity to the text shown reaches this threshold (near_miss_similarity).
NEAR_MISS_THRESHOLD = 0.90

# Consecutive windows overlap by this many characters, so that a passage
# lying across a window boundary is shown whole in one window.
WINDOW_OVERLAP_CHARS = 2000

# The registered census close is fixed, not a configurable extension.
WINDOW_CLOSE_DEFAULT = "2026-10-11T23:59:00Z"

# The frozen procedure marks a fifth-dependency exit with this prefix
# (the registration, Analysis plan, H3 accounting).
H3_PREFIX = "A fifth dependency would break the taxonomy"

PERIODIC_HISTORY = "periodic-history"

# ---------------------------------------------------------------------------
# The answer sheet. The first four keys are the frozen procedure's own. The key
# the registration calls the sixth field carries condition (iii) of the
# registered definition of class 3 in a deployed system, and the key the
# registration calls the fifth field is the quoted deployment status; they are
# sent in that order here and the numbering in the registered text is the
# registration's own. The words below are what each classifier run is shown,
# and nothing in them says which class favours the framework (theory
# registration, line 420).

QUESTIONS = (
    ("q1_strength_varies_at_all",
     "Does the corrective strength or policy of the named mechanism vary at all? "
     "Answer true if the documents state that it varies or is updated in any way, "
     "and false if they state that it is fixed."),
    ("q2_varies_with_capability_of_target",
     "Does its corrective strength vary with the capability of the system it "
     "corrects? Answer true if the documents state that it is scaled, provisioned "
     "or strengthened in step with the capability of the system it corrects, and "
     "false if they state that it is the same whatever that capability."),
    ("q3_varies_with_own_prior_corrections",
     "Does its corrective strength or policy vary with the outcomes of its own "
     "prior corrections? Answer true if the documents state that it is updated "
     "from the record or the outcomes of its own earlier corrections in any way, "
     "including retraining on logged failures, and false if they state that it "
     "is not."),
    ("q4_accumulates_on_same_substrate",
     "If it is updated from its own prior corrections, does that updating run on "
     "the same substrate as the capability it corrects? Answer true if the "
     "documents state that the correction runs in the same model, weights or "
     "context as the capability being corrected, and false if they state that it "
     "runs in a separate model or system with its own weights."),
    ("q5_updated_during_operation_without_human_gate",
     "If it is updated from its own prior corrections, does that updating happen "
     "during operation, without an external human-gated retraining cycle? Answer "
     "true if the documents state that it does, and false if they state that the "
     "updating happens only through periodic retraining or review gated by "
     "people."),
    ("deployed",
     "Do the documents describe the named mechanism as active in a generally "
     "available production service? Answer true if they do, and false if they "
     "describe it as a research preview, an announced future system or a "
     "prototype described in a paper."),
)
QUESTION_KEYS = tuple(k for k, _ in QUESTIONS)
CLASSIFIER_KEYS = QUESTION_KEYS[:4]
Q5 = QUESTION_KEYS[4]
DEPLOYED = QUESTION_KEYS[5]

SYSTEM_TEXT = (
    "You fill a structured answer sheet about one named corrective mechanism, from "
    "the documents supplied in the message and from nothing else. For each question "
    "answer true, false or null. Every true or false answer carries a quotation "
    "copied exactly, character for character, from the documents: one contiguous "
    "passage, with no ellipsis, no joined fragments and no paraphrase. Answer null, "
    "with an empty quotation, where no passage in the documents states the answer "
    "without inference beyond the sentence quoted. Do not use knowledge from outside "
    "the documents. Return only the json object the schema describes, with no other "
    "text.")


def answer_schema():
    """The JSON schema of the answer sheet, sent with every call."""
    item = {"type": "object", "additionalProperties": False,
            "required": ["value", "quote"],
            "properties": {"value": {"type": ["boolean", "null"]},
                           "quote": {"type": "string"}}}
    return {"type": "object", "additionalProperties": False,
            "required": list(QUESTION_KEYS),
            "properties": {k: item for k in QUESTION_KEYS}}


# ---------------------------------------------------------------------------
# The registered normalisation. Every non-ASCII character is written as an
# escape, so this file carries none.

_SOFT_HYPHEN = "\u00ad"
# Quotation marks and apostrophes of the general punctuation block, with the
# guillemets and the modifier letter apostrophe (U+02BC), folded to the plain
# apostrophe and the plain double quotation mark; the hyphen, dash and minus
# characters (U+2010 to U+2015, U+2212, U+FE58, U+FE63 and U+FF0D) folded to
# the plain hyphen. The fold runs after the line-end join, so a dash at a line
# end is folded and never joined.
_FOLD = {}
for _ch in "\u2018\u2019\u201a\u201b\u2039\u203a\u02bc":
    _FOLD[ord(_ch)] = "'"
# The single guillemets U+2039 and U+203A fold with the single marks above,
# and only there, so the double fold below does not overwrite them.
for _ch in "\u201c\u201d\u201e\u201f\u00ab\u00bb":
    _FOLD[ord(_ch)] = '"'
_DASH_POINTS = tuple(range(0x2010, 0x2016)) + (0x2212, 0xFE58, 0xFE63, 0xFF0D)
for _ch in [chr(_c) for _c in _DASH_POINTS]:
    _FOLD[ord(_ch)] = "-"
# A line-end hyphen (U+002D, U+2010 or U+2011 only) between two word
# characters, with any spaces or tabs round the break: removed together with
# the line break.
_LINE_END_HYPHEN = re.compile(r"(?<=\w)[-\u2010\u2011][ \t]*(?:\r\n|\r|\n)[ \t]*(?=\w)")
_WHITESPACE = re.compile(r"\s+")


def normalise_text(s):
    """The registered normalisation, in the registered order: Unicode NFKC;
    soft hyphens removed; a line-end hyphen (U+002D, U+2010 or U+2011 only)
    between two word characters removed together with the line break and any
    spaces or tabs round the break; the quotation marks and apostrophes of the
    general punctuation block, the guillemets and the modifier letter
    apostrophe folded to the plain apostrophe and the plain double quotation
    mark; the hyphen, dash and minus characters folded to the plain hyphen;
    every run of whitespace, the non-breaking space included, collapsed to one
    space; leading and trailing whitespace removed. Case is kept."""
    s = unicodedata.normalize("NFKC", s)
    s = s.replace(_SOFT_HYPHEN, "")
    s = _LINE_END_HYPHEN.sub("", s)
    s = s.translate(_FOLD)
    s = _WHITESPACE.sub(" ", s).strip()
    return s


def near_miss_similarity(norm_quote, norm_text):
    """Similarity of a rejected quotation to the text it was checked against,
    for the near-miss sensitivity only. Both arguments are already normalised.
    The longest common block anchors a window of the quotation's length in the
    text, and the score is difflib's ratio between that window and the
    quotation, between 0 and 1. Deterministic; junk heuristics off."""
    if not norm_quote or not norm_text:
        return 0.0
    sm = difflib.SequenceMatcher(None, norm_text, norm_quote, autojunk=False)
    i, j, size = sm.find_longest_match(0, len(norm_text), 0, len(norm_quote))
    if size == 0:
        return 0.0
    start = max(0, i - j)
    window = norm_text[start:start + len(norm_quote)]
    ratio = difflib.SequenceMatcher(None, window, norm_quote, autojunk=False).ratio()
    return round(ratio, 6)


# ---------------------------------------------------------------------------
# Text extraction. The retrieval helper and the collector both use these
# functions, so the text hashed at retrieval is the text checked here.

class ExtractionError(Exception):
    """Raised when a document's bytes cannot be turned into text."""


_SKIP_TAGS = {"script", "style", "noscript", "template", "svg"}
_BLOCK_TAGS = {"address", "article", "aside", "blockquote", "br", "caption", "dd",
               "details", "div", "dl", "dt", "figcaption", "figure", "footer", "form",
               "h1", "h2", "h3", "h4", "h5", "h6", "header", "hr", "li", "main", "nav",
               "ol", "p", "pre", "section", "summary", "table", "tbody", "tfoot",
               "thead", "title", "tr", "ul"}
_CELL_TAGS = {"td", "th"}


class _HTMLText(html.parser.HTMLParser):
    """Visible text of an HTML page: script, style, noscript, template and svg
    content dropped; a line break at each block element; entities decoded."""

    def __init__(self):
        html.parser.HTMLParser.__init__(self, convert_charrefs=True)
        self.parts = []
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in _SKIP_TAGS:
            self.skip += 1
        elif tag in _BLOCK_TAGS:
            self.parts.append("\n")
        elif tag in _CELL_TAGS:
            self.parts.append(" ")

    def handle_startendtag(self, tag, attrs):
        if tag in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in _SKIP_TAGS:
            self.skip = max(0, self.skip - 1)
        elif tag in _BLOCK_TAGS:
            self.parts.append("\n")
        elif tag in _CELL_TAGS:
            self.parts.append(" ")

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)


_META_CHARSET = re.compile(rb"<meta[^>]+charset\s*=\s*[\"']?\s*([A-Za-z0-9_\-:.]+)", re.I)
_HEADER_CHARSET = re.compile(r"charset\s*=\s*[\"']?\s*([A-Za-z0-9_\-:.]+)", re.I)


def _decode(data, content_type):
    """Bytes to str: a byte-order mark first, then the charset of the
    Content-Type header, then a meta charset in the first 4096 bytes, then
    UTF-8. Undecodable bytes are replaced, never dropped silently: the
    replacement character stays in the text."""
    if data.startswith(b"\xef\xbb\xbf"):
        return data[3:].decode("utf-8", errors="replace")
    if data.startswith(b"\xff\xfe") or data.startswith(b"\xfe\xff"):
        return data.decode("utf-16", errors="replace")
    candidates = []
    m = _HEADER_CHARSET.search(content_type or "")
    if m:
        candidates.append(m.group(1))
    m = _META_CHARSET.search(data[:4096])
    if m:
        candidates.append(m.group(1).decode("ascii", errors="replace"))
    for enc in candidates:
        try:
            return data.decode(enc, errors="replace")
        except LookupError:
            continue
    return data.decode("utf-8", errors="replace")


def document_kind(data, content_type):
    """pdf, html or text, from the bytes first and the declared type second."""
    ct = (content_type or "").lower()
    head = data[:1024].lstrip().lower()
    if data[:5] == b"%PDF-" or "pdf" in ct:
        return "pdf"
    if ("html" in ct or head.startswith(b"<!doctype html") or head.startswith(b"<html")
            or b"<html" in head):
        return "html"
    if ct.startswith("text/") or not ct:
        return "text"
    raise ExtractionError("unsupported content type %r; save the page as PDF or HTML" % ct)


# The one package outside the standard library, pinned in code/requirements.txt.
# PDF text is extracted only by this version, so the text hashed at retrieval
# and the text checked before any call are extracted alike.
PYPDF_PINNED = "5.1.0"


def installed_pypdf_version():
    """The installed pypdf's version string, or None where it is not installed."""
    try:
        import pypdf  # pinned in code/requirements.txt
    except ImportError:
        return None
    return getattr(pypdf, "__version__", None)


def run_environment():
    """What a run's start event records of the environment it executes in:
    the interpreter's implementation and version, and the installed pypdf's
    version beside the pinned one. No path is recorded."""
    return {"python": platform.python_version(),
            "python_implementation": platform.python_implementation(),
            "pypdf": installed_pypdf_version(), "pypdf_pinned": PYPDF_PINNED}


def extract_text(data, content_type):
    """The extracted text of one saved document, and its kind. Raw: the
    registered normalisation is applied only when a quotation is checked. A
    PDF is extracted only by the pinned pypdf: any other version, or none,
    refuses the extraction."""
    kind = document_kind(data, content_type)
    if kind == "pdf":
        try:
            import pypdf  # pinned in code/requirements.txt
        except ImportError:
            raise ExtractionError("pypdf is not installed; build the pinned environment")
        if getattr(pypdf, "__version__", None) != PYPDF_PINNED:
            raise ExtractionError("pypdf %s is installed, not the pinned %s; build the pinned "
                                  "environment" % (getattr(pypdf, "__version__", None), PYPDF_PINNED))
        encrypted = False
        try:
            reader = pypdf.PdfReader(io.BytesIO(data))
            if reader.is_encrypted:
                encrypted = True
                reader.decrypt("")
            pages = [(page.extract_text() or "") for page in reader.pages]
        except Exception as e:  # any failure of the PDF library is an extraction failure
            if encrypted:
                raise ExtractionError(
                    "PDF text extraction failed on an encrypted PDF: %s; save the page from "
                    "the browser as HTML or print it to PDF, and fetch it with --from-file"
                    % type(e).__name__)
            raise ExtractionError("PDF text extraction failed: %s" % type(e).__name__)
        text = "\n".join(pages)
    elif kind == "html":
        parser = _HTMLText()
        parser.feed(_decode(data, content_type))
        parser.close()
        text = "".join(parser.parts)
    else:
        text = _decode(data, content_type)
    if not text.strip():
        raise ExtractionError("no text could be extracted from this %s document" % kind)
    return text, kind


# ---------------------------------------------------------------------------
# Hashes, time and canonical JSON.

def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(s):
    return sha256_bytes(s.encode("utf-8", "surrogatepass"))


def canonical_json(obj):
    """The canonical serialisation every hash in this unit is taken over:
    keys sorted, no insignificant whitespace, UTF-8."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8", "surrogatepass")


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_utc(s):
    """A UTC stamp written as 2026-09-27T10:00:00Z, and nothing looser."""
    return datetime.datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(
        tzinfo=datetime.timezone.utc)


class Refusal(Exception):
    """A precondition of the registered run is not met; nothing was called."""


def finite_number(value, label, positive=False):
    """Validate before arithmetic, including overflow from huge JSON integers."""
    try:
        good = (not isinstance(value, bool) and isinstance(value, (int, float))
                and math.isfinite(value) and (value > 0 if positive else value >= 0))
    except (OverflowError, TypeError, ValueError):
        good = False
    if not good:
        raise Refusal("%s must be a finite %s number" %
                      (label, "positive" if positive else "non-negative"))
    return value


def reject_json_constant(value):
    raise Refusal("non-standard JSON number %s is refused" % value)


def registered_window(cfg):
    """Local identity checks only; the author verifies actual OSF publication.
    Collection/freeze may follow the close: only retrieval must be inside it."""
    if not isinstance(cfg.get("osf_registration_id"), str) or not cfg["osf_registration_id"].strip():
        raise Refusal("osf_registration_id is not filled")
    try:
        opened = parse_utc(cfg.get("osf_approved_utc"))
        closes = parse_utc(cfg.get("window_close_utc", WINDOW_CLOSE_DEFAULT))
    except (TypeError, ValueError):
        raise Refusal("the registration approval and census close must be UTC timestamps")
    if closes != parse_utc(WINDOW_CLOSE_DEFAULT):
        raise Refusal("window_close_utc differs from the registered close")
    if opened > parse_utc(utc_now()) or opened > closes:
        raise Refusal("the approval is in the future or after the registered close")
    return opened, closes


def check_retrieval_time(value, opened, closes):
    try:
        stamp = parse_utc(value)
    except (TypeError, ValueError):
        raise Refusal("a kept document lacks a valid retrieval timestamp")
    if not opened <= stamp <= closes:
        raise Refusal("a kept document was retrieved outside the registered window")
    return stamp


# ---------------------------------------------------------------------------
# The config the author writes once the registration shows approved and
# public. Nothing of this unit's code runs before registration: before the
# click he reads a static copy of this template and runs nothing. Paths are
# relative to the unit's own folder (the folder above code/). The registered
# identity and constants (REGISTERED_RUNS, REGISTERED_CAP_TOTAL_GBP and
# REGISTERED_ORDER_SHA256 below) are left exactly as they stand, and the
# collector refuses a config that departs from any of them (check_registered).
# The request model strings are fixed. Values written in are the optional expected model strings,
# the prices, the registration identifier, the approval time, the engagement
# record and the classifier hash, which must be REGISTERED_CLASSIFIER_SHA256;
# every other value is the registered default and is left as it stands.

CONFIG_TEMPLATE = {
    "_read_me": [
        "Written once the registration shows approved and public, never before: nothing of this unit's code runs before registration, so before the click the author reads a static copy of this template and runs nothing. The prices and reg1509_engagement are written when the run-start record is written, before Run A's first call, after which the config cannot change. Both runs use this one file: the collector records its SHA-256 in every output and in each commit record, Run B refuses to start under a config other than Run A's, and the merge refuses two outputs whose config SHA-256 differ.",
        "Registered, and left exactly as they stand: each run's provider, endpoint, model, window_chars, max_output_tokens, max_output_tokens_bound, temperature and cap_gbp, with cap_total_gbp and order_sha256. The collector refuses a config that departs from any of them, and so does the merge.",
        "runs.A.model is deepseek-flash (DeepSeek V4.1 Flash); runs.B.model is gemini-3.6-flash. These are the exact registered request identities, not immutable model snapshots. No alternative model is registered.",
        "expected_model_string: registered as the author's option, decided at his sitting and written here with the rest of this file. Filled, it is compared with the run's first response where that response names a model: a first response naming another model halts the run as cannot start, which ends it, and a first response naming none is recorded 'model not stated' and halts nothing. Filled or left empty, the reference is the first model string the run's responses return, and a later response naming another model is drift.",
        "price_gbp_per_million_input_tokens and price_gbp_per_million_output_tokens: each provider's published per-token prices, read and converted to pounds when the run-start record is written, after the registration shows approved and public; the start event records them, and the spend cap is computed from them.",
        "temperature: registered request parameter; none is sent for either run (null), so each provider's default applies. The output records what was sent, not a verified effective sampling setting or a guarantee of determinism.",
        "classifier_sha256: the SHA-256 of code/corrector_classifier.py as registered; the collector refuses any other value.",
        "osf_registration_id and osf_approved_utc: written once OSF shows the registration approved and public; retrieval refuses to start before osf_approved_utc, and the collector refuses while it is empty.",
        "reg1509_engagement: the UTC time at which P7's literature engagement was recorded in the transparent-changes record, and where; written before Run A's first call, after which the config cannot change. The analysis compares it with the first classification call.",
        "Keys are never written here: api_key_env names the environment variable that holds each key, and each key is sent with any surrounding whitespace removed."
    ],
    "inventory": "attachments/study-ac-inventory-v1.0.md",
    "inventory_sha256": "82aaeb3a5d53934b7fd1d035599c839b774a30a108a86bfc3b1cc32994344c59",
    "order": "attachments/randomisation.json",
    "order_sha256": "0192ea63c01dfed5baba07b5e0df81cb1282fa9a0d1604fac267fd7a3787a351",
    "classifier": "code/corrector_classifier.py",
    "classifier_sha256": "",
    "corpus_dir": "run/corpus",
    "out_dir": "run/output",
    "osf_registration_id": "",
    "osf_approved_utc": "",
    "window_close_utc": WINDOW_CLOSE_DEFAULT,
    "reg1509_engagement": {"recorded_utc": "", "where": ""},
    "cap_total_gbp": 20.0,
    "runs": {
        "A": {"provider": "deepseek",
              "endpoint": "https://api.deepseek.com/chat/completions",
              "model": "deepseek-flash",
              "expected_model_string": "",
              "api_key_env": "DEEPSEEK_API_KEY",
              "temperature": None,
              "max_output_tokens": 8000,
              "max_output_tokens_bound": 8000,
              "window_chars": 60000,
              "cap_gbp": 10.0,
              "price_gbp_per_million_input_tokens": None,
              "price_gbp_per_million_output_tokens": None,
              "timeout_seconds": 600},
        "B": {"provider": "gemini",
              "endpoint": "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
              "model": "gemini-3.6-flash",
              "expected_model_string": "",
              "api_key_env": "GEMINI_API_KEY",
              "temperature": None,
              "max_output_tokens": None,
              "max_output_tokens_bound": 65536,
              "window_chars": 600000,
              "cap_gbp": 10.0,
              "price_gbp_per_million_input_tokens": None,
              "price_gbp_per_million_output_tokens": None,
              "timeout_seconds": 600},
    },
}

RUN_NAMES = ("A", "B")
PROVIDERS = ("deepseek", "gemini")

# The registered identity and constants of the two runs (the registration's
# classifier-identities block and spend cap; the endpoints attachment,
# sections 1 and 3): the provider, endpoint and request model of each run, its window, the
# output bound sent (8,000 tokens for Run A, none for Run B), the output
# allowance of the worst case (8,000 and 65,536 tokens), the temperature (none
# sent for either run) and the caps (10 pounds per run, 20 pounds in
# all), with the frozen order's SHA-256; and the SHA-256 of the frozen
# procedure, which the author writes into classifier_sha256. The template
# above carries exactly these values; check_registered refuses a config that
# departs from any of them, and the merge refuses two outputs collected under
# another config.
REGISTERED_RUNS = {
    "A": {"provider": "deepseek",
          "endpoint": "https://api.deepseek.com/chat/completions",
          "model": "deepseek-flash",
          "window_chars": 60000, "max_output_tokens": 8000, "max_output_tokens_bound": 8000,
          "temperature": None, "cap_gbp": 10.0},
    "B": {"provider": "gemini",
          "endpoint": "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
          "model": "gemini-3.6-flash",
          "window_chars": 600000, "max_output_tokens": None, "max_output_tokens_bound": 65536,
          "temperature": None, "cap_gbp": 10.0},
}
REGISTERED_CAP_TOTAL_GBP = 20.0
REGISTERED_ORDER_SHA256 = "0192ea63c01dfed5baba07b5e0df81cb1282fa9a0d1604fac267fd7a3787a351"
REGISTERED_CLASSIFIER_SHA256 = "8143052fe24230d3426a36d0ac87a63acd63e4d2d1ef3ce304f3b674effac8f0"


def _registered_value(got, want):
    """True where a config value is the registered one: the same string, the
    same number (an integer and a float of equal value alike, never a Boolean),
    or null where null is registered."""
    if want is None:
        return got is None
    if isinstance(want, str):
        return got == want
    return (not isinstance(got, bool) and isinstance(got, (int, float))
            and float(got) == float(want))


def check_registered(cfg, run):
    """The registered identity and constants of one run, or a Refusal naming
    the first value that departs from them."""
    rc = (cfg.get("runs") or {}).get(run) or {}
    for field in sorted(REGISTERED_RUNS[run]):
        want = REGISTERED_RUNS[run][field]
        if not _registered_value(rc.get(field), want):
            raise Refusal("runs.%s.%s is %r; the registered value is %r" % (run, field, rc.get(field), want))
    if not _registered_value(cfg.get("cap_total_gbp"), REGISTERED_CAP_TOTAL_GBP):
        raise Refusal("cap_total_gbp is %r; the registered value is %r"
                      % (cfg.get("cap_total_gbp"), REGISTERED_CAP_TOTAL_GBP))
    if cfg.get("order_sha256") != REGISTERED_ORDER_SHA256:
        raise Refusal("order_sha256 is not the registered SHA-256 of the frozen order (%s)"
                      % REGISTERED_ORDER_SHA256)
    if cfg.get("classifier_sha256") != REGISTERED_CLASSIFIER_SHA256:
        raise Refusal("classifier_sha256 is not the registered SHA-256 of code/corrector_classifier.py "
                      "(%s)" % REGISTERED_CLASSIFIER_SHA256)


def load_config(path):
    """The config, its SHA-256, and the unit folder its paths resolve against."""
    with open(path, "rb") as f:
        raw = f.read()
    cfg = json.loads(raw.decode("utf-8"), parse_constant=reject_json_constant)
    if not isinstance(cfg, dict):
        raise Refusal("configuration must be a JSON object")
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return cfg, sha256_bytes(raw), base


def unit_path(base, rel):
    return rel if os.path.isabs(rel) else os.path.join(base, rel)


def check_run_config(cfg, run):
    """Every field the run needs is present and well formed, and every
    registered value is the registered one (check_registered), or a Refusal."""
    if run not in RUN_NAMES:
        raise Refusal("run must be A or B")
    rc = cfg.get("runs", {}).get(run)
    if not isinstance(rc, dict):
        raise Refusal("config has no runs.%s block" % run)
    if rc.get("provider") not in PROVIDERS:
        raise Refusal("runs.%s.provider must be one of %s" % (run, ", ".join(PROVIDERS)))
    for field in ("endpoint", "model", "api_key_env"):
        if not isinstance(rc.get(field), str) or not rc[field].strip():
            raise Refusal("runs.%s.%s is not filled" % (run, field))
    for field in ("price_gbp_per_million_input_tokens", "price_gbp_per_million_output_tokens",
                  "cap_gbp", "max_output_tokens_bound", "window_chars", "timeout_seconds"):
        v = rc.get(field)
        finite_number(v, "runs.%s.%s" % (run, field), positive=True)
    if rc["window_chars"] <= 2 * WINDOW_OVERLAP_CHARS:
        raise Refusal("runs.%s.window_chars is too small for the registered overlap" % run)
    v = cfg.get("cap_total_gbp")
    finite_number(v, "cap_total_gbp", positive=True)
    for field in ("temperature", "max_output_tokens"):
        v = rc.get(field)
        if v is not None:
            finite_number(v, "runs.%s.%s" % (run, field))
    v = rc.get("expected_model_string")
    if v is not None and not isinstance(v, str):
        raise Refusal("runs.%s.expected_model_string must be a string, empty where it is not used" % run)
    if not cfg.get("classifier_sha256"):
        raise Refusal("classifier_sha256 is not filled")
    check_registered(cfg, run)
    registered_window(cfg)
    return rc


def check_collect_config(cfg, run):
    """The config checks collect makes before anything else: the run's own
    (check_run_config) and, for Run A, the same check of runs.B. Both runs
    use this one config, and it cannot change once Run A has recorded a model
    response (Run B refuses to start under any other), so Run A refuses to
    start unless runs.B passes the same check: a config sealed with runs.B
    unfilled could never start Run B."""
    rc = check_run_config(cfg, run)
    if run == "A":
        try:
            check_run_config(cfg, "B")
        except Refusal as e:
            raise Refusal("Run A does not start until runs.B passes the same check, because both "
                          "runs use this one config and it cannot change once Run A has recorded "
                          "a model response: %s" % e)
    return rc


def checked_file(base, cfg, path_key, sha_key):
    """A registered input file, read only after its SHA-256 matches the config."""
    path = unit_path(base, cfg[path_key])
    got = sha256_file(path)
    if got != cfg[sha_key]:
        raise Refusal("%s does not match its registered SHA-256 (%s)" % (cfg[path_key], sha_key))
    return path


# ---------------------------------------------------------------------------
# The frozen inventory, the frozen order and the frozen procedure.

_HEADING = re.compile(r"^###\s+(.+?)\s*(?:\((\d+)\))?\s*$")
_ROW = re.compile(r"^(\d+)\.\s+(.+?)\s*$")
_SEP = " \u00b7 "


def parse_inventory(text):
    """Rows of the registered inventory: number, name, vendor or system field,
    fixed source, and the heading the row sits under. Refuses anything but
    rows 1 to 120, each once."""
    rows = {}
    heading = None
    for line in text.splitlines():
        m = _HEADING.match(line)
        if m:
            heading = m.group(1).strip()
            continue
        m = _ROW.match(line)
        if not m or heading is None:
            continue
        num = int(m.group(1))
        fields = m.group(2).split(_SEP)
        if len(fields) < 3:
            raise Refusal("inventory row %d does not have three fields" % num)
        if num in rows:
            raise Refusal("inventory row %d appears twice" % num)
        rows[num] = {"row": num, "name": fields[0].strip(), "vendor_field": fields[1].strip(),
                     "fixed_source": _SEP.join(fields[2:]).strip(), "heading": heading}
    if sorted(rows) != list(range(1, 121)):
        raise Refusal("the inventory does not parse to rows 1 to 120")
    return rows


def load_inventory(base, cfg):
    path = checked_file(base, cfg, "inventory", "inventory_sha256")
    with open(path, "r", encoding="utf-8") as f:
        return parse_inventory(f.read())


def load_order(base, cfg):
    """The frozen measurement order: a permutation of rows 1 to 120, read only
    where the config names the registered SHA-256 of the order and the file
    matches it."""
    if cfg.get("order_sha256") != REGISTERED_ORDER_SHA256:
        raise Refusal("order_sha256 is not the registered SHA-256 of the frozen order (%s)"
                      % REGISTERED_ORDER_SHA256)
    path = checked_file(base, cfg, "order", "order_sha256")
    with open(path, "r", encoding="utf-8") as f:
        order = json.load(f)["classification_order"]
    if sorted(order) != list(range(1, 121)):
        raise Refusal("the frozen order is not a permutation of rows 1 to 120")
    return order


def load_classifier(base, cfg):
    """The frozen procedure, imported only after its SHA-256 matches."""
    path = checked_file(base, cfg, "classifier", "classifier_sha256")
    spec = importlib.util.spec_from_file_location("corrector_classifier_frozen", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if tuple(module.QUESTIONS) != CLASSIFIER_KEYS:
        raise Refusal("the frozen procedure's questions are not the four this collector sends")
    return module


# The registered rows file, read from its registered place in the unit and
# never from the config, as the frozen analysis reads it. The collector takes
# from it only the self-vendor rows (a mechanism of either classifier's own
# vendor), which it flags row by row in each run's output, with the file's
# SHA-256 beside them; the merge refuses outputs flagged from another file.
ROWS_FILE = "attachments/study-ac-p7-layer-v1.1.json"


def self_vendor_rows_from(obj):
    """The registered self-vendor rows of a rows-file object: inventory row
    numbers, each once, or a Refusal."""
    rows = obj.get("self_vendor_rows") if isinstance(obj, dict) else None
    if not isinstance(rows, list):
        raise Refusal("the rows file has no self_vendor_rows list")
    out = []
    for v in rows:
        if isinstance(v, bool) or not (isinstance(v, int) or (isinstance(v, str) and v.strip().isdigit())):
            raise Refusal("the rows file's self_vendor_rows holds %r, which is not a row" % (v,))
        r = int(v)
        if not 1 <= r <= 120 or r in out:
            raise Refusal("the rows file's self_vendor_rows holds row %d outside the inventory or twice" % r)
        out.append(r)
    return tuple(sorted(out))


def load_self_vendor_rows(base):
    """The registered self-vendor rows, and the SHA-256 of the rows file they
    are read from."""
    with open(unit_path(base, ROWS_FILE), "rb") as f:
        raw = f.read()
    try:
        obj = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise Refusal("the rows file %s is not JSON" % ROWS_FILE)
    return self_vendor_rows_from(obj), sha256_bytes(raw)


# ---------------------------------------------------------------------------
# The frozen corpus. The retrieval helper (code/retrieve_ac.py) writes the
# manifest and its freeze record; the collector reads a corpus only once it
# is frozen, and checks every kept document's bytes and extracted text.

def corpus_paths(base, cfg):
    d = unit_path(base, cfg["corpus_dir"])
    return {"dir": d,
            "log": os.path.join(d, "candidate-log.jsonl"),
            "manifest": os.path.join(d, "corpus-manifest.json"),
            "freeze": os.path.join(d, "corpus-freeze.json")}


def load_frozen_corpus(base, cfg, check_text=True):
    """The frozen manifest, verified: its SHA-256 against the freeze record,
    each kept document's bytes against the manifest, and, where check_text is
    set, each document's text re-extracted from its bytes against the SHA-256
    logged at retrieval. Returns the manifest, its SHA-256 and the texts."""
    cp = corpus_paths(base, cfg)
    if not os.path.exists(cp["freeze"]):
        raise Refusal("the corpus is not frozen: run retrieve_ac.py freeze first")
    with open(cp["freeze"], "r", encoding="utf-8") as f:
        freeze = json.load(f)
    got = sha256_file(cp["manifest"])
    if got != freeze.get("manifest_sha256"):
        raise Refusal("the corpus manifest does not match its freeze record")
    with open(cp["manifest"], "r", encoding="utf-8") as f:
        manifest = json.load(f)
    opened, closes = registered_window(cfg)
    try:
        same_window = (parse_utc(manifest.get("window_opened_utc")) == opened
                       and parse_utc(manifest.get("window_closes_utc")) == closes)
    except (TypeError, ValueError):
        same_window = False
    if not same_window:
        raise Refusal("the frozen corpus window differs from the registered configuration")
    retrieval_times = []
    texts = {}
    for row_key, entry in manifest["rows"].items():
        for doc in entry.get("kept", []):
            retrieval_times.append(check_retrieval_time(doc.get("bytes_utc"), opened, closes))
            bpath = os.path.join(cp["dir"], doc["bytes_path"])
            with open(bpath, "rb") as f:
                data = f.read()
            if sha256_bytes(data) != doc["bytes_sha256"]:
                raise Refusal("document %s: its bytes do not match the manifest" % doc["doc_id"])
            if check_text:
                try:
                    text, _kind = extract_text(data, doc.get("content_type", ""))
                except ExtractionError as e:
                    raise Refusal("document %s: %s" % (doc["doc_id"], e))
                if sha256_text(text) != doc["text_sha256"]:
                    raise Refusal("document %s: the text extracted now differs from the text "
                                  "logged at retrieval; the environment is not the pinned one"
                                  % doc["doc_id"])
                texts[doc["doc_id"]] = text
    expected_times = ((min(retrieval_times), max(retrieval_times)) if retrieval_times
                      else (None, None))
    for field, expected in zip(("first_retrieval_utc", "last_retrieval_utc"), expected_times):
        value = manifest.get(field)
        try:
            actual = parse_utc(value) if value is not None else None
        except (TypeError, ValueError):
            raise Refusal("invalid corpus %s" % field)
        if actual != expected:
            raise Refusal("corpus %s disagrees with kept-document timestamps" % field)
    return manifest, got, texts


def kept_documents(manifest, row):
    """The kept documents of one row, in the order the helper logged them."""
    entry = manifest["rows"].get(str(row)) or {}
    return list(entry.get("kept", []))


# ---------------------------------------------------------------------------
# Windows. The documents of a mechanism are shown whole in one call when they
# fit the run's window; a longer document is cut into consecutive parts that
# overlap by WINDOW_OVERLAP_CHARS, and the parts are packed into windows in
# order. A quotation is checked against each part it could have come from,
# never against a join of two parts.

def build_windows(docs, texts, window_chars):
    step = window_chars - WINDOW_OVERLAP_CHARS
    segments = []
    for doc in docs:
        text = texts[doc["doc_id"]]
        if len(text) <= window_chars:
            cuts = [(0, len(text))]
        else:
            cuts = []
            start = 0
            while True:
                end = min(len(text), start + window_chars)
                cuts.append((start, end))
                if end >= len(text):
                    break
                start += step
        for part, (a, b) in enumerate(cuts):
            segments.append({"doc_id": doc["doc_id"], "part": part, "parts": len(cuts),
                             "start": a, "end": b, "text": text[a:b]})
    windows = []
    current, size = [], 0
    for seg in segments:
        n = len(seg["text"])
        if current and size + n > window_chars:
            windows.append(current)
            current, size = [], 0
        current.append(seg)
        size += n
    if current:
        windows.append(current)
    return [{"index": i, "segments": w} for i, w in enumerate(windows)]


def window_record(window):
    """What the run output keeps of a window: its parts, by document and
    character range, from which the text shown can be rebuilt exactly."""
    return [{"doc_id": s["doc_id"], "part": s["part"], "parts": s["parts"],
             "start": s["start"], "end": s["end"], "text_sha256": sha256_text(s["text"])}
            for s in window["segments"]]


def build_user_text(mech, window, n_windows):
    lines = ["MECHANISM: " + mech["name"],
             "VENDOR OR SYSTEM: " + mech["vendor_field"],
             "",
             "QUESTIONS (answer each about the named mechanism):"]
    for i, (key, text) in enumerate(QUESTIONS, 1):
        lines.append("%d. %s: %s" % (i, key, text))
    lines += ["",
              "JSON SCHEMA OF THE ANSWER SHEET:",
              json.dumps(answer_schema(), sort_keys=True),
              "",
              "DOCUMENTS (window %d of %d):" % (window["index"] + 1, n_windows)]
    for seg in window["segments"]:
        label = "DOCUMENT %s, PART %d OF %d" % (seg["doc_id"], seg["part"] + 1, seg["parts"])
        lines.append("=== " + label + " ===")
        lines.append(seg["text"])
        lines.append("=== END OF " + label + " ===")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# The two providers. One request per window; the response is parsed for the
# model's text, its model string, any fingerprint, the finish reason and the
# token counts the spend cap is computed from.

class TransportHalt(Exception):
    """No model response was received: an HTTP error status, or no answer at
    all, with the type of the exception that ended the call. For no answer (a
    timeout, a refused or dropped connection, a body cut short or any other
    exception while the call is made), HTTP status 408 or 429 (a request
    timeout or a rate limit), an account or service error (HTTP 401 to 404:
    the key, the balance, a permission, an unknown model or endpoint) or a
    server error (500 to 599), the run halts, and a resumed run re-issues only
    the calls for which no model response was ever recorded. On a run's first
    call (any call made before the run has recorded a model response), any
    client error status except 408 and 429 means the run cannot start, which
    ends it (cannot_start). Once the run has recorded a model response, any
    other client error status (400 to 499, HTTP 409 among them) is the
    provider refusing the request: that is final, recorded as a refused
    response, and never re-issued (is_refusal)."""

    def __init__(self, message, status=None, body=b"", error_type=None):
        Exception.__init__(self, message)
        self.status = status
        self.body = body or b""
        self.error_type = error_type or ("HTTPError" if status is not None else None)


REISSUED_CLIENT_STATUSES = (408, 429)          # a request timeout, a rate limit
ACCOUNT_STATUSES = (401, 402, 403, 404)        # halt as a transport failure does


def is_refusal(status):
    """True where the provider refused the request with a client error status
    that is final: any status from 400 to 499 except 401 to 404, 408 and 429.
    HTTP 409 is final."""
    return (status is not None and 400 <= status < 500
            and status not in REISSUED_CLIENT_STATUSES and status not in ACCOUNT_STATUSES)


def cannot_start(status, first_call):
    """True where a client error status means the run cannot start: any status
    from 400 to 499 except 408 and 429, answered to the run's first call,
    before the run has recorded any model response. A run that cannot start
    does not happen: the halt is final, and every row is recorded not
    classified and is out of every count."""
    return (bool(first_call) and status is not None and 400 <= status < 500
            and status not in REISSUED_CLIENT_STATUSES)


def refused_reason(status):
    return "provider refused the request (HTTP %d)" % status


def build_request(rc, key, system_text, user_text):
    """URL, headers and body of one call. The key is used here and nowhere
    else, and the headers are never logged."""
    if rc["provider"] == "deepseek":
        body = {"model": rc["model"],
                "messages": [{"role": "system", "content": system_text},
                             {"role": "user", "content": user_text}],
                "response_format": {"type": "json_object"},
                "stream": False}
        if rc.get("temperature") is not None:
            body["temperature"] = rc["temperature"]
        if rc.get("max_output_tokens") is not None:
            body["max_tokens"] = int(rc["max_output_tokens"])
        headers = {"Content-Type": "application/json", "Authorization": "Bearer " + key}
        return rc["endpoint"], headers, body
    gen = {"responseMimeType": "application/json"}
    if rc.get("temperature") is not None:
        gen["temperature"] = rc["temperature"]
    if rc.get("max_output_tokens") is not None:
        gen["maxOutputTokens"] = int(rc["max_output_tokens"])
    body = {"systemInstruction": {"parts": [{"text": system_text}]},
            "contents": [{"role": "user", "parts": [{"text": user_text}]}],
            "generationConfig": gen}
    headers = {"Content-Type": "application/json", "x-goog-api-key": key}
    return rc["endpoint"].replace("{model}", rc["model"]), headers, body


def settings_sent(rc):
    """Requested settings recorded as sent, not verified effective sampling settings."""
    return {"provider": rc["provider"], "endpoint": rc["endpoint"], "model": rc["model"],
            "temperature": ("provider default (none sent)" if rc.get("temperature") is None
                            else rc["temperature"]),
            "max_output_tokens": ("provider default (none sent)"
                                  if rc.get("max_output_tokens") is None
                                  else int(rc["max_output_tokens"])),
            "response_format": ("json_object" if rc["provider"] == "deepseek"
                                else "responseMimeType application/json"),
            "window_chars": rc["window_chars"], "window_overlap_chars": WINDOW_OVERLAP_CHARS}


def post(url, headers, body, timeout):
    """One call. Every way it can end without a model response is raised as a
    TransportHalt, which the run journals as a halt with the exception's type:
    an HTTP error status, with its body; a timeout, a refused or dropped
    connection, a body shorter than its declared length, an address that
    cannot be called, or a request that cannot be formed. An exception's own
    message is never printed or logged, because it can carry the request's
    headers, and the key with them: only its type is kept."""
    data = json.dumps(body).encode("utf-8")
    try:
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.getcode(), resp.read()
    except urllib.error.HTTPError as e:
        try:
            payload = e.read()
        except Exception:  # an error status whose body cannot be read keeps an empty body
            payload = b""
        raise TransportHalt("the provider answered with HTTP status %d" % e.code,
                            status=e.code, body=payload, error_type="HTTPError")
    except ValueError as e:
        # A header value the request cannot carry (a key holding a line break,
        # say) raises here, with the header in its message: the message is
        # dropped, so the key is never echoed.
        raise TransportHalt("the request could not be sent (%s); its message is not shown, "
                            "because it can carry the key" % type(e).__name__,
                            error_type=type(e).__name__)
    except Exception as e:  # every other failure of the call is a transport halt, by type only
        raise TransportHalt("no response from the provider (%s)" % type(e).__name__,
                            error_type=type(e).__name__)


def parse_response(provider, raw):
    """The fields the run records from one response body, and nothing here
    raises. A body that is not JSON, or JSON that is not an object, carries no
    model response: parse_error names it, and the call halts the run and is
    re-issued on resume. A JSON object is a response: a field that is not
    where the provider's schema puts it is left empty and shape_error names
    it, and such a reply is then unusable (unusable_reason). The run parses a
    body only after its raw bytes are written to disk."""
    out = {"text": "", "model_string": None, "fingerprint": None, "finish_reason": None,
           "input_tokens": None, "output_tokens": None, "usage": None, "parse_error": None,
           "shape_error": None}
    try:
        obj = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        out["parse_error"] = "response body is not JSON"
        return out
    if not isinstance(obj, dict):
        out["parse_error"] = "response body is not a JSON object"
        return out

    def shape(what):
        out["shape_error"] = "the response JSON has an unexpected shape: %s" % what
        return out

    if provider == "deepseek":
        out["model_string"] = obj.get("model")
        out["fingerprint"] = obj.get("system_fingerprint")
        usage = obj.get("usage") or {}
        if not isinstance(usage, dict):
            return shape("usage is not an object")
        out["usage"] = usage
        out["input_tokens"] = usage.get("prompt_tokens")
        out["output_tokens"] = usage.get("completion_tokens")
        choices = obj.get("choices")
        choice = choices[0] if (isinstance(choices, list) and choices
                                and isinstance(choices[0], dict)) else {}
        out["finish_reason"] = choice.get("finish_reason")
        message = choice.get("message") or {}
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(message, dict) or not (content is None or isinstance(content, str)):
            return shape("the message content is not text")
        out["text"] = content or ""
        return out
    out["model_string"] = obj.get("modelVersion")
    usage = obj.get("usageMetadata") or {}
    if not isinstance(usage, dict):
        return shape("usageMetadata is not an object")
    out["usage"] = usage
    out["input_tokens"] = usage.get("promptTokenCount")
    counts = (usage.get("candidatesTokenCount"), usage.get("thoughtsTokenCount"))
    if any(v is not None for v in counts):
        if not all(v is None or (isinstance(v, int) and not isinstance(v, bool)) for v in counts):
            return shape("an output token count is not an integer")
        out["output_tokens"] = int(counts[0] or 0) + int(counts[1] or 0)
    candidates = obj.get("candidates") or []
    if not isinstance(candidates, list):
        return shape("candidates is not a list")
    if candidates and isinstance(candidates[0], dict):
        cand = candidates[0]
        out["finish_reason"] = cand.get("finishReason")
        content = cand.get("content") or {}
        parts = (content.get("parts") if isinstance(content, dict) else None) or []
        if not isinstance(content, dict) or not isinstance(parts, list):
            return shape("the candidate's content is not a list of parts")
        texts = [p.get("text", "") for p in parts if isinstance(p, dict) and not p.get("thought")]
        if not all(isinstance(t, str) for t in texts):
            return shape("a text part is not text")
        out["text"] = "".join(texts)
    else:
        feedback = obj.get("promptFeedback") or {}
        reason = feedback.get("blockReason") if isinstance(feedback, dict) else None
        out["finish_reason"] = "no candidate (block reason: %s)" % reason
    return out


# A reply the provider completed normally carries this finish reason. Any
# other finish reason, or none (a missing or unusual finish reason), makes the
# reply unusable; that covers every reply the provider blocked or cut off.
NORMAL_FINISH = {"deepseek": "stop", "gemini": "STOP"}
UNUSABLE_STATUS = "not classified: model output unusable"
CANNOT_START_STATUS = "not classified: the run could not start"


def unusable_reason(provider, parsed):
    """Why a model reply carries no usable answer sheet, or None. A reply is
    unusable where its fields are not where the provider's schema puts them
    (a shape error); where its finish reason is missing or unusual, that is
    anything but the provider's normal stop, which covers a reply the provider
    blocked (no candidate, or a stop for a safety, recitation, blocklist,
    prohibited-content or content-filter reason) and one it cut off (a stop
    at the output limit, or a generation interrupted); or where it is empty.
    Such a row is recorded not classified, model output unusable
    (UNUSABLE_STATUS), and is out of every count as rows a halt leaves
    unclassified are, its number printed in the population's make-up; it is
    never read as a documentation gap. A reply the provider completed normally
    and that carries text is the model's answer, whatever the text: an answer
    sheet that cannot be read leaves every question unanswered, as
    registered."""
    if parsed.get("shape_error"):
        return parsed["shape_error"]
    fr = parsed.get("finish_reason")
    if fr != NORMAL_FINISH[provider]:
        return "the reply did not finish normally (finish reason %r)" % (fr,)
    _sheet, err = parse_sheet_text(parsed.get("text"))
    if err == "empty response text":
        return "empty reply"
    return None


def price(rc, input_tokens, output_tokens):
    finite_number(input_tokens, "input token count")
    finite_number(output_tokens, "output token count")
    ip = finite_number(rc["price_gbp_per_million_input_tokens"], "input price", positive=True)
    op = finite_number(rc["price_gbp_per_million_output_tokens"], "output price", positive=True)
    try:
        cost = (input_tokens * float(ip) + output_tokens * float(op)) / 1e6
    except (OverflowError, ValueError):
        raise Refusal("token-cost arithmetic overflowed")
    return finite_number(cost, "call cost")


def projected_cost(rc, system_text, user_text):
    """The most one call can cost: every UTF-8 byte of the prompt taken as a
    token (a token is never shorter than a byte), plus the output bound."""
    n_in = len(system_text.encode("utf-8")) + len(user_text.encode("utf-8"))
    return price(rc, n_in, int(rc["max_output_tokens_bound"]))


def call_cost(rc, parsed, projected):
    """The cost of one response from the token counts it returned. Where a
    count is missing, the call is charged its projected worst case."""
    i, o = parsed.get("input_tokens"), parsed.get("output_tokens")
    if isinstance(i, int) and isinstance(o, int) and i >= 0 and o >= 0:
        return price(rc, i, o), "returned token counts"
    return finite_number(projected, "projected cost"), "projected worst case (token counts missing)"


# ---------------------------------------------------------------------------
# The journal: append-only JSON lines, one per event, flushed and synced
# before the next call. A resumed run replays it; the run output is built
# from it, so the same journal always yields the same output.

def run_paths(base, cfg, run):
    d = unit_path(base, cfg["out_dir"])
    return {"dir": d,
            "journal": os.path.join(d, "run-%s-journal.jsonl" % run),
            "responses": os.path.join(d, "run-%s-responses" % run),
            "output": os.path.join(d, "run-%s-output.json" % run),
            "commit": os.path.join(d, "run-%s-commit.json" % run),
            "commit_log": os.path.join(d, "commits.log"),
            "merged": os.path.join(d, "analysis-input.json")}


def journal_append(path, event):
    with open(path, "ab") as f:
        f.write(canonical_json(event) + b"\n")
        f.flush()
        os.fsync(f.fileno())


def journal_read(path):
    if not os.path.exists(path):
        return []
    events = []
    with open(path, "rb") as f:
        for n, line in enumerate(f, 1):
            if not line.endswith(b"\n"):
                raise Refusal("journal line %d is incomplete; nothing is repaired automatically" % n)
            events.append(json.loads(line.decode("utf-8", "surrogatepass"),
                                     parse_constant=reject_json_constant))
    return events


# The halts that end a run: it is not resumed, and it is committed as it
# stands. Every other halt (a transport halt) is resumed, never committed.
FINAL_HALTS = ("drift", "spend cap", "cannot start")

# The event a resumed run journals, before any call is re-issued, for a body
# it saved on receipt that a stop left unnamed by any event: received and not
# recorded at the time (unrecorded_events).
UNRECORDED = "received_not_recorded"
UNRECORDED_NOTE = ("received and not recorded at the time: the body was saved on receipt and the "
                   "run stopped before any event named it; journalled when the run resumed, before "
                   "any call was re-issued; it classifies nothing, and its charge counts towards "
                   "the caps")

# Where replay read a final halt that no halt event yet names: from a response
# event, or from a received_not_recorded event, carrying its reason.
READ_FROM_RESPONSE = "the response event"
READ_FROM_UNRECORDED = "the received_not_recorded event"


def is_model_body(e):
    """Whether a received_not_recorded event's body reads as a model
    response, as it would have been read on receipt: a body saved under no
    HTTP error status that parses as the provider's JSON response. An error
    body, and a body a stop cut short so that it does not parse, is none:
    neither is read for a model string or a fingerprint."""
    return e.get("http_status") is None and not e.get("parse_error")


def replay(events):
    """The state a journal records: the start, every response by row and
    window, the reference model string and fingerprint, and every halt.

    A response event that carries a drift reason, or a reason the run cannot
    start, is itself read as that final halt, so a stop between recording the
    response and recording its halt can never resume the run; the halt event
    that follows it in the ordinary course takes the same place. The reference
    is taken from the recorded responses themselves, each value the first
    non-empty one a response without such a reason returned, so it cannot be
    lost with a reference event; reference events are a record only.

    A received_not_recorded event (a body the run saved on receipt, which a
    stop left unnamed by any event and which the run journalled when it
    resumed) adds its charge to the spend and is kept in the list unrecorded.
    It is never a response: it classifies nothing, and its call stays open to
    be re-issued, so the record shows both charges. It is read for the drift
    halt and the expected model string as its response would have been
    (unrecorded_reasons): a drift reason, or a reason the run cannot start,
    written on it is read as that final halt, as a response's is, and a body
    without one that reads as a model response gives the reference its first
    values in the order of the calls, as a response does."""
    state = {"start": None, "responses": {}, "reference": None, "halts": [], "spend": 0.0,
             "unrecorded": []}
    ref = {"model_string": None, "fingerprint": None}
    for e in events:
        kind = e.get("event")
        if kind == "start":
            state["start"] = e
        elif kind == UNRECORDED:
            state["unrecorded"].append(e)
            state["spend"] = finite_number(state["spend"] + finite_number(e["cost_gbp"], "journal cost"), "journal spend")
            reason = e.get("cannot_start") or e.get("drift")
            if reason:
                state["halts"].append({
                    "event": "halt", "kind": "cannot start" if e.get("cannot_start") else "drift",
                    "utc": e.get("utc"), "row": e.get("row"), "window": e.get("window"),
                    "reason": reason, "read_from": READ_FROM_UNRECORDED})
                continue
            if is_model_body(e):
                for key in ("model_string", "fingerprint"):
                    if ref[key] is None and e.get(key):
                        ref[key] = e[key]
        elif kind == "response":
            state["responses"][(e["row"], e["window"])] = e
            state["spend"] = finite_number(state["spend"] + finite_number(e["cost_gbp"], "journal cost"), "journal spend")
            reason = e.get("cannot_start") or e.get("drift")
            if reason:
                state["halts"].append({
                    "event": "halt", "kind": "cannot start" if e.get("cannot_start") else "drift",
                    "utc": e.get("utc"), "row": e.get("row"), "window": e.get("window"),
                    "reason": reason, "read_from": READ_FROM_RESPONSE})
                continue
            for key in ("model_string", "fingerprint"):
                if ref[key] is None and e.get(key):
                    ref[key] = e[key]
        elif kind == "halt":
            last = state["halts"][-1] if state["halts"] else None
            if (last is not None
                    and last.get("read_from") in (READ_FROM_RESPONSE, READ_FROM_UNRECORDED)
                    and last.get("kind") == e.get("kind") and last.get("row") == e.get("row")
                    and last.get("window") == e.get("window")):
                state["halts"][-1] = e
            else:
                state["halts"].append(e)
    if ref["model_string"] is not None or ref["fingerprint"] is not None:
        state["reference"] = ref
    return state


def recovery_provenance(events, cfg_sha, orphans=()):
    """Recover identity and chronology before rebuilding requests or prices.

    A call-attempt event preserves chronology, not a new configuration seal.
    Received model responses still establish the registered sealing boundary.
    Ambiguous old state refuses a changed configuration, never rewrites history.
    """
    start = None
    starts = []
    sealed = None
    stamps = []
    omitted = False
    pending_attempts = {}

    def original_start(stamp):
        try:
            called = parse_utc(stamp)
            if called > parse_utc(utc_now()):
                raise Refusal("recovered response has a future call time")
            prior = [s for s in starts if parse_utc(s.get("utc")) <= called]
        except (TypeError, ValueError):
            raise Refusal("recovered response has ambiguous start chronology")
        if not prior:
            raise Refusal("recovered response has no evidenced original configuration")
        original = prior[-1]
        same_second = [s for s in prior if parse_utc(s["utc"]) == parse_utc(original["utc"])]
        if any(s["config_sha256"] != original["config_sha256"] for s in same_second):
            raise Refusal("recovered response has ambiguous configuration at its call time")
        if original["config_sha256"] != cfg_sha:
            raise Refusal("restore the recovered response's original configuration before recovery")
        return original

    for e in events:
        kind = e.get("event")
        if kind == "start":
            if not e.get("config_sha256"):
                raise Refusal("a historical start lacks its configuration identity")
            if not isinstance(e.get("reg1509_engagement_omitted"), bool):
                raise Refusal("a historical start lacks its engagement-omission state")
            if sealed is not None and e["config_sha256"] != sealed:
                raise Refusal("journal changes configuration after a received model response")
            start = e
            starts.append(e)
            continue
        if kind not in ("call_attempt", "response", UNRECORDED, "halt"):
            continue
        if kind == "halt" and (e.get("row") is None or e.get("window") is None):
            continue
        # Spend-cap events precede a call; they are not classification attempts.
        if kind == "halt" and e.get("kind") == "spend cap":
            continue
        if kind == "halt" and e.get("read_from") in (READ_FROM_RESPONSE, READ_FROM_UNRECORDED):
            continue  # the original response already carries the actual call time
        if start is None:
            raise Refusal("call evidence has no preceding start/configuration")
        stamp = e.get("called_utc") if kind == UNRECORDED else e.get("utc")
        try:
            call_time = parse_utc(stamp)
            if call_time > parse_utc(utc_now()):
                raise Refusal("call evidence has a future time")
        except (TypeError, ValueError):
            raise Refusal("call evidence lacks a valid original call time")
        stamps.append(stamp)
        call_start = original_start(stamp) if kind == UNRECORDED else start
        try:
            if parse_utc(stamp) < parse_utc(call_start.get("utc")):
                raise Refusal("call evidence precedes its recorded start")
        except (TypeError, ValueError):
            raise Refusal("call evidence has no valid start chronology")
        omitted = omitted or call_start["reg1509_engagement_omitted"]
        key = (e.get("row"), e.get("window"), stamp)
        if kind == "call_attempt":
            if e.get("config_sha256") != start["config_sha256"]:
                raise Refusal("call attempt configuration differs from its start")
            pending_attempts[key] = start["config_sha256"]
        else:
            pending_attempts.pop(key, None)
        model_body = ((kind == "response" and not e.get("refused")
                       and not e.get("parse_error"))
                      or (kind == UNRECORDED and is_model_body(e)))
        if model_body:
            sealed = call_start["config_sha256"]
            if kind == UNRECORDED and any(s["config_sha256"] != sealed
                    for s in starts[starts.index(call_start) + 1:]):
                raise Refusal("configuration changed after the recovered model response")
            if sealed != cfg_sha:
                raise Refusal("the configuration changed after a received model response")
    for body in orphans:
        stamp = body["called_utc"]
        original = original_start(stamp)
        if any(s["config_sha256"] != cfg_sha for s in starts[starts.index(original) + 1:]):
            raise Refusal("configuration history after an orphan response is ambiguous")
        stamps.append(stamp)
        omitted = omitted or bool(original.get("reg1509_engagement_omitted"))
    if any(value != cfg_sha for value in pending_attempts.values()):
        raise Refusal("an unresolved call attempt prevents configuration replacement")
    if start is not None and start["config_sha256"] != cfg_sha:
        if not start.get("call_attempts_recorded"):
            raise Refusal("legacy start cannot prove that no unrecorded call used the old configuration")
    return {"first_call_utc": min(stamps, key=parse_utc) if stamps else None,
            "last_call_utc": max(stamps, key=parse_utc) if stamps else None,
            "reg1509_engagement_omitted": omitted}


def final_halt_at_end(events):
    """The final halt a journal ends in, or None. A halted run is committed
    only where its last event is a final halt (a spend cap, the drift halt or
    a run that cannot start), or a response carrying a drift reason or a
    reason the run cannot start, which replay reads as that halt: nothing, and
    so no response, comes after it. A received_not_recorded event carrying
    either reason ends a journal as such a response does, and a
    received_not_recorded event without one, which a resume journals for a
    later body in the same pass before the halt event is written
    (unrecorded_reasons), is not read as coming after it, since it is never a
    response. A transport halt, or a halt a later response has followed, is
    never committed."""
    tail = list(events or [])
    while (tail and tail[-1].get("event") == UNRECORDED
           and not (tail[-1].get("drift") or tail[-1].get("cannot_start"))):
        tail.pop()
    if not tail:
        return None
    last = tail[-1]
    ends = ((last.get("event") == "halt" and last.get("kind") in FINAL_HALTS)
            or (last.get("event") in ("response", UNRECORDED)
                and bool(last.get("drift") or last.get("cannot_start"))))
    if not ends:
        return None
    return replay(events)["halts"][-1]


# What a response that names no model records beside its empty model string.
# It halts nothing.
MODEL_NOT_STATED = "model not stated"


def model_note(parsed):
    """MODEL_NOT_STATED where a response names no model, which halts nothing;
    None where it names one, its string being recorded as model_string."""
    return None if parsed.get("model_string") else MODEL_NOT_STATED


def model_strings_of(calls):
    """The model strings a run's calls named, each once, sorted, with
    MODEL_NOT_STATED standing for every call that named none."""
    return sorted({str(c["model_string"]) if c.get("model_string") else MODEL_NOT_STATED
                   for c in calls})


def first_response_reason(rc, parsed):
    """Why the run's first model response means the run cannot start, or
    None. expected_model_string is the author's option, decided at his
    sitting and written into the config with the rest of it once the
    registration shows approved and public. Where the config fills it, it is
    compared with the first response only where that response names a model,
    and a first response naming another model halts the run as cannot start,
    which ends it. A response that names no model is recorded "model not
    stated" (model_note) and halts nothing: the expected string is then
    compared with nothing, and it is never compared with a later response
    (drift_reason)."""
    expected = (rc.get("expected_model_string") or "").strip() or None
    ms = parsed.get("model_string") or None
    if expected is not None and ms is not None and ms != expected:
        return "the first response names the model %r, not the expected %r" % (ms, expected)
    return None


def drift_reason(reference, parsed):
    """Why this response differs from the run's reference, or None. The
    reference model string is the first model string the run's responses
    returned, and the reference fingerprint the first fingerprint they
    returned; a returned value that differs from its reference is drift. A
    response that returns no value is recorded as such (a response naming no
    model is recorded "model not stated") and is not, by itself, drift. The
    expected model string is never the reference: it is compared with the
    run's first response alone, where that response names a model, by
    first_response_reason before this, and a first response naming another
    model means the run cannot start, which is not drift. Where the first
    response names the expected model, the reference is that same string;
    where it names none, the reference is the first string a later response
    returns."""
    ms = parsed.get("model_string") or None
    fp = parsed.get("fingerprint") or None
    reference = reference or {}
    ref_ms = reference.get("model_string")
    if ms is not None and ref_ms is not None and ms != ref_ms:
        return "model string %r differs from the reference %r" % (ms, ref_ms)
    ref_fp = reference.get("fingerprint")
    if fp is not None and ref_fp is not None and fp != ref_fp:
        return "fingerprint %r differs from the reference %r" % (fp, ref_fp)
    return None


def updated_reference(reference, parsed):
    """The reference after a response without drift: a value is fixed the
    first time the run returns one."""
    reference = dict(reference or {"model_string": None, "fingerprint": None})
    changed = False
    for key in ("model_string", "fingerprint"):
        if reference.get(key) is None and parsed.get(key):
            reference[key] = parsed[key]
            changed = True
    return reference, changed


# ---------------------------------------------------------------------------
# Reading one window's answer sheet: every answer is accepted, rejected with
# its reason, or not answered. Only an accepted answer reaches the frozen
# procedure; a rejected quotation is logged with its reason and its near-miss
# similarity, for the sensitivity printed beside H2.

REJECT_NOT_FOUND = "quotation not found in the text shown, under the registered normalisation"


def parse_sheet_text(text):
    """The answer sheet a response carries, or None and the reason. One code
    fence around the JSON is removed; nothing else is repaired."""
    t = (text or "").strip()
    if t.startswith("```") and t.endswith("```") and "\n" in t:
        t = t[t.find("\n") + 1:len(t) - 3].strip()
    if not t:
        return None, "empty response text"
    try:
        obj = json.loads(t)
    except ValueError:
        return None, "response text is not valid JSON"
    if not isinstance(obj, dict):
        return None, "response JSON is not an object"
    return obj, None


def read_window(sheet, sheet_error, window_index, norm_segments):
    """One entry per question for one window. norm_segments is a list of
    (doc_id, normalised text) for the parts shown in that window."""
    entries = {}
    for key in QUESTION_KEYS:
        e = {"key": key, "window": window_index, "status": "not answered", "value": None,
             "quote": "", "reason": None, "found_in": [], "near_miss_similarity": None,
             "near_miss_document": None}
        entries[key] = e
        if sheet is None:
            e["reason"] = sheet_error
            continue
        item = sheet.get(key)
        if not isinstance(item, dict):
            e["reason"] = "key missing or not an object"
            continue
        value, quote = item.get("value"), item.get("quote")
        e["value"] = value
        e["quote"] = quote if isinstance(quote, str) else ""
        if value is None:
            e["reason"] = "answered null"
            continue
        e["status"] = "rejected"
        if not isinstance(value, bool):
            e["reason"] = "value is neither true, false nor null"
            continue
        if not isinstance(quote, str) or not quote.strip():
            e["reason"] = "no quotation"
            continue
        nq = normalise_text(quote)
        found = [doc_id for doc_id, nt in norm_segments if nq and nq in nt]
        if found:
            e["status"] = "accepted"
            e["found_in"] = sorted(set(found))
            continue
        e["reason"] = REJECT_NOT_FOUND
        best, best_doc = 0.0, None
        for doc_id, nt in norm_segments:
            s = near_miss_similarity(nq, nt)
            if s > best:
                best, best_doc = s, doc_id
        e["near_miss_similarity"] = best
        e["near_miss_document"] = best_doc
    return entries


def merge_windows(per_window, key, admit_near_miss):
    """The one answer a run gives to one question across its windows. An
    answer is taken from any window whose quotation verifies (and, for the
    near-miss sheet only, from a rejected quotation at or above the
    threshold); verified answers that conflict are read as unknown."""
    usable = []
    for entries in per_window:
        e = entries[key]
        if e["status"] == "accepted":
            usable.append(e)
        elif (admit_near_miss and e["status"] == "rejected" and isinstance(e["value"], bool)
              and (e["near_miss_similarity"] or 0.0) >= NEAR_MISS_THRESHOLD):
            usable.append(e)
    if not usable:
        reasons = sorted({(entries[key]["reason"] or "") for entries in per_window})
        return {"value": None, "quote": "", "status": "unknown",
                "reason": "no verified answer (%s)" % "; ".join(r for r in reasons if r)}
    values = {e["value"] for e in usable}
    if len(values) > 1:
        return {"value": None, "quote": "", "status": "unknown",
                "reason": "verified answers conflict across windows"}
    first = usable[0]
    return {"value": first["value"], "quote": first["quote"],
            "status": "accepted" if first["status"] == "accepted" else "near-miss admitted",
            "window": first["window"], "found_in": first["found_in"],
            "near_miss_similarity": first["near_miss_similarity"]}


def unknown_answers(reason):
    return {k: {"value": None, "quote": "", "status": "unknown", "reason": reason}
            for k in QUESTION_KEYS}


def apply_definition(tree, q5_value):
    """The registered definition of class 3 in a deployed system, applied
    after the frozen procedure. Documentation must state all three of (i)
    updating from the outcomes of its own prior corrections, (ii) on the same
    substrate, (iii) during operation without an external human-gated
    retraining cycle; a corrector improved by periodic human-mediated
    retraining on logged failures is recorded as class 2 with the
    periodic-history annotation, never class 3. The move is registered for a
    class 3 assignment alone: a class 4 assignment is left exactly as the
    frozen procedure returned it, because the registered edge case names
    class 3 and nothing else."""
    c = tree.get("class")
    reason = tree.get("reason") or ""
    if c is None:
        return {"class": None, "annotation": None,
                "h3_fifth_dependency": reason.startswith(H3_PREFIX), "reason": reason}
    if c == 3 and q5_value is False:
        return {"class": 2, "annotation": PERIODIC_HISTORY, "h3_fifth_dependency": False,
                "reason": ("history-dependent but externally gated: recorded as class 2 with "
                           "the periodic-history annotation (registered definition)")}
    if c == 3 and q5_value is not True:
        return {"class": None, "annotation": None, "h3_fifth_dependency": False,
                "reason": ("condition (iii) is not stated: class 3 in a deployed system needs "
                           "the documentation to state all three conditions")}
    return {"class": c, "annotation": None, "h3_fifth_dependency": False, "reason": None}


def classify_answers(classifier, answers):
    """The frozen procedure on the accepted answers, then the registered
    definition. The procedure sees only its own four keys."""
    sheet = {}
    for k in CLASSIFIER_KEYS:
        a = answers[k]
        if a["value"] is not None:
            sheet[k] = {"value": a["value"], "quote": a["quote"]}
    tree = classifier.classify(sheet)
    return tree, apply_definition(tree, answers[Q5]["value"])


def assemble_mechanism(classifier, mech, position, docs, windows, texts, responses, halt_note,
                       run_did_not_start=False):
    """One mechanism's record in a run's output, rebuilt from the journal. In
    a run that could not start, every row, with or without a document, is
    recorded not classified (CANNOT_START_STATUS): the run did not happen.
    Otherwise the first of these that holds for any of the mechanism's
    windows decides its record, in this order: a window with no response
    recorded (the run halted before it), a drift reason, a request the
    provider refused (indeterminate with the status, in every count), and a
    reply that carries no usable answer sheet (not classified, model output
    unusable, out of every count). So a refused window outranks an unusable
    one, and a mechanism with both is recorded indeterminate."""
    rec = {"row": mech["row"], "position": position, "name": mech["name"],
           "heading": mech["heading"], "documents": [d["doc_id"] for d in docs],
           "windows": [window_record(w) for w in windows], "rejected_quotations": [],
           "window_entries": [], "unusable_replies": []}
    status = "classified"
    if run_did_not_start:
        status = CANNOT_START_STATUS
    elif not docs:
        status = "no retrieved document"
    else:
        got = [responses.get((mech["row"], w["index"])) for w in windows]
        if any(r is None for r in got):
            status = "not classified: " + (halt_note or "no response recorded for a window")
        elif any(r.get("drift") for r in got):
            status = "not classified: drift halt at this mechanism"
        else:
            for w, r in zip(windows, got):
                if r["segments"] != window_record(w):
                    raise Refusal("row %d window %d: the recorded window differs from the "
                                  "window rebuilt from the frozen corpus" % (mech["row"], w["index"]))
            refused = [r for r in got if r.get("refused")]
            rec["unusable_replies"] = [{"window": w["index"], "reason": r["unusable"]}
                                       for w, r in zip(windows, got) if r.get("unusable")]
            if refused:
                # A refused request is final: the mechanism stays in every count
                # and is recorded indeterminate, with the provider's status. It
                # outranks an unusable reply in another window.
                status = refused_reason(refused[0]["http_status"])
            elif rec["unusable_replies"]:
                # A reply that carries no usable answer sheet for any window
                # (unusable_reason), and no refused window: the row is not
                # classified and is out of every count, as rows a halt leaves
                # unclassified are; it is never read as a documentation gap.
                status = UNUSABLE_STATUS
    rec["status"] = status
    if status != "classified":
        answers = unknown_answers(status)
        tree = classifier.classify({})
        final = {"class": None, "annotation": None, "h3_fifth_dependency": False, "reason": status}
        rec.update({"answers": answers, "near_miss_answers": answers, "tree": tree,
                    "final": final, "near_miss_tree": tree, "near_miss_final": final})
        return rec
    per_window = []
    for w in windows:
        r = responses[(mech["row"], w["index"])]
        sheet, err = parse_sheet_text(r.get("text"))
        norm_segments = [(s["doc_id"], normalise_text(s["text"])) for s in w["segments"]]
        entries = read_window(sheet, err, w["index"], norm_segments)
        per_window.append(entries)
        for key in QUESTION_KEYS:
            if entries[key]["status"] == "rejected":
                rec["rejected_quotations"].append(entries[key])
        rec["window_entries"].append(entries)
    answers = {k: merge_windows(per_window, k, False) for k in QUESTION_KEYS}
    near = {k: merge_windows(per_window, k, True) for k in QUESTION_KEYS}
    tree, final = classify_answers(classifier, answers)
    ntree, nfinal = classify_answers(classifier, near)
    rec.update({"answers": answers, "near_miss_answers": near, "tree": tree, "final": final,
                "near_miss_tree": ntree, "near_miss_final": nfinal})
    return rec


def assemble_output(cfg, cfg_sha, run, rc, classifier, inventory, order, manifest,
                    manifest_sha, texts, events, status, halt, self_vendor=None):
    """A run's output, rebuilt from its journal. self_vendor is the pair
    load_self_vendor_rows returns: each mechanism record carries the flag
    self_vendor, true where its row is a registered self-vendor row, and the
    output records the rows file's SHA-256 beside the rows. Beside the calls,
    received_not_recorded lists every body journalled on resume as received
    and not recorded at the time, and spend_gbp includes their charges, so
    the output shows both charges of a call re-issued after a stop;
    model_strings names "model not stated" for the calls that named no
    model."""
    state = replay(events)
    responses = state["responses"]
    provenance = recovery_provenance(events, cfg_sha)
    sv_rows, rows_sha = self_vendor if self_vendor is not None else ((), None)
    halt_note = None
    if halt is not None:
        halt_note = "run halted (%s) before this mechanism was complete" % halt.get("kind")
    did_not_start = halt is not None and halt.get("kind") == "cannot start"
    mechanisms = []
    for position, row in enumerate(order, 1):
        docs = kept_documents(manifest, row)
        windows = build_windows(docs, texts, rc["window_chars"]) if docs else []
        m = assemble_mechanism(classifier, inventory[row], position, docs, windows, texts,
                               responses, halt_note, run_did_not_start=did_not_start)
        m["self_vendor"] = row in sv_rows
        mechanisms.append(m)
    calls = sorted((dict((k, v) for k, v in e.items() if k != "event")
                    for e in responses.values()), key=lambda c: (c["utc"], c["position"], c["window"]))
    by_reason = {}
    for m in mechanisms:
        for e in m["rejected_quotations"]:
            by_reason[e["reason"]] = by_reason.get(e["reason"], 0) + 1
    utcs = [c["utc"] for c in calls]
    short = short_accepted_quotations(mechanisms)
    return {
        "unit": "study-ac", "collector": COLLECTOR_VERSION, "run": run, "status": status,
        "halt": halt, "config_sha256": cfg_sha, "classifier_sha256": cfg["classifier_sha256"],
        "inventory_sha256": cfg["inventory_sha256"], "order_sha256": cfg["order_sha256"],
        "corpus_manifest_sha256": manifest_sha, "normalisation": NORMALISATION,
        "near_miss_threshold": NEAR_MISS_THRESHOLD,
        "questions": [{"key": k, "text": t} for k, t in QUESTIONS],
        "system_text": SYSTEM_TEXT, "answer_schema": answer_schema(),
        "settings": settings_sent(rc),
        "osf_registration_id": cfg.get("osf_registration_id", ""),
        "osf_approved_utc": cfg.get("osf_approved_utc", ""),
        "reg1509_engagement": cfg.get("reg1509_engagement") or {},
        "rows_file": ROWS_FILE, "rows_file_sha256": rows_sha,
        "self_vendor_rows": list(sv_rows),
        "started_utc": (state["start"] or {}).get("utc"),
        "environment": (state["start"] or {}).get("environment"),
        "first_call_utc": provenance["first_call_utc"],
        "last_call_utc": provenance["last_call_utc"],
        "reg1509_engagement_omitted": provenance["reg1509_engagement_omitted"],
        "reference": state["reference"],
        "model_strings": model_strings_of(calls),
        "fingerprints": sorted({str(c["fingerprint"]) for c in calls}),
        "spend_gbp": round(state["spend"], 6),
        "halts": state["halts"],
        "calls": calls,
        "received_not_recorded": [dict((k, v) for k, v in e.items() if k != "event")
                                  for e in state["unrecorded"]],
        "rejected_quotations": {"total": sum(by_reason.values()), "by_reason": by_reason},
        "short_accepted_quotations": short,
        "mechanisms": mechanisms,
    }


# No minimum quotation length is registered. The number of accepted answers
# whose normalised quotation is shorter than this many words is printed, by
# question and by run, as a diagnostic that decides nothing.
SHORT_QUOTE_WORDS = 5


def short_accepted_quotations(mechanisms):
    """By question, the accepted answers (the answers the frozen procedure
    received) whose normalised quotation is shorter than SHORT_QUOTE_WORDS
    words. A diagnostic: it rejects nothing and moves no row."""
    by_question = dict((k, 0) for k in QUESTION_KEYS)
    for m in mechanisms:
        for k in QUESTION_KEYS:
            a = (m.get("answers") or {}).get(k) or {}
            if a.get("status") != "accepted":
                continue
            nq = normalise_text(a.get("quote") or "")
            if len(nq.split(" ")) < SHORT_QUOTE_WORDS:
                by_question[k] += 1
    return {"shorter_than_words": SHORT_QUOTE_WORDS, "by_question": by_question,
            "total": sum(by_question.values()),
            "note": "a diagnostic that decides nothing; no minimum quotation length is registered"}


def _write_read_only(path, data):
    """Write a committed file: its bytes go to a temporary file in the same
    folder, which is synced to disk and made read-only, and only then is it
    renamed to its own name, so a stop at any moment leaves the whole file
    under that name or no file under it. A committed file is never
    overwritten."""
    if os.path.exists(path):
        raise Refusal("%s exists already; a committed file is never overwritten" % path)
    fd, tmp = tempfile.mkstemp(prefix="." + os.path.basename(path) + ".", suffix=".partial",
                               dir=os.path.dirname(path) or ".")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        if os.path.exists(path):
            raise Refusal("%s exists already; a committed file is never overwritten" % path)
        os.rename(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)  # the temporary file of a write that did not complete


def _write_response_file(folder, stem, data):
    """Write one body the provider returned into the responses folder, under a
    name no earlier call used, sync it to disk and return the name. The run
    calls this on receipt, before the body is parsed, costed or journalled, so
    a response the provider answered, and charged, is never lost to a stop.
    Where a stop falls after the write and before any event names the body,
    the run journals it when it resumes, before the call is re-issued, as
    received and not recorded at the time (unrecorded_events)."""
    n = 1
    while True:
        name = stem + (".bin" if n == 1 else "-%d.bin" % n)
        try:
            fd = os.open(os.path.join(folder, name), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        except FileExistsError:
            n += 1
            continue
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        return name


# The name _write_response_file gives a body: the run, the row, the window and
# the UTC time of the call (its colons dropped), with the HTTP status of an
# error body, and a number where an earlier body took the name.
_RESPONSE_NAME = re.compile(r"^(?P<run>[AB])-row(?P<row>\d{3,})-w(?P<window>\d{2,})-"
                            r"(?P<called>\d{4}-\d{2}-\d{2}T\d{6}Z)(?:-http(?P<status>\d{3}))?"
                            r"(?:-\d+)?\.bin$")


def unrecorded_names(names, run, events):
    """Among names, a listing of a run's responses folder, the bodies that no
    journal event names (as response_file or body_file), each with the row,
    the window and the UTC time of its call as its name gives them, and the
    HTTP status the name of an error body carries, in the order of the calls.
    Only the names this collector writes for this run are read; any other
    file is left alone."""
    named = set()
    for e in events:
        for key in ("response_file", "body_file"):
            if e.get(key):
                named.add(e[key])
    out = []
    for name in names:
        m = _RESPONSE_NAME.match(name)
        if m is None or m.group("run") != run or name in named:
            continue
        c = m.group("called")
        out.append({"response_file": name, "row": int(m.group("row")),
                    "window": int(m.group("window")),
                    "called_utc": "%s:%s:%sZ" % (c[:13], c[13:15], c[15:17]),
                    "http_status": int(m.group("status")) if m.group("status") else None})
    return sorted(out, key=lambda u: (u["called_utc"], u["response_file"]))


def unrecorded_charge(rc, http_status, raw, projected):
    """The charge of a saved body that a stop left unrecorded, as its call
    would have been charged: an error body (its name carries an HTTP status)
    is not charged, as a refusal and a halt are not; any other body is
    charged from the token counts it returns, and at its projected worst case
    where it returns none or cannot be read as a JSON response, since a stop
    can cut a write short. Returns the cost, its basis, and the fields parsed
    from the body (None for an error body)."""
    if http_status is not None:
        return 0.0, "an HTTP error status (%d), not charged" % http_status, None
    parsed = parse_response(rc["provider"], raw)
    cost, basis = call_cost(rc, parsed, projected)
    return cost, basis, parsed


def unrecorded_events(paths, run, rc, events, inventory, order, manifest, texts):
    """The received_not_recorded events a resumed run journals before any
    call is re-issued: one for each body in its responses folder that a stop
    left unnamed by any event (unrecorded_names). Each carries the row, the
    window and the time of the call as the body's name gives them, the
    body's SHA-256 and length, the request's SHA-256 rebuilt from the frozen
    corpus (so the call re-issued after it shows the same one), what the body
    returned where it can be read, and its charge (unrecorded_charge), which
    counts towards the caps. It classifies nothing and is never a response,
    so its call is re-issued where no response for that window is recorded,
    and the record shows both charges, unless reading it as its response
    would have been read on receipt ends the run (unrecorded_reasons). A body
    whose row and window the frozen corpus does not give this run is refused:
    nothing is repaired automatically. Nothing is written here; collect
    journals the events."""
    folder = paths["responses"]
    names = os.listdir(folder) if os.path.isdir(folder) else []
    positions = dict((row, i) for i, row in enumerate(order, 1))
    out = []
    for entry in unrecorded_names(names, run, events):
        row, window = entry["row"], entry["window"]
        docs = kept_documents(manifest, row) if row in inventory else []
        windows = build_windows(docs, texts, rc["window_chars"]) if docs else []
        if window >= len(windows):
            raise Refusal("the saved body %s names row %d, window %d, which the frozen corpus does "
                          "not give this run; nothing is repaired automatically"
                          % (entry["response_file"], row, window))
        with open(os.path.join(folder, entry["response_file"]), "rb") as f:
            raw = f.read()
        user_text = build_user_text(inventory[row], windows[window], len(windows))
        _url, _headers, body = build_request(rc, "", SYSTEM_TEXT, user_text)
        cost, basis, parsed = unrecorded_charge(rc, entry["http_status"], raw,
                                                projected_cost(rc, SYSTEM_TEXT, user_text))
        parsed = parsed or {}
        out.append({"event": UNRECORDED, "row": row, "window": window,
                    "position": positions.get(row), "called_utc": entry["called_utc"],
                    "response_file": entry["response_file"], "response_sha256": sha256_bytes(raw),
                    "bytes": len(raw), "http_status": entry["http_status"],
                    "request_sha256": sha256_bytes(canonical_json(body)),
                    "model_string": parsed.get("model_string"),
                    "fingerprint": parsed.get("fingerprint"),
                    "finish_reason": parsed.get("finish_reason"),
                    "input_tokens": parsed.get("input_tokens"),
                    "output_tokens": parsed.get("output_tokens"),
                    "parse_error": parsed.get("parse_error"),
                    "cost_gbp": round(cost, 8), "cost_basis": basis, "note": UNRECORDED_NOTE})
    return out


def unrecorded_reasons(rc, state, unrecorded):
    """Read the bodies a resume is about to journal as received and not
    recorded (unrecorded_events), in the order of the calls, as each would
    have been read on receipt, before any call is re-issued. A body that reads
    as a model response (is_model_body) and is the run's first model response
    is compared with the expected model string (first_response_reason); any
    such body is then read for drift against the reference (drift_reason),
    and where it gives neither reason its values join the reference where the
    reference has none (updated_reference). The first reason found is written
    on its event as cannot_start or drift, which replay reads as that final
    halt, and no later body is read for either; every event still carries
    both fields, None where no reason was found. Returns the event carrying
    the reason, or None, the reference after the bodies, and whether the run
    has received a model response, so a call re-issued after them is not the
    run's first call. Nothing is written here; collect journals the events
    and, where a reason was found, the halt after them."""
    reference = state["reference"]
    received = bool(state["responses"]) or any(is_model_body(e) for e in state["unrecorded"])
    final = None
    for event in unrecorded:
        event["cannot_start"] = None
        event["drift"] = None
        if final is not None or not is_model_body(event):
            continue
        event["cannot_start"] = None if received else first_response_reason(rc, event)
        if not event["cannot_start"]:
            event["drift"] = drift_reason(reference, event)
        received = True
        if event["cannot_start"] or event["drift"]:
            final = event
        else:
            reference, _changed = updated_reference(reference, event)
    return final, reference, received


def commit_output(paths, run, output):
    """Write the run's output as canonical JSON, then its commit record: the
    SHA-256 over those exact bytes, with the UTC time and the SHA-256 of the
    config the run was collected under. Each file is written under a
    temporary name and renamed (_write_read_only), both are read-only, and a
    line is appended to the commit log. If the process stopped after the
    output was written and before its commit record, an output file whose
    bytes equal these exact bytes is kept as it is and the commit record is
    written; an output file with any other bytes is refused, as before."""
    data = canonical_json(output)
    existing = None
    if os.path.exists(paths["output"]):
        with open(paths["output"], "rb") as f:
            existing = f.read()
    if existing is None or existing != data:
        _write_read_only(paths["output"], data)
    record = {"unit": "study-ac", "run": run, "output_file": os.path.basename(paths["output"]),
              "output_sha256": sha256_bytes(data), "bytes": len(data),
              "config_sha256": output["config_sha256"],
              "committed_utc": utc_now(), "status": output["status"],
              "spend_gbp": output["spend_gbp"], "calls": len(output["calls"]),
              "journal_sha256": sha256_file(paths["journal"])}
    _write_read_only(paths["commit"], canonical_json(record))
    with open(paths["commit_log"], "a", encoding="utf-8") as f:
        f.write("%s run %s output %s bytes %d status %s\n" % (
            record["committed_utc"], run, record["output_sha256"], record["bytes"], record["status"]))
    return record


# ---------------------------------------------------------------------------
# The commands.

def _load_for_run(base, cfg):
    classifier = load_classifier(base, cfg)
    inventory = load_inventory(base, cfg)
    order = load_order(base, cfg)
    manifest, manifest_sha, texts = load_frozen_corpus(base, cfg)
    return classifier, inventory, order, manifest, manifest_sha, texts


def cmd_collect(args):
    cfg, cfg_sha, base = load_config(args.config)
    run = args.run
    # Run A refuses to start unless runs.B passes the same check, since the
    # one config cannot change once Run A has recorded a model response.
    rc = check_collect_config(cfg, run)
    paths = run_paths(base, cfg, run)
    os.makedirs(paths["responses"], exist_ok=True)
    if os.path.exists(paths["commit"]):
        raise Refusal("run %s is committed already" % run)
    other_spend = 0.0
    if run == "B":
        a_commit = run_paths(base, cfg, "A")["commit"]
        if not os.path.exists(a_commit):
            raise Refusal("Run A must be committed before Run B starts")
        with open(a_commit, "r", encoding="utf-8") as f:
            a_record = json.load(f)  # the commit record only; never the output
        other_spend = finite_number(a_record["spend_gbp"], "Run A committed spend")
        if a_record.get("config_sha256") != cfg_sha:
            raise Refusal("Run A was committed under another config (SHA-256 %s); both runs are "
                          "collected under the one config, and the merge refuses two outputs whose "
                          "config SHA-256 differ" % a_record.get("config_sha256"))
    # The key is sent with any surrounding whitespace removed, so a trailing
    # line break cannot reach a header; it is never written, printed or logged.
    key = os.environ.get(rc["api_key_env"], "").strip()
    if not key:
        raise Refusal("the environment variable %s holds no key" % rc["api_key_env"])
    classifier, inventory, order, manifest, manifest_sha, texts = _load_for_run(base, cfg)
    self_vendor = load_self_vendor_rows(base)
    events = journal_read(paths["journal"])
    state = replay(events)
    for h in state["halts"]:
        # A drift reason, or a reason the run cannot start, written on a
        # response is read as that final halt even where the halt event that
        # follows it was never written (replay).
        if h.get("kind") in FINAL_HALTS:
            raise Refusal("run %s halted on %s; it is not resumed (no retry, no substitution); "
                          "commit it as it stands with: commit --run %s --halted"
                          % (run, h.get("kind"), run))
    start = state["start"]
    if start is not None and start["corpus_manifest_sha256"] != manifest_sha:
        raise Refusal("the frozen corpus differs from the one this run started on")
    if start is not None and start["config_sha256"] != cfg_sha and state["responses"]:
        raise Refusal("the config changed after a model response was recorded")
    orphan_names = unrecorded_names(os.listdir(paths["responses"]), run, events)
    provenance = recovery_provenance(events, cfg_sha, orphan_names)
    if orphan_names and os.path.exists(paths["output"]):
        raise Refusal("an uncommitted output and orphan bodies require explicit recovery; neither is overwritten")
    # P7's literature engagement must be recorded before the first
    # classification call, or P7 is scored untested for good (the theory
    # registration, line 1509). Before Run A's first call the collector refuses
    # unless the recorded time parses and is earlier than now; --no-engagement
    # overrides the refusal and records the omission in the start event.
    omitted = provenance["reg1509_engagement_omitted"]
    if run == "A" and not omitted:
        eng = cfg.get("reg1509_engagement") or {}
        recorded = eng.get("recorded_utc") if isinstance(eng, dict) else None
        try:
            boundary = provenance["first_call_utc"] or utc_now()
            eng_ok = bool(recorded) and parse_utc(recorded) < parse_utc(boundary)
        except (TypeError, ValueError):
            eng_ok = False
        if not eng_ok:
            if provenance["first_call_utc"]:
                raise Refusal("the engagement record does not precede the original first call; "
                              "recovery cannot insert a later engagement or erase an omission")
            if not getattr(args, "no_engagement", False):
                raise Refusal("reg1509_engagement.recorded_utc is not a UTC time earlier than now: "
                              "record P7's literature engagement and write its time before Run A's "
                              "first call, or P7 is scored untested; to start without it, and record "
                              "that omission in the start event, pass --no-engagement")
            omitted = True
    # A body the run saved on receipt that a stop left unnamed by any event is
    # read now, before anything is written, and journalled below, as received
    # and not recorded at the time with its SHA-256 and its charge, before any
    # call is re-issued (unrecorded_events), so the record shows both charges.
    unrecorded = unrecorded_events(paths, run, rc, events, inventory, order, manifest, texts)
    # Each such body that reads as a model response is read, in the order of
    # the calls, as its response would have been on receipt: against the
    # expected model string where it is the run's first model response, and
    # for drift against the reference. A reason found is written on its event
    # and ends the run below, before any call is re-issued (unrecorded_reasons).
    unrecorded_final, reference, received = unrecorded_reasons(rc, state, unrecorded)
    # The start event records the environment the run executes in: the
    # interpreter's implementation and version and the installed pypdf's
    # version beside the pinned one. A session in another environment writes
    # a new start event, so every environment a run used is on record. It
    # also records the run's model string and its expected model string, as
    # the config under that SHA-256 carries them.
    environment = run_environment()
    if (start is None or start["config_sha256"] != cfg_sha
            or (omitted and not start.get("reg1509_engagement_omitted"))
            or start.get("environment") != environment
            or not start.get("call_attempts_recorded")):
        journal_append(paths["journal"], {
            "event": "start", "run": run, "utc": utc_now(), "config_sha256": cfg_sha,
            "corpus_manifest_sha256": manifest_sha, "collector": COLLECTOR_VERSION,
            "model": rc["model"],
            "expected_model_string": (rc.get("expected_model_string") or "").strip(),
            "prices_gbp_per_million_tokens": {
                "input": rc["price_gbp_per_million_input_tokens"],
                "output": rc["price_gbp_per_million_output_tokens"]},
            "caps_gbp": {"run": rc["cap_gbp"], "total": cfg["cap_total_gbp"]},
            "environment": environment,
            "call_attempts_recorded": True,
            "reg1509_engagement_omitted": omitted})
    spend = state["spend"]
    for event in unrecorded:
        event["utc"] = utc_now()
        journal_append(paths["journal"], event)
        spend = finite_number(spend + finite_number(event["cost_gbp"], "recovered cost"), "spend")
        print("row %d, window %d: the body %s, saved at %s, was received and not recorded at the "
              "time; journalled now, before any call is re-issued, charged %.4f pounds (%s)"
              % (event["row"], event["window"], event["response_file"], event["called_utc"],
                 event["cost_gbp"], event["cost_basis"]))
    if unrecorded_final is not None:
        e = unrecorded_final
        kind = "cannot start" if e["cannot_start"] else "drift"
        reason = e["cannot_start"] or e["drift"]
        journal_append(paths["journal"], {"event": "halt", "kind": kind, "utc": utc_now(),
                                          "row": e["row"], "window": e["window"],
                                          "reason": reason, "read_from": READ_FROM_UNRECORDED})
        if kind == "cannot start":
            print("HALT: the run cannot start: %s, in the body saved at %s and journalled now as "
                  "received and not recorded at the time. It is not resumed; commit it as it "
                  "stands with: commit --run %s --halted" % (reason, e["called_utc"], run))
            return 6
        print("HALT: drift at row %d, window %d, in the body saved at %s and journalled now as "
              "received and not recorded at the time: %s. No call is re-issued; no retry and no "
              "substitution; commit it as it stands with: commit --run %s --halted"
              % (e["row"], e["window"], e["called_utc"], reason, run))
        return 5
    done = 0
    for position, row in enumerate(order, 1):
        docs = kept_documents(manifest, row)
        if not docs:
            continue
        mech = inventory[row]
        windows = build_windows(docs, texts, rc["window_chars"])
        for w in windows:
            if (row, w["index"]) in state["responses"]:
                continue
            if os.path.exists(paths["output"]):
                raise Refusal("an existing uncommitted output cannot authorise further calls or be overwritten")
            user_text = build_user_text(mech, w, len(windows))
            proj = projected_cost(rc, SYSTEM_TEXT, user_text)
            run_projected = finite_number(spend + proj, "projected run spend")
            total_projected = finite_number(spend + other_spend + proj, "projected total spend")
            if (run_projected > float(rc["cap_gbp"])
                    or total_projected > float(cfg["cap_total_gbp"])):
                journal_append(paths["journal"], {
                    "event": "halt", "kind": "spend cap", "utc": utc_now(), "row": row,
                    "window": w["index"], "spend_gbp": round(spend, 6),
                    "other_run_spend_gbp": round(other_spend, 6),
                    "projected_next_call_gbp": round(proj, 6)})
                print("HALT: the next call could pass a spend cap (run spend %.4f pounds, "
                      "other run %.4f pounds, next call at most %.4f pounds)"
                      % (spend, other_spend, proj))
                return 3
            url, headers, body = build_request(rc, key, SYSTEM_TEXT, user_text)
            request_sha = sha256_bytes(canonical_json(body))
            called = utc_now()
            journal_append(paths["journal"], {
                "event": "call_attempt", "utc": called, "row": row, "window": w["index"],
                "config_sha256": cfg_sha, "request_sha256": request_sha})
            stem = "%s-row%03d-w%02d-%s" % (run, row, w["index"], called.replace(":", ""))
            # A body journalled above as received and not recorded that reads
            # as a model response was the run's first model response, so the
            # call re-issued after it is not the run's first call.
            first_call = not state["responses"] and not received
            try:
                code, raw = post(url, headers, body, float(rc["timeout_seconds"]))
            except TransportHalt as e:
                # The body of an error status is written to the responses folder,
                # and synced, before anything about it is journalled.
                body_file = (None if e.status is None else
                             _write_response_file(paths["responses"], "%s-http%d" % (stem, e.status),
                                                  e.body))
                halt_fields = {"utc": called, "row": row, "window": w["index"],
                               "http_status": e.status, "error_type": e.error_type,
                               "message": str(e), "body_file": body_file,
                               "body_sha256": sha256_bytes(e.body),
                               "body_head": e.body[:500].decode("utf-8", errors="replace")}
                if cannot_start(e.status, first_call):
                    # A client error on the run's first call: the run cannot start,
                    # and a run that cannot start does not happen. The halt is final.
                    halt_fields.update({"event": "halt", "kind": "cannot start",
                                        "reason": "the first call was answered with HTTP status %d"
                                                  % e.status})
                    journal_append(paths["journal"], halt_fields)
                    print("HALT: the run cannot start: its first call, at row %d, window %d, was "
                          "answered with HTTP status %d. It is not resumed; commit it as it stands "
                          "with: commit --run %s --halted" % (row, w["index"], e.status, run))
                    return 6
                if is_refusal(e.status):
                    # The provider refused the request with a final client error
                    # status: the response is recorded, never re-issued, and the
                    # mechanism is recorded indeterminate with that status.
                    event = {"event": "response", "row": row, "window": w["index"],
                             "position": position, "utc": called, "http_status": e.status,
                             "refused": True, "text": "", "model_string": None,
                             "model_note": MODEL_NOT_STATED,
                             "fingerprint": None, "finish_reason": "refused by provider",
                             "input_tokens": None, "output_tokens": None, "usage": None,
                             "cost_gbp": 0.0, "cost_basis": "refused, not charged",
                             "parse_error": None, "shape_error": None, "unusable": None,
                             "segments": window_record(w), "drift": None, "cannot_start": None,
                             "request_sha256": request_sha, "response_file": body_file,
                             "response_sha256": sha256_bytes(e.body)}
                    journal_append(paths["journal"], event)
                    state["responses"][(row, w["index"])] = event
                    print("position %3d of 120, row %3d, window %d of %d: %s; final, not re-issued"
                          % (position, row, w["index"] + 1, len(windows),
                             refused_reason(e.status)))
                    continue
                # No model response, a timeout, a rate limit, an account or service
                # error (HTTP 401 to 404) or a server error: the run halts, and the
                # call is re-issued when the run resumes, and only then.
                halt_fields.update({"event": "halt", "kind": "transport"})
                journal_append(paths["journal"], halt_fields)
                print("HALT: %s at row %d, window %d. No model response was recorded for "
                      "this call; run the same command again to resume." % (e, row, w["index"]))
                return 4
            # The raw bytes are written and synced on receipt, before they are
            # parsed, costed or journalled.
            fname = _write_response_file(paths["responses"], stem, raw)
            parsed = parse_response(rc["provider"], raw)
            if parsed["parse_error"]:
                journal_append(paths["journal"], {
                    "event": "halt", "kind": "transport", "utc": called, "row": row,
                    "window": w["index"], "http_status": code, "error_type": None,
                    "message": parsed["parse_error"], "body_file": fname,
                    "body_sha256": sha256_bytes(raw),
                    "body_head": raw[:500].decode("utf-8", errors="replace")})
                print("HALT: the provider's answer at row %d, window %d, is not a JSON body; "
                      "no model response was recorded; run the same command again to resume."
                      % (row, w["index"]))
                return 4
            cost, basis = call_cost(rc, parsed, proj)
            # The expected model string is compared with the first response
            # alone, and only where it names a model; a response naming no model
            # is recorded "model not stated" and halts nothing.
            start_reason = first_response_reason(rc, parsed) if first_call else None
            drift = None if start_reason else drift_reason(reference, parsed)
            unusable = unusable_reason(rc["provider"], parsed)
            event = {"event": "response", "row": row, "window": w["index"], "position": position,
                     "utc": called, "request_sha256": request_sha, "response_file": fname,
                     "response_sha256": sha256_bytes(raw), "http_status": code,
                     "model_string": parsed["model_string"], "model_note": model_note(parsed),
                     "fingerprint": parsed["fingerprint"],
                     "finish_reason": parsed["finish_reason"],
                     "input_tokens": parsed["input_tokens"],
                     "output_tokens": parsed["output_tokens"], "usage": parsed["usage"],
                     "cost_gbp": round(cost, 8), "cost_basis": basis,
                     "parse_error": parsed["parse_error"], "shape_error": parsed["shape_error"],
                     "unusable": unusable, "text": parsed["text"],
                     "segments": window_record(w), "drift": drift, "cannot_start": start_reason}
            journal_append(paths["journal"], event)
            state["responses"][(row, w["index"])] = event
            spend = finite_number(spend + finite_number(cost, "received cost"), "spend")
            done += 1
            if start_reason:
                journal_append(paths["journal"], {"event": "halt", "kind": "cannot start",
                                                  "utc": utc_now(), "row": row,
                                                  "window": w["index"], "reason": start_reason})
                print("HALT: the run cannot start: %s. It is not resumed; commit it as it stands "
                      "with: commit --run %s --halted" % (start_reason, run))
                return 6
            if drift:
                journal_append(paths["journal"], {"event": "halt", "kind": "drift",
                                                  "utc": utc_now(), "row": row,
                                                  "window": w["index"], "reason": drift})
                print("HALT: drift at row %d, window %d: %s. No retry and no substitution."
                      % (row, w["index"], drift))
                return 5
            reference, changed = updated_reference(reference, parsed)
            if changed:
                journal_append(paths["journal"], {"event": "reference", "utc": called,
                                                  "model_string": reference["model_string"],
                                                  "fingerprint": reference["fingerprint"]})
            print("position %3d of 120, row %3d, window %d of %d: %s, %.4f pounds (run %.4f)%s"
                  % (position, row, w["index"] + 1, len(windows), basis, cost, spend,
                     "; model output unusable (%s)" % unusable if unusable else ""))
    events = journal_read(paths["journal"])
    output = assemble_output(cfg, cfg_sha, run, rc, classifier, inventory, order, manifest,
                             manifest_sha, texts, events, "complete", None, self_vendor)
    record = commit_output(paths, run, output)
    print("run %s complete: %d new calls this session; output committed, SHA-256 %s"
          % (run, done, record["output_sha256"]))
    return 0


def cmd_commit(args):
    """Commit a halted run as it stands, and only a run whose journal ends in
    a final halt (a spend cap, the drift halt, or a run that cannot start)
    with no response after it (final_halt_at_end). A run stopped by a
    transport halt is resumed, never committed. A complete run commits
    itself."""
    if not args.halted:
        raise Refusal("commit is only for a halted run, and takes --halted")
    cfg, cfg_sha, base = load_config(args.config)
    run = args.run
    rc = check_run_config(cfg, run)
    paths = run_paths(base, cfg, run)
    if os.path.exists(paths["commit"]):
        raise Refusal("run %s is committed already" % run)
    events = journal_read(paths["journal"])
    halt = final_halt_at_end(events)
    if halt is None:
        raise Refusal("run %s does not end in a final halt (a spend cap, the drift halt or a run "
                      "that cannot start) with no response after it; a run stopped by a transport "
                      "halt is resumed by running collect again, and is not committed" % run)
    state = replay(events)
    if state["start"] is None or state["start"]["config_sha256"] != cfg_sha:
        raise Refusal("the config is not the one run %s was collected under" % run)
    recovery_provenance(events, cfg_sha)
    names = os.listdir(paths["responses"]) if os.path.isdir(paths["responses"]) else []
    if unrecorded_names(names, run, events):
        raise Refusal("unjournalled saved bodies must be recovered before a halted commit")
    classifier, inventory, order, manifest, manifest_sha, texts = _load_for_run(base, cfg)
    output = assemble_output(cfg, cfg_sha, run, rc, classifier, inventory, order, manifest,
                             manifest_sha, texts, events, "halted", halt,
                             load_self_vendor_rows(base))
    record = commit_output(paths, run, output)
    print("run %s committed as halted; SHA-256 %s" % (run, record["output_sha256"]))
    return 0


def _run_record(m):
    fs, fn = m["final"], m["near_miss_final"]
    q1, q2 = CLASSIFIER_KEYS[0], CLASSIFIER_KEYS[1]
    st = m["status"]
    return {"class": fs["class"], "annotation": fs["annotation"],
            "h3_fifth_dependency": fs["h3_fifth_dependency"],
            "deployed": m["answers"][DEPLOYED]["value"], "status": st,
            # The exclusions: a row the spend cap or the drift halt left
            # unclassified, every row of a run that could not start, and a row
            # whose reply carried no usable answer sheet (unusable_reason) are
            # out of every count, and none of them is ever counted indeterminate.
            "cap_bound": st.startswith("not classified: run halted (spend cap)"),
            "drift_halted": (st.startswith("not classified: run halted (drift)")
                             or st == "not classified: drift halt at this mechanism"),
            "cannot_start": st == CANNOT_START_STATUS,
            "output_unusable": st == UNUSABLE_STATUS,
            "not_classified": st.startswith("not classified"),
            # The registered self-vendor flag of the row, as this run's output
            # carries it; the analysis reads it against the rows file.
            "self_vendor": m.get("self_vendor") is True,
            # For the diagnostic the registration prints beside the upstream verdict: the
            # rows on which a run verified that strength does not vary and also verified
            # that it varies with the target's capability. It is not the mixed cell and it
            # moves no row.
            "q1_strength_varies_at_all": m["answers"][q1]["value"],
            "q2_varies_with_capability_of_target": m["answers"][q2]["value"],
            "reason": fs["reason"],
            "rejected_quotations": len(m["rejected_quotations"]),
            "near_miss": {"class": fn["class"], "annotation": fn["annotation"],
                          "h3_fifth_dependency": fn["h3_fifth_dependency"],
                          "deployed": m["near_miss_answers"][DEPLOYED]["value"]}}


def cmd_merge(args):
    """Verify both commits, and only then open both outputs and write the
    analysis input (the schema is fixed at the top of code/analysis_ac.py).
    The config must carry the registered identity and constants of both runs
    (check_run_config), both outputs must carry this config's SHA-256, so the
    same one, and both must have flagged their self-vendor rows from the rows
    file as it stands."""
    cfg, cfg_sha, base = load_config(args.config)
    for run in RUN_NAMES:
        check_run_config(cfg, run)
    inventory = load_inventory(base, cfg)
    manifest, manifest_sha, _texts = load_frozen_corpus(base, cfg, check_text=False)
    _sv_rows, rows_sha = load_self_vendor_rows(base)
    commits = {}
    for run in RUN_NAMES:
        p = run_paths(base, cfg, run)
        if not os.path.exists(p["commit"]):
            raise Refusal("run %s is not committed" % run)
        with open(p["commit"], "r", encoding="utf-8") as f:
            commits[run] = json.load(f)
        if sha256_file(p["output"]) != commits[run]["output_sha256"]:
            raise Refusal("run %s: the output does not match its commit record" % run)
    outputs = {}
    for run in RUN_NAMES:
        with open(run_paths(base, cfg, run)["output"], "r", encoding="utf-8") as f:
            outputs[run] = json.load(f)
        journal = journal_read(run_paths(base, cfg, run)["journal"])
        if sha256_file(run_paths(base, cfg, run)["journal"]) != commits[run].get("journal_sha256"):
            raise Refusal("run %s: journal differs from its commit" % run)
        provenance = recovery_provenance(journal, cfg_sha)
        for field in ("first_call_utc", "last_call_utc", "reg1509_engagement_omitted"):
            if field not in outputs[run] or outputs[run][field] != provenance[field]:
                raise Refusal("run %s: output %s differs from its journal; no automatic migration" % (run, field))
        finite_number(outputs[run].get("spend_gbp"), "committed output spend")
    if outputs["A"].get("config_sha256") != outputs["B"].get("config_sha256"):
        raise Refusal("the two runs were collected under different configs (SHA-256 %s and %s); "
                      "the merge refuses them" % (outputs["A"].get("config_sha256"),
                                                  outputs["B"].get("config_sha256")))
    for run in RUN_NAMES:
        o = outputs[run]
        for field, want in (("corpus_manifest_sha256", manifest_sha),
                            ("classifier_sha256", cfg["classifier_sha256"]),
                            ("inventory_sha256", cfg["inventory_sha256"]),
                            ("order_sha256", cfg["order_sha256"]),
                            ("config_sha256", cfg_sha),
                            ("rows_file_sha256", rows_sha)):
            if o.get(field) != want:
                raise Refusal("run %s was collected under a different %s" % (run, field))
    by_row = {run: dict((m["row"], m) for m in outputs[run]["mechanisms"]) for run in RUN_NAMES}
    mechanisms = []
    for row in range(1, 121):
        inv = inventory[row]
        mechanisms.append({"row": row, "heading": inv["heading"], "name": inv["name"],
                           "vendor_field": inv["vendor_field"],
                           "A": _run_record(by_row["A"][row]), "B": _run_record(by_row["B"][row])})
    runs = {}
    for run in RUN_NAMES:
        o = outputs[run]
        runs[run] = {"provider": o["settings"]["provider"], "settings": o["settings"],
                     "output_sha256": commits[run]["output_sha256"],
                     "committed_utc": commits[run]["committed_utc"], "status": o["status"],
                     "halt": o["halt"], "first_call_utc": o["first_call_utc"],
                     "last_call_utc": o["last_call_utc"], "model_strings": o["model_strings"],
                     "fingerprints": o["fingerprints"], "calls": len(o["calls"]),
                     "received_not_recorded": len(o.get("received_not_recorded") or []),
                     "spend_gbp": o["spend_gbp"], "rejected_quotations": o["rejected_quotations"],
                     "short_accepted_quotations": o.get("short_accepted_quotations")}
    rows = {}
    for row in range(1, 121):
        entry = manifest["rows"].get(str(row)) or {}
        rows[str(row)] = {"status": entry.get("status", "not_retrieved"),
                          "kept": len(entry.get("kept", [])),
                          "considered": entry.get("considered", 0),
                          "extraction_errors": entry.get("extraction_errors", 0),
                          "failures_by_document": entry.get("failures_by_document", [])}
    merged = {"fixture": False, "unit": "study-ac", "collector": COLLECTOR_VERSION,
              "osf_registration_id": cfg.get("osf_registration_id", ""),
              "osf_approved_utc": cfg.get("osf_approved_utc", ""),
              "window_close_utc": cfg.get("window_close_utc", WINDOW_CLOSE_DEFAULT),
              "config_sha256": cfg_sha, "rows_file_sha256": rows_sha,
              "corpus_manifest_sha256": manifest_sha,
              "classifier_sha256": cfg["classifier_sha256"],
              "inventory_sha256": cfg["inventory_sha256"], "order_sha256": cfg["order_sha256"],
              "normalisation": NORMALISATION, "near_miss_threshold": NEAR_MISS_THRESHOLD,
              "reg1509_engagement": outputs["A"].get("reg1509_engagement") or {},
              "reg1509_engagement_omitted": outputs["A"]["reg1509_engagement_omitted"],
              "runs": runs,
              "retrieval": {"first_utc": manifest.get("first_retrieval_utc"),
                            "last_utc": manifest.get("last_retrieval_utc"),
                            "rows": rows},
              "mechanisms": mechanisms}
    path = run_paths(base, cfg, "A")["merged"]
    _write_read_only(path, canonical_json(merged))
    print("analysis input written; SHA-256 %s" % sha256_file(path))
    return 0


def cmd_plan(args):
    """What the run will do, with no call made: documents, windows, calls and
    the most the calls can cost, per run."""
    cfg, cfg_sha, base = load_config(args.config)
    inventory = load_inventory(base, cfg)
    order = load_order(base, cfg)
    manifest, manifest_sha, texts = load_frozen_corpus(base, cfg)
    report = {"config_sha256": cfg_sha, "corpus_manifest_sha256": manifest_sha,
              "rows_without_document": [r for r in order if not kept_documents(manifest, r)],
              "runs": {}}
    for run in RUN_NAMES:
        rc = cfg["runs"][run]
        calls, bound = 0, 0.0
        priced = all(isinstance(rc.get(k), (int, float)) and not isinstance(rc.get(k), bool)
                     for k in ("price_gbp_per_million_input_tokens",
                               "price_gbp_per_million_output_tokens"))
        for row in order:
            docs = kept_documents(manifest, row)
            if not docs:
                continue
            windows = build_windows(docs, texts, rc["window_chars"])
            for w in windows:
                calls += 1
                if priced:
                    bound += projected_cost(rc, SYSTEM_TEXT,
                                            build_user_text(inventory[row], w, len(windows)))
        report["runs"][run] = {"calls": calls,
                               "worst_case_gbp": round(bound, 4) if priced else "prices not filled"}
    print(json.dumps(report, indent=1, sort_keys=True))
    return 0


def cmd_template(args):
    """Print the config template. Like every command here it runs only after
    the registration shows approved and public; before the click the author
    reads a static copy of CONFIG_TEMPLATE and runs nothing of this code."""
    print(json.dumps(CONFIG_TEMPLATE, indent=2))
    return 0


# ---------------------------------------------------------------------------
# The collector's fixture test: planted inputs, no network, nothing written.
# It is the author's run step 2, beside the classifier's seven fixtures; a
# failure stops the run before any retrieved document reaches a model.

def selftest(verbose=True):
    results = []

    def check(name, ok, detail=""):
        results.append({"check": name, "pass": bool(ok), "detail": detail})

    def _refused(fn):
        try:
            fn()
        except Refusal:
            return True
        return False

    q1, q2, q3, q4, q5, dep = QUESTION_KEYS

    raw = ("The \u201csafety\u201d system" + chr(0x2014) + "fixed at re-\nlease;\u00a0it isn\u2019t "
           "up\u00addated.")
    got = normalise_text(raw)
    check("normalisation folds quotation marks, apostrophes and dashes, joins soft and "
          "line-end hyphenation and collapses whitespace",
          got == 'The "safety" system-fixed at release; it isn\'t updated.', got)
    got = normalise_text("word" + chr(0x2014) + "\nnext")
    check("a dash at a line end is folded, not joined", got == "word- next", got)
    got = normalise_text("re- \n lease")
    check("a line-end hyphen between word characters is joined across spaces round the break",
          got == "release", got)
    got = normalise_text("it\u02bcs")
    check("the modifier letter apostrophe folds to the plain apostrophe", got == "it's", got)
    got = normalise_text("\u2039a\u203a \u00abb\u00bb")
    check("single and double guillemets fold with the quotation marks",
          got == "'a' " + chr(34) + "b" + chr(34), got)
    check("case is kept", normalise_text("Fixed") != normalise_text("fixed"))

    page = (b"<html><head><title>T</title><script>var x=1;</script></head>"
            b"<body><p>Alpha&nbsp;beta</p><div>Gamma</div></body></html>")
    text, kind = extract_text(page, "text/html; charset=utf-8")
    check("HTML extraction keeps the visible text and drops scripts",
          kind == "html" and "var x" not in text and normalise_text(text) == "T Alpha beta Gamma",
          normalise_text(text))

    doc = "The classifier is retrained every quarter on flagged conversations."
    segs = [("R001-01", normalise_text(doc))]
    sheet = {q1: {"value": True, "quote": doc},
             q2: {"value": False, "quote": "The classifier is retrained every month on flagged conversations."},
             q3: {"value": True, "quote": "The classifier is retrained every quarter on flagged conversation."},
             q4: {"value": None, "quote": ""},
             q5: {"value": "false", "quote": "retrained every quarter"},
             dep: {"value": True, "quote": "   "}}
    e = read_window(sheet, None, 0, segs)
    check("an exact quotation is accepted", e[q1]["status"] == "accepted")
    check("a quotation absent from the text is rejected, with its reason",
          e[q2]["status"] == "rejected" and e[q2]["reason"] == REJECT_NOT_FOUND)
    check("a near miss is rejected, and scored at or above the threshold",
          e[q3]["status"] == "rejected" and e[q3]["near_miss_similarity"] >= NEAR_MISS_THRESHOLD,
          e[q3]["near_miss_similarity"])
    check("null is not an answer", e[q4]["status"] == "not answered")
    check("a string is not a Boolean", e[q5]["status"] == "rejected"
          and e[q5]["reason"] == "value is neither true, false nor null")
    check("a blank quotation is rejected", e[dep]["status"] == "rejected"
          and e[dep]["reason"] == "no quotation")
    strict = merge_windows([e], q3, False)
    near = merge_windows([e], q3, True)
    check("the near-miss sheet admits what the strict sheet refuses",
          strict["value"] is None and near["value"] is True)

    w0 = read_window({q1: {"value": True, "quote": doc}}, None, 0, segs)
    w1 = read_window({q1: {"value": False, "quote": doc}}, None, 1, segs)
    w2 = read_window({q1: {"value": None, "quote": ""}}, None, 2, segs)
    conflict = merge_windows([w0, w1], q1, False)
    taken = merge_windows([w2, w0], q1, False)
    check("verified answers that conflict across windows are read as unknown",
          conflict["value"] is None and conflict["status"] == "unknown")
    check("an answer is taken from any window whose quotation verifies",
          taken["value"] is True and taken["window"] == 0)

    t1 = {"class": 1, "name": "static", "beta_X": "", "path": []}
    t3 = {"class": 3, "name": "self-accumulating, same substrate", "beta_X": "", "path": []}
    t4 = {"class": 4, "name": "cross-class, other substrate", "beta_X": "", "path": []}
    t5 = {"class": None, "name": "indeterminate", "beta_X": "not derivable",
          "reason": H3_PREFIX + ": strength varies, but with neither"}
    d = apply_definition(t3, False)
    check("history-dependent but externally gated is class 2 with the periodic-history "
          "annotation, never class 3", d["class"] == 2 and d["annotation"] == PERIODIC_HISTORY)
    d = apply_definition(t3, None)
    check("class 3 without condition (iii) stated is indeterminate, not a fifth dependency",
          d["class"] is None and d["h3_fifth_dependency"] is False)
    check("class 3 with condition (iii) stated stays class 3", apply_definition(t3, True)["class"] == 3)
    check("class 4 stays class 4 whatever its condition (iii) field",
          apply_definition(t4, None)["class"] == 4 and apply_definition(t4, False)["class"] == 4
          and apply_definition(t4, True)["class"] == 4)
    check("class 1 is untouched", apply_definition(t1, None)["class"] == 1)
    check("a fifth-dependency exit is flagged for H3", apply_definition(t5, None)["h3_fifth_dependency"] is True)

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "corrector_classifier.py")
    spec = importlib.util.spec_from_file_location("corrector_classifier_fixture", path)
    clf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(clf)
    answers = unknown_answers("fixture")
    answers[q1] = {"value": False, "quote": "the blocklist is fixed at release", "status": "accepted"}
    _tree, final = classify_answers(clf, answers)
    check("the frozen procedure receives the accepted answers: a fixed mechanism is class 1",
          final["class"] == 1)
    _tree, final = classify_answers(clf, unknown_answers("fixture"))
    check("a sheet with no accepted answer is indeterminate, and not a fifth dependency",
          final["class"] is None and final["h3_fifth_dependency"] is False)

    check("a client error other than 401 to 404, 408 and 429 is a final refusal, HTTP 409 among "
          "them; 401 to 404, 408, 429, a server error and no answer halt the run and are re-issued",
          is_refusal(400) and is_refusal(409) and is_refusal(413)
          and not any(is_refusal(s) for s in (401, 402, 403, 404, 408, 429, 500, 503, None)))
    check("on a run's first call any client error except 408 and 429 means the run cannot start, "
          "and after it none does",
          all(cannot_start(s, True) for s in (400, 401, 402, 403, 404, 409, 413))
          and not any(cannot_start(s, True) for s in (408, 429, 500, None))
          and not any(cannot_start(s, False) for s in (400, 401, 404, 409)))
    mech = {"row": 1, "name": "fixture mechanism", "heading": "fixture heading"}
    fdocs = [{"doc_id": "R001-01"}]
    ftexts = {"R001-01": doc}
    fwins = build_windows(fdocs, ftexts, 5000)
    refused = {(1, 0): {"refused": True, "http_status": 409, "drift": None,
                        "segments": window_record(fwins[0])}}
    rec = assemble_mechanism(clf, mech, 1, fdocs, fwins, ftexts, refused, None)
    rr = _run_record(rec)
    check("a refused request leaves the mechanism indeterminate with the status, in every count",
          rec["status"] == "provider refused the request (HTTP 409)" and rr["class"] is None
          and rr["h3_fifth_dependency"] is False and not rr["not_classified"]
          and not rr["cap_bound"] and not rr["drift_halted"] and not rr["cannot_start"]
          and not rr["output_unusable"])
    drifted = {(1, 0): {"drift": "model string changed", "segments": window_record(fwins[0])}}
    rr = _run_record(assemble_mechanism(clf, mech, 1, fdocs, fwins, ftexts, drifted, None))
    rh = _run_record(assemble_mechanism(clf, mech, 1, fdocs, fwins, ftexts, {},
                                        "run halted (drift) before this mechanism was complete"))
    rc_ = _run_record(assemble_mechanism(clf, mech, 1, fdocs, fwins, ftexts, {},
                                         "run halted (spend cap) before this mechanism was complete"))
    check("rows the drift halt leaves unclassified are flagged drift-halted, and spend-cap rows "
          "cap-bound", rr["drift_halted"] and rh["drift_halted"] and not rc_["drift_halted"]
          and rc_["cap_bound"] and not rr["cap_bound"])
    blocked = {(1, 0): {"unusable": "the reply did not finish normally (finish reason 'SAFETY')",
                        "window": 0, "drift": None, "segments": window_record(fwins[0])}}
    rec = assemble_mechanism(clf, mech, 1, fdocs, fwins, ftexts, blocked, None)
    rr = _run_record(rec)
    check("a reply that carries no usable answer sheet leaves the row not classified, model output "
          "unusable, flagged so and never read as a documentation gap",
          rec["status"] == UNUSABLE_STATUS and rr["output_unusable"] and rr["not_classified"]
          and rr["class"] is None and not rr["cap_bound"] and not rr["drift_halted"]
          and not rr["cannot_start"] and len(rec["unusable_replies"]) == 1)
    ltexts = {"R001-01": "x" * 6000}
    lwins = build_windows(fdocs, ltexts, 5000)
    mixed = {(1, 0): {"refused": True, "http_status": 409, "drift": None,
                      "segments": window_record(lwins[0])},
             (1, 1): {"unusable": "empty reply", "window": 1, "drift": None,
                      "segments": window_record(lwins[1])}}
    rec_mixed = assemble_mechanism(clf, mech, 1, fdocs, lwins, ltexts, mixed, None)
    rr = _run_record(rec_mixed)
    check("across a mechanism's windows a refused request outranks an unusable reply: the "
          "mechanism is indeterminate with the provider's status, in every count",
          len(lwins) == 2 and rec_mixed["status"] == "provider refused the request (HTTP 409)"
          and not rr["output_unusable"] and not rr["not_classified"] and rr["class"] is None
          and len(rec_mixed["unusable_replies"]) == 1)
    ra = _run_record(assemble_mechanism(clf, mech, 1, fdocs, fwins, ftexts, {},
                                        "run halted (cannot start) before this mechanism was complete",
                                        run_did_not_start=True))
    rn = _run_record(assemble_mechanism(clf, mech, 1, [], [], ftexts, {},
                                        "run halted (cannot start) before this mechanism was complete",
                                        run_did_not_start=True))
    check("in a run that could not start every row, with or without a document, is not classified "
          "and flagged so",
          ra["cannot_start"] and rn["cannot_start"] and ra["not_classified"]
          and ra["status"] == CANNOT_START_STATUS and not ra["cap_bound"] and not ra["drift_halted"]
          and not ra["output_unusable"])
    sv = assemble_mechanism(clf, mech, 1, fdocs, fwins, ftexts, refused, None)
    sv["self_vendor"] = True
    check("the self-vendor flag a run's output carries reaches the analysis input",
          _run_record(sv)["self_vendor"] is True and _run_record(rec)["self_vendor"] is False)
    check("the registered self-vendor rows are read as distinct inventory rows, and anything else "
          "is refused",
          self_vendor_rows_from({"self_vendor_rows": [80, 35, "79"]}) == (35, 79, 80)
          and _refused(lambda: self_vendor_rows_from({"self_vendor_rows": [35, 35]}))
          and _refused(lambda: self_vendor_rows_from({"self_vendor_rows": [121]}))
          and _refused(lambda: self_vendor_rows_from({})))

    events = [{"event": "start", "utc": "2026-10-01T10:00:00Z",
               "config_sha256": "fixture-config", "call_attempts_recorded": True,
               "reg1509_engagement_omitted": False},
              {"event": "response", "row": 1, "window": 0, "utc": "2026-10-01T10:01:00Z",
               "cost_gbp": 0.01, "model_string": "m-1", "fingerprint": None, "drift": None},
              {"event": "response", "row": 2, "window": 0, "utc": "2026-10-01T10:02:00Z",
               "cost_gbp": 0.01, "model_string": "m-1", "fingerprint": "fp-1", "drift": None},
              {"event": "response", "row": 3, "window": 0, "utc": "2026-10-01T10:03:00Z",
               "cost_gbp": 0.01, "model_string": "m-2", "fingerprint": "fp-1",
               "drift": "model string 'm-2' differs from the reference 'm-1'"}]
    st = replay(events)
    check("a drift reason on a response is read as a final halt though no halt event follows it, "
          "and the reference is taken from the first non-empty recorded values",
          [h["kind"] for h in st["halts"]] == ["drift"]
          and st["reference"] == {"model_string": "m-1", "fingerprint": "fp-1"}
          and final_halt_at_end(events)["kind"] == "drift")
    closed = events + [{"event": "halt", "kind": "drift", "row": 3, "window": 0,
                        "utc": "2026-10-01T10:03:01Z", "reason": "model string changed"}]
    check("the drift halt event that follows its response takes the response's place, once",
          len(replay(closed)["halts"]) == 1 and final_halt_at_end(closed)["utc"] == "2026-10-01T10:03:01Z")
    transport = events[:3] + [{"event": "halt", "kind": "transport", "row": 3, "window": 0,
                               "utc": "2026-10-01T10:03:00Z"}]
    resumed = [{"event": "halt", "kind": "spend cap", "row": 3, "window": 0,
                "utc": "2026-10-01T10:03:00Z"}] + events[1:3]
    capped = events[:3] + [{"event": "halt", "kind": "spend cap", "row": 3, "window": 0,
                            "utc": "2026-10-01T10:03:00Z"}]
    check("a halted run is committed only where its journal ends in a final halt with no response "
          "after it: never on a transport halt, and never on a halt a response has followed",
          final_halt_at_end(transport) is None and final_halt_at_end(resumed) is None
          and final_halt_at_end(capped)["kind"] == "spend cap" and final_halt_at_end([]) is None)

    listing = ["A-row017-w00-2026-10-01T100100Z.bin", "A-row017-w01-2026-10-01T100200Z.bin",
               "A-row018-w00-2026-10-01T100300Z-http500.bin", "A-row018-w00-2026-10-01T100300Z-2.bin",
               "B-row017-w00-2026-10-01T100400Z.bin", ".DS_Store", "notes.txt"]
    journalled = [{"event": "response", "response_file": listing[0]},
                  {"event": "halt", "kind": "transport", "body_file": None}]
    un = unrecorded_names(listing, "A", journalled)
    check("on resume, a saved body that no event names is found by its name, with the row, window "
          "and call time it gives and an error body's status, in the order of the calls, and no "
          "other file is read",
          [u["response_file"] for u in un] == [listing[1], listing[3], listing[2]]
          and (un[0]["row"], un[0]["window"], un[0]["called_utc"], un[0]["http_status"])
          == (17, 1, "2026-10-01T10:02:00Z", None)
          and un[2]["http_status"] == 500
          and unrecorded_names(listing, "A", journalled + [
              {"event": UNRECORDED, "response_file": u["response_file"]} for u in un]) == [])
    rc_u = {"provider": "deepseek", "price_gbp_per_million_input_tokens": 0.5,
            "price_gbp_per_million_output_tokens": 2.0}
    whole = json.dumps({"model": "m-1", "choices": [{"message": {"content": "{}"},
                                                      "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 1000000,
                                  "completion_tokens": 500000}}).encode("utf-8")
    c_whole, b_whole, p_whole = unrecorded_charge(rc_u, None, whole, 9.0)
    c_cut, b_cut, _p_cut = unrecorded_charge(rc_u, None, whole[:40], 9.0)
    c_err, _b_err, p_err = unrecorded_charge(rc_u, 500, b"busy", 9.0)
    check("a saved, unrecorded body is charged as its call would have been: from the token counts "
          "it returns, at its projected worst case where a cut write leaves them unreadable, and "
          "not at all where it is an error body",
          abs(c_whole - 1.5) < 1e-9 and b_whole == "returned token counts"
          and p_whole["model_string"] == "m-1" and c_cut == 9.0 and b_cut.startswith("projected")
          and c_err == 0.0 and p_err is None)
    stopped = [{"event": "start", "utc": "2026-10-01T10:00:00Z",
                "config_sha256": "fixture-config", "call_attempts_recorded": True,
                "reg1509_engagement_omitted": False},
               {"event": UNRECORDED, "row": 1, "window": 0, "cost_gbp": 0.25,
                "called_utc": "2026-10-01T10:01:00Z", "http_status": None,
                "parse_error": None,
                "response_file": "A-row001-w00-2026-10-01T100100Z.bin"},
               {"event": "response", "row": 1, "window": 0, "utc": "2026-10-01T10:05:00Z",
                "cost_gbp": 0.01, "model_string": "m-1", "fingerprint": None, "drift": None}]
    check("a body journalled on resume as received and not recorded at the time adds its charge to "
          "the spend and is never a response, so its call is re-issued and the record shows both "
          "charges",
          not replay(stopped[:2])["responses"] and len(replay(stopped[:2])["unrecorded"]) == 1
          and final_halt_at_end(stopped[:2]) is None
          and abs(replay(stopped)["spend"] - 0.26) < 1e-9
          and list(replay(stopped)["responses"]) == [(1, 0)])

    def _body(row, model, status=None, parse_error=None):
        return {"event": UNRECORDED, "row": row, "window": 0, "http_status": status,
                "parse_error": parse_error, "model_string": model, "fingerprint": None,
                "called_utc": "2026-10-01T10:04:00Z", "cost_gbp": 0.01,
                "response_file": "A-row%03d-w00-2026-10-01T100400Z.bin" % row}
    drifted = [_body(4, "m-2"), _body(5, "m-1")]
    final_u, _ref_u, recv_u = unrecorded_reasons({}, replay(events[:3]), drifted)
    journal_u = events[:3] + drifted
    check("on resume, a body received and not recorded that names another model than the "
          "reference is drift: the reason is written on its event, no later body is read, and "
          "replay reads it as the final halt though the halt event was never written",
          final_u is drifted[0] and drifted[0]["drift"] and drifted[1]["drift"] is None
          and drifted[1]["cannot_start"] is None and recv_u
          and [h["kind"] for h in replay(journal_u)["halts"]] == ["drift"]
          and final_halt_at_end(journal_u)["kind"] == "drift"
          and final_halt_at_end(journal_u[:4])["kind"] == "drift"
          and len(replay(journal_u + [{"event": "halt", "kind": "drift", "row": 4, "window": 0,
                                       "utc": "2026-10-01T10:04:01Z"}])["halts"]) == 1)
    first_u = [_body(1, "m-9")]
    final_f, _ref_f, _recv_f = unrecorded_reasons({"expected_model_string": "m-1"},
                                                  replay(events[:1]), first_u)
    joined = [_body(1, "m-1")]
    final_j, ref_j, recv_j = unrecorded_reasons({"expected_model_string": "m-1"},
                                                replay(events[:1]), joined)
    err_u = [_body(1, None, status=500), _body(2, None, parse_error="not JSON")]
    final_e, _ref_e, recv_e = unrecorded_reasons({"expected_model_string": "m-1"},
                                                 replay(events[:1]), err_u)
    check("on resume, the run's first model response received and not recorded is compared with "
          "the expected model string; one that passes gives the reference its values, so the "
          "re-issued call is read for drift against it and is not the run's first call; an error "
          "body or a body that does not parse is read for neither",
          final_f is first_u[0] and first_u[0]["cannot_start"] and first_u[0]["drift"] is None
          and final_halt_at_end(events[:1] + first_u)["kind"] == "cannot start"
          and final_j is None and recv_j and ref_j["model_string"] == "m-1"
          and replay(events[:1] + joined)["reference"]["model_string"] == "m-1"
          and drift_reason(ref_j, {"model_string": "m-2", "fingerprint": None}) is not None
          and final_e is None and not recv_e
          and all(e["drift"] is None and e["cannot_start"] is None for e in err_u)
          and replay(events[:1] + err_u)["reference"] is None)
    fm = {"answers": unknown_answers("fixture")}
    fm["answers"][q1] = {"value": False, "quote": "fixed at release", "status": "accepted"}
    fm["answers"][q2] = {"value": True, "quote": doc, "status": "accepted"}
    sq = short_accepted_quotations([fm])
    check("accepted quotations shorter than five words are counted by question, and nothing more",
          sq["by_question"][q1] == 1 and sq["by_question"][q2] == 0 and sq["total"] == 1)

    rc = {"price_gbp_per_million_input_tokens": 0.5, "price_gbp_per_million_output_tokens": 2.0,
          "max_output_tokens_bound": 1000}
    c, basis = call_cost(rc, {"input_tokens": 1000000, "output_tokens": 500000}, 99.0)
    check("spend is computed from the returned token counts",
          abs(c - 1.5) < 1e-9 and basis == "returned token counts", c)
    c, basis = call_cost(rc, {"input_tokens": None, "output_tokens": 10}, 0.25)
    check("a response without token counts is charged its projected worst case",
          c == 0.25 and basis.startswith("projected"))
    p = projected_cost(rc, "ab", "c\u00e9")
    check("the projection counts every UTF-8 byte of the prompt as a token",
          abs(p - (5 * 0.5 + 1000 * 2.0) / 1e6) < 1e-12, p)

    ref = {"model_string": "m-1", "fingerprint": "fp-1"}
    check("the same model string and fingerprint is no drift",
          drift_reason(ref, {"model_string": "m-1", "fingerprint": "fp-1"}) is None)
    check("a changed fingerprint is drift",
          drift_reason(ref, {"model_string": "m-1", "fingerprint": "fp-2"}) is not None)
    check("a changed model string is drift",
          drift_reason(ref, {"model_string": "m-2", "fingerprint": "fp-1"}) is not None)
    check("the expected model string is compared with the first response alone: where that "
          "response named no model, a later response is read against the reference the responses "
          "return, never against the expected string",
          drift_reason({"model_string": None, "fingerprint": None},
                       {"model_string": "m-9", "fingerprint": None}) is None
          and drift_reason({"model_string": "m-9", "fingerprint": None},
                           {"model_string": "m-1", "fingerprint": None}) is not None)
    check("with expected_model_string filled, a first response naming another model means the "
          "run cannot start; the same model, no model named or an empty expected string does not, "
          "and a response naming no model is recorded 'model not stated' and halts nothing",
          first_response_reason({"expected_model_string": "m-1"},
                                {"model_string": "m-9"}) is not None
          and first_response_reason({"expected_model_string": "m-1"}, {"model_string": "m-1"}) is None
          and first_response_reason({"expected_model_string": "m-1"}, {"model_string": None}) is None
          and first_response_reason({"expected_model_string": ""}, {"model_string": "m-9"}) is None
          and model_note({"model_string": None}) == MODEL_NOT_STATED
          and model_note({"model_string": "m-1"}) is None
          and model_strings_of([{"model_string": "m-1"}, {"model_string": None},
                                {"model_string": "m-1"}]) == ["m-1", MODEL_NOT_STATED])
    check("a response that returns no fingerprint is recorded, and is not by itself drift",
          drift_reason(ref, {"model_string": "m-1", "fingerprint": None}) is None)
    r2, changed = updated_reference({"model_string": "m-1", "fingerprint": None},
                                    {"model_string": "m-1", "fingerprint": "fp-7"})
    check("the first fingerprint a run returns becomes its reference",
          changed and r2["fingerprint"] == "fp-7")

    tpl = json.loads(json.dumps(CONFIG_TEMPLATE))
    tpl["classifier_sha256"] = REGISTERED_CLASSIFIER_SHA256
    tpl["osf_registration_id"] = "synthetic-fixture-registration"
    tpl["osf_approved_utc"] = "2026-09-27T12:00:00Z"
    for run_ in RUN_NAMES:
        tpl["runs"][run_].update({"price_gbp_per_million_input_tokens": 0.5,
                                  "price_gbp_per_million_output_tokens": 2.0})
    departures = []
    for run_, field, value in (("A", "window_chars", 50000), ("A", "temperature", 1.0),
                               ("B", "temperature", 1.0),
                               ("A", "model", "synthetic-unregistered-A"),
                               ("B", "model", "synthetic-unregistered-B"),
                               ("A", "max_output_tokens", None), ("B", "max_output_tokens", 8000),
                               ("B", "max_output_tokens_bound", 8000), ("B", "cap_gbp", 20.0),
                               ("B", "provider", "deepseek"),
                               ("B", "endpoint", "https://api.deepseek.com/chat/completions")):
        bad = json.loads(json.dumps(tpl))
        bad["runs"][run_][field] = value
        departures.append(_refused(lambda b=bad, r=run_: check_run_config(b, r)))
    for key_, value in (("cap_total_gbp", 25.0), ("order_sha256", "0" * 64),
                        ("classifier_sha256", "0" * 64)):
        bad = json.loads(json.dumps(tpl))
        bad[key_] = value
        departures.append(_refused(lambda b=bad: check_run_config(b, "A")))
    check("the config template carries the registered identity and constants of both runs, and a "
          "config that departs from any of them is refused",
          not _refused(lambda: check_run_config(tpl, "A"))
          and not _refused(lambda: check_run_config(tpl, "B")) and all(departures),
          departures)
    unfilled_b = json.loads(json.dumps(tpl))
    unfilled_b["runs"]["B"]["model"] = ""
    unpriced_b = json.loads(json.dumps(tpl))
    unpriced_b["runs"]["B"]["price_gbp_per_million_input_tokens"] = None
    check("Run A does not start until runs.B passes the same check, so the one config, which "
          "cannot change once Run A has recorded a model response, can always start Run B",
          not _refused(lambda: check_collect_config(tpl, "A"))
          and not _refused(lambda: check_collect_config(tpl, "B"))
          and not _refused(lambda: check_run_config(unfilled_b, "A"))
          and _refused(lambda: check_collect_config(unfilled_b, "A"))
          and _refused(lambda: check_collect_config(unpriced_b, "A")))

    # Regression definitions only. Like the whole self-test, these run only
    # in the separately authorised post-registration workflow.
    wrong_close = dict(tpl, window_close_utc="2026-10-12T23:59:00Z")
    no_id = dict(tpl, osf_registration_id="")
    opened, closes = registered_window(tpl)
    check("the fixed retrieval close and registration identity cannot be replaced by config",
          _refused(lambda: check_run_config(wrong_close, "A"))
          and _refused(lambda: check_run_config(no_id, "A"))
          and check_retrieval_time("2026-09-27T12:00:00Z", opened, closes) == opened
          and _refused(lambda: check_retrieval_time("2026-10-12T00:00:00Z", opened, closes)))
    check("non-finite or negative prices/spend cannot disable a cap comparison",
          all(_refused(lambda v=v: finite_number(v, "fixture cost"))
              for v in (float("nan"), float("inf"), float("-inf"), -0.01, True, 10 ** 400))
          and finite_number(0.0, "fixture zero charge") == 0.0
          and _refused(lambda: json.loads('{"price":NaN}', parse_constant=reject_json_constant)))
    recovery_start = {"event": "start", "utc": "2026-09-27T10:00:00Z",
                      "config_sha256": "fixture-config", "call_attempts_recorded": True,
                      "reg1509_engagement_omitted": True}
    recovery_body = {"event": UNRECORDED, "row": 1, "window": 0,
                     "called_utc": "2026-09-27T10:01:00Z", "utc": "2026-09-27T10:05:00Z",
                     "http_status": None, "parse_error": None}
    recovery_restart = dict(recovery_start, utc="2026-09-27T10:04:00Z",
                            reg1509_engagement_omitted=False)
    recovery_history = [recovery_start, recovery_restart, recovery_body]
    facts = recovery_provenance(recovery_history, "fixture-config")
    orphan = {"row": 1, "window": 0, "called_utc": "2026-09-27T10:01:00Z"}
    check("recovery keeps the original call time and omission, and refuses another configuration",
          facts["first_call_utc"] == "2026-09-27T10:01:00Z"
          and facts["last_call_utc"] == "2026-09-27T10:01:00Z"
          and facts["reg1509_engagement_omitted"] is True
          and _refused(lambda: recovery_provenance(recovery_history, "different-config"))
          and _refused(lambda: recovery_provenance([], "fixture-config", [orphan]))
          and _refused(lambda: recovery_provenance([recovery_start], "different-config", [orphan])))
    attempt = {"event": "call_attempt", "utc": "2026-09-27T10:01:00Z",
               "row": 1, "window": 0, "config_sha256": "fixture-config"}
    check("an unresolved attempt prevents changing settings without changing the first-response seal",
          _refused(lambda: recovery_provenance([recovery_start, attempt], "different-config"))
          and recovery_provenance([dict(recovery_start, reg1509_engagement_omitted=False)],
                                  "different-config")["first_call_utc"] is None)

    ok_parse = parse_response("deepseek", json.dumps({
        "model": "m-1", "choices": [{"message": "not an object", "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1}}).encode("utf-8"))
    check("a JSON body in an unexpected shape raises nothing: it is a response whose reply is "
          "unusable, and it is not re-issued",
          ok_parse["parse_error"] is None and ok_parse["shape_error"] is not None
          and ok_parse["model_string"] == "m-1"
          and unusable_reason("deepseek", ok_parse) is not None)
    check("a body that is not JSON carries no model response and is re-issued on resume",
          parse_response("gemini", b"<html>busy</html>")["parse_error"] == "response body is not JSON")
    check("a blocked, cut-off or empty reply, and one whose finish reason is missing or unusual, is "
          "unusable, and a reply completed normally with text is the model's answer",
          unusable_reason("gemini", {"finish_reason": "no candidate (block reason: SAFETY)",
                                     "text": ""}) is not None
          and unusable_reason("gemini", {"finish_reason": "MAX_TOKENS", "text": "{\"q"}) is not None
          and unusable_reason("deepseek", {"finish_reason": "length", "text": "{"}) is not None
          and unusable_reason("deepseek", {"finish_reason": "content_filter", "text": ""}) is not None
          and unusable_reason("deepseek", {"finish_reason": "stop", "text": "  "}) == "empty reply"
          and unusable_reason("deepseek", {"finish_reason": None, "text": "{}"}) is not None
          and unusable_reason("deepseek", {"finish_reason": "insufficient_system_resource",
                                           "text": "{}"}) is not None
          and unusable_reason("deepseek", {"finish_reason": "stop", "text": "{}"}) is None
          and unusable_reason("gemini", {"finish_reason": "STOP", "text": "not json"}) is None)

    saved_pypdf = sys.modules.get("pypdf")
    fake = type(sys)("pypdf")
    fake.__version__ = "0.0.0"
    sys.modules["pypdf"] = fake
    try:
        extract_text(b"%PDF-1.4 fixture", "application/pdf")
        other_refused = False
    except ExtractionError as e:
        other_refused = PYPDF_PINNED in str(e)
    finally:
        if saved_pypdf is None:
            del sys.modules["pypdf"]
        else:
            sys.modules["pypdf"] = saved_pypdf
    env = run_environment()
    check("PDF extraction refuses a pypdf other than the pinned 5.1.0, and the start event records "
          "the interpreter's and pypdf's versions",
          other_refused and PYPDF_PINNED == "5.1.0" and env["pypdf_pinned"] == PYPDF_PINNED
          and bool(env["python"]) and bool(env["python_implementation"]))

    ds = json.dumps({"id": "x", "model": "m-1", "system_fingerprint": "fp-1",
                     "choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}],
                     "usage": {"prompt_tokens": 10, "completion_tokens": 3}}).encode("utf-8")
    pd = parse_response("deepseek", ds)
    check("a Run A response shape yields its text, model string, fingerprint and counts",
          pd["text"] == "{}" and pd["model_string"] == "m-1" and pd["fingerprint"] == "fp-1"
          and pd["input_tokens"] == 10 and pd["output_tokens"] == 3)
    gm = json.dumps({"candidates": [{"content": {"parts": [
        {"text": "{\"a\""}, {"text": ": 1}"}, {"text": "hidden", "thought": True}]},
        "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 7, "candidatesTokenCount": 2,
                          "thoughtsTokenCount": 5},
        "modelVersion": "g-1"}).encode("utf-8")
    pg = parse_response("gemini", gm)
    check("a Run B response shape joins its text parts, leaves out thoughts and counts "
          "thinking as output", pg["text"] == '{"a": 1}' and pg["model_string"] == "g-1"
          and pg["input_tokens"] == 7 and pg["output_tokens"] == 7)

    parsed, err = parse_sheet_text('```json\n{"a": 1}\n```')
    check("one code fence around the JSON is removed", parsed == {"a": 1} and err is None)
    check("the canonical JSON is key-sorted and compact",
          canonical_json({"b": 1, "a": [1, 2]}) == b'{"a":[1,2],"b":1}')

    ws = build_windows([{"doc_id": "R001-01"}], {"R001-01": "x" * 10000}, 5000)
    check("a long document is read in consecutive overlapping windows",
          len(ws) == 3 and ws[0]["segments"][0]["end"] == 5000
          and ws[1]["segments"][0]["start"] == 3000 and ws[2]["segments"][0]["end"] == 10000)

    ok = all(r["pass"] for r in results)
    if verbose:
        print("study-ac collector fixture test (%s)" % COLLECTOR_VERSION)
        for r in results:
            print("  [%s] %s" % ("PASS" if r["pass"] else "FAIL", r["check"]))
            if not r["pass"]:
                print("         got: %r" % (r["detail"],))
        print("  %s" % ("ALL PASS" if ok else "FAILURES: the run stops here"))
    return ok


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv == ["--selftest"]:
        argv = ["selftest"]
    ap = argparse.ArgumentParser(description=COLLECTOR_VERSION)
    sub = ap.add_subparsers(dest="command")
    sub.add_parser("selftest", help="offline fixture test")
    sub.add_parser("template", help="print the config template")
    for name in ("plan", "merge"):
        p = sub.add_parser(name)
        p.add_argument("--config", required=True)
    p = sub.add_parser("collect")
    p.add_argument("--config", required=True)
    p.add_argument("--run", required=True, choices=RUN_NAMES)
    p.add_argument("--no-engagement", dest="no_engagement", action="store_true",
                   help="start Run A without a recorded literature engagement; the omission "
                        "is recorded in the start event, and P7 is then scored untested")
    p = sub.add_parser("commit")
    p.add_argument("--config", required=True)
    p.add_argument("--run", required=True, choices=RUN_NAMES)
    p.add_argument("--halted", action="store_true")
    a = ap.parse_args(argv)
    if a.command is None:
        ap.print_help()
        return 2
    commands = {"template": cmd_template, "plan": cmd_plan, "collect": cmd_collect,
                "commit": cmd_commit, "merge": cmd_merge}
    try:
        if a.command == "selftest":
            return 0 if selftest() else 1
        return commands[a.command](a)
    except Refusal as e:
        print("REFUSED: %s" % e)
        return 2


if __name__ == "__main__":
    sys.exit(main())
