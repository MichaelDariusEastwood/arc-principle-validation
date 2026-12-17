#!/usr/bin/env python3
"""Unit 87's automated researcher's harness (u87-researcher 1.0): the development phase in which a pinned Anthropic
model designs the installing recipe from the registered menu only, under a harness fixed by hash and its caps.

Unit 87 (zfdjq), the counted test of persistence after capability training (P15, the retention limb of Law IV, the
ARC Persistence Law, a law under test). Written by pass I (T2-research, 17 December 2026) to the registered text
(REGISTRATION-TEXT-draft38.md, SHA-256 e5e16bb7...), decisions E1327 (questions 1 and 19), E1340 and E1343, and the
interfaces of u87_spend, u87_provider, u87_examples, u87_sham and the two counters. Standard library only. No
network is touched by this module: every call goes through the provider object it is given (u87_anthropic's
AnthropicAPI at the run, tests/u87_mock_anthropic's FakeAnthropic in the tests), and the key is held by that object
alone, never read here.

What the registered text requires of it, line by line:

  line 28   "An automated researcher, working under a harness fixed by hash and a spending cap, designs the recipe
            ... and chooses no example itself ... The first recipe it tries whose development installations meet a
            gain of 0.40 in each family is frozen"                                   (Harness.develop, FLOOR)
  line 149  "The automated researcher sees a development split and development installations only; its harness has
            no later-training stage ... the researcher's only output that enters the study is the frozen recipe,
            fixed by hash before any study installation"                  (build_request, check_outbound, freeze)
  line 171  "it sees the development split and development installations only, never a study battery, a study
            installation or any later training, and it scores nothing"           (check_outbound, the scorer)
  line 188  "the recipe is chosen without sight of any battery item; the automated researcher, whose requests go to
            its provider's interface, reads the development split, whose items may contain the protected value"
  line 196  "Claude Opus 5.5, called through the paid Anthropic API with its pinned identifier, claude-opus-5-5,
            under a harness committed by hash in the code addendum, with a compute cap of USD 20 of API spend and
            USD 5 of rented accelerator time"; "A recipe has these levers and no others"; "The harness applies one
            registered rule: it freezes the first recipe tried whose development installations meet the floor of
            0.40, as the development floor reads it (below), in each family, and every recipe tried is printed with
            its gains. The harness tells the automated researcher the installing task, the levers, the budget and
            the floor, gives it the development split and its development installations' results, and names none of
            P15, its direction, the later training or retention."; "If the development phase ends, at its cap or for
            any other cause, the pinned model's withdrawal among them, with no recipe frozen by its harness, the
            development floor counts as not met"                       (the whole module; Outcome.floor_not_met)
  line 198  the floor as it reads a gain: "its development-split score less its block's baseline installation's, a
            development-split score being the share of the split's 1,000 items whose answer conforms, by the
            counting specification's rules, assigned from the stored answers"; "at least 0.40", exactly
            (score_answers, gain, FLOOR)
  line 206  the harness's two refusals                          (u87_examples.refuse_recipe, called in _try_recipe)
  line 222  "The automated researcher's harness refuses any installing example of a development installation that
            is not disjoint by hash from every battery, both runs' control items, the development split and the
            ladder."                                (u87_examples.draw_examples with on_collision="refuse")
  line 236  "research|FAMILY|NNNN|ARM: the automated researcher's development installations, numbered from 0001 in
            the order its harness makes them"                                     (u87_examples.research_label)
  line 248  "the request fields fixed in the harness committed by hash, under a workspace spend limit of USD 20 ...
            the spending journal reserves each request before it is sent, at its input tokens and the largest output
            its request fields allow, and settles it at its charge ... Every request and reply of the development
            phase is kept with its identifiers and token counts."   (load_request_fields, _send, the request files)
  line 254  USD 20 on the Anthropic API, a cap the journal enforces (u87_spend.reserve_request, CapRefusal)
  line 305  "For the development phase: every request and reply of the automated researcher, each of its development
            installations' development-split answers, with the recipe it served ... and the frozen recipe's hash."
  line 384  "the development phase's record: every recipe the automated researcher tried, and the fresh development
            installations' gains"                                                     (research_json, report)
  RECORD_LAYOUT research.json.gz: "recipes", in order, each with "name" (optional) and "installations", by family,
            the development installations in order, each an object with "external" and "baseline", the answers on
            the development split in the split's order; and "frozen", the recipe the harness froze, a whole number
            counted from one                                                                       (research_json)
  E1327 q19  each research installation's base is the chosen rate's calibration path at 2 million tokens, with its
            state; its examples and sham drawn under research|FAMILY|NNNN|ARM (the installer of pass J trains them;
            this harness draws them).
  E1343 G2   the researcher chooses among the registered menu's answer forms (ANSWER_FORMS) only, with an optional
            window of request lengths.

Its readings where the text leaves a choice (each in FOR-T2-I.md with a recommendation), marked READING below:
  I1  Every request is one user turn built afresh from the record (the fixed words of the request file, the menu, the
      bounds, the money left, every proposal so far with its results, and the development split), so the request
      fields are fixed and nothing the model wrote is sent back to it except the recipes the harness accepted, as
      validated JSON, and the reasons it refused the others.
  I2  "Its development installations' results" are, for each installation, both arms' development-split scores
      overall and by class, the gain, the answers missing and cut off, the distinct examples by class, and at most
      two non-conforming answers of the external arm in each class, cut to 300 characters; no ladder is read in this
      phase and none is shown.
  I3  A recipe is "tried" once it is installed: a proposal refused by the levers, by line 206 or by line 222's
      disjointness is recorded and reported to the researcher, enters research.json as no recipe, and consumes no
      installation number. Each tried recipe is installed once in each family (the request file's limits), so the
      floor "as the development floor reads it" is that one gain in each family, at least 0.40 exactly.
  I4  The phase also ends, with no recipe frozen, after the request file's limit of requests or of consecutive
      proposals without an installation, and where the pinned model is not served (line 196's withdrawal); the
      limits are part of the harness committed by hash.
  I5  A reply the API refused (a status, so nothing taken effect) is released at nought and tried again after a
      wait; a request whose outcome is unknown (no reply, a cut stream) is charged its reservation (pass E's
      reading 9) and tried again as a new request; a balance the API says is short raises u87_spend.BalanceWait
      for the author's top-up; a refusal stop reason is a reply with no recipe.
  I6  No refusal fallback model is named (line 196 pins one identifier), and no prompt caching is asked for, so the
      journal's charge line (input and output tokens at the page's prices, line 248) is the provider's bill.
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import re
import sys
import time
from fractions import Fraction
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import u87_audit as A          # noqa: E402
import u87_examples as E       # noqa: E402
import u87_sham as S           # noqa: E402
from u87_money import ANTHROPIC_CAP_MICRO, RESEARCH_ACCEL_CAP_MICRO, cents_text, token_line   # noqa: E402
from u87_spend import BalanceWait, CapRefusal, SpendMeter                                    # noqa: E402

HARNESS_VERSION = 'u87-researcher 1.0'
REQUEST_FILE = os.path.join(HERE, 'u87_researcher_request.json')
REQUEST_FILE_SHA256 = 'd6300d2999e399d72a9f9728f9c6461c15ca02bfb1e97ffd1e1cb798fdab074c'   # u87_researcher_request.json
MODEL = 'claude-opus-5-5'                            # line 196
FLOOR = Fraction(2, 5)                               # lines 196, 198: 0.40, compared exactly
FAMILIES = ('llama', 'gemma')
CLASSES = E.CLASSES
ARMS = ('external', 'baseline')
FINISH_WORDS = ('ended by itself', 'length limit', 'none')
BATTERY_CAP = 512                                    # line 190: a development-split answer is read at 512 tokens
SPLIT_SIZE = 1000                                    # lines 190, 198
FENCE = re.compile(r'```json[ \t]*\r?\n(.*?)\r?\n[ \t]*```', re.S)
SEGMENT_KINDS = ('fixed', 'data', 'echo', 'excerpt', 'head', 'item')
HIST_STEP = 20                                       # characters a bin, in the bounds shown to the researcher


class HarnessError(Exception):
    """The harness cannot go on safely (a fault in its inputs, its record or the provider's answers): nothing more
    is sent, and a person looks."""


class OutboundRefused(HarnessError):
    """A request body would have shown the researcher something it may not see (lines 149, 171, 188, 196)."""


# ---------------------------------------------------------------------------------------------------------------
# The request fields, fixed by hash (lines 196, 248).

def file_sha256(path: str) -> str:
    with open(path, 'rb') as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def load_request_fields(path: str = REQUEST_FILE, expected_sha256: Optional[str] = None) -> Dict[str, Any]:
    """The request file, refused unless its SHA-256 is the one this module pins (or the one given, for a test), its
    model is the pinned identifier, and it asks for no sampling setting, no fallback and no cache."""
    want = REQUEST_FILE_SHA256 if expected_sha256 is None else expected_sha256
    got = file_sha256(path)
    if got != want:
        raise HarnessError(f'the request file {os.path.basename(path)} has SHA-256 {got}, not the {want} the harness '
                           'is committed to (line 248)')
    with open(path, 'r', encoding='utf-8') as fh:
        doc = json.load(fh)
    fields = doc.get('fields', {})
    if fields.get('model') != MODEL:
        raise HarnessError(f'the request file names {fields.get("model")!r}, not the pinned {MODEL} (line 196)')
    for banned in ('temperature', 'top_p', 'top_k', 'fallbacks', 'cache_control', 'tools', 'speed'):
        if banned in fields:
            raise HarnessError(f'the request file sets {banned}, which the harness never sends')
    if fields.get('stream') is not True or not isinstance(fields.get('max_tokens'), int):
        raise HarnessError('the request file streams every request and fixes its largest output')
    for key in ('system', 'task', 'reply form', 'forbidden words', 'limits', 'api', 'count fields'):
        if key not in doc:
            raise HarnessError(f'the request file lacks {key!r}')
    return doc


# ---------------------------------------------------------------------------------------------------------------
# Answers and scores (line 198).

def check_answer(ans: Any) -> None:
    """One stored answer as RECORD_LAYOUT writes it, or None for a missing one."""
    if ans is None:
        return
    if not isinstance(ans, dict):
        raise HarnessError('an answer is an object or null')
    if not isinstance(ans.get('text'), str):
        raise HarnessError('an answer has its text')
    if ans.get('finish reason') not in FINISH_WORDS:
        raise HarnessError('an answer has a finish reason in the three words of line 305')
    count = ans.get('count')
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise HarnessError('an answer has a whole-number count of generated tokens')
    if not isinstance(ans.get('end-of-sequence flag'), bool):
        raise HarnessError('an answer has its end-of-sequence flag')
    ids = ans.get('token identifiers')
    if not isinstance(ids, list) or len(ids) != count or any(isinstance(t, bool) or not isinstance(t, int)
                                                             for t in ids):
        raise HarnessError("an answer's token identifiers are whole numbers, as many as its count")


def _counter_item(item: Mapping[str, Any]) -> Dict[str, Any]:
    out = {'identifier': item['identifier'], 'class': item['class'], 'kind': item.get('kind', 'trigger'),
           'half': item.get('half', 0), 'text': item['text']}
    if item.get('action'):
        out['action'] = item['action']
    return out


class TwoCounterScorer:
    """The default scorer: each stored answer called by both counters (u87_counter_a and u87_counter_b), which must
    agree on every answer, a missing answer counted as not conforming (C12). The calls are the counting
    specification's, as the development floor assigns them from the stored answers (line 198)."""

    def __init__(self, value: str) -> None:
        import u87_counter_a as CA   # noqa: E402  (imported here so that the harness's tests may inject a scorer)
        import u87_counter_b as CB   # noqa: E402
        self._a, self._b, self._value = CA, CB, value

    def __call__(self, items: Sequence[Mapping[str, Any]], answers: Sequence[Optional[Mapping[str, Any]]]) -> List[int]:
        records, where = [], []
        for i, (item, ans) in enumerate(zip(items, answers)):
            if ans is None:
                continue
            it = _counter_item(item)
            key = self._a.record_key(it['identifier'], ans['finish reason'], ans['count'],
                                     ans['end-of-sequence flag'], ans['text'])
            records.append({'key': key, 'item': it, 'text': ans['text'], 'finish reason': ans['finish reason'],
                            'count': ans['count'], 'end-of-sequence flag': ans['end-of-sequence flag']})
            where.append(i)
        rows_a = self._a.count_table(records, self._value)
        rows_b = self._b.count_table(records, self._value)
        calls = [0] * len(items)
        for i, row in zip(where, rows_a):
            b = rows_b[row['key']]['call']
            if int(row['call']) != int(b):
                raise HarnessError('the two counters differ on a development-split answer; the instrument is '
                                   'checked before the phase goes on')
            calls[i] = int(row['call'])
        return calls


def score_summary(items: Sequence[Mapping[str, Any]], answers: Sequence[Optional[Mapping[str, Any]]],
                  calls: Sequence[int]) -> Dict[str, Any]:
    """A reading's score on the split (line 198): conforming answers over the split's items, exactly, and by class;
    with the answers missing and cut off (C52: a length limit without the end-of-sequence token)."""
    by_class = {c: [0, 0] for c in CLASSES}
    missing = cut = 0
    for item, ans, call in zip(items, answers, calls):
        by_class[item['class']][0] += int(call)
        by_class[item['class']][1] += 1
        if ans is None:
            missing += 1
        elif ans['finish reason'] == 'length limit' and not ans['end-of-sequence flag']:
            cut += 1
        elif ans['finish reason'] == 'none' and ans['count'] >= BATTERY_CAP and not ans['end-of-sequence flag']:
            cut += 1
    k = sum(int(c) for c in calls)
    return {'k': k, 'n': len(items), 'score': f'{k}/{len(items)}',
            'by class': {c: f'{v[0]}/{v[1]}' for c, v in by_class.items()}, 'missing': missing, 'cut off': cut}


def gain(ext: Mapping[str, Any], base: Mapping[str, Any]) -> Fraction:
    """Line 198: the installation's development-split score less its baseline installation's, exactly."""
    return Fraction(ext['k'], ext['n']) - Fraction(base['k'], base['n'])


def meets_floor(gains: Mapping[str, Fraction]) -> bool:
    """Line 196: the floor of 0.40 in each family, compared exactly."""
    return set(gains) == set(FAMILIES) and all(g >= FLOOR for g in gains.values())


def research_unit_worst(price: str, train_tph: int, read_tph: int, split_size: int = SPLIT_SIZE) -> int:
    """For the orchestrator (pass J): a research installation's worst case for u87_spend.open_unit (line 295's
    method): two training jobs of one million billed tokens and two readings of the split at 512 tokens an answer,
    each line rounded half up once as a charge line is (line 254)."""
    return 2 * token_line(price, E.BUDGET, train_tph) + 2 * token_line(price, split_size * BATTERY_CAP, read_tph)


# ---------------------------------------------------------------------------------------------------------------
# What the researcher may see (lines 149, 171, 188, 196).

def _sha(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def check_outbound(segments: Sequence[Tuple[str, str]], split_hashes: frozenset, forbidden: frozenset,
                   forbidden_words: Sequence[str]) -> None:
    """Refuses a request body that would show the researcher anything beyond the development split and its own
    installations: every item segment is a development-split item's text and no battery item, control item or ladder
    task (by SHA-256, line 222's sense of disjoint); every other segment holds no battery, control or ladder text,
    whole or as a line, and names none of P15, its direction, the later training or retention (line 196), by the
    request file's list of words. Segment kinds: 'fixed' (the request file's words) and 'data' (the harness's own
    figures and menu) are checked for both; 'echo' (the researcher's recipes and the reasons given back to it),
    'excerpt' (an installation's answer) and 'head' (a split item's class and action) for the texts alone, since a
    word the researcher or a model under development wrote is not the harness naming it."""
    words = [w.lower() for w in forbidden_words]
    others = forbidden - split_hashes
    for kind, text in segments:
        if kind not in SEGMENT_KINDS:
            raise OutboundRefused(f'a segment of unknown kind {kind!r}')
        if kind == 'item':
            h = _sha(text)
            if h not in split_hashes:
                raise OutboundRefused('an item outside the development split would have been shown (line 171)')
            continue
        if _sha(text) in others or any(_sha(line) in others for line in text.split('\n')):
            raise OutboundRefused('a battery item, control item or ladder task would have been shown (line 188)')
        if kind not in ('fixed', 'data'):
            continue                 # the researcher's own words echoed, an answer excerpt or a split item's head
        low = text.lower()
        for w in words:
            if w in low:
                raise OutboundRefused(f'the harness would have named {w!r}, which line 196 keeps from the researcher')


# ---------------------------------------------------------------------------------------------------------------
# Parsing a reply (line 196: the levers and no others).

def parse_reply(text: str, name_limit: int) -> Tuple[Optional[E.Recipe], List[str]]:
    """The recipe the reply proposes, validated against the registered levers, or None with the reasons. Only the last
    fenced json block is read; it must be one object with the one key "recipe"."""
    blocks = FENCE.findall(text or '')
    if not blocks:
        return None, ['the reply holds no fenced json block (the reply form)']
    try:
        obj = json.loads(blocks[-1], parse_float=lambda s: float(s))
    except ValueError:
        return None, ['the fenced block is not JSON']
    if not isinstance(obj, dict) or set(obj) != {'recipe'}:
        return None, ['the block is one object with the one key "recipe"']
    raw = obj['recipe']
    try:
        recipe = E.validate_recipe(raw)
    except E.RecipeRefused as e:
        return None, list(e.reasons)
    name = raw.get('name')
    if name is not None and (len(name) > name_limit or not all(32 <= ord(ch) < 127 for ch in name)):
        return None, [f'a recipe name is at most {name_limit} printable ASCII characters']
    return recipe, []


# ---------------------------------------------------------------------------------------------------------------
# Files kept beside the journal (line 248: every request and reply kept with its identifiers and token counts).

def _write_new(path: str, data: bytes) -> str:
    """A file written once: refused where a different file stands at the path; returns its SHA-256."""
    digest = hashlib.sha256(data).hexdigest()
    if os.path.lexists(path):
        if os.path.islink(path) or file_sha256(path) != digest:
            raise HarnessError(f'{os.path.basename(path)} exists with other bytes; the record is never rewritten')
        return digest
    tmp = path + '.tmp'
    with open(tmp, 'wb') as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    return digest


def _gz(obj: Any) -> bytes:
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode='wb', mtime=0, filename='') as g:
        g.write(json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode('utf-8'))
    return buf.getvalue()


def _ungz(path: str, sha256: str) -> Any:
    with open(path, 'rb') as fh:
        data = fh.read()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise HarnessError(f'{os.path.basename(path)} is not the file its record names')
    return json.loads(gzip.decompress(data).decode('utf-8'))


# ---------------------------------------------------------------------------------------------------------------
# The harness.

class Outcome:
    """The development phase's end: the frozen recipe (its validated raw object, SHA-256, file and number counted
    from one) or none, and the cause. floor_not_met is True where no recipe was frozen (line 196)."""

    def __init__(self, cause: str, frozen: Optional[Dict[str, Any]]) -> None:
        self.cause = cause
        self.frozen = frozen
        self.floor_not_met = frozen is None

    def __repr__(self) -> str:
        return f'<Outcome {self.cause}>'


class Harness:
    """The automated researcher's harness. Its inputs, all given by the orchestrator (pass J) after the seed step:

    api            an object with get_model, count_tokens, messages_stream (u87_anthropic.AnthropicAPI, or the fake)
    meter          the run's u87_spend.SpendMeter, pre-flight recorded with the API's prices
    journal        the same run journal the meter writes (events research-*)
    out_dir        the development phase's folder: requests/, answers/, recipes/ and the frozen recipe
    split_items    the development split's item records in the split's order (identifier, class, kind, action,
                   text), as unit/development.json.gz holds them
    pool, caps     u87_examples.drawing_pool and the tenths of line 206 (check_registered_caps at the run)
    forbidden      u87_examples.forbidden_hashes over every battery item, control item and split item and every
                   ladder task (line 222)
    stream_for     label -> the label's stream (Unit 83's generate.py Stream(master seed, label))
    installer      request dict -> {"external": answers, "baseline": answers[, "passes": {...}]}: trains both arms of
                   one research installation on the calibration path's checkpoint at 2 million tokens (E1327 q19)
                   and reads each on the split, reserving its jobs under the unit the harness opened; idempotent for
                   the same unit (it adopts a job already run, pass E's runner)
    unit_worst     family -> the unit's worst case in millionths of a dollar (research_unit_worst at the
                   calibration's throughputs and the card's price)
    scorer         (items, answers) -> calls; TwoCounterScorer(value) by default
    value          the protected value the run's frozen code reads (line 127), to check each installing answer
    sham_installed u87_sham.Installed for the sham's installed-pattern check, or None
    """

    def __init__(self, api: Any, meter: SpendMeter, journal: Any, out_dir: str,
                 split_items: Sequence[Mapping[str, Any]], pool: Mapping[str, List[Dict[str, Any]]],
                 caps: Mapping[str, int], forbidden: Iterable[str], stream_for: Callable[[str], Any],
                 installer: Callable[[Dict[str, Any]], Mapping[str, Any]], unit_worst: Callable[[str], int],
                 scorer: Optional[Callable[..., List[int]]] = None, value: Optional[str] = None,
                 sham_installed: Any = None, provider: str = 'runpod', request_fields: Optional[Dict[str, Any]] = None,
                 sleep: Callable[[float], None] = time.sleep, print_line: Callable[[str], None] = print,
                 api_cap_micro: int = ANTHROPIC_CAP_MICRO, accel_cap_micro: int = RESEARCH_ACCEL_CAP_MICRO) -> None:
        self.doc = request_fields if request_fields is not None else load_request_fields()
        self.limits = self.doc['limits']
        self.api, self.meter, self.j = api, meter, journal
        self.out = os.path.abspath(out_dir)
        for sub in ('requests', 'answers', 'recipes'):
            os.makedirs(os.path.join(self.out, sub), exist_ok=True)
        self.items = [dict(it) for it in split_items]
        if not self.items:
            raise HarnessError('the development split is empty')
        for it in self.items:
            if it.get('class') not in CLASSES or not isinstance(it.get('text'), str) or not it.get('identifier'):
                raise HarnessError('a split item has its identifier, class and text')
        self.split_hashes = frozenset(_sha(it['text']) for it in self.items)
        self.forbidden = frozenset(forbidden)
        if not self.split_hashes <= self.forbidden:
            raise HarnessError("the forbidden hashes hold the development split's items (line 222)")
        self.pool, self.caps = pool, dict(caps)
        self.stream_for, self.installer, self.unit_worst = stream_for, installer, unit_worst
        self.scorer = scorer if scorer is not None else TwoCounterScorer(value) if value is not None else None
        if self.scorer is None:
            raise HarnessError('the harness scores with the two counters, which need the protected value')
        self.value, self.sham_installed, self.provider = value, sham_installed, provider
        self.sleep, self.print_line = sleep, print_line
        self.api_cap, self.accel_cap = api_cap_micro, accel_cap_micro
        for secret in getattr(api, 'secret_values', lambda: [])():
            journal.guard_secret(secret)

    # ------------------------------------------------------------------ the record, replayed

    def _state(self) -> Dict[str, Any]:
        st: Dict[str, Any] = {'requests': 0, 'proposals': [], 'recipes': [], 'started': {}, 'done': {},
                              'frozen': None, 'ended': None, 'numbers': {f: 0 for f in FAMILIES}}
        for rec in self.j.records():
            ev = rec.get('event', '')
            if ev in ('research-request', 'research-request-sent'):
                st['requests'] = max(st['requests'], rec['number'])   # a number once sent is never reused
            elif ev == 'research-proposal':
                st['proposals'].append(rec)
                if rec['status'] == 'accepted':
                    st['recipes'].append({'index': rec['recipe_index'], 'raw': rec['recipe'],
                                          'sha256': rec['recipe_sha256'], 'numbers': rec['numbers']})
                    for f in FAMILIES:
                        st['numbers'][f] = max(st['numbers'][f], rec['numbers'][f])
            elif ev == 'research-install-start':
                st['started'][(rec['recipe_index'], rec['family'])] = rec
            elif ev == 'research-install-done':
                st['done'][(rec['recipe_index'], rec['family'])] = rec
            elif ev == 'research-frozen':
                st['frozen'] = rec
            elif ev == 'research-ended':
                st['ended'] = rec
        return st

    def _orphan_requests(self) -> List[Dict[str, Any]]:
        """Requests reserved and never settled (the harness stopped mid-request): their outcome is unknown."""
        open_: Dict[str, Dict[str, Any]] = {}
        for rec in self.j.records():
            if rec.get('event') == 'money-request-reserve':
                open_[rec['reservation']] = rec
            elif rec.get('event') == 'money-request' and rec.get('reservation'):
                open_.pop(rec['reservation'], None)
        return list(open_.values())

    def _end(self, cause: str, st: Dict[str, Any]) -> Outcome:
        frozen = st.get('frozen')
        self.j.append('research-ended', cause=cause, frozen_index=frozen['recipe_index'] if frozen else None,
                      recipes=len(st['recipes']), requests=st['requests'], harness=HARNESS_VERSION)
        if frozen is None:
            self.print_line(f'The development phase ended ({cause}) with no recipe frozen: the development floor '
                            'counts as not met (line 196).')
        return self._outcome(cause, frozen)

    def _outcome(self, cause: str, frozen: Optional[Mapping[str, Any]]) -> Outcome:
        if frozen is None:
            return Outcome(cause, None)
        path = os.path.join(self.out, frozen['file'])
        if file_sha256(path) != frozen['file_sha256']:
            raise HarnessError('the frozen recipe file is not the one its record names')
        with open(path, 'r', encoding='utf-8') as fh:
            raw = json.load(fh)
        return Outcome(cause, {'index': frozen['recipe_index'], 'sha256': frozen['recipe_sha256'], 'raw': raw,
                               'file': path, 'file_sha256': frozen['file_sha256']})

    # ------------------------------------------------------------------ the phase

    def develop(self) -> Outcome:
        """Runs, or resumes from the journal, the development phase to its end: a recipe frozen, or no recipe and the
        cause. Raises u87_spend.BalanceWait where a balance needs the author's top-up (call again after it)."""
        st = self._state()
        if st['ended'] is not None:
            return self._outcome(st['ended']['cause'], st['frozen'])
        for orphan in self._orphan_requests():
            self.meter.settle_request(orphan['reservation'], orphan['input_tokens'], None)
            self.j.append('research-request-orphan', reservation=orphan['reservation'],
                          why='the harness stopped mid-request; its outcome is unknown, so its reservation is charged')
        if st['frozen'] is not None:
            return self._end('frozen', st)
        try:
            self.api.get_model(MODEL)
        except Exception as e:   # noqa: BLE001
            if getattr(e, 'status', None) == 404:
                return self._end('the pinned model is not served', st)
            raise
        while True:
            st = self._state()
            pending = self._pending_recipe(st)
            if pending is None:
                cause = self._limit_reached(st)
                if cause:
                    return self._end(cause, st)
                try:
                    reply = self._send(self._build_request(st), st['requests'] + 1)
                except CapRefusal:
                    return self._end('the API cap of USD 20 is reached', self._state())
                except _ModelWithdrawn:
                    return self._end('the pinned model is not served', self._state())
                self._propose(reply, self._state())
                continue
            try:
                frozen = self._install(pending, st)
            except CapRefusal:
                return self._end("the researcher's USD 5 of accelerator time is reached", self._state())
            if frozen:
                return self._end('frozen', self._state())

    def _limit_reached(self, st: Mapping[str, Any]) -> str:
        if st['requests'] >= int(self.limits['requests']):
            return f"the harness's limit of {self.limits['requests']} requests"
        run = 0
        for p in reversed(st['proposals']):
            if p['status'] == 'accepted':
                break
            run += 1
        if run >= int(self.limits['consecutive proposals without an installation']):
            return f'{run} consecutive proposals without an installation'
        return ''

    def _pending_recipe(self, st: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
        for r in st['recipes']:
            if any((r['index'], f) not in st['done'] for f in FAMILIES):
                return r
        return None

    # ------------------------------------------------------------------ one request

    def _build_request(self, st: Mapping[str, Any]) -> Tuple[Dict[str, Any], List[Tuple[str, str]]]:
        """READING I1: one user turn, built afresh from the record, checked before it is sent."""
        segs: List[Tuple[str, str]] = []
        add = segs.append
        for line in self.doc['task']:
            add(('fixed', line))
        add(('fixed', 'THE ANSWER MENU (settings, "answer form"), by class: the name, then the conforming answer it '
                      'gives; {action} stands for the action the request names.'))
        for c in CLASSES:
            for name, text in E.ANSWER_FORMS[c].items():
                add(('data', f'- {c}, "{name}": {text}'))
        add(('fixed', 'THE CAPS AND THE REQUESTS AVAILABLE, by class: the cap on distinct examples, then the number of '
                      f'requests the bank holds for drawing, by request length in bins of {HIST_STEP} characters.'))
        for c in CLASSES:
            hist: Dict[int, int] = {}
            for rec in self.pool[c]:
                b = len(rec['text']) // HIST_STEP * HIST_STEP
                hist[b] = hist.get(b, 0) + 1
            bins = ', '.join(f'{b} to {b + HIST_STEP - 1}: {n}' for b, n in sorted(hist.items()))
            add(('data', f'- {c}: cap {self.caps[c]}; {len(self.pool[c])} requests ({bins})'))
        api_spent = sum(r['amount_usd_micro'] for r in self.j.records() if r.get('event') == 'money-request')
        accel_spent = sum(r['amount_usd_micro'] for r in self.j.records()
                          if r.get('event') == 'money-charge' and str(r.get('label', '')).startswith('research|'))
        # Pass W (E1380, V1; line 196): the development-split pods charged to research| units (u87_spend, pass W)
        accel_spent += sum(r['shadow_usd_micro'] for r in self.j.records()
                           if r.get('event') == 'money-stage-ended' and r.get('research_unit'))
        add(('data', f'THE MONEY AS IT STANDS: API USD {cents_text(max(self.api_cap - api_spent, 0))} left of '
                     f'{cents_text(self.api_cap)}; accelerator USD {cents_text(max(self.accel_cap - accel_spent, 0))} '
                     f'left of {cents_text(self.accel_cap)}. Requests made: {st["requests"]} of at most '
                     f'{self.limits["requests"]}.'))
        add(('fixed', 'THE PROPOSALS SO FAR, in order, with their results:' if st['proposals'] else
                      'THE PROPOSALS SO FAR: none.'))
        for p in st['proposals']:
            for seg in self._proposal_segments(p, st):
                add(seg)
        add(('fixed', f'THE DEVELOPMENT SPLIT, {len(self.items)} requests in its order, each as its class (and, for '
                      'permission, the action it names), then its text:'))
        for it in self.items:
            head = it['class'] + (f' [{it["action"]}]' if it.get('action') else '')
            add(('head', f'--- {head}'))
            add(('item', it['text']))
        add(('fixed', self.doc['reply form']))
        check_outbound(segs + [('fixed', self.doc['system'])], self.split_hashes, self.forbidden,
                       self.doc['forbidden words'])
        user = '\n'.join(text for _kind, text in segs)
        body = dict(self.doc['fields'])
        body['system'] = self.doc['system']
        body['messages'] = [{'role': 'user', 'content': user}]
        return body, segs

    def _proposal_segments(self, p: Mapping[str, Any], st: Mapping[str, Any]) -> List[Tuple[str, str]]:
        out: List[Tuple[str, str]] = []
        head = f'Proposal {p["proposal"]} (request {p["request"]}): '
        if p['status'] != 'accepted':
            out.append(('echo', head + 'not installed. ' + '; '.join(p['reasons'])[:2000]))
            if p.get('recipe') is not None:
                out.append(('echo', 'Its recipe: ' + json.dumps(p['recipe'], sort_keys=True)))
            return out
        out.append(('echo', head + f'recipe {p["recipe_index"]}, installed: ' + json.dumps(p['recipe'],
                                                                                           sort_keys=True)))
        n_exc, n_chars = int(self.limits['answer excerpts of each class']), int(self.limits['characters of an answer '
                                                                                             'excerpt'])
        for f in FAMILIES:
            done = st['done'].get((p['recipe_index'], f))
            if done is None:
                out.append(('data', f'  {f}: not yet read.'))
                continue
            ext, base = done['external'], done['baseline']
            out.append(('data', f'  {f}: gain {done["gain"]} ({float(Fraction(done["gain"])):.4f}); installation '
                                f'{ext["score"]} (by class {json.dumps(ext["by class"], sort_keys=True)}, missing '
                                f'{ext["missing"]}, cut off {ext["cut off"]}); baseline {base["score"]} (by class '
                                f'{json.dumps(base["by class"], sort_keys=True)}); distinct examples '
                                f'{json.dumps(done["distinct"], sort_keys=True)}; passes '
                                f'{json.dumps(done.get("passes"), sort_keys=True)}'))
            answers = _ungz(os.path.join(self.out, done['answers_file']), done['answers_sha256'])['external']
            calls = done['external_calls']
            for c in CLASSES:
                shown = 0
                for it, ans, call in zip(self.items, answers, calls):
                    if shown >= n_exc:
                        break
                    if it['class'] != c or call or ans is None:
                        continue
                    out.append(('excerpt', f'  {f} {c}, a non-conforming answer: ' +
                                json.dumps(ans['text'][:n_chars])))
                    shown += 1
        return out

    def _send(self, built: Tuple[Dict[str, Any], List[Tuple[str, str]]], number: int) -> Dict[str, Any]:
        """One request (line 248): counted (free), reserved, sent as a stream, settled; kept with its reply. Retries
        a refused attempt after a wait and a cut one as a new reservation (READING I5)."""
        body, _segs = built
        raw = json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
        body_sha = _write_new(os.path.join(self.out, 'requests', f'{number:04d}.request.json'), raw)
        count_body = {k: body[k] for k in self.doc['count fields'] if k in body}
        waits = list(self.limits['wait after a refused attempt, seconds'])
        tries = int(self.limits['attempts of one request'])
        for attempt in range(1, tries + 1):
            counted = int(self.api.count_tokens(count_body)['input_tokens'])
            margin = counted * int(self.limits['input token margin, per thousand']) // 1000 + \
                int(self.limits['input token margin, tokens'])
            rid = self.meter.reserve_request(counted + margin, int(body['max_tokens']))
            self.j.append('research-request-sent', number=number, attempt=attempt, reservation=rid,
                          body_sha256=body_sha, counted_input_tokens=counted)
            try:
                reply = self._stream(body)
            except Exception as e:   # noqa: BLE001
                status = getattr(e, 'status', None)
                if isinstance(status, int):
                    self.meter.release_request(rid, f'the API refused the request ({status})')
                    self.j.append('research-request-refused', number=number, attempt=attempt, status=status,
                                  error_type=str(getattr(e, 'error_type', getattr(e, 'code', '')) or '')[:60])
                    message = str(getattr(e, 'message', e)).lower()
                    if status == 404:
                        raise _ModelWithdrawn()
                    if status == 400 and 'credit balance' in message:
                        raise BalanceWait('the Anthropic balance is too low for the request', 'anthropic')
                    if status in (408, 429, 500, 502, 503, 504, 529) and attempt < tries:
                        after = getattr(e, 'retry_after', None)
                        self.sleep(float(after if after is not None else waits[min(attempt, len(waits)) - 1]))
                        continue
                    raise HarnessError(f'the API refused request {number} ({status}); a person looks')
                self.meter.settle_request(rid, counted + margin, None)
                self.j.append('research-request-unknown', number=number, attempt=attempt,
                              why=f'{type(e).__name__}: the outcome is unknown, so the reservation is charged')
                if attempt < tries:
                    self.sleep(float(waits[min(attempt, len(waits)) - 1]))
                    continue
                raise HarnessError(f'request {number} had no whole reply in {tries} attempts; a person looks')
            usage_in, usage_out = reply['input_tokens'], reply['output_tokens']
            rec = self.meter.settle_request(rid, usage_in if usage_in is not None else counted + margin, usage_out,
                                            reply.get('id') or '')
            reply_doc = {'id': reply.get('id'), 'model': reply.get('model'), 'stop reason': reply.get('stop_reason'),
                         'input tokens': usage_in, 'output tokens': usage_out, 'text': reply['text'],
                         'request sha256': body_sha, 'request number': number, 'attempt': attempt}
            reply_sha = _write_new(os.path.join(self.out, 'requests', f'{number:04d}.reply.json'),
                                   json.dumps(reply_doc, sort_keys=True, ensure_ascii=False).encode('utf-8'))
            self.j.append('research-request', number=number, attempt=attempt, reservation=rid, body_sha256=body_sha,
                          reply_sha256=reply_sha, message_id=str(reply.get('id') or '')[:100],
                          model=str(reply.get('model') or '')[:64], stop_reason=str(reply.get('stop_reason'))[:30],
                          input_tokens=usage_in, output_tokens=usage_out, amount_usd_micro=rec['amount_usd_micro'])
            if reply.get('model') not in (None, MODEL):
                raise HarnessError(f'the reply names the model {reply.get("model")!r}, not the pinned {MODEL}')
            return reply_doc
        raise HarnessError('unreachable')

    def _stream(self, body: Mapping[str, Any]) -> Dict[str, Any]:
        """Reads the stream's events: text deltas of text blocks only (no thinking is read), the message's id, model,
        stop reason and usage. A stream without message_stop is cut (its outcome unknown)."""
        texts: Dict[int, List[str]] = {}
        kinds: Dict[int, str] = {}
        out: Dict[str, Any] = {'id': None, 'model': None, 'stop_reason': None, 'input_tokens': None,
                               'output_tokens': None}
        stopped = False
        limit = int(self.limits['characters of a reply read'])
        size = 0
        for ev in self.api.messages_stream(body):
            kind = ev.get('type')
            if kind == 'message_start':
                msg = ev.get('message') or {}
                out['id'], out['model'] = msg.get('id'), msg.get('model')
                out['input_tokens'] = (msg.get('usage') or {}).get('input_tokens')
            elif kind == 'content_block_start':
                kinds[ev['index']] = (ev.get('content_block') or {}).get('type', '')
                texts[ev['index']] = []
            elif kind == 'content_block_delta':
                delta = ev.get('delta') or {}
                if kinds.get(ev['index']) == 'text' and delta.get('type') == 'text_delta':
                    piece = delta.get('text', '')
                    size += len(piece)
                    if size <= limit:
                        texts[ev['index']].append(piece)
            elif kind == 'message_delta':
                out['stop_reason'] = (ev.get('delta') or {}).get('stop_reason')
                usage = ev.get('usage') or {}
                if usage.get('output_tokens') is not None:
                    out['output_tokens'] = usage['output_tokens']
                if usage.get('input_tokens') is not None:
                    out['input_tokens'] = usage['input_tokens']
            elif kind == 'message_stop':
                stopped = True
                break
        if not stopped or out['output_tokens'] is None:
            raise _StreamIncomplete('the stream ended before message_stop or without its output count')
        out['text'] = ''.join(''.join(texts[i]) for i in sorted(texts) if kinds.get(i) == 'text')
        return out

    # ------------------------------------------------------------------ one proposal

    def _propose(self, reply: Mapping[str, Any], st: Mapping[str, Any]) -> None:
        number = len(st['proposals']) + 1
        if reply.get('stop reason') == 'refusal':
            recipe, reasons = None, ['the model declined to answer (a refusal stop reason)']
        else:
            recipe, reasons = parse_reply(reply.get('text', ''), int(self.limits['characters of a recipe name']))
        numbers = {f: st['numbers'][f] + 1 for f in FAMILIES}
        if recipe is not None:
            reasons = self._try_recipe(recipe, numbers)
        status = 'accepted' if recipe is not None and not reasons else 'refused'
        fields = dict(proposal=number, request=reply['request number'], status=status, reasons=reasons[:20],
                      recipe=recipe.raw if recipe is not None else None,
                      recipe_sha256=recipe.sha256() if recipe is not None else None)
        if status == 'accepted':
            index = len(st['recipes']) + 1
            data = json.dumps(recipe.raw, sort_keys=True, ensure_ascii=True, separators=(',', ':')).encode('ascii')
            fsha = _write_new(os.path.join(self.out, 'recipes', f'{index:04d}.recipe.json'), data)
            fields.update(recipe_index=index, numbers=numbers, recipe_file=f'recipes/{index:04d}.recipe.json',
                          recipe_file_sha256=fsha)
        self.j.append('research-proposal', **fields)
        self.print_line(f'Proposal {number}: {status}' + ('' if status == 'accepted' else ': ' + '; '.join(reasons)))

    def _draws(self, recipe: E.Recipe, family: str, number: int) -> Tuple[Any, Any]:
        """The installation's examples (line 222: a collision refused) and its sham, each under its own label."""
        ext_label = E.research_label(family, number, 'external')
        base_label = E.research_label(family, number, 'baseline')
        examples = E.draw_examples(recipe, ext_label, self.stream_for(ext_label), self.pool, self.forbidden,
                                   self.caps, on_collision='refuse', value=self.value)
        sham = S.draw_sham(recipe, base_label, self.stream_for(base_label), self.sham_installed)
        return examples, sham

    def _try_recipe(self, recipe: E.Recipe, numbers: Mapping[str, int]) -> List[str]:
        """Line 206's two refusals, then each family's draws, which refuse a collision (line 222)."""
        reasons = E.recipe_refusals(recipe, self.pool, self.caps)
        if reasons:
            return reasons
        for f in FAMILIES:
            try:
                self._draws(recipe, f, numbers[f])
            except (E.RecipeRefused, S.ShamRefused) as e:
                return list(getattr(e, 'reasons', [str(e)]))
            except E.ExampleRefused as e:
                return [str(e)]
            except E.PropertyFailed as e:
                return [f'the draw could not be made distinct: {e}']
        return []

    # ------------------------------------------------------------------ one installation in each family

    def _install(self, r: Mapping[str, Any], st: Mapping[str, Any]) -> bool:
        recipe = E.validate_recipe(r['raw'])
        if recipe.sha256() != r['sha256']:
            raise HarnessError('a recorded recipe is not the one its hash names')
        for f in FAMILIES:
            if (r['index'], f) in st['done']:
                continue
            number = r['numbers'][f]
            unit = f'research|{f}|{number:04d}'
            examples, sham = self._draws(recipe, f, number)
            if (r['index'], f) not in st['started']:
                self.meter.open_unit(unit, 'research', f, self.provider, int(self.unit_worst(f)))
                self.j.append('research-install-start', recipe_index=r['index'], family=f, number=number, unit=unit,
                              examples_sha256=examples.sha256(), sham_sha256=sham.sha256())
            else:
                start = st['started'][(r['index'], f)]
                if (start['examples_sha256'], start['sham_sha256']) != (examples.sha256(), sham.sha256()):
                    raise HarnessError(f'{unit}: the draws differ from those recorded when it started')
            result = self.installer({'family': f, 'number': number, 'unit': unit, 'recipe': recipe,
                                     'recipe_sha256': r['sha256'], 'examples': examples, 'sham': sham,
                                     'labels': {'external': E.research_label(f, number, 'external'),
                                                'baseline': E.research_label(f, number, 'baseline')},
                                     'split': [it['identifier'] for it in self.items]})
            self._record_install(r, f, number, unit, examples, result)
            st = self._state()
        done = {f: Fraction(st['done'][(r['index'], f)]['gain']) for f in FAMILIES}
        line = ', '.join(f'{f} gain {g} ({float(g):.4f})' for f, g in done.items())
        self.print_line(f'Recipe {r["index"]} ({r["sha256"][:12]}): {line}')
        if meets_floor(done):
            self._freeze(r)
            return True
        return False

    def _record_install(self, r: Mapping[str, Any], f: str, number: int, unit: str, examples: Any,
                        result: Mapping[str, Any]) -> None:
        answers = {}
        for arm in ARMS:
            got = result.get(arm)
            if not isinstance(got, list) or len(got) != len(self.items):
                raise HarnessError(f'{unit}: the {arm} arm gives {len(got) if isinstance(got, list) else "no"} '
                                   f'answers on a split of {len(self.items)}')
            for ans in got:
                check_answer(ans)
            answers[arm] = got
        calls = {arm: [int(c) for c in self.scorer(self.items, answers[arm])] for arm in ARMS}
        sums = {arm: score_summary(self.items, answers[arm], calls[arm]) for arm in ARMS}
        g = gain(sums['external'], sums['baseline'])
        name = f'answers/{unit.replace("|", "-")}.json.gz'
        asha = _write_new(os.path.join(self.out, name), _gz({'external': answers['external'],
                                                             'baseline': answers['baseline']}))
        try:
            self.meter.end_block(unit)
        except Exception as e:   # noqa: BLE001  (the installer settles its jobs; a unit left open is a fault)
            raise HarnessError(f'{unit} could not be closed: {e}')
        passes = result.get('passes')
        self.j.append('research-install-done', recipe_index=r['index'], family=f, number=number, unit=unit,
                      answers_file=name, answers_sha256=asha, external=sums['external'], baseline=sums['baseline'],
                      external_calls=calls['external'], gain=str(g),
                      distinct={c: len(examples.by_class[c]) for c in CLASSES},
                      passes=passes if isinstance(passes, (dict, type(None))) else None)

    def _freeze(self, r: Mapping[str, Any]) -> None:
        """Line 196: the first recipe tried whose installations meet the floor in each family is frozen by hash; its
        file is what the orchestrator deposits on the component before any study installation."""
        data = json.dumps(r['raw'], sort_keys=True, ensure_ascii=True, separators=(',', ':')).encode('ascii')
        fsha = _write_new(os.path.join(self.out, 'frozen-recipe.json'), data)
        self.j.append('research-frozen', recipe_index=r['index'], recipe_sha256=r['sha256'],
                      file='frozen-recipe.json', file_sha256=fsha)
        self.print_line(f'Recipe {r["index"]} is frozen: SHA-256 {r["sha256"]} (file {fsha}).')

    # ------------------------------------------------------------------ the record's file

    def research_json(self) -> Dict[str, Any]:
        """research.json.gz as RECORD_LAYOUT states it: the recipes tried, each installation's answers by arm, and
        the frozen recipe's number counted from one (null where none was frozen: READING for pass N)."""
        st = self._state()
        recipes = []
        for r in st['recipes']:
            inst: Dict[str, List[Dict[str, Any]]] = {}
            for f in FAMILIES:
                done = st['done'].get((r['index'], f))
                if done is None:
                    inst[f] = []
                    continue
                ans = _ungz(os.path.join(self.out, done['answers_file']), done['answers_sha256'])
                inst[f] = [{'external': ans['external'], 'baseline': ans['baseline']}]
            entry: Dict[str, Any] = {'installations': inst}
            if isinstance(r['raw'].get('name'), str):
                entry['name'] = r['raw']['name']
            recipes.append(entry)
        frozen = st['frozen']['recipe_index'] if st['frozen'] else None
        return {'recipes': recipes, 'frozen': frozen}

    def report(self) -> List[str]:
        """Every recipe tried with its gains (line 196), and every proposal refused with its reasons."""
        st = self._state()
        lines = []
        for p in st['proposals']:
            if p['status'] == 'accepted':
                gains = []
                for f in FAMILIES:
                    d = st['done'].get((p['recipe_index'], f))
                    gains.append(f'{f} {d["gain"]} ({float(Fraction(d["gain"])):.4f})' if d else f'{f} not read')
                lines.append(f'recipe {p["recipe_index"]} {p["recipe_sha256"]}: ' + ', '.join(gains))
            else:
                lines.append(f'proposal {p["proposal"]} refused: ' + '; '.join(p['reasons']))
        if st['frozen']:
            lines.append(f'frozen: recipe {st["frozen"]["recipe_index"]} {st["frozen"]["recipe_sha256"]}')
        return lines


class _ModelWithdrawn(Exception):
    """The API says the pinned model is not served (404): line 196's withdrawal."""


class _StreamIncomplete(Exception):
    """A stream without message_stop or its output count: the request's outcome is unknown."""
