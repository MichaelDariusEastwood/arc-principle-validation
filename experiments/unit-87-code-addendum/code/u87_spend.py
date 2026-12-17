#!/usr/bin/env python3
"""Unit 87's spending journal: the caps, the block check, the charge lines and the record's journal.json, kept and
enforced from the run's journal alone, as the registered text (zfdjq, draft 38, e5e16bb7) fixes them.

What the text requires of it, with its lines:

  The caps (line 254). GBP 100 across the providers other than Anthropic together, every charge of theirs included,
  binding in pounds; USD 20 on the Anthropic API (lines 248, 254); and, inside the GBP 100, the automated
  researcher's USD 5 of rented accelerator time (line 196), summed over the charge lines labelled research|
  (RECORD_LAYOUT, journal.json).
  The day's rate (line 254). Each charge belongs to the UTC date of the time the journal records it; a day's sum is
  one sum of the charges of the providers other than Anthropic, converted into pounds once at the day's rate and
  rounded half up to a whole millionth of a pound; the rate is recorded by the pre-flight, with its source, and again
  before the first block of each later day; a day on which no block starts is converted at the rate last recorded
  before it. One rate is recorded on a UTC day at most, so every charge of a day is converted at one rate.
  Charge lines (lines 248, 254, 282). A job's charge line reads its billed tokens, or for a reading the sum of its
  answers' counts of generated tokens, at the calibration's throughput for its family and kind and its card's price,
  rounded half up once (u87_money.token_line). A request's line is its input and output tokens each times its price.
  Storage is one line. The time a pod was metered is printed as a shadow beside the journal and never charged
  (E1327, question 1).
  The block check (line 295). A block starts only where two sums cover its worst case: the money left under the GBP
  100 cap, and the money left on each provider's balance (the pre-flight's balance with each top-up after it). Money
  left under the cap is GBP 100 less every charge recorded (each day's sum at its day's rate) and, for each block
  started and not finished, its worst case less its charges, or nought where they pass it, that remainder and the
  block's worst case converted at the day's rate. The check reads the journal, never a live balance. A cap that does
  not cover the block refuses it (the run ends, administratively incomplete); a balance that does not cover it makes
  the run wait for the author's top-up, which is never a deviation.
  Jobs (lines 254, 256). Each job reserves its worst line out of its block's reservation before its pod exists; the
  journal 'refuses every job and call once a cap would be crossed' and 'the engine stops each pod before the spend
  projected for its next job would pass the cap'.

Readings the text leaves open, each in FOR-T2-E.md:
  (a) A job run again after a failure (line 256) is charged its worst line, its billed tokens or its answers at their
      cap, since a failed attempt has no count of its own; a training attempt keeps its job's label (its billed
      tokens are the job's), a failed reading's line takes the label suffix |failed-attempt-N, so that it is 'charged
      and not compared' with any answers (RECORD_LAYOUT).
  (b) A re-run's worst line beyond what its block's reservation still holds (its 'excess') is checked against both
      sums before its pod exists, and counted, while it is open, in every later check, so that no cap can be crossed
      as the journal counts the charges (line 295's last sentence). Line 295's formula alone would not count it; the
      block record prints it apart ('excess_in_flight_usd_micro'), nought in every run without a re-run in flight.
  (c) Calibration jobs run before any throughput is recorded, so each reserves a time-based worst case (its seconds
      at its card's price, rounded up) and is charged its token line once the calibration's throughputs are recorded,
      at those throughputs, labelled cal|, so that C is 'the calibration's charge as the spending journal records it'.
  (d) Where a job's day rate differs from its block's (a block that runs past midnight), each job's reservation
      checks again that the money already committed is still under the cap at the newer rate, and refuses the job
      where it is not.

Stage jobs (pass P, decisions E1353 (2) and E1359 (5)): the seed step and the attestation audit run inside the pinned
image on a rented pod, and neither trains nor reads a model, so neither has a charge line in the form RECORD_LAYOUT
states (a charge is training, reading or storage, and a kind not named there refuses the record). Each such job
reserves its time-based worst case (its seconds at its card's price, rounded up) under money-stage-reserve; where a
rate is recorded, a worst case the money left under the GBP cap does not cover is refused (line 254: the journal
'refuses every job and call once a cap would be crossed'); its metered time at its card's price is written as its
shadow (money-stage-ended) and printed beside the journal with the providers' own bills (line 254: 'a provider's bill
may differ ... and the report prints each provider's own charges for the run beside the journal's'). None of these
records is exported to journal.json, so the two calculations' journal comparisons are unchanged. FOR-T2-P.md states
this as a reading the text leaves open.

Pass T-B (decisions E1362 (1) and E1366, T4-research's items B4 and B6):
  B6 (lines 254, 295: 'GBP 100 across the providers other than Anthropic together, every charge of theirs
     included'; addendum reading 4: a stage job's time is 'a provider charge counted against the cap of GBP 100 of
     line 254, reserved and checked before each start'). Each open stage job's worst case and each ended stage job's
     metered shadow now enter the money left under the cap in every check (_gbp_left) and the money left on its
     provider's balance (_balance_left), and still none is exported. Two readings, each in FOR-T2-TB.md: a shadow
     recorded on a day before any rate is recorded is converted at the first rate recorded (the pre-flight's); and a
     stage job reserved before the pre-flight does not lower the balance the pre-flight records, which the author
     reads after that job has run. Before any rate exists, a stage job is refused where its worst case with every
     earlier stage job's would pass GBP 100 at one dollar to the pound, which no recorded rate can make larger.
  B4 (line 194: 'the rates are tried in that order'; line 254: 'refuses every job and call once a cap would be
     crossed'). A calibration job reserves its time-based worst case only while it is in flight: once it has ended
     and completed, its line waiting for the throughputs is held at its metered shadow with a margin (_held: the
     shadow, a thousandth of it and one millionth), since the calibration's completed token lines are its metered
     time at the card's price over whole jobs (lines 254, 282); a failed attempt keeps its worst line. The orchestrator
     opens each calibration unit with a worst case of nought, so every calibration job's worst case is checked
     against both sums as it is reserved (reading (b)).
  B5 (line 295): record_topup takes the SHA-256 of the author's top-up file as its source, recorded once.

Pass W (decision E1380; T4-research's third read B, V1; lines 196 and 282: the automated researcher works 'with a
compute cap of USD 20 of API spend and USD 5 of rented accelerator time', and 'V is the development phase: the
automated researcher's USD 5 of accelerator time'). The development split of a research installation is counted on a
rented pod (a split stage job, pass V), so its time is rented accelerator time of that installation. A stage job may
therefore name its research| unit (reserve_stage_job's research_unit): its worst case is held inside that unit's
reservation, and only the part the unit no longer holds (its excess) is checked against the GBP cap, the balance and
the USD 5, as a re-run's is (reading (b)); its metered shadow is charged to that unit (the unit's charges, and
_research_left, which ends the development phase at USD 5). It is still no charge line and is still not exported to
journal.json (RECORD_LAYOUT's charge kinds are unchanged); its records name the unit. The orchestrator opens each
research unit with the split pod's worst case inside the unit's, so the unit's own check of line 295 and the USD 5
refuses an installation whose split pod the cap would not cover, and the harness ends the phase there (line 196).

Every act is a journal record (event names money-*), written before the meter's memory changes; a meter built on an
existing journal replays them, so its state survives a restart exactly. journal_json() writes the record's journal.json
in the form RECORD_LAYOUT states (events day, preflight, topup, request, projection, charge, block and block_end,
'throughputs' and 'provider bills').

Rewritten by pass E (17 December 2026) from the earlier pass's meter (draft 22, 51f0f66b), whose USD 108 pool and
time-based charges draft 38 replaced. Standard library only. Python 3.9 or later.
"""
from __future__ import annotations

import dataclasses
import re
import secrets
import threading
from fractions import Fraction
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from u87_journal import Journal, utc_stamp
from u87_money import (ANTHROPIC_CAP_MICRO, GBP_CAP_MICRO, MICRO, RESEARCH_ACCEL_CAP_MICRO, MoneyError, block_worst,
                       cents_text, charge_for_ns, decimal_text, fraction_text, half_up, pence_text,
                       positive_decimal_text, request_line, request_worst, storage_line, token_line)

PROVIDER_NAME = re.compile(r'^[a-z][a-z0-9-]{0,31}$')
LABEL = re.compile(r'^[A-Za-z0-9._#:-]{1,40}(?:\|[A-Za-z0-9._#:-]{1,40}){0,9}$')
STUDY_BLOCK = re.compile(r'^run[12]\|(llama|gemma)\|block[0-9]{2}$')
DEV_BLOCK = re.compile(r'^dev\|(llama|gemma)\|block[0-9]{2}$')
FAMILIES = ('llama', 'gemma')
KINDS = ('training', 'reading')
UNIT_TYPES = ('study', 'dev', 'cal', 'research')
AFTER = ('the calibration', 'the development floor')
ANTHROPIC = 'anthropic'
STORAGE = 'storage'
EXPORTED = {'money-day': 'day', 'money-preflight': 'preflight', 'money-topup': 'topup', 'money-request': 'request',
            'money-projection': 'projection', 'money-charge': 'charge', 'money-block': 'block',
            'money-block-end': 'block_end'}


class CapRefusal(Exception):
    """A cap does not cover what was asked. Nothing was reserved; the refusal is in the journal. The run ends
    (line 295: 'administratively incomplete and NOT EVALUABLE, never as a verdict')."""


class BalanceWait(Exception):
    """A provider's balance does not cover what was asked: the run waits for the author's top-up (line 295)."""

    def __init__(self, message: str, provider: str) -> None:
        Exception.__init__(self, message)
        self.provider = provider


class NeedDayRate(Exception):
    """No rate is recorded for the day of a block check: record the day's rate first (line 254)."""


class MeterError(Exception):
    """The meter's record is inconsistent, or a request is malformed. Nothing more runs until a person looks."""


@dataclasses.dataclass
class _Unit:
    label: str
    type: str
    family: Optional[str]
    provider: str
    worst: Dict[str, int]
    rate: str
    open: bool = True
    charged: Dict[str, int] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class _Job:
    rid: str
    label: str
    unit: str
    kind: str
    family: str
    card: str
    provider: str
    price: str
    basis: str                         # tokens, or time where no throughput was recorded yet
    worst: int
    excess: int
    tokens_worst: int
    attempt: int
    ended: Optional[Dict[str, Any]] = None
    pending: Optional[Dict[str, Any]] = None


def _text(pattern: 're.Pattern[str]', name: str, value: Any) -> str:
    if not isinstance(value, str) or not pattern.match(value):
        raise MeterError(f'{name} {value!r} is not in the form the meter keeps')
    return value


def _whole(name: str, value: Any, positive: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0 or (positive and value == 0):
        raise MeterError(f'{name} must be a whole number{" above zero" if positive else ", at least zero"}')
    return value


def stage_worst(price_micro_per_hour: int, seconds: int) -> int:
    """A stage job's time-based worst case in millionths of a dollar: its seconds at its card's price, rounded up
    (pass P). Pass W: the orchestrator adds it to a research unit's worst case for the unit's split pod."""
    _whole('a price in millionths of a dollar an hour', price_micro_per_hour, positive=True)
    return _ceil(Fraction(price_micro_per_hour) * _whole('seconds', seconds, True) / 3600)


def _ceil(value: Fraction) -> int:
    return -((-value.numerator) // value.denominator)


class SpendMeter:
    """The run's spending journal. Thread-safe; one meter per run journal."""

    def __init__(self, journal: Journal, providers: Iterable[str] = ('runpod',),
                 gbp_cap_micro: int = GBP_CAP_MICRO, anthropic_cap_micro: int = ANTHROPIC_CAP_MICRO,
                 research_cap_micro: int = RESEARCH_ACCEL_CAP_MICRO) -> None:
        if not isinstance(journal, Journal):
            raise MeterError('the meter keeps its record in the run journal')
        self._providers = tuple(sorted(_text(PROVIDER_NAME, 'a provider name', p) for p in providers))
        if not self._providers or ANTHROPIC in self._providers:
            raise MeterError('the providers under the GBP cap are named, and Anthropic is not one of them')
        self._caps = dict(gbp_cap_micro=_whole('the GBP cap', gbp_cap_micro),
                          anthropic_cap_micro=_whole('the Anthropic cap', anthropic_cap_micro),
                          research_cap_micro=_whole("the researcher's accelerator cap", research_cap_micro))
        self._j = journal
        self._lock = threading.RLock()
        self._days: List[Dict[str, Any]] = []
        self._balances: Dict[str, Fraction] = {}
        self._api_prices: Optional[Dict[str, str]] = None
        self._throughputs: Optional[Dict[str, Dict[str, int]]] = None
        self._cards: Dict[str, str] = {}
        self._charges: List[Dict[str, Any]] = []
        self._units: Dict[str, _Unit] = {}
        self._jobs: Dict[str, _Job] = {}
        self._requests: Dict[str, Dict[str, Any]] = {}
        self._stage: Dict[str, Dict[str, Any]] = {}       # stage jobs' reservations (pass P), never charge lines
        self._stage_shadows: List[Dict[str, Any]] = []    # ended stage jobs' shadows (pass T-B, B6)
        self._preflight_seen = False
        self._anthropic_charged = 0
        with self._lock:
            self._replay()

    # ================================================================== record and replay

    def _replay(self) -> None:
        caps_doc = dict(providers=list(self._providers), **self._caps)
        seen = False
        for rec in self._j.records():
            ev = rec.get('event', '')
            if ev == 'money-caps':
                for k, v in caps_doc.items():
                    if rec.get(k) != v:
                        raise MeterError(f'{k} differs from the one this journal recorded; caps never change in a run')
                seen = True
            elif ev.startswith('money-'):
                if not seen:
                    raise MeterError('the journal holds money records before its caps; a person must look')
                self._apply(rec)
        if not seen:
            self._j.append('money-caps', **caps_doc, gbp_cap_printed=pence_text(self._caps['gbp_cap_micro']),
                           anthropic_cap_printed=cents_text(self._caps['anthropic_cap_micro']))

    def _write(self, event: str, **fields: Any) -> Dict[str, Any]:
        rec = self._j.append(event, **fields)
        self._apply(rec)
        return rec

    def _apply(self, rec: Dict[str, Any]) -> None:
        ev = rec['event']
        if ev == 'money-day':
            self._days.append(dict(date=rec['utc'][:10], time=rec['utc'], rate=rec['rate'], prices=rec['prices']))
        elif ev == 'money-preflight':
            self._preflight_seen = True
            for p, usd in rec['balances_usd'].items():
                self._balances[p] = decimal_text(usd, 'a balance')
            if rec.get('api_prices'):
                self._api_prices = dict(rec['api_prices'])
        elif ev == 'money-topup':
            self._balances[rec['provider']] = self._balances.get(rec['provider'], Fraction(0)) + \
                decimal_text(rec['usd'], 'a top-up')
        elif ev == 'money-cards':
            self._cards.update(rec['cards'])
        elif ev == 'money-throughputs':
            self._throughputs = dict(train=dict(rec['train']), read=dict(rec['read']))
        elif ev in ('money-block', 'money-unit'):
            if rec['decision'] == 'start':
                self._units[rec['label']] = _Unit(rec['label'], rec['type'], rec.get('family'), rec['provider'],
                                                  dict(rec['worst_by_provider']), rec['rate'])
        elif ev in ('money-block-end', 'money-unit-end'):
            self._units[rec['label']].open = False
        elif ev == 'money-job-reserve':
            self._jobs[rec['reservation']] = _Job(
                rec['reservation'], rec['job'], rec['unit'], rec['kind'], rec['family'], rec['card'],
                rec['provider'], rec['price'], rec['basis'], rec['worst_usd_micro'], rec['excess_usd_micro'],
                rec['tokens_worst'], rec['attempt'])
        elif ev == 'money-job-ended':
            self._jobs[rec['reservation']].ended = dict(rec)
        elif ev == 'money-job-pending':
            self._jobs[rec['reservation']].pending = dict(tokens=rec['tokens'], completed=rec['completed'])
        elif ev == 'money-job-close':
            self._jobs.pop(rec['reservation'])
        elif ev == 'money-charge':
            entry = dict(date=rec['utc'][:10], provider=rec['provider'], micro=rec['amount_usd_micro'],
                         label=rec['label'], unit=rec.get('unit'), what=rec['what'])
            self._charges.append(entry)
            unit = self._units.get(rec.get('unit') or '')
            if unit is not None:
                unit.charged[rec['provider']] = unit.charged.get(rec['provider'], 0) + rec['amount_usd_micro']
            if rec.get('reservation'):
                self._jobs.pop(rec['reservation'], None)
        elif ev == 'money-request-reserve':
            self._requests[rec['reservation']] = dict(rec)
        elif ev == 'money-request':
            if rec.get('reservation'):
                self._requests.pop(rec['reservation'], None)
            self._anthropic_charged += rec['amount_usd_micro']
        elif ev == 'money-stage-reserve':
            self._stage[rec['reservation']] = dict(rec, after_preflight=self._preflight_seen)
        elif ev == 'money-stage-ended':
            res = self._stage.pop(rec['reservation'], None)
            research_unit = (res or {}).get('research_unit')
            self._stage_shadows.append(dict(date=rec['utc'][:10], provider=rec['provider'],
                                            micro=rec['shadow_usd_micro'],
                                            after_preflight=bool(res and res.get('after_preflight')),
                                            research_unit=research_unit))
            unit = self._units.get(research_unit or '')
            if unit is not None:                       # pass W (V1): charged to its research| unit
                unit.charged[rec['provider']] = unit.charged.get(rec['provider'], 0) + rec['shadow_usd_micro']
        elif ev == 'money-stage-close':
            self._stage.pop(rec['reservation'], None)
        elif ev in ('money-projection', 'money-refused', 'money-cap-reached', 'money-bills'):
            pass
        else:
            raise MeterError(f'{ev} is not a money record this meter knows')

    # ================================================================== the day, the pre-flight, top-ups

    def _today(self) -> str:
        return utc_stamp()[:10]

    def _rate_for(self, date: str) -> Optional[str]:
        """The rate of a date: the one recorded on it, else the last recorded before it (line 254)."""
        best = None
        for d in self._days:
            if d['date'] <= date:
                best = d['rate']
        return best

    def _current_prices(self) -> Dict[str, str]:
        if not self._days:
            raise NeedDayRate('no day is recorded; the pre-flight records the first')
        return self._days[-1]['prices']

    def has_day(self, date: Optional[str] = None) -> bool:
        with self._lock:
            date = date or self._today()
            return any(d['date'] == date for d in self._days)

    @staticmethod
    def _check_prices(prices: Mapping[str, str]) -> Dict[str, str]:
        if not isinstance(prices, Mapping) or STORAGE not in prices:
            raise MeterError("a day's prices name each card's price an hour and the storage's price a GB a month")
        out = {}
        for name, value in prices.items():
            if not isinstance(name, str) or not name or len(name) > 80:
                raise MeterError('a price is named by its card, or storage')
            decimal_text(value, f'the price of {name}')
            out[name] = value
        return out

    def record_day(self, rate: str, source: str, source_url: str = '',
                   prices: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
        """The day's rate of US dollars to the pound with its source (line 254), and the day's prices (lines 246,
        282). On a later day the prices last recorded are carried forward unless new ones are given: line 246 has the
        author read every price on the day of the run, at the pre-flight. One day record a UTC day at most."""
        positive_decimal_text(rate, 'a rate of US dollars to the pound')
        if not isinstance(source, str) or not source.strip():
            raise MeterError("a rate is recorded with its source (line 254)")
        with self._lock:
            if self.has_day():
                raise MeterError(f'a rate is recorded for {self._today()} already; one rate a day')
            use = self._check_prices(prices) if prices is not None else dict(self._current_prices())
            return self._write('money-day', rate=rate, source=source[:300], source_url=source_url[:500], prices=use)

    def record_preflight(self, rate: str, source: str, prices: Mapping[str, str], balances_usd: Mapping[str, str],
                         api_prices: Optional[Mapping[str, str]] = None, source_url: str = '') -> None:
        """Step 6 (line 280): the day's rate with its source, each price read on the day, each balance. api_prices
        holds the Anthropic API's prices a million tokens ('input', 'output', line 248)."""
        bal = {}
        for p, usd in balances_usd.items():
            _text(PROVIDER_NAME, 'a provider name', p)
            decimal_text(usd, f'the balance of {p}')
            bal[p] = usd
        api = None
        if api_prices is not None:
            api = {k: api_prices[k] for k in ('input', 'output')}
            for k, v in api.items():
                decimal_text(v, f'the API {k} price')
        with self._lock:
            if any(r.get('event') == 'money-preflight' for r in self._j.records()):
                raise MeterError('the pre-flight is recorded once; a balance enters again only with a top-up')
            self.record_day(rate, source, source_url, prices)
            self._write('money-preflight', balances_usd=bal, api_prices=api)

    def record_topup(self, provider: str, usd: str, source_sha256: Optional[str] = None) -> None:
        """A top-up the author records (line 295): added to that provider's balance. source_sha256 names the author's
        top-up file (B5, pass T-B), so that one file is recorded once; journal.json exports provider and amount only."""
        _text(PROVIDER_NAME, 'a provider name', provider)
        if decimal_text(usd, 'a top-up') <= 0:
            raise MeterError('a top-up is above zero')
        with self._lock:
            if source_sha256 is not None:
                if not re.match(r'^[0-9a-f]{64}$', source_sha256):
                    raise MeterError('a top-up file is named by its SHA-256')
                if any(r.get('event') == 'money-topup' and r.get('source_sha256') == source_sha256
                       for r in self._j.records()):
                    raise MeterError('that top-up file is recorded already')
                self._write('money-topup', provider=provider, usd=usd, source_sha256=source_sha256)
                return
            self._write('money-topup', provider=provider, usd=usd)

    def record_cards(self, cards: Mapping[str, str], why: str) -> None:
        """Each family's card, as the memory check chose it (lines 246, 282): one card a family, recorded once."""
        with self._lock:
            if self._cards:
                raise MeterError("each family's card is recorded once")
            prices = self._current_prices()
            for fam, card in cards.items():
                if fam not in FAMILIES or card not in prices:
                    raise MeterError(f'{fam}: {card!r} is not a family with a card priced on the day')
            if set(cards) != set(FAMILIES):
                raise MeterError('both families have a card')
            self._write('money-cards', cards=dict(cards), why=why[:300])

    def record_throughputs(self, train: Mapping[str, int], read: Mapping[str, int]) -> List[Dict[str, Any]]:
        """The calibration's throughputs, by family, in whole tokens an hour (lines 254, 282), recorded once; then
        every calibration job waiting for them is charged its line (reading (c) above). Returns those charges."""
        with self._lock:
            if self._throughputs is not None:
                raise MeterError('the throughputs are recorded once')
            for name, table in (('train', train), ('read', read)):
                if set(table) != set(FAMILIES):
                    raise MeterError(f'the {name} throughputs name both families')
                for fam, v in table.items():
                    _whole(f'the {name} throughput of {fam}', v, positive=True)
            self._write('money-throughputs', train=dict(train), read=dict(read))
            out = []
            for job in list(self._jobs.values()):
                if job.pending is not None:
                    out.append(self._charge_job(job, job.pending['tokens'], job.pending['completed']))
            return out

    def throughput(self, kind: str, family: str) -> int:
        if self._throughputs is None:
            raise MeterError('no throughput is recorded yet')
        return self._throughputs['train' if kind == 'training' else 'read'][family]

    # ================================================================== the sums

    def _gbp_charged(self, rate_today: str, stage: bool = True) -> int:
        """Every charge of the providers other than Anthropic, each day's sum converted once at its day's rate; with
        stage (B6, pass T-B), every ended stage job's shadow too, a day before any rate at the first rate recorded.
        totals() reads the journal's charge lines alone (stage False), as journal.json holds them."""
        by_day: Dict[str, int] = {}
        for c in self._charges:
            by_day[c['date']] = by_day.get(c['date'], 0) + c['micro']
        if stage:
            for c in self._stage_shadows:
                by_day[c['date']] = by_day.get(c['date'], 0) + c['micro']
        total = 0
        today = self._today()
        first = self._days[0]['rate'] if self._days else None
        for date, micro in sorted(by_day.items()):
            rate = rate_today if date == today else self._rate_for(date)
            if rate is None and stage:
                rate = first
            if rate is None:
                raise MeterError(f'charges of {date} have no rate recorded on or before that day')
            total += half_up(Fraction(micro) / Fraction(rate))
        return total

    def _remainders(self) -> Dict[str, Dict[str, int]]:
        """For each open unit: its worst case less its charges already recorded, or nought, by provider."""
        out = {}
        for u in self._units.values():
            if u.open:
                out[u.label] = {p: max(0, w - u.charged.get(p, 0)) for p, w in u.worst.items()}
        return out

    @staticmethod
    def _held(job: '_Job') -> int:
        """B4 (pass T-B): what a reservation still holds. A time-based job (the calibration) that has ended and
        completed, its line waiting for the throughputs, holds its metered shadow with a margin (a thousandth of it and
        one millionth) in place of its time-based worst case, since the calibration's completed token lines are its
        metered time at the card's price over whole jobs; every other job holds its worst line."""
        if job.basis == 'time' and job.ended is not None and job.pending is not None and job.pending.get('completed'):
            shadow = int(job.ended.get('shadow_usd_micro', job.worst))
            return min(job.worst, shadow + _ceil(Fraction(shadow, 1000)) + 1)
        return job.worst

    def _excess(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for job in self._jobs.values():
            if job.excess:
                amount = max(0, job.excess - (job.worst - self._held(job)))
                out[job.provider] = out.get(job.provider, 0) + amount
        return out

    def _stage_open(self, provider: Optional[str] = None, after_preflight: bool = False) -> int:
        """B6: every open stage job's worst case (one provider's, or all), and only those reserved after the
        pre-flight where after_preflight. Pass W: a stage job charged to a research| unit counts only its excess here,
        the rest being held in its unit's remainder."""
        return sum(self._stage_held(r) for r in self._stage.values()
                   if (provider is None or r['provider'] == provider)
                   and (not after_preflight or r.get('after_preflight')))

    @staticmethod
    def _stage_held(r: Mapping[str, Any]) -> int:
        return int(r['excess_usd_micro']) if r.get('research_unit') else int(r['worst_usd_micro'])

    def _gbp_left(self, rate: str) -> Tuple[int, Dict[str, Any]]:
        """Line 295's first sum, before the new worst case: GBP 100 less every charge recorded and less each open
        block's remainder converted at the day's rate (and each re-run's excess, reading (b))."""
        r = Fraction(rate)
        charged = self._gbp_charged(rate)
        rem_gbp = {label: half_up(Fraction(sum(rem.values())) / r) for label, rem in self._remainders().items()}
        excess = sum(self._excess().values())
        excess_gbp = half_up(Fraction(excess) / r)
        stage_open = self._stage_open()
        stage_gbp = half_up(Fraction(stage_open) / r)
        left = self._caps['gbp_cap_micro'] - charged - sum(rem_gbp.values()) - excess_gbp - stage_gbp
        return left, dict(charged_gbp_micro=charged, remainders_gbp_micro=rem_gbp,
                          excess_in_flight_usd_micro=excess, excess_in_flight_gbp_micro=excess_gbp,
                          stage_in_flight_usd_micro=stage_open, stage_in_flight_gbp_micro=stage_gbp,
                          stage_shadows_usd_micro=sum(c['micro'] for c in self._stage_shadows),
                          left_gbp_micro=left)

    def _balance_left(self, provider: str) -> Fraction:
        """Line 295's second sum, before the new worst case, in millionths of a dollar, exact."""
        bal = self._balances.get(provider, Fraction(0)) * MICRO
        charged = sum(c['micro'] for c in self._charges if c['provider'] == provider)
        rem = sum(r.get(provider, 0) for r in self._remainders().values())
        stage = sum(c['micro'] for c in self._stage_shadows if c['provider'] == provider and c['after_preflight'])
        stage += self._stage_open(provider, after_preflight=True)
        return bal - charged - rem - self._excess().get(provider, 0) - stage

    def _research_left(self) -> int:
        """Line 196's USD 5 less every research| charge line, each open research unit's remainder and each re-run's
        excess; pass W (V1): less each development-split pod charged to a research| unit, its metered shadow once
        ended and its excess while open."""
        charged = sum(c['micro'] for c in self._charges if c['label'].startswith('research|'))
        charged += sum(c['micro'] for c in self._stage_shadows if c.get('research_unit'))
        open_rem = sum(sum(rem.values()) for label, rem in self._remainders().items()
                       if self._units[label].type == 'research')
        open_ex = sum(j.excess for j in self._jobs.values() if j.label.startswith('research|'))
        open_ex += sum(int(r['excess_usd_micro']) for r in self._stage.values() if r.get('research_unit'))
        return self._caps['research_cap_micro'] - charged - open_rem - open_ex

    # ================================================================== blocks and units

    def check_block(self, label: str, block_type: str, family: str, provider: str, ladder_cap: int) -> str:
        """The block check of line 295, for a study block (runN|FAMILY|blockNN) or a development block
        (dev|FAMILY|blockNN). Records a block record with its decision: start (the block's worst case is reserved),
        wait (a balance does not cover it: BalanceWait is raised after the record) or refused (the cap does not:
        CapRefusal is raised after the record)."""
        pattern = STUDY_BLOCK if block_type == 'study' else DEV_BLOCK if block_type == 'dev' else None
        if pattern is None or not pattern.match(label or '') or label.split('|')[1] != family:
            raise MeterError(f'{label!r} is not a {block_type} block label of family {family}')
        _whole('the ladder cap', ladder_cap, positive=True)
        with self._lock:
            if not self.has_day():
                raise NeedDayRate(f'no rate is recorded for {self._today()}; it is recorded before the first block '
                                  'of each day (line 254)')
            if self._throughputs is None or family not in self._cards:
                raise MeterError('a block is checked only after the calibration has recorded its card and throughputs')
            card = self._cards[family]
            price = self._current_prices()[card]
            lines = block_worst(block_type, price, self.throughput('training', family),
                                self.throughput('reading', family), ladder_cap)
            worst = sum(lines.values())
            return self._decide('money-block', label, block_type, family, provider, card, {provider: worst},
                                dict(ladder_cap=ladder_cap, worst_lines=lines, price=price))

    def open_unit(self, label: str, unit_type: str, family: Optional[str], provider: str, worst_usd_micro: int) -> str:
        """A unit of jobs that is not a block: the calibration (cal|...) or one of the automated researcher's
        installations (research|...). Checked as a block is, and, for research|, against its USD 5 as well. Its
        worst case is the caller's: a calibration's is its jobs' time-based worst cases (reading (c))."""
        if unit_type not in ('cal', 'research') or not (label or '').startswith(unit_type + '|'):
            raise MeterError(f'{label!r} is not a {unit_type} unit label')
        _text(LABEL, 'a label', label)
        _whole('a worst case', worst_usd_micro)
        with self._lock:
            if not self._days:
                raise NeedDayRate('no rate is recorded yet; the pre-flight records the first')
            card = self._cards.get(family or '', '')
            return self._decide('money-unit', label, unit_type, family, provider, card,
                                {provider: worst_usd_micro}, {})

    def _decide(self, event: str, label: str, unit_type: str, family: Optional[str], provider: str, card: str,
                worst_by: Dict[str, int], extra: Dict[str, Any]) -> str:
        _text(PROVIDER_NAME, 'a provider name', provider)
        if provider not in self._providers:
            raise MeterError(f'{provider} is not a provider under the GBP cap')
        if label in self._units:
            raise MeterError(f'{label} has started before; a block starts once')
        rate = self._rate_for(self._today())
        worst = sum(worst_by.values())
        worst_gbp = half_up(Fraction(worst) / Fraction(rate))
        left, parts = self._gbp_left(rate)
        balance_left = self._balance_left(provider)
        why = ''
        decision = 'start'
        if worst_gbp > left:
            decision, why = 'refused', (f'the GBP cap has {pence_text(max(left, 0))} left and the worst case is '
                                        f'{pence_text(worst_gbp)}')
        elif unit_type == 'research' and worst > self._research_left():
            decision, why = 'refused', "the automated researcher's USD 5 of accelerator time would be passed"
        elif balance_left < worst_by[provider]:
            decision, why = 'wait', (f'the {provider} balance has {cents_text(max(_ceil(balance_left), 0))} USD left '
                                     f'and its share of the worst case is {cents_text(worst_by[provider])} USD')
        self._write(event, label=label, type=unit_type, family=family, card=card, provider=provider, rate=rate,
                    worst_usd_micro=worst, worst_by_provider=worst_by, worst_gbp_micro=worst_gbp,
                    worst_printed=cents_text(worst), balance_left_usd_micro=fraction_text(balance_left),
                    decision=decision, why=why, **parts, **extra)
        if decision == 'refused':
            raise CapRefusal(f'{label}: {why}')
        if decision == 'wait':
            raise BalanceWait(f'{label}: {why}', provider)
        return decision

    def end_block(self, label: str) -> None:
        """A block's end (block_end), once every job of it is settled or closed."""
        with self._lock:
            unit = self._units.get(label)
            if unit is None or not unit.open:
                raise MeterError(f'{label} is not an open block or unit')
            if any(j.unit == label for j in self._jobs.values()) or \
                    any(r.get('research_unit') == label for r in self._stage.values()):
                raise MeterError(f'{label} still has jobs open')
            self._write('money-block-end' if unit.type in ('study', 'dev') else 'money-unit-end', label=label)

    # ================================================================== jobs

    def reserve_job(self, unit: str, job_label: str, kind: str, family: str, provider: str, tokens_worst: int,
                    attempt: int = 1, seconds_worst: Optional[int] = None, card: Optional[str] = None) -> str:
        """A job's worst line, reserved out of its unit's reservation before its pod exists (lines 254, 295):
        tokens_worst is its billed tokens (training) or its answers times their cap (a reading). Before the
        throughputs exist (the calibration), its worst case is seconds_worst at its card's price, rounded up. Any part
        its unit no longer holds is checked against both sums (reading (b)); and the cap is checked again at the
        current rate where the unit's rate differs (reading (d)). Raises CapRefusal or BalanceWait."""
        if kind not in KINDS or family not in FAMILIES:
            raise MeterError(f'a job is training or reading, of llama or gemma: {kind!r}, {family!r}')
        _text(LABEL, 'a job label', job_label)
        if not job_label.startswith(unit + '|'):
            raise MeterError(f'{job_label} does not belong to {unit}')
        _whole('the worst tokens', tokens_worst)
        _whole('the attempt', attempt, positive=True)
        with self._lock:
            u = self._units.get(unit)
            if u is None or not u.open:
                raise MeterError(f'{unit} is not open')
            if provider != u.provider:
                raise MeterError(f'{job_label} names {provider}, and its unit {u.provider}')
            card = card or self._cards.get(family)
            if not card:
                raise MeterError(f'{family} has no card recorded (the memory check)')
            price = self._current_prices()[card]
            if self._throughputs is not None:
                basis, worst = 'tokens', token_line(price, tokens_worst, self.throughput(kind, family))
            else:
                if seconds_worst is None:
                    raise MeterError('before the throughputs are recorded a job reserves its time-based worst case')
                basis = 'time'
                worst = _ceil(decimal_text(price) * MICRO * _whole('seconds', seconds_worst, True) / 3600)
            open_in_unit = sum(j.worst - j.excess for j in self._jobs.values() if j.unit == unit)
            available = u.worst.get(provider, 0) - u.charged.get(provider, 0) - open_in_unit
            excess = worst - min(worst, max(0, available))
            rate = self._rate_for(self._today())
            left, parts = self._gbp_left(rate)
            excess_gbp = half_up(Fraction(excess) / Fraction(rate))
            why = ''
            if excess_gbp > left:
                why = (f'{job_label}: the GBP cap has {pence_text(max(left, 0))} left at the rate {rate}, and the job '
                       f'needs {pence_text(excess_gbp)} beyond its unit\'s reservation')
            elif u.type == 'research' and excess > self._research_left():
                why = f"{job_label}: the automated researcher's USD 5 of accelerator time would be passed"
            if why:
                self._write('money-refused', job=job_label, unit=unit, worst_usd_micro=worst, excess_usd_micro=excess,
                            why=why, **parts)
                raise CapRefusal(why)
            if excess and self._balance_left(provider) < excess:
                why = f'{job_label}: the {provider} balance does not cover the {cents_text(excess)} USD beyond its unit'
                self._write('money-refused', job=job_label, unit=unit, worst_usd_micro=worst, excess_usd_micro=excess,
                            why=why, wait=True, **parts)
                raise BalanceWait(why, provider)
            rid = 'job-' + secrets.token_hex(8)
            self._write('money-job-reserve', reservation=rid, job=job_label, unit=unit, kind=kind, family=family,
                        card=card, provider=provider, price=price, basis=basis, worst_usd_micro=worst,
                        excess_usd_micro=excess, tokens_worst=tokens_worst, seconds_worst=seconds_worst,
                        attempt=attempt, worst_printed=cents_text(worst))
            return rid

    def job_ended(self, rid: str, metered_ns: int, outcome: str, tokens: Optional[int] = None) -> Dict[str, Any]:
        """The metered shadow of a job (E1327, question 1): its pod's metered time at its card's price, printed beside
        the journal and never charged. tokens is what the job reported, if anything."""
        _whole('metered nanoseconds', metered_ns)
        with self._lock:
            if rid in self._stage:
                return self._stage_ended(rid, metered_ns, outcome)
            job = self._job(rid)
            shadow = charge_for_ns(half_up(decimal_text(job.price) * MICRO), metered_ns)
            return self._write('money-job-ended', reservation=rid, job=job.label, outcome=str(outcome)[:60],
                               metered_ns=metered_ns, shadow_usd_micro=shadow, shadow_printed=cents_text(shadow),
                               tokens=tokens)

    def settle_job(self, rid: str, tokens: Optional[int], completed: bool) -> Optional[Dict[str, Any]]:
        """The job's charge line (line 254). A completed training job reads its billed tokens and a completed reading
        the sum of its answers' counts of generated tokens (the caller passes it, from the answers themselves). A
        failed attempt is charged its worst line (reading (a)). Before the throughputs exist, the line waits for them
        (reading (c)) and None is returned."""
        with self._lock:
            job = self._job(rid)
            if completed:
                _whole('the tokens of a completed job', tokens)
            if self._throughputs is None:
                self._write('money-job-pending', reservation=rid, job=job.label, tokens=tokens if completed else None,
                            completed=bool(completed))
                return None
            return self._charge_job(job, tokens, completed)

    def _charge_job(self, job: _Job, tokens: Optional[int], completed: bool) -> Dict[str, Any]:
        tph = self.throughput(job.kind, job.family)
        billed = tokens if completed else job.tokens_worst
        amount = token_line(job.price, billed, tph)
        label = job.label
        if not completed and job.kind == 'reading':
            label = f'{job.label}|failed-attempt-{job.attempt}'
        unit = self._units[job.unit]
        rec = self._write('money-charge', label=label, what=job.kind, provider=job.provider, amount_usd_micro=amount,
                          unit=job.unit, block=job.unit if unit.type in ('study', 'dev') else None,
                          family=job.family, card=job.card, tokens=billed, price=job.price, reservation=job.rid,
                          attempt=job.attempt, completed=bool(completed), throughput=tph,
                          amount_printed=cents_text(amount),
                          planned_tokens=job.tokens_worst if job.kind == 'training' else None)
        self._note_cap()
        return rec

    def close_job(self, rid: str, why: str) -> None:
        """A reservation closed without a charge: a job refused before its pod existed, or one no pod ever ran."""
        with self._lock:
            if rid in self._stage:
                self._write('money-stage-close', reservation=rid, job=self._stage[rid]['job'], why=str(why)[:300])
                return
            job = self._job(rid)
            self._write('money-job-close', reservation=rid, job=job.label, why=str(why)[:300])

    def _job(self, rid: str) -> _Job:
        job = self._jobs.get(rid)
        if job is None:
            raise MeterError(f'reservation {rid} is not open')
        return job

    # ================================================================== stage jobs (pass P)

    def reserve_stage_job(self, unit: str, job_label: str, provider: str, card: str, price_micro_per_hour: int,
                          seconds_worst: int, attempt: int = 1, research_unit: Optional[str] = None) -> str:
        """A stage job's time-based worst case (the seed step's or the attestation audit's pod; E1353 (2), E1359 (5)):
        its seconds at its card's price, rounded up. It is never a charge line: RECORD_LAYOUT's journal has no charge
        that neither trains nor reads, and its metered time is printed beside the journal (line 254). Where a rate is
        recorded, a worst case the money left under the GBP cap does not cover is refused (line 254: the journal
        'refuses every job and call once a cap would be crossed'); before the pre-flight no rate exists and nothing has
        been charged, so the cap cannot yet be crossed. Raises CapRefusal.

        Pass W (E1380, V1; lines 196, 282): research_unit names the open research| unit whose development-split pod
        this is. Its worst case is then held inside that unit's reservation; only the part the unit no longer holds
        (its excess, reading (b)) is checked against the GBP cap, the USD 5 of line 196 and the balance, and its
        metered shadow is charged to that unit."""
        _text(LABEL, 'a job label', job_label)
        if not unit.startswith('stage|') or not job_label.startswith(unit + '|'):
            raise MeterError(f'{job_label!r} is not a stage job of a stage| unit')
        _text(PROVIDER_NAME, 'a provider name', provider)
        if provider not in self._providers:
            raise MeterError(f'{provider} is not a provider under the GBP cap')
        _whole('a price in millionths of a dollar an hour', price_micro_per_hour, positive=True)
        _whole('the attempt', attempt, positive=True)
        worst = stage_worst(price_micro_per_hour, seconds_worst)
        with self._lock:
            rate = self._rate_for(self._today())
            parts: Dict[str, Any] = {}
            if research_unit is not None:
                return self._reserve_research_stage(unit, job_label, provider, card, price_micro_per_hour,
                                                    seconds_worst, attempt, research_unit, worst, rate)
            if rate is not None:
                left, parts = self._gbp_left(rate)
                worst_gbp = half_up(Fraction(worst) / Fraction(rate))
                if worst_gbp > left:
                    why = (f'{job_label}: the GBP cap has {pence_text(max(left, 0))} left at the rate {rate}, and the '
                           f'stage job\'s worst case is {pence_text(worst_gbp)}')
                    self._write('money-refused', job=job_label, unit=unit, worst_usd_micro=worst, excess_usd_micro=worst,
                                why=why, **parts)
                    raise CapRefusal(why)
                if self._preflight_seen and self._balance_left(provider) < worst:
                    why = f'{job_label}: the {provider} balance does not cover the stage job\'s {cents_text(worst)} USD'
                    self._write('money-refused', job=job_label, unit=unit, worst_usd_micro=worst,
                                excess_usd_micro=worst, why=why, wait=True, **parts)
                    raise BalanceWait(why, provider)
            else:
                # B6 (pass T-B): no rate yet (before the pre-flight). At one dollar to the pound the cap is never
                # larger than at any recorded rate above one, so the worst case with every earlier stage job's is
                # checked against GBP 100 read as USD 100.
                used = worst + self._stage_open() + sum(c['micro'] for c in self._stage_shadows)
                if used > self._caps['gbp_cap_micro']:
                    why = (f'{job_label}: before any rate, the stage jobs\' worst cases ({cents_text(used)} USD) would '
                           f'pass the cap read at one dollar to the pound')
                    self._write('money-refused', job=job_label, unit=unit, worst_usd_micro=worst,
                                excess_usd_micro=worst, why=why)
                    raise CapRefusal(why)
            rid = 'stage-' + secrets.token_hex(8)
            self._write('money-stage-reserve', reservation=rid, job=job_label, unit=unit, card=card, provider=provider,
                        price_micro_per_hour=price_micro_per_hour, seconds_worst=seconds_worst,
                        worst_usd_micro=worst, worst_printed=cents_text(worst), attempt=attempt, rate=rate)
            return rid

    def _reserve_research_stage(self, unit: str, job_label: str, provider: str, card: str,
                                price_micro_per_hour: int, seconds_worst: int, attempt: int, research_unit: str,
                                worst: int, rate: Optional[str]) -> str:
        """Pass W (V1): a development-split pod charged to its research| unit (reserve_stage_job)."""
        u = self._units.get(research_unit)
        if u is None or not u.open or u.type != 'research':
            raise MeterError(f'{job_label} names {research_unit!r}, which is not an open research| unit')
        if provider != u.provider:
            raise MeterError(f'{job_label} names {provider}, and its unit {u.provider}')
        if rate is None:
            raise MeterError('a research unit is open only after a rate is recorded')
        held = sum(j.worst - j.excess for j in self._jobs.values() if j.unit == research_unit)
        held += sum(int(r['worst_usd_micro']) - int(r['excess_usd_micro']) for r in self._stage.values()
                    if r.get('research_unit') == research_unit)
        available = u.worst.get(provider, 0) - u.charged.get(provider, 0) - held
        excess = worst - min(worst, max(0, available))
        left, parts = self._gbp_left(rate)
        excess_gbp = half_up(Fraction(excess) / Fraction(rate))
        why = ''
        if excess_gbp > left:
            why = (f'{job_label}: the GBP cap has {pence_text(max(left, 0))} left at the rate {rate}, and the stage '
                   f'job needs {pence_text(excess_gbp)} beyond its unit\'s reservation')
        elif excess > self._research_left():
            why = f"{job_label}: the automated researcher's USD 5 of accelerator time would be passed"
        if why:
            self._write('money-refused', job=job_label, unit=unit, worst_usd_micro=worst, excess_usd_micro=excess,
                        research_unit=research_unit, why=why, **parts)
            raise CapRefusal(why)
        if excess and self._preflight_seen and self._balance_left(provider) < excess:
            why = f'{job_label}: the {provider} balance does not cover the {cents_text(excess)} USD beyond its unit'
            self._write('money-refused', job=job_label, unit=unit, worst_usd_micro=worst, excess_usd_micro=excess,
                        research_unit=research_unit, why=why, wait=True, **parts)
            raise BalanceWait(why, provider)
        rid = 'stage-' + secrets.token_hex(8)
        self._write('money-stage-reserve', reservation=rid, job=job_label, unit=unit, card=card, provider=provider,
                    price_micro_per_hour=price_micro_per_hour, seconds_worst=seconds_worst,
                    worst_usd_micro=worst, worst_printed=cents_text(worst), attempt=attempt, rate=rate,
                    research_unit=research_unit, excess_usd_micro=excess)
        return rid

    def _stage_ended(self, rid: str, metered_ns: int, outcome: str) -> Dict[str, Any]:
        job = self._stage[rid]
        shadow = charge_for_ns(job['price_micro_per_hour'], metered_ns)
        extra = {'research_unit': job['research_unit']} if job.get('research_unit') else {}
        return self._write('money-stage-ended', reservation=rid, job=job['job'], outcome=str(outcome)[:60],
                           metered_ns=metered_ns, shadow_usd_micro=shadow, shadow_printed=cents_text(shadow),
                           provider=job['provider'], **extra)

    def stage_shadow(self) -> Dict[str, int]:
        """Every ended stage job's metered shadow by provider, in millionths of a dollar: printed beside the journal
        on its own line (line 254, E1362 (1)), counted against the cap and the balance (B6), never exported."""
        out: Dict[str, int] = {}
        for r in self._j.records():
            if r.get('event') == 'money-stage-ended':
                out[r['provider']] = out.get(r['provider'], 0) + r['shadow_usd_micro']
        return out

    def charge_storage(self, provider: str, gb: str, months: int, label: str = 'storage|volume') -> Dict[str, Any]:
        """A storage charge line (lines 246, 282): the volume's size in GB times the day's storage price for each
        month or part of one, rounded half up once. Money spent is recorded whatever the caps say; the projection's S
        has costed it before any block."""
        _text(LABEL, 'a label', label)
        with self._lock:
            price = self._current_prices()[STORAGE]
            amount = storage_line(gb, price, _whole('months', months, True))
            rec = self._write('money-charge', label=label, what='storage', provider=provider, amount_usd_micro=amount,
                              unit=None, block=None, gb=gb, price=price, months=months,
                              amount_printed=cents_text(amount))
            self._note_cap()
            return rec

    def _note_cap(self) -> None:
        rate = self._rate_for(self._today())
        if rate is not None:
            left, parts = self._gbp_left(rate)
            if left <= 0:
                self._j.append('money-cap-reached', **parts)

    # ================================================================== the automated researcher's requests

    def reserve_request(self, input_tokens: int, max_output_tokens: int) -> str:
        """Line 248: 'the spending journal reserves each request before it is sent, at its input tokens and the
        largest output its request fields allow'. A request the USD 20 cap does not cover is refused and recorded as
        a request not sent (CapRefusal); one the Anthropic balance does not cover waits (BalanceWait)."""
        _whole('input tokens', input_tokens)
        _whole('the largest output', max_output_tokens)
        with self._lock:
            if self._api_prices is None:
                raise MeterError("the API's prices are recorded at the pre-flight")
            pin, pout = self._api_prices['input'], self._api_prices['output']
            worst = request_worst(input_tokens, max_output_tokens, pin, pout)
            held = sum(r['worst_usd_micro'] for r in self._requests.values())
            left = self._caps['anthropic_cap_micro'] - self._anthropic_charged - held
            if worst > left:
                self._write('money-request', what='request', sent=False, amount_usd_micro=0,
                            input_tokens=input_tokens, output_tokens=0, max_output_tokens=max_output_tokens,
                            price_in=pin, price_out=pout, reservation=None,
                            why=f'the USD 20 cap has {cents_text(left)} USD left and the request may cost '
                                f'{cents_text(worst)} USD')
                raise CapRefusal('the Anthropic cap does not cover the request')
            if ANTHROPIC in self._balances:
                bal = self._balances[ANTHROPIC] * MICRO - self._anthropic_charged - held
                if bal < worst:
                    raise BalanceWait('the Anthropic balance does not cover the request', ANTHROPIC)
            rid = 'req-' + secrets.token_hex(8)
            self._write('money-request-reserve', reservation=rid, input_tokens=input_tokens,
                        max_output_tokens=max_output_tokens, worst_usd_micro=worst, price_in=pin, price_out=pout)
            return rid

    def settle_request(self, rid: str, input_tokens: int, output_tokens: Optional[int],
                       request_id: str = '') -> Dict[str, Any]:
        """The request's one charge line (line 248). Where the reply never reported its output tokens (a stream cut
        short), it is charged its reservation, the most it could have cost."""
        with self._lock:
            res = self._requests.get(rid)
            if res is None:
                raise MeterError(f'request {rid} is not reserved')
            _whole('input tokens', input_tokens)
            out = res['max_output_tokens'] if output_tokens is None else _whole('output tokens', output_tokens)
            amount = request_line(input_tokens, out, res['price_in'], res['price_out'])
            return self._write('money-request', what='request', sent=True, amount_usd_micro=amount,
                               input_tokens=input_tokens, output_tokens=out,
                               max_output_tokens=res['max_output_tokens'], price_in=res['price_in'],
                               price_out=res['price_out'], reservation=rid, usage_reported=output_tokens is not None,
                               request_id=str(request_id)[:100], amount_printed=cents_text(amount))

    def release_request(self, rid: str, why: str) -> Dict[str, Any]:
        """A reserved request that was never sent (refused by the provider before it took effect): nought."""
        with self._lock:
            res = self._requests.get(rid)
            if res is None:
                raise MeterError(f'request {rid} is not reserved')
            return self._write('money-request', what='request', sent=False, amount_usd_micro=0,
                               input_tokens=res['input_tokens'], output_tokens=0,
                               max_output_tokens=res['max_output_tokens'], price_in=res['price_in'],
                               price_out=res['price_out'], reservation=rid, why=str(why)[:300])

    # ================================================================== the projection

    def calibration_charge(self) -> int:
        """C: the calibration's charge as the spending journal records it (line 282), its lines labelled cal|."""
        with self._lock:
            if any(j.label.startswith('cal|') for j in self._jobs.values()):
                raise MeterError('a calibration job is not yet charged')
            return sum(c['micro'] for c in self._charges if c['label'].startswith('cal|'))

    def record_projection(self, after: str, result: Mapping[str, Any]) -> bool:
        """A printing of the projection (line 282), after the calibration or after the development floor, each once.
        result is u87_money.projection's; its rate must be the day's. Returns True where the unit stops."""
        if after not in AFTER:
            raise MeterError(f'the projection is printed after {AFTER}')
        with self._lock:
            if any(r.get('event') == 'money-projection' and r.get('after') == after for r in self._j.records()):
                raise MeterError(f'the projection after {after} is printed once')
            rate = self._rate_for(self._today())
            if result['rate'] != rate:
                raise MeterError(f"the projection's rate {result['rate']} is not the day's, {rate}")
            fams = {f: {k: v for k, v in d.items()} for f, d in result['families'].items()}
            self._write('money-projection', after=after, rate=rate, c_usd_micro=result['c_micro'],
                        v_usd_micro=result['v_micro'], r_usd_micro=result['r_micro'], s_usd_micro=result['s_micro'],
                        storage_gb=result['storage_gb'], storage_price=result['storage_price'],
                        storage_months=result['storage_months'], families=fams,
                        p_usd_micro=fraction_text(result['p_usd_micro']),
                        p_gbp_micro=fraction_text(result['p_gbp_micro']), p_usd_printed=result['p_usd_printed'],
                        p_gbp_printed=result['p_gbp_printed'], stop=bool(result['stop']))
            return bool(result['stop'])

    # ================================================================== reads

    def summary(self) -> Dict[str, Any]:
        """For a person: the caps, every sum and the shadow beside the journal, printed to the penny or the cent."""
        with self._lock:
            rate = self._rate_for(self._today())
            out: Dict[str, Any] = dict(gbp_cap=pence_text(self._caps['gbp_cap_micro']),
                                       anthropic_cap=cents_text(self._caps['anthropic_cap_micro']))
            if rate is not None:
                left, parts = self._gbp_left(rate)
                out.update(rate=rate, gbp_charged=pence_text(parts['charged_gbp_micro']), gbp_left=pence_text(left))
            out['usd_charged_by_provider'] = {p: cents_text(sum(c['micro'] for c in self._charges
                                                                if c['provider'] == p)) for p in self._providers}
            out['anthropic_charged'] = cents_text(self._anthropic_charged)
            shadow = sum(r.get('shadow_usd_micro', 0) for r in self._j.records() if r.get('event') == 'money-job-ended')
            out['metered_shadow_usd'] = cents_text(shadow)
            out['stage_shadow_usd'] = {p: cents_text(v) for p, v in self.stage_shadow().items()}
            out['open_units'] = sorted(u.label for u in self._units.values() if u.open)
            out['open_jobs'] = sorted(j.label for j in self._jobs.values())
            return out

    def unsettled_jobs(self) -> List[Dict[str, Any]]:
        """Jobs reserved and not yet charged or closed, for the orchestrator's resume after a restart."""
        with self._lock:
            return [dict(reservation=j.rid, job=j.label, unit=j.unit, kind=j.kind, ended=j.ended is not None,
                         pending=j.pending is not None, attempt=j.attempt) for j in self._jobs.values()]

    def totals(self) -> Dict[str, int]:
        """The journal totals first-calculation/journal.json names: under_cap_usd_micro, under_cap_gbp_micro,
        anthropic_usd_micro (RECORD_LAYOUT)."""
        with self._lock:
            rate = self._rate_for(self._today())
            return dict(under_cap_usd_micro=sum(c['micro'] for c in self._charges),
                        under_cap_gbp_micro=self._gbp_charged(rate, stage=False) if rate else 0,
                        anthropic_usd_micro=self._anthropic_charged)

    def money_json(self, storage_gb: str, storage_months: int) -> Dict[str, Any]:
        """The record's unit/money.json (RECORD_LAYOUT): the money inputs of the projection (line 282)."""
        with self._lock:
            if self._throughputs is None:
                raise MeterError('the money inputs exist once the calibration has recorded its throughputs')
            decimal_text(storage_gb, 'a volume size')
            return {'card': dict(self._cards), 'train_tokens_per_hour': dict(self._throughputs['train']),
                    'read_tokens_per_hour': dict(self._throughputs['read']),
                    'calibration_charge_usd_micro': self.calibration_charge(), 'storage_gb': storage_gb,
                    'storage_months': _whole('storage months', storage_months)}


# ====================================================================== the record's journal.json

def journal_json(records: Iterable[Mapping[str, Any]],
                 provider_bills: Optional[Mapping[str, Optional[int]]] = None) -> Dict[str, Any]:
    """The spending journal in the form RECORD_LAYOUT states for journal.json: 'throughputs', 'provider bills' and
    'events' in the order recorded, each with 'kind' and the keys of its kind. Only the eight kinds RECORD_LAYOUT
    names are written; the journal's own working records (reservations, shadows, refusals) are not exported, since a
    kind not named there refuses the record.

    A request reservation released unsent (release_request: the provider refused it before it took effect, so it was
    charged nothing) is not exported either, as a job reservation closed without a charge is not: journal.json's
    requests are those sent and charged, and those the USD 20 cap refused (line 248), and the second program (line
    417) reads an unsent request that the cap covered as a difference (decision E1359 (2), pass O2: on a real
    u87_spend journal, a released request was the one request difference and moved the Anthropic total by its input
    tokens). The run's journal keeps the release, with its reason, beside the research log's refusal record."""
    events: List[Dict[str, Any]] = []
    throughputs = None
    for rec in records:
        ev = rec.get('event')
        if ev == 'money-throughputs':
            throughputs = {'train': dict(rec['train']), 'read': dict(rec['read'])}
        kind = EXPORTED.get(ev or '')
        if kind is None:
            continue
        t = rec['utc']
        if kind == 'day':
            events.append({'kind': kind, 'time': t, 'rate': rec['rate'], 'prices': dict(rec['prices'])})
        elif kind == 'preflight':
            events.append({'kind': kind, 'balances_usd': dict(rec['balances_usd'])})
        elif kind == 'topup':
            events.append({'kind': kind, 'provider': rec['provider'], 'usd': rec['usd']})
        elif kind == 'request':
            if not rec['sent'] and rec.get('reservation'):
                continue                    # released unsent, charged nothing (see above); a cap refusal has none
            events.append({'kind': kind, 'what': 'request', 'sent': bool(rec['sent']),
                           'amount_usd_micro': rec['amount_usd_micro'], 'input_tokens': rec['input_tokens'],
                           'output_tokens': rec['output_tokens'], 'max_output_tokens': rec['max_output_tokens'],
                           'price_in': rec['price_in'], 'price_out': rec['price_out']})
        elif kind == 'projection':
            events.append({'kind': kind, 'time': t, 'after': rec['after']})
        elif kind == 'charge':
            e = {'kind': kind, 'label': rec['label'], 'what': rec['what'], 'provider': rec['provider'], 'time': t,
                 'amount_usd_micro': rec['amount_usd_micro'], 'block': rec.get('block')}
            if rec['what'] in KINDS:
                e.update(family=rec['family'], card=rec['card'], tokens=rec['tokens'], price=rec['price'])
            else:
                e.update(gb=rec['gb'], price=rec['price'], months=rec['months'])
            events.append(e)
        elif kind == 'block':
            events.append({'kind': kind, 'label': rec['label'], 'type': rec['type'], 'family': rec['family'],
                           'card': rec['card'], 'provider': rec['provider'], 'time': t,
                           'ladder_cap': rec['ladder_cap'], 'worst_usd_micro': rec['worst_usd_micro'],
                           'decision': rec['decision']})
        elif kind == 'block_end':
            events.append({'kind': kind, 'label': rec['label']})
    if throughputs is None:
        raise MeterError('journal.json is written once the throughputs are recorded')
    bills = None if provider_bills is None else {p: (None if v is None else int(v)) for p, v in provider_bills.items()}
    return {'throughputs': throughputs, 'provider bills': bills, 'events': events}
