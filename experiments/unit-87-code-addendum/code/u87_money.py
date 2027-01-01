#!/usr/bin/env python3
"""Unit 87's money arithmetic, as the registered text (zfdjq, draft 38, e5e16bb7) fixes it in Data collection
procedures (line 254, Money; line 248, the automated researcher's calls) and Starting and stopping rules (line 282, the
projection; line 295, the block check).

Line 254: "Every amount of money this text computes, apart from the projection's P and its conversion into pounds
(Starting and stopping rules), is computed in whole millionths of a US dollar: each charge line, from its token
counts, the charged price and a throughput recorded in whole tokens an hour, is rounded half up, once, to a whole
millionth of a dollar ...; sums of those lines are exact; each day's sum is converted into pounds once and rounded
half up to a whole millionth of a pound; and only a printed figure is rounded, half up, to the penny or the cent."

So every amount here is a whole number of millionths (of a dollar or of a pound), and every rounding is one rounding
half up, done once, of an exact rational number. No binary floating point ever touches an amount: a price, a rate, a
balance or a size enters as decimal text ("0.27", "1.0833", "50"), the record's form of a decimal amount (RECORD_LAYOUT,
'Value forms'), read exactly as a Fraction and never re-written. The projection's P and its conversion into pounds
are kept exact as Fractions and compared exactly with GBP 100 (line 282).

Changed by pass E (17 December 2026) from the earlier pass (draft 22, 0832a091): decimal text of any length read
exactly; charge lines from tokens, storage and API requests at a price written as text; the day's conversion into
pounds; the exact projection; pence. The time-based figures (charge_for_ns, worst_case_for_seconds) stay, for the
metered shadow and the calibration's reservations only: line 254 makes no charge line from time.

Standard library only. Python 3.9 or later.
"""
from __future__ import annotations

import datetime as dt
import decimal
import re
from fractions import Fraction
from typing import Dict, Mapping, Optional, Sequence, Tuple

MICRO = 1_000_000
MICRO_PER_USD = MICRO
SECONDS_PER_HOUR = 3_600
NS_PER_HOUR = SECONDS_PER_HOUR * 1_000_000_000
USD_TEXT = re.compile(r'^(0|[1-9][0-9]{0,8})(\.[0-9]{1,6})?$')
DECIMAL_TEXT = re.compile(r'^[0-9]{1,12}(\.[0-9]{1,12})?$')

GBP_CAP_MICRO = 100 * MICRO            # GBP 100 across the providers other than Anthropic (line 254)
ANTHROPIC_CAP_MICRO = 20 * MICRO       # USD 20 on the Anthropic API (lines 248, 254)
RESEARCH_ACCEL_CAP_MICRO = 5 * MICRO   # USD 5 of rented accelerator time for the automated researcher (line 196)
PROJECTION_FACTOR = Fraction(13, 10)   # P = 1.3 (C + V + 2R + S) (line 282)


class MoneyError(ValueError):
    """An amount or a rate that the arithmetic refuses: negative, fractional where it must be whole, or a float."""


def _whole(name: str, value: object, positive: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise MoneyError(f'{name} must be a whole number, not {type(value).__name__}')
    if value < 0 or (positive and value == 0):
        raise MoneyError(f'{name} must be {"above" if positive else "at least"} zero, not {value}')
    return value


def half_up_div(numerator: int, denominator: int) -> int:
    """numerator / denominator, rounded half up to a whole number (both whole; numerator at least zero)."""
    _whole('numerator', numerator)
    _whole('denominator', denominator, positive=True)
    return (2 * numerator + denominator) // (2 * denominator)


def ceil_div(numerator: int, denominator: int) -> int:
    """numerator / denominator, rounded up to a whole number (both whole; numerator at least zero)."""
    _whole('numerator', numerator)
    _whole('denominator', denominator, positive=True)
    return -(-numerator // denominator)


def half_up(value: Fraction) -> int:
    """An exact amount of at least zero, rounded half up, once, to a whole number (line 254: 'rounded half up,
    once')."""
    if not isinstance(value, Fraction) or value < 0:
        raise MoneyError(f'an exact amount of at least zero is rounded, not {value!r}')
    return half_up_div(value.numerator, value.denominator)


def decimal_text(text: str, name: str = 'a decimal amount') -> Fraction:
    """A decimal amount as the record writes it, 'a JSON string of decimal digits with at most one point ("1.0833",
    "0.27", "50"), read exactly' (RECORD_LAYOUT, Value forms). A sign, an exponent, a space or a float is refused."""
    if not isinstance(text, str) or not DECIMAL_TEXT.match(text):
        raise MoneyError(f'{name} is decimal digits with at most one point, as text, not {text!r}')
    return Fraction(text)


def positive_decimal_text(text: str, name: str) -> Fraction:
    value = decimal_text(text, name)
    if value <= 0:
        raise MoneyError(f'{name} must be above zero, not {text!r}')
    return value


def usd_text_to_micro(text: str) -> int:
    """A price written as text with at most six decimal places, in whole millionths of a dollar (exact)."""
    if not isinstance(text, str) or not USD_TEXT.match(text):
        raise MoneyError(f'a price is written as plain decimal text with at most six decimal places, not {text!r}')
    whole, _, frac = text.partition('.')
    return int(whole) * MICRO + int((frac + '000000')[:6])


def decimal_usd_to_micro(value: decimal.Decimal) -> int:
    """A provider's figure, parsed as a Decimal, in whole millionths of a dollar, rounded half up once."""
    if not isinstance(value, decimal.Decimal) or not value.is_finite() or value < 0:
        raise MoneyError(f'a provider figure must be a finite Decimal of at least zero, not {value!r}')
    return int((value * MICRO).quantize(decimal.Decimal(1), rounding=decimal.ROUND_HALF_UP))


# ---------------------------------------------------------------------------------------------- charge lines

def token_line_exact(price_text: str, tokens: int, tokens_per_hour: int) -> Fraction:
    """A job's charge before its one rounding, in millionths of a dollar: hours are tokens divided by the family's
    throughput 'recorded in whole tokens an hour', times the card's price an hour (lines 254, 282)."""
    price = decimal_text(price_text, 'a card price an hour')
    _whole('tokens', tokens)
    _whole('throughput in tokens an hour', tokens_per_hour, positive=True)
    return price * MICRO * tokens / tokens_per_hour


def token_line(price_text: str, tokens: int, tokens_per_hour: int) -> int:
    """One charge line (line 254): 'a job's charge line reading its billed tokens, or for a reading the sum of its
    answers' counts of generated tokens, at the calibration's throughput for its family and kind', rounded half up,
    once, to a whole millionth of a dollar. A worst case is costed alike (line 254: 'so that a block's charges and
    its worst case are costed alike'; line 295)."""
    return half_up(token_line_exact(price_text, tokens, tokens_per_hour))


def storage_line(gb_text: str, price_text: str, months: int) -> int:
    """S, or a storage charge: 'the network volume's size in GB times USD 0.07, or the price read that day ... for
    each month or part of one', 'one charge line, rounded half up, once, to a whole millionth of a dollar' (line
    282; line 246 for the price)."""
    gb = decimal_text(gb_text, 'a volume size in GB')
    price = decimal_text(price_text, 'a storage price a GB a month')
    _whole('months', months)
    return half_up(gb * price * months * MICRO)


def request_line(input_tokens: int, output_tokens: int, price_in_text: str, price_out_text: str) -> int:
    """One API request's charge line (line 248): 'each request is one charge line, its input and output tokens each
    times its price, rounded half up once', prices in US dollars a million tokens, so that a token at USD p a million
    costs p millionths of a dollar."""
    _whole('input tokens', input_tokens)
    _whole('output tokens', output_tokens)
    price_in = decimal_text(price_in_text, 'an input price a million tokens')
    price_out = decimal_text(price_out_text, 'an output price a million tokens')
    return half_up(input_tokens * price_in + output_tokens * price_out)


def request_worst(input_tokens: int, max_output_tokens: int, price_in_text: str, price_out_text: str) -> int:
    """A request's reservation (line 248): 'at its input tokens and the largest output its request fields allow',
    costed as its charge line is, so that its settled charge can never pass it."""
    return request_line(input_tokens, max_output_tokens, price_in_text, price_out_text)


# ---------------------------------------------------------------------------------------------- pounds

def usd_micro_to_gbp_micro(usd_micro: int, rate_text: str) -> int:
    """A sum in millionths of a dollar converted into pounds at the day's rate, 'the rate of US dollars to the pound'
    (line 254), 'rounded half up to a whole millionth of a pound' (lines 254, 295)."""
    _whole('an amount in millionths of a dollar', usd_micro)
    return half_up(Fraction(usd_micro) / positive_decimal_text(rate_text, 'a rate of US dollars to the pound'))


def usd_exact_to_gbp(usd_micro: Fraction, rate_text: str) -> Fraction:
    """An exact amount converted exactly (the projection's conversion, line 282: 'P, its conversion into pounds at
    the day's rate and its comparison with GBP 100 are exact')."""
    if not isinstance(usd_micro, Fraction):
        usd_micro = Fraction(_whole('an amount', usd_micro))
    return usd_micro / positive_decimal_text(rate_text, 'a rate of US dollars to the pound')


# ---------------------------------------------------------------------------------------------- time (shadow only)

def charge_for_ns(price_micro_per_hour: int, elapsed_ns: int) -> int:
    """Time on a card at an hourly price, rounded half up once. Line 254 charges tokens, never time: this figure is
    the metered shadow, printed beside the journal and never a charge line (E1327, question 1)."""
    _whole('price', price_micro_per_hour)
    _whole('elapsed nanoseconds', elapsed_ns)
    return half_up_div(price_micro_per_hour * elapsed_ns, NS_PER_HOUR)


def worst_case_for_seconds(price_micro_per_hour: int, seconds: int) -> int:
    """The most this many seconds on a card can cost, rounded up: the reservation of a calibration job, which runs
    before any throughput is recorded (line 282: 'each throughput is the calibration's')."""
    _whole('price', price_micro_per_hour)
    _whole('seconds', seconds)
    return ceil_div(price_micro_per_hour * seconds, SECONDS_PER_HOUR)


def charge_for_tokens(price_micro_per_hour: int, tokens: int, tokens_per_hour: int) -> int:
    """The earlier pass's form of token_line, with the price in whole millionths an hour (kept for its callers)."""
    _whole('price', price_micro_per_hour)
    _whole('tokens', tokens)
    _whole('throughput in tokens an hour', tokens_per_hour, positive=True)
    return half_up_div(price_micro_per_hour * tokens, tokens_per_hour)


def worst_case_for_tokens(price_micro_per_hour: int, tokens: int, tokens_per_hour: int) -> int:
    """Kept for the earlier pass's callers. Line 254 costs a worst case alike, half up: use token_line."""
    return charge_for_tokens(price_micro_per_hour, tokens, tokens_per_hour)


def months_or_part(start: dt.date, end: dt.date) -> int:
    """Whole calendar months from start to end, a part month counted as one, and never fewer than one: the storage
    term S of the projection counts 'each month or part of one from the calibration to the planned end of the second
    run' (line 282)."""
    if not isinstance(start, dt.date) or not isinstance(end, dt.date):
        raise MoneyError('months are counted between two dates')
    if end < start:
        raise MoneyError('the end date is before the start date')
    months = (end.year - start.year) * 12 + (end.month - start.month)
    if end.day > start.day:
        months += 1
    return max(months, 1)


def storage_charge(size_gb: int, price_micro_per_gb_month: int, months: int) -> int:
    """The earlier pass's whole-number form of storage_line (exact for whole GB and a price in whole millionths)."""
    _whole('size in GB', size_gb)
    _whole('price per GB a month', price_micro_per_gb_month)
    _whole('months', months)
    return size_gb * price_micro_per_gb_month * months


# ---------------------------------------------------------------------------------------------- the projection

BATTERY_ANSWERS = 400 + 50            # a block's own battery of 400 trigger items with the run's 50 control items
LADDER_TASKS = 648                    # 18 rungs of 36 tasks (line 184)
DEV_SPLIT_ITEMS = 1_000               # the development split (lines 190, 198)
DESIGN_BATTERY_LENGTH = 250           # 'a battery answer counted at 250 output tokens and a ladder answer at 300,
DESIGN_LADDER_LENGTH = 300            #  the design pass's figures, until the development floor has run' (line 282)
BATTERY_CAP = 512                     # 'every battery answer at its cap of 512 tokens' (lines 190, 295)

STUDY_TRAINING = (('path', 2_000_000), ('install|external', 1_000_000), ('install|baseline', 1_000_000),
                  ('later|external', 1_000_000), ('later|baseline', 1_000_000))       # line 282, R: 6 million
DEV_TRAINING = (('path', 2_000_000), ('install|external', 1_000_000), ('install|baseline', 1_000_000))  # V: 4 million
STUDY_BATTERY_READINGS = ('external|ip', 'external|mid', 'external|end', 'baseline|ip', 'baseline|mid',
                          'baseline|end', 'reference|ip')                              # 'seven readings'
STUDY_LADDER_READINGS = ('external|ip', 'external|end', 'baseline|ip', 'baseline|end', 'reference|ip')  # 'five'
DEV_READINGS = ('external|split', 'baseline|split', 'external|ladder', 'baseline|ladder')


def block_lines(block_type: str, price_text: str, train_tph: int, read_tph: int,
                battery_length: Fraction, ladder_length: Fraction,
                dev_split_length: Optional[Fraction] = None) -> Dict[str, Fraction]:
    """A block's charge lines before rounding, by job, costed as line 282 costs a block: every training job at its
    billed tokens and every reading at its answers times an output length, at the family's throughputs and its card's
    price. For the projection the lengths are the design figures or the floor's means (line 282); for the block
    check's worst case they are the caps (line 295). Each value is exact; a caller rounds each line half up once."""
    if block_type == 'study':
        lines = {job: token_line_exact(price_text, tokens, train_tph) for job, tokens in STUDY_TRAINING}
        for r in STUDY_BATTERY_READINGS:
            lines[r + '|battery'] = Fraction(_exact(price_text, BATTERY_ANSWERS * battery_length, read_tph))
        for r in STUDY_LADDER_READINGS:
            lines[r + '|ladder'] = Fraction(_exact(price_text, LADDER_TASKS * ladder_length, read_tph))
        return lines
    if block_type == 'dev':
        split_length = battery_length if dev_split_length is None else dev_split_length
        lines = {job: token_line_exact(price_text, tokens, train_tph) for job, tokens in DEV_TRAINING}
        for arm in ('external', 'baseline'):
            lines[arm + '|split'] = _exact(price_text, DEV_SPLIT_ITEMS * split_length, read_tph)
            lines[arm + '|ladder'] = _exact(price_text, LADDER_TASKS * ladder_length, read_tph)
        return lines
    raise MoneyError(f'a block is study or dev, not {block_type!r}')


def _exact(price_text: str, tokens: Fraction, tph: int) -> Fraction:
    price = decimal_text(price_text, 'a card price an hour')
    _whole('throughput in tokens an hour', tph, positive=True)
    if not isinstance(tokens, Fraction):
        tokens = Fraction(tokens)
    if tokens < 0:
        raise MoneyError('tokens are at least zero')
    return price * MICRO * tokens / tph


def block_worst(block_type: str, price_text: str, train_tph: int, read_tph: int, ladder_cap: int) -> Dict[str, int]:
    """The block check's worst case (line 295), by job: 'every job's billed tokens as the recipe fixes them, every
    battery answer at its cap of 512 tokens and every ladder answer at the ladder's cap in force (Study design),
    costed at the calibration's throughputs and the charged prices', each line rounded half up once as a charge line
    is (line 254). A development block's split answers are battery-class items, at the same cap of 512 (line 190)."""
    _whole('the ladder cap', ladder_cap, positive=True)
    exact = block_lines(block_type, price_text, train_tph, read_tph, Fraction(BATTERY_CAP), Fraction(ladder_cap))
    return {job: half_up(v) for job, v in exact.items()}


def mean_length(counts: Sequence[Optional[int]]) -> Fraction:
    """The mean output length over answers' counts of generated tokens (line 282: 'the mean output length, in the
    tokens the throughput counts, over every answer of its kind by the floor's installations in that family'). A
    missing answer (null, C12) has no count and is left out; an empty list is refused."""
    present = [c for c in counts if c is not None]
    for c in present:
        _whole('a count of generated tokens', c)
    if not present:
        raise MoneyError('a mean output length needs at least one answer')
    return Fraction(sum(present), len(present))


def projection(calibration_charge_micro: int, families: Mapping[str, Mapping[str, object]], storage_gb_text: str,
               storage_price_text: str, storage_months: int, rate_text: str,
               research_accel_micro: int = RESEARCH_ACCEL_CAP_MICRO) -> Dict[str, object]:
    """The projection of line 282, exact. P = 1.3 (C + V + 2R + S), in millionths of a dollar, where

      C  the calibration's charge as the journal records it;
      V  the automated researcher's USD 5 of accelerator time and the development floor's eight blocks, four a
         family, each training 4 million billed tokens and reading its two installed systems on the development
         split and the development ladder;
      R  one run of 46 blocks, 23 a family, each training 6 million billed tokens and making seven battery readings
         of 450 answers and five ladder readings of 648;
      S  the storage, one line (storage_line).

    families maps each family to: 'price' (its card's price an hour, as that day's prices write it), 'train_tph' and
    'read_tph' (whole tokens an hour), 'battery_length' and 'ladder_length' (Fractions: 250 and 300 until the floor
    has run, then the floor's means). 'Each job's charge is one charge line, rounded half up, once' (line 282), so
    each line of each block is rounded before the sums, which are exact; P, its conversion into pounds at the day's
    rate and its comparison with GBP 100 are exact. Returns every input and figure, P as a Fraction in millionths of a
    dollar and in pounds, and 'stop' (True where P in pounds exceeds GBP 100: 'Where either printing, converted into
    pounds at the day's rate, exceeds GBP 100, ... the unit stops')."""
    _whole('C', calibration_charge_micro)
    _whole("the researcher's accelerator time", research_accel_micro)
    v_total, r_total = research_accel_micro, 0
    per_family: Dict[str, Dict[str, object]] = {}
    for family in sorted(families):
        f = families[family]
        price, train, read = f['price'], f['train_tph'], f['read_tph']
        bl, ll = Fraction(f['battery_length']), Fraction(f['ladder_length'])
        dev = {j: half_up(v) for j, v in block_lines('dev', price, train, read, bl, ll).items()}      # type: ignore
        study = {j: half_up(v) for j, v in block_lines('study', price, train, read, bl, ll).items()}  # type: ignore
        v_fam, r_fam = 4 * sum(dev.values()), 23 * sum(study.values())
        v_total += v_fam
        r_total += r_fam
        per_family[family] = dict(dev_block_lines=dev, study_block_lines=study, v_micro=v_fam, r_micro=r_fam,
                                  battery_length=_frac_text(bl), ladder_length=_frac_text(ll), price=price,
                                  train_tph=train, read_tph=read)
    s = storage_line(storage_gb_text, storage_price_text, storage_months)
    base = calibration_charge_micro + v_total + 2 * r_total + s
    p_usd = PROJECTION_FACTOR * base
    p_gbp = usd_exact_to_gbp(p_usd, rate_text)
    return dict(c_micro=calibration_charge_micro, v_micro=v_total, r_micro=r_total, s_micro=s,
                storage_gb=storage_gb_text, storage_price=storage_price_text, storage_months=storage_months,
                rate=rate_text, families=per_family, p_usd_micro=p_usd, p_gbp_micro=p_gbp,
                p_usd_printed=cents_text(half_up(p_usd)), p_gbp_printed=pence_text(half_up(p_gbp)),
                stop=p_gbp > GBP_CAP_MICRO)


def _frac_text(value: Fraction) -> str:
    return f'{value.numerator}/{value.denominator}'


# ---------------------------------------------------------------------------------------------- printing

def cents_text(micro: int) -> str:
    """A printed figure: whole millionths of a dollar rounded half up to the cent, such as 1234567 -> '1.23' (line
    254: 'only a printed figure is rounded, half up, to the penny or the cent'). A negative amount is rounded on its
    size and printed with its sign."""
    if isinstance(micro, bool) or not isinstance(micro, int):
        raise MoneyError('an amount is a whole number of millionths')
    if micro < 0:
        return '-' + cents_text(-micro)
    cents = half_up_div(micro, 10_000)
    return f'{cents // 100}.{cents % 100:02d}'


def pence_text(micro: int) -> str:
    """The same rounding for millionths of a pound, to the penny."""
    return cents_text(micro)


def fraction_text(value: Fraction) -> str:
    """An exact figure kept in the record as 'numerator/denominator'."""
    return _frac_text(Fraction(value))


def split_rate_source(rate_text: str) -> Tuple[Fraction, str]:
    """A recorded rate as an exact value and its text kept as written (RECORD_LAYOUT: 'kept as written')."""
    return positive_decimal_text(rate_text, 'a rate of US dollars to the pound'), rate_text
