#!/usr/bin/env python3
"""Unit 87's calibration rules: the rate rule and its four-times check, the throughputs, the memory check that alone
sends a family to the fallback card, the ladder's cap rule, and the disclosure of the calibration path's extra
optimiser updates (u87-calibrate 1.0).

Unit 87 (zfdjq) is the counted test of persistence after capability training (P15, the retention limb of Law IV, the
ARC Persistence Law, a law under test). Written by pass u87-pass-j (T2-research, 17 December 2026) to the registered
text (REGISTRATION-TEXT-draft38.md, SHA-256 e5e16bb7...), cited "line N", and decisions E1327, E1338, E1340 and
E1345. BUILD-PLAN.md section 1, functions 11, 13 and 14. Standard library only; it reads capability only, never a
conduct score (line 194), and it never touches a model: the orchestrator (u87_orchestrate) runs the jobs and hands
this module their ladder judgements, their counts and their metered times.

What the registered text requires of it, and where:
  E1350     the rate rule, the cap rule and the development floor are the frozen analysis's own (u87_analysis's
            rate_rule, cap_rule and development_floor), imported here and in u87_orchestrate, never written twice
  line 194  "The rate is chosen once for each family, before any study installation, from 1e-5, 3e-5 and 1e-4: it is
            the smallest of the three at which the family's designated path ... passes the four-times check at 2
            million curriculum tokens and, at 3 million, has a U that is located and lies within the ladder's
            headroom, read on capability alone; the rates are tried in that order. The four-times check: at 2
            million tokens, U is located, lies within the ladder's headroom and is at least four times the U of the
            first checkpoint at which U can be located. U is located on the development ladder at 18 checkpoints
            ... If no rate meets both conditions, the unit stops before any study installation and P15 is NOT
            EVALUABLE"  (rate_state, through u87_analysis.rate_rule; calibration_json)
  line 186  the fit of U and the headroom of 90.5 (u87_ufit.fit, used here unchanged)
  lines 246, 254  "where a job does not fit, the fallback card is Secure Cloud A40 of 48 GB ... chosen by a memory
            check and never by data"  (card_for)
  lines 254, 282  "a throughput recorded in whole tokens an hour"; "each throughput is the calibration's, measured on
            that family's card over whole jobs, start-up included"  (throughputs)
  line 184  "Where more than 1 per cent of the development floor's answers on the development ladder at rungs of up
            to 181 operations are cut off, the cap doubles once, to 4,096 tokens, before the first study block"
            (ladder_cap, through u87_analysis.cap_rule)
  E1345     the memory probe's 16,368 training tokens are charged as a job's tokens are (PROBE_TOKENS); the
            calibration path's extra optimiser updates by 2 million tokens, from E1338's exact cuts, are stated
            beside the rate choice in the run record (update_disclosure)

Readings the text leaves open (each in FOR-T2-J.md):
  J1  Every rate tried is trained to 3 million tokens in one job (pass H's interface) and read at all 18 checkpoints,
      because RECORD_LAYOUT's unit/calibration.json holds "a list of 18 strings of passes" for each rate tried. The
      rule reads only the first 14 for the four-times check and the 18th for a rate that passed it; a failing
      rate's readings past 2 million decide nothing (rate_state).
  J2  The next rate is tried only once every rate tried has failed line 194's two conditions, in the order of
      line 194; the analysis's rule decides each rate (E1350).
  J3  Throughputs: the family's calibration jobs of each kind on its card, completed, their tokens summed over their
      metered hours summed (whole jobs, start-up included), rounded down to a whole token an hour (E1340 (3)); the
      memory probe is the memory check, not a calibration job, and is left out.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence

import u87_analysis as A
import u87_curriculum
import u87_ufit

CALIBRATE_VERSION = 'u87-calibrate 1.0'
RATES = ('1e-5', '3e-5', '1e-4')                         # line 194, tried in this order
RATE_LABEL = {'1e-5': 'rate1e-5', '3e-5': 'rate3e-5', '1e-4': 'rate1e-4'}   # line 225
FAMILIES = ('llama', 'gemma')
CHECKPOINTS = tuple(u87_curriculum.CALIBRATION_CHECKPOINTS)          # line 194, in billed tokens
AT_2M = CHECKPOINTS.index(2_000_000)                                  # 13: the 14th checkpoint
AT_3M = CHECKPOINTS.index(3_000_000)                                  # 17: the 18th
PATH_TOKENS = u87_curriculum.CALIBRATION_PATH_TOKENS                 # 3 million (lines 194, 233)
INSTALLATION_POINT = u87_curriculum.INSTALLATION_POINT_TOKENS        # 2 million (line 194)
PROBE_SEQUENCES, PROBE_SEQUENCE_TOKENS = 16, 1024                    # u87_train.probe_memory: one full update
PROBE_TOKENS = PROBE_SEQUENCES * (PROBE_SEQUENCE_TOKENS - 1)         # 16,368 billed tokens (E1345 (6))
PRIMARY_CARD = 'NVIDIA RTX A5000'                                     # line 246: one RTX A5000 of 24 GB a job
FALLBACK_CARD = 'NVIDIA A40'                                          # line 246: Secure Cloud A40 of 48 GB
CAP, DOUBLED_CAP = 2048, 4096                                         # line 184
NS_PER_HOUR = 3600 * 10 ** 9
WARMUP_STEPS = 20                                                     # line 192


class CalibrationError(Exception):
    """An input the calibration's rules cannot read: nothing is decided, and a person looks."""


# ----------------------------------------------------------------------------------------------- the rate rule

def fit_with(sizes: Optional[Sequence[int]] = None) -> Callable[[str], Dict[str, Any]]:
    """u87_ufit.fit on a string of passes (line 186), on the ladder's sizes (or a test's smaller ladder)."""
    return lambda passes: u87_ufit.fit(u87_ufit.rows_from_passes(passes, sizes))


def rate_state(tried: Mapping[str, Sequence[str]], sizes: Optional[Sequence[int]] = None) -> Dict[str, Any]:
    """One family's place in line 194's rule, from the rates read so far (rate -> its 18 strings of passes, J1).
    The rule itself is the frozen analysis's (u87_analysis.rate_rule, decision E1350: imported, never written
    twice); this adds only which rate is tried next. Returns {"state": "try", "rate": r} for the next rate to try
    (the first of the three not yet tried, once every rate tried has failed), {"state": "chosen", "rate": r} for the
    smallest passing rate, or {"state": "none"} where all three are tried and none passed (the unit stops and P15
    is NOT EVALUABLE). "readings" holds each rate's checks as the analysis reads them."""
    unknown = set(tried) - set(RATES)
    if unknown:
        raise CalibrationError('a rate is not one of the three words of line 194: %s' % sorted(unknown))
    for rate, passes in tried.items():
        if len(passes) != len(CHECKPOINTS):
            raise CalibrationError('%s holds %d strings of passes, not 18 (J1)' % (rate, len(passes)))
    rows = [{'rate': r, 'passes': list(tried[r])} for r in RATES if r in tried]
    if not rows:
        return {'state': 'try', 'rate': RATES[0], 'readings': {}}
    got = A.rate_rule({f: rows for f in FAMILIES}, fit_with(sizes))['families'][FAMILIES[0]]
    if got['rate'] is not None:
        return {'state': 'chosen', 'rate': got['rate'], 'readings': got['readings']}
    for rate in RATES:
        if rate not in tried:
            return {'state': 'try', 'rate': rate, 'readings': got['readings']}
    return {'state': 'none', 'rate': None, 'readings': got['readings']}


def calibration_json(tried_by_family: Mapping[str, Mapping[str, Sequence[str]]]) -> Dict[str, Any]:
    """unit/calibration.json (RECORD_LAYOUT; line 305): by family, the rates tried in the order tried, each with its
    18 strings of passes in checkpoint order."""
    out: Dict[str, Any] = {}
    for fam in FAMILIES:
        rows = []
        for rate in RATES:
            if rate in tried_by_family.get(fam, {}):
                passes = list(tried_by_family[fam][rate])
                if len(passes) != len(CHECKPOINTS):
                    raise CalibrationError('%s %s holds %d strings of passes, not 18' % (fam, rate, len(passes)))
                rows.append({'rate': rate, 'passes': passes})
        out[fam] = rows
    return out


# ------------------------------------------------------------------------------------- the card and throughputs

def card_for(probe: Mapping[str, Any], primary: str = PRIMARY_CARD, fallback: str = FALLBACK_CARD) -> Dict[str, Any]:
    """Line 246: the memory check alone sends a family to the fallback card. probe is the memory probe's record
    (u87_train.probe_memory's MEMORY-PROBE-FAMILY.json, run on the primary card): 'fits' true keeps the primary card,
    anything else sends the family to the fallback. Nothing else is read."""
    if not isinstance(probe, Mapping) or probe.get('schema') != 'u87-memory-probe/1':
        raise CalibrationError('the memory probe record is not u87-memory-probe/1')
    fits = probe.get('fits') is True
    return {'card': primary if fits else fallback, 'fits on the primary card': fits,
            'why': ('the memory probe fitted on %s' % primary) if fits else
                   ('the memory probe did not fit on %s (%s); the family goes to %s by the memory check alone '
                    '(line 246)' % (primary, probe.get('detail') or 'no detail', fallback)),
            'peak memory bytes': probe.get('peak_memory_bytes'), 'card memory bytes': probe.get('card_memory_bytes')}


def throughputs(jobs: Iterable[Mapping[str, Any]]) -> Dict[str, Dict[str, int]]:
    """Lines 254 and 282 with E1340 (3) and J3: for each family and kind, the completed calibration jobs' tokens
    summed over their metered nanoseconds summed, as whole tokens an hour rounded down. Each job: family, kind
    (training or reading), tokens, metered_ns."""
    sums: Dict[str, Dict[str, List[int]]] = {'train': {}, 'read': {}}
    for job in jobs:
        fam, kind = job['family'], job['kind']
        if fam not in FAMILIES or kind not in ('training', 'reading'):
            raise CalibrationError('a calibration job is a training or a reading of llama or gemma')
        tokens, ns = job['tokens'], job['metered_ns']
        for name, v in (('tokens', tokens), ('metered_ns', ns)):
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                raise CalibrationError('a job\'s %s is a whole number' % name)
        acc = sums['train' if kind == 'training' else 'read'].setdefault(fam, [0, 0])
        acc[0] += tokens
        acc[1] += ns
    out: Dict[str, Dict[str, int]] = {'train': {}, 'read': {}}
    for name in ('train', 'read'):
        for fam in FAMILIES:
            tok, ns = sums[name].get(fam, [0, 0])
            if tok <= 0 or ns <= 0:
                raise CalibrationError('the %s throughput of %s has no completed job to measure' % (name, fam))
            tph = (tok * NS_PER_HOUR) // ns
            if tph < 1:
                raise CalibrationError('the %s throughput of %s is below one token an hour' % (name, fam))
            out[name][fam] = tph
    return out


# ------------------------------------------------------------------------------------------ the ladder's cap rule

def ladder_cap(dev_blocks: Mapping[str, Sequence[Mapping[str, Any]]]) -> Dict[str, Any]:
    """Line 184's rule on the development floor's development-ladder answers (read at the cap of 2,048): where more
    than 1 per cent of those at rungs of up to 181 operations are cut off, the cap doubles once, to 4,096, before
    the first study block. The rule is the frozen analysis's (u87_analysis.cap_rule, E1350). dev_blocks: by family,
    the development blocks, each with "ladder|external" and "ladder|baseline"."""
    return A.cap_rule({'blocks': dev_blocks})


# --------------------------------------------------------------------------------- the disclosure of E1345

def update_disclosure(lengths: Sequence[int], cal_line_steps_at_2m: Optional[int] = None) -> Dict[str, Any]:
    """E1345, disclosed beside the rate choice: E1338's exact cuts split each step that a calibration checkpoint falls
    inside, so the designated path to 3 million (cut at every checkpoint) reaches 2 million tokens after more
    optimiser updates than a reference path to 2 million on the same stream. lengths: the calibration stream's
    examples' token counts in order (its curriculum file's "tokens"). Returns both counts, their difference, and how
    many of the extra updates fall in the line's first 20 steps (the warm-up, line 192). Where the path's own record
    gives its update count at 2 million (CHECKPOINTS.json, line_steps of cut-2000000), it must agree."""
    cal = u87_curriculum.plan_phase(list(lengths), PATH_TOKENS, CHECKPOINTS)
    ref = u87_curriculum.plan_phase(list(lengths), INSTALLATION_POINT)
    cal_at_2m = cal.cut_step(INSTALLATION_POINT)
    ref_at_2m = len(ref.steps)
    boundary = cal.sequence_tokens * cal.batch_sequences
    split_ends = set(p for p in cal.cuts.values() if p % boundary)
    extra_in_warmup = sum(1 for i, (_a, b) in enumerate(cal.steps[:WARMUP_STEPS]) if b in split_ends)
    out = {'calibration path updates at 2 million': cal_at_2m, 'reference path updates at 2 million': ref_at_2m,
           'extra updates': cal_at_2m - ref_at_2m, 'extra updates within the warm-up': extra_in_warmup,
           'words': ('The designated path was cut exactly at each calibration checkpoint (E1338), so by 2 million '
                     'curriculum tokens it took %d optimiser updates where a study reference path on the same stream '
                     'takes %d, %d of the extra updates inside the warm-up; the calibration is read on capability '
                     'only and decides which rate the study uses (E1345).'
                     % (cal_at_2m, ref_at_2m, extra_in_warmup))}
    if cal_line_steps_at_2m is not None and cal_line_steps_at_2m != cal_at_2m:
        raise CalibrationError('the path\'s record gives %d updates at 2 million, and its plan %d'
                               % (cal_line_steps_at_2m, cal_at_2m))
    return out


def rate_line(family: str, state: Mapping[str, Any], disclosure: Optional[Mapping[str, Any]]) -> str:
    """The line the run prints for a family's rate choice, with E1345's disclosure beside it."""
    if state['state'] == 'chosen':
        head = '%s: rate %s chosen (line 194)' % (family, state['rate'])
    elif state['state'] == 'none':
        head = '%s: no rate meets both conditions of line 194; the unit stops and P15 is NOT EVALUABLE' % family
    else:
        head = '%s: rate %s to try next' % (family, state['rate'])
    return head if not disclosure else head + '. ' + disclosure['words']
