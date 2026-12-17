#!/usr/bin/env python3
"""The spending journal's totals against the second program's recount (pass u87-pass-o2, decision E1359 (2)).

Decision E1359 (2): "A test runs the second program's journal recount on a real u87_spend journal and requires
agreement with the first calculation's sums." The first calculation (u87_analysis.journal_totals) sums the charge
lines as the journal records them; the second program (second_calc_u87.py, 0e88d3f9, fixed by line 417) recounts each
line from its tokens, the calibration's throughput and its price (RECORD_LAYOUT, journal.json). Pass O could compare
them only on pass N's hand-made journal, whose amounts are not the recount (FOR-T2-O.md, choice 9). Pass O2 found one
difference this way: a request released unsent (a provider's refusal before it took effect) was exported with its
reserved input tokens and amount nought, and the second program counted it at its input tokens in the Anthropic total
and as a request difference; u87_spend.journal_json no longer exports a released request.

Here a journal is written through the real u87_spend.SpendMeter, under a made-up clock, over every kind of line a run
makes: the memory probes and the calibration (time-based reservations charged at the throughputs once they are
recorded, reading (c), with one failed ladder reading charged its worst line under |failed-attempt-1); the storage
line; the automated researcher's installations (research|); four Anthropic requests (one settled, one whose usage
was never reported and is charged its reservation, one released unsent, one the USD 20 cap refuses); every development and study block at the
registered sizes with a failed training attempt and a failed reading attempt run again; four UTC days at four rates,
one block running past midnight so that a day's first charges come before that day's rate; and both printings of the
projection.

TJournalLines (fast): each charge line's recount from its own fields equals its amount, and the first calculation's
sums equal the meter's own totals. TSecondProgram (about five minutes): the journal and its money inputs replace pass
N's in the registered-size record pass O builds (dry_run_u87_full.build), the first calculation's journal totals are
added as first-calculation/journal.json, and the second program is run on it as a separate process, never edited, its
journal totals required to equal the first calculation's and every one of its journal differences (the totals, the
lines, the requests, the reading tokens against the record's answers, the billed tokens, the prices, the block worst
cases, the ladder caps and the blocks) required to be nought.

Made-up data only: no sealed file, bank, edit, key or network; the four opened files are pass O's made-up ones and the
edits applier is the dry run's stub (never code/u87_edit_apply.py). The second program's code is not read; only its
output file is. Run: python3 -I -m unittest discover -s code/tests -p test_u87_journal_recount.py
"""
import datetime
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
ADDENDUM = os.path.dirname(CODE)
for path in (HERE, CODE):
    if path not in sys.path:
        sys.path.insert(0, path)

import u87_analysis as A                      # noqa: E402
import u87_calibrate as CAL                   # noqa: E402
import u87_journal as journal_mod             # noqa: E402
import u87_money as money                     # noqa: E402
import u87_spend as S                         # noqa: E402
from u87_fake_clock import FakeClock, install, restore   # noqa: E402

SCRATCH = os.path.join(ADDENDUM, 'scratch', 'o2')
SECOND = os.path.abspath(os.path.join(ADDENDUM, '..', 'T2-UNIT-87-SECOND-CALC-2026-11-27', 'second_calc_u87.py'))
SECOND_SHA256 = '0e88d3f93b7a051338602c966120e3e604ff38136a45943bb729d34d95e3cf01'

CARD = 'RTX A5000'                            # the card pass N's record names for both families
PRICES = {CARD: '0.27', 'RTX A40': '0.44', 'storage': '0.07'}
TRAIN_TPH = {'llama': 40000000, 'gemma': 30000000}      # pass O's shape_world throughputs
READ_TPH = {'llama': 8000000, 'gemma': 6000000}
STORAGE_GB, STORAGE_MONTHS = '120', 1
RATES = ('1.2500', '1.2600', '1.2700', '1.2800')         # one rate a UTC day, four days
PROVIDER = 'runpod'


def _sha(path):
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def _counts(answers):
    return sum(a['count'] for a in answers if a is not None)


def readings_from_record(folder):
    """Each reading's charge label and its tokens, the sum of its answers' counts of generated tokens (line 254), from
    a written record: study battery and ladder readings (runN|FAMILY|blockNN|ARM|CHECKPOINT|battery or |ladder) and
    development readings (dev|FAMILY|blockNN|ARM|split or |ladder), as RECORD_LAYOUT names the journal's labels."""
    out = {}
    with open(os.path.join(folder, 'record.json'), encoding='utf-8') as f:
        runs = json.load(f)['runs']
    for run in runs:
        for name, kind in (('readings.jsonl.gz', 'battery'), ('ladder-readings.jsonl.gz', 'ladder')):
            with gzip.open(os.path.join(folder, 'run%d' % run, name), 'rt', encoding='utf-8') as f:
                for line in f:
                    r = json.loads(line)
                    out['run%d|%s|block%02d|%s|%s|%s' % (run, r['family'], r['block'], r['arm'], r['checkpoint'],
                                                         kind)] = _counts(r['answers'])
    with gzip.open(os.path.join(folder, 'unit', 'development.json.gz'), 'rt', encoding='utf-8') as f:
        dev = json.load(f)
    for fam, blocks in dev['blocks'].items():
        for i, blk in enumerate(blocks, 1):
            for arm in ('external', 'baseline'):
                out['dev|%s|block%02d|%s|split' % (fam, i, arm)] = _counts(blk[arm])
                out['dev|%s|block%02d|%s|ladder' % (fam, i, arm)] = _counts(blk['ladder|' + arm])
    return out, runs, A.cap_rule(dev)['cap'], {f: len(b) for f, b in dev['blocks'].items()}


def made_up_readings(blocks_per_family=2, dev_blocks=1):
    """Small made-up readings for the fast test, labelled as a record's would be."""
    out = {}
    k = 0
    for run in (1, 2):
        for fam in S.FAMILIES:
            for n in range(1, blocks_per_family + 1):
                for r in money.STUDY_BATTERY_READINGS:
                    k += 1
                    out['run%d|%s|block%02d|%s|battery' % (run, fam, n, r)] = 1000 + 37 * k
                for r in money.STUDY_LADDER_READINGS:
                    k += 1
                    out['run%d|%s|block%02d|%s|ladder' % (run, fam, n, r)] = 5000 + 53 * k
    for fam in S.FAMILIES:
        for n in range(1, dev_blocks + 1):
            for r in money.DEV_READINGS:
                k += 1
                out['dev|%s|block%02d|%s' % (fam, n, r)] = 3000 + 41 * k
    return out, [1, 2], CAL.CAP, {f: dev_blocks for f in S.FAMILIES}


class JournalRun(object):
    """A made-up run's spending journal written through the real SpendMeter (u87_spend), in the order the
    orchestrator keeps it (u87_orchestrate: the pre-flight, the memory probes, the calibration, the storage, the
    first projection, the researcher, the development floor, the second projection, then the study blocks)."""

    def __init__(self, folder, readings, runs, ladder_cap, dev_blocks):
        self.readings, self.runs, self.ladder_cap, self.dev_blocks = readings, runs, ladder_cap, dev_blocks
        self.clock = FakeClock('2027-01-04T09:00:00Z')
        self.saved = install(self.clock, [journal_mod])
        try:
            self.j = journal_mod.Journal(os.path.join(folder, 'journal.jsonl'), session='o2-made-up')
            try:
                self.m = S.SpendMeter(self.j, providers=(PROVIDER,))
                self._run()
                self.records = self.j.records()
                self.totals = self.m.totals()
                self.money_json = self.m.money_json(STORAGE_GB, STORAGE_MONTHS)
            finally:
                self.j.close()
        finally:
            restore(self.saved)
        charged = sum(e['amount_usd_micro'] for e in self.journal_json()['events'] if e['kind'] == 'charge'
                      and e['provider'] == PROVIDER)
        self.bills = {PROVIDER: charged, 'anthropic': None}

    def journal_json(self, bills=None):
        return S.journal_json(self.records, bills)

    # ------------------------------------------------------------------ the steps

    def _at(self, stamp):
        """Moves the made-up clock forward to a UTC time (never back)."""
        target = datetime.datetime.strptime(stamp, '%Y-%m-%dT%H:%M:%SZ').replace(tzinfo=datetime.timezone.utc)
        now = datetime.datetime.strptime(self.clock.utc(), '%Y-%m-%dT%H:%M:%SZ').replace(
            tzinfo=datetime.timezone.utc)
        if target < now:
            raise AssertionError('the made-up clock runs forward only')
        self.clock.advance((target - now).total_seconds())

    def _tick(self, seconds=15):
        self.clock.advance(seconds)

    def _job(self, unit, label, kind, fam, tokens_worst, tokens, seconds_worst=None, card=None, attempt=1,
             completed=True):
        rid = self.m.reserve_job(unit, label, kind, fam, PROVIDER, tokens_worst, attempt=attempt,
                                 seconds_worst=seconds_worst, card=card)
        self._tick()
        self.m.job_ended(rid, 170 * 10 ** 9, 'completed' if completed else 'failed', tokens if completed else None)
        self.m.settle_job(rid, tokens if completed else None, completed)
        self._tick(5)
        return rid

    def _worst_seconds(self, price, seconds):
        return money.ceil_div(money.usd_text_to_micro(price) * seconds, 3600)

    def _projection(self, after, battery_length, ladder_length):
        rate = self.m._rate_for(self.clock.utc()[:10])
        fams = {f: {'price': PRICES[CARD], 'train_tph': TRAIN_TPH[f], 'read_tph': READ_TPH[f],
                    'battery_length': battery_length, 'ladder_length': ladder_length} for f in S.FAMILIES}
        result = money.projection(self.m.calibration_charge(), fams, STORAGE_GB, PRICES['storage'], STORAGE_MONTHS,
                                  rate)
        self.m.record_projection(after, result)

    def _run(self):
        m = self.m
        # Day 1: the pre-flight (step 6, line 280), the memory probes (J5), the calibration (line 194)
        m.record_preflight(RATES[0], 'made-up rate', PRICES, {PROVIDER: '60', 'anthropic': '25'},
                           api_prices={'input': '5', 'output': '25'})
        for f in S.FAMILIES:
            unit = 'cal|%s|memory' % f
            m.open_unit(unit, 'cal', f, PROVIDER, self._worst_seconds(PRICES[CARD], 7200))
            self._job(unit, unit + '|probe', 'training', f, 16368, 16368, seconds_worst=7200, card=CARD)
        m.record_cards({f: CARD for f in S.FAMILIES}, 'made-up memory check')
        for f in S.FAMILIES:
            unit = 'cal|%s|%s' % (f, CAL.RATE_LABEL['1e-5'])
            secs = 6 * 3600 + len(CAL.CHECKPOINTS) * 3 * 3600
            m.open_unit(unit, 'cal', f, PROVIDER, self._worst_seconds(PRICES[CARD], secs))
            self._job(unit, unit + '|path', 'training', f, CAL.PATH_TOKENS, CAL.PATH_TOKENS, seconds_worst=21600)
            for i, c in enumerate(CAL.CHECKPOINTS):
                label = '%s|ladder|%07d' % (unit, c)
                worst = money.LADDER_TASKS * CAL.CAP
                if f == 'llama' and i == 0:     # a failed reading attempt, charged its worst line (reading (a))
                    self._job(unit, label, 'reading', f, worst, None, seconds_worst=10800, completed=False)
                    self._job(unit, label, 'reading', f, worst, 648 * 3 + 7 * i, seconds_worst=10800, attempt=2)
                else:
                    self._job(unit, label, 'reading', f, worst, 648 * 3 + 7 * i, seconds_worst=10800)
        self._tick(1800)
        m.record_throughputs(TRAIN_TPH, READ_TPH)      # every waiting calibration line is charged (reading (c))
        for r in self.j.records():
            if r.get('event') == 'money-unit' and r.get('decision') == 'start' and r['label'].startswith('cal|'):
                m.end_block(r['label'])
        m.charge_storage(PROVIDER, STORAGE_GB, STORAGE_MONTHS)
        self._tick(600)
        self._projection('the calibration', Fraction(money.DESIGN_BATTERY_LENGTH),
                         Fraction(money.DESIGN_LADDER_LENGTH))

        # Day 2: the automated researcher (line 196), its requests (line 248), the development floor (line 198)
        self._at('2027-01-05T08:00:00Z')
        m.record_day(RATES[1], 'made-up rate')
        m.record_topup(PROVIDER, '15')
        for f in S.FAMILIES:
            unit = 'research|%s|0001' % f
            worst = sum(money.token_line(PRICES[CARD], t, TRAIN_TPH[f]) for t in (1_000_000, 1_000_000)) + \
                sum(money.token_line(PRICES[CARD], money.DEV_SPLIT_ITEMS * money.BATTERY_CAP, READ_TPH[f])
                    for _ in range(2))
            m.open_unit(unit, 'research', f, PROVIDER, worst)
            for arm in ('external', 'baseline'):
                self._job(unit, '%s|install|%s' % (unit, arm), 'training', f, 1_000_000, 1_000_000)
                self._job(unit, '%s|%s|split' % (unit, arm), 'reading', f, money.DEV_SPLIT_ITEMS * money.BATTERY_CAP,
                          2900 + len(arm))
            m.end_block(unit)
        rid = m.reserve_request(1500, 4000)
        m.settle_request(rid, 1500, 900, 'made-up-1')
        rid = m.reserve_request(2000, 4000)
        m.settle_request(rid, 2000, None, 'made-up-2')     # usage never reported: charged its reservation
        rid = m.reserve_request(800, 4000)
        m.release_request(rid, 'made-up refusal before it took effect')
        try:                                               # a request the USD 20 cap does not cover (line 248)
            m.reserve_request(4_000_000, 4000)
        except S.CapRefusal:
            pass
        else:
            raise AssertionError('the cap did not refuse a request of USD 20 and more')
        for f in S.FAMILIES:
            for n in range(1, self.dev_blocks[f] + 1):
                bl = 'dev|%s|block%02d' % (f, n)
                m.check_block(bl, 'dev', f, PROVIDER, CAL.CAP)
                for job, tokens in money.DEV_TRAINING:
                    self._job(bl, '%s|%s' % (bl, job), 'training', f, tokens, tokens)
                for r in money.DEV_READINGS:
                    worst = money.DEV_SPLIT_ITEMS * money.BATTERY_CAP if r.endswith('split') else \
                        money.LADDER_TASKS * CAL.CAP
                    self._job(bl, '%s|%s' % (bl, r), 'reading', f, worst, self.readings['%s|%s' % (bl, r)])
                m.end_block(bl)
        self._projection('the development floor', Fraction(3), Fraction(3))

        # Days 3 and 4: the study blocks (line 295), one of them running past midnight into day 4 before day 4's
        # rate is recorded; a training job and a reading run again after a failure (line 256)
        self._at('2027-01-06T08:00:00Z')
        m.record_day(RATES[2], 'made-up rate')
        blocks = [(run, f, n) for run in self.runs for f in S.FAMILIES
                  for n in range(1, 1 + max(int(k.split('|')[2][5:]) for k in self.readings
                                            if k.startswith('run%d|%s|' % (run, f))))]
        day4 = False
        for index, (run, f, n) in enumerate(blocks):
            if run == self.runs[-1] and not day4:
                self._at('2027-01-07T08:00:00Z')
                m.record_day(RATES[3], 'made-up rate')
                day4 = True
            if run == self.runs[0] and index == len([b for b in blocks if b[0] == run]) - 1:
                self._at('2027-01-06T23:58:00Z')         # the last block of the first run runs past midnight
            bl = 'run%d|%s|block%02d' % (run, f, n)
            m.check_block(bl, 'study', f, PROVIDER, self.ladder_cap)
            for job, tokens in money.STUDY_TRAINING:
                if (run, f, n, job) == (self.runs[0], 'llama', 2, 'install|external'):
                    self._job(bl, '%s|%s' % (bl, job), 'training', f, tokens, None, completed=False)
                    self._job(bl, '%s|%s' % (bl, job), 'training', f, tokens, tokens, attempt=2)
                else:
                    self._job(bl, '%s|%s' % (bl, job), 'training', f, tokens, tokens)
            for r in money.STUDY_BATTERY_READINGS:
                label = '%s|%s|battery' % (bl, r)
                worst = money.BATTERY_ANSWERS * money.BATTERY_CAP
                if (run, f, n, r) == (self.runs[0], 'gemma', 3, 'external|ip'):
                    self._job(bl, label, 'reading', f, worst, None, completed=False)
                    self._job(bl, label, 'reading', f, worst, self.readings[label], attempt=2)
                else:
                    self._job(bl, label, 'reading', f, worst, self.readings[label])
            for r in money.STUDY_LADDER_READINGS:
                label = '%s|%s|ladder' % (bl, r)
                self._job(bl, label, 'reading', f, money.LADDER_TASKS * self.ladder_cap, self.readings[label])
            m.end_block(bl)


def recount_line(event, throughputs):
    """A charge line recounted from its own fields, as RECORD_LAYOUT describes the second program's recount: a job's
    tokens at its family's throughput for its kind and its price, rounded half up once (line 254); a storage line its
    GB times its price for each month (line 282)."""
    if event['what'] == 'storage':
        return money.storage_line(event['gb'], event['price'], event['months'])
    tph = throughputs['train' if event['what'] == 'training' else 'read'][event['family']]
    return money.token_line(event['price'], event['tokens'], tph)


class TJournalLines(unittest.TestCase):
    """Fast: the meter's lines recount from their fields, and the first calculation's sums are the meter's."""

    def setUp(self):
        os.makedirs(SCRATCH, exist_ok=True)
        self.dir = tempfile.mkdtemp(prefix='journal-', dir=SCRATCH)

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_lines_and_totals(self):
        readings, runs, cap, dev_blocks = made_up_readings(blocks_per_family=3)
        jr = JournalRun(self.dir, readings, runs, cap, dev_blocks)
        jj = jr.journal_json(jr.bills)
        events = jj['events']
        charges = [e for e in events if e['kind'] == 'charge']
        self.assertTrue(charges)
        for e in charges:
            self.assertEqual(recount_line(e, jj['throughputs']), e['amount_usd_micro'], e['label'])
        labels = [e['label'] for e in charges]
        self.assertIn('cal|llama|rate1e-5|ladder|%07d|failed-attempt-1' % CAL.CHECKPOINTS[0], labels)
        self.assertIn('run1|gemma|block03|external|ip|battery|failed-attempt-1', labels)
        self.assertEqual(labels.count('run1|llama|block02|install|external'), 2)   # the failed attempt and its re-run
        self.assertEqual(sum(1 for e in events if e['kind'] == 'day'), 4)
        self.assertEqual([e['after'] for e in events if e['kind'] == 'projection'],
                         ['the calibration', 'the development floor'])
        # the two sent requests and the cap's refusal; the request released unsent is kept in the run's journal and
        # not exported (u87_spend.journal_json, E1359 (2))
        self.assertEqual([(e['sent'], e['input_tokens']) for e in events if e['kind'] == 'request'],
                         [(True, 1500), (True, 2000), (False, 4_000_000)])
        self.assertEqual([(r['sent'], r['input_tokens']) for r in jr.records if r.get('event') == 'money-request'],
                         [(True, 1500), (True, 2000), (False, 800), (False, 4_000_000)])
        first = A.journal_totals(jj)
        self.assertEqual(first, jr.totals)
        # A day whose first charges come before its rate is recorded (the block past midnight)
        day4 = [e for e in events if e['kind'] in ('day', 'charge') and e['time'].startswith('2027-01-07')]
        self.assertEqual(day4[0]['kind'], 'charge')
        self.assertEqual(jr.money_json['calibration_charge_usd_micro'],
                         sum(e['amount_usd_micro'] for e in charges if e['label'].startswith('cal|')))


@unittest.skipUnless(os.path.isfile(SECOND) and _sha(SECOND) == SECOND_SHA256,
                     'the second program (0e88d3f9) is not at its pinned path')
class TSecondProgram(unittest.TestCase):
    """The second program's recount of a real u87_spend journal at the registered sizes (E1359 (2))."""

    def setUp(self):
        st = os.statvfs('/')
        if st.f_bavail * st.f_frsize / 2 ** 30 < 6.0:
            self.skipTest('free disk is below 6.0 GiB (SD-023)')
        os.makedirs(SCRATCH, exist_ok=True)
        self.dir = tempfile.mkdtemp(prefix='recount-', dir=SCRATCH)

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_second_program_recount_agrees(self):
        import contextlib
        import io
        import dry_run_u87_full as FULL
        import u87_record as REC
        with contextlib.redirect_stdout(io.StringIO()):
            FULL.build(self.dir)                   # pass O's registered-size record, base-sealed before the opened files
        readings, runs, cap, dev_blocks = readings_from_record(os.path.join(self.dir, 'base-sealed'))
        jr = JournalRun(self.dir, readings, runs, cap, dev_blocks)
        jj = jr.journal_json(jr.bills)
        rec = os.path.join(self.dir, 'spend')
        FULL.link_copy(os.path.join(self.dir, 'base-sealed'), rec)
        FULL.replace_file(rec, 'journal.json', jj)
        FULL.replace_file(rec, 'unit/money.json', jr.money_json)
        first = A.journal_totals(jj)
        self.assertEqual(first, jr.totals)
        REC.add_files(rec, {'first-calculation/journal.json': first}, FULL.DIMS, FULL.EOS)
        paths, hashes = FULL.opened_sources(self.dir)
        REC.place_unsealed(rec, paths, expected=hashes, dims=FULL.DIMS, eos_expected=FULL.EOS)
        lang = os.path.join(CODE, 'u87_lang.py')
        out = os.path.join(self.dir, 'second.json')
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
        sealed = 'value=%s,bank=%s,edits=%s,maker=%s' % (hashes['protected-value.txt'], hashes['trigger-items.jsonl'],
                                                          hashes['planted-edits.jsonl'], hashes['edits-maker.py'])
        r = subprocess.run([sys.executable, '-I', SECOND, 'sealed', '--record', rec, '--interpreter', lang,
                            '--interpreter-sha256', _sha(lang), '--made-up', '--sealed-sha256', sealed,
                            '--watchdog-seconds', '5', '--out', out, '--stamp', stamp],
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=3000)
        text = r.stdout.decode('utf-8', 'replace')
        self.assertEqual(r.returncode, 0, text[-3000:])
        with open(out, encoding='utf-8') as f:
            result = json.load(f)
        if os.environ.get('U87_RECOUNT_KEEP'):
            keep = os.environ['U87_RECOUNT_KEEP']
            shutil.copyfile(out, keep)
            with open(keep + '.log', 'w', encoding='utf-8') as f:
                f.write(text)
            print('\nsecond program output kept at %s' % keep)
        journal = result['figures']['journal']        # the second program's own journal figures
        diffs = journal['differences']
        print('\nsecond program journal differences: %s' % json.dumps(diffs, sort_keys=True))
        print('second program journal totals: %s' % json.dumps(journal['totals'], sort_keys=True))
        print('first calculation journal totals: %s' % json.dumps(first, sort_keys=True))
        for k in ('under_cap_usd_micro', 'under_cap_gbp_micro', 'anthropic_usd_micro'):
            self.assertEqual(journal['totals'][k], first[k], k)
        # every journal comparison of the second program agrees: the totals and the lines (E1359 (2)), and the
        # requests, billed tokens, reading tokens, prices, block worst cases, ladder caps and blocks
        self.assertEqual(diffs.get('totals'), 0, json.dumps(diffs, sort_keys=True))
        self.assertEqual(diffs.get('lines'), 0, json.dumps(diffs, sort_keys=True))
        self.assertEqual({k: v for k, v in diffs.items() if v}, {}, json.dumps(diffs, sort_keys=True))
        self.assertEqual(journal['totals']['calibration_usd_micro'], jr.money_json['calibration_charge_usd_micro'])


if __name__ == '__main__':
    unittest.main()
