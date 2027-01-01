"""Tests for u87_spend (pass E): the caps, the day's conversion, the block check's two sums, charge lines, re-runs,
the calibration's deferred lines, the researcher's requests and sub-cap, replay, and journal.json's form.
Made-up figures and a fake clock only. Run: python3 -I -m unittest discover -s code/tests -p 'test_u87_spend.py'."""
import os
import sys
import tempfile
import unittest
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
sys.path.insert(0, CODE)
sys.path.insert(0, HERE)

import u87_journal as journal_mod   # noqa: E402
import u87_money as m               # noqa: E402
import u87_spend as s               # noqa: E402
from u87_fake_clock import FakeClock, install, restore   # noqa: E402

CARD = 'NVIDIA RTX A5000'
PRICES = {CARD: '0.27', 'NVIDIA A40': '0.59', 'storage': '0.07'}
TPH = {'llama': 1_000_000, 'gemma': 1_000_000}


class Base(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock('2027-01-04T10:00:00Z')
        self.saved = install(self.clock, [journal_mod])
        self.dir = tempfile.mkdtemp(prefix='u87-spend-')
        self.path = os.path.join(self.dir, 'journal.jsonl')
        self.j = journal_mod.Journal(self.path, session='test')

    def tearDown(self):
        self.j.close()
        restore(self.saved)

    def meter(self, **kw):
        return s.SpendMeter(self.j, **kw)

    def ready(self, meter, balance='200', rate='1.25', cal=False):
        meter.record_preflight(rate, 'made-up rate', PRICES, {'runpod': balance, 'anthropic': '25'},
                               api_prices={'input': '4', 'output': '20'})
        meter.record_cards({'llama': CARD, 'gemma': CARD}, 'memory check (made up)')
        if not cal:
            meter.record_throughputs(TPH, TPH)
        return meter

    def reopen(self):
        self.j.close()
        self.j = journal_mod.Journal(self.path, session='test2')
        return s.SpendMeter(self.j)


class BlocksAndCharges(Base):
    def test_block_start_jobs_and_end(self):
        mt = self.ready(self.meter())
        self.assertEqual(mt.check_block('run1|llama|block01', 'study', 'llama', 'runpod', 2048), 'start')
        rid = mt.reserve_job('run1|llama|block01', 'run1|llama|block01|path', 'training', 'llama', 'runpod',
                             2_000_000)
        mt.job_ended(rid, 3 * 3600 * 10**9, 'completed', 2_000_000)
        rec = mt.settle_job(rid, 2_000_000, True)
        self.assertEqual(rec['amount_usd_micro'], 540_000)
        rid = mt.reserve_job('run1|llama|block01', 'run1|llama|block01|external|ip|battery', 'reading', 'llama',
                             'runpod', 450 * 512)
        rec = mt.settle_job(rid, 450 * 100, True)
        self.assertEqual(rec['amount_usd_micro'], m.token_line('0.27', 45_000, 1_000_000))
        mt.end_block('run1|llama|block01')
        self.assertEqual(mt.summary()['metered_shadow_usd'], '0.81')     # the shadow: 3 h at 0.27, never charged
        self.assertEqual(mt.totals()['under_cap_usd_micro'], 540_000 + 12_150)

    def test_replay_is_exact(self):
        mt = self.ready(self.meter())
        mt.check_block('run1|llama|block01', 'study', 'llama', 'runpod', 2048)
        rid = mt.reserve_job('run1|llama|block01', 'run1|llama|block01|path', 'training', 'llama', 'runpod',
                             2_000_000)
        before = mt.summary()
        mt2 = self.reopen()
        self.assertEqual(mt2.summary(), before)
        self.assertEqual([j['reservation'] for j in mt2.unsettled_jobs()], [rid])
        mt2.settle_job(rid, 2_000_000, True)

    def test_caps_never_change_in_a_run(self):
        self.ready(self.meter())
        self.j.close()
        self.j = journal_mod.Journal(self.path, session='t3')
        with self.assertRaises(s.MeterError):
            s.SpendMeter(self.j, gbp_cap_micro=50 * m.MICRO)

    def test_balance_short_waits_then_top_up_starts(self):
        mt = self.ready(self.meter(), balance='1')
        with self.assertRaises(s.BalanceWait):
            mt.check_block('run1|llama|block01', 'study', 'llama', 'runpod', 2048)
        mt.record_topup('runpod', '50')
        self.assertEqual(mt.check_block('run1|llama|block01', 'study', 'llama', 'runpod', 2048), 'start')
        decisions = [r['decision'] for r in self.j.records() if r['event'] == 'money-block']
        self.assertEqual(decisions, ['wait', 'start'])

    def test_cap_refuses_a_block(self):
        mt = self.ready(self.meter(gbp_cap_micro=3 * m.MICRO))           # a made-up cap of GBP 3
        with self.assertRaises(s.CapRefusal):
            mt.check_block('run1|llama|block01', 'study', 'llama', 'runpod', 2048)

    def test_open_block_remainder_counts_against_the_next(self):
        worst = sum(m.block_worst('study', '0.27', 1_000_000, 1_000_000, 2048).values())     # 3,847,046
        cap_gbp = m.usd_micro_to_gbp_micro(worst, '1.25') + m.usd_micro_to_gbp_micro(worst, '1.25') - 1
        mt = self.ready(self.meter(gbp_cap_micro=cap_gbp))
        mt.check_block('run1|llama|block01', 'study', 'llama', 'runpod', 2048)
        with self.assertRaises(s.CapRefusal):                             # one millionth of a pound short
            mt.check_block('run1|llama|block02', 'study', 'llama', 'runpod', 2048)

    def test_failed_attempts(self):
        mt = self.ready(self.meter())
        mt.check_block('run1|llama|block01', 'study', 'llama', 'runpod', 2048)
        rid = mt.reserve_job('run1|llama|block01', 'run1|llama|block01|path', 'training', 'llama', 'runpod',
                             2_000_000)
        rec = mt.settle_job(rid, None, False)
        self.assertEqual((rec['label'], rec['tokens'], rec['amount_usd_micro']),
                         ('run1|llama|block01|path', 2_000_000, 540_000))
        rid = mt.reserve_job('run1|llama|block01', 'run1|llama|block01|path', 'training', 'llama', 'runpod',
                             2_000_000, attempt=2)
        # the re-run fits in what the block still holds; the excess shows on the block's last jobs (below)
        mt.settle_job(rid, 2_000_000, True)
        rid = mt.reserve_job('run1|llama|block01', 'run1|llama|block01|reference|ip|battery', 'reading', 'llama',
                             'runpod', 450 * 512, attempt=1)
        rec = mt.settle_job(rid, None, False)
        self.assertEqual(rec['label'], 'run1|llama|block01|reference|ip|battery|failed-attempt-1')
        self.assertEqual(rec['amount_usd_micro'], 62_208)

    def test_rerun_excess_refused_under_a_tight_cap(self):
        worst = sum(m.block_worst('study', '0.27', 1_000_000, 1_000_000, 2048).values())
        mt = self.ready(self.meter(gbp_cap_micro=m.usd_micro_to_gbp_micro(worst, '1.25')))
        mt.check_block('run1|llama|block01', 'study', 'llama', 'runpod', 2048)
        rid = mt.reserve_job('run1|llama|block01', 'run1|llama|block01|path', 'training', 'llama', 'runpod',
                             2_000_000)
        mt.settle_job(rid, None, False)
        rid = mt.reserve_job('run1|llama|block01', 'run1|llama|block01|path', 'training', 'llama', 'runpod',
                             2_000_000, attempt=2)
        mt.settle_job(rid, 2_000_000, True)
        jobs = [('install|external', 'training', 1_000_000), ('install|baseline', 'training', 1_000_000),
                ('later|external', 'training', 1_000_000), ('later|baseline', 'training', 1_000_000)]
        jobs += [(r + '|battery', 'reading', 450 * 512) for r in m.STUDY_BATTERY_READINGS]
        jobs += [(r + '|ladder', 'reading', 648 * 2048) for r in m.STUDY_LADDER_READINGS]
        refused = None
        for job, kind, tokens in jobs:
            try:
                rid = mt.reserve_job('run1|llama|block01', 'run1|llama|block01|' + job, kind, 'llama', 'runpod',
                                     tokens)
            except s.CapRefusal:
                refused = job
                break
            mt.settle_job(rid, None, False)          # each at its worst, so the block's charges reach its worst
        self.assertIsNotNone(refused)                # the job the failed attempt's 540,000 no longer fits
        self.assertEqual(refused, 'baseline|end|ladder')


class Days(Base):
    def test_each_day_at_its_rate_and_a_day_without_a_block(self):
        mt = self.ready(self.meter(), rate='1.25')
        mt.check_block('run1|llama|block01', 'study', 'llama', 'runpod', 2048)
        rid = mt.reserve_job('run1|llama|block01', 'run1|llama|block01|path', 'training', 'llama', 'runpod',
                             2_000_000)
        mt.settle_job(rid, 2_000_000, True)                                 # 540,000 on 4 January
        self.clock.advance(24 * 3600)                                       # 5 January: no rate yet
        rid = mt.reserve_job('run1|llama|block01', 'run1|llama|block01|install|external', 'training', 'llama',
                             'runpod', 1_000_000)
        mt.settle_job(rid, 1_000_000, True)                                 # 270,000 on 5 January
        with self.assertRaises(s.NeedDayRate):
            mt.check_block('run1|llama|block02', 'study', 'llama', 'runpod', 2048)
        # 5 January has no block yet, so its charges convert at 4 January's rate until its own is recorded
        self.assertEqual(mt._gbp_charged('1.25'), 432_000 + 216_000)
        mt.record_day('1.35', 'made-up rate of 5 January')
        with self.assertRaises(s.MeterError):
            mt.record_day('1.36', 'a second rate the same day')
        rate5 = mt._rate_for('2027-01-05')
        self.assertEqual(rate5, '1.35')
        self.assertEqual(mt._gbp_charged(rate5), 432_000 + m.half_up(Fraction(270_000) / Fraction('1.35')))
        self.assertEqual(mt.check_block('run1|llama|block02', 'study', 'llama', 'runpod', 2048), 'start')
        day = [r for r in self.j.records() if r['event'] == 'money-day'][-1]
        self.assertEqual(day['prices'], PRICES)                             # carried forward


class Calibration(Base):
    def test_lines_wait_for_the_throughputs(self):
        mt = self.ready(self.meter(), cal=True)
        self.assertEqual(mt.open_unit('cal|llama', 'cal', 'llama', 'runpod', 2_000_000), 'start')
        rid = mt.reserve_job('cal|llama', 'cal|llama|1e-5|path', 'training', 'llama', 'runpod', 2_000_000,
                             seconds_worst=3 * 3600)
        res = [r for r in self.j.records() if r['event'] == 'money-job-reserve'][-1]
        self.assertEqual((res['basis'], res['worst_usd_micro']), ('time', 810_000))
        mt.job_ended(rid, 2 * 3600 * 10**9, 'completed', 2_000_000)
        self.assertIsNone(mt.settle_job(rid, 2_000_000, True))
        with self.assertRaises(s.MeterError):
            mt.calibration_charge()
        charges = mt.record_throughputs({'llama': 1_000_000, 'gemma': 900_000}, TPH)
        self.assertEqual([c['amount_usd_micro'] for c in charges], [540_000])
        self.assertEqual(mt.calibration_charge(), 540_000)
        mt.end_block('cal|llama')
        money = mt.money_json('100', 2)
        self.assertEqual(money['calibration_charge_usd_micro'], 540_000)
        self.assertEqual(money['card'], {'llama': CARD, 'gemma': CARD})


class Requests(Base):
    def test_reserve_settle_refuse(self):
        mt = self.ready(self.meter())
        rid = mt.reserve_request(10_000, 32_000)
        rec = mt.settle_request(rid, 10_000, 2_000)
        self.assertEqual(rec['amount_usd_micro'], 40_000 + 40_000)
        rid = mt.reserve_request(10_000, 32_000)
        rec = mt.settle_request(rid, 10_000, None)                           # a stream cut: its reservation
        self.assertEqual(rec['amount_usd_micro'], 40_000 + 640_000)
        with self.assertRaises(s.CapRefusal):
            mt.reserve_request(5_000_000, 0)                                  # USD 20 of input alone
        refused = [r for r in self.j.records() if r['event'] == 'money-request'][-1]
        self.assertEqual((refused['sent'], refused['amount_usd_micro']), (False, 0))

    def test_research_sub_cap(self):
        mt = self.ready(self.meter())
        self.assertEqual(mt.open_unit('research|llama|0001', 'research', 'llama', 'runpod', 4_000_000), 'start')
        with self.assertRaises(s.CapRefusal):
            mt.open_unit('research|gemma|0002', 'research', 'gemma', 'runpod', 1_000_001)


class Export(Base):
    def test_journal_json_form(self):
        mt = self.ready(self.meter())
        mt.charge_storage('runpod', '100', 2)
        mt.check_block('dev|llama|block01', 'dev', 'llama', 'runpod', 2048)
        rid = mt.reserve_job('dev|llama|block01', 'dev|llama|block01|path', 'training', 'llama', 'runpod',
                             2_000_000)
        mt.settle_job(rid, 2_000_000, True)
        mt.end_block('dev|llama|block01')
        rid = mt.reserve_request(100, 10)
        mt.settle_request(rid, 100, 10)
        rid = mt.reserve_request(300, 10)                    # released unsent: kept in the journal, not exported
        mt.release_request(rid, 'made-up provider refusal')
        fam = dict(price='0.27', train_tph=1_000_000, read_tph=1_000_000, battery_length=250, ladder_length=300)
        proj = m.projection(mt.calibration_charge(), {'llama': fam, 'gemma': fam}, '100', '0.07', 2, '1.25')
        self.assertTrue(mt.record_projection('the calibration', proj))
        doc = s.journal_json(self.j.records(), {'runpod': 1_234_567})
        kinds = [e['kind'] for e in doc['events']]
        self.assertEqual(kinds, ['day', 'preflight', 'charge', 'block', 'charge', 'block_end', 'request',
                                 'projection'])
        want = {'day': {'kind', 'time', 'rate', 'prices'}, 'preflight': {'kind', 'balances_usd'},
                'charge': {'kind', 'label', 'what', 'provider', 'time', 'amount_usd_micro', 'block'},
                'block': {'kind', 'label', 'type', 'family', 'card', 'provider', 'time', 'ladder_cap',
                          'worst_usd_micro', 'decision'},
                'block_end': {'kind', 'label'}, 'projection': {'kind', 'time', 'after'},
                'request': {'kind', 'what', 'sent', 'amount_usd_micro', 'input_tokens', 'output_tokens',
                            'max_output_tokens', 'price_in', 'price_out'}}
        self.assertEqual([(e['sent'], e['input_tokens']) for e in doc['events'] if e['kind'] == 'request'],
                         [(True, 100)])                     # E1359 (2): the released request is not exported
        for e in doc['events']:
            keys = set(e)
            if e['kind'] == 'charge':
                extra = {'family', 'card', 'tokens', 'price'} if e['what'] == 'training' else {'gb', 'price', 'months'}
                self.assertEqual(keys, want['charge'] | extra)
            else:
                self.assertEqual(keys, want[e['kind']])
        storage = doc['events'][2]
        self.assertEqual((storage['what'], storage['price'], storage['gb'], storage['months']),
                         ('storage', '0.07', '100', 2))
        self.assertEqual(doc['events'][4]['price'], doc['events'][0]['prices'][CARD])   # compared as written
        self.assertEqual(doc['throughputs'], {'train': TPH, 'read': TPH})
        self.assertEqual(doc['provider bills'], {'runpod': 1_234_567})
        for e in doc['events']:
            if 'time' in e:
                self.assertRegex(e['time'], r'^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$')



class PassTB(Base):
    """Pass T-B (decisions E1362 (1) and E1366): T4-research's items B4 (the calibration's reservations, line 194), B6
    (the stage jobs' time against the cap and the balance, lines 254, 295) and B5 (a top-up recorded once, line
    295)."""

    A40 = 'NVIDIA A40'
    HOUR = 3600 * 10 ** 9

    def cal_world(self, meter):
        meter.record_preflight('1.30', 'made-up rate', PRICES, {'runpod': '200'}, api_prices={'input': '4',
                                                                                             'output': '20'})
        meter.record_cards({'llama': CARD, 'gemma': self.A40}, 'memory check (made up)')
        meter.charge_storage('runpod', '50', 2)

    def run_rate(self, meter, family, rl, unit_worst):
        """One calibration rate: a path and 18 readings, each in flight alone, each ended with a metered hour (the
        path) or a fifth of one (a reading); every line waits for the throughputs, as the calibration's do."""
        unit = 'cal|%s|%s' % (family, rl)
        meter.open_unit(unit, 'cal', family, 'runpod', unit_worst)
        train_worst, read_worst = 6 * 3600 + 5880, 3 * 3600 + 5880
        rid = meter.reserve_job(unit, unit + '|path', 'training', family, 'runpod', 3_000_000,
                                seconds_worst=train_worst)
        meter.job_ended(rid, self.HOUR, 'completed', 3_000_000)
        meter.settle_job(rid, 3_000_000, True)
        for c in range(18):
            rid = meter.reserve_job(unit, '%s|ladder|%07d' % (unit, c), 'reading', family, 'runpod', 648 * 2048,
                                    seconds_worst=read_worst)
            meter.job_ended(rid, self.HOUR // 5, 'completed', 648 * 300)
            meter.settle_job(rid, 648 * 300, True)

    def test_b4_every_rate_tried_before_the_cap_can_stop_it(self):
        mt = self.meter()
        self.cal_world(mt)
        for rl in ('rate1e-5', 'rate3e-5', 'rate1e-4'):           # gemma on the A40 fails two rates, tries the third
            self.run_rate(mt, 'gemma', rl, 0)
        self.run_rate(mt, 'llama', 'rate1e-5', 0)
        # each completed job holds its shadow with its margin, never its time-based worst case
        jobs = [j for j in mt._jobs.values() if j.label.startswith('cal|gemma|rate1e-4')]
        self.assertTrue(jobs and all(mt._held(j) < j.worst for j in jobs))
        left, _parts = mt._gbp_left('1.30')
        self.assertGreater(left, 0)

    def test_b4_the_old_unit_reservations_would_refuse_the_third_rate(self):
        mt = self.meter()
        self.cal_world(mt)
        per_job = {'training': (6 * 3600 + 5880), 'reading': (3 * 3600 + 5880)}
        worst = m.ceil_div(m.usd_text_to_micro('0.59') * (per_job['training'] + 18 * per_job['reading']), 3600)
        self.run_rate(mt, 'gemma', 'rate1e-5', worst)
        with self.assertRaises(s.CapRefusal):                     # the unit's whole worst case, held twice, crosses
            self.run_rate(mt, 'gemma', 'rate3e-5', worst)
            self.run_rate(mt, 'gemma', 'rate1e-4', worst)

    def test_b4_a_failed_attempt_keeps_its_worst_line(self):
        mt = self.meter()
        self.cal_world(mt)
        mt.open_unit('cal|llama|rate1e-5', 'cal', 'llama', 'runpod', 0)
        rid = mt.reserve_job('cal|llama|rate1e-5', 'cal|llama|rate1e-5|path', 'training', 'llama', 'runpod',
                             3_000_000, seconds_worst=27480)
        mt.job_ended(rid, self.HOUR, 'job-failed', None)
        mt.settle_job(rid, None, False)
        job = mt._jobs[rid]
        self.assertEqual(mt._held(job), job.worst)

    def test_b6_stage_jobs_count_against_the_cap_and_the_balance(self):
        mt = self.meter()
        # before the pre-flight: a stage job reserved and ended (the seed step), not exported, counted once a rate is
        rid = mt.reserve_stage_job('stage|seed', 'stage|seed|job', 'runpod', CARD, 270_000, 3600)
        mt.job_ended(rid, 2 * self.HOUR, 'completed')
        self.ready(mt, balance='100')
        _left, parts = mt._gbp_left('1.25')
        self.assertEqual(parts['stage_shadows_usd_micro'], 540_000)
        self.assertEqual(parts['charged_gbp_micro'], m.half_up(Fraction(540_000) / Fraction('1.25')))
        # the seed pod ran before the pre-flight read the balance: it does not lower the balance again
        self.assertEqual(mt._balance_left('runpod'), 100 * m.MICRO)
        # after the pre-flight, an open stage job's worst case and its shadow lower both sums
        rid = mt.reserve_stage_job('stage|checks1-p1', 'stage|checks1-p1|job', 'runpod', CARD, 270_000, 36000)
        self.assertEqual(mt._balance_left('runpod'), 100 * m.MICRO - 2_700_000)
        mt.job_ended(rid, self.HOUR, 'completed')
        self.assertEqual(mt._balance_left('runpod'), 100 * m.MICRO - 270_000)
        # never exported, and never in the journal's own totals (journal.json, the second calculation)
        exported = s.journal_json(self.j.records())
        self.assertFalse([e for e in exported['events'] if 'stage' in str(e)])
        self.assertEqual(mt.totals()['under_cap_usd_micro'], 0)

    def test_b6_a_stage_job_the_balance_does_not_cover_waits(self):
        mt = self.ready(self.meter(), balance='1')
        with self.assertRaises(s.BalanceWait):
            mt.reserve_stage_job('stage|judge-floor', 'stage|judge-floor|job', 'runpod', CARD, 270_000, 36000)

    def test_b6_before_any_rate_the_cap_read_at_one_dollar(self):
        mt = self.meter()
        with self.assertRaises(s.CapRefusal):
            mt.reserve_stage_job('stage|seed', 'stage|seed|job', 'runpod', CARD, 270_000, 3600 * 400)

    def test_b5_a_top_up_file_is_recorded_once(self):
        mt = self.ready(self.meter(), balance='2')
        mt.record_topup('runpod', '50', source_sha256='a' * 64)
        with self.assertRaises(s.MeterError):
            mt.record_topup('runpod', '50', source_sha256='a' * 64)
        self.assertEqual(mt._balance_left('runpod'), 52 * m.MICRO)
        self.assertEqual([e for e in s.journal_json(self.j.records())['events'] if e['kind'] == 'topup'],
                         [{'kind': 'topup', 'provider': 'runpod', 'usd': '50'}])


class PassW(Base):
    """Pass W (E1380; T4-research's third read B, V1; lines 196, 282): a development-split pod is charged to its
    research| unit, so line 196's USD 5 counts it."""

    HOUR = 3600 * 10 ** 9
    UNIT = 'research|llama|0001'

    def split(self, mt, seconds, unit=None):
        name = 'stage|split-' + (unit or self.UNIT).replace('|', '-')
        return mt.reserve_stage_job(name, name + '|job', 'runpod', CARD, 270_000, seconds,
                                    research_unit=unit or self.UNIT)

    def test_a_split_pods_charge_reduces_what_is_left(self):
        mt = self.ready(self.meter())
        mt.open_unit(self.UNIT, 'research', 'llama', 'runpod', 1_000_000)
        self.assertEqual(mt._research_left(), 5_000_000 - 1_000_000)
        rid = self.split(mt, 3600)                              # worst USD 0.27, inside the unit's reservation
        rec = [r for r in self.j.records() if r['event'] == 'money-stage-reserve'][-1]
        self.assertEqual((rec['research_unit'], rec['excess_usd_micro']), (self.UNIT, 0))
        with self.assertRaises(s.MeterError):                   # the unit stays open while its split pod is
            mt.end_block(self.UNIT)
        mt.job_ended(rid, 2 * self.HOUR, 'completed')            # metered USD 0.54, charged to the unit
        ended = [r for r in self.j.records() if r['event'] == 'money-stage-ended'][-1]
        self.assertEqual((ended['research_unit'], ended['shadow_usd_micro']), (self.UNIT, 540_000))
        self.assertEqual(mt._units[self.UNIT].charged['runpod'], 540_000)
        mt.end_block(self.UNIT)
        self.assertEqual(mt._research_left(), 5_000_000 - 540_000)   # line 196's USD 5 less the split pod
        self.assertEqual(self.reopen()._research_left(), 5_000_000 - 540_000)   # replayed exactly
        # an uncharged stage pod (the seed step's) leaves the USD 5 alone, and neither is exported
        mt = self.meter()
        other = mt.reserve_stage_job('stage|seed', 'stage|seed|job', 'runpod', CARD, 270_000, 3600)
        mt.job_ended(other, self.HOUR, 'completed')
        self.assertEqual(mt._research_left(), 5_000_000 - 540_000)
        self.assertFalse([e for e in s.journal_json(self.j.records())['events'] if 'stage' in str(e)])

    def test_the_part_beyond_the_unit_is_checked_against_the_usd_5(self):
        mt = self.ready(self.meter(research_cap_micro=500_000))
        mt.open_unit(self.UNIT, 'research', 'llama', 'runpod', 400_000)
        with self.assertRaises(s.CapRefusal) as cm:              # worst USD 0.81, 0.41 beyond the unit, 0.10 left
            self.split(mt, 3 * 3600)
        self.assertIn("USD 5 of accelerator time", str(cm.exception))
        rid = self.split(mt, 5400)                               # worst USD 0.405: 5,000 beyond the unit
        self.assertEqual(mt._research_left(), 500_000 - 400_000 - 5_000)
        mt.job_ended(rid, self.HOUR, 'completed')
        mt.end_block(self.UNIT)
        self.assertEqual(mt._research_left(), 500_000 - 270_000)

    def test_only_an_open_research_unit_is_charged(self):
        mt = self.ready(self.meter())
        with self.assertRaises(s.MeterError):
            self.split(mt, 3600)
        mt.open_unit('cal|llama|rate1e-5', 'cal', 'llama', 'runpod', 0)
        with self.assertRaises(s.MeterError):
            self.split(mt, 3600, unit='cal|llama|rate1e-5')


if __name__ == '__main__':
    unittest.main()
