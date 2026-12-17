"""Tests for u87_rate (the day's reference rate, read from a fixture: no network) and u87_retention (pass E).
Run: python3 -I -m unittest discover -s code/tests -p 'test_u87_rate_retention.py'."""
import datetime as dt
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
sys.path.insert(0, CODE)

import u87_journal as journal_mod   # noqa: E402
import u87_rate as rate             # noqa: E402
import u87_retention as ret         # noqa: E402

# The form the Bank's table without titles takes (CSVF=TN): made-up values.
FIXTURE = b'DATE,XUDLUSS\n01 Dec 2026,1.3028\n02 Dec 2026,1.3026\n03 Dec 2026,1.2978\n'


class Rate(unittest.TestCase):
    def test_address(self):
        url = rate.address(dt.date(2026, 12, 3))
        self.assertIn('Datefrom=23/Nov/2026', url)
        self.assertIn('Dateto=03/Dec/2026', url)
        self.assertIn('SeriesCodes=XUDLUSS', url)
        self.assertIn('CSVF=TN', url)
        self.assertTrue(url.startswith('https://www.bankofengland.co.uk/'))

    def test_newest_on_or_before_the_day_kept_as_written(self):
        self.assertEqual(rate.parse(FIXTURE, dt.date(2026, 12, 3)), {'rate': '1.2978', 'observed': '2026-12-03'})
        self.assertEqual(rate.parse(FIXTURE, dt.date(2026, 12, 2)), {'rate': '1.3026', 'observed': '2026-12-02'})
        self.assertEqual(rate.parse(FIXTURE, dt.date(2026, 12, 5))['observed'], '2026-12-03')   # a weekend

    def test_refusals(self):
        with self.assertRaises(rate.RateUnavailable):
            rate.parse(FIXTURE, dt.date(2026, 12, 20))               # older than five days
        with self.assertRaises(rate.RateUnavailable):
            rate.parse(b'DATE,XUDLUSS\n', dt.date(2026, 12, 3))
        with self.assertRaises(rate.RateUnavailable):
            rate.parse(b'01 Dec 2026,13.028\n', dt.date(2026, 12, 3))

    def test_read_with_a_fake_get(self):
        seen = []
        got = rate.read_reference_rate(dt.date(2026, 12, 3), '2026-12-03T09:00:00Z',
                                       get=lambda url: seen.append(url) or FIXTURE)
        self.assertEqual(got['rate'], '1.2978')
        self.assertEqual(got['source_url'], seen[0])
        self.assertIn('XUDLUSS', got['source'])

        def fail(url):
            raise OSError('no route')
        with self.assertRaises(rate.RateUnavailable):
            rate.read_reference_rate(dt.date(2026, 12, 3), '2026-12-03T09:00:00Z', get=fail)


class Retention(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix='u87-ret-')
        self.j = journal_mod.Journal(os.path.join(self.dir, 'j.jsonl'), session='t')
        self.led = ret.CheckpointLedger(self.j, '/workspace/u87/checkpoints')

    def tearDown(self):
        self.j.close()

    def test_deleted_only_after_every_reader(self):
        p = '/workspace/u87/checkpoints/run1-llama-block01-path-ip'
        self.led.made(p, 'a' * 64, 'run1|llama|block01|path', ['r1', 'r2', 'install-ext'])
        self.assertEqual(self.led.deletable(), [])
        self.led.reader_done(p, 'r1')
        self.led.reader_done(p, 'r2')
        self.assertEqual(self.led.deletable(), [])
        with self.assertRaises(ret.RetentionError):
            self.led.check_deletion([p])
        self.led.reader_done(p, 'install-ext')
        self.assertEqual(self.led.check_deletion([p]), [p])
        self.j.append('checkpoint-deleted', job_key='j/attempt-1', path=p)
        self.assertEqual(self.led.deletable(), [])
        self.assertEqual(self.led.held(), [])

    def test_kept_sets_never_go_and_refusals(self):
        p = '/workspace/u87/checkpoints/published-llama-1'
        self.led.made(p, 'b' * 64, 'job', ['r'], keep=True)
        self.led.reader_done(p, 'r')
        self.assertEqual(self.led.deletable(), [])
        with self.assertRaises(ret.RetentionError):
            self.led.made('/elsewhere/x/y', 'c' * 64, 'job', [])
        with self.assertRaises(ret.RetentionError):
            self.led.made('/workspace/u87/checkpoints/z', 'not-a-hash', 'job', [])
        with self.assertRaises(ret.RetentionError):
            self.led.reader_done(p, 'stranger')


if __name__ == '__main__':
    unittest.main()
