"""Tests for u87_deposit (pass J): the deposit rule's place by day (line 411), dated names (line 291), packets written
once with their approval row, the keyless read-back by SHA-256 through a fake OSF listing (pages followed), the
wait until the file stands, a file at another hash refused, the Zenodo route after 18 February 2027, the addendum's
time (line 277) and repair files. No network, no key.
Run: python3 -I -m unittest discover -s code/tests -p 'test_u87_deposit.py'."""
import hashlib
import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
ADDENDUM = os.path.dirname(CODE)
sys.path.insert(0, CODE)

import u87_deposit as D            # noqa: E402
import u87_journal as J            # noqa: E402

SCRATCH = os.path.join(ADDENDUM, 'scratch', 'j')


class FakePublic(object):
    """OSF's and Zenodo's public listings, in memory, two files a page."""

    def __init__(self):
        self.osf = []
        self.zenodo = {}
        self.urls = []

    def get(self, url):
        self.urls.append(url)
        if url.startswith(D.ZENODO_API):
            return json.dumps(self.zenodo).encode('utf-8')
        page = 1
        if '?page=' in url:
            page = int(url.split('?page=')[1])
        items = self.osf[(page - 1) * 2:page * 2]
        nxt = url.split('?')[0] + '?page=%d' % (page + 1) if len(self.osf) > page * 2 else None
        return json.dumps({'data': [{'id': 'f%d' % i, 'attributes': {
            'kind': 'file', 'name': f['name'], 'date_created': f['date'], 'size': f['size'],
            'extra': {'hashes': {'sha256': f['sha256']}}}} for i, f in enumerate(items)],
            'links': {'next': nxt}}).encode('utf-8')

    def publish(self, name, data, date='2027-01-05T10:00:00.123456Z'):
        self.osf.append({'name': name, 'sha256': hashlib.sha256(data).hexdigest(), 'date': date, 'size': len(data)})


class Base(unittest.TestCase):
    def setUp(self):
        os.makedirs(SCRATCH, exist_ok=True)
        self.dir = tempfile.mkdtemp(prefix='dep-', dir=SCRATCH)
        self.j = J.Journal(os.path.join(self.dir, 'journal.jsonl'), session='t')
        self.pub = FakePublic()
        self.day = '2027-01-05'
        self.dep = D.Depositor(self.j, os.path.join(self.dir, 'outbox'), 'abcde', lambda: self.day, self.pub.get)
        self.file = os.path.join(self.dir, 'seed-commitment.json')
        with open(self.file, 'wb') as f:
            f.write(b'{"made": "up"}\n')

    def tearDown(self):
        self.j.close()

    def data(self):
        with open(self.file, 'rb') as f:
            return f.read()


class Rule(unittest.TestCase):
    def test_place_by_day(self):
        self.assertEqual(D.place_for('2027-02-18'), 'osf')
        self.assertEqual(D.place_for('2027-02-19'), 'zenodo')
        with self.assertRaises(D.DepositError):
            D.place_for('18 Feb')

    def test_dated_name(self):
        self.assertEqual(D.deposit_name('repair', '/x/fix.json', '2027-01-03'), 'UNIT-87-REPAIR-2027-01-03-fix.json')
        with self.assertRaises(D.DepositError):
            D.deposit_name('anything', '/x/a', '2027-01-03')


class Deposits(Base):
    def test_packet_then_wait_then_read_back(self):
        with self.assertRaises(D.DepositWait):
            self.dep.deposit('seed-commitment', self.file, 'line 223')
        pk = self.dep.packet('seed-commitment', D.sha256_file(self.file))
        with open(os.path.join(pk['folder'], 'REQUEST.json')) as f:
            req = json.load(f)
        self.assertEqual(req['approval row']['schema'], 'eden.osf-approval-row.v2')
        self.assertEqual(req['approval row']['sha256'], D.sha256_file(self.file))
        self.assertEqual(req['place'], 'osf')
        with self.assertRaises(D.DepositWait):                       # the packet is written once
            self.dep.deposit('seed-commitment', self.file, 'line 223')
        self.assertEqual(len([r for r in self.j.records() if r['event'] == 'deposit-packet']), 1)
        for i in range(3):
            self.pub.publish('other-%d.txt' % i, b'x%d' % i)
        self.pub.publish(pk['name'], self.data())
        got = self.dep.deposit('seed-commitment', self.file, 'line 223')
        self.assertEqual(got['time_of_record'], '2027-01-05T10:00:00.123456Z')
        self.assertTrue(any('?page=2' in u for u in self.pub.urls))  # the next page followed

    def test_other_hash_refused(self):
        with self.assertRaises(D.DepositWait):
            self.dep.deposit('recipe', self.file, 'line 196')
        pk = self.dep.packet('recipe', D.sha256_file(self.file))
        self.pub.publish(pk['name'], b'other bytes')
        with self.assertRaises(D.DepositError):
            self.dep.deposit('recipe', self.file, 'line 196')

    def test_uploader_called_once(self):
        calls = []
        self.dep.uploader = lambda req: (calls.append(req['name']),
                                         self.pub.publish(req['name'], self.data()))
        self.dep.deposit('audit-commitment', self.file, 'line 415')
        self.dep.deposit('audit-commitment', self.file, 'line 415')
        self.assertEqual(len(calls), 1)

    def test_zenodo_after_the_last_day(self):
        self.day = '2027-03-01'
        self.dep.zenodo_record = '1234567'
        with self.assertRaises(D.DepositWait):
            self.dep.deposit('results', self.file, 'line 411')
        pk = self.dep.packet('results', D.sha256_file(self.file))
        self.assertEqual(pk['place'], 'zenodo')
        md5 = hashlib.md5(self.data()).hexdigest()
        self.pub.zenodo = {'created': '2027-03-01T12:00:00+00:00',
                           'files': [{'key': pk['name'], 'checksum': 'md5:' + md5, 'size': 15}]}
        got = self.dep.deposit('results', self.file, 'line 411')
        self.assertEqual((got['place'], got['time_of_record']), ('zenodo', '2027-03-01T12:00:00+00:00'))

    def test_zenodo_without_a_record_refused(self):
        self.day = '2027-03-01'
        with self.assertRaises(D.DepositError):
            self.dep.deposit('results', self.file, 'line 411')

    def test_addendum_time(self):
        self.pub.publish('MANIFEST.json', b'manifest', date='2026-12-20T09:00:00.5Z')
        got = D.addendum_from_osf('abcde', 'MANIFEST.json', hashlib.sha256(b'manifest').hexdigest(), self.pub.get)
        self.assertEqual(got['time'], '2026-12-20T09:00:00.5Z')
        with self.assertRaises(D.DepositError):
            D.addendum_from_osf('abcde', 'MANIFEST.json', '0' * 64, self.pub.get)

    def test_repair_file(self):
        path = os.path.join(self.dir, 'repair.json')
        sha = D.repair_file(path, 'a fix', 'the failing case', {'u87_lang.py': 'a' * 64}, {'u87_lang.py': 'b' * 64},
                            '2027-01-03')
        self.assertEqual(sha, D.sha256_file(path))
        with self.assertRaises(D.DepositError):
            D.repair_file(path + '2', 'a fix', 'x', {'a': 'a' * 64}, {}, '2027-01-03')

    def test_reads_only_public_interfaces(self):
        with self.assertRaises(D.DepositError):
            D.http_get('https://example.org/x')


if __name__ == '__main__':
    unittest.main()
