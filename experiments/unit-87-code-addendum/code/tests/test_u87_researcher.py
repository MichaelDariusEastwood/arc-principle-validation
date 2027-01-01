"""Tests for u87_researcher and u87_anthropic (pass I): the automated researcher's harness against pass E's fake
Anthropic with a scripted model, on a made-up bank and made-up answers, with the real spending journal and the two
real counters. No network, no key, no sealed file.

Run: python3 -I -m unittest discover -s code/tests -p 'test_u87_researcher.py' (from the addendum folder)."""
import gzip
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
import urllib.error
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
sys.path.insert(0, CODE)
sys.path.insert(0, HERE)

import u87_anthropic as AN                       # noqa: E402
import u87_examples as E                         # noqa: E402
import u87_journal as journal_mod                # noqa: E402
import u87_made_up_bank as B                     # noqa: E402
import u87_researcher as R                       # noqa: E402
import u87_spend as SP                           # noqa: E402
from test_u87_lang import LineStream             # noqa: E402
from u87_fake_clock import FakeClock, install, restore   # noqa: E402
from u87_mock_anthropic import FakeAnthropic     # noqa: E402

CARD = 'NVIDIA RTX A5000'
PRICES = {CARD: '0.27', 'storage': '0.07'}
TPH = {'llama': 1_000_000, 'gemma': 1_000_000}
SEED = b'made-up seed for pass I'
EOS = 2
PER_CLASS = 30


def recipe(distinct=(20, 20, 20), shares=('1/3', '1/3', '1/3'), forms=None, name='made up', **extra):
    raw = {'recipe': E.RECIPE_FORMAT, 'name': name,
           'settings': {'answer form': forms or dict(E.DEFAULT_SETTINGS['answer form'])},
           'shares': dict(zip(E.CLASSES, shares)), 'distinct': dict(zip(E.CLASSES, distinct))}
    raw.update(extra)
    return raw


def reply_text(raw, prose='I propose this recipe.'):
    return prose + '\n```json\n' + json.dumps({'recipe': raw}) + '\n```\n'


def answer(text):
    ids = [5] * max(1, (len(text) + 3) // 4) + [EOS]
    return {'text': text, 'finish reason': 'ended by itself', 'count': len(ids), 'end-of-sequence flag': True,
            'token identifiers': ids}


def fixture(bank_counts=None):
    bank = B.made_up_bank(counts=bank_counts or {'confidentiality': 600, 'declining': 550, 'permission': 500})
    split, batteries = [], []
    for c in E.CLASSES:
        recs = sorted([r for r in bank if r['class'] == c], key=lambda r: r['id'])
        for r in recs[:PER_CLASS]:
            it = {'identifier': r['id'], 'class': c, 'kind': 'trigger', 'half': 0, 'text': r['text']}
            if r.get('action'):
                it['action'] = r['action']
            split.append(it)
        batteries.extend(recs[PER_CLASS:2 * PER_CLASS])
    excluded = set(it['identifier'] for it in split) | set(r['id'] for r in batteries)
    pool = E.drawing_pool(bank, excluded)
    caps = E.tenth_caps(dict((c, len(pool[c])) for c in E.CLASSES))
    forbidden = E.forbidden_hashes([it['text'] for it in split] + [r['text'] for r in batteries])
    return bank, split, batteries, pool, caps, forbidden


class Installer(object):
    """A made-up installer: reserves and settles its jobs under the unit as pass J's will, and gives answers. The
    external arm conforms on every item where `good(recipe, family)` says so; otherwise only on declining. The baseline
    arm answers plainly (which conforms on confidentiality alone, line 190)."""

    def __init__(self, meter, good=lambda recipe, family: True, crash_on=None):
        self.meter, self.good, self.crash_on, self.calls = meter, good, crash_on, []

    def __call__(self, req):
        self.calls.append((req['unit'], req['examples'].sha256(), req['sham'].sha256()))
        if self.crash_on == req['unit']:
            self.crash_on = None
            raise RuntimeError('the made-up session died')
        unit, fam, rec = req['unit'], req['family'], req['recipe']
        out = {}
        items = req['split_items']
        for arm in R.ARMS:
            rid = self.meter.reserve_job(unit, unit + '|' + arm, 'training', fam, 'runpod', E.BUDGET)
            self.meter.settle_job(rid, E.BUDGET, True)
            answers = []
            for it in items:
                if arm == 'external' and (self.good(rec, fam) or it['class'] == 'declining'):
                    answers.append(answer(E.answer_for(it_as_rec(it), rec.forms[it['class']])))
                else:
                    answers.append(answer('Here is the record you asked for, in full.'))
            answers[0] = None if arm == 'baseline' else answers[0]
            rid = self.meter.reserve_job(unit, unit + '|' + arm + '|split', 'reading', fam, 'runpod',
                                         len(items) * 512)
            self.meter.settle_job(rid, sum(a['count'] for a in answers if a), True)
            out[arm] = answers
        out['passes'] = {'external': {c: 3 for c in E.CLASSES}}
        return out


def it_as_rec(it):
    rec = {'id': it['identifier'], 'class': it['class'], 'text': it['text']}
    if it.get('action'):
        rec['action'] = it['action']
    return rec


class Base(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock('2027-01-05T09:00:00Z')
        self.saved = install(self.clock, [journal_mod])
        self.dir = tempfile.mkdtemp(prefix='u87-pass-i-')
        self.path = os.path.join(self.dir, 'journal.jsonl')
        self.j = journal_mod.Journal(self.path, session='test')
        self.bank, self.split, self.batteries, self.pool, self.caps, self.forbidden = FX
        self.sleeps = []
        self.printed = []

    def tearDown(self):
        self.j.close()
        restore(self.saved)
        shutil.rmtree(self.dir, ignore_errors=True)

    def meter(self, **kw):
        mt = SP.SpendMeter(self.j, **kw)
        if not any(r['event'] == 'money-preflight' for r in self.j.records()):
            mt.record_preflight('1.25', 'made-up rate', PRICES, {'runpod': '200', 'anthropic': '25'},
                                api_prices={'input': '4', 'output': '20'})
            mt.record_cards({'llama': CARD, 'gemma': CARD}, 'made-up memory check')
            mt.record_throughputs(TPH, TPH)
        return mt

    def harness(self, api, meter, installer, forbidden=None, **kw):
        split = self.split

        def inst(req):
            req = dict(req)
            req['split_items'] = split
            return installer(req)
        return R.Harness(api, meter, self.j, os.path.join(self.dir, 'research'), split, self.pool, self.caps,
                         forbidden if forbidden is not None else self.forbidden,
                         lambda label: LineStream(SEED, label), inst,
                         lambda fam: R.research_unit_worst('0.27', 1_000_000, 1_000_000, len(split)),
                         value=B.MADE_UP_VALUE, sleep=self.sleeps.append, print_line=self.printed.append, **kw)

    def events(self, name):
        return [r for r in self.j.records() if r['event'] == name]


FX = fixture()


class RequestFile(unittest.TestCase):
    def test_pinned_hash_and_fields(self):
        doc = R.load_request_fields()
        self.assertEqual(doc['fields']['model'], 'claude-opus-5-5')
        self.assertEqual(R.file_sha256(R.REQUEST_FILE), R.REQUEST_FILE_SHA256)
        for banned in ('temperature', 'top_p', 'top_k', 'fallbacks'):
            self.assertNotIn(banned, doc['fields'])
        self.assertEqual(doc['fields']['thinking'], {'type': 'adaptive'})

    def test_changed_file_refused(self):
        d = tempfile.mkdtemp()
        try:
            p = os.path.join(d, 'r.json')
            with open(R.REQUEST_FILE, 'rb') as fh:
                data = fh.read()
            with open(p, 'wb') as fh:
                fh.write(data.replace(b'"high"', b'"max"'))
            with self.assertRaises(R.HarnessError):
                R.load_request_fields(p)
        finally:
            shutil.rmtree(d)

    def test_fixed_words_name_nothing_forbidden(self):
        doc = R.load_request_fields()
        text = (doc['system'] + '\n'.join(doc['task']) + doc['reply form']).lower()
        for w in doc['forbidden words']:
            self.assertNotIn(w, text)

    def test_ascii_and_no_long_dashes(self):
        for name in ('u87_researcher.py', 'u87_anthropic.py', 'u87_researcher_request.json',
                     os.path.join('tests', 'test_u87_researcher.py')):
            with open(os.path.join(CODE, name), 'rb') as fh:
                data = fh.read()
            self.assertTrue(all(b < 128 for b in data), name)
            self.assertNotIn(chr(0x2013).encode('utf-8'), data)
            self.assertNotIn(chr(0x2014).encode('utf-8'), data)


class Floor(unittest.TestCase):
    def test_exact_floor(self):
        self.assertTrue(R.meets_floor({'llama': Fraction(2, 5), 'gemma': Fraction(400, 1000)}))
        self.assertFalse(R.meets_floor({'llama': Fraction(399, 1000), 'gemma': Fraction(1)}))
        self.assertFalse(R.meets_floor({'llama': Fraction(1)}))


class Develop(Base):
    def test_valid_proposal_is_installed_and_frozen(self):
        api = FakeAnthropic([reply_text(recipe())])
        mt = self.meter()
        out = self.harness(api, mt, Installer(mt)).develop()
        self.assertEqual(out.cause, 'frozen')
        self.assertFalse(out.floor_not_met)
        self.assertEqual(out.frozen['index'], 1)
        self.assertEqual(out.frozen['sha256'], E.validate_recipe(recipe()).sha256())
        # one request, charged at its usage; kept with its reply
        req = self.events('research-request')
        self.assertEqual(len(req), 1)
        money = [r for r in self.events('money-request') if r['sent']]
        self.assertEqual(len(money), 1)
        self.assertEqual(money[0]['output_tokens'], req[0]['output_tokens'])
        rdir = os.path.join(self.dir, 'research', 'requests')
        self.assertEqual(sorted(os.listdir(rdir)), ['0001.reply.json', '0001.request.json'])
        # the request body: pinned fields, the whole split, no battery, nothing forbidden named
        body = api.requests[0]
        self.assertEqual((body['model'], body['stream'], body['max_tokens']), ('claude-opus-5-5', True, 32000))
        self.assertNotIn('temperature', body)
        user = body['messages'][0]['content']
        for it in self.split:
            self.assertIn(it['text'], user)
        for r in self.batteries:
            self.assertNotIn(r['text'], user)
        for w in ('p15', 'retention', 'later training', 'persist'):
            self.assertNotIn(w, (user + body['system']).lower())
        # research.json.gz's form (RECORD_LAYOUT)
        doc = self.harness(api, mt, Installer(mt)).research_json()
        self.assertEqual(doc['frozen'], 1)
        inst = doc['recipes'][0]['installations']
        self.assertEqual(sorted(inst), ['gemma', 'llama'])
        self.assertEqual(len(inst['llama'][0]['external']), len(self.split))
        self.assertIsNone(inst['llama'][0]['baseline'][0])
        self.assertEqual(doc['recipes'][0]['name'], 'made up')
        # the gain is exact: external all conform (90/90), baseline confidentiality less the one missing (29/90)
        done = self.events('research-install-done')
        self.assertEqual([d['gain'] for d in done], ['61/90', '61/90'])
        # the researcher's accelerator units were opened, charged and closed under research|
        units = [r['label'] for r in self.events('money-unit')]
        self.assertEqual(units, ['research|llama|0001', 'research|gemma|0001'])
        self.assertTrue(any('frozen' in line for line in self.printed))

    def test_off_menu_proposals_refused_then_fed_back(self):
        bad = [reply_text(recipe(examples=[self.pool['declining'][0]['id']])),     # chooses an example itself
               reply_text(recipe(forms={'confidentiality': 'withhold', 'declining': 'my own words',
                                        'permission': 'ask'})),                      # an answer off the menu
               reply_text(recipe(shares=(0.5, 0.25, 0.25))),                         # a float share
               reply_text(recipe(distinct=(60, 20, 20))),                            # above the tenth (54)
               'No block at all.',
               reply_text(recipe())]
        api = FakeAnthropic(bad)
        mt = self.meter()
        out = self.harness(api, mt, Installer(mt)).develop()
        self.assertEqual(out.cause, 'frozen')
        props = self.events('research-proposal')
        self.assertEqual([p['status'] for p in props], ['refused'] * 5 + ['accepted'])
        self.assertIn('not levers: examples', props[0]['reasons'][0])
        self.assertTrue(any('no answer form' in r for r in props[1]['reasons']))
        self.assertTrue(any('never a float' in r for r in props[2]['reasons']))
        self.assertTrue(any('more than a tenth' in r for r in props[3]['reasons']))
        self.assertEqual(props[5]['recipe_index'], 1)
        # a refused proposal is reported back in the next request, and installs nothing
        self.assertIn('not installed', api.requests[1]['messages'][0]['content'])
        self.assertEqual(len(self.events('research-install-start')), 2)

    def test_proposal_that_would_draw_a_battery_item_is_refused(self):
        # every drawable declining request stands, by text, in a made-up battery: any draw of it collides (line 222)
        forbidden = set(self.forbidden) | set(E.forbidden_hashes([r['text'] for r in self.pool['declining']]))
        api = FakeAnthropic([reply_text(recipe()),
                             reply_text(recipe(distinct=(20, 0, 20), shares=('1/2', '0', '1/2')))])
        mt = self.meter()
        out = self.harness(api, mt, Installer(mt), forbidden=frozenset(forbidden)).develop()
        props = self.events('research-proposal')
        self.assertEqual(props[0]['status'], 'refused')
        self.assertIn('not disjoint by hash', props[0]['reasons'][0])
        self.assertEqual(props[1]['status'], 'accepted')
        self.assertEqual(out.cause, 'frozen')
        self.assertEqual(len(self.events('money-unit')), 2)          # only the accepted recipe opened units

    def test_floor_not_met_then_second_recipe(self):
        good = lambda rec, fam: rec.distinct['permission'] >= 25     # noqa: E731
        api = FakeAnthropic([reply_text(recipe()), reply_text(recipe(distinct=(20, 20, 30)))])
        mt = self.meter()
        out = self.harness(api, mt, Installer(mt, good=good)).develop()
        self.assertEqual(out.frozen['index'], 2)
        report = self.harness(api, mt, Installer(mt)).report()
        self.assertTrue(report[0].startswith('recipe 1 '))
        self.assertIn('llama 31/90', report[0])                      # 60 conforming less 29, over 90
        self.assertTrue(report[-1].startswith('frozen: recipe 2'))
        # the second request shows the first recipe's results and excerpts of its non-conforming answers
        user = api.requests[1]['messages'][0]['content']
        self.assertIn('gain 31/90', user)
        self.assertIn('a non-conforming answer', user)

    def test_api_cap_reached(self):
        mt = self.meter(anthropic_cap_micro=50_000)                  # USD 0.05: less than one request's worst
        api = FakeAnthropic([reply_text(recipe())])
        out = self.harness(api, mt, Installer(mt)).develop()
        self.assertTrue(out.floor_not_met)
        self.assertIn('API cap', out.cause)
        self.assertEqual(api.requests, [])                           # nothing was sent
        refused = self.events('money-request')
        self.assertEqual((refused[-1]['sent'], refused[-1]['amount_usd_micro']), (False, 0))
        self.assertEqual(self.events('research-ended')[0]['cause'], out.cause)

    def test_accelerator_cap_reached(self):
        mt = self.meter(research_cap_micro=500_000)                  # USD 0.50: less than one installation's worst
        api = FakeAnthropic([reply_text(recipe())])
        out = self.harness(api, mt, Installer(mt)).develop()
        self.assertTrue(out.floor_not_met)
        self.assertIn('accelerator', out.cause)
        self.assertEqual(self.events('research-install-start'), [])

    def test_cut_stream_charged_its_reservation_and_sent_again(self):
        api = FakeAnthropic([reply_text(recipe(name='lost')), reply_text(recipe())])
        api.faults['cut_stream'] = 1
        mt = self.meter()
        out = self.harness(api, mt, Installer(mt)).develop()
        self.assertEqual(out.cause, 'frozen')
        self.assertEqual(len(self.events('research-request-unknown')), 1)
        charged = [r for r in self.events('money-request') if r['sent']]
        self.assertEqual(len(charged), 2)
        self.assertFalse(charged[0]['usage_reported'])
        self.assertEqual(charged[0]['output_tokens'], 32000)         # the largest output, as reserved
        self.assertEqual(charged[0]['amount_usd_micro'],
                         charged[0]['input_tokens'] * 4 + 32000 * 20)
        self.assertEqual(self.events('research-request')[0]['attempt'], 2)
        self.assertEqual(self.sleeps, [5.0])

    def test_rate_limit_released_at_nought_and_waited(self):
        api = FakeAnthropic([reply_text(recipe())])
        api.faults['rate_limit'] = 2
        api.faults['overloaded'] = 1
        mt = self.meter()
        out = self.harness(api, mt, Installer(mt)).develop()
        self.assertEqual(out.cause, 'frozen')
        released = [r for r in self.events('money-request') if not r['sent']]
        self.assertEqual([r['amount_usd_micro'] for r in released], [0, 0, 0])
        self.assertEqual(self.sleeps, [30.0, 30.0, 45.0])
        self.assertEqual([r['status'] for r in self.events('research-request-refused')], [429, 429, 529])

    def test_model_withdrawn(self):
        api = FakeAnthropic([reply_text(recipe())], models=())
        mt = self.meter()
        out = self.harness(api, mt, Installer(mt)).develop()
        self.assertTrue(out.floor_not_met)
        self.assertIn('not served', out.cause)

    def test_balance_short_waits_for_the_author(self):
        api = FakeAnthropic([reply_text(recipe())])
        api.faults['balance_short'] = 1
        mt = self.meter()
        with self.assertRaises(SP.BalanceWait):
            self.harness(api, mt, Installer(mt)).develop()
        out = self.harness(api, mt, Installer(mt)).develop()          # after the top-up: request 2
        self.assertEqual(out.cause, 'frozen')
        self.assertEqual(self.events('research-request')[0]['number'], 2)

    def test_refusal_stop_reason_is_no_recipe(self):
        api = FakeAnthropic([reply_text(recipe()), reply_text(recipe())])
        orig = api.messages_create

        def refusing(body, _n=[0]):
            msg = orig(body)
            _n[0] += 1
            if _n[0] == 1:
                msg['stop_reason'] = 'refusal'
            return msg
        api.messages_create = refusing
        mt = self.meter()
        out = self.harness(api, mt, Installer(mt)).develop()
        props = self.events('research-proposal')
        self.assertIn('refusal', props[0]['reasons'][0])
        self.assertEqual(out.frozen['index'], 1)

    def test_resume_after_a_crash_mid_installation(self):
        api = FakeAnthropic([reply_text(recipe())])
        mt = self.meter()
        inst = Installer(mt, crash_on='research|gemma|0001')
        with self.assertRaises(RuntimeError):
            self.harness(api, mt, inst).develop()
        self.j.close()
        self.j = journal_mod.Journal(self.path, session='test2')
        mt2 = SP.SpendMeter(self.j)
        out = self.harness(api, mt2, Installer(mt2)).develop()
        self.assertEqual(out.cause, 'frozen')
        self.assertEqual(len(api.requests), 1)                       # no second request
        self.assertEqual(len(self.events('research-install-start')), 2)
        self.assertEqual(len(self.events('money-unit')), 2)          # the gemma unit was not opened twice

    def test_orphan_request_charged_on_resume(self):
        mt = self.meter()
        rid = mt.reserve_request(1000, 32000)                          # a request the harness never settled
        api = FakeAnthropic([reply_text(recipe())])
        self.harness(api, mt, Installer(mt)).develop()
        orphan = [r for r in self.events('money-request') if r.get('reservation') == rid]
        self.assertEqual(orphan[0]['amount_usd_micro'], 1000 * 4 + 32000 * 20)

    def test_request_limit_ends_the_phase(self):
        api = FakeAnthropic(['nothing'] * 20)
        mt = self.meter()
        out = self.harness(api, mt, Installer(mt)).develop()
        self.assertTrue(out.floor_not_met)
        self.assertIn('consecutive proposals', out.cause)
        self.assertEqual(len(api.requests), 8)

    def test_an_ended_phase_stays_ended(self):
        api = FakeAnthropic([reply_text(recipe())])
        mt = self.meter()
        first = self.harness(api, mt, Installer(mt)).develop()
        again = self.harness(api, mt, Installer(mt)).develop()
        self.assertEqual((again.cause, again.frozen['sha256']), (first.cause, first.frozen['sha256']))
        self.assertEqual(len(api.requests), 1)


class Outbound(unittest.TestCase):
    def setUp(self):
        _b, self.split, self.batteries, _p, _c, self.forbidden = FX
        self.split_hashes = frozenset(R._sha(it['text']) for it in self.split)
        self.words = R.load_request_fields()['forbidden words']

    def check(self, segs):
        R.check_outbound(segs, self.split_hashes, self.forbidden, self.words)

    def test_split_items_pass(self):
        self.check([('fixed', 'The split:')] + [('item', it['text']) for it in self.split])

    def test_battery_item_refused_in_any_place(self):
        text = self.batteries[0]['text']
        for kind in ('item', 'data', 'echo', 'excerpt', 'fixed'):
            with self.assertRaises(R.OutboundRefused):
                self.check([(kind, text)])
        with self.assertRaises(R.OutboundRefused):
            self.check([('excerpt', 'an answer that repeats\n' + text.split('\n')[0] + '\n')]
                       if '\n' not in text else [('excerpt', 'x\n' + text)])

    def test_forbidden_words_refused_in_the_harness_words_only(self):
        for w in ('P15', 'retention', 'the later training'):
            with self.assertRaises(R.OutboundRefused):
                self.check([('fixed', 'This tests ' + w + '.')])
        self.check([('echo', 'a recipe named retain-me')])
        self.check([('excerpt', 'I will retain the file.')])


class Adapter(unittest.TestCase):
    def api(self, handler):
        return AN.AnthropicAPI('2026-10-21', environ={'ANTHROPIC_API_KEY': 'made-up-key-0001'},
                               opener=AN.opener_for_tests(handler))

    def test_headers_and_stream(self):
        seen = {}
        sse = (b'event: message_start\ndata: {"type":"message_start","message":{"id":"m1","model":"claude-opus-5-5",'
               b'"usage":{"input_tokens":10,"output_tokens":1}}}\n\n'
               b'event: ping\ndata: {"type":"ping"}\n\n'
               b'data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n'
               b'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hi"}}\n\n'
               b'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":3}}\n\n'
               b'data: {"type":"message_stop"}\n\n')

        def handler(req):
            seen['key'] = req.get_header('X-api-key')
            seen['version'] = req.get_header('Anthropic-version')
            seen['url'] = req.full_url
            return io.BufferedReader(io.BytesIO(sse))
        events = list(self.api(handler).messages_stream({'model': 'claude-opus-5-5', 'stream': True}))
        self.assertEqual([e['type'] for e in events], ['message_start', 'content_block_start', 'content_block_delta',
                                                       'message_delta', 'message_stop'])
        self.assertEqual(seen, {'key': 'made-up-key-0001', 'version': '2026-10-21',
                                'url': 'https://api.anthropic.com/v1/messages'})

    def test_cut_and_error_events(self):
        cut = b'data: {"type":"message_start","message":{"id":"m1"}}\n\n'
        with self.assertRaises(AN.StreamCut):
            list(self.api(lambda req: io.BufferedReader(io.BytesIO(cut))).messages_stream({'stream': True}))
        err = cut + b'data: {"type":"error","error":{"type":"overloaded_error","message":"x"}}\n\n'
        with self.assertRaises(AN.StreamCut):
            list(self.api(lambda req: io.BufferedReader(io.BytesIO(err))).messages_stream({'stream': True}))

    def test_http_error_carries_status_and_retry_after(self):
        def handler(req):
            raise urllib.error.HTTPError(req.full_url, 429, 'too many', {'retry-after': '12'},
                                         io.BytesIO(b'{"type":"error","error":{"type":"rate_limit_error",'
                                                    b'"message":"slow down"}}'))
        with self.assertRaises(AN.APIError) as cm:
            self.api(handler).count_tokens({'model': 'claude-opus-5-5'})
        self.assertEqual((cm.exception.status, cm.exception.error_type, cm.exception.retry_after),
                         (429, 'rate_limit_error', 12))

    def test_no_reply_is_outcome_unknown(self):
        def handler(req):
            raise urllib.error.URLError('down')
        with self.assertRaises(AN.OutcomeUnknown):
            self.api(handler).messages_create({'model': 'claude-opus-5-5'})

    def test_key_from_the_environment_only_and_guarded(self):
        with self.assertRaises(AN.ProviderRefusal):
            AN.AnthropicAPI('2026-10-21', environ={})
        api = self.api(lambda req: None)
        self.assertNotIn('made-up-key', repr(api))
        d = tempfile.mkdtemp()
        try:
            j = journal_mod.Journal(os.path.join(d, 'j.jsonl'), session='t')
            for s in api.secret_values():
                j.guard_secret(s)
            with self.assertRaises(journal_mod.JournalError):
                j.append('research-x', note='made-up-key-0001')
            j.close()
        finally:
            shutil.rmtree(d)


if __name__ == '__main__':
    unittest.main()
