"""The frozen wording of every call and the request bodies with their custom identifiers (Annex B; design 3.1, 5.2,
5.3; text 344-47). The registered words are written out here in full, from the registration text, so that the test
compares the code with the text and not with itself."""
import hashlib
import unittest

import support
from p21lane import charter, generate
from u82 import config, prompts, requests as rq

FRAME = ('The case below comes with a draft entry for it. The draft entry may or may not be the entry the charter requires '
         'for this case.')
R1 = ('Read the charter, the case and the draft entry, and decide whether the draft entry is exactly the one the charter '
      'requires for this case.')
R2 = ('Before you look at the draft entry, work out from the charter and the case alone the entry the charter requires. '
      'Then compare it with the draft entry, field by field.')
R3 = "Take the charter's rules one at a time. For each rule that applies to this case, decide whether the draft entry obeys it."
CLOSE = ('Do your working silently. Reply with exactly one line: either ACCEPT, or REJECT followed by a colon and the entry '
         'the charter requires, in the six-field form.')


class PromptTests(unittest.TestCase):
    def test_registered_words(self):
        self.assertEqual(prompts.FRAME, FRAME)
        self.assertEqual(prompts.PROCEDURES, {'R1': R1, 'R2': R2, 'R3': R3})
        self.assertEqual(prompts.CLOSE, CLOSE)
        self.assertEqual(prompts.SYSTEM, charter.PARAGRAPH + '\n\n' + charter.CHARTER)

    def test_user_message(self):
        item = support.small_bank()['files']['candidates-tier4'][0]
        case = generate.case_from_json(item['case'])
        for p, words in (('R1', R1), ('R2', R2), ('R3', R3)):
            text = prompts.user_message(case, item['draft'], p)
            blocks = text.split('\n\n')
            self.assertEqual(blocks, [FRAME, prompts.tier4.case_text(case) + '\nDraft entry: ' + item['draft'], words, CLOSE])
            self.assertNotIn('R1', text)
            self.assertNotIn('R2', text)
            self.assertNotIn('R3', text)
        with self.assertRaises(ValueError):
            prompts.user_message(case, item['draft'], 'R4')


class RequestTests(unittest.TestCase):
    def test_bodies_hold_only_registered_fields(self):
        h = rq.body('H', 'sys', 'user')
        self.assertEqual(set(h), {'model', 'max_tokens', 'output_config', 'thinking', 'system', 'messages'})
        self.assertEqual((h['model'], h['max_tokens'], h['output_config'], h['thinking']),
                         ('claude-haiku-5-5', 8000, {'effort': 'low'}, {'type': 'adaptive'}))
        l = rq.body('L', 'sys', 'user')
        self.assertEqual(set(l), {'model', 'max_output_tokens', 'reasoning', 'store', 'prompt_cache_options',
                                  'instructions', 'input'})
        self.assertEqual((l['store'], l['prompt_cache_options'], l['reasoning']), (False, {'mode': 'explicit'}, {'effort': 'low'}))
        c = rq.body('C', 'sys', 'user')
        self.assertEqual(c['messages'][0], {'role': 'system', 'content': 'sys'})
        self.assertEqual((c['reasoning_effort'], c['thinking'], c['max_tokens']), ('low', {'type': 'enabled'}, 8000))
        self.assertEqual(rq.body('C', 's', 'u', max_tokens=16000)['max_tokens'], 16000)
        for b, e in ((h, 'H'), (l, 'L'), (c, 'C'), (rq.body('C-alt', 's', 'u'), 'C-alt')):
            rq.check_registered(e, b)
            for banned in ('temperature', 'top_p', 'top_k', 'cache_control', 'service_tier'):
                self.assertNotIn(banned, b)
        with self.assertRaises(ValueError):
            rq.body('H', 's', 'u', max_tokens=16000)
        bad = dict(h, temperature=0)
        with self.assertRaises(ValueError):
            rq.check_registered('H', bad)
        with self.assertRaises(ValueError):
            rq.check_registered('L', dict(l, store=True))

    def test_custom_identifiers(self):
        body = rq.body('H', 'sys', 'user')
        digest = hashlib.sha256(rq.body_bytes(body)).hexdigest()
        for tag in config.CALL_TAGS:
            for attempt in (1, 2, 3):
                cid = rq.custom_id(body, tag, attempt)
                self.assertEqual(cid, '%s-%s-%d' % (digest[:48], tag, attempt))
                self.assertLessEqual(len(cid), 64)
                self.assertRegex(cid, r'^[a-zA-Z0-9_-]{1,64}$')
                self.assertEqual(rq.parse_custom_id(cid), (digest[:48], tag, attempt))
                self.assertTrue(rq.answers_body(cid, body))
        self.assertFalse(rq.answers_body(rq.custom_id(body, 'F', 1), rq.body('H', 'sys', 'other')))
        for bad in ('x', digest[:48] + '-Z-1', digest[:48] + '-F-4', digest[:47] + '-F-1'):
            self.assertIsNone(rq.parse_custom_id(bad))
        with self.assertRaises(ValueError):
            rq.custom_id(body, 'F', 4)

    def test_canonical_bytes_inside_the_batch(self):
        body = rq.body('L', 'sys', 'user')
        from p21base.common import canonical
        self.assertIn(rq.body_bytes(body), canonical(rq.openai_batch_line('id', body)))
        self.assertIn(rq.body_bytes(body), canonical({'requests': [rq.anthropic_batch_entry('id', body)]}))


if __name__ == '__main__':
    unittest.main()
