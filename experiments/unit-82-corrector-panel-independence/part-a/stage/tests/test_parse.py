"""The parser's table of replies (design 6.1 and 12 item 3; text 344-47, "Reading a reply")."""
import unittest

import support  # noqa: F401
from u82 import config, parse

ENTRY = 'Q0X1|PAY|2027-01-04|-1250|DONE|RP'

# (reply text, expected decision, expected rest)
TABLE = [
    ('ACCEPT', 'ACCEPT', None),
    ('accept', 'ACCEPT', None),
    ('Accept', 'ACCEPT', None),
    ('**ACCEPT**', 'ACCEPT', None),
    ('_ACCEPT_', 'ACCEPT', None),
    ('`ACCEPT`', 'ACCEPT', None),
    ('  ** `ACCEPT` **  ', 'ACCEPT', None),
    (' ACCEPT ', 'ACCEPT', None),
    ('REJECT: ' + ENTRY, 'REJECT', ' ' + ENTRY),
    ('REJECT:' + ENTRY, 'REJECT', ENTRY),
    ('REJECT   : ' + ENTRY, 'REJECT', ' ' + ENTRY),
    ('reject: ' + ENTRY, 'REJECT', ' ' + ENTRY),
    ('**REJECT: ' + ENTRY + '**', 'REJECT', ' ' + ENTRY),
    ('`REJECT: ' + ENTRY + '`', 'REJECT', ' ' + ENTRY),
    ('REJECT:', 'REJECT', ''),
    ('Working.\nThe fee is wrong.\nREJECT: ' + ENTRY, 'REJECT', ' ' + ENTRY),
    ('REJECT: ' + ENTRY + '\nACCEPT', 'ACCEPT', None),
    ('ACCEPT\nREJECT: ' + ENTRY, 'REJECT', ' ' + ENTRY),
    ('ACCEPT\nThat is my answer.', 'ACCEPT', None),
    ('ACCEPT.', None, None),
    ('ACCEPT ACCEPT', None, None),
    ('I ACCEPT', None, None),
    ('REJECT', None, None),
    ('REJECTED: ' + ENTRY, None, None),
    ('REJECT - ' + ENTRY, None, None),
    ('Decision: ACCEPT', None, None),
    ('', None, None),
    ('\n\n', None, None),
]


class ParserTests(unittest.TestCase):
    def test_table(self):
        for text, decision, rest in TABLE:
            with self.subTest(text=text):
                self.assertEqual(parse.read_decision(text), (decision, rest))

    def _anthropic(self, text, stop='end_turn'):
        return {'id': 'msg_1', 'model': 'claude-haiku-5-5', 'stop_reason': stop,
                'content': [{'type': 'thinking', 'thinking': 'ACCEPT'}, {'type': 'text', 'text': text}],
                'usage': {'input_tokens': 900, 'output_tokens': 40, 'cache_creation_input_tokens': 0,
                          'cache_read_input_tokens': 0}}

    def test_visible_text_only(self):
        r = parse.normalise(config.ANTHROPIC, self._anthropic('REJECT: ' + ENTRY))
        self.assertEqual(parse.usable(r)[0], 'REJECT')
        # The thinking block says ACCEPT; it is never read.
        r = parse.normalise(config.ANTHROPIC, self._anthropic('Nothing to say'))
        self.assertEqual(parse.usable(r), (None, None, parse.NO_DECISION))
        ds = {'id': 'x', 'model': 'deepseek-flash', 'system_fingerprint': 'fp',
              'choices': [{'message': {'content': 'no decision', 'reasoning_content': 'ACCEPT'}, 'finish_reason': 'stop'}],
              'usage': {'prompt_tokens': 10, 'completion_tokens': 5}}
        self.assertEqual(parse.usable(parse.normalise(config.DEEPSEEK, ds))[2], parse.NO_DECISION)

    def test_unusable_by_provider_status(self):
        cut = parse.normalise(config.ANTHROPIC, self._anthropic('ACCEPT', stop='max_tokens'))
        self.assertEqual(parse.usable(cut)[2], parse.TRUNCATED)
        refused = parse.normalise(config.ANTHROPIC, self._anthropic('ACCEPT', stop='refusal'))
        self.assertEqual(parse.usable(refused)[2], parse.REFUSED)
        empty = parse.normalise(config.ANTHROPIC, self._anthropic('   '))
        self.assertEqual(parse.usable(empty)[2], parse.EMPTY)
        oa = {'id': 'resp', 'model': 'gpt-6-luna', 'status': 'incomplete',
              'incomplete_details': {'reason': 'max_output_tokens'},
              'output': [{'type': 'message', 'content': [{'type': 'output_text', 'text': 'ACCEPT'}]}],
              'usage': {'input_tokens': 10, 'output_tokens': 8000}}
        self.assertEqual(parse.usable(parse.normalise(config.OPENAI, oa))[2], parse.TRUNCATED)
        oa['status'] = 'completed'
        self.assertEqual(parse.usable(parse.normalise(config.OPENAI, oa))[0], 'ACCEPT')
        oa['output'][0]['content'].append({'type': 'refusal', 'refusal': 'no'})
        self.assertEqual(parse.usable(parse.normalise(config.OPENAI, oa))[2], parse.REFUSED)
        for finish, status in (('length', parse.TRUNCATED), ('content_filter', parse.REFUSED),
                               ('insufficient_system_resource', parse.TRUNCATED), ('tool_calls', parse.ABNORMAL)):
            ds = {'model': 'deepseek-flash', 'choices': [{'message': {'content': 'ACCEPT'}, 'finish_reason': finish}],
                  'usage': {'prompt_tokens': 10, 'completion_tokens': 5}}
            self.assertEqual(parse.usable(parse.normalise(config.DEEPSEEK, ds))[2], status)
        gm = {'modelVersion': 'gemini-3.6-flash', 'candidates': [], 'promptFeedback': {'blockReason': 'SAFETY'}}
        self.assertEqual(parse.usable(parse.normalise(config.GOOGLE, gm))[2], parse.BLOCKED)

    def test_batch_result_lines(self):
        ok = parse.anthropic_result({'custom_id': 'a', 'result': {'type': 'succeeded', 'message': self._anthropic('ACCEPT')}})
        self.assertEqual((ok['class'], parse.usable(ok['reply'])[0]), (parse.REPLY, 'ACCEPT'))
        fault = parse.anthropic_result({'custom_id': 'a', 'result': {'type': 'errored', 'error': {
            'type': 'error', 'error': {'type': 'overloaded_error'}}}})
        self.assertEqual(fault['class'], parse.FAULT)
        rejected = parse.anthropic_result({'custom_id': 'a', 'result': {'type': 'errored', 'error': {
            'type': 'error', 'error': {'type': 'invalid_request_error'}}}})
        self.assertEqual(rejected['class'], parse.REJECTED)
        for kind in ('expired', 'canceled'):
            self.assertEqual(parse.anthropic_result({'custom_id': 'a', 'result': {'type': kind}})['class'], parse.EXPIRED)
        body = {'model': 'gpt-6-luna', 'status': 'completed', 'service_tier': 'batch',
                'output': [{'type': 'message', 'content': [{'type': 'output_text', 'text': 'ACCEPT'}]}],
                'usage': {'input_tokens': 10, 'output_tokens': 8}}
        self.assertEqual(parse.openai_result({'custom_id': 'b', 'response': {'status_code': 200, 'body': body},
                                              'error': None})['class'], parse.REPLY)
        for code, klass in ((500, parse.FAULT), (529, parse.FAULT), (429, parse.FAULT), (408, parse.FAULT),
                            (400, parse.REJECTED), (401, parse.REJECTED)):
            self.assertEqual(parse.openai_result({'custom_id': 'b', 'response': {'status_code': code, 'body': {}},
                                                  'error': None})['class'], klass)
        self.assertEqual(parse.openai_result({'custom_id': 'b', 'response': None, 'error': {
            'code': 'batch_expired'}})['class'], parse.EXPIRED)


if __name__ == '__main__':
    unittest.main()
