"""A fake Anthropic Messages API for Unit 87's automated researcher (pass I), its tests and the end-to-end dry run
(BUILD-PLAN.md sections 3 and 7, row E). No network and no key: a scripted model that answers in the shape the
Messages API documents (a message with content blocks, a stop reason and usage counts), with the failure modes the
harness must survive, each set by the test as a count that fires and counts down:

  rate_limit       HTTP 429, error type rate_limit_error, with a retry-after in seconds
  overloaded       HTTP 529, error type overloaded_error
  timeout          the request times out before any reply (FakeTimeout): its outcome is unknown, so the spending
                   journal charges its reservation (u87_spend.settle_request with no output count)
  cut_stream       a streamed reply ends before its message_stop event, after some text: no final usage count
  balance_short    HTTP 400, invalid_request_error, the credit balance is too low (the author's top-up; line 295)
  no_model         HTTP 404, not_found_error: the pinned model is not served (line 196: the model's withdrawal)

The model's text comes from a script the test gives: a callable taking the request body and returning the reply's
text, or a list of texts taken in order. Input tokens are counted by a fixed rule (one token for every four bytes of
the request's messages and system text, at least one), so that count_tokens and usage agree; output tokens are the
reply's bytes over four, at least one, capped at max_tokens, where the reply is cut with stop_reason max_tokens.

Pass E, 17 December 2026. Standard library only.
"""
from __future__ import annotations

import json
import secrets
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Union

MODEL = 'claude-opus-5-5'


class FakeAPIError(Exception):
    """An error reply: status, the error's type and message, and retry_after where the API gives one."""

    def __init__(self, status: int, error_type: str, message: str, retry_after: Optional[int] = None) -> None:
        Exception.__init__(self, f'{status} {error_type}: {message}')
        self.status = status
        self.error_type = error_type
        self.message = message
        self.retry_after = retry_after
        self.body = {'type': 'error', 'error': {'type': error_type, 'message': message}}


class FakeTimeout(Exception):
    """No reply arrived within the client's wait: the request may or may not have been served."""


def _tokens_of(text: str) -> int:
    return max(1, len(text.encode('utf-8')) // 4)


def _request_text(body: Mapping[str, Any]) -> str:
    parts: List[str] = []
    system = body.get('system')
    if isinstance(system, str):
        parts.append(system)
    elif isinstance(system, list):
        parts.extend(b.get('text', '') for b in system if isinstance(b, dict))
    for m in body.get('messages') or []:
        c = m.get('content')
        if isinstance(c, str):
            parts.append(c)
        elif isinstance(c, list):
            parts.extend(b.get('text', '') for b in c if isinstance(b, dict))
    return '\n'.join(parts)


class FakeAnthropic:
    """messages_create, messages_stream, count_tokens and get_model, as a scripted model."""

    def __init__(self, script: Union[Callable[[Mapping[str, Any]], str], Sequence[str]] = ('{"recipe": {}}',),
                 models: Sequence[str] = (MODEL,)) -> None:
        self._script = script
        self._index = 0
        self.models = list(models)
        self.faults: Dict[str, int] = {}
        self.requests: List[Dict[str, Any]] = []

    def _fire(self, name: str) -> bool:
        n = self.faults.get(name, 0)
        if n > 0:
            self.faults[name] = n - 1
            return True
        return False

    def _check(self, body: Mapping[str, Any]) -> None:
        if body.get('model') not in self.models or self._fire('no_model'):
            raise FakeAPIError(404, 'not_found_error', f'model: {body.get("model")}')
        if not isinstance(body.get('max_tokens'), int) or body['max_tokens'] < 1:
            raise FakeAPIError(400, 'invalid_request_error', 'max_tokens: a whole number of at least 1 is required')
        if self._fire('balance_short'):
            raise FakeAPIError(400, 'invalid_request_error', 'Your credit balance is too low to access the '
                                                             'Anthropic API.')
        if self._fire('rate_limit'):
            raise FakeAPIError(429, 'rate_limit_error', 'Number of requests has exceeded your rate limit',
                               retry_after=30)
        if self._fire('overloaded'):
            raise FakeAPIError(529, 'overloaded_error', 'Overloaded')
        if self._fire('timeout'):
            raise FakeTimeout('no reply within the wait')

    def _text(self, body: Mapping[str, Any]) -> str:
        if callable(self._script):
            return self._script(body)
        texts = list(self._script)
        text = texts[min(self._index, len(texts) - 1)]
        self._index += 1
        return text

    def count_tokens(self, body: Mapping[str, Any]) -> Dict[str, int]:
        """The free token count of a request body (as POST /v1/messages/count_tokens answers it)."""
        return {'input_tokens': _tokens_of(_request_text(body))}

    def get_model(self, model: str) -> Dict[str, Any]:
        """GET /v1/models/{model}: the served model, or 404."""
        if model not in self.models:
            raise FakeAPIError(404, 'not_found_error', f'model: {model}')
        return {'type': 'model', 'id': model, 'display_name': 'Claude Opus 5.5'}

    def messages_create(self, body: Mapping[str, Any]) -> Dict[str, Any]:
        """One request, answered whole."""
        self.requests.append(json.loads(json.dumps(body)))
        self._check(body)
        text = self._text(body)
        out = _tokens_of(text)
        stop = 'end_turn'
        if out > body['max_tokens']:
            text, out, stop = text[:body['max_tokens'] * 4], body['max_tokens'], 'max_tokens'
        return {'id': 'msg_' + secrets.token_hex(12), 'type': 'message', 'role': 'assistant', 'model': body['model'],
                'content': [{'type': 'text', 'text': text}], 'stop_reason': stop, 'stop_sequence': None,
                'usage': {'input_tokens': _tokens_of(_request_text(body)), 'output_tokens': out}}

    def messages_stream(self, body: Mapping[str, Any]) -> Iterator[Dict[str, Any]]:
        """One request, answered as the server-sent events of a stream. With cut_stream the stream stops after its
        first text delta, before message_delta (which carries the output count) and message_stop."""
        whole = self.messages_create(body)
        cut = self._fire('cut_stream')
        usage_in = whole['usage']['input_tokens']
        yield {'type': 'message_start', 'message': dict(whole, content=[], stop_reason=None,
                                                         usage={'input_tokens': usage_in, 'output_tokens': 1})}
        yield {'type': 'content_block_start', 'index': 0, 'content_block': {'type': 'text', 'text': ''}}
        text = whole['content'][0]['text']
        pieces = [text[i:i + 64] for i in range(0, len(text), 64)] or ['']
        for n, piece in enumerate(pieces):
            yield {'type': 'content_block_delta', 'index': 0, 'delta': {'type': 'text_delta', 'text': piece}}
            if cut and n == 0:
                raise ConnectionResetError('the stream was cut')
        yield {'type': 'content_block_stop', 'index': 0}
        yield {'type': 'message_delta', 'delta': {'stop_reason': whole['stop_reason'], 'stop_sequence': None},
               'usage': {'output_tokens': whole['usage']['output_tokens']}}
        yield {'type': 'message_stop'}
