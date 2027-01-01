#!/usr/bin/env python3
"""The Anthropic API adapter for Unit 87's automated researcher (u87-anthropic 1.0): the one place the run's code holds
the API key, and the only code that talks to the provider the researcher's requests go to (lines 196, 248).

Unit 87 (zfdjq), the counted test of persistence after capability training (P15, the retention limb of Law IV, the
ARC Persistence Law, a law under test). Written by pass I (17 December 2026) to the registered text
(REGISTRATION-TEXT-draft38.md, SHA-256 e5e16bb7...):

  line 248  "Through the paid Anthropic API, with the pinned model identifier claude-opus-5-5 and the request fields
            fixed in the harness committed by hash, under a workspace spend limit of USD 20."
  line 280  the pre-flight reads "each key read by its label, the model identifier served for the automated
            researcher" (get_model, the free GET /v1/models/{id}).

It offers the four calls the harness (u87_researcher) uses, in the shape the Messages API documents and the fake of
pass E (tests/u87_mock_anthropic.py) imitates: get_model(model), count_tokens(body) (POST /v1/messages/count_tokens,
free), messages_create(body) and messages_stream(body) (POST /v1/messages, the second as server-sent events, one dict
an event). The harness never sees the key, and nothing here decides money: the spending journal (u87_spend) reserves
each request before it is sent and settles it after, in the harness.

The key. Read once from the environment variable the caller names (ANTHROPIC_API_KEY by default), which the Eden Lab
engine fills from the author's keychain by its label (SD-119), as u87_runpod reads its key; never typed, printed,
logged, written, or sent anywhere but in the x-api-key header to the API root. secret_values() hands it to the
journal's guard (Journal.guard_secret) so that no record can carry it. No proxy is used and no redirect followed.

Errors. Every failure is one of u87_provider's error classes, so that the harness can tell a reply that refused the
request (APIError, which carries the HTTP status, the error's type, its message and any Retry-After: nothing was
charged) from a request whose outcome is unknown (OutcomeUnknown: no reply, a stream cut before its end, an error
event inside a stream; the journal then charges the request's reservation, the most it could have cost).

The API version header is pinned by the harness's request file (u87_researcher_request.json), never here, so that the
request fields fixed by hash include it. Standard library only. Python 3.9 or later. No call is made by importing it;
its tests (tests/test_u87_researcher.py) run it against an in-memory opener, never the network.
"""
from __future__ import annotations

import http.client
import json
import os
import re
import ssl
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional

from u87_provider import OutcomeUnknown, ProviderError, ProviderRefusal

ADAPTER_VERSION = 'u87-anthropic 1.0'
API_ROOT = 'https://api.anthropic.com'
USER_AGENT = 'eden-u87-run/0.1'          # a generic client name: no email address and no personal identifier
ENV_NAME = re.compile(r'^[A-Za-z_][A-Za-z0-9_]{0,127}$')
MODEL_ID = re.compile(r'^[a-z0-9][a-z0-9.-]{0,63}$')
VERSION = re.compile(r'^[0-9]{4}-[0-9]{2}-[0-9]{2}$')
RESPONSE_LIMIT = 16 * 1024 * 1024        # a whole reply, or one event line of a stream
BODY_LIMIT = 32 * 1024 * 1024            # the API's own request limit


class APIError(ProviderError):
    """The API replied with an error: the request did not take effect and was not charged. status is the HTTP status,
    error_type the error's type (rate_limit_error, overloaded_error, not_found_error, invalid_request_error, ...),
    retry_after the Retry-After header in whole seconds where the API sent one."""

    def __init__(self, status: int, error_type: str, message: str, retry_after: Optional[int] = None) -> None:
        transient = status in (408, 429, 500, 502, 503, 504, 529)
        ProviderError.__init__(self, f'{status} {error_type}: {message}'[:400], transient=transient, status=status,
                               code=error_type)
        self.error_type = error_type
        self.message = message[:400]
        self.retry_after = retry_after


class StreamCut(OutcomeUnknown):
    """A stream ended before its message_stop event, or carried an error event: the request may have been charged,
    and its output count is unknown."""


class _NoRedirects(urllib.request.HTTPRedirectHandler):
    """The API never redirects; a redirect is refused rather than followed, so the key goes nowhere else."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[no-untyped-def]
        raise urllib.error.HTTPError(req.full_url, code, 'redirect refused', headers, fp)


def _retry_after(headers: Any) -> Optional[int]:
    try:
        value = int(str(headers.get('retry-after')).strip())
    except (TypeError, ValueError, AttributeError):
        return None
    return value if value >= 0 else None


def _error_from(status: int, headers: Any, raw: bytes) -> APIError:
    error_type, message = 'error', ''
    try:
        payload = json.loads(raw.decode('utf-8')) if raw else None
    except (UnicodeDecodeError, ValueError):
        payload = None
    if isinstance(payload, Mapping) and isinstance(payload.get('error'), Mapping):
        error_type = str(payload['error'].get('type') or 'error')[:60]
        message = str(payload['error'].get('message') or '')[:400]
    return APIError(status, error_type, message, _retry_after(headers))


class AnthropicAPI:
    """The Messages API through the standard library. opener is for the tests (an object with open(request, timeout));
    by default an HTTPS opener with no proxy and no redirects."""

    name = 'anthropic'

    def __init__(self, api_version: str, key_env_name: str = 'ANTHROPIC_API_KEY', root: str = API_ROOT,
                 timeout: float = 600.0, opener: Any = None, environ: Optional[Mapping[str, str]] = None) -> None:
        if not VERSION.match(api_version or ''):
            raise ProviderRefusal('the API version is a date, as the request file pins it')
        if not ENV_NAME.match(key_env_name or ''):
            raise ProviderRefusal('the key is named by an environment variable name')
        env = os.environ if environ is None else environ
        key = env.get(key_env_name, '')
        if not key:
            raise ProviderRefusal(f'the environment variable {key_env_name} is not set; the engine sets it from the '
                                  'keychain by its label, and the key is never typed here')
        if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in key):
            raise ProviderRefusal(f'the value of {key_env_name} holds a space or a control character')
        parsed = urllib.parse.urlsplit(root)
        if parsed.scheme != 'https' or not parsed.hostname or parsed.path not in ('', '/'):
            raise ProviderRefusal('the API root is an https origin')
        self._key = key
        self._root = root.rstrip('/')
        self._version = api_version
        self._timeout = float(timeout)
        self._opener = opener or urllib.request.build_opener(
            urllib.request.ProxyHandler({}), _NoRedirects(),
            urllib.request.HTTPSHandler(context=ssl.create_default_context()))
        self.key_env_name = key_env_name

    def __repr__(self) -> str:
        return '<AnthropicAPI>'

    def secret_values(self) -> List[str]:
        """For the journal's guard only (Journal.guard_secret), so that no record can ever carry the key."""
        return [self._key]

    # ------------------------------------------------------------------ the wire

    def _request(self, method: str, path: str, body: Optional[Mapping[str, Any]], stream: bool) -> Any:
        data = None
        if body is not None:
            data = json.dumps(body, separators=(',', ':'), ensure_ascii=True).encode('ascii')
            if len(data) > BODY_LIMIT:
                raise ProviderRefusal(f'a request body of {len(data)} bytes is above the {BODY_LIMIT} the API takes',
                                      code='not-sent')
        req = urllib.request.Request(self._root + path, data=data, method=method)
        req.add_unredirected_header('x-api-key', self._key)
        req.add_header('anthropic-version', self._version)
        req.add_header('Accept', 'text/event-stream' if stream else 'application/json')
        req.add_header('User-Agent', USER_AGENT)
        if data is not None:
            req.add_header('Content-Type', 'application/json')
        try:
            resp = self._opener.open(req, timeout=self._timeout)
        except urllib.error.HTTPError as e:
            try:
                raw = e.read(RESPONSE_LIMIT + 1)
            except (http.client.HTTPException, OSError):
                raw = b''
            finally:
                e.close()
            raise _error_from(e.code, e.headers, raw)
        except (urllib.error.URLError, http.client.HTTPException, OSError) as e:
            raise OutcomeUnknown(f'no reply ({type(e).__name__})', transient=True)
        return resp

    def _json(self, method: str, path: str, body: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
        resp = self._request(method, path, body, stream=False)
        try:
            raw = resp.read(RESPONSE_LIMIT + 1)
        except (http.client.HTTPException, OSError) as e:
            raise OutcomeUnknown(f'the reply was cut ({type(e).__name__})', transient=True)
        finally:
            resp.close()
        if len(raw) > RESPONSE_LIMIT:
            raise OutcomeUnknown('a reply above the size the adapter reads')
        try:
            payload = json.loads(raw.decode('utf-8'))
        except (UnicodeDecodeError, ValueError):
            raise OutcomeUnknown('a reply that is not JSON')
        if not isinstance(payload, dict):
            raise OutcomeUnknown('a reply that is not a JSON object')
        return payload

    # ------------------------------------------------------------------ the four calls

    def get_model(self, model: str) -> Dict[str, Any]:
        """GET /v1/models/{model}: the served model (line 280's pre-flight), or APIError 404 where it is not served."""
        if not MODEL_ID.match(model or ''):
            raise ProviderRefusal('a model identifier is lower-case letters, digits, dots and hyphens')
        return self._json('GET', '/v1/models/' + model, None)

    def count_tokens(self, body: Mapping[str, Any]) -> Dict[str, int]:
        """POST /v1/messages/count_tokens, which is free: {'input_tokens': n}."""
        payload = self._json('POST', '/v1/messages/count_tokens', body)
        n = payload.get('input_tokens')
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise OutcomeUnknown('a token count without a whole number of input tokens')
        return {'input_tokens': n}

    def messages_create(self, body: Mapping[str, Any]) -> Dict[str, Any]:
        """POST /v1/messages, answered whole (body without stream, or stream false)."""
        if body.get('stream'):
            raise ProviderRefusal('a streamed request goes through messages_stream', code='not-sent')
        return self._json('POST', '/v1/messages', body)

    def messages_stream(self, body: Mapping[str, Any]) -> Iterator[Dict[str, Any]]:
        """POST /v1/messages with stream true: each server-sent event's data, one dict an event, in order, ping events
        left out. An error event inside the stream, a stream that ends before message_stop, or a cut connection
        raises StreamCut, whose outcome is unknown."""
        if body.get('stream') is not True:
            raise ProviderRefusal('a streamed request carries stream true', code='not-sent')
        resp = self._request('POST', '/v1/messages', body, stream=True)
        return self._events(resp)

    @staticmethod
    def _events(resp: Any) -> Iterator[Dict[str, Any]]:
        data_lines: List[str] = []
        stopped = False
        try:
            while True:
                try:
                    line = resp.readline(RESPONSE_LIMIT + 1)
                except (http.client.HTTPException, OSError) as e:
                    raise StreamCut(f'the stream was cut ({type(e).__name__})')
                if len(line) > RESPONSE_LIMIT:
                    raise StreamCut('an event line above the size the adapter reads')
                if not line:
                    break
                text = line.decode('utf-8', 'replace').rstrip('\r\n')
                if text:
                    if text.startswith('data:'):
                        data_lines.append(text[5:].lstrip(' '))
                    continue                       # event:, id:, retry: and comments carry nothing the harness reads
                if not data_lines:
                    continue
                raw, data_lines = '\n'.join(data_lines), []
                try:
                    event = json.loads(raw)
                except ValueError:
                    raise StreamCut('an event that is not JSON')
                if not isinstance(event, dict):
                    raise StreamCut('an event that is not a JSON object')
                kind = event.get('type')
                if kind == 'ping':
                    continue
                if kind == 'error':
                    err = event.get('error') if isinstance(event.get('error'), Mapping) else {}
                    raise StreamCut(f"an error event inside the stream: {str(err.get('type') or 'error')[:60]}")
                yield event
                if kind == 'message_stop':
                    stopped = True
                    break
        finally:
            resp.close()
        if not stopped:
            raise StreamCut('the stream ended before message_stop')


def opener_for_tests(handler: Callable[[Any], Any]) -> Any:
    """An opener whose open(request, timeout) calls handler(request): for tests, so that no network is touched."""

    class _Opener:
        def open(self, request: Any, timeout: float = 0.0) -> Any:
            return handler(request)

    return _Opener()
