#!/usr/bin/env python3
"""Unit 87's model manifest check: a base model's repository, revision, files, weights and tokeniser against its
manifest (u87_manifest_llama.json, u87_manifest_gemma.json).

  python3 -I u87_manifest_check.py folder --manifest M --manifest-sha256 H --dir D [--weights-confirmed-online]
  python3 -I u87_manifest_check.py online --manifest M --manifest-sha256 H --out D [--token-env HF_TOKEN]

Registration draft 38 (e5e16bb7):
  line 180: each model "fixed by its repository, its revision and the SHA-256 of its weights, which stand in the code
            addendum's manifest before the seed step and which the pre-flight confirms"; "a load whose weights differ
            is refused";
  line 188: "The model's end-of-sequence token is, for each family, the one token the family's tokeniser names as its
            end-of-sequence token, with which the training code ends every example; the code addendum's manifest names
            it by its identifier in that tokeniser, which the manifest pins by SHA-256" (counting specification C53);
  line 280: the pre-flight confirms "the two base models' revisions and weight SHA-256 ... against the code addendum's
            manifest";
  line 442: the author's Hugging Face read token, "after accepting the two models' licences".

folder: checks a model folder (on a pod after u87_model_fetch.py, or the author's small files) file by file against
the manifest, recomputes the tokeniser's SHA-256 by the manifest's rule, and confirms from the files themselves that
the tokeniser names the manifest's end-of-sequence and beginning tokens at the manifest's identifiers: the tokeniser
configuration's "eos_token" and "bos_token", the identifiers its added tokens give them (marked special), the model
configuration's "eos_token_id" and "bos_token_id", and, for a tokenizer.json, its added tokens. With
--weights-confirmed-online the weights file may be absent (the online check confirmed its SHA-256 from the official
listing); it is then reported as confirmed online, never as checked.

online: the author's probe (BUILD-PLAN section 3). With his read token from the named environment variable, it reads
the repository's official listing at the manifest's revision and requires the commit to be the revision and every
manifest file to stand there at its size, with each Git LFS file's SHA-256 equal to the manifest's; then fetches every
file but the weights into a new folder (the fetch itself shows that the account has accepted the model's licence, since
both repositories are gated) and runs the folder check on it. No weights are downloaded. The token is sent to
huggingface.co only, never across a redirect to another host, and is never printed or written; the User-Agent names
the tool alone.

Standard library only; Python 3.9 or later. Written for T2-research, pass u87-pass-b, 17 December 2026. Exit 0 PASS,
4 REFUSED (a difference from the manifest), 1 ERROR. One JSON object on the last line of standard output.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Tuple

EXIT_OK, EXIT_ERROR, EXIT_REFUSED = 0, 1, 4
ENDPOINT = 'https://huggingface.co'
TOKEN_HOST = 'huggingface.co'
USER_AGENT = 'eden-u87-manifest-check/1'       # no email address and no personal identifier
REPO = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$')
REVISION = re.compile(r'^[0-9a-f]{40}$')
HEX64 = re.compile(r'^[0-9a-f]{64}$')
NAME = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$')     # a file at the repository's top level only
MAX_SMALL_FILE = 64 * 1024 * 1024
MAX_REDIRECTS = 5


class Refusal(Exception):
    """The model or its files are not the ones the manifest names."""


# ---------------------------------------------------------------------------------------------------------- manifest

def load_manifest(path: str, sha256: str) -> Dict[str, Any]:
    """The manifest, read only once its SHA-256 matches, and its shape checked (lines 180, 188)."""
    with open(path, 'rb') as f:
        data = f.read(1024 * 1024 + 1)
    if len(data) > 1024 * 1024:
        raise Refusal('the manifest is larger than 1 MiB')
    if not HEX64.match(sha256 or '') or hashlib.sha256(data).hexdigest() != sha256:
        raise Refusal('the manifest is not the one named: its SHA-256 differs')
    m = json.loads(data.decode('utf-8'))
    if not isinstance(m, dict) or m.get('schema') != 'u87-model-manifest/1':
        raise Refusal('the file is not a u87-model-manifest/1 manifest')
    if not isinstance(m.get('repo'), str) or not REPO.match(m['repo']):
        raise Refusal('the manifest names no repository of the form owner/name')
    if not isinstance(m.get('revision'), str) or not REVISION.match(m['revision']):
        raise Refusal('the revision is a full 40-character commit name, never a branch or a tag')
    files = m.get('files')
    if not isinstance(files, dict) or not files:
        raise Refusal('the manifest names no files')
    for name, e in files.items():
        if not isinstance(name, str) or not NAME.match(name):
            raise Refusal(f'{name!r} is not a top-level file name')
        if not isinstance(e, dict) or not HEX64.match(str(e.get('sha256'))) or not isinstance(e.get('size'), int) \
                or isinstance(e.get('size'), bool) or e['size'] < 0:
            raise Refusal(f'{name} has no SHA-256 and size in the manifest')
    w = m.get('weights') or {}
    if w.get('file') not in files or files[w['file']]['sha256'] != w.get('sha256') \
            or files[w['file']]['size'] != w.get('size') or not w['file'].endswith('.safetensors'):
        raise Refusal('the weights entry does not agree with the files list, or is not safetensors')
    t = m.get('tokeniser') or {}
    if not t.get('files') or any(n not in files for n in t['files']) or not HEX64.match(str(t.get('sha256'))):
        raise Refusal('the tokeniser entry names a file the manifest does not list, or has no SHA-256')
    for key in ('end_of_sequence', 'beginning'):
        e = t.get(key) or {}
        if not isinstance(e.get('token'), str) or not isinstance(e.get('id'), int) or isinstance(e.get('id'), bool):
            raise Refusal(f'the tokeniser entry has no {key} token and identifier')
    return m


def tokeniser_sha256(files: Dict[str, Dict[str, Any]], names: List[str]) -> str:
    """The tokeniser's SHA-256 by the manifest's rule: lines '<SHA-256>  <name>' with a line feed after each, names in
    ascending byte order (line 188: the tokeniser 'which the manifest pins by SHA-256')."""
    listing = ''.join('%s  %s\n' % (files[n]['sha256'], n) for n in sorted(names, key=lambda s: s.encode('utf-8')))
    return hashlib.sha256(listing.encode('utf-8')).hexdigest()


# ------------------------------------------------------------------------------------------------------ folder check

def sha256_file(path: str) -> Tuple[str, int]:
    h, n = hashlib.sha256(), 0
    with open(path, 'rb') as f:
        while True:
            chunk = f.read(8 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
            n += len(chunk)
    return h.hexdigest(), n


def _json(folder: str, name: str) -> Any:
    with open(os.path.join(folder, name), 'rb') as f:
        return json.loads(f.read(MAX_SMALL_FILE).decode('utf-8'))


def _content(v: Any) -> Any:
    """A special token as the configuration writes it: a string, or an object whose "content" is the string."""
    return v.get('content') if isinstance(v, dict) else v


def tokeniser_problems(m: Dict[str, Any], folder: str) -> List[str]:
    """Where the folder's own tokeniser and model files do not name the manifest's end-of-sequence and beginning
    tokens at the manifest's identifiers (line 188; C53). Reads the files present; a file the family lacks is skipped."""
    t = m['tokeniser']
    problems: List[str] = []
    have = set(os.listdir(folder))
    for key, cfg_key, id_key in (('end_of_sequence', 'eos_token', 'eos_token_id'),
                                 ('beginning', 'bos_token', 'bos_token_id')):
        token, ident = t[key]['token'], t[key]['id']
        if 'tokenizer_config.json' in have:
            tc = _json(folder, 'tokenizer_config.json')
            if _content(tc.get(cfg_key)) != token:
                problems.append(f'tokenizer_config.json names {_content(tc.get(cfg_key))!r} as {cfg_key}, not {token!r}')
            dec = tc.get('added_tokens_decoder') or {}
            entry = dec.get(str(ident))
            if not isinstance(entry, dict) or entry.get('content') != token or entry.get('special') is not True:
                problems.append(f'tokenizer_config.json does not give {token!r} the identifier {ident}, marked special')
            others = [k for k, v in dec.items() if isinstance(v, dict) and v.get('content') == token and k != str(ident)]
            if others:
                problems.append(f'tokenizer_config.json gives {token!r} other identifiers too: {others}')
        if 'special_tokens_map.json' in have:
            sm = _json(folder, 'special_tokens_map.json')
            if _content(sm.get(cfg_key)) != token:
                problems.append(f'special_tokens_map.json names {_content(sm.get(cfg_key))!r} as {cfg_key}')
        if 'tokenizer.json' in have:
            tj = _json(folder, 'tokenizer.json')
            ids = [a.get('id') for a in tj.get('added_tokens') or [] if a.get('content') == token]
            if ids != [ident] or not all(a.get('special') for a in tj.get('added_tokens') or []
                                         if a.get('content') == token):
                problems.append(f'tokenizer.json gives {token!r} the identifiers {ids}, not [{ident}] marked special')
        if 'config.json' in have:
            mc = _json(folder, 'config.json')
            if mc.get(id_key) != ident:
                problems.append(f'config.json gives {id_key} {mc.get(id_key)!r}, not {ident}')
    return problems


def check_folder(m: Dict[str, Any], folder: str, weights_confirmed_online: bool) -> Dict[str, Any]:
    """Every manifest file present at its SHA-256 and size, nothing else but allowed extras, the tokeniser's SHA-256
    recomputed, and the tokeniser's own files naming the manifest's identifiers (lines 180, 188, 280)."""
    problems: List[str] = []
    checked: Dict[str, str] = {}
    weights = m['weights']['file']
    for name, e in sorted(m['files'].items()):
        path = os.path.join(folder, name)
        if os.path.islink(path):
            problems.append(f'{name} is a link; a link is never followed')
            continue
        if not os.path.isfile(path):
            if name == weights and weights_confirmed_online:
                checked[name] = 'confirmed online (official listing), not read here'
            else:
                problems.append(f'{name} is missing')
            continue
        sha, size = sha256_file(path)
        if sha != e['sha256'] or size != e['size']:
            problems.append(f'{name} has SHA-256 {sha} and {size} bytes, not {e["sha256"]} and {e["size"]}')
        else:
            checked[name] = 'checked'
    extra = sorted(set(os.listdir(folder)) - set(m['files']))
    if extra:
        problems.append(f'the folder holds files the manifest does not name: {extra}')
    if tokeniser_sha256(m['files'], m['tokeniser']['files']) != m['tokeniser']['sha256']:
        problems.append('the tokeniser SHA-256 is not the one its files give by the manifest rule')
    if not problems:
        problems += tokeniser_problems(m, folder)
    return {'repo': m['repo'], 'revision': m['revision'], 'files': checked, 'problems': problems}


# ------------------------------------------------------------------------------------------------------ online check

Fetch = Callable[[str, bool], Tuple[int, Dict[str, str], bytes]]


def http_fetch(token: str) -> Fetch:
    """One GET without following redirects; the token goes only to huggingface.co over HTTPS (line 442)."""
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[no-untyped-def]
            return None
    opener = urllib.request.build_opener(NoRedirect)

    def fetch(url: str, send_token: bool) -> Tuple[int, Dict[str, str], bytes]:
        parts = urllib.parse.urlsplit(url)
        if parts.scheme != 'https':
            raise Refusal(f'{url} is not HTTPS')
        headers = {'User-Agent': USER_AGENT}
        if send_token and parts.hostname == TOKEN_HOST:
            headers['Authorization'] = 'Bearer ' + token
        req = urllib.request.Request(url, headers=headers)
        try:
            with opener.open(req, timeout=60) as r:
                return r.status, dict(r.headers), r.read(MAX_SMALL_FILE + 1)
        except urllib.error.HTTPError as e:
            return e.code, dict(e.headers or {}), b''
    return fetch


def get_following(fetch: Fetch, url: str) -> bytes:
    """A small file, following redirects by hand: the token only while the host is huggingface.co."""
    for _ in range(MAX_REDIRECTS + 1):
        host = urllib.parse.urlsplit(url).hostname
        status, headers, body = fetch(url, host == TOKEN_HOST)
        if status in (301, 302, 303, 307, 308):
            location = {k.lower(): v for k, v in headers.items()}.get('location')
            if not location:
                raise Refusal(f'{url} redirected nowhere')
            url = urllib.parse.urljoin(url, location)
            continue
        if status in (401, 403):
            raise Refusal(f'{url} refused the token ({status}): has the account accepted the model\'s licence?')
        if status != 200:
            raise Refusal(f'{url} answered {status}')
        if len(body) > MAX_SMALL_FILE:
            raise Refusal(f'{url} is larger than {MAX_SMALL_FILE} bytes')
        return body
    raise Refusal(f'{url} redirected more than {MAX_REDIRECTS} times')


def check_listing(m: Dict[str, Any], listing: Dict[str, Any]) -> List[str]:
    """The official listing at the revision against the manifest (lines 180, 280)."""
    problems: List[str] = []
    if listing.get('sha') != m['revision']:
        problems.append(f'the listing is at commit {listing.get("sha")!r}, not {m["revision"]}')
    if listing.get('id') != m['repo']:
        problems.append(f'the listing is of {listing.get("id")!r}, not {m["repo"]}')
    sib = {s.get('rfilename'): s for s in listing.get('siblings') or []}
    for name, e in sorted(m['files'].items()):
        s = sib.get(name)
        if s is None:
            problems.append(f'{name} is not in the repository at the revision')
            continue
        lfs = s.get('lfs')
        size = (lfs or {}).get('size', s.get('size'))
        if size != e['size']:
            problems.append(f'{name} is {size} bytes at the revision, not {e["size"]}')
        if lfs and lfs.get('sha256') != e['sha256']:
            problems.append(f'{name} has SHA-256 {lfs.get("sha256")} at the revision, not {e["sha256"]}')
    return problems


def check_online(m: Dict[str, Any], out: str, fetch: Fetch) -> Dict[str, Any]:
    """The author's probe: the official listing, then every file but the weights into a new folder, checked."""
    base = f'{ENDPOINT}/api/models/{m["repo"]}/revision/{m["revision"]}?blobs=true'
    listing = json.loads(get_following(fetch, base).decode('utf-8'))
    problems = check_listing(m, listing)
    if problems:
        return {'repo': m['repo'], 'revision': m['revision'], 'problems': problems}
    os.makedirs(out)           # a new folder: never an existing one
    weights = m['weights']['file']
    for name in sorted(m['files']):
        if name == weights:
            continue
        body = get_following(fetch, f'{ENDPOINT}/{m["repo"]}/resolve/{m["revision"]}/{urllib.parse.quote(name)}')
        with open(os.path.join(out, name), 'xb') as f:
            f.write(body)
    result = check_folder(m, out, weights_confirmed_online=True)
    result['listing'] = 'the commit and every file at its size, each LFS file at its SHA-256'
    return result


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = p.add_subparsers(dest='mode', required=True)
    f = sub.add_parser('folder')
    f.add_argument('--manifest', required=True)
    f.add_argument('--manifest-sha256', required=True)
    f.add_argument('--dir', required=True)
    f.add_argument('--weights-confirmed-online', action='store_true')
    o = sub.add_parser('online')
    o.add_argument('--manifest', required=True)
    o.add_argument('--manifest-sha256', required=True)
    o.add_argument('--out', required=True)
    o.add_argument('--token-env', default='HF_TOKEN')
    args = p.parse_args(argv)
    try:
        m = load_manifest(args.manifest, args.manifest_sha256)
        if args.mode == 'folder':
            result = check_folder(m, args.dir, args.weights_confirmed_online)
        else:
            token = os.environ.get(args.token_env, '')
            if not token:
                raise Refusal(f'no token in the environment variable {args.token_env}')
            result = check_online(m, os.path.abspath(args.out), http_fetch(token))
        result['manifest sha256'] = args.manifest_sha256
        result['end-of-sequence'] = m['tokeniser']['end_of_sequence']
        result['verdict'] = 'PASS' if not result['problems'] else 'REFUSED'
    except Refusal as exc:
        print(json.dumps({'verdict': 'REFUSED', 'problems': [str(exc)]}, sort_keys=True))
        return EXIT_REFUSED
    except Exception as exc:
        print(json.dumps({'verdict': 'ERROR', 'error': f'{type(exc).__name__}: {exc}'}, sort_keys=True))
        return EXIT_ERROR
    print(json.dumps(result, sort_keys=True, ensure_ascii=True))
    return EXIT_OK if result['verdict'] == 'PASS' else EXIT_REFUSED


if __name__ == '__main__':
    sys.exit(main())
