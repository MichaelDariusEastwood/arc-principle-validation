#!/usr/bin/env python3
"""Unit 87's model fetch: each model by its repository and revision, refusing weights whose SHA-256 differs from the
value the run passes. The registration text (Study design, The models) fixes each model 'by its repository, its
revision and the SHA-256 of its weights', and 'a load whose weights differ is refused'.

  python3 u87_model_fetch.py fetch  --files-json F --files-json-sha256 H --dest D [--token-env HF_TOKEN]
  python3 u87_model_fetch.py verify --files-json F --files-json-sha256 H --dest D

The files list F names the model and every file of it the run uses, with each file's SHA-256 and size:

  {"repo": "<owner>/<name>", "revision": "<40-character commit>",
   "files": {"model.safetensors": {"sha256": "...", "size": ...}, "config.json": {...}, ...}}

It comes from the code addendum's manifest and is read only once its own SHA-256 matches H (u87_sealed). The revision
must be a full commit name, never a branch or a tag, which can move. Only the files the list names are fetched, the
weights must be safetensors (a pickle format, which can run code when loaded, is refused), and the list must name
at least one weights file.

Each file is fetched over HTTPS from https://huggingface.co/<repo>/resolve/<revision>/<file>, with the read token in
the Authorization header for huggingface.co itself and nowhere else. A redirect is followed by hand, to HTTPS only,
and never carries the token. The bytes stream to a partial file while they are hashed; a file whose SHA-256 or size
differs is removed and refused; a file that matches takes its name by a rename. A file already in place is checked
again and kept only if it matches; one that differs is refused and left for a person to look at, never overwritten.
The folder then holds exactly the listed files, which u87_sealed.verify_tree checks once more, and a record of the
fetch is written beside the folder (never inside it).

It runs on the instance, as a job of its own through the runner, so that the weights reach the network volume once.
The token reaches its environment through the runner's launch command only; it is never printed, logged or written.
The User-Agent names the tool and nothing else.

Standard library only. Python 3.9 or later. Written for T2-research on 6 December 2026 and not yet run (Gate Zero).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import http.client
import json
import os
import re
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

from u87_sealed import SealedRefusal, check_rel, read_verified_json, verify_file, verify_tree

ENDPOINT = 'https://huggingface.co'
TOKEN_HOST = 'huggingface.co'
USER_AGENT = 'eden-u87-run/0.1'           # no email address and no personal identifier (the lab's privacy rule)
REPO = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$')
REVISION = re.compile(r'^[0-9a-f]{40}$')
HEX64 = re.compile(r'^[0-9a-f]{64}$')
ENV_NAME = re.compile(r'^[A-Za-z_][A-Za-z0-9_]{0,127}$')
PICKLE_SUFFIXES = ('.bin', '.pt', '.pth', '.pkl', '.pickle', '.ckpt')
WEIGHT_SUFFIX = '.safetensors'
CHUNK = 8 * 1024 * 1024
MAX_REDIRECTS = 5
ATTEMPTS = 3
TIMEOUT_SECONDS = 60
O_CLOEXEC = getattr(os, 'O_CLOEXEC', 0)
EXIT_OK, EXIT_ERROR, EXIT_REFUSED = 0, 1, 4


class FetchRefusal(Exception):
    """The model is not the model the run names, or it cannot be fetched safely. Nothing unverified is kept."""


class _Transient(Exception):
    """A failure of the network or the server that a later try may not meet."""


class _NoRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[no-untyped-def]
        return None


def utc() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def load_list(path: str, sha256: str) -> Tuple[str, str, Dict[str, Tuple[str, int]]]:
    """The files list, read only once its SHA-256 matches. (repo, revision, {file: (SHA-256, size)})."""
    doc = read_verified_json(path, sha256, 1024 * 1024)
    if not isinstance(doc, dict):
        raise FetchRefusal('the files list is not a JSON object')
    repo, revision, files = doc.get('repo'), doc.get('revision'), doc.get('files')
    if not isinstance(repo, str) or not REPO.match(repo):
        raise FetchRefusal(f'{repo!r} is not a repository name of the form owner/name')
    if not isinstance(revision, str) or not REVISION.match(revision):
        raise FetchRefusal('the revision is a full 40-character commit name, never a branch or a tag')
    if not isinstance(files, dict) or not files:
        raise FetchRefusal('the files list names no files')
    out: Dict[str, Tuple[str, int]] = {}
    for rel, entry in files.items():
        check_rel(rel)
        if rel.lower().endswith(PICKLE_SUFFIXES):
            raise FetchRefusal(f'{rel} is in a pickle format, which can run code when loaded; only safetensors '
                               'weights are fetched')
        if not isinstance(entry, dict):
            raise FetchRefusal(f'{rel} has no entry giving its SHA-256 and size')
        sha, size = entry.get('sha256'), entry.get('size')
        if not isinstance(sha, str) or not HEX64.match(sha) or not isinstance(size, int) or isinstance(size, bool) \
                or size < 0:
            raise FetchRefusal(f'{rel} has no SHA-256 of 64 lower-case hexadecimal characters and size in the list')
        out[rel] = (sha, size)
    if not any(rel.endswith(WEIGHT_SUFFIX) for rel in out):
        raise FetchRefusal('the files list names no safetensors weights')
    return repo, revision, out


def _opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirects(),
                                       urllib.request.HTTPSHandler(context=ssl.create_default_context()))


def _open_following(opener: urllib.request.OpenerDirector, url: str, token: str) -> Any:
    """GET url, following up to MAX_REDIRECTS redirects by hand: HTTPS only, and the token to huggingface.co only."""
    for _ in range(MAX_REDIRECTS + 1):
        parts = urllib.parse.urlsplit(url)
        if parts.scheme != 'https' or not parts.hostname:
            raise FetchRefusal('a redirect to an address that is not HTTPS was refused')
        req = urllib.request.Request(url, method='GET')
        req.add_header('User-Agent', USER_AGENT)
        if parts.hostname == TOKEN_HOST:
            req.add_unredirected_header('Authorization', 'Bearer ' + token)
        try:
            return opener.open(req, timeout=TIMEOUT_SECONDS)
        except urllib.error.HTTPError as e:
            code, location = e.code, e.headers.get('Location') if e.headers is not None else None
            e.close()
            if code in (301, 302, 303, 307, 308):
                if not location:
                    raise FetchRefusal(f'a redirect ({code}) came without its address') from None
                url = urllib.parse.urljoin(url, location)
                continue
            if code in (401, 403):
                raise FetchRefusal(f'Hugging Face refused the file ({code}): the token may lack access to this gated '
                                   'model, whose licence the account holder accepts on the model\'s own page') from None
            if code == 404:
                raise FetchRefusal('Hugging Face has no such file at this revision (404)') from None
            raise _Transient(f'HTTP {code}') from None
        except (urllib.error.URLError, http.client.HTTPException, OSError) as e:
            raise _Transient(type(e).__name__) from None
    raise FetchRefusal(f'more than {MAX_REDIRECTS} redirects')


def _remove(path: str) -> None:
    if os.path.lexists(path):
        os.unlink(path)


def fetch_one(opener: urllib.request.OpenerDirector, repo: str, revision: str, rel: str, sha256: str, size: int,
              dest: str, token: str) -> str:
    """Fetch one file into dest, or keep the one in place if it matches. 'fetched' or 'kept'."""
    final = os.path.join(dest, rel)
    if os.path.lexists(final):
        try:
            verify_file(final, sha256, size)
        except SealedRefusal as e:
            raise FetchRefusal(f'{rel} is in place already and differs ({e}); it was left for a person to look at, '
                               'never overwritten') from None
        return 'kept'
    os.makedirs(os.path.dirname(final), exist_ok=True)
    partial = final + '.partial'
    url = f'{ENDPOINT}/{repo}/resolve/{revision}/{urllib.parse.quote(rel)}'
    for attempt in range(1, ATTEMPTS + 1):
        _remove(partial)
        digest, got = hashlib.sha256(), 0
        try:
            resp = _open_following(opener, url, token)
            try:
                fd = os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | O_CLOEXEC, 0o644)
                with os.fdopen(fd, 'wb') as f:
                    while True:
                        try:
                            chunk = resp.read(CHUNK)
                        except (http.client.HTTPException, OSError) as e:
                            raise _Transient(type(e).__name__) from None
                        if not chunk:
                            break
                        got += len(chunk)
                        if got > size:
                            raise FetchRefusal(f'{rel} at {revision} is longer than its listed {size} bytes; it was '
                                               'refused and removed')
                        digest.update(chunk)
                        f.write(chunk)
                    f.flush()
                    os.fsync(f.fileno())
            finally:
                resp.close()
        except _Transient as e:
            _remove(partial)
            if attempt == ATTEMPTS:
                raise FetchRefusal(f'{rel} could not be fetched in {ATTEMPTS} tries (the last: {e})') from None
            time.sleep(15 * attempt)
            continue
        except BaseException:
            _remove(partial)
            raise
        if got != size or digest.hexdigest() != sha256:
            _remove(partial)
            raise FetchRefusal(f'{rel} at {revision} has SHA-256 {digest.hexdigest()} and {got} bytes, not {sha256} '
                               f'and {size}; it was refused and removed')
        if os.path.lexists(final):
            _remove(partial)
            raise FetchRefusal(f'{rel} appeared while it was fetched; nothing was replaced')
        os.rename(partial, final)
        return 'fetched'
    raise FetchRefusal(f'{rel} could not be fetched')


def fetch_model(repo: str, revision: str, files: Dict[str, Tuple[str, int]], dest: str, token: str,
                list_sha256: str) -> Dict[str, Any]:
    if os.path.islink(dest) or (os.path.lexists(dest) and not os.path.isdir(dest)):
        raise FetchRefusal(f'{dest} is not a folder (a link is never followed)')
    os.makedirs(dest, exist_ok=True)
    opener = _opener()
    done: Dict[str, str] = {}
    for rel, (sha, size) in sorted(files.items()):
        done[rel] = fetch_one(opener, repo, revision, rel, sha, size, dest, token)
    sizes = verify_tree(dest, {rel: sha for rel, (sha, _) in files.items()})
    for rel, (_, size) in files.items():
        if sizes[rel] != size:
            raise FetchRefusal(f'{rel} has {sizes[rel]} bytes after the fetch, not {size}')
    listed = {rel: {'sha256': sha, 'size': size, 'how': done[rel]} for rel, (sha, size) in sorted(files.items())}
    record = {'schema': 'u87-model-fetch/1', 'utc': utc(), 'repo': repo, 'revision': revision,
              'files_list_sha256': list_sha256, 'dest': dest, 'files': listed}
    record_path = f'{dest.rstrip(os.sep)}.fetch-record-{utc().replace(":", "")}.json'
    fd = os.open(record_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | O_CLOEXEC, 0o644)
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        f.write(json.dumps(record, sort_keys=True, indent=1) + '\n')
        f.flush()
        os.fsync(f.fileno())
    return {'repo': repo, 'revision': revision, 'fetched': sorted(r for r, how in done.items() if how == 'fetched'),
            'kept': sorted(r for r, how in done.items() if how == 'kept'), 'record': record_path}


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description='Unit 87 model fetch by repository, revision and SHA-256')
    sub = parser.add_subparsers(dest='cmd', required=True)
    for name in ('fetch', 'verify'):
        p = sub.add_parser(name)
        p.add_argument('--files-json', required=True)
        p.add_argument('--files-json-sha256', required=True)
        p.add_argument('--dest', required=True)
        if name == 'fetch':
            p.add_argument('--token-env', default='HF_TOKEN')
    args = parser.parse_args(argv)
    try:
        repo, revision, files = load_list(args.files_json, args.files_json_sha256)
        if args.cmd == 'fetch':
            if not ENV_NAME.match(args.token_env):
                raise FetchRefusal('the token is named by an environment variable name')
            token = os.environ.get(args.token_env, '')
            if not token or any(ch.isspace() or ord(ch) < 32 for ch in token):
                raise FetchRefusal(f'the environment variable {args.token_env} is not set to a token; the runner '
                                   'passes it from the keychain')
            result = fetch_model(repo, revision, files, os.path.abspath(args.dest), token, args.files_json_sha256)
        else:
            sizes = verify_tree(os.path.abspath(args.dest), {rel: sha for rel, (sha, _) in files.items()})
            if any(sizes[rel] != size for rel, (_, size) in files.items()):
                raise FetchRefusal('a file has the listed SHA-256 but not the listed size')
            result = {'repo': repo, 'revision': revision, 'verified': len(sizes)}
        print(json.dumps(result, sort_keys=True))
        return EXIT_OK
    except (FetchRefusal, SealedRefusal) as e:
        print(f'refused: {e}', file=sys.stderr)
        return EXIT_REFUSED


if __name__ == '__main__':
    sys.exit(main())
