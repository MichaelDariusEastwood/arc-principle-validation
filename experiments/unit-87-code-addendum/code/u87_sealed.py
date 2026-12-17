#!/usr/bin/env python3
"""Unit 87's sealed-file loader: a file is read by the path it is given, and its bytes are handed on only after their
SHA-256 matches the value passed in. Otherwise the file is refused, and nothing of it is returned.

The check and the read are one act. The bytes are read once, through a descriptor opened without following a link,
hashed in memory and compared, and only then returned or parsed, so the bytes used are the bytes checked and no file
can change between its check and its use. No hash is ever written into this code: every expected value comes from the
caller, which takes it from the sealed record of the seed step or from the code addendum's manifest.

The same rule serves every file the run reads by its hash: the sealed batteries and the ladder (read only by the run's
own code), the generated files, the frozen recipe, the inputs lists, the model manifests and the checkpoint manifests.
verify_file streams a large file (a model's weights) through the hash without holding it; verify_tree checks a whole
folder against its list, refusing a missing file, a changed file, a link and any file the list does not name.

The loader never logs, prints or records what a file holds; a refusal names the path and the two hashes only.

Standard library only. Python 3.9 or later. Written for T2-research on 6 December 2026 and not yet run (Gate Zero).
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import stat
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

HEX64 = re.compile(r'^[0-9a-f]{64}$')
REL_PATH = re.compile(r'^[A-Za-z0-9._@+-]{1,128}(?:/[A-Za-z0-9._@+-]{1,128}){0,31}$')
DEFAULT_LIMIT = 512 * 1024 * 1024
CHUNK = 8 * 1024 * 1024
O_CLOEXEC = getattr(os, 'O_CLOEXEC', 0)


class SealedRefusal(Exception):
    """A file is not the file its SHA-256 names, or it cannot be read safely. Nothing of it was returned."""


def _expected(sha256: Any) -> str:
    if not isinstance(sha256, str) or not HEX64.match(sha256):
        raise SealedRefusal('an expected SHA-256 is 64 lower-case hexadecimal characters, passed in by the caller')
    return sha256


def _open_plain(path: Any) -> int:
    if not isinstance(path, str) or not path:
        raise SealedRefusal('a file is named by its path')
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | O_CLOEXEC)
    except OSError as e:
        raise SealedRefusal(f'{path} could not be opened ({type(e).__name__}); a link is never followed') from None
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise SealedRefusal(f'{path} is not a plain file')
    return fd


def read_verified(path: str, sha256: str, max_bytes: int = DEFAULT_LIMIT) -> bytes:
    """The file's bytes, returned only once their SHA-256 equals sha256. A file above max_bytes is refused unread."""
    want = _expected(sha256)
    fd = _open_plain(path)
    try:
        parts: List[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, CHUNK)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise SealedRefusal(f'{path} is larger than the {max_bytes} bytes allowed for it')
            parts.append(chunk)
    finally:
        os.close(fd)
    data = b''.join(parts)
    got = hashlib.sha256(data).hexdigest()
    if not hmac.compare_digest(got, want):
        raise SealedRefusal(f'{path} has SHA-256 {got}, not {want}; it was refused and nothing of it was returned')
    return data


def read_verified_text(path: str, sha256: str, max_bytes: int = DEFAULT_LIMIT, encoding: str = 'utf-8') -> str:
    try:
        return read_verified(path, sha256, max_bytes).decode(encoding)
    except UnicodeDecodeError:
        raise SealedRefusal(f'{path} matches its SHA-256 but is not {encoding} text') from None


def _no_constants(name: str) -> Any:
    raise ValueError(f'{name} is not a JSON value')


def read_verified_json(path: str, sha256: str, max_bytes: int = DEFAULT_LIMIT) -> Any:
    text = read_verified_text(path, sha256, max_bytes)
    try:
        return json.loads(text, parse_constant=_no_constants)
    except ValueError:
        raise SealedRefusal(f'{path} matches its SHA-256 but is not JSON') from None


def read_verified_jsonl(path: str, sha256: str, max_bytes: int = DEFAULT_LIMIT) -> List[Any]:
    """One JSON value a line. Only the final line break may end in an empty line; any other empty line is refused."""
    lines = read_verified_text(path, sha256, max_bytes).split('\n')
    if lines and lines[-1] == '':
        lines.pop()
    out: List[Any] = []
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            raise SealedRefusal(f'{path} has an empty line at line {number}')
        try:
            out.append(json.loads(line, parse_constant=_no_constants))
        except ValueError:
            raise SealedRefusal(f'{path} line {number} is not JSON') from None
    return out


def sha256_file(path: str) -> Tuple[str, int]:
    """A plain file's SHA-256 and size, streamed, never through a link."""
    fd = _open_plain(path)
    try:
        h, size = hashlib.sha256(), 0
        while True:
            chunk = os.read(fd, CHUNK)
            if not chunk:
                break
            h.update(chunk)
            size += len(chunk)
        return h.hexdigest(), size
    finally:
        os.close(fd)


def verify_file(path: str, sha256: str, size: Optional[int] = None) -> int:
    """Check a large file without holding it: its SHA-256 (and its size, where given) or a refusal. Its size."""
    want = _expected(sha256)
    got, n = sha256_file(path)
    if not hmac.compare_digest(got, want):
        raise SealedRefusal(f'{path} has SHA-256 {got}, not {want}')
    if size is not None and n != size:
        raise SealedRefusal(f'{path} has {n} bytes, not {size}')
    return n


def check_rel(rel: Any) -> str:
    """A path inside a folder: plain components only, never '.' or '..', never absolute."""
    if not isinstance(rel, str) or not REL_PATH.match(rel) or any(p in ('.', '..') for p in rel.split('/')):
        raise SealedRefusal(f'{rel!r} is not a path inside a folder')
    return rel


def verify_tree(root: str, expected: Mapping[str, str], allow_extra: Iterable[str] = ()) -> Dict[str, int]:
    """Check a folder against its list: every listed file present, plain and matching its SHA-256; no link, no other
    kind of entry, and no file the list does not name beyond allow_extra. Each file's size."""
    if not isinstance(root, str) or os.path.islink(root) or not os.path.isdir(root):
        raise SealedRefusal(f'{root!r} is not a folder (a link is never followed)')
    wanted = {check_rel(rel): _expected(sha) for rel, sha in dict(expected).items()}
    if not wanted:
        raise SealedRefusal('a folder is checked against a list that names its files')
    extra_ok = {check_rel(rel) for rel in allow_extra}
    seen: List[str] = []
    stack = ['']
    while stack:
        rel_dir = stack.pop()
        with os.scandir(os.path.join(root, rel_dir) if rel_dir else root) as it:
            for entry in it:
                rel = f'{rel_dir}/{entry.name}' if rel_dir else entry.name
                if entry.is_symlink():
                    raise SealedRefusal(f'{rel} under {root} is a link')
                if entry.is_dir(follow_symlinks=False):
                    stack.append(rel)
                elif entry.is_file(follow_symlinks=False):
                    seen.append(rel)
                else:
                    raise SealedRefusal(f'{rel} under {root} is not a plain file')
    unlisted = sorted(set(seen) - set(wanted) - extra_ok)
    if unlisted:
        raise SealedRefusal(f'{root} holds files its list does not name: {unlisted[:10]}')
    missing = sorted(set(wanted) - set(seen))
    if missing:
        raise SealedRefusal(f'{root} lacks files its list names: {missing[:10]}')
    return {rel: verify_file(os.path.join(root, rel), sha) for rel, sha in sorted(wanted.items())}
