#!/usr/bin/env python3
"""Unit 87's environment check: the interpreter and every installed distribution against the lock.

  python3 -I u87_image_check.py --lock u87_image_lock.json [--lock-sha256 H] [--no-libraries] [--site FOLDER]

Registration draft 38 (e5e16bb7):
  line 184: "both calculations judge ladder answers with the same interpreter in the same environment image, which the
            code addendum pins";
  line 188: "The Unicode Character Database is the version of the pinned Python interpreter in the code addendum's
            environment. The record prints that version, and the second calculation uses the same.";
  line 192: the optimiser's state "held in 8 bits by a library and version fixed in the code addendum";
  line 210: "the training, evaluation and analysis software is frozen by hash in the code addendum, with the version of
            every library it loads".

It refuses (exit 4) unless: the interpreter is the lock's Python version; its Unicode Character Database
(unicodedata.unidata_version) is the lock's; every locked distribution is installed at exactly its locked version; and
no other distribution is installed beyond the published image's allowance (pip). --site names a folder of installed
distributions to read beside the interpreter's own: the environment on the network volume, which u87_env_install checks
so before the folder takes its name; an image built from the Dockerfile needs none. Without --no-libraries it also
imports torch, transformers and bitsandbytes and requires each module's own version to equal the lock's, and prints the
CUDA version torch was built with and every visible card's name (a card need not be visible: neither the install nor
the build needs one). It prints one JSON object on its last line of standard output, every distribution's version among
its values. It reads no network, no key and no file but the lock.

Standard library only; Python 3.9 or later. Written on 17 December 2026; --site and
the versions on 23 December 2026.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import site
import sys
import unicodedata
from typing import Any, Dict, List, Mapping, Optional

EXIT_OK, EXIT_ERROR, EXIT_REFUSED = 0, 1, 4
LIBRARIES = ('torch', 'transformers', 'bitsandbytes')     # the three the training and reading code imports


def canon(name: str) -> str:
    """A distribution name in its normalised form (PEP 503): lower case, runs of '-', '_' and '.' as one '-'."""
    return re.sub(r'[-_.]+', '-', name).lower()


def read_lock(path: str, sha256: Optional[str]) -> Dict[str, Any]:
    """The lock, read whole; refused if its SHA-256 is given and differs (line 210: frozen by hash)."""
    with open(path, 'rb') as f:
        data = f.read(4 * 1024 * 1024 + 1)
    if len(data) > 4 * 1024 * 1024:
        raise ValueError('the lock is larger than 4 MiB')
    if sha256 is not None and hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError('the lock is not the one named: its SHA-256 differs')
    lock = json.loads(data.decode('utf-8'))
    if not isinstance(lock, dict) or lock.get('schema') != 'u87-image-lock/1':
        raise ValueError('the file is not a u87-image-lock/1 lock')
    return lock


def compare(lock: Mapping[str, Any], python_version: str, unicode_version: str,
            installed: Mapping[str, str]) -> List[str]:
    """Every difference between the lock and what is installed, as sentences; none means the image is the lock's.
    installed maps each distribution's normalised name to its version (lines 184, 188, 192, 210)."""
    problems: List[str] = []
    want_py = lock['python']['version']
    want_ucd = lock['python']['unicode_version']
    if python_version != want_py:
        problems.append(f'the interpreter is Python {python_version}, not {want_py}')
    if unicode_version != want_ucd:
        problems.append(f'the Unicode Character Database is {unicode_version}, not {want_ucd} (line 188)')
    locked = {canon(p['name']): p['version'] for p in lock['packages']}
    if len(locked) != len(lock['packages']):
        problems.append('the lock names a distribution twice')
    for name, version in sorted(locked.items()):
        got = installed.get(name)
        if got is None:
            problems.append(f'{name} {version} is not installed')
        elif got != version:
            problems.append(f'{name} is installed at {got}, not {version}')
    allowed = {canon(n) for n in lock.get('base_distributions_allowed', [])}
    for name in sorted(set(installed) - set(locked) - allowed):
        problems.append(f'{name} {installed[name]} is installed and the lock does not name it')
    return problems


def installed_distributions() -> Dict[str, str]:
    """Every distribution the interpreter can see, by normalised name; a name seen twice at two versions is kept as
    the text 'A|B' so that compare refuses it."""
    from importlib import metadata
    out: Dict[str, str] = {}
    for dist in metadata.distributions():
        name = dist.metadata.get('Name')
        if not name:
            continue
        key = canon(name)
        out[key] = dist.version if key not in out or out[key] == dist.version else out[key] + '|' + dist.version
    return out


def library_report(lock: Mapping[str, Any]) -> Dict[str, Any]:
    """Each library's own version, the CUDA version torch was built with and the visible cards (line 210)."""
    locked = {canon(p['name']): p['version'] for p in lock['packages']}
    report: Dict[str, Any] = {'problems': []}
    for lib in LIBRARIES:
        module = __import__(lib)
        got = str(getattr(module, '__version__', ''))
        report[lib] = got
        if got.split('+')[0] != locked[lib]:
            report['problems'].append(f'{lib} reports version {got}, not {locked[lib]}')
    import torch
    report['torch_cuda'] = str(torch.version.cuda)
    report['cards'] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] \
        if torch.cuda.is_available() else []
    return report


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--lock', required=True)
    p.add_argument('--lock-sha256')
    p.add_argument('--no-libraries', action='store_true', help='compare metadata only; import no library')
    p.add_argument('--site', help='a folder of installed distributions, read beside the interpreter\'s own')
    args = p.parse_args(argv)
    try:
        lock = read_lock(args.lock, args.lock_sha256)
        with open(args.lock, 'rb') as f:
            lock_sha256 = hashlib.sha256(f.read()).hexdigest()
        python_version = '%d.%d.%d' % sys.version_info[:3]
        if args.site:
            site.addsitedir(args.site)
        installed = installed_distributions()
        result: Dict[str, Any] = {
            'python': python_version, 'unicode version': unicodedata.unidata_version,
            'lock sha256': lock_sha256,
            'distributions': len(lock['packages']), 'versions': installed,
        }
        problems = compare(lock, python_version, unicodedata.unidata_version, installed)
        if not args.no_libraries:
            report = library_report(lock)
            problems += report.pop('problems')
            result['libraries'] = report
        result['problems'] = problems
        result['verdict'] = 'PASS' if not problems else 'REFUSED'
    except Exception as exc:  # the check never guesses: any failure to read is an error, reported whole
        print(json.dumps({'verdict': 'ERROR', 'error': f'{type(exc).__name__}: {exc}'}, sort_keys=True))
        return EXIT_ERROR
    print(json.dumps(result, sort_keys=True, ensure_ascii=True))
    return EXIT_OK if not problems else EXIT_REFUSED


if __name__ == '__main__':
    sys.exit(main())
