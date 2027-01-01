#!/usr/bin/env python3
"""Unit 87 (zfdjq): every SHA-256 a guide prints, against the file it stands for.

The run is started by a command that names its files by their SHA-256 (line 250, "uploads the frozen code and data by
hash"; the binding and the run config are read at no other). Where such a file changes and a guide that prints its hash
does not, the command is refused as printed, on the day it is given. This program reads the guides as text, starts
nothing, and names each printed hash that is no longer its file's. It is given the lab folder's guides once that folder
has been rebuilt; tests/test_u87_rehearsals.py gives it the documents beside the code.

  python3 -I -B u87_printed_hashes.py --files FOLDER [--files FOLDER ...] [--every] GUIDE [GUIDE ...]

Two rules:
  a pair    where a text names a file and then its hash by one option, --binding PATH --binding-sha256 HEX in a command
            or the same words in a list, HEX is the SHA-256 of the file of that name;
  --every   every other SHA-256 the guide prints whole is that of a file whose name the same guide prints: for the lab
            folder's guides, which print no hash of anything else. (The code's own documents do: a sealed file's, an
            earlier version's, a wheel's.)

A file is looked for by its name in each folder given, and in each code archive there (.tar) that the guide names. Only
files the guides name are opened. Prints one line for each hash that is wrong; exit 0 where none is, 1 where one is, 2
where a guide or a folder is not there. Standard library only; Python 3.9 or later. No network, no key.
"""
import argparse
import hashlib
import os
import re
import sys
import tarfile
from typing import Dict, List, Sequence, Set

PAIR = re.compile(r'--([a-z][a-z0-9-]*)[\s",=]+([^\s",]+)[\s",]+--\1-sha256[\s",=]+([0-9a-f]{64})(?![0-9a-f])')
HASH = re.compile(r'(?<![0-9a-f:])[0-9a-f]{64}(?![0-9a-f])')         # sha256:HEX is an image's digest, no file's
NAME = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]*\.[A-Za-z0-9]+')


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def hashes_of(names: Set[str], folders: Sequence[str]) -> Dict[str, Set[str]]:
    """The SHA-256 of every file of one of these names in the folders, and in the archives of these names there."""
    found: Dict[str, Set[str]] = {}
    for folder in folders:
        for d, subs, files in os.walk(folder):
            subs[:] = sorted(s for s in subs if s != '__pycache__')
            for n in sorted(set(files) & names):
                path = os.path.join(d, n)
                with open(path, 'rb') as f:
                    found.setdefault(n, set()).add(sha256(f.read()))
                if n.endswith('.tar'):
                    with tarfile.open(path) as tar:
                        for m in tar:
                            inside = os.path.basename(m.name)
                            if m.isfile() and inside in names:
                                found.setdefault(inside, set()).add(sha256(tar.extractfile(m).read()))
    return found


def wrong(text: str, folders: Sequence[str], every: bool = False) -> List[str]:
    """Each printed hash that is not its file's, as a sentence that begins with its line's number."""
    pairs = [(text.count('\n', 0, m.start(3)) + 1, m.group(1), os.path.basename(m.group(2)), m.group(3))
             for m in PAIR.finditer(text)]
    named = set(n for _line, _option, n, _sha in pairs)
    files = hashes_of(named | (set(NAME.findall(text)) if every else set()), folders)
    out = []
    for line, option, name, printed in pairs:
        if name not in files:
            out.append('line %d: --%s-sha256 is for %s, which is not in the folders given' % (line, option, name))
        elif printed not in files[name]:
            out.append('line %d: --%s-sha256 is %s, and %s is %s' % (
                line, option, printed, name, ' or '.join(sorted(files[name]))))
    if every:
        known = set(h for hashes in files.values() for h in hashes)
        in_a_pair = set((line, printed) for line, _option, _name, printed in pairs)
        for m in HASH.finditer(text):
            line = text.count('\n', 0, m.start()) + 1
            if m.group(0) not in known and (line, m.group(0)) not in in_a_pair:
                out.append('line %d: %s is the SHA-256 of no file this guide names' % (line, m.group(0)))
    return out


def main(argv: Sequence[str] = None) -> int:
    ap = argparse.ArgumentParser(prog='u87_printed_hashes.py',
                                 description='Unit 87: the hashes a guide prints, against the files they stand for')
    ap.add_argument('--files', action='append', required=True, metavar='FOLDER')
    ap.add_argument('--every', action='store_true')
    ap.add_argument('guides', nargs='+', metavar='GUIDE')
    a = ap.parse_args(argv)
    absent = [p for p in a.files if not os.path.isdir(p)] + [p for p in a.guides if not os.path.isfile(p)]
    if absent:
        sys.stderr.write('refused: not there: %s\n' % ', '.join(absent))
        return 2
    bad = read = 0
    for path in a.guides:
        with open(path, encoding='utf-8') as f:
            text = f.read()
        read += len(HASH.findall(text)) if a.every else len(PAIR.findall(text))
        for words in wrong(text, a.files, a.every):
            print('%s, %s' % (path, words))
            bad += 1
    print('%d printed hashes read in %d guides, %d of them not the file\'s' % (read, len(a.guides), bad))
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
