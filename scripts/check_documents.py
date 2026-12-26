#!/usr/bin/env python3
"""Check the repository's documents against its files. Standard library only; run from anywhere:

    python3 scripts/check_documents.py

It reads files, runs no study code and makes no network call. It checks five things.

1. Paths. Every relative link in a current Markdown page leads to a file, a folder or a heading that exists, and
   so does every path a page gives in backticks, taken from the page's own folder, from a folder above it, or as
   the end of a path below it.
2. Hash lists. Every list of SHA-256 values agrees with the files it names. A list that cannot be read, that holds
   no hash, or that has a line which is no hash entry is a fault: a damaged list must never pass in silence.
3. Counts. EXPERIMENTS-INDEX.md names every file of every home and counts them rightly; every folder of
   experiments/ has its row in experiments/README.md; the number of documents and of experiment homes that the
   README files print is the number in the tree.
4. Verdicts. A study whose results address stands in the index has its verdict, in the agreed words, in README.md
   and in its own guide. A page that says P21 is supported (Unit 83) gives beside it what Unit 83b, the same
   counted test on three providers, did not decide.
5. Papers. A paper folder's README.md that quotes The ARC Theory quotes a sentence its current text still holds,
   links each companion file that stands in the folder, names a PDF that the hash list covers where it says how to
   check it, and does not name Unit 83 without Unit 83b.

The tables below hold what the check needs to be told: lists that describe files kept elsewhere, names that a
command writes and the repository does not hold, and the verdicts' words. Each entry says why it is there, and an
entry that is no longer needed is itself reported.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import posixpath
import re
import subprocess
import sys
import urllib.parse
import zipfile

INDEX = 'EXPERIMENTS-INDEX.md'
FRONT = 'README.md'
STATEMENT = 'papers/The-ARC-Theory/The-ARC-Theory.txt'
PDF_LIST = 'docs/paper-pdf-sha256sums.txt'

# Pages kept as they were deposited, or as records: their words are not corrected, so they are not checked.
FROZEN = (
    r'(^|/)_?archive/',
    r'^experiments/eden-lab-engine/',
    r'^experiments/unit-[^/]+/(part-a|code-addendum|registered|publication-guide)/',
    r'^docs/osf/folders/',
    r'^papers/ARC-Theory-Predictions-Registration/ARC-Theory-Predictions-Registration\.md$',
)
# Paths a page names that are not in the repository, each with its reason.
NOT_HERE = {
    ('experiments/cauchy-unification__Paper-VII/results/cross_library_replication_status.md', 'results/cross_validation_R_results.json'):
        'the R script would write it, and it has not been run',
    ('papers/Paper-VII-Cauchy-Unification/results/cross_library_replication_status.md', 'results/cross_validation_R_results.json'):
        'the R script would write it, and it has not been run',
    ('papers/Paper-VII-Cauchy-Unification/results/cross_library_replication_status.md', 'scripts/cross_validate_fits.R'):
        'the note is a copy of the one in experiments/cauchy-unification__Paper-VII/, where the script stands',
    ('papers/Paper-VIII-The-Load-Bearing-Proof/experiments/REPRODUCE.md', 'code/weight/training-data'):
        'the generator writes it',
    ('papers/Paper-X-Coupled-CoScaling-Correction/REPRODUCIBILITY.md', 'code/results/verdicts.json'): 'make verify writes it',
    ('papers/Paper-X-Coupled-CoScaling-Correction/REPRODUCIBILITY.md', 'code/results/report.txt'): 'make verify writes it',
    ('papers/Paper-X-Coupled-CoScaling-Correction/experiments/RUN_REAL_MODEL_EXPERIMENT.md', 'results/realmodel_v2'):
        'a run of version 2 writes it, and none has been made',
}
# Lists that name files standing in another folder of the repository.
OTHER_BASE = {
    'docs/paper-pdf-sha256sums.txt': '',
    'papers/publication-manifest.json': '',
    'experiments/unit-83b-counted-p21-three-providers/code-addendum/stage/parent/unit-83-registration_manifest.json': 'experiments/unit-83-counted-p21/registered/',
}
# Lists of an archive's members: they are checked inside the archive.
IN_ARCHIVE = {
    'papers/Paper-X-Coupled-CoScaling-Correction/verification/Paper-X-Theorem-Verification-2026-10-19-MANIFEST.json':
        'papers/Paper-X-Coupled-CoScaling-Correction/verification/Paper-X-Theorem-Verification-2026-10-19.zip',
    'papers/Paper-X-Coupled-CoScaling-Correction/verification/Paper-X-Theorem-Verification-2026-10-19-SHA256SUMS.txt':
        'papers/Paper-X-Coupled-CoScaling-Correction/verification/Paper-X-Theorem-Verification-2026-10-19.zip',
}
# Lists some of whose files are kept elsewhere: what stands here is checked, and the rest is not missed.
PARTIAL = {
    'experiments/unit-83-counted-p21/publication-guide/UPLOAD-SET-SHA256.txt': 'lists the results component on OSF',
    'experiments/unit-83-counted-p21/historical-recovery/CODE-SHA256.json': 'lists the recovery amendment, part of which is on OSF only',
}
# Lists that record how files stood on an earlier date.
DATED = {
    'instruments/evidence/2026-09-06-runner-battery-a1-a9/MANIFEST.json': 'the code as it stood on 6 September 2026; instruments/README.md says which files have changed since',
}
# Files with the name of a hash list that hold no hash, each with what it is.
NO_HASHES = {
    'experiments/cauchy-unification__Paper-VII/data/canonical_50_domain_manifest.json': 'the list of the fifty domains tested',
    'experiments/cauchy-unification__Paper-VII/preregistration/next_extension_manifest.json': 'a list of candidate domains',
    'experiments/cauchy-unification__Paper-VII/preregistration/osf_attachment_manifest.json': 'the plan of an upload that was not made',
    'experiments/honey-architecture__Paper-VI/results/honey_provenance_pack/HONEY_PROVENANCE_MAP.json': 'a map of where passages came from',
    'papers/Paper-VIII-The-Load-Bearing-Proof/results/gated_selfmod_manifest.json': 'the list of the runs and their results',
}
# Single entries that differ from the file today, each with its reason.
DIFFERS = {
    ('experiments/cauchy-unification__Paper-VII/preregistration/file_checksums.txt', '../results/cross_library_replication_status.md'):
        'edited on 4 September 2026 to take out a local folder path; the README of that home says so',
}

P21 = ("P21 is supported by the programme's own run on the access axis, family-dependent, with its mechanism axis not evaluable "
       "and a recovery rule amended mid-run (Unit 83), and was not decided by the second run, whose interval contained the "
       "registered tolerance and whose mechanism axis was unsupported (Unit 83b).")
P21_LONG = ("on the access axis, family-dependent, with its mechanism axis not evaluable and its recovery rule amended after the run "
            "had begun, so that collection could go on with GPT-6 Luna, the one engine whose own widening cleared the tolerance",
            "did not decide P21: the interval for the widening contained the registered tolerance, one of its three engines was "
            "excluded at the first look, and its mechanism axis was unsupported")
P17 = ("P17 is refuted by the programme's own run, within the one panel of two that gave a reading (Unit 82), as an excess in joint "
       "misses not attributed to shared substrate.")
P17_LONG = ("within the panel of GPT-6 Luna under three review procedures, the one panel of two that gave a reading",
            "The excess is not attributed to shared substrate")
UNIT_06 = 'one of its two runs could not start, so it is reported as administratively incomplete'
# results address: the study, the words README.md gives, and the longer words its own guide may give instead.
VERDICTS = {
    '10.17605/OSF.IO/4BPHG': ('Unit 06, the corrector-class audit', UNIT_06, ()),
    '10.17605/OSF.IO/98HKR': ('Unit 83, the counted test of in-loop correction with depth', P21, P21_LONG),
    '10.17605/OSF.IO/8WBQA': ('Unit 83b, the same counted test on three providers', P21, P21_LONG),
    '10.17605/OSF.IO/RTYXS': ('Unit 82, a counted test of corrector-panel independence', P17, P17_LONG),
}
NUMBERS = {w: n for n, w in enumerate('zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen '
                                      'sixteen seventeen eighteen nineteen twenty'.split())}


HASH = re.compile(r'[0-9a-f]{64}|[0-9a-f]{40}')


def digest(data, like):
    """The hash of these bytes in the form the list uses: git's id for them where it holds 40 characters, else SHA-256."""
    if len(like) == 40:
        return hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest()
    return hashlib.sha256(data).hexdigest()


class Folder:
    """The files under a root folder, by their path from it. In a clone, what git ignores (a run's own output) is left out."""
    def __init__(self, root):
        self.root = Path(root)

    def files(self):
        if (self.root / '.git').exists():
            try:
                listed = subprocess.run(['git', '-C', str(self.root), 'ls-files', '-z', '--cached', '--others', '--exclude-standard'],
                                        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True).stdout.decode('utf-8', 'surrogateescape')
                return sorted({p for p in listed.split('\0') if p and (self.root / p).is_file()})
            except (OSError, subprocess.CalledProcessError):
                pass   # no git here: read the folder itself
        skip = {'.git', '__pycache__', '.pytest_cache', 'node_modules', '.venv'}
        return sorted(p.relative_to(self.root).as_posix() for p in self.root.rglob('*')
                      if p.is_file() and p.name != '.DS_Store' and not skip & set(p.relative_to(self.root).parts))

    def read(self, path):
        return (self.root / path).read_bytes()


def flat(text):
    return re.sub(r'\s+', ' ', text)


def slug(heading):
    heading = re.sub(r'\[([^\]]*)\]\([^)]*\)', r'\1', re.sub(r'[`*]', '', heading).strip().lower())
    return re.sub(r'[^\w\- ]', '', heading).replace(' ', '-')


def anchors(text):
    seen, out = {}, set()
    for heading in re.findall(r'^#+ (.+?)\s*$', text, re.M):
        name = slug(heading)
        out.add(name if name not in seen else f'{name}-{seen[name]}')
        seen[name] = seen.get(name, 0) + 1
    return out | set(re.findall(r'<a (?:id|name)="([^"]+)"', text))


class Check:
    def __init__(self, tree):
        self.tree, self.found = tree, []
        self.files = tree.files()
        self.present = set(self.files)
        self.folders = {''}
        for path in self.files:
            folder = posixpath.dirname(path)
            while folder:
                self.folders.add(folder)
                folder = posixpath.dirname(folder)
        self.top = {f.split('/')[0] for f in self.folders if f}
        self.done = {}

    def fail(self, where, what):
        self.found.append(f'{where}: {what}')

    def text(self, path):
        return self.tree.read(path).decode('utf-8', 'replace') if path in self.present else ''

    def stands(self, path):
        return path in self.present or path in self.folders

    def below(self, folder, name):
        start = folder + '/' if folder else ''
        return any(p.startswith(start) and p.endswith('/' + name) for p in (*self.files, *self.folders)) if start else False

    def pages(self):
        return [p for p in self.files if p.endswith('.md') and not any(re.search(f, p) for f in FROZEN)]

    # 1. paths
    def paths(self):
        count, used = 0, set()
        for page in self.pages():
            text = re.sub(r'^(```|~~~).*?^\1[^\n]*$', '', self.text(page), flags=re.M | re.S)
            here = posixpath.dirname(page)
            for target in re.findall(r'\]\(<?([^)>\s]+)>?(?:\s+"[^"]*")?\)', re.sub(r'`[^`\n]*`', lambda m: m.group(0).replace('](', ']\0('), text)):
                if re.match(r'[a-zA-Z][a-zA-Z0-9+.-]*:', target):
                    continue
                name, _, anchor = target.partition('#')
                full = posixpath.normpath(posixpath.join(here, urllib.parse.unquote(name))) if name else page
                count += 1
                if full != '.' and not self.stands(full):
                    self.fail(page, f'the link to {target} leads nowhere')
                elif anchor and full.endswith('.md') and full in self.present and anchor not in anchors(self.text(full)):
                    self.fail(page, f'the link to {target} names a heading that is not there')
            if page == INDEX:
                continue   # its lists are checked home by home, under counts
            for name in re.findall(r'`([^`\s]+)`', text):
                if '/' not in name or re.search(r'[<>*{}$|=()\\,;:@]|^[-~/.\d]', name):
                    continue
                if not (re.search(r'\.[A-Za-z][A-Za-z0-9]{0,8}$', name) or name.endswith('/') or name.split('/')[0] in self.top):
                    continue
                name = name.rstrip('/')
                first, above = name.split('/')[0], [here]
                while above[-1]:
                    above.append(posixpath.dirname(above[-1]))
                count += 1
                if any(self.stands(posixpath.normpath(posixpath.join(folder, name))) for folder in above) or self.below(here, name):
                    continue
                if any(self.stands(posixpath.join(folder, first)) for folder in above):   # it names a folder that is here, so it is ours
                    if (page, name) in NOT_HERE:
                        used.add((page, name))
                    else:
                        self.fail(page, f'names {name}, which is not in the repository')
        for page, name in set(NOT_HERE) - used:
            if page in self.present:
                self.fail(page, f'the exception for {name} in this check is no longer needed')
        self.done['paths'] = count

    # 2. hash lists
    def entries(self, path):
        """The pairs of a name and a hash that a list holds, or None where the list cannot be read (the fault is noted here)."""
        raw = self.text(path)
        if path.endswith('.json'):
            try:
                data = json.loads(raw)
            except ValueError:
                self.fail(path, 'cannot be read as JSON, so nothing it lists is checked')
                return None
            out = []

            def walk(node, key=None):
                if isinstance(node, dict):
                    name = node.get('path') or node.get('file')
                    if isinstance(node.get('sha256'), str):
                        out.append((name or key, node['sha256']))
                        return
                    # {file name: hash}: once one entry of the object is a hash, every string under a file's name must be
                    # one, so a hash that has lost a character is named here and not passed over. A hash is a SHA-256 or
                    # git's own id for the file's bytes (40 characters).
                    under = {k: v for k, v in node.items() if isinstance(v, str) and re.search(r'\.\w+$|/', k)}
                    listed = any(HASH.fullmatch(v) for v in under.values())
                    for k, v in node.items():
                        if k in under and HASH.fullmatch(v):
                            out.append((k, v))
                        elif k in under and (listed or re.fullmatch(r'[0-9A-Fa-f]{32,}', v)):
                            self.fail(path, f'the hash of {k} is not a whole hash: {v[:64]}')
                        else:
                            walk(v, k)
                elif isinstance(node, list):
                    for v in node:
                        walk(v, key)
            walk(data)
            return [(n, h) for n, h in out if n]
        out = []
        for number, line in enumerate(raw.splitlines(), 1):
            entry = re.match(r'([0-9a-f]{64})[ ]+\*?(.+)$', line)
            if entry:
                out.append((entry.group(2).strip(), entry.group(1)))
            elif line.strip() and not line.lstrip().startswith('#'):
                self.fail(path, f'line {number} is no hash entry: {line.strip()[:60]}')
        return out

    def lists(self):
        number = values = 0
        for path in self.files:
            name = path.split('/')[-1]
            if not re.search(r'sha256|checksum|manifest|provenance', name, re.I) or not name.endswith(('.txt', '.sha256', '.json')):
                continue
            pairs = self.entries(path)
            if pairs is None:
                continue
            if not pairs and path not in NO_HASHES:
                self.fail(path, 'has the name of a hash list and holds no hash')
            elif pairs and path in NO_HASHES:
                self.fail(path, 'holds hashes, and this check is told that it holds none')
            if not pairs or path in DATED:
                continue
            number += 1
            base = OTHER_BASE.get(path, posixpath.dirname(path))
            members = None
            if path in IN_ARCHIVE:
                with zipfile.ZipFile(io.BytesIO(self.tree.read(IN_ARCHIVE[path]))) as archive:
                    members = {n: archive.read(n) for n in archive.namelist()}
            for entry, value in pairs:
                full = posixpath.normpath(posixpath.join(base, entry))
                values += 1
                if members is not None:
                    data = members.get(entry)
                else:
                    data = self.tree.read(full) if full in self.present else None
                actual = None if data is None else digest(data, value)
                if actual is None and path not in PARTIAL:
                    self.fail(path, f'lists {entry}, which is not there')
                elif actual is not None and actual != value and (path, entry) not in DIFFERS:
                    self.fail(path, f'the hash of {entry} is not the file\'s: the file is {actual}')
                elif actual == value and (path, entry) in DIFFERS:
                    self.fail(path, f'the exception for {entry} in this check is no longer needed')
        self.done['hash lists'], self.done['hashes'] = number, values

    # 3. counts
    def counts(self):
        if INDEX not in self.present:
            return
        homes = 0
        index = self.text(INDEX)
        listed = set(re.findall(r'^\| \[`([^`]+)`\]', index, re.M))
        parts = re.split(r'^### ', index, flags=re.M)[1:]
        for part in parts:
            head = re.match(r'`([^`]+/)`', part)
            if not head:
                continue
            home, homes = head.group(1), homes + 1
            mine = [p[len(home):] for p in self.files if p.startswith(home)]
            total = re.search(r'^(\d+) files?(, all listed\.)?', part, re.M)
            if not total:
                self.fail(INDEX, f'{home} has no count of its files')
                continue
            if int(total.group(1)) != len(mine):
                self.fail(INDEX, f'{home} is said to hold {total.group(1)} files and holds {len(mine)}')
            named = set(re.findall(r'`([^`]+)`', part))
            if total.group(2):
                for path in mine:
                    if path not in named:
                        self.fail(INDEX, f'{home}{path} is not listed')
            for line in re.findall(r'^- (`[^\n]*?`): ', part, re.M):
                for path in re.findall(r'`([^`]+)`', line):
                    if not re.search(r'[*<>]', path) and not self.stands((home + path).rstrip('/')):
                        self.fail(INDEX, f'lists {home}{path}, which is not in the repository')
            if listed and home not in listed:
                self.fail(INDEX, f'{home} has a list and no row in the table of homes')
        for home in sorted(listed - {re.match(r'`([^`]+)`', p).group(1) for p in parts if p.startswith('`')}):
            self.fail(INDEX, f'{home} has a row in the table of homes and no list')
        self.done['homes'] = homes
        folders = sorted({p.split('/')[1] for p in self.files if p.startswith('experiments/') and p.count('/') > 1})
        guide = self.text('experiments/README.md')
        for folder in folders:
            if f'| `{folder}` |' not in guide:
                self.fail('experiments/README.md', f'has no row for {folder}')
        runs = [f for f in folders if '__Paper' in f or '__Papers' in f or '__Foundational' in f or f.startswith('unit-')]
        papers = len({p.split('/')[1] for p in self.files if p.startswith('papers/') and p.count('/') > 1})
        for page, pattern, actual, what in (
                (FRONT, r'(\w+)\s+experiment homes', len(runs), 'experiment homes'),
                (FRONT, r'(\d+) document folders', papers, 'document folders'),
                ('papers/README.md', r'one folder per document, (\d+) in all', papers, 'document folders')):
            for word in re.findall(pattern, self.text(page)):
                said = int(word) if word.isdigit() else NUMBERS.get(word.lower())
                if said is not None and said != actual:
                    self.fail(page, f'says {word} {what}; there are {actual}')

    # 4. verdicts
    def says(self, text, short, long):
        text = flat(text)
        return short in text or (bool(long) and all(part in text for part in long))

    def verdicts(self):
        index, front = self.text(INDEX), self.text(FRONT)
        guides = {}
        for page in self.files:
            if re.fullmatch(r'experiments/unit-[^/]+/(README|READ-FIRST)\.md', page):
                guides.setdefault(posixpath.dirname(page), []).append(self.text(page))
        addresses = sorted(set(re.findall(r'results DOI (10\.17605/OSF\.IO/\w+)', index)))
        for address in addresses:
            if address not in VERDICTS:
                self.fail(INDEX, f'gives results at {address}, and this check holds no words for their verdict')
                continue
            study, short, long = VERDICTS[address]
            if not self.says(front, short, ()) or address not in front:
                self.fail(FRONT, f'does not give the verdict of {study} in the agreed words, with its results at {address}')
            for folder, texts in guides.items():
                section = re.search(r'^### `' + re.escape(folder) + r'/`.*?(?=^### |\Z)', index, re.M | re.S)
                if section and f'results record on OSF (DOI {address})' in section.group(0) and not any(self.says(t, short, long) for t in texts):
                    self.fail(folder, f'its guide does not give the verdict of {study} in the agreed words')
        for page in self.pages():
            text = flat(self.text(page))
            if re.search(r'P21\b[^.]{0,40}\bis supported|P21 is\s+supported|supports P21\b', text) and not self.says(text, P21, P21_LONG):
                self.fail(page, 'says P21 is supported and does not give, in the agreed words, what Unit 83b did not decide')
        self.done['studies'] = len(addresses)

    # 5. papers
    def papers(self):
        def letters(text):
            return re.sub(r'[\s\u00ad\u2010-]+', '', text.replace('\u2019', "'").replace('\u2018', "'"))
        statement = letters(self.text(STATEMENT))
        hashed = set(re.findall(r'^[0-9a-f]{64} +\*?(\S+)$', self.text(PDF_LIST), re.M))
        pages = [p for p in self.files if re.fullmatch(r'papers/[^/]+/README\.md', p)]
        for page in pages:
            text, here = self.text(page), posixpath.dirname(page)
            for quoted in re.findall(r'^From The ARC Theory \(version [^)]*\)[^\n]*\n+((?:>[^\n]*\n)+)', text, re.M):
                if statement and letters(re.sub(r'^> ?', '', quoted, flags=re.M)) not in statement:
                    self.fail(page, 'quotes a sentence of The ARC Theory that its current text does not hold')
            links = set(re.findall(r'\]\(([^)\s]+)\)', text))
            for path in self.files:
                name = path[len(here) + 1:]
                if path.startswith(here + '/') and '-record-of-earlier-versions' in name and name not in links:
                    self.fail(page, f'does not link {name}, which stands in its folder')
            if PDF_LIST in text and not any(f'{here}/{name}' in hashed for name in links if name.endswith('.pdf')):
                self.fail(page, f'sends a reader to {PDF_LIST}, which does not hold its PDF')
            if re.search(r'Unit 83(?!b)\b', text) and 'Unit 83b' not in text:
                self.fail(page, 'names Unit 83 and not Unit 83b, the same counted test on three providers')
        self.done['paper pages'] = len(pages)

    def run(self):
        self.paths()
        self.lists()
        self.counts()
        self.verdicts()
        self.papers()
        return self.found


def main(arguments=None):
    parser = argparse.ArgumentParser(description='Check the repository\'s documents against its files.')
    parser.add_argument('--root', default=str(Path(__file__).resolve().parents[1]), help='the folder to check (default: this repository)')
    check = Check(Folder(parser.parse_args(arguments).root))
    for line in check.run():
        print('FAIL', line)
    print(', '.join(f'{number} {name}' for name, number in check.done.items()) + ' checked;',
          f'{len(check.found)} to mend' if check.found else 'nothing to mend')
    return 1 if check.found else 0


if __name__ == '__main__':
    sys.exit(main())
