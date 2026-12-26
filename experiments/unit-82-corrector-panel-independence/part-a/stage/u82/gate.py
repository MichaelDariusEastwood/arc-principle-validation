"""The start gate (text 344-55, "Starting"; design 11.3 step 1; A1; A5).

Nothing of this study runs until version 1.103 of the theory registration and this registration both read registered
on the registry, attested by a command that reads both records from the registry's public interface. `attest` reads
them with Unit 83's reader (`p21base.registration_gate.registration_record` and `registration_problems`, unchanged),
reads the theory registration's revisions (its schema responses) and finds the approved revision that registers
version 1.103, shows what was read and asks for the author's confirmation; the attestation is written once and never
replaced.

`require` is the gate every later command passes first: the reused modules hold their pinned bytes (pins.py), every
file of part A holds the bytes its manifest names or the bytes on which its chain of dated repair files ends, and the
attestation is present and confirmed.

Repairs (text 344-44 step 7 and 344-81; A5; reading R-G1). Between part A and part B the code changes only where a
registered property of the bank or a fixture of part A fails. Each such repair is a dated repair file in the
workspace's `repairs` folder, deposited on the public component before part B and never a new version of part A's
manifest: it holds the diff, the failing case and every changed file's SHA-256 before and after, with the author's
approval (`write_repair`). After part B no repair file is written or accepted: the code then changes only under the
code-defect protocol, through its own reviewed addendum, reported as a deviation with its effect. A file passes when its bytes equal its manifest's hash or the hash
on which its chain of repair files ends, by Unit 83's chain rule (`registration_gate.repair_chains`, unchanged). The
reused modules, the typing codebook and the tier-4 constants are never repairable, and a repair adds or removes no
file. Part B records the SHA-256 of every file of the code as it stands when the bank is made (`code_hashes`) and of
every repair file (`repair_record`).

Part A's time (design 4.7 item 1; A1 items 2 and 3) is the `date_created` of the first version of part A's manifest
file on the public component, as OSF's public interface serves it (`part_a_time`). Nothing is typed: the file is found
in the component's storage by its name and by the SHA-256 of this stage's manifest, read without a key; it must be the
only file of that name there and have one version only, since a removal or replacement of the manifest voids the seed
rule.
"""
import datetime
import difflib
import hashlib
import json
import re
from pathlib import Path

from p21base import registration_gate as unit83_gate

from . import config, deviations, pins

ATTESTATION = 'registration_approval.json'
MANIFEST = 'PART-A-MANIFEST.json'
PART_B = 'PART-B-COMMITMENT.json'
OSF_API = 'https://api.osf.io/v2/'
THEORY_VERSION = '1.103'                       # the theory registration's version this study needs (text 344-55, 344-86)
REPAIRS = 'repairs'
REPAIR_FIELDS = frozenset(('study_id', 'seq', 'utc', 'failing_case', 'diff', 'files', 'unchanged_statement',
                           'author_approved'))
REPAIR_FILE_FIELDS = frozenset(('file', 'before_sha256', 'after_sha256'))
NEVER_REPAIRABLE = frozenset(pins.REUSED) | {'CODEBOOK.txt', 'TIER4-CONSTANTS.json'}
MAX_PAGES = 200
_SHA256 = re.compile('[0-9a-f]{64}')


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _get(url):
    """One public record of OSF's interface, read without a key: (body, SHA-256 of the response bytes)."""
    return unit83_gate.registry_get(url)


def _moment(value):
    when = datetime.datetime.fromisoformat(str(value).replace('Z', '+00:00'))
    if when.tzinfo is None:
        raise ValueError('a time must state its zone')
    return when


# ---------------------------------------------------------------------------------------------------------------
# The attestation.
# ---------------------------------------------------------------------------------------------------------------

def theory_revisions(identifier, *, get=None):
    """A registration's revisions (its schema responses) as the registry's public interface serves them, newest first,
    with the SHA-256 of every page read."""
    get = get or _get
    url, out, reads = unit83_gate.REGISTRY + identifier + '/schema_responses/', [], []
    while url and len(reads) < MAX_PAGES:
        body, sha = get(url)
        reads.append({'url': url, 'sha256': sha})
        for item in body.get('data') or []:
            a = item.get('attributes') or {}
            out.append({'id': item.get('id'), 'reviews_state': a.get('reviews_state'),
                        'date_submitted': a.get('date_submitted'), 'date_modified': a.get('date_modified'),
                        'is_original_response': a.get('is_original_response'),
                        'revision_justification': a.get('revision_justification') or ''})
        following = (body.get('links') or {}).get('next')
        url = following if isinstance(following, str) and following else None
    return out, reads


def version_revisions(revisions, version=THEORY_VERSION):
    """The approved revisions, other than the original response, whose justification's first sentence says that they
    register `version` ("This update registers version 1.103."). A later revision that names the version in passing, as
    1.104's does ("Version 1.104 succeeds version 1.103 ..."), is not one of them."""
    words = re.compile(r'\bregisters version ' + re.escape(version) + r'(?![0-9])')
    return [r for r in revisions if r.get('reviews_state') == 'approved' and r.get('is_original_response') is not True
            and words.search(_first_sentence(r.get('revision_justification') or ''))]


def _first_sentence(text):
    text = ' '.join(str(text).split())
    end = text.find('. ')
    return text if end < 0 else text[:end + 1]


def attest(workspace, *, record_of=unit83_gate.registration_record, revisions_of=theory_revisions, confirm=input,
           show=print):
    workspace = Path(workspace)
    path = workspace / ATTESTATION
    if path.exists():
        raise RuntimeError('The attestation exists; it is written once and never replaced')
    unit = record_of(config.REGISTRATION_ID)
    theory = record_of(config.THEORY_REGISTRATION_ID)
    revisions, revision_reads = revisions_of(config.THEORY_REGISTRATION_ID)
    named = version_revisions(revisions)
    problems = ([('this unit', p) for p in unit83_gate.registration_problems(unit)]
                + [('1.103', p) for p in unit83_gate.registration_problems(theory)])
    if unit.get('registered_from') != config.COMPONENT_ID:
        problems.append(('this unit', 'registered from %s, not from the component %s'
                         % (unit.get('registered_from'), config.COMPONENT_ID)))
    if len(named) != 1:
        problems.append(('1.103', 'exactly one approved revision of %s must register version %s, and %d do'
                         % (config.THEORY_REGISTRATION_ID, THEORY_VERSION, len(named))))
    if problems:
        raise RuntimeError('STOP: the attestation cannot be written: ' + '; '.join(w + ': ' + p for w, p in problems))
    revision = named[0]
    read_utc = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')
    show('Read from the registry at ' + read_utc + ':')
    show('  this unit: %s, registered %s, from %s; title: %s' % (unit['identifier'], unit['date_registered'],
                                                                 unit['registered_from'], unit['title']))
    show('  the theory registration: %s, registered %s, public and approved' % (theory['identifier'],
                                                                                 theory['date_registered']))
    show('  its approved revision %s, submitted %s: %s' % (revision['id'], revision['date_submitted'],
                                                           _first_sentence(revision['revision_justification'])))
    if str(confirm('Type yes if these are the registrations you clicked: ')).strip().lower() != 'yes':
        raise RuntimeError('STOP: the author did not confirm what was read; nothing was written')
    record = {'study_id': config.STUDY_ID, 'registration_id': unit['identifier'],
              'date_registered': unit['date_registered'], 'registration_response_sha256': unit['response_sha256'],
              'registered_from': unit['registered_from'], 'theory_registration_id': theory['identifier'],
              'theory_date_registered': theory['date_registered'], 'theory_response_sha256': theory['response_sha256'],
              'theory_version': THEORY_VERSION, 'theory_revision_id': revision['id'],
              'theory_revision_date_submitted': revision['date_submitted'],
              'theory_revision_date_modified': revision['date_modified'],
              'theory_revision_justification': _first_sentence(revision['revision_justification']),
              'theory_revisions_read': revision_reads,
              'read_utc': read_utc, 'confirmed_by_author': True,
              'confirmed_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}
    workspace.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as f:
        f.write(json.dumps(record, indent=2) + '\n')
    return record


def _require_attestation(workspace):
    path = Path(workspace) / ATTESTATION
    if not path.is_file():
        raise RuntimeError('STOP: no attestation; run attest after both registrations read registered')
    record = json.loads(path.read_text('utf-8'))
    if record.get('study_id') != config.STUDY_ID or record.get('confirmed_by_author') is not True:
        raise RuntimeError('The attestation is not this study\'s, or the author did not confirm it')
    return record


# ---------------------------------------------------------------------------------------------------------------
# Part A's files, the repairs and the gate.
# ---------------------------------------------------------------------------------------------------------------

def manifest_files(root=None):
    """{relative path: SHA-256} of every file part A's manifest lists; {} when the manifest is absent."""
    path = (Path(root) if root is not None else pins.stage_root()) / MANIFEST
    if not path.is_file():
        return {}
    return dict(json.loads(path.read_text('utf-8')).get('files', {}))


def repair_paths(workspace):
    folder = Path(workspace) / REPAIRS
    return sorted(folder.glob('REPAIR-*.json')) if folder.is_dir() else []


def read_repairs(workspace):
    """Every dated repair file of the workspace, checked, in the order of its number. Returns (repairs, entries): each
    repair with its file name and SHA-256, and one entry a changed file in the form of Unit 83's repair log, for its
    chain rule."""
    repairs, entries = [], []
    moment_now = datetime.datetime.now(datetime.timezone.utc)
    for number, path in enumerate(repair_paths(workspace), 1):
        place = 'Repair file ' + path.name
        try:
            value = json.loads(path.read_text('utf-8'))
        except ValueError:
            value = None
        if not isinstance(value, dict) or set(value) != REPAIR_FIELDS:
            raise RuntimeError(place + ' does not hold exactly the fields of a repair file')
        if value['study_id'] != config.STUDY_ID:
            raise RuntimeError(place + ' is not this study\'s')
        if not isinstance(value['seq'], int) or isinstance(value['seq'], bool) or value['seq'] != number:
            raise RuntimeError(place + ' is out of sequence: repairs are numbered 1, 2, 3 in the order they are written')
        try:
            when = _moment(value['utc'])
        except (TypeError, ValueError):
            raise RuntimeError(place + ' needs a time that states its zone')
        if when > moment_now:
            raise RuntimeError(place + ' is dated in the future')
        for name in ('failing_case', 'diff', 'unchanged_statement'):
            if not isinstance(value[name], str) or not value[name].strip():
                raise RuntimeError(place + ' needs text in its field ' + name)
        if value['author_approved'] is not True:
            raise RuntimeError(place + ' is not approved by the author')
        if not isinstance(value['files'], list) or not value['files']:
            raise RuntimeError(place + ' names no changed file')
        for changed in value['files']:
            if not isinstance(changed, dict) or set(changed) != REPAIR_FILE_FIELDS or not isinstance(changed['file'], str):
                raise RuntimeError(place + ' lists a changed file without its path and its two hashes')
            for name in ('before_sha256', 'after_sha256'):
                if not isinstance(changed[name], str) or not _SHA256.fullmatch(changed[name]):
                    raise RuntimeError(place + ' needs a SHA-256 in lower-case hexadecimal in ' + name)
            if changed['before_sha256'] == changed['after_sha256']:
                raise RuntimeError(place + ' records no change to ' + changed['file'])
            entries.append({'seq': len(entries) + 1, 'utc': value['utc'], 'file': changed['file'],
                            'replaced_sha256': changed['before_sha256'], 'new_sha256': changed['after_sha256'],
                            'failing_case': value['failing_case'], 'unchanged_statement': value['unchanged_statement'],
                            'author_approved': True, 'line': number})
        repairs.append({'name': path.name, 'sha256': _sha(path), 'seq': number, 'utc': value['utc'],
                        'files': [c['file'] for c in value['files']]})
    return repairs, entries


def repaired_hashes(workspace, root=None):
    """For each repaired file, the SHA-256 on which its chain of repair files ends (Unit 83's `repair_chains`, which
    refuses a file the manifest does not list, a file never repairable, and an entry that does not continue its
    file's chain)."""
    _, entries = read_repairs(workspace)
    if not entries:
        return {}
    return unit83_gate.repair_chains(entries, manifest_files(root), set(NEVER_REPAIRABLE))


def repair_record(workspace):
    """Every repair file's name, number, time, changed files and SHA-256, for part B."""
    return read_repairs(workspace)[0]


def manifest_problems(root=None, repaired=None):
    """Every file of part A whose bytes equal neither its manifest's hash nor the end of its repair chain, or that is
    absent; and every Python file of u82 the manifest does not list."""
    root = Path(root) if root is not None else pins.stage_root()
    if not (root / MANIFEST).is_file():
        return ['part A\'s manifest is absent']
    files = manifest_files(root)
    repaired = repaired or {}
    out = []
    for rel, expected in sorted(files.items()):
        target = root / rel
        if not target.is_file():
            out.append(rel + ': absent')
            continue
        actual = _sha(target)
        if actual != expected and actual != repaired.get(rel):
            out.append(rel + (': bytes equal neither the manifest nor the end of its repair chain' if rel in repaired
                              else ': bytes differ from the manifest'))
    for p in sorted((root / 'u82').rglob('*.py')):
        rel = p.relative_to(root).as_posix()
        if rel not in files:
            out.append(rel + ': not in the manifest')
    return out


def _after_part_b(workspace):
    """The repair files part B does not record, once part B is written: none may stand (reading R-G1)."""
    path = Path(workspace) / PART_B
    if not path.is_file():
        return []
    recorded = {(r.get('name'), r.get('sha256')) for r in json.loads(path.read_text('utf-8')).get('repair_files') or []}
    return [r['name'] for r in read_repairs(workspace)[0] if (r['name'], r['sha256']) not in recorded]


def require(workspace=None, root=None):
    pins.require(root)
    if workspace is not None:
        later = _after_part_b(workspace)
        if later:
            raise RuntimeError('STOP: repair files that part B does not record: ' + ', '.join(later)
                               + '; after part B the code changes only under the code-defect protocol')
    repaired = repaired_hashes(workspace, root) if workspace is not None else {}
    found = manifest_problems(root, repaired)
    if found:
        raise RuntimeError('STOP: part A is not the deposited code: ' + '; '.join(found))
    if workspace is not None:
        _require_attestation(workspace)
    return True


def code_hashes(root=None):
    """The SHA-256 of every file part A's manifest lists, as it stands now: the code that makes the bank (A5 item 3)."""
    root = Path(root) if root is not None else pins.stage_root()
    return {rel: _sha(root / rel) for rel in sorted(manifest_files(root))}


def write_repair(workspace, before, failing_case, unchanged_statement, *, root=None, confirm=input, show=print):
    """Write the next dated repair file (text 344-44 step 7; A5 item 2): the diff, the failing case and every changed
    file's SHA-256 before and after, approved by the author. `before` is a folder that holds each changed file as it
    stood before this repair (as deposited with part A, or as the last repair left it), at its path under the stage.
    The repair is also written to the deviation record. Once part B is written no repair is made here: after part B
    the code changes only under the code-defect protocol, through its own reviewed addendum, and the change is reported
    as a deviation with its effect (text 344-79, 344-81; reading R-G1)."""
    if (Path(workspace) / PART_B).exists():
        raise RuntimeError('STOP: part B is written; after part B the code changes only under the code-defect protocol, '
                           'through its own reviewed addendum, reported as a deviation with its effect')
    pins.require(root)
    _require_attestation(workspace)
    root = Path(root) if root is not None else pins.stage_root()
    files = manifest_files(root)
    if not files:
        raise RuntimeError('STOP: part A\'s manifest is absent')
    for name, text in (('failing case', failing_case), ('statement of what it leaves unchanged', unchanged_statement)):
        if not isinstance(text, str) or not text.strip():
            raise RuntimeError('STOP: a repair states its ' + name)
    unlisted = [p.relative_to(root).as_posix() for p in sorted((root / 'u82').rglob('*.py'))
                if p.relative_to(root).as_posix() not in files]
    if unlisted:
        raise RuntimeError('STOP: a repair adds no file: ' + ', '.join(unlisted))
    chain = repaired_hashes(workspace, root)
    changed, diffs = [], []
    for rel, registered in sorted(files.items()):
        target = root / rel
        expected = chain.get(rel, registered)
        if not target.is_file():
            raise RuntimeError('STOP: a repair removes no file: ' + rel)
        actual = _sha(target)
        if actual == expected:
            continue
        if rel in NEVER_REPAIRABLE:
            raise RuntimeError('STOP: ' + rel + ' is never repairable')
        prior = Path(before) / rel
        if not prior.is_file() or _sha(prior) != expected:
            raise RuntimeError('STOP: the folder of files before the repair does not hold %s with the SHA-256 %s'
                               % (rel, expected))
        diffs.append(''.join(difflib.unified_diff(prior.read_text('utf-8').splitlines(True),
                                                  target.read_text('utf-8').splitlines(True), 'a/' + rel, 'b/' + rel)))
        changed.append({'file': rel, 'before_sha256': expected, 'after_sha256': actual})
    if not changed:
        raise RuntimeError('STOP: no file of part A differs from its manifest or its last repair; there is nothing to '
                           'record')
    seq = len(repair_paths(workspace)) + 1
    moment = datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0)
    record = {'study_id': config.STUDY_ID, 'seq': seq, 'utc': moment.isoformat(), 'failing_case': failing_case.strip(),
              'diff': ''.join(diffs), 'files': changed, 'unchanged_statement': unchanged_statement.strip(),
              'author_approved': False}
    show('Repair %d, %s: %d file(s) changed:' % (seq, record['utc'], len(changed)))
    for c in changed:
        show('  %s: %s to %s' % (c['file'], c['before_sha256'], c['after_sha256']))
    show('  the failing case: ' + record['failing_case'])
    show('  what it leaves unchanged: ' + record['unchanged_statement'])
    if str(confirm('Type yes if this repair answers the failing case and changes no registered choice: ')).strip().lower() != 'yes':
        raise RuntimeError('STOP: the author did not approve the repair; nothing was written')
    record['author_approved'] = True
    folder = Path(workspace) / REPAIRS
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / ('REPAIR-%03d-%s.json' % (seq, moment.strftime('%Y%m%dT%H%M%SZ')))
    data = json.dumps(record, indent=2, ensure_ascii=False).encode('utf-8') + b'\n'
    with path.open('xb') as f:
        f.write(data)
    deviations.Record(workspace).append({'kind': 'repair', 'repair': path.name,
                                         'sha256': hashlib.sha256(data).hexdigest(),
                                         'files': [c['file'] for c in changed]})
    return path, record


# ---------------------------------------------------------------------------------------------------------------
# Part A's time.
# ---------------------------------------------------------------------------------------------------------------

def part_a_time(manifest_sha256, *, component=config.COMPONENT_ID, get=None):
    """Part A's time, read from OSF's public interface without a key (text 344-44 step 1; A1 items 2 and 3): the
    `date_created` of the first version of the one file of the component's storage named PART-A-MANIFEST.json, which
    must hold this stage's manifest bytes and have one version only. Returns the record of what was read."""
    get = get or _get
    reads, named, queue = [], [], [OSF_API + 'nodes/' + component + '/files/osfstorage/']
    while queue and len(reads) < MAX_PAGES:
        url = queue.pop(0)
        body, sha = get(url)
        reads.append({'url': url, 'sha256': sha})
        for item in body.get('data') or []:
            a = item.get('attributes') or {}
            if a.get('kind') == 'folder':
                related = (((item.get('relationships') or {}).get('files') or {}).get('links') or {}).get('related') or {}
                href = related.get('href') if isinstance(related, dict) else related
                if isinstance(href, str):
                    queue.append(href)
            elif a.get('name') == MANIFEST:
                named.append({'file_id': item.get('id'), 'path': a.get('materialized_path'),
                              'sha256': ((a.get('extra') or {}).get('hashes') or {}).get('sha256'),
                              'current_version': a.get('current_version')})
        following = (body.get('links') or {}).get('next')
        if isinstance(following, str) and following:
            queue.append(following)
    if not named:
        raise RuntimeError('STOP: the public component %s holds no file named %s; part A is not deposited, or the '
                           'component is not public' % (component, MANIFEST))
    if len(named) > 1:
        raise RuntimeError('STOP: the component holds %d files named %s; part A\'s manifest must be one file '
                           '(A1 item 3)' % (len(named), MANIFEST))
    entry = named[0]
    if entry['sha256'] != manifest_sha256:
        raise RuntimeError('STOP: the deposited manifest (sha256 %s) is not this stage\'s (sha256 %s)'
                           % (entry['sha256'], manifest_sha256))
    if str(entry['current_version']) != '1':
        raise RuntimeError('STOP: part A\'s manifest file is at version %s; a replacement of the manifest voids the '
                           'seed rule (A1 item 3)' % entry['current_version'])
    url = OSF_API + 'files/' + str(entry['file_id']) + '/versions/'
    body, sha = get(url)
    reads.append({'url': url, 'sha256': sha})
    versions = body.get('data') or []
    total = ((body.get('links') or {}).get('meta') or {}).get('total')
    firsts = [v for v in versions if str(v.get('id')) == '1']
    if len(versions) != 1 or not firsts or total not in (None, 1):
        raise RuntimeError('STOP: part A\'s manifest file lists more than its first version; a replacement voids the '
                           'seed rule (A1 item 3)')
    created = (firsts[0].get('attributes') or {}).get('date_created')
    if not isinstance(created, str) or not created.strip():
        raise RuntimeError('STOP: the first version of part A\'s manifest carries no date_created')
    return {'component': component, 'file_id': entry['file_id'], 'path': entry['path'],
            'manifest_sha256': manifest_sha256, 'versions': 1, 'date_created': created,
            'read_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'), 'reads': reads}
