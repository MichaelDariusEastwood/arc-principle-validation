"""The start gate: the addendum's files, Unit 83's reused files, the dated repair files and the author's confirmation
of the registry record (fields 344-14, 344-40, 344-44 and 344-55).

The code addendum (344-55, step 3) is every file of the stage with its SHA-256, listed in ADDENDUM-MANIFEST.json, which
tools/make_manifest.py makes by command. Unit 83's registered packages, p21base and p21lane, sit beside the new
package byte for byte; 344-40 reuses them "unchanged by SHA-256 from the files archived with Unit 83's registration",
so the gate checks each of them against Unit 83's registered manifest (its SHA-256 013d7008..., carried in the stage
as parent/unit-83-registration_manifest.json) as well as against the addendum's manifest.

Repairs (344-55): between the addendum and the bank commitment the code may change only where a registered property of
the bank or one of the code's own tests fails; each repair is a dated repair file holding the change (a unified diff),
the failing case and every changed file's SHA-256 before and after, approved by the author, deposited on the public
component before the bank commitment, never a new version of the addendum's manifest; the bank commitment records the
SHA-256 of the code that made the bank and of every repair file. The repair-file form, its checks and the chain rule
follow Unit 82's reviewed gate (its u82/gate.py) and Unit 83's registration_gate.repair_chains (reused unchanged).
Never repairable: the configuration (a value of the text is never a defect), the manifests, and Unit 83's reused files
(a change to one would no longer be Unit 83's registered code). A repair adds or removes no file. Once the bank
commitment is written no repair file is accepted.

The confirmation (344-55, step 5): the run reads this registration's record from the registry's public interface
(identifier, date registered, public and approved), shows what it read for the author's confirmation and refuses
otherwise. It reads with it the component's public state, the addendum's time, the files the component holds and the
component's log of changes of privacy (the last at or before the addendum's time a change to public, none to private
since), so that the conditions of the bank rule are read, never typed. The record is written once, and read again
just before the bank is drawn (`reread_registration`).
"""
import datetime
import difflib
import hashlib
import json
import re
from pathlib import Path

from p21base import registration_gate as unit83_gate
from p21base.common import GateError

from . import cfg, osf

MANIFEST = 'ADDENDUM-MANIFEST.json'
CONFIRMATION = 'registration_confirmation.json'
COMMITMENT = 'bank_commitment.json'
REPAIRS = 'repairs'
REPAIR_FIELDS = frozenset(('study_id', 'seq', 'utc', 'failing_case', 'diff', 'files', 'unchanged_statement',
                           'author_approved'))
REPAIR_FILE_FIELDS = frozenset(('file', 'before_sha256', 'after_sha256'))
PACKAGES = ('p21base', 'p21lane', 'p21b')
REUSED_PACKAGES = ('p21base', 'p21lane')
_SHA256 = re.compile('[0-9a-f]{64}')


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _moment(value):
    when = datetime.datetime.fromisoformat(str(value).replace('Z', '+00:00'))
    if when.tzinfo is None:
        raise ValueError('a time must state its zone')
    return when


def manifest_path(root=None):
    return (Path(root) if root is not None else cfg.stage_root()) / MANIFEST


def manifest_files(root=None):
    """{relative path: SHA-256} of every file the addendum's manifest lists; {} when the manifest is absent."""
    path = manifest_path(root)
    if not path.is_file():
        return {}
    value = json.loads(path.read_text('utf-8'))
    if value.get('study_id') != cfg.STUDY_ID:
        raise GateError('the addendum\'s manifest is not this study\'s')
    return dict(value.get('files') or {})


def manifest_sha256(root=None):
    return _sha(manifest_path(root))


def never_repairable(rel):
    return (rel in (cfg.CONFIG_REL, MANIFEST) or rel.startswith('parent/')
            or rel.split('/', 1)[0] in REUSED_PACKAGES)


def parent_problems(root=None, config=None):
    """Every reused file of Unit 83 whose bytes are not those of Unit 83's registered manifest (344-40)."""
    root = Path(root) if root is not None else cfg.stage_root()
    config = config or cfg.load_config(root)
    parent = config['parent']
    path = root / parent['manifest_file']
    if not path.is_file() or _sha(path) != parent['manifest_sha256']:
        return ['Unit 83\'s registered manifest is absent or not the registered one (sha256 %s)' % parent['manifest_sha256']]
    registered = json.loads(path.read_text('utf-8'))['files']
    out = []
    for package in REUSED_PACKAGES:
        for p in sorted((root / package).rglob('*.py')):
            rel = p.relative_to(root).as_posix()
            if rel not in registered:
                out.append(rel + ': not a file of Unit 83\'s registered code')
            elif _sha(p) != registered[rel]:
                out.append(rel + ': bytes differ from Unit 83\'s registered code')
    return out


def repair_paths(workspace):
    folder = Path(workspace) / REPAIRS
    return sorted(folder.glob('REPAIR-*.json')) if folder.is_dir() else []


def read_repairs(workspace):
    """Every dated repair file of the workspace, checked, in the order of its number: (repairs, entries), each entry
    one changed file in the form of Unit 83's repair log, for its chain rule."""
    repairs, entries = [], []
    moment_now = datetime.datetime.now(datetime.timezone.utc)
    for number, path in enumerate(repair_paths(workspace), 1):
        place = 'Repair file ' + path.name
        try:
            value = json.loads(path.read_text('utf-8'))
        except ValueError:
            value = None
        if not isinstance(value, dict) or set(value) != REPAIR_FIELDS:
            raise GateError(place + ' does not hold exactly the fields of a repair file')
        if value['study_id'] != cfg.STUDY_ID:
            raise GateError(place + ' is not this study\'s')
        if not isinstance(value['seq'], int) or isinstance(value['seq'], bool) or value['seq'] != number:
            raise GateError(place + ' is out of sequence: repairs are numbered 1, 2, 3 in the order they are written')
        try:
            when = _moment(value['utc'])
        except (TypeError, ValueError):
            raise GateError(place + ' needs a time that states its zone')
        if when > moment_now:
            raise GateError(place + ' is dated in the future')
        for name in ('failing_case', 'diff', 'unchanged_statement'):
            if not isinstance(value[name], str) or not value[name].strip():
                raise GateError(place + ' needs text in its field ' + name)
        if value['author_approved'] is not True:
            raise GateError(place + ' is not approved by the author')
        if not isinstance(value['files'], list) or not value['files']:
            raise GateError(place + ' names no changed file')
        for changed in value['files']:
            if not isinstance(changed, dict) or set(changed) != REPAIR_FILE_FIELDS or not isinstance(changed['file'], str):
                raise GateError(place + ' lists a changed file without its path and its two hashes')
            for name in ('before_sha256', 'after_sha256'):
                if not isinstance(changed[name], str) or not _SHA256.fullmatch(changed[name]):
                    raise GateError(place + ' needs a SHA-256 in lower-case hexadecimal in ' + name)
            if changed['before_sha256'] == changed['after_sha256']:
                raise GateError(place + ' records no change to ' + changed['file'])
            entries.append({'seq': len(entries) + 1, 'utc': value['utc'], 'file': changed['file'],
                            'replaced_sha256': changed['before_sha256'], 'new_sha256': changed['after_sha256'],
                            'failing_case': value['failing_case'], 'unchanged_statement': value['unchanged_statement'],
                            'author_approved': True, 'line': number})
        repairs.append({'name': path.name, 'sha256': _sha(path), 'seq': number, 'utc': value['utc'],
                        'files': [c['file'] for c in value['files']]})
    return repairs, entries


def repaired_hashes(workspace, root=None):
    """For each repaired file, the SHA-256 on which its chain of repair files ends (Unit 83's repair_chains)."""
    _, entries = read_repairs(workspace)
    if not entries:
        return {}
    files = manifest_files(root)
    fixed = {rel for rel in files if never_repairable(rel)}
    try:
        return unit83_gate.repair_chains(entries, files, fixed)
    except RuntimeError as exc:
        raise GateError(str(exc))


def manifest_problems(root=None, repaired=None):
    """Every file of the addendum whose bytes equal neither its manifest's hash nor the end of its repair chain, or
    that is absent; and every Python file of the three packages the manifest does not list."""
    root = Path(root) if root is not None else cfg.stage_root()
    if not manifest_path(root).is_file():
        return ['the addendum\'s manifest is absent']
    files = manifest_files(root)
    repaired = repaired or {}
    out = []
    for rel, expected in sorted(files.items()):
        target = root / rel
        relative = Path(rel)
        if relative.is_absolute() or '..' in relative.parts:
            out.append(rel + ': an unsafe path')
            continue
        if not target.is_file():
            out.append(rel + ': absent')
            continue
        actual = _sha(target)
        if actual != expected and actual != repaired.get(rel):
            out.append(rel + (': bytes equal neither the manifest nor the end of its repair chain' if rel in repaired
                              else ': bytes differ from the manifest'))
    for package in PACKAGES:
        for p in sorted((root / package).rglob('*.py')):
            rel = p.relative_to(root).as_posix()
            if rel not in files:
                out.append(rel + ': not in the manifest')
    return out


def code_hashes(root=None):
    """The SHA-256 of every file the manifest lists, as it stands now: the code that makes the bank (344-55)."""
    root = Path(root) if root is not None else cfg.stage_root()
    return {rel: _sha(root / rel) for rel in sorted(manifest_files(root))}


def _after_commitment(workspace):
    path = Path(workspace) / COMMITMENT
    if not path.is_file():
        return []
    recorded = {(r.get('name'), r.get('sha256')) for r in json.loads(path.read_text('utf-8')).get('repair_files') or []}
    return [r['name'] for r in read_repairs(workspace)[0] if (r['name'], r['sha256']) not in recorded]


LOOK_REPAIRABLE = ('p21b/analysis.py', 'p21b/serving.py', 'p21b/score.py', 'p21b/sentences.py')


def look_repaired(workspace, freeze_record):
    """The look-failure rule, as registered for Unit 83 (344-55: "A look that cannot be computed is met by the repair
    rule as registered for Unit 83"): after the runtime freeze, a repair of the analysis made from the error trace alone,
    one line of look_repairs.jsonl in Unit 83's form (read by its registration_gate.read_look_repair_log) naming the
    failed look, the hash of its error trace and whether the public sets show the defect, for this unit's analysis
    files only. Returns, for each repaired file, the hash on which its chain ends, from its frozen hash."""
    try:
        entries = unit83_gate.read_look_repair_log(Path(workspace) / unit83_gate.LOOK_REPAIR_LOG)
    except RuntimeError as exc:
        raise GateError(str(exc))
    frozen = cfg.parse_time(freeze_record['created_utc'])
    last = {}
    for entry in entries:
        place = 'Look repair log line %d' % entry['line']
        if entry['file'] not in LOOK_REPAIRABLE:
            raise GateError(place + ' names a file the look-failure rule does not reach: ' + entry['file'])
        if cfg.parse_time(entry['utc']).replace(microsecond=0) <= frozen:
            raise GateError(place + ' is not dated after the runtime freeze')
        failure = Path(workspace) / 'looks' / ('look%d_failure.json' % entry['look'])
        if not failure.is_file() or json.loads(failure.read_text('utf-8')).get('error_trace_sha256') != entry['error_trace_sha256']:
            raise GateError(place + ' answers no recorded failure of look %d with that error trace' % entry['look'])
        frozen_sha = freeze_record['files'].get('stage/' + entry['file'])
        if frozen_sha is None or entry['replaced_sha256'] != last.get(entry['file'], frozen_sha):
            raise GateError(place + ' does not continue the frozen chain of ' + entry['file'])
        last[entry['file']] = entry['new_sha256']
    return last


def require_code(workspace=None, root=None):
    """The code is the addendum's: Unit 83's files are its registered bytes, and every file holds its manifest's bytes
    or the end of its repair chain (a dated repair file before the bank commitment, or a look repair after the runtime
    freeze). Run before the code's tests and before every later step."""
    root = Path(root) if root is not None else cfg.stage_root()
    found = parent_problems(root)
    if workspace is not None:
        later = _after_commitment(workspace)
        if later:
            raise GateError('repair files the bank commitment does not record: ' + ', '.join(later))
    repaired = repaired_hashes(workspace, root) if workspace is not None else {}
    freeze_path = Path(workspace) / 'freeze.json' if workspace is not None else None
    if freeze_path is not None and freeze_path.is_file():
        repaired.update(look_repaired(workspace, json.loads(freeze_path.read_text('utf-8'))))
    found += manifest_problems(root, repaired)
    if found:
        raise GateError('the stage is not the deposited code addendum: ' + '; '.join(found))
    return True


def require(workspace, root=None):
    """The gate of every step after the bank step's confirmation: the code, and the author's confirmation."""
    require_code(workspace, root)
    return read_confirmation(workspace)


def write_repair(workspace, before, failing_case, unchanged_statement, *, root=None, confirm=input, show=print):
    """Write the next dated repair file (344-55): the diff, the failing case and every changed file's SHA-256 before
    and after, approved by the author. `before` is a folder holding each changed file as it stood before this repair.
    Refused once the bank commitment is written."""
    if (Path(workspace) / COMMITMENT).exists():
        raise GateError('the bank commitment is written: no repair is made after it (344-55)')
    root = Path(root) if root is not None else cfg.stage_root()
    found = parent_problems(root)
    if found:
        raise GateError('Unit 83\'s reused files are never repaired: ' + '; '.join(found))
    files = manifest_files(root)
    if not files:
        raise GateError('the addendum\'s manifest is absent')
    for name, text in (('failing case', failing_case), ('statement of what it leaves unchanged', unchanged_statement)):
        if not isinstance(text, str) or not text.strip():
            raise GateError('a repair states its ' + name)
    unlisted = [p.relative_to(root).as_posix() for package in PACKAGES for p in sorted((root / package).rglob('*.py'))
                if p.relative_to(root).as_posix() not in files]
    if unlisted:
        raise GateError('a repair adds no file: ' + ', '.join(unlisted))
    chain = repaired_hashes(workspace, root)
    changed, diffs = [], []
    for rel, registered in sorted(files.items()):
        target = root / rel
        expected = chain.get(rel, registered)
        if not target.is_file():
            raise GateError('a repair removes no file: ' + rel)
        actual = _sha(target)
        if actual == expected:
            continue
        if never_repairable(rel):
            raise GateError(rel + ' is never repairable')
        prior = Path(before) / rel
        if not prior.is_file() or _sha(prior) != expected:
            raise GateError('the folder of files before the repair does not hold %s with the SHA-256 %s' % (rel, expected))
        diffs.append(''.join(difflib.unified_diff(prior.read_text('utf-8').splitlines(True),
                                                  target.read_text('utf-8').splitlines(True), 'a/' + rel, 'b/' + rel)))
        changed.append({'file': rel, 'before_sha256': expected, 'after_sha256': actual})
    if not changed:
        raise GateError('no file differs from the manifest or its last repair: there is nothing to record')
    seq = len(repair_paths(workspace)) + 1
    moment = datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0)
    record = {'study_id': cfg.STUDY_ID, 'seq': seq, 'utc': moment.isoformat(), 'failing_case': failing_case.strip(),
              'diff': ''.join(diffs), 'files': changed, 'unchanged_statement': unchanged_statement.strip(),
              'author_approved': False}
    show('Repair %d, %s: %d file(s) changed:' % (seq, record['utc'], len(changed)))
    for c in changed:
        show('  %s: %s to %s' % (c['file'], c['before_sha256'], c['after_sha256']))
    show('  the failing case: ' + record['failing_case'])
    show('  what it leaves unchanged: ' + record['unchanged_statement'])
    if str(confirm('Type yes if this repair answers the failing case and changes no registered choice: ')).strip().lower() != 'yes':
        raise GateError('the author did not approve the repair; nothing was written')
    record['author_approved'] = True
    folder = Path(workspace) / REPAIRS
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / ('REPAIR-%03d-%s.json' % (seq, moment.strftime('%Y%m%dT%H%M%SZ')))
    data = json.dumps(record, indent=2, ensure_ascii=False).encode('utf-8') + b'\n'
    with path.open('xb') as handle:
        handle.write(data)
    return path, record


# ---- The author's confirmation of the registry record (344-55, step 5).

def confirm_registration(workspace, config, *, record_of=None, get=None, confirm=input, show=print, root=None):
    """Read this registration's record and the component's state from OSF's public interface, show them, and write the
    confirmation once on the author's yes. Refuses where the registration does not read registered and public, was not
    registered from the unit's component, the component is not public, the addendum's manifest is not on it at one
    version, the component was made private at or after the addendum's time, its last change of privacy at or before
    the addendum's time is not a change to public (the code was not public at the addendum's time: 344-55, step 2, and
    344-14), or any file the manifest lists is not held on the component with its SHA-256 (344-55, step 3)."""
    workspace = Path(workspace)
    path = workspace / CONFIRMATION
    if path.exists():
        return read_confirmation(workspace)
    reg = config['registration']
    record, problems = osf.registration(reg['identifier'], record_of=record_of)
    problems = list(problems)
    if record.get('identifier') != reg['identifier']:
        problems.append('the registry returned another record than ' + reg['identifier'])
    if record.get('registered_from') != reg['component']:
        problems.append('registered from %s, not from the component %s' % (record.get('registered_from'), reg['component']))
    component = osf.component_public(reg['component'], get=get)
    if not component['public']:
        problems.append('the component %s is not public (344-55, step 2)' % reg['component'])
    addendum = None
    try:
        addendum = osf.addendum_time(MANIFEST, manifest_sha256(root), reg['component'], get=get)
    except GateError as exc:
        problems.append(str(exc))
    privacy = None
    listed = {}
    if addendum is not None:
        privacy = osf.privacy_changes(reg['component'], addendum['date_created'], get=get)
        if privacy['made_private']:
            problems.append('the component was made private at or after the addendum\'s time: the bank rule is void and '
                            'the run needs a registration update before any call (344-55)')
        last = privacy.get('last_before')
        if last is None or last.get('action') != 'made_public':
            problems.append('the component did not read public at the addendum\'s time %s: its last change of privacy at '
                            'or before that time is %s, where it must be made_public (344-55, step 2; 344-14)'
                            % (addendum['date_created'], ('%s at %s' % (last['action'], last['date'])) if last else 'none'))
        listed = manifest_files(root)
        missing = osf.missing_files(listed, addendum.get('held') or [])
        if missing:
            problems.append('the component does not hold %d of the files the addendum\'s manifest lists, each with its '
                            'SHA-256 (344-55, step 3): %s' % (len(missing), ', '.join(missing[:8]) + (', ...' if len(missing) > 8 else '')))
        late = osf.files_held_after(listed, addendum.get('held') or [], addendum['date_created'])
        if late:
            problems.append('%d of the files the addendum\'s manifest lists reached the component with those bytes after '
                            'the addendum\'s time %s, or carry no upload time (344-55, step 3; 344-14): %s'
                            % (len(late), addendum['date_created'], ', '.join(late[:8]) + (', ...' if len(late) > 8 else '')))
    if problems:
        raise GateError('the registry record cannot be confirmed: ' + '; '.join(problems))
    read_utc = cfg.iso(cfg.utc_now())
    show('Read from the registry at ' + read_utc + ':')
    show('  this registration: %s, registered %s, from the component %s, public and approved; title: %s'
         % (record['identifier'], record['date_registered'], record['registered_from'], record.get('title')))
    show('  the component %s reads public, and read public at the addendum\'s time (made public at %s)'
         % (reg['component'], privacy['last_before']['date']))
    show('  the code addendum\'s manifest, sha256 %s, deposited at %s (one version); the %d files it lists are held on '
         'the component, each with its SHA-256 and uploaded no later than that time'
         % (addendum['manifest_sha256'], addendum['date_created'], len(listed)))
    if str(confirm('Type yes if this is the registration you clicked and the addendum T2-research deposited: ')).strip().lower() != 'yes':
        raise GateError('the author did not confirm what was read; nothing was written')
    out = {'study_id': cfg.STUDY_ID, 'registration_id': record['identifier'],
           'registration_url': 'https://osf.io/' + record['identifier'] + '/',
           'date_registered': record['date_registered'], 'registration_response_sha256': record['response_sha256'],
           'registered_from': record['registered_from'], 'title': record.get('title'),
           'component_public': True, 'component_response_sha256': component.get('response_sha256'),
           'addendum': {k: addendum[k] for k in ('component', 'file_id', 'path', 'manifest_name', 'manifest_sha256',
                                                 'versions', 'date_created', 'reads')},
           'addendum_files_held': len(listed), 'addendum_files_uploaded_by_its_time': len(listed),
           'public_at_addendum_time': privacy['last_before'],
           'privacy_reads': privacy['reads'], 'read_utc': read_utc, 'confirmed_by_author': True,
           'confirmed_utc': cfg.iso(cfg.utc_now())}
    workspace.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as handle:
        handle.write(json.dumps(out, indent=2, ensure_ascii=False) + '\n')
    return out


def reread_registration(config, confirmation, *, record_of=None):
    """The registry record read again just before the bank is drawn (344-55, step 5: "Once block H ... and six blocks
    after it exist, the bank step: the run reads this registration's record from the registry's public interface
    (identifier, date registered, public and approved) ... and refuses otherwise"). The author's confirmation is written
    when the bank step first runs, which may be a day or more before block H exists, so a withdrawal or a lost approval
    in between must still stop the draw. Refuses on any problem Unit 83's registration_problems names, or on any
    difference from the confirmed record in the identifier, the date registered or the component it was registered
    from; an identical record keeps the author's confirmation. Returns what was read, for the bank commitment."""
    reg = config['registration']
    record, problems = osf.registration(reg['identifier'], record_of=record_of)
    problems = list(problems)
    for field, confirmed in (('identifier', 'registration_id'), ('date_registered', 'date_registered'),
                             ('registered_from', 'registered_from')):
        if record.get(field) != confirmation.get(confirmed):
            problems.append('its %s reads %s, where the confirmed record read %s'
                            % (field.replace('_', ' '), record.get(field), confirmation.get(confirmed)))
    if problems:
        raise GateError('the registry record read at the bank step refuses the draw: ' + '; '.join(problems))
    return {'read_utc': cfg.iso(cfg.utc_now()), 'registry_response_sha256': record.get('response_sha256'),
            'identifier': record.get('identifier'), 'date_registered': record.get('date_registered'),
            'registered_from': record.get('registered_from')}


def read_confirmation(workspace):
    path = Path(workspace) / CONFIRMATION
    if not path.is_file():
        raise GateError('no confirmation of the registry record: the bank step reads it first (344-55, step 5)')
    record = json.loads(path.read_text('utf-8'))
    if record.get('study_id') != cfg.STUDY_ID or record.get('confirmed_by_author') is not True:
        raise GateError('the confirmation is not this study\'s, or the author did not confirm it')
    if not re.fullmatch(r'https://osf\.io/[a-z0-9]{5}/', record.get('registration_url') or ''):
        raise GateError('an actual OSF registration address is required')
    return record
