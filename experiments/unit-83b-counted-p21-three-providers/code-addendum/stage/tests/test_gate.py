"""The start gate (344-14, 344-40, 344-55): the addendum's manifest, Unit 83's reused bytes, the dated repair files, the
author's confirmation of the registry record and the component's state, and the look-failure repairs; on a temporary
copy of the stage and stand-ins for OSF's public interface."""
import hashlib
import importlib.util
import json
import shutil
from pathlib import Path

from p21base.common import GateError, save
from p21b import cfg, gate

from support83b import STAGE, temp_root

FOLDERS = ('p21base', 'p21lane', 'p21b', 'configs', 'tests', 'tools', 'parent')


def stage_copy():
    root = temp_root('p21b-stage-')
    for folder in FOLDERS:
        shutil.copytree(STAGE / folder, root / folder, ignore=shutil.ignore_patterns('__pycache__'))
    spec = importlib.util.spec_from_file_location('mm', root / 'tools' / 'make_manifest.py')
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    manifest = tool.build(root)
    (root / gate.MANIFEST).write_text(json.dumps(manifest, indent=2) + '\n')
    return root


def refused(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except GateError:
        return True
    return False


def test_the_stage_is_the_addendum_and_unit_83s_files_are_its_registered_bytes():
    root = stage_copy()
    assert gate.require_code(None, root) is True
    assert gate.parent_problems(root) == []
    manifest = json.loads((root / gate.MANIFEST).read_text())
    assert len(manifest['reused_from_unit_83']) == 25
    assert all(rel in manifest['files'] for rel in ('p21b/analysis.py', 'configs/p21b.json', 'parent/unit-83-registration_manifest.json'))


def test_a_changed_or_unlisted_file_is_refused():
    root = stage_copy()
    path = root / 'p21b' / 'analysis.py'
    path.write_text(path.read_text() + '\n# a change\n')
    assert refused(gate.require_code, None, root)
    root = stage_copy()
    (root / 'p21b' / 'extra.py').write_text('x = 1\n')
    assert any('not in the manifest' in p for p in gate.manifest_problems(root))
    root = stage_copy()
    reused = root / 'p21lane' / 'stats.py'
    reused.write_text(reused.read_text() + '\n')
    assert any('Unit 83' in p for p in gate.parent_problems(root))
    assert refused(gate.require_code, None, root)


def test_a_dated_repair_file_carries_the_change_and_is_never_made_after_the_commitment():
    root = stage_copy()
    workspace = temp_root('p21b-workspace-')
    before = temp_root('p21b-before-')
    (before / 'p21b').mkdir()
    shutil.copy(root / 'p21b' / 'score.py', before / 'p21b' / 'score.py')
    target = root / 'p21b' / 'score.py'
    target.write_text(target.read_text() + '\n# repaired\n')
    assert refused(gate.write_repair, workspace, before, 'case', 'unchanged', root=root, confirm=lambda q: 'no',
                   show=lambda *a: None)
    path, record = gate.write_repair(workspace, before, 'a test failed on a synthetic case', 'no registered choice',
                                     root=root, confirm=lambda q: 'yes', show=lambda *a: None)
    assert record['files'][0]['file'] == 'p21b/score.py' and '+# repaired' in record['diff']
    assert gate.require_code(workspace, root) is True
    config = root / 'configs' / 'p21b.json'
    shutil.copy(config, before / 'p21b.json')
    (before / 'configs').mkdir()
    shutil.copy(config, before / 'configs' / 'p21b.json')
    config.write_text(config.read_text().replace('"ceiling": 0.001', '"ceiling": 0.002'))
    assert refused(gate.write_repair, workspace, before, 'case', 'unchanged', root=root, confirm=lambda q: 'yes',
                   show=lambda *a: None)
    config.write_text((before / 'configs' / 'p21b.json').read_text())
    save(workspace / gate.COMMITMENT, {'repair_files': []})
    assert refused(gate.require_code, workspace, root)
    assert refused(gate.write_repair, workspace, before, 'case', 'unchanged', root=root, confirm=lambda q: 'yes')


class Registry:
    """A stand-in for OSF's public interface for this registration and its component. `listed` is {relative path:
    SHA-256} of the code files the component holds beside the manifest, under stage/ (the stage's own manifest where
    the test gives none); `made_public` is the time its log records the component made public; `uploaded` is the
    date_modified of every code file (the time of its latest version), and `late` gives another for named files."""

    def __init__(self, manifest_sha, versions=1, public=True, made_private=None, files=None, listed=None,
                 made_public='2026-11-09T10:00:00.000000', uploaded='2026-11-10T11:58:00.000000', late=None):
        self.manifest_sha, self.versions, self.public, self.made_private = manifest_sha, versions, public, made_private
        self.files = files
        self.listed = listed
        self.made_public = made_public
        self.uploaded, self.late = uploaded, dict(late or {})

    def record_of(self, identifier):
        return {'identifier': identifier, 'date_registered': '2026-11-07T16:03:39.583778', 'public': True,
                'pending_registration_approval': False, 'pending_embargo_approval': False, 'pending_withdrawal': False,
                'withdrawn': False, 'archiving': False, 'title': '83b-study-ct', 'registered_from': 'jnyq4',
                'response_sha256': 'a' * 64}

    def get(self, url):
        if url.endswith('/nodes/jnyq4/'):
            if not self.public:
                raise RuntimeError('401')
            return {'data': {'id': 'jnyq4', 'attributes': {'public': True}}}, 'b' * 64
        if '/nodes/jnyq4/files/osfstorage/' in url:
            files = self.files if self.files is not None else [
                {'id': 'file1', 'attributes': {'kind': 'file', 'name': gate.MANIFEST,
                                               'materialized_path': '/stage/' + gate.MANIFEST,
                                               'extra': {'hashes': {'sha256': self.manifest_sha}},
                                               'current_version': self.versions}}] + [
                {'id': 'code%d' % i, 'attributes': {'kind': 'file', 'name': rel.rsplit('/', 1)[-1],
                                                    'materialized_path': '/stage/' + rel,
                                                    'extra': {'hashes': {'sha256': sha}}, 'current_version': 1,
                                                    'date_modified': self.late.get(rel, self.uploaded)}}
                for i, (rel, sha) in enumerate(sorted((self.listed or {}).items()))]
            return {'data': files, 'links': {'next': None}}, 'c' * 64
        if '/files/file1/versions/' in url:
            versions = [{'id': str(v), 'attributes': {'date_created': '2026-11-10T12:00:00.000000'}} for v in range(1, self.versions + 1)]
            return {'data': versions, 'links': {'meta': {'total': self.versions}}}, 'd' * 64
        if '/nodes/jnyq4/logs/' in url:
            logs = [{'attributes': {'action': 'made_public', 'date': self.made_public}}]
            if self.made_private:
                logs.append({'attributes': {'action': 'made_private', 'date': self.made_private}})
            return {'data': logs, 'links': {'next': None}}, 'e' * 64
        raise KeyError(url)


def confirm(root, registry, answer='yes'):
    workspace = temp_root('p21b-confirm-')
    if registry.listed is None:
        registry.listed = gate.manifest_files(root)
    return gate.confirm_registration(workspace, cfg.load_config(root), record_of=registry.record_of, get=registry.get,
                                     confirm=lambda q: answer, show=lambda *a: None, root=root), workspace


def test_the_author_confirms_what_the_registry_and_the_component_show():
    root = stage_copy()
    sha = gate.manifest_sha256(root)
    record, workspace = confirm(root, Registry(sha))
    assert record['registration_id'] == '4hk32' and record['date_registered'] == '2026-11-07T16:03:39.583778'
    assert record['addendum']['date_created'] == '2026-11-10T12:00:00.000000' and record['addendum']['versions'] == 1
    assert gate.read_confirmation(workspace)['confirmed_by_author'] is True
    assert refused(confirm, root, Registry(sha), 'no')


def test_the_bank_rule_is_refused_where_its_conditions_fail():
    root = stage_copy()
    sha = gate.manifest_sha256(root)
    assert refused(confirm, root, Registry(sha, public=False))
    assert refused(confirm, root, Registry(sha, versions=2))
    assert refused(confirm, root, Registry('f' * 64))
    assert refused(confirm, root, Registry(sha, made_private='2026-11-11T09:00:00.000000'))
    assert refused(confirm, root, Registry(sha, files=[]))
    twice = [{'id': 'file1', 'attributes': {'kind': 'file', 'name': gate.MANIFEST, 'extra': {'hashes': {'sha256': sha}},
                                            'current_version': 1}}] * 2
    assert refused(confirm, root, Registry(sha, files=twice))
    early = Registry(sha, made_private='2026-11-09T09:00:00.000000')
    assert confirm(root, early)[0]['component_public'] is True


def test_the_component_must_read_public_at_the_addendums_time():
    """D2 (T4-research, 9 November 2026): the bank rule rests on a block mined at least a day after the code addendum is
    public (344-14), and the component is made public before the addendum is deposited (344-55, step 2). A component
    made public only after the manifest's time is refused; one made public before it and never made private since
    passes."""
    root = stage_copy()
    sha = gate.manifest_sha256(root)
    assert refused(confirm, root, Registry(sha, made_public='2026-11-11T09:00:00.000000'))
    record, _ = confirm(root, Registry(sha, made_public='2026-11-10T11:59:59.000000'))
    assert record['public_at_addendum_time'] == {'action': 'made_public', 'date': '2026-11-10T11:59:59.000000'}
    assert refused(confirm, root, Registry(sha, made_public='2026-11-09T10:00:00.000000',
                                           made_private='2026-11-10T12:00:00.000000'))


def test_every_file_the_manifest_lists_must_be_held_on_the_component_with_its_sha256():
    """D2: the deposited code is checked file by file, not through the manifest's hash alone: a listed file absent from
    the component, or held with other bytes, is refused."""
    root = stage_copy()
    sha = gate.manifest_sha256(root)
    listed = gate.manifest_files(root)
    record, _ = confirm(root, Registry(sha, listed=dict(listed)))
    assert record['addendum_files_held'] == len(listed) and 'p21b/analysis.py' in listed
    absent = dict(listed)
    absent.pop('p21b/analysis.py')
    assert refused(confirm, root, Registry(sha, listed=absent))
    changed = dict(listed)
    changed['p21b/lane.py'] = 'f' * 64
    assert refused(confirm, root, Registry(sha, listed=changed))
    moved = {('elsewhere/' + rel if rel == 'p21b/seed.py' else rel): value for rel, value in listed.items()}
    assert not refused(confirm, root, Registry(sha, listed=moved))


def test_every_listed_file_must_reach_the_component_no_later_than_the_addendums_time():
    """N4 (T4-research, 9 November 2026), 344-55 step 3 and 344-14: each listed file's copy on the component, with the
    listed bytes, was uploaded no later than the addendum's time (OSF's date_modified, the time of the file's latest
    version); a file uploaded, or replaced with those bytes, after that time, or carrying no time, is refused."""
    root = stage_copy()
    sha = gate.manifest_sha256(root)
    listed = gate.manifest_files(root)
    assert refused(confirm, root, Registry(sha, listed=dict(listed), late={'p21b/lane.py': '2026-11-10T12:00:01.000000'}))
    assert refused(confirm, root, Registry(sha, listed=dict(listed), late={'p21b/seed.py': '2026-12-01T09:00:00.000000'}))
    assert refused(confirm, root, Registry(sha, listed=dict(listed), late={'p21b/analysis.py': None}))
    record, _ = confirm(root, Registry(sha, listed=dict(listed), uploaded='2026-11-10T12:00:00.000000'))
    assert record['addendum_files_uploaded_by_its_time'] == len(listed)


def test_a_look_repair_is_accepted_only_for_the_analysis_and_after_the_freeze():
    workspace = temp_root('p21b-look-')
    freeze = {'created_utc': '2026-11-01T10:00:00+00:00', 'files': {'stage/p21b/analysis.py': 'a' * 64,
                                                                    'stage/p21b/collect.py': 'c' * 64}}
    trace = 'Traceback: a stand-in fault\n'
    save(workspace / 'looks' / 'look1_failure.json', {'look': 1, 'utc': '2026-11-02T10:00:00+00:00',
                                                      'error_trace_sha256': hashlib.sha256(trace.encode()).hexdigest()})
    entry = {'seq': 1, 'utc': '2026-11-02T11:00:00+00:00', 'file': 'p21b/analysis.py', 'replaced_sha256': 'a' * 64,
             'new_sha256': 'b' * 64, 'error_trace_sha256': hashlib.sha256(trace.encode()).hexdigest(), 'look': 1,
             'public_sets_show_defect': True, 'unchanged_statement': 'no registered choice', 'author_approved': True}
    (workspace / 'look_repairs.jsonl').write_text(json.dumps(entry) + '\n')
    assert gate.look_repaired(workspace, freeze) == {'p21b/analysis.py': 'b' * 64}
    (workspace / 'look_repairs.jsonl').write_text(json.dumps(dict(entry, file='p21b/collect.py', replaced_sha256='c' * 64)) + '\n')
    assert refused(gate.look_repaired, workspace, freeze)
    (workspace / 'look_repairs.jsonl').write_text(json.dumps(dict(entry, utc='2026-11-01T09:00:00+00:00')) + '\n')
    assert refused(gate.look_repaired, workspace, freeze)
