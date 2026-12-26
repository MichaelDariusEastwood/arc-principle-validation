"""Tests of check_documents.py: a small repository that passes, and one planted fault at a time."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_documents as cd   # noqa: E402

HOME = 'experiments/unit-83-counted-p21/'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def small_repository():
    code, note = b'print(1)\n', b'a note\n'
    files = {
        'README.md': ('# Front\n\n## Results\n\nSee [the index](EXPERIMENTS-INDEX.md), [the results](#results) and `experiments/README.md`. It holds one\n'
                      'experiment homes and 1 document folders.\n\n' + cd.P21 + ' Results: 10.17605/OSF.IO/98HKR.\n'),
        'EXPERIMENTS-INDEX.md': (f'# Index\n\n| Home | What |\n|---|---|\n| [`{HOME}`]({HOME}) | code |\n\nUnit 83 (results DOI 10.17605/OSF.IO/98HKR).\n\n'
                                 f'### `{HOME}`: Unit 83\n\n- `README.md`: the guide.\n- `MANIFEST.sha256`: the hashes.\n- `code/run.py` and `code/note.txt`: the code.\n\n'
                                 '4 files, all listed.\n\nWhere the result stands: the unit\'s results record on OSF (DOI 10.17605/OSF.IO/98HKR).\n'),
        'experiments/README.md': '| Home | Tier |\n|---|---|\n| `unit-83-counted-p21` | registered |\n',
        HOME + 'README.md': f'# Unit 83\n\nThe code is `code/run.py`, listed in `MANIFEST.sha256`; see [the front page](../../README.md#results).\n\n{cd.P21}\n',
        HOME + 'code/run.py': code.decode(),
        HOME + 'code/note.txt': note.decode(),
        HOME + 'MANIFEST.sha256': f'{sha(code)}  code/run.py\n{sha(note)}  code/note.txt\n',
        'papers/README.md': 'One folder: one folder per document, 1 in all.\n',
        'papers/Paper-A/README.md': '# Paper A\n\n- [Text](Paper-A.txt)\n',
        'papers/Paper-A/Paper-A.txt': 'text\n',
        'papers/Paper-A/MANIFEST.json': json.dumps({'files': {'Paper-A.txt': {'sha256': sha(b'text\n'), 'bytes': 5}}}),
    }
    return {path: text.encode() for path, text in files.items()}


class DocumentTreeCheck(unittest.TestCase):
    def findings(self, change=None):
        files = small_repository()
        if change:
            change(files)
        with tempfile.TemporaryDirectory() as folder:
            for path, data in files.items():
                (Path(folder) / path).parent.mkdir(parents=True, exist_ok=True)
                (Path(folder) / path).write_bytes(data)
            return cd.Check(cd.Folder(folder)).run()

    def fault(self, expected, path, old, new):
        def change(files):
            self.assertIn(old.encode(), files[path])
            files[path] = files[path].replace(old.encode(), new.encode())
        found = self.findings(change)
        self.assertTrue(any(expected in line for line in found), found)
        return found

    def test_a_sound_repository_passes(self):
        self.assertEqual(self.findings(), [])

    def test_a_dead_link_is_found(self):
        self.fault('Paper-B.txt leads nowhere', 'papers/Paper-A/README.md', '(Paper-A.txt)', '(Paper-B.txt)')

    def test_a_dead_heading_is_found(self):
        self.fault('names a heading that is not there', 'README.md', '(#results)', '(#outcomes)')

    def test_a_path_in_backticks_that_is_not_there_is_found(self):
        self.fault('names code/walk.py', HOME + 'README.md', '`code/run.py`', '`code/walk.py`')
        self.fault('names experiments/GUIDE.md', 'README.md', '`experiments/README.md`', '`experiments/GUIDE.md`')

    def test_words_that_are_not_paths_are_left_alone(self):
        self.assertEqual(self.findings(lambda f: f.__setitem__('papers/README.md', f['papers/README.md'] + b'`D/C`, `gamma/r`, `run/kit.json`, `a/<name>.json`\n')), [])

    def test_a_page_kept_as_deposited_is_not_checked(self):
        self.assertEqual(self.findings(lambda f: f.__setitem__('papers/Paper-A/archive/OLD.md', b'[gone](nowhere.md)\n')), [])

    def test_a_changed_file_fails_its_hash_list(self):
        self.fault('the hash of code/run.py', HOME + 'code/run.py', 'print(1)', 'print(2)')
        self.fault('the hash of Paper-A.txt', 'papers/Paper-A/Paper-A.txt', 'text', 'test')

    def test_a_listed_file_that_is_missing_is_found(self):
        found = self.findings(lambda f: f.pop('papers/Paper-A/Paper-A.txt'))
        self.assertTrue(any('lists Paper-A.txt, which is not there' in line for line in found), found)

    def test_a_list_that_cannot_be_read_is_found(self):
        found = self.fault('cannot be read as JSON', 'papers/Paper-A/MANIFEST.json', '{"files"', '"files"')
        self.assertEqual(len(found), 1, found)

    def test_a_list_that_holds_no_hash_is_found(self):
        self.fault('holds no hash', 'papers/Paper-A/MANIFEST.json', '"sha256"', '"sha"')
        found = self.findings(lambda f: f.__setitem__(HOME + 'MANIFEST.sha256', b''))
        self.assertTrue(any('MANIFEST.sha256: has the name of a hash list and holds no hash' in line for line in found), found)

    def test_a_file_known_to_hold_no_hash_passes_and_is_reported_when_it_does(self):
        path = next(p for p in cd.NO_HASHES if p.startswith('papers/'))

        def change(files, data):
            files[path] = json.dumps(data).encode()
            files['papers/README.md'] = b'one folder per document, 2 in all.\n'
            files['README.md'] = files['README.md'].replace(b'1 document folders', b'2 document folders')
        self.assertEqual(self.findings(lambda f: change(f, {'runs': []})), [])
        found = self.findings(lambda f: change(f, {'gone.txt': sha(b'x')}))
        self.assertTrue(any('told that it holds none' in line for line in found), found)

    def test_a_damaged_line_in_a_text_list_is_found_and_a_comment_is_not(self):
        self.fault('line 1 is no hash entry', HOME + 'MANIFEST.sha256', sha(b'print(1)\n'), sha(b'print(1)\n')[:-1])
        self.assertEqual(self.findings(lambda f: f.__setitem__(HOME + 'MANIFEST.sha256', b'# the hashes\n\n' + f[HOME + 'MANIFEST.sha256'])), [])

    def test_a_damaged_hash_in_a_list_of_names_and_hashes_is_found(self):
        good = {'code/run.py': sha(b'print(1)\n'), 'code/note.txt': sha(b'a note\n')}
        path = HOME + 'registration_manifest.json'

        def with_list(entries):
            def change(files):
                files[path] = json.dumps({'study_id': 'one', 'files': entries}).encode()
                files['EXPERIMENTS-INDEX.md'] = files['EXPERIMENTS-INDEX.md'].replace(
                    b'- `code/run.py`', b'- `registration_manifest.json`: the hashes at registration.\n- `code/run.py`').replace(
                    b'4 files, all listed', b'5 files, all listed')
            return self.findings(change)
        self.assertEqual(with_list(good), [])
        for name, damaged in (('code/note.txt', good['code/note.txt'][:-1]), ('code/run.py', good['code/run.py'] + '0'),
                              ('code/run.py', ''), ('code/run.py', good['code/run.py'].upper())):
            with self.subTest(name=name, damaged=damaged[-8:]):
                self.assertEqual(with_list(dict(good, **{name: damaged})),
                                 [f'{path}: the hash of {name} is not a whole hash: {damaged[:64]}'])
        only = with_list({'code/run.py': good['code/run.py'][:-1]})   # the one hash of a list, damaged
        self.assertTrue(any('the hash of code/run.py is not a whole hash' in line for line in only), only)
        blob = hashlib.sha1(b'blob 9\0print(1)\n').hexdigest()   # git's own id for the file's bytes
        self.assertEqual(with_list(dict(good, **{'code/run.py': blob})), [])
        moved = with_list(dict(good, **{'code/run.py': blob[:-1] + ('0' if blob[-1] != '0' else '1')}))
        self.assertTrue(any("the hash of code/run.py is not the file's" in line for line in moved), moved)

    def test_a_list_of_an_archive_is_checked_inside_the_archive(self):
        path, archive = next(iter(cd.IN_ARCHIVE.items()))

        def change(files, member=b'kept\n'):
            data = io.BytesIO()
            with zipfile.ZipFile(data, 'w') as z:
                z.writestr('THEOREMS.md', member)
            files[archive] = data.getvalue()
            files[path] = json.dumps({'files': [{'path': 'THEOREMS.md', 'sha256': sha(b'kept\n')}]}).encode()
            files['papers/README.md'] = b'one folder per document, 2 in all.\n'
            files['README.md'] = files['README.md'].replace(b'1 document folders', b'2 document folders')
        self.assertEqual(self.findings(change), [])
        self.assertTrue(any('the hash of THEOREMS.md' in line for line in self.findings(lambda f: change(f, b'edited\n'))))

    def test_a_wrong_count_in_the_index_is_found(self):
        self.fault('is said to hold 5 files and holds 4', 'EXPERIMENTS-INDEX.md', '4 files, all listed', '5 files, all listed')

    def test_a_file_the_index_does_not_name_is_found(self):
        found = self.findings(lambda f: f.__setitem__(HOME + 'code/extra.py', b''))
        self.assertTrue(any('code/extra.py is not listed' in line for line in found), found)
        self.assertTrue(any('is said to hold 4 files and holds 5' in line for line in found), found)

    def test_a_name_in_the_index_with_no_file_is_found(self):
        self.fault('code/gone.py, which is not in the repository', 'EXPERIMENTS-INDEX.md', '`code/run.py` and', '`code/run.py`, `code/gone.py` and')

    def test_wrong_numbers_in_the_readme_files_are_found(self):
        self.fault('says two experiment homes; there are 1', 'README.md', 'one\nexperiment homes', 'two\nexperiment homes')
        self.fault('says 3 document folders; there are 1', 'papers/README.md', '1 in all', '3 in all')

    def test_an_experiment_folder_without_a_row_is_found(self):
        self.fault('has no row for unit-83-counted-p21', 'experiments/README.md', '`unit-83-counted-p21`', '`unit-83`')

    def test_a_study_with_results_and_no_verdict_is_found(self):
        self.fault('does not give the verdict of Unit 83', 'README.md', cd.P21, 'It ran.')
        self.fault('its guide does not give the verdict', HOME + 'README.md', cd.P21, 'It ran.')

    def test_a_study_whose_words_the_check_does_not_hold_is_found(self):
        self.fault('holds no words for their verdict', 'EXPERIMENTS-INDEX.md', 'Unit 83 (results DOI 10.17605/OSF.IO/98HKR)', 'Unit 83 (results DOI 10.17605/OSF.IO/ZZZZZ)')

    def test_support_for_p21_without_unit_83b_is_found(self):
        half = b"P21 is supported by the programme's own run on the access axis (Unit 83).\n"
        found = self.findings(lambda f: f.__setitem__('papers/Paper-A/README.md', f['papers/Paper-A/README.md'] + half))
        self.assertTrue(any('what Unit 83b did not decide' in line for line in found), found)

    def paper_page(self, words, more=None):
        def change(files):
            files['papers/Paper-A/README.md'] += words.encode()
            files.update({path: text.encode() for path, text in (more or {}).items()})
        return self.findings(change)

    def test_a_quotation_the_statement_paper_no_longer_holds_is_found(self):
        page = '\nFrom The ARC Theory (version 1.0), on its laws:\n\n> Each is a law under test.\n'
        fault = 'quotes a sentence of The ARC Theory that its current text does not hold'
        current = self.paper_page(page, {cd.STATEMENT: 'As before, each is a law. Each is a law\nunder test. More.\n'})
        self.assertFalse(any(fault in line for line in current), current)
        later = self.paper_page(page, {cd.STATEMENT: 'Two of the laws are tested.\n'})
        self.assertTrue(any(fault in line for line in later), later)

    def test_a_companion_file_the_page_does_not_link_is_found(self):
        name = 'Paper-A-record-of-earlier-versions.txt'
        self.assertTrue(any(f'does not link {name}' in line for line in self.paper_page('', {f'papers/Paper-A/{name}': 'kept\n'})))
        self.assertEqual(self.paper_page(f'- [Record of earlier versions]({name})\n', {f'papers/Paper-A/{name}': 'kept\n'}), [])

    def test_a_pdf_the_hash_list_does_not_hold_is_found(self):
        page = f'- [PDF](Paper-A.pdf)\n\nCompare it with `{cd.PDF_LIST}`.\n'
        pdf, line = {'papers/Paper-A/Paper-A.pdf': 'a pdf\n'}, f"{sha(b'a pdf' + bytes([10]))}  papers/Paper-A/Paper-A.pdf\n"
        self.assertEqual(self.paper_page(page, {**pdf, cd.PDF_LIST: line}), [])
        found = self.paper_page(page, {**pdf, cd.PDF_LIST: '# no lines\n'})
        self.assertTrue(any('which does not hold its PDF' in x for x in found), found)

    def test_a_paper_page_with_unit_83_alone_is_found(self):
        self.assertTrue(any('names Unit 83 and not Unit 83b' in line for line in self.paper_page('The abstract names Unit 83.\n')))

    def test_an_exception_that_is_no_longer_needed_is_found(self):
        page, name = next(iter(cd.NOT_HERE))
        def change(files):
            files[page] = b'nothing is named here\n'
        self.assertTrue(any('is no longer needed' in line for line in self.findings(change)))

    def test_in_a_clone_the_output_of_a_run_is_left_out(self):
        files = small_repository()
        tracked = '\0'.join(files).encode()
        files[HOME + 'out/report.txt'] = b'made by a run\n'
        files['.git/HEAD'] = b'a stand-in\n'
        with tempfile.TemporaryDirectory() as folder:
            for path, data in files.items():
                (Path(folder) / path).parent.mkdir(parents=True, exist_ok=True)
                (Path(folder) / path).write_bytes(data)
            with mock.patch.object(cd.subprocess, 'run', return_value=mock.Mock(stdout=tracked)):
                self.assertEqual(cd.Check(cd.Folder(folder)).run(), [])
            with mock.patch.object(cd.subprocess, 'run', side_effect=OSError):
                self.assertTrue(any('is said to hold 4 files and holds 5' in line for line in cd.Check(cd.Folder(folder)).run()))

    def test_the_command_reports_and_returns_its_status(self):
        with tempfile.TemporaryDirectory() as folder:
            for path, data in small_repository().items():
                (Path(folder) / path).parent.mkdir(parents=True, exist_ok=True)
                (Path(folder) / path).write_bytes(data)
            said = io.StringIO()
            with contextlib.redirect_stdout(said):
                self.assertEqual(cd.main(['--root', folder]), 0)
                (Path(folder) / 'papers/Paper-A/Paper-A.txt').write_bytes(b'changed\n')
                self.assertEqual(cd.main(['--root', folder]), 1)
            self.assertIn('nothing to mend', said.getvalue())
            self.assertIn('FAIL papers/Paper-A/MANIFEST.json', said.getvalue())


if __name__ == '__main__':
    unittest.main()
