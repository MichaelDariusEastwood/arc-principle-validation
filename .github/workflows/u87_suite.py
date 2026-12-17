#!/usr/bin/env python3
"""Unit 87 (zfdjq): the code addendum's whole test suite (code/tests/test_u87_*.py), run as published here, with the
eleven tests that need a file this repository does not hold named, with the file, and not run.

The public archive (u87-code-addendum-2026-12-17.tar, SHA-256 740796e3...) is the code addendum's code without two
files and without the registered text beside it:
  - code/u87_edit_apply.py and its tests (SHA-256 bf692366... and 4babea0d...) are written from the sealed maker's rule
    and stay sealed until after the run (decision E1363 (2)); u87_binding.sealed_paths hashes the first, so the five
    binding tests that build the services stop at it;
  - the six report-template tests read the registered text, REGISTRATION-TEXT-draft38.md (SHA-256 e5e16bb7...), at its
    place beside the addendum's folder in the programme's own tree; the text is the registration on zfdjq.
Each named test must exist in the suite (a name that no longer matches is a failure, so the list cannot go stale), and
every other test must pass: a failure, an error or a test that is neither run nor named fails the job.

Written on 17 December 2026 by pass u87-pass-r of T2-research. Made-up data only (SD-012).
Usage (from the folder that holds code/): python -I -W error::ResourceWarning u87_suite.py code/tests
"""
import sys
import unittest

NOT_HERE = {
    'test_u87_binding.TAuthorActs.test_attestation_yes_names_the_report': 'code/u87_edit_apply.py (sealed until after the run)',
    'test_u87_binding.TAuthorActs.test_preflight': 'code/u87_edit_apply.py (sealed until after the run)',
    'test_u87_binding.TAuthorActs.test_registry_confirmation_names_the_reading': 'code/u87_edit_apply.py (sealed until after the run)',
    'test_u87_binding.TBind.test_bind_builds_the_orchestrator': 'code/u87_edit_apply.py (sealed until after the run)',
    'test_u87_binding.TConfig.test_sealed_files_only_at_their_registered_hashes': 'code/u87_edit_apply.py (sealed until after the run)',
    'test_u87_report.TRender.test_pass_m_worlds_render_final': 'the registered text beside the addendum\'s folder',
    'test_u87_report.TTemplate.test_altered_signed_string_is_a_fault': 'the registered text beside the addendum\'s folder',
    'test_u87_report.TTemplate.test_altered_string_is_a_fault': 'the registered text beside the addendum\'s folder',
    'test_u87_report.TTemplate.test_banned_verdict_word_is_a_fault': 'the registered text beside the addendum\'s folder',
    'test_u87_report.TTemplate.test_registered_strings_stand_on_their_lines': 'the registered text beside the addendum\'s folder',
    'test_u87_report.TTemplate.test_signed_words_placed_byte_for_byte': 'the registered text beside the addendum\'s folder',
}


def flatten(suite):
    for t in suite:
        if isinstance(t, unittest.TestSuite):
            yield from flatten(t)
        else:
            yield t


def main(argv):
    if len(argv) != 2:
        sys.stderr.write('usage: python -I u87_suite.py TESTS_FOLDER\n')
        return 2
    loader = unittest.TestLoader()
    found = list(flatten(loader.discover(argv[1], pattern='test_u87_*.py')))
    broken = [t for t in found if t.id().startswith('unittest.loader.')]
    if broken:
        for t in broken:
            print('a test module did not load: %s' % t.id())
        return 1
    ids = {t.id() for t in found}
    stale = sorted(set(NOT_HERE) - ids)
    if stale:
        print('named as not run here, and not in the suite: %s' % ', '.join(stale))
        return 1
    run = unittest.TestSuite(t for t in found if t.id() not in NOT_HERE)
    result = unittest.TextTestRunner(verbosity=2, stream=sys.stdout).run(run)
    print('\nnot run here (%d), each for want of a file this repository does not hold:' % len(NOT_HERE))
    for tid in sorted(NOT_HERE):
        print('  %s: %s' % (tid, NOT_HERE[tid]))
    print('SUITE: %s (%d tests found, %d run, %d skipped by the tests themselves, %d not run here)' % (
        'PASS' if result.wasSuccessful() else 'FAIL', len(found), result.testsRun, len(result.skipped), len(NOT_HERE)))
    return 0 if result.wasSuccessful() else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv))
