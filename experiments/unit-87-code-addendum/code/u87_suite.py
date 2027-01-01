#!/usr/bin/env python3
"""Unit 87 (zfdjq): the code addendum's own tests (code/tests/test_u87_*.py), run whole or a suite at a time, with the
eight tests that need a file neither the deposit nor the public repository holds named, with the file, and not run.

Used by the run's step 4 on its pod (u87_stage_job tests; line 278, "The code's own authored tests pass on synthetic
inputs") and by the optional image workflow (.github/workflows/u87-image-and-torch-tests.yml). One list serves both.

Eight tests of the report's template read files the deposit does not hold, beside the code folder: the registered text,
REGISTRATION-TEXT-draft38.md (SHA-256 e5e16bb7...), and the two files of signed words, PLACEHOLDER-WORDS-SIGNED.json and
PLACEHOLDER-WORDS-SIGNED-2.json. They are run with those files at hand before the addendum is deposited. (The sealed
edit applier, code/u87_edit_apply.py, and its tests are absent here too, decision E1363 (2); the tests that need an
applier use made-up stand-ins, so they run.)

Each named test must exist in its suite (a name that no longer matches is a failure, so the list cannot go stale), and
every other test must pass: a failure, an error or a test that is neither run nor named fails the program. The tests are
loaded by unittest from each suite's module, so a class defined after its file's own main is run as well.

With --no-model the ten tests that train or read a model are left out by name too (NEEDS_TORCH): each makes a tiny one
with random weights. The run's step 4 runs them, after the addendum's deposit; the probe, which comes before it, trains
and reads no model at all (lines 39, 278 and 407). There a test that skips itself for want of torch and is not named
fails the program, so that list cannot go stale either.

  python3 -I -B -W error::ResourceWarning u87_suite.py TESTS_FOLDER [SUITE.py] [--no-model]

The last line of standard output is one JSON object: the counts, the names of the tests left out, the skips with their
reasons and the names of any that failed. Exit 0 where every test run passed, 1 otherwise, 2 a wrong call.

Written on 17 December 2026 for the workflow; moved beside the code, for step 4 as well, on 23 December 2026 (the
internal code review's findings F2 and F3). Made-up data only. Standard library only.
"""
import json
import os
import sys
import unittest

# Each reads the registered text, and some the two files of signed words, beside the code folder.
NOT_HERE = (
    'test_u87_report.TRender.test_command_line_reads_the_files_beside_the_record',
    'test_u87_report.TRender.test_pass_m_worlds_render_final',
    'test_u87_report.TRender.test_stop_report',
    'test_u87_report.TTemplate.test_altered_signed_string_is_a_fault',
    'test_u87_report.TTemplate.test_altered_string_is_a_fault',
    'test_u87_report.TTemplate.test_banned_verdict_word_is_a_fault',
    'test_u87_report.TTemplate.test_registered_strings_stand_on_their_lines',
    'test_u87_report.TTemplate.test_signed_words_placed_byte_for_byte',
)
# Each trains or reads a tiny model with random weights, so each needs torch (--no-model).
NEEDS_TORCH = (
    'test_u87_read.TestEngine.test_answers_and_greedy_against_a_full_recompute',
    'test_u87_read.TestEngine.test_autocast_runs',
    'test_u87_read.TestEngine.test_batched_equals_one_by_one',
    'test_u87_read.TestEngine.test_stops_only_at_the_one_end_of_sequence_identifier',
    'test_u87_train.TestTraining.test_autocast_step_runs',
    'test_u87_train.TestTraining.test_mask_selfcheck',
    'test_u87_train.TestTraining.test_mask_selfcheck_catches_a_mask_ignored',
    'test_u87_train.TestTraining.test_non_finite',
    'test_u87_train.TestTraining.test_packed_loss_equals_each_piece_alone',
    'test_u87_train.TestTraining.test_run_phase',
)


def flatten(suite):
    for t in suite:
        if isinstance(t, unittest.TestSuite):
            yield from flatten(t)
        else:
            yield t


def main(argv):
    no_model = '--no-model' in argv
    argv = [a for a in argv if a != '--no-model']
    if len(argv) not in (2, 3) or not os.path.isdir(argv[1]):
        sys.stderr.write('usage: python3 -I -B -W error::ResourceWarning u87_suite.py TESTS_FOLDER [SUITE.py] '
                         '[--no-model]\n')
        return 2
    only = argv[2] if len(argv) == 3 else None
    found = list(flatten(unittest.TestLoader().discover(os.path.abspath(argv[1]), pattern=only or 'test_u87_*.py')))
    ids = set(t.id() for t in found)
    for_a_file, for_a_model = ([t for t in names if only is None or t.split('.')[0] + '.py' == only]
                               for names in (NOT_HERE, NEEDS_TORCH if no_model else ()))
    left_out = sorted(for_a_file + for_a_model)
    broken = sorted(i for i in ids if i.startswith('unittest.loader.'))
    stale = sorted(set(left_out) - ids)
    result = unittest.TextTestRunner(verbosity=2, stream=sys.stdout).run(
        unittest.TestSuite(t for t in found if t.id() not in left_out))
    failed = [t.id() for t, _why in result.failures + result.errors] + [t.id() for t in result.unexpectedSuccesses]
    skipped = {t.id(): why for t, why in result.skipped}
    skipped.update((t.id(), 'an expected failure') for t, _why in result.expectedFailures)
    unnamed = sorted(t for t, why in skipped.items() if no_model and 'torch' in why)
    for why, names in (('want of a file the deposit does not hold (the registered text, the signed words)', for_a_file),
                       ('training or reading a tiny model, which the probe does not', for_a_model)):
        if names or names is for_a_file:
            print('\nnot run here (%d), each for %s:' % (len(names), why))
        for tid in names:
            print('  ' + tid)
    for tid in unnamed:
        print('needs torch, and is not named as a test that trains or reads a model: %s' % tid)
    for tid in broken:
        print('a test module did not load: %s' % tid)
    for tid in stale:
        print('named as not run here, and not in the suite: %s' % tid)
    good = bool(found) and result.wasSuccessful() and not broken and not stale and not unnamed
    print('SUITE: %s (%d tests found, %d run, %d skipped by the tests themselves, %d not run here)' % (
        'PASS' if good else 'FAIL', len(found), result.testsRun, len(skipped), len(left_out)))
    print(json.dumps({'suite': only or 'all', 'passed': good, 'found': len(found), 'run': result.testsRun,
                      'failed': failed + stale + unnamed, 'skipped': skipped, 'left out': left_out},
                     sort_keys=True))
    return 0 if good else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv))
