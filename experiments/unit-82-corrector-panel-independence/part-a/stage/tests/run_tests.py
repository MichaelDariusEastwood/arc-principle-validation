"""Run every self-test of part A: synthetic inputs and mocked transports only.

    python3 tests/run_tests.py          from the stage folder

Exits 0 when every test passes. Prints one summary line with the counts.
"""
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))


def main():
    suite = unittest.defaultTestLoader.discover(str(HERE), pattern='test_*.py', top_level_dir=str(HERE))
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    print('part A self-tests: %d run, %d failures, %d errors, %d skipped'
          % (result.testsRun, len(result.failures), len(result.errors), len(result.skipped)))
    return 0 if result.wasSuccessful() else 1


if __name__ == '__main__':
    sys.exit(main())
