#!/usr/bin/env python3
"""The runner of the code's own tests, standard library only (field 344-55, Starting, step 4: "The code's own authored
tests pass on synthetic inputs, as Unit 83's offline acceptance did").

The tests are plain functions named test_* with bare assertions, as Unit 83's were. With --offline (the form the lane's
step 4 and every build check use) the runner first makes a provider call, a key read and a network connection
impossible in its own process: every environment variable whose name holds KEY or TOKEN is removed, and every socket
connection and name lookup raises. Nothing here reads a key, calls a provider or opens a network address; the tests'
providers, registry and explorers are stand-ins that answer from memory.

  cd <stage> && python3 -I tests/run_tests.py --offline [name ...]
"""
import importlib
import os
import socket
import sys
import time
import traceback
from pathlib import Path

STAGE = Path(__file__).resolve().parents[1]
TESTS = STAGE / 'tests'


class NetworkRefused(RuntimeError):
    """A test tried to open a network connection: the offline run refuses it."""


def go_offline():
    for name in list(os.environ):
        upper = name.upper()
        if 'KEY' in upper or 'TOKEN' in upper or 'SECRET' in upper:
            del os.environ[name]

    def refuse(*args, **kwargs):
        raise NetworkRefused('the offline test run refuses every network connection')

    socket.socket.connect = refuse
    socket.socket.connect_ex = refuse
    socket.create_connection = refuse
    socket.getaddrinfo = refuse
    socket.gethostbyname = refuse
    os.environ['P21B_OFFLINE_TESTS'] = '1'


def main(argv=None):
    args = list(argv if argv is not None else sys.argv[1:])
    offline = '--offline' in args
    names = [a for a in args if a != '--offline']
    if offline:
        go_offline()
    sys.path.insert(0, str(STAGE))
    sys.path.insert(0, str(TESTS))
    modules = sorted(path.stem for path in TESTS.glob('test_*.py'))
    if names:
        modules = [m for m in modules if m in names]
    passed = failed = 0
    started = time.time()
    for name in modules:
        module = importlib.import_module(name)
        for attr in sorted(vars(module)):
            function = vars(module)[attr]
            if not attr.startswith('test_') or not callable(function) or getattr(function, '__module__', None) != name:
                continue
            try:
                function()
            except Exception:
                failed += 1
                print('FAIL %s.%s' % (name, attr))
                traceback.print_exc()
            else:
                passed += 1
                print('pass %s.%s' % (name, attr))
    print('%d passed, %d failed, in %.1f seconds%s' % (passed, failed, time.time() - started,
                                                     ' (offline: no key, no provider, no network)' if offline else ''))
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
