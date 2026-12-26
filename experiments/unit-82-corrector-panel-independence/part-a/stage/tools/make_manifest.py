"""Part A's manifest (design 4.7 item 1; text 344-44, step 1): every file of the code with its SHA-256, the tier-4
constants, the codebook and the reused modules' pins. Run from the stage folder:

    python3 tools/make_manifest.py

It writes PART-A-MANIFEST.json beside u82/, listing every file under p21base/, p21lane/, unit06/, u82/, tests/ and
tools/ and the stage's own data files, compiled caches excluded. It never lists itself.
"""
import datetime
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from u82 import codebook, config, pins, tier4  # noqa: E402

FOLDERS = ('p21base', 'p21lane', 'unit06', 'u82', 'tests', 'tools')
DATA = ('CODEBOOK.txt', 'TIER4-CONSTANTS.json')
NAME = 'PART-A-MANIFEST.json'


def files():
    out = {}
    for folder in FOLDERS:
        for path in sorted((ROOT / folder).rglob('*')):
            if path.is_file() and '__pycache__' not in path.parts and path.suffix != '.pyc':
                out[path.relative_to(ROOT).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    for name in DATA:
        out[name] = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
    return out


def main():
    problems = pins.problems(ROOT)
    if problems:
        raise SystemExit('STOP: ' + '; '.join(problems))
    listed = files()
    manifest = {
        'study_id': config.STUDY_ID, 'unit': config.UNIT_CODE, 'registration_doi': config.REGISTRATION_DOI,
        'made_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
        'made_by': 'tools/make_manifest.py', 'files': listed, 'reused_pins': pins.REUSED,
        'tier4_constants': tier4.CONSTANTS, 'codebook': {'type': codebook.TYPE, 'rule': codebook.RULE},
    }
    (ROOT / NAME).write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    print('%s: %d files, sha256 %s' % (NAME, len(listed), hashlib.sha256((ROOT / NAME).read_bytes()).hexdigest()))


if __name__ == '__main__':
    main()
