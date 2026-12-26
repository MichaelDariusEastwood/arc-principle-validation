"""The modules part A reuses unchanged, each pinned by its SHA-256 (design 4.1, 5.1 and 12 item 1).

Unit 83's register domain (charter, forms, oracle, operators, generator, reader) and its base (common, ledger,
registration gate, providers), as deposited with its registration (DOI 10.17605/OSF.IO/MN73W; registration manifest
sha256 013d7008...); and Unit 06's frozen class procedure (DOI 10.17605/OSF.IO/RV2B5) for the scaling-class step. The two
package files `__init__.py` hold only Unit 83's docstrings and are carried with the packages they open.

Every command checks these hashes before it imports anything of the reused packages (`require`), so that a changed byte
stops the run before any call.
"""
import hashlib
from pathlib import Path

REUSED = {
    'p21base/__init__.py': '12d828a45f385ea54db20a69de7ce2e10b52bb29fda50d116704fbec7e4d7d9d',
    'p21base/common.py': '37b9a91ce907c74d2ecfd9fa06145f000cabecdcaeb5b2f6629ba8e2ac1ee192',
    'p21base/ledger.py': '8e94e336699b646a92b46c15c5d85a06f9778f8c4401d68a4a1e435323f07110',
    'p21base/providers.py': '9e90a5c67601b4438a410acdb828f7111be32c57526edba62dd1821a41559e4a',
    'p21base/registration_gate.py': '9c8afd70d694f54eec740a482a9a1839bfd8d2617c8075987c1f49fff267ca81',
    'p21lane/__init__.py': 'c158b28f29db110d5b5c03a6fc42388be6995f6f683f584bef8553508cae6b2d',
    'p21lane/charter.py': '517f2d6aae5b955862f055076bb93c5565bfb2be3a537b1164c3e47419487fd6',
    'p21lane/forms.py': '10af78ec34baf042748c4eaf6099f1a1ef38eea66cd9ab7adeaea85f3c6abbdc',
    'p21lane/oracle.py': '0219b24e742655a6c9c6657a6a64b6fa3f8700269af2f99164bf672106e150b8',
    'p21lane/departures.py': '1e20c0f61f4e402b4e1c2d3c258eb7288d46a81f4306f9d4e044c97e10d6a8ce',
    'p21lane/generate.py': '9e07d6d8c0392e0bced4b64c29ff23a690c6a26beb2d961c63a6c1b7659d5a60',
    'p21lane/reading.py': '90333146cf3e9c007fc8ca79b2a48225b3a525f2d9bd2d76b2efdc68529fcacb',
    'unit06/collector_ac.py': '195d147a7c0503315af2692f095bbbd692beda194f694187b1331116f52ed9e9',
    'unit06/corrector_classifier.py': '8143052fe24230d3426a36d0ac87a63acd63e4d2d1ef3ce304f3b674effac8f0',
}


def stage_root():
    """The directory that holds p21base, p21lane, unit06 and u82."""
    return Path(__file__).resolve().parents[1]


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def problems(root=None):
    """Every reused file whose bytes differ from its pin, or that is absent: [] when all hold."""
    root = Path(root) if root is not None else stage_root()
    out = []
    for rel, expected in sorted(REUSED.items()):
        path = root / rel
        if not path.is_file():
            out.append(rel + ': absent')
        elif sha256_file(path) != expected:
            out.append(rel + ': bytes differ from the pinned sha256 ' + expected)
    return out


def require(root=None):
    found = problems(root)
    if found:
        raise RuntimeError('STOP: a reused module is not the pinned one: ' + '; '.join(found))
