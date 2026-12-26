"""Shared fixtures for part A's self-tests: synthetic seeds, a small bank and synthetic decisions. Nothing here calls a
provider, opens a network address or reads a key; every seed is synthetic, never a Bitcoin block of the run."""
import functools
import hashlib
import random
import socket
import sys
from pathlib import Path


def _refuse(*args, **kwargs):
    raise OSError('the network is refused in part A\'s self-tests')


# Every test runs with the network refused: a connection attempt raises before any packet leaves the machine.
socket.socket.connect = _refuse
socket.socket.connect_ex = _refuse
socket.create_connection = _refuse

STAGE = Path(__file__).resolve().parents[1]
if str(STAGE) not in sys.path:
    sys.path.insert(0, str(STAGE))

from u82 import bank, config, seed  # noqa: E402

SYNTHETIC_BLOCK = hashlib.sha256(b'synthetic block for part A fixtures').hexdigest()
SMALL_QUOTAS = {'candidates': 30, 'sound': 6, 'control': 12, 'c1': 2, 'c2': 3}


def synthetic_seed(label='fixtures'):
    return seed.bank_seed(hashlib.sha256(label.encode('utf-8')).hexdigest())


@functools.lru_cache(maxsize=None)
def small_bank():
    return bank.make_bank(synthetic_seed(), SMALL_QUOTAS)


def miss_vectors(n, miss_rates, pair_d=None, rep=0.45, rng=None):
    """Synthetic miss vectors for the six reviewers from the design's latent model, built with the realised-OC code."""
    from u82 import oc
    rng = rng or random.Random(20261031)
    pair_d = pair_d or {}
    built, why = oc.build(miss_rates, {k: rep for k in config.CORRECTORS}, 0.05, pair_d)
    if built is None:
        raise ValueError(why)
    r, low = built
    tau = {k: oc.ndtri(1.0 - miss_rates[k]) for k in config.CORRECTORS}
    misses, latent = oc._calls(rng, low, r, tau, {k: 0.0 for k in config.CORRECTORS}, n)
    return misses, latent, (r, low, tau)
