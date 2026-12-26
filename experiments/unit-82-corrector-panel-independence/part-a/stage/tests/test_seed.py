"""The seed derivation's test vector (design 12 item 3) and block H's reading from two explorers, on synthetic chains."""
import hashlib
import json
import unittest

import support  # noqa: F401
from p21lane import generate
from u82 import config, seed

GENESIS = '000000000019d6689c085ae165831e934ff763ae46a2a6c172b3f1b60a8ce26f'
# Computed independently with `printf '%s' '<seed string>|<genesis hash>' | shasum -a 256` (UNIT82-CODE/ADDENDUM-A.md).
GENESIS_BANK_SEED = '541b902a7dbf1b48674d791b0bd8d66881aa943f736ac49c089668f0b16a5e63'
GENESIS_CANDIDATES_KEY = '58550212ee41ef19c5abb8a27000372d1c9cc5ce105df6708fc8b937c575dd10'
GENESIS_SEQUENCE_1 = '8155249b3bd440be656093d1ba648549c72090c8e8c6abe4a3087edd2eda3dc6'


class FakeChain:
    """Two Esplora explorers over one synthetic chain: height h has median time past base + 600 h (or a shifted copy)."""

    def __init__(self, tip, base, shift=None, other_hash=None):
        self.tip, self.base, self.shift, self.other_hash = tip, base, shift or {}, other_hash or {}
        self.requests = []

    def hash_of(self, explorer, height):
        if (explorer, height) in self.other_hash:
            return self.other_hash[(explorer, height)]
        return hashlib.sha256(b'block %d' % height).hexdigest()

    def mtp(self, explorer, height):
        return self.base + 600 * height + self.shift.get(explorer, 0)

    def __call__(self, url):
        self.requests.append(url)
        for name, base in config.EXPLORERS:
            if url.startswith(base):
                path = url[len(base):]
                break
        else:
            raise AssertionError('an address outside the two explorers: ' + url)
        tip = self.tip[name] if isinstance(self.tip, dict) else self.tip
        if path == 'blocks/tip/height':
            return str(tip).encode()
        if path.startswith('block-height/'):
            return self.hash_of(name, int(path.split('/')[1])).encode()
        if path.startswith('block/'):
            h = path.split('/')[1]
            for height in range(0, tip + 1):
                if self.hash_of(name, height) == h:
                    return json.dumps({'id': h, 'height': height, 'mediantime': self.mtp(name, height)}).encode()
        raise AssertionError('unknown path ' + path)


class SeedTests(unittest.TestCase):
    def test_vector(self):
        s = seed.bank_seed(GENESIS)
        self.assertEqual(s.hex(), GENESIS_BANK_SEED)
        self.assertEqual(seed.bank_seed(GENESIS.upper()).hex(), GENESIS_BANK_SEED)
        self.assertEqual(seed.label_key(s, 'candidates').hex(), GENESIS_CANDIDATES_KEY)
        self.assertEqual(seed.sequence_seed(s, 1).hex(), GENESIS_SEQUENCE_1)
        self.assertEqual(seed.sequence_seed(s, 0), s)
        with self.assertRaises(ValueError):
            seed.sequence_seed(s, 5)

    def test_stream_key_is_the_label_key(self):
        s = seed.bank_seed(GENESIS)
        stream = seed.stream(s, 'order|H-R1')
        first = stream._bytes(32)
        expected = hashlib.sha256(seed.label_key(s, 'order|H-R1') + (0).to_bytes(8, 'big')).digest()
        self.assertEqual(first, expected)
        self.assertIsInstance(stream, generate.Stream)

    def test_labels_are_registered(self):
        s = seed.bank_seed(GENESIS)
        for label in config.SEED_LABELS:
            seed.label_key(s, label)
            seed.label_key(s, label + '|qualified')
        for bad in ('oc', 'random', '', 'Candidates'):
            with self.assertRaises(ValueError):
                seed.label_key(s, bad)

    def test_bad_hash(self):
        for bad in ('xyz', '00' * 31, 'g' * 64):
            with self.assertRaises(ValueError):
                seed.bank_seed(bad)

    def _created(self, seconds):
        import datetime
        return datetime.datetime.fromtimestamp(seconds, datetime.timezone.utc).isoformat().replace('+00:00', '')

    def test_block_h_ready(self):
        base = 1_800_000_000
        part_a = base + 600 * 100 + 17          # part A's time between heights
        chain = FakeChain(tip=400, base=base)
        record = seed.read_block_h(chain, self._created(part_a))
        target = part_a + 86400
        expected = min(h for h in range(401) if base + 600 * h >= target)
        self.assertEqual(record['state'], 'ready')
        self.assertEqual(record['H'], expected)
        self.assertEqual(record['hash'], hashlib.sha256(b'block %d' % expected).hexdigest())
        self.assertLess(record['readings'][0]['previous_mediantime'], target)
        self.assertEqual(record['bank_seed_hex'], seed.bank_seed(record['hash']).hex())
        self.assertTrue(all(r['requests'] for r in record['readings']))

    def test_block_h_waits_until_buried(self):
        base = 1_800_000_000
        part_a = base + 600 * 100
        target_height = (part_a + 86400 - base + 599) // 600
        chain = FakeChain(tip=target_height + 5, base=base)
        self.assertEqual(seed.read_block_h(chain, self._created(part_a))['state'], 'wait')
        chain = FakeChain(tip=target_height - 1, base=base)
        self.assertEqual(seed.read_block_h(chain, self._created(part_a))['state'], 'wait')
        chain = FakeChain(tip=target_height + 6, base=base)
        self.assertEqual(seed.read_block_h(chain, self._created(part_a))['state'], 'ready')

    def test_block_h_disagreement(self):
        base = 1_800_000_000
        part_a = base + 600 * 100
        target_height = (part_a + 86400 - base + 599) // 600
        chain = FakeChain(tip=target_height + 20, base=base,
                          other_hash={('blockstream.info', target_height): 'ab' * 32})
        record = seed.read_block_h(chain, self._created(part_a))
        self.assertEqual(record['state'], 'disagree')
        self.assertEqual(record['retry_at_height'], target_height + 26)
        chain = FakeChain(tip=target_height + 20, base=base, shift={'blockstream.info': -600})
        self.assertEqual(seed.read_block_h(chain, self._created(part_a))['state'], 'disagree')


if __name__ == '__main__':
    unittest.main()
