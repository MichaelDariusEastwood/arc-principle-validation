"""The bank seed, block H and the analysis seeds (344-44), on hand-worked cases and synthetic chains."""
import hashlib
import json

from p21lane import stats
from p21b import seed

from support83b import H_HASH, OSF_ID, WHEN, load_config


def test_the_seed_joins_four_values_with_vertical_bars():
    config = load_config()
    text = '41-D-COUNTED-v0.2|bank|registered-seed|1|' + OSF_ID + '|' + WHEN + '|' + H_HASH
    assert seed.seed_text(config['seeds']['bank'], OSF_ID, WHEN, H_HASH) == text
    assert seed.bank_seed(config, OSF_ID, WHEN, H_HASH) == hashlib.sha256(text.encode('utf-8')).digest()


def test_the_registered_sequence_appends_the_counter():
    config = load_config()
    base = '41-D-COUNTED-v0.2|bank|registered-seed|1|' + OSF_ID + '|' + WHEN + '|' + H_HASH
    for counter in (1, 2, 3, 4):
        assert seed.bank_seed(config, OSF_ID, WHEN, H_HASH, counter) == hashlib.sha256((base + '|%d' % counter).encode()).digest()
    for bad in (5, -1, True):
        try:
            seed.bank_seed(config, OSF_ID, WHEN, H_HASH, bad)
        except ValueError:
            pass
        else:
            raise AssertionError('a counter outside 0 to 4 was accepted')


def test_a_block_hash_must_be_lowercase_hexadecimal():
    config = load_config()
    for bad in (H_HASH.upper(), H_HASH[:-1], H_HASH + '0', '', 'x' * 64):
        try:
            seed.bank_seed(config, OSF_ID, WHEN, bad)
        except ValueError:
            pass
        else:
            raise AssertionError('a bad block hash was accepted: %r' % bad)


def test_the_analysis_seeds_are_the_registered_texts():
    config = load_config()
    texts = seed.analysis_seed_texts(config, OSF_ID, WHEN, H_HASH)
    boot = '41-D-COUNTED-v0.2|bootstrap|registered-seed|1|%s|%s|%s' % (OSF_ID, WHEN, H_HASH)
    flip = '41-D-COUNTED-v0.2|sign-flip|registered-seed|1|%s|%s|%s' % (OSF_ID, WHEN, H_HASH)
    assert texts['bootstrap']['text'] == boot and texts['sign_flip']['text'] == flip
    assert stats.seed_int(boot) == int(hashlib.sha256(boot.encode('utf-8')).hexdigest(), 16)
    assert texts['bootstrap']['integer_hex'] == hashlib.sha256(boot.encode('utf-8')).hexdigest()


class Chain:
    """A synthetic chain on two explorers: height h has timestamp base + 600 (h + 5) seconds, so its median time past,
    the median of its own and its ten predecessors' timestamps, is base + 600 h. A skew moves the served mediantime
    field away from that median, as an explorer that did not follow the definition would."""

    def __init__(self, tip, base, hashes=None, skew=0):
        self.tip, self.base = tip, base
        self.hashes = hashes or {}
        self.skew = skew

    def hash(self, h):
        return self.hashes.get(h) or hashlib.sha256(('block%d' % h).encode()).hexdigest()

    def fetch(self, url):
        path = url.split('/api/', 1)[1]
        if path == 'blocks/tip/height':
            return str(self.tip).encode()
        if path.startswith('block-height/'):
            return self.hash(int(path.split('/')[1])).encode()
        if path.startswith('block/'):
            wanted = path.split('/')[1]
            for h in range(self.tip + 1):
                if self.hash(h) == wanted:
                    return json.dumps({'id': wanted, 'height': h, 'mediantime': self.base + 600 * h + self.skew,
                                       'timestamp': self.base + 600 * (h + 5)}).encode()
        raise KeyError(url)


def two(first, second):
    def fetch(url):
        return (first if 'mempool.space' in url else second).fetch(url)
    return fetch


ADDENDUM = '2026-11-10T12:00:00.000000'


def test_block_h_is_the_lowest_block_a_day_after_the_addendum():
    config = load_config()
    start = seed.addendum_seconds(ADDENDUM)
    base = int(start) - 600 * 100
    chain = Chain(400, base)
    reading = seed.read_block_h(config, two(chain, chain), ADDENDUM)
    target = start + 86400
    assert reading['state'] == 'ready'
    h = reading['H']
    assert base + 600 * h >= target and base + 600 * (h - 1) < target
    assert reading['hash'] == chain.hash(h)


def test_block_h_waits_for_six_blocks_and_for_its_time():
    config = load_config()
    start = int(seed.addendum_seconds(ADDENDUM))
    base = start - 600 * 100
    target_height = 100 + 144
    shallow = Chain(target_height + 5, base)
    assert seed.read_block_h(config, two(shallow, shallow), ADDENDUM)['state'] == 'wait'
    early = Chain(200, base)
    assert seed.read_block_h(config, two(early, early), ADDENDUM)['state'] == 'wait'
    deep = Chain(target_height + 6, base)
    assert seed.read_block_h(config, two(deep, deep), ADDENDUM)['state'] == 'ready'


def test_explorers_that_disagree_wait_six_more_blocks():
    config = load_config()
    start = int(seed.addendum_seconds(ADDENDUM))
    base = start - 600 * 100
    one = Chain(300, base)
    other = Chain(300, base, hashes={244: 'f' * 64})
    reading = seed.read_block_h(config, two(one, other), ADDENDUM)
    assert reading['state'] == 'disagree' and reading['retry_at_height'] == 306
    again = seed.read_block_h(config, two(one, one), ADDENDUM, not_before_height=306)
    assert again['state'] == 'wait'
    later = Chain(306, base)
    assert seed.read_block_h(config, two(later, later), ADDENDUM, not_before_height=306)['state'] == 'ready'


def test_a_median_time_past_unlike_the_eleven_timestamps_is_a_disagreement():
    config = load_config()
    start = int(seed.addendum_seconds(ADDENDUM))
    base = start - 600 * 100
    honest = Chain(300, base)
    reading = seed.read_block_h(config, two(honest, honest), ADDENDUM)
    assert reading['state'] == 'ready'
    for r in reading['readings']:
        assert r['median_of_timestamps'] == r['mediantime'] == base + 600 * reading['H']
        assert r['previous_median_of_timestamps'] == r['previous_mediantime']
    skewed = Chain(300, base, skew=1)
    reading = seed.read_block_h(config, two(honest, skewed), ADDENDUM)
    assert reading['state'] == 'disagree' and reading['retry_at_height'] == 306
    assert 'blockstream' in reading['why'] and 'mempool' not in reading['why']
