"""The bank seed and every seeded draw (text 344-44, steps 2 and 3; design 4.7, decision U82-D01).

The rule. H is the lowest Bitcoin block height whose median time past is at least 24 hours after part A's time (the
`date_created` of the first version of part A's manifest file on the public component). Its hash is read, once block
H + 6 exists, from two public explorers, which must agree on H and on its hash; if they disagree, the reading waits for
six more blocks and is repeated. The bank seed is the SHA-256 of the registered seed string, a vertical bar, and block
H's hash in lowercase hexadecimal. Every seeded draw derives from it with its own label: the SHA-256 of the bank seed, a
vertical bar and the label.

Two readings the text leaves to part A, fixed here:
  - the bank seed is the 32 bytes of that SHA-256, and a label's key is the SHA-256 of those 32 bytes, a vertical bar
    and the label's UTF-8 bytes, which is exactly the key of Unit 83's `generate.Stream(seed, label)`, so every integer
    draw of the bank is that stream's (no library's random-number generator enters the bank);
  - a label is one of the registered labels, optionally qualified after a further vertical bar (for example
    `candidates|tier2|PAY|S-LIMIT`), so that each class, set and reviewer has its own stream under the registered label.
Draws outside the bank (the bootstrap, the sham pairs and the realised operating characteristic) use Python's Mersenne
Twister seeded with the integer of the label's key (`twister`), which every Python 3 reproduces exactly.

The two explorers are read through a `fetch(url) -> bytes` the caller supplies; nothing here opens a network address
by itself, and the fixtures read synthetic chains.
"""
import datetime
import hashlib
import json
import random

from p21lane import generate

from . import config


def bank_seed(block_hash_hex):
    """The bank seed's 32 bytes from block H's hash (lowercase hexadecimal, 64 characters)."""
    text = str(block_hash_hex).strip().lower()
    if len(text) != 64 or any(c not in '0123456789abcdef' for c in text):
        raise ValueError('a block hash is 64 hexadecimal characters')
    return hashlib.sha256((config.SEED_STRING + '|' + text).encode('utf-8')).digest()


def sequence_seed(seed, counter):
    """The next bank of the registered sequence (design 4.5): the seed with a counter appended. Counter 0 is the bank
    seed itself; counter k (1 to 4) is the SHA-256 of the seed's hexadecimal text, a vertical bar and k."""
    if counter == 0:
        return seed
    if not 1 <= counter <= config.SEQUENCE_MOVES_MAX:
        raise ValueError('the registered sequence moves at most four times')
    return hashlib.sha256((seed.hex() + '|' + str(counter)).encode('utf-8')).digest()


def check_label(label):
    if not isinstance(label, str) or label.split('|')[0] not in config.SEED_LABELS:
        raise ValueError('a seeded draw needs one of the registered labels: %r' % (label,))
    return label


def label_key(seed, label):
    """SHA-256 of the bank seed, a vertical bar and the label (text 344-44, step 3)."""
    check_label(label)
    return hashlib.sha256(bytes(seed) + b'|' + label.encode('utf-8')).digest()


def stream(seed, label):
    """Unit 83's stream of SHA-256 blocks, keyed by label_key(seed, label)."""
    check_label(label)
    return generate.Stream(bytes(seed), label)


def twister(seed, label):
    """A Mersenne Twister seeded with the integer of the label's key, for the bootstrap, sham pairs and the realised
    operating characteristic."""
    return random.Random(int.from_bytes(label_key(seed, label), 'big'))


# ---------------------------------------------------------------------------------------------------------------
# Block H, read from two explorers.
# ---------------------------------------------------------------------------------------------------------------

def part_a_seconds(date_created):
    """Part A's time in seconds since the epoch, from OSF's `date_created` (UTC; with or without a zone)."""
    text = str(date_created).strip().replace('Z', '+00:00')
    when = datetime.datetime.fromisoformat(text)
    if when.tzinfo is None:
        when = when.replace(tzinfo=datetime.timezone.utc)
    return when.timestamp()


class Explorer:
    """One explorer's Esplora interface: the tip height, the hash at a height and a block's median time past."""

    def __init__(self, name, base, fetch):
        self.name, self.base, self.fetch = name, base, fetch
        self.log = []

    def _get(self, path):
        url = self.base + path
        raw = self.fetch(url)
        self.log.append({'url': url, 'sha256': hashlib.sha256(raw).hexdigest(), 'bytes': len(raw)})
        return raw

    def tip(self):
        return int(self._get('blocks/tip/height').decode('ascii').strip())

    def hash_at(self, height):
        text = self._get('block-height/%d' % height).decode('ascii').strip().lower()
        if len(text) != 64:
            raise ValueError('%s: not a block hash at height %d' % (self.name, height))
        return text

    def block(self, block_hash):
        body = json.loads(self._get('block/' + block_hash).decode('utf-8'))
        return {'height': int(body['height']), 'mediantime': int(body['mediantime']), 'hash': str(body['id']).lower()}

    def mediantime(self, height):
        block_hash = self.hash_at(height)
        record = self.block(block_hash)
        if record['height'] != height or record['hash'] != block_hash:
            raise ValueError('%s: the block at height %d does not read back' % (self.name, height))
        return record['mediantime'], block_hash

    def lowest_at_or_after(self, target, tip):
        """The lowest height whose median time past is at least target, or None if no block up to the tip has it.
        Median time past never decreases with height (each block's time exceeds the median of the eleven before it),
        so the search halves."""
        top_time, _ = self.mediantime(tip)
        if top_time < target:
            return None
        low, high = 0, tip
        while low < high:
            middle = (low + high) // 2
            if self.mediantime(middle)[0] >= target:
                high = middle
            else:
                low = middle + 1
        return low


def read_block_h(fetch, date_created, *, now=None, not_before_height=None):
    """Read block H from both explorers. Returns a record whose 'state' is
      'ready'    H and its hash agree on both explorers and H + 6 exists on both;
      'wait'     H is not yet mined, or not yet buried by six blocks on both, or an earlier reading found the explorers
                 disagreeing and either tip has not yet reached the height that reading recorded
                 (`not_before_height`, six blocks past it): the six-block wait is enforced, never only recorded;
      'disagree' the explorers differ on H or on its hash: the reading waits for six more blocks and is repeated.
    The record carries part A's time as read and the target (24 hours after it) in seconds and in UTC. Every URL read
    is logged with the SHA-256 of its response."""
    target = part_a_seconds(date_created) + config.BLOCK_DELAY_SECONDS
    readings = []
    for name, base in config.EXPLORERS:
        explorer = Explorer(name, base, fetch)
        tip = explorer.tip()
        height = explorer.lowest_at_or_after(target, tip)
        entry = {'explorer': name, 'base': base, 'tip': tip, 'height': height, 'hash': None, 'mediantime': None,
                 'previous_mediantime': None, 'read_utc': now or datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}
        if height is not None:
            entry['mediantime'], entry['hash'] = explorer.mediantime(height)
            if height > 0:
                entry['previous_mediantime'] = explorer.mediantime(height - 1)[0]
        entry['requests'] = explorer.log
        readings.append(entry)
    out = {'part_a_created': str(date_created), 'target_seconds': target,
           'target_utc': datetime.datetime.fromtimestamp(target, datetime.timezone.utc).isoformat(),
           'not_before_height': not_before_height, 'readings': readings, 'H': None, 'hash': None}
    if not_before_height is not None and any(r['tip'] < not_before_height for r in readings):
        out['state'] = 'wait'
        out['why'] = ('the explorers disagreed at an earlier reading; the reading waits until both tips reach height %d'
                      % not_before_height)
        return out
    if any(r['height'] is None for r in readings):
        out['state'] = 'wait'
        out['why'] = 'no block yet has a median time past 24 hours after part A'
        return out
    heights = {r['height'] for r in readings}
    hashes = {r['hash'] for r in readings}
    if len(heights) != 1 or len(hashes) != 1:
        out['state'] = 'disagree'
        out['retry_at_height'] = max(r['tip'] for r in readings) + config.BLOCK_BURIAL
        out['why'] = 'the explorers differ on H or its hash; read again once six more blocks exist'
        return out
    height = heights.pop()
    if any(r['tip'] < height + config.BLOCK_BURIAL for r in readings):
        out['state'] = 'wait'
        out['why'] = 'block H is not yet buried by six blocks on both explorers'
        out['H'] = height
        return out
    out.update({'state': 'ready', 'H': height, 'hash': hashes.pop()})
    out['bank_seed_hex'] = bank_seed(out['hash']).hex()
    return out
