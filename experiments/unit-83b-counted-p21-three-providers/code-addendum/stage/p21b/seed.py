"""The bank seed, block H and the seeds of the bootstrap and the sign-flip check (field 344-44, Randomization).

The registered rule, step by step (344-44):
  1. Block H is the lowest Bitcoin block height whose median time past (the median of its own and its ten
     predecessors' timestamps) is at least 24 hours after the code addendum's time (344-55, step 3: the creation time of
     the first version of its manifest file, as OSF's public interface serves it). Its hash is read, once block H plus
     6 exists, from two public explorers (https://mempool.space/api/ and https://blockstream.info/api/), which must
     agree on H and its hash; if they disagree, the reading waits six more blocks and is repeated. The block is named
     once, and no part of the run may name a second block.
  2. The bank seed is the SHA-256 of the UTF-8 text that joins with vertical bars, in this order: the registered seed
     41-D-COUNTED-v0.2|bank|registered-seed|1; this registration's identifier (the five lowercase characters of its
     address); its date registered exactly as the registry's public interface serves it; and block H's hash in
     lowercase hexadecimal. This is Unit 83's derivation (its seal.derive) with block H's hash as a fourth value.
  4. A failed draw-dependent property moves to the next bank of a registered sequence: the same derivation with a
     vertical bar and the counter, 1 to 4, appended.
Statistical models and Randomization (344-71, 344-44): the bootstrap draws from the integer that the SHA-256 of a UTF-8
text gives when read as a big-endian number, the text joining with vertical bars 41-D-COUNTED-v0.2|bootstrap|
registered-seed|1, this registration's identifier, its date registered and block H's hash; the sign-flip check from
the same with 41-D-COUNTED-v0.2|sign-flip|registered-seed|1. The integer is Unit 83's `stats.seed_int` of that text,
which seeds Python's random.Random afresh for each bootstrap and each sign-flip test, as Unit 83's analysis does.

The explorer reader follows Unit 82's reviewed reader (its u82/seed.py: the Esplora endpoints, the halving search on
median time past, the states ready, wait and disagree, and the six-block wait enforced on a disagreement), and adds one
check: at H and at H - 1 it recomputes the median of each block's own and its ten predecessors' timestamps, the
registered definition, and reads any difference from the explorer's mediantime field as a disagreement. It reads the
explorers through a `fetch(url) -> bytes` the caller supplies, so nothing here opens a network address by itself; the
lane passes a fetch with a neutral client name, and the tests pass synthetic chains.
"""
import datetime
import hashlib
import json

from p21lane import stats

from . import cfg

HEX = '0123456789abcdef'


def _text(value, name):
    if not isinstance(value, str) or not value:
        raise ValueError('every input of the derivation is non-empty text: ' + name)
    return value


def block_hash(value):
    text = _text(value, 'block hash').strip()
    if len(text) != 64 or any(c not in HEX for c in text):
        raise ValueError('block H\'s hash is 64 hexadecimal characters in lowercase')
    return text


def seed_text(registered_seed, identifier, date_registered, h_hash, counter=0):
    """The UTF-8 text whose SHA-256 is the seed (344-44, steps 2 and 4)."""
    parts = [_text(registered_seed, 'registered seed'), _text(identifier, 'identifier'),
             _text(date_registered, 'date registered'), block_hash(h_hash)]
    if not isinstance(counter, int) or isinstance(counter, bool) or not 0 <= counter <= 4:
        raise ValueError('the counter of the registered sequence is 0 to 4')
    if counter > 0:
        parts.append(str(counter))
    return '|'.join(parts)


def bank_seed(config, identifier, date_registered, h_hash, counter=0):
    """The bank seed's 32 bytes, as Unit 83's seal.derive returns them (the digest, not its hexadecimal text)."""
    text = seed_text(config['seeds']['bank'], identifier, date_registered, h_hash, counter)
    return hashlib.sha256(text.encode('utf-8')).digest()


def analysis_seed_texts(config, identifier, date_registered, h_hash):
    """The two registered texts of 344-71 whose SHA-256, read as a big-endian integer (Unit 83's stats.seed_int),
    seed the bootstrap and the sign-flip check; each with its SHA-256 for the record."""
    out = {}
    for name in ('bootstrap', 'sign_flip'):
        text = seed_text(config['seeds'][name], identifier, date_registered, h_hash)
        out[name] = {'text': text, 'sha256': hashlib.sha256(text.encode('utf-8')).hexdigest(),
                     'integer_hex': '%064x' % stats.seed_int(text)}
    return out


# ---- Block H, read from two explorers (344-44, step 1).

def addendum_seconds(date_created):
    """The addendum's time in seconds since the epoch, from OSF's date_created (UTC, with or without a zone)."""
    return cfg.parse_time(date_created).timestamp()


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
        return block_hash(text)

    def block(self, h):
        body = json.loads(self._get('block/' + h).decode('utf-8'))
        return {'height': int(body['height']), 'mediantime': int(body['mediantime']), 'hash': str(body['id']).lower(),
                'timestamp': int(body['timestamp'])}

    def median_of_timestamps(self, height):
        """344-44's own definition, recomputed: the median of the timestamps of the block at this height and its ten
        predecessors. The halving search reads the explorer's mediantime field; this checks it where it decides H."""
        if height < 10:
            raise ValueError('%s: height %d has fewer than ten predecessors' % (self.name, height))
        times = []
        for k in range(height - 10, height + 1):
            h = self.hash_at(k)
            record = self.block(h)
            if record['height'] != k or record['hash'] != h:
                raise ValueError('%s: the block at height %d does not read back' % (self.name, k))
            times.append(record['timestamp'])
        return sorted(times)[5]

    def mediantime(self, height):
        h = self.hash_at(height)
        record = self.block(h)
        if record['height'] != height or record['hash'] != h:
            raise ValueError('%s: the block at height %d does not read back' % (self.name, height))
        return record['mediantime'], h

    def lowest_at_or_after(self, target, tip):
        """The lowest height whose median time past is at least target, or None if no block up to the tip has it.
        Median time past never decreases with height, so the search halves."""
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


def read_block_h(config, fetch, date_created, *, now=None, not_before_height=None):
    """Read block H from both explorers. The record's 'state' is
      'ready'    H and its hash agree on both explorers and H + 6 exists on both;
      'wait'     H is not yet mined, or not yet buried by six blocks on both, or an earlier reading found the explorers
                 disagreeing and either tip has not reached the height that reading recorded (six blocks past it);
      'disagree' the explorers differ on H or on its hash: the reading waits for six more blocks and is repeated.
    Every URL read is logged with the SHA-256 of its response."""
    rule = config['block_h']
    target = addendum_seconds(date_created) + rule['delay_seconds']
    readings = []
    for name, base in rule['explorers']:
        explorer = Explorer(name, base, fetch)
        tip = explorer.tip()
        height = explorer.lowest_at_or_after(target, tip)
        entry = {'explorer': name, 'base': base, 'tip': tip, 'height': height, 'hash': None, 'mediantime': None,
                 'previous_mediantime': None, 'read_utc': now or cfg.iso(cfg.utc_now())}
        if height is not None:
            entry['mediantime'], entry['hash'] = explorer.mediantime(height)
            if height > 0:
                entry['previous_mediantime'] = explorer.mediantime(height - 1)[0]
            # The registered definition checked at H and at H - 1, so that H is the lowest height by 344-44's words.
            entry['median_of_timestamps'] = explorer.median_of_timestamps(height)
            entry['previous_median_of_timestamps'] = explorer.median_of_timestamps(height - 1)
        entry['requests'] = explorer.log
        readings.append(entry)
    out = {'addendum_created': str(date_created), 'target_seconds': target,
           'target_utc': datetime.datetime.fromtimestamp(target, datetime.timezone.utc).isoformat(),
           'not_before_height': not_before_height, 'readings': readings, 'H': None, 'hash': None}
    if not_before_height is not None and any(r['tip'] < not_before_height for r in readings):
        out['state'] = 'wait'
        out['why'] = ('the explorers disagreed at an earlier reading; the reading waits until both tips reach height %d'
                      % not_before_height)
        return out
    if any(r['height'] is None for r in readings):
        out['state'] = 'wait'
        out['why'] = 'no block yet has a median time past 24 hours after the addendum\'s time'
        return out
    unlike = [r['explorer'] for r in readings
              if r['median_of_timestamps'] != r['mediantime']
              or r['previous_median_of_timestamps'] != r['previous_mediantime']]
    if unlike:
        # An explorer whose median time past is not the median of the eleven timestamps is read as a disagreement:
        # the reading waits six more blocks and is repeated (open choice O27).
        out['state'] = 'disagree'
        out['retry_at_height'] = max(r['tip'] for r in readings) + rule['burial']
        out['why'] = ('the median time past %s serves at H or H - 1 is not the median of the eleven timestamps; read '
                      'again once six more blocks exist' % ', '.join(unlike))
        return out
    heights = {r['height'] for r in readings}
    hashes = {r['hash'] for r in readings}
    if len(heights) != 1 or len(hashes) != 1:
        out['state'] = 'disagree'
        out['retry_at_height'] = max(r['tip'] for r in readings) + rule['burial']
        out['why'] = 'the explorers differ on H or its hash; read again once six more blocks exist'
        return out
    height = heights.pop()
    if any(r['tip'] < height + rule['burial'] for r in readings):
        out['state'] = 'wait'
        out['why'] = 'block H is not yet buried by six blocks on both explorers'
        out['H'] = height
        return out
    out.update({'state': 'ready', 'H': height, 'hash': hashes.pop()})
    return out
