"""The bank step and the bank commitment (field 344-44, Randomization, steps 2 to 5; 344-55, Starting, step 5).

Once block H and six blocks after it exist, the bank step: the run reads this registration's record from the
registry's public interface and the author confirms it (gate.confirm_registration); derives the seed (seed.bank_seed);
makes and checks the bank and its schedules; rebuilds Unit 83's public sets and checks their SHA-256; builds the
anchors; and deposits the bank commitment on the component (osf.deposit), before any call of admission.

The registered rules (344-44):
  - Every draw comes from Unit 83's generator (p21lane/generate.py and p21lane/schedule.py, reused unchanged by hash):
    a stream of SHA-256 blocks keyed by the SHA-256 of the bank seed, a vertical bar and the draw's label, with the labels
    its code gives (bank|tier3|<engine>|pair<i> for a pair's cases and schedule|tier3|<engine>|pair<i> for its
    schedule), the engine's name in every draw its identifier as sent: gpt-6-luna, claude-sonnet-5-5 and deepseek-flash.
  - The bank holds 330 pairs for each of the three engines, all at tier 3, made at the bank step whatever admission
    later finds; pairs above a look's size are never read. Its registered properties are checked as registered for Unit
    83 (generate.check, with Unit 83's independent oracle), on these three banks. If a property that depends on the
    draw fails (Unit 83's properties 2 and 3), generation moves to the next bank of a registered sequence, the same
    derivation with a vertical bar and the counter, 1 to 4, appended, every attempt recorded in the bank commitment; a
    fifth failure needs a registration update. Nothing in a bank is ever edited by hand. Any other failure is an
    implementation defect, met by a dated repair file before the bank commitment.
  - Admission's controls and the anchors use Unit 83's public sets, which its generator makes from its separate
    registered public seed alone (41-D-COUNTED-v0.1|public|registered-seed|1), never from either unit's bank seed; they
    are rebuilt at the bank step and checked against the SHA-256 of Unit 83's published file of them, c1b372f2....
  - The bank commitment holds the derivation's inputs (this registration's record as read, with the SHA-256 of the
    registry's response; the code addendum's manifest hash and time; H and both explorers' readings; the counter; and
    the seed's SHA-256), the SHA-256 of every bank and schedule file, the SHA-256 of Unit 83's public sets as rebuilt,
    the SHA-256 of the four anchor requests, the SHA-256 of the code that made the bank and of every repair file.
The sealed answers (each case's required entry, keyed by Unit 83's case key) are written beside the bank and committed,
as Unit 83's init wrote them, so that the scorer reads only a table of keys and lines and the sealed answers.
"""
import hashlib
import json
import os
from pathlib import Path

from p21base.common import GateError, file_sha, now, save
from p21lane import forms, generate, schedule
from p21lane import seal as u83seal

from . import anchors, cfg, gate, seed

COMMITMENT = gate.COMMITMENT
TIER = 3


def bank_path(root, engine):
    return u83seal.bank_path(root, TIER, engine)


def schedule_path(root, engine):
    return u83seal.schedule_path(root, TIER, engine)


def make_all(seed_bytes, engines, n_pairs, oracle):
    """Every bank and schedule for one seed, each checked; raises PropertyFailure on the first failure."""
    banks, schedules = {}, {}
    for engine in engines:
        bank = generate.make_bank(seed_bytes, TIER, engine, n_pairs)
        plan = schedule.make(engine, n_pairs, bank, seed_bytes)
        generate.check(bank, plan, oracle)
        banks[engine] = bank
        schedules[engine] = plan
    return banks, schedules


def draw(config, identifier, date_registered, h_hash, oracle, *, n_pairs=None, engines=None, make=None):
    """The registered sequence (344-44, step 4): the bank of counter 0, then 1 to 4 on a draw-dependent failure.
    Returns (counter, seed bytes, banks, schedules, attempts)."""
    n_pairs = n_pairs or config['bank']['pairs']
    engines = engines or cfg.engines(config)
    make = make or make_all
    attempts = []
    for counter in range(config['bank']['max_sequence'] + 1):
        seed_bytes = seed.bank_seed(config, identifier, date_registered, h_hash, counter)
        try:
            banks, schedules = make(seed_bytes, engines, n_pairs, oracle)
        except generate.PropertyFailure as failure:
            if failure.number not in (2, 3):
                raise GateError('implementation defect, %s; a dated repair file before the bank commitment, then the bank '
                                'step again in a fresh workspace' % failure)
            attempts.append({'counter': counter, 'property': failure.number, 'message': str(failure), 'utc': now()})
            continue
        return counter, seed_bytes, banks, schedules, attempts
    raise GateError('a fifth failure of a draw-dependent property: the generator\'s ranges need a registration update')


def rebuild_public(config, oracle):
    """Unit 83's public sets, rebuilt from its registered public seed and checked against its published file's SHA-256."""
    sets = generate.public_sets(config['parent']['public_seed'])
    try:
        generate.check_public(sets, oracle)
    except generate.PropertyFailure as failure:
        raise GateError('implementation defect in the public sets, ' + str(failure))
    return sets


def write(root, config, confirmation, block_reading, *, n_pairs=None, oracle=None, code_hashes=None, repair_files=None,
          make=None, reread=None):
    """The bank step's files and the bank commitment (344-44, step 5). It cannot be repeated in a workspace. `reread`
    is the registry record read again just before the draw (gate.reread_registration), recorded beside the
    confirmation's reading."""
    root = Path(root)
    if (root / COMMITMENT).exists() or (root / 'bank').exists():
        raise GateError('the bank step cannot be repeated in the same workspace')
    if block_reading.get('state') != 'ready':
        raise GateError('block H is not ready: ' + str(block_reading.get('why')))
    oracle = oracle or generate._load_oracle()
    identifier, date_registered = confirmation['registration_id'], confirmation['date_registered']
    h_hash = block_reading['hash']
    counter, seed_bytes, banks, schedules, attempts = draw(config, identifier, date_registered, h_hash, oracle,
                                                           n_pairs=n_pairs, make=make)
    sets = rebuild_public(config, oracle)
    answers = {}
    for engine, bank in banks.items():
        save(bank_path(root, engine), generate.bank_to_json(bank), exclusive=True)
        save(schedule_path(root, engine), schedules[engine], exclusive=True)
        for pair in bank['pairs']:
            for case in pair['cases']:
                answers[u83seal.case_key(case['case_id'], seed_bytes)] = forms.line(forms.required(case))
    save(u83seal.answers_path(root, TIER), answers, exclusive=True)
    public_seed = u83seal.public_seed_bytes(config['parent']['public_seed'])
    public_answers = {u83seal.case_key(item['case']['case_id'], public_seed): forms.line(forms.required(item['case']))
                      for item in generate.public_items(sets)}
    save(root / 'public' / 'public_sets.json', generate.public_to_json(sets), exclusive=True)
    save(root / 'public' / 'answers.json', public_answers, exclusive=True)
    public_sha = file_sha(root / 'public' / 'public_sets.json')
    if public_sha != config['parent']['public_sets_sha256']:
        raise GateError('Unit 83\'s public sets rebuilt here do not have the SHA-256 of its published file (%s, not %s)'
                        % (public_sha, config['parent']['public_sets_sha256']))
    files = {}
    for folder in ('bank', 'schedule', 'answers'):
        for path in sorted((root / folder).glob('*.json')):
            files[path.relative_to(root).as_posix()] = file_sha(path)
    texts = seed.analysis_seed_texts(config, identifier, date_registered, h_hash)
    commitment = {
        'study_id': config['study_id'], 'generator_version': generate.GENERATOR_VERSION,
        'schedule_version': schedule.SCHEDULE_VERSION, 'tier': TIER, 'n_pairs': n_pairs or config['bank']['pairs'],
        'engines': cfg.engines(config),
        'derivation': {'registered_seed': config['seeds']['bank'], 'registration_id': identifier,
                       'date_registered': date_registered,
                       'registry_response_sha256': confirmation['registration_response_sha256'],
                       'registration_read_utc': confirmation['read_utc'],
                       'registration_read_again_at_the_draw': reread,
                       'registration_record': {k: confirmation.get(k) for k in ('registration_id', 'registration_url',
                                                                                'date_registered', 'registered_from',
                                                                                'title', 'component_public',
                                                                                'confirmed_utc')},
                       'confirmation_sha256': (file_sha(root / gate.CONFIRMATION)
                                               if (root / gate.CONFIRMATION).exists() else None),
                       'addendum_manifest_sha256': confirmation['addendum']['manifest_sha256'],
                       'addendum_time': confirmation['addendum']['date_created'],
                       'block_h': block_reading['H'], 'block_h_hash': h_hash,
                       'block_h_readings': block_reading['readings'], 'block_h_target_utc': block_reading['target_utc'],
                       'counter': counter, 'bank_seed_sha256': hashlib.sha256(seed_bytes).hexdigest()},
        'attempts': attempts, 'files': files,
        'unit83_public_sets_sha256': public_sha,
        'public_answers_sha256': file_sha(root / 'public' / 'answers.json'),
        'anchor_requests_sha256': anchors.digests(sets),
        'anchor_requests_hash_form': anchors.HASH_FORM,
        'analysis_seed_texts': texts,
        'code_sha256': code_hashes if code_hashes is not None else gate.code_hashes(),
        'repair_files': repair_files if repair_files is not None else gate.read_repairs(root)[0],
        'created_utc': now(),
    }
    save(root / COMMITMENT, commitment, exclusive=True)
    os.chmod(root / COMMITMENT, 0o444)
    return commitment


def bank_seed(root, config):
    """The bank seed, recomputed from the commitment's derivation and checked against its hash."""
    commitment = json.loads((Path(root) / COMMITMENT).read_text('utf-8'))
    d = commitment['derivation']
    seed_bytes = seed.bank_seed(config, d['registration_id'], d['date_registered'], d['block_h_hash'], d['counter'])
    if hashlib.sha256(seed_bytes).hexdigest() != d['bank_seed_sha256']:
        raise GateError('the bank seed does not match its commitment')
    return seed_bytes


def seed_texts(root):
    return json.loads((Path(root) / COMMITMENT).read_text('utf-8'))['analysis_seed_texts']


def verify(root):
    """Every committed file still holds its committed bytes."""
    commitment = json.loads((Path(root) / COMMITMENT).read_text('utf-8'))
    for rel, expected in commitment['files'].items():
        if file_sha(Path(root) / rel) != expected:
            raise GateError('a sealed file changed: ' + rel)
    if file_sha(Path(root) / 'public' / 'public_sets.json') != commitment['unit83_public_sets_sha256']:
        raise GateError('a sealed public file changed: public/public_sets.json')
    if file_sha(Path(root) / 'public' / 'answers.json') != commitment['public_answers_sha256']:
        raise GateError('a sealed public file changed: public/answers.json')
    return commitment


def load_public(root):
    return u83seal.load_public(root)
