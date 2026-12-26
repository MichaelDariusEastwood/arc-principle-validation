"""The bank step (344-44): Unit 83's public sets rebuilt to its published file's SHA-256, the registered labels, the
registered sequence on a draw-dependent failure, the commitment's contents and its seal; on synthetic seeds."""
import hashlib
import json
import os

from p21base.common import GateError, file_sha
from p21lane import forms, generate, schedule
from p21b import bank, seed

from support83b import H_HASH, OSF_ID, WHEN, load_config, seed_bytes, small_config, temp_root


def test_unit_83s_public_sets_rebuild_to_their_published_sha256():
    config = load_config()
    sets = bank.rebuild_public(config, generate._load_oracle())
    root = temp_root()
    from p21base.common import save
    save(root / 'public_sets.json', generate.public_to_json(sets))
    assert file_sha(root / 'public_sets.json') == 'c1b372f2b99b019c88a23893a338c68d4393e2ed02c0d8254a6a907088c73a6d'
    assert config['parent']['public_sets_sha256'] == file_sha(root / 'public_sets.json')


def test_the_banks_draw_under_the_registered_labels_and_identifiers():
    config = small_config()
    s = seed_bytes(config)
    for engine in ('gpt-6-luna', 'claude-sonnet-5-5', 'deepseek-flash'):
        made = generate.make_bank(s, 3, engine, 2)
        stream = generate.Stream(s, 'bank|tier3|%s|pair1' % engine)
        order = list(forms.FORMS) * 3
        stream.shuffle(order)
        assert [case['form'] for case in made['pairs'][0]['cases']] == order
        assert made['pairs'][0]['cases'][0]['case_id'] == '%s:1:1' % engine
        assert all(case['tier'] == 3 for pair in made['pairs'] for case in pair['cases'])
        plan = schedule.make(engine, 2, made, s)
        rng = generate.Stream(s, 'schedule|tier3|%s|pair1' % engine)
        assert plan['pairs'][0]['faulty_block1'] == sorted(rng.sample(range(1, 19), 9))


def test_a_draw_dependent_failure_moves_along_the_registered_sequence():
    config = load_config()
    seen = []

    def make(seed_bytes_value, engines, n_pairs, oracle):
        seen.append(seed_bytes_value)
        if len(seen) <= 2:
            raise generate.PropertyFailure(2 if len(seen) == 1 else 3, 'synthetic')
        return {}, {}
    counter, s, banks, schedules, attempts = bank.draw(config, OSF_ID, WHEN, H_HASH, None, n_pairs=1, make=make)
    assert counter == 2 and [a['property'] for a in attempts] == [2, 3]
    assert seen == [seed.bank_seed(config, OSF_ID, WHEN, H_HASH, k) for k in (0, 1, 2)]


def test_a_fifth_failure_or_another_property_is_refused():
    config = load_config()

    def always(*args):
        raise generate.PropertyFailure(2, 'synthetic')
    try:
        bank.draw(config, OSF_ID, WHEN, H_HASH, None, n_pairs=1, make=always)
    except GateError as exc:
        assert 'registration update' in str(exc)
    else:
        raise AssertionError('a fifth failure was accepted')

    def defect(*args):
        raise generate.PropertyFailure(1, 'synthetic')
    try:
        bank.draw(config, OSF_ID, WHEN, H_HASH, None, n_pairs=1, make=defect)
    except GateError as exc:
        assert 'implementation defect' in str(exc)
    else:
        raise AssertionError('a defect moved along the sequence')


def confirmation():
    return {'registration_id': OSF_ID, 'date_registered': WHEN, 'registration_response_sha256': 'a' * 64,
            'read_utc': '2026-11-12T10:00:00+00:00',
            'addendum': {'manifest_sha256': 'b' * 64, 'date_created': '2026-11-10T12:00:00.000000'}}


def reading():
    return {'state': 'ready', 'H': 960000, 'hash': H_HASH, 'readings': [{'explorer': 'mempool'}, {'explorer': 'blockstream'}],
            'target_utc': '2026-11-11T12:00:00+00:00'}


def test_the_commitment_holds_the_derivation_the_files_and_the_anchors():
    config = load_config()
    root = temp_root()
    commitment = bank.write(root, config, confirmation(), reading(), n_pairs=40, code_hashes={'p21b/x.py': 'c' * 64},
                            repair_files=[])
    d = commitment['derivation']
    assert d['registration_id'] == OSF_ID and d['date_registered'] == WHEN and d['block_h'] == 960000
    assert d['block_h_hash'] == H_HASH and d['counter'] == 0
    assert d['addendum_manifest_sha256'] == 'b' * 64 and d['addendum_time'] == '2026-11-10T12:00:00.000000'
    assert d['bank_seed_sha256'] == hashlib.sha256(seed.bank_seed(config, OSF_ID, WHEN, H_HASH)).hexdigest()
    assert set(commitment['files']) == {'bank/tier3-gpt-6-luna.json', 'bank/tier3-claude-sonnet-5-5.json',
                                        'bank/tier3-deepseek-flash.json', 'schedule/tier3-gpt-6-luna.json',
                                        'schedule/tier3-claude-sonnet-5-5.json', 'schedule/tier3-deepseek-flash.json',
                                        'answers/tier3.json'}
    assert set(commitment['anchor_requests_sha256']) == {'PM', 'SM', 'PC', 'SC'}
    assert commitment['unit83_public_sets_sha256'] == config['parent']['public_sets_sha256']
    assert commitment['analysis_seed_texts']['bootstrap']['text'].startswith('41-D-COUNTED-v0.2|bootstrap|registered-seed|1|')
    assert bank.bank_seed(root, config) == seed.bank_seed(config, OSF_ID, WHEN, H_HASH)
    assert bank.verify(root)['study_id'] == config['study_id']
    assert not os.access(root / bank.COMMITMENT, os.W_OK)
    try:
        bank.write(root, config, confirmation(), reading(), n_pairs=40, code_hashes={}, repair_files=[])
    except GateError:
        pass
    else:
        raise AssertionError('the bank step ran twice in one workspace')
    path = root / 'answers' / 'tier3.json'
    answers = json.loads(path.read_text())
    key = sorted(answers)[0]
    answers[key] = 'ABCD|PAY|2027-01-04|-1|DONE|-'
    path.write_text(json.dumps(answers))
    try:
        bank.verify(root)
    except GateError:
        pass
    else:
        raise AssertionError('a changed sealed file was not found')


def test_the_bank_step_refuses_a_block_that_is_not_ready():
    try:
        bank.write(temp_root(), load_config(), confirmation(), {'state': 'wait', 'why': 'not yet'}, n_pairs=1,
                   code_hashes={}, repair_files=[])
    except GateError:
        pass
    else:
        raise AssertionError('a bank was drawn before block H was ready')
