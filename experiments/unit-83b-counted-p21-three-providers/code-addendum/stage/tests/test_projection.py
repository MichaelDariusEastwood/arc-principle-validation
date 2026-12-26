"""The money rules (344-47, 344-51): the pair's gate, admission's projection, one reservation, the second look's size
in steps of 22, and the slots the journal is read by; hand-worked figures."""
from p21b import collect, projection

from support83b import load_config, small_config


def close(a, b, eps=1e-9):
    return abs(a - b) <= eps


def test_the_pairs_gate_is_about_067_on_luna_and_320_on_deepseek():
    config = load_config()
    # One attempt of 36 corrector, 36 monitor, 36 twin, 6 duplicate and 36 windowed calls, each at the 16,000-token cap
    # with its input at twice its planned length plus 4,096 tokens, at the reservation prices.
    assert close(collect.pair_gate(config, 'gpt-6-luna', 1), 0.66765225)
    assert close(collect.pair_gate(config, 'deepseek-flash', 1), 3.2047308)
    assert round(collect.pair_gate(config, 'gpt-6-luna', 1), 2) == 0.67
    assert round(collect.pair_gate(config, 'deepseek-flash', 1), 2) == 3.20


def test_one_reservation_is_a_pairs_part_of_a_batch_under_one_dollar_on_sonnet():
    config = load_config()
    part = projection.reservation_for(config, 'claude-sonnet-5-5')
    assert close(part, 0.88979) and part < 1.0
    assert close(projection.reservation_for(config, 'gpt-6-luna'), collect.pair_gate(config, 'gpt-6-luna', 1))


def test_admissions_projection_on_a_hand_worked_case():
    config = load_config()
    out = projection.admission_projection(config, 'gpt-6-luna', 1.5, 0.004, 0.005)
    # 36 x 0.691 x 0.005 + 36 x 0.442 x 0.004 + 36 x 0.268 x 0.449 x 0.004 + 6 x 0.004 = 0.229355808 a pair.
    assert close(out['per_pair_usd'], 0.229355808)
    assert close(out['pairs_usd'], 220 * 0.229355808 * 1.01)
    assert close(out['window_usd'], 220 * 36 * 0.329 * 0.004)
    assert close(out['anchors_usd'], 24 * (12 * 0.004 + 6 * 0.005))
    assert close(out['projection_usd'], 65.4252327876)
    sonnet = projection.admission_projection(config, 'claude-sonnet-5-5', 3.0, 0.08, 0.1)
    assert close(sonnet['window_usd'], 110 * 36 * 0.628 * 0.08) and close(sonnet['anchors_usd'], 30 * (12 * 0.08 + 6 * 0.1))
    assert sonnet['q'] == 0.02 and sonnet['s'] == 0.055


def test_the_slots_the_journal_is_read_by():
    assert projection.pair_of('gpt-6-luna:12:2:6:N') == (12, 'N')
    assert projection.pair_of('claude-sonnet-5-5:3:1:18:W:1') == (3, 'W')
    assert projection.pair_of('deepseek-flash:7:1:2:M/r2') == (7, 'M')
    assert projection.pair_of('gpt-6-luna:7:1:2:C#attempt3') == (7, 'C')
    assert projection.pair_of('admit:gpt-6-luna:verdict14:3') is None
    assert projection.pair_of('gpt-6-luna:anchor:at-10:PM:1') is None


def test_anchor_sets_to_come():
    config = load_config()
    assert projection.anchor_sets_to_come(config, 'claude-sonnet-5-5', 110, 330, set()) == 30
    assert projection.anchor_sets_to_come(config, 'gpt-6-luna', 110, 330, set()) == 23
    assert projection.anchor_sets_to_come(config, 'gpt-6-luna', 110, 330, {'stage2-start'}) == 22
    assert projection.anchor_sets_to_come(config, 'deepseek-flash', 220, 242, {'stage2-start'}) == 2


def test_the_second_looks_size_is_the_largest_step_both_caps_carry():
    config = small_config()
    sizes = list(range(config['looks']['sizes'][1], config['looks']['second_most'] + 1, config['looks']['second_step']))
    assert sizes == [8, 10, 12]
    original = projection.pair_charges, projection.anchor_set_charges
    projection.pair_charges = lambda root, config, engine, n: {p: (1.0 if engine == 'gpt-6-luna' else 2.0) for p in range(1, n + 1)}
    projection.anchor_set_charges = lambda root, config, engine: {}
    try:
        engines = ['gpt-6-luna', 'deepseek-flash']
        completed = {'gpt-6-luna': 4, 'deepseek-flash': 4}
        reserve = {e: projection.reservation_for(config, e) for e in engines}
        caps = {'gpt-6-luna': 100.0, 'deepseek-flash': 4 + 6 * 2.0 + reserve['deepseek-flash'] + 0.01}
        size, table = projection.second_look_size(config, None, engines, caps, {'gpt-6-luna': 4.0, 'deepseek-flash': 4.0},
                                                  completed, {})
        assert size == 10 and table['deepseek-flash'][10]['fits'] and not table['deepseek-flash'][12]['fits']
        caps['deepseek-flash'] = 1.0
        size, _ = projection.second_look_size(config, None, engines, caps, {'gpt-6-luna': 4.0, 'deepseek-flash': 4.0},
                                              completed, {})
        assert size == 8
    finally:
        projection.pair_charges, projection.anchor_set_charges = original
