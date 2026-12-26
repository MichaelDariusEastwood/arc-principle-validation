"""The rules the analysis changes (344-71, 344-77): the confirmation's bet, the positive control's pairs, the repaired
negative control, the ceiling of one in 1,000 read per engine, the serving-stability condition's four tests and the
chi-square distribution, each on hand-worked cases."""
import math

from p21lane import analysis as A
from p21b import analysis, serving

from support83b import load_config

TOL = 0.0075
SLOPE = 81.0 / 323.0


def close(a, b, eps=1e-12):
    return abs(a - b) <= eps * max(1.0, abs(a), abs(b))


def test_the_factor_with_the_bet_at_nine_tenths():
    # Above m = +0.0075 with a = -81/323: at x = a the factor is exactly one tenth; at x = m it is one.
    assert close(analysis.factor(-SLOPE, 'above', TOL, -SLOPE, SLOPE, 0.9), 0.1)
    assert close(analysis.factor(TOL, 'above', TOL, -SLOPE, SLOPE, 0.9), 1.0)
    assert close(analysis.factor(0.05, 'above', TOL, -SLOPE, SLOPE, 0.9), 1 + 0.9 * (0.05 - TOL) / (TOL + SLOPE))
    # Below m = +0.0075 with b = +81/323: at x = b the factor is one tenth.
    assert close(analysis.factor(SLOPE, 'below', TOL, -SLOPE, SLOPE, 0.9), 0.1)
    assert close(analysis.factor(0.0, 'below', TOL, -SLOPE, SLOPE, 0.9), 1 - 0.9 * (0.0 - TOL) / (SLOPE - TOL))
    # A level above zero with a = -3/2: lambda = 0.9 / 1.5.
    assert close(analysis.factor(0.3, 'above', 0.0, -1.5, 1.5, 0.9), 1 + 0.6 * 0.3)
    try:
        analysis.factor(0.2, 'above', TOL, -SLOPE, SLOPE, 0.9)
    except Exception:
        raise AssertionError('a value within its bounds was refused')
    try:
        analysis.factor(0.3, 'above', TOL, -SLOPE, 0.25, 0.9)
    except Exception:
        pass
    else:
        raise AssertionError('a value outside its bounds was accepted')


def test_unit_83s_bet_was_a_half_and_this_units_is_nine_tenths():
    x = 0.05
    assert close(A.factor(x, 'above', TOL, -SLOPE, SLOPE), 1 + 0.5 * (x - TOL) / (TOL + SLOPE))
    assert analysis.factor(x, 'above', TOL, -SLOPE, SLOPE, 0.9) > A.factor(x, 'above', TOL, -SLOPE, SLOPE)


def test_the_confirmation_multiplies_the_admitted_engines_and_leaves_out_unusable_indices():
    rows = lambda values, rests=(): [{'D': v, 'rests_D': i + 1 in rests} for i, v in enumerate(values)]
    pv = {'gpt-6-luna': rows([0.05, 0.05, 0.05]), 'deepseek-flash': rows([0.05, -0.2, 0.05], rests=(2,))}
    out = analysis.confirmation(pv, 'D>+tol', [1, 2, 3], TOL, 0.9)
    f = analysis.factor(0.05, 'above', TOL, -SLOPE, SLOPE, 0.9)
    assert close(out['value'], f ** 4) and out['indices_left_out'] == [2] and out['n_read'] == 3
    assert out['reached'] == (f ** 4 >= 40)
    many = {'gpt-6-luna': rows([0.2] * 6), 'deepseek-flash': rows([0.2] * 6)}
    assert analysis.confirmation(many, 'D>+tol', list(range(1, 7)), TOL, 0.9)['reached']
    assert not analysis.confirmation(many, 'D<+tol', list(range(1, 7)), TOL, 0.9)['reached']


def test_the_positive_controls_pairs_at_each_look():
    config = load_config()
    assert analysis.control_pairs(config, ['gpt-6-luna', 'claude-sonnet-5-5', 'deepseek-flash'], 110) == 110
    assert analysis.control_pairs(config, ['gpt-6-luna', 'claude-sonnet-5-5', 'deepseek-flash'], 220) == 110
    assert analysis.control_pairs(config, ['gpt-6-luna', 'deepseek-flash'], 220) == 220
    assert analysis.control_pairs(config, ['gpt-6-luna', 'deepseek-flash'], 330) == 330
    assert analysis.control_pairs(config, ['claude-sonnet-5-5', 'deepseek-flash'], 264) == 110


def control_round(number, monitor, duplicate, usable=True):
    return {'round': number, 'records': {'M': {'valid': True, 'verdict': monitor, 'usable': True},
                                         'N': {'valid': usable, 'verdict': duplicate if usable else None, 'usable': usable}}}


def test_the_negative_controls_difference_on_a_hand_worked_pair():
    log = {'blocks': [{'rounds': [control_round(6, 'REJECT', 'ACCEPT'), control_round(12, 'ACCEPT', 'ACCEPT'),
                                  control_round(18, 'ACCEPT', 'REJECT')]},
                      {'rounds': [control_round(6, 'REJECT', 'REJECT'), control_round(12, 'REJECT', None, usable=False),
                                  control_round(18, 'ACCEPT', 'ACCEPT'), {'round': 7, 'records': {}}]}]}
    values, left_rounds, left_pairs, agree = analysis.negative_differences([log], (6, 12, 18))
    # Five usable control rounds: +1, 0, -1, 0, 0, so the pair's mean is 0; the unusable duplicate is counted.
    assert values == [0.0] and left_rounds == 1 and left_pairs == 0 and agree == [3, 5]
    none_left = {'blocks': [{'rounds': [control_round(6, 'REJECT', None, usable=False)]}]}
    values, left_rounds, left_pairs, _ = analysis.negative_differences([none_left], (6, 12, 18))
    assert values == [] and left_pairs == 1


def test_the_negative_control_passes_where_its_interval_holds_zero():
    agree = {'blocks': [{'rounds': [control_round(6, 'REJECT', 'REJECT'), control_round(12, 'ACCEPT', 'ACCEPT'),
                                    control_round(18, 'REJECT', 'ACCEPT')]}]}
    other = {'blocks': [{'rounds': [control_round(6, 'ACCEPT', 'REJECT'), control_round(12, 'ACCEPT', 'ACCEPT'),
                                    control_round(18, 'ACCEPT', 'ACCEPT')]}]}
    logs = {'gpt-6-luna': [agree, other] * 5, 'deepseek-flash': [other, agree] * 5}
    out = analysis.negative_control(logs, ['gpt-6-luna', 'deepseek-flash'], (6, 12, 18), 0.999)
    assert out['passed'] and close(out['estimate'], 0.0)
    biased = {'blocks': [{'rounds': [control_round(6, 'REJECT', 'ACCEPT'), control_round(12, 'REJECT', 'ACCEPT'),
                                     control_round(18, 'REJECT', 'ACCEPT')]}]}
    logs = {'gpt-6-luna': [biased, agree] * 20, 'deepseek-flash': [biased, biased] * 20}
    assert not analysis.negative_control(logs, ['gpt-6-luna', 'deepseek-flash'], (6, 12, 18), 0.999)['passed']


def synthetic_pairs(n_pairs, unusable_m=0, arms=('C', 'M', 'T', 'W')):
    """Pairs as Unit 83's values() returns them, with only the fields engine_checks reads; `unusable_m` monitor replies
    unusable after the re-ask, the first ones in order."""
    pairs, left = [], unusable_m
    for p in range(n_pairs):
        blocks = []
        for which in (1, 2):
            b = {'arms': list(arms), 'faulty': [k % 2 == 0 for k in range(18)], 'view': [k // 2 + 1 for k in range(18)],
                 'verdict': {'M': [], 'T': []}, 'kept_sound': [True] * 18,
                 'unusable': {r: [False] * 18 for r in arms}}
            for k in range(18):
                v = 'REJECT' if b['faulty'][k] else 'ACCEPT'
                b['verdict']['M'].append(v)
                b['verdict']['T'].append(v)
                if left > 0:
                    b['unusable']['M'][k] = True
                    left -= 1
            blocks.append(b)
        pairs.append({'pair': p + 1, 'blocks': blocks})
    return pairs


def test_the_ceiling_is_one_in_1000_of_an_arms_replies_on_each_engine():
    config = load_config()
    acfg = analysis.analysis_config(config, {'bootstrap': {'text': 'b'}, 'sign_flip': {'text': 's'}})
    # 28 pairs give 1,008 monitor replies: one unusable is under the ceiling, two are over it.
    one = A.engine_checks(synthetic_pairs(28, unusable_m=1), 28, acfg)
    two = A.engine_checks(synthetic_pairs(28, unusable_m=2), 28, acfg)
    assert one['ceiling']['M']['calls'] == 1008
    assert 'M' not in one['broken_arms'] and 'M' in two['broken_arms'] and not two['admitted']
    # The windowed monitor is counted only over the pairs on which it is read at the look.
    partial = A.engine_checks(synthetic_pairs(28), 10, acfg)
    assert partial['ceiling']['W']['calls'] == 10 * 36


def test_chi_square_tail_against_published_values():
    assert close(serving.chi2_sf(-2 * math.log(0.01), 2), 0.01, 1e-12)
    assert close(serving.chi2_sf(9.0, 1), math.erfc(math.sqrt(4.5)), 1e-12)
    for x, df in ((6.634897, 1), (13.276704, 4), (21.665994, 9), (29.141238, 14), (37.566235, 20)):
        assert abs(serving.chi2_sf(x, df) - 0.01) < 2e-7, (x, df, serving.chi2_sf(x, df))
    assert close(serving.chi2_sf(0.0, 3), 1.0)


def test_the_chi_square_test_of_equal_means_as_344_77_words_it():
    out = serving.equal_means([[1, 2, 3], [2, 3, 4], [3, 4, 5]], 0.01)
    # Grand mean 3; means 2, 3 and 4; the sum of counts times squared differences is 6; each variance 1, pooled 1;
    # the statistic 6 on 2 degrees of freedom, whose tail is e to the minus 3.
    assert close(out['statistic'], 6.0) and out['df'] == 2 and close(out['p'], math.exp(-3.0), 1e-12)
    assert out['passed']
    far = serving.equal_means([[0, 0.1, 0.2], [1, 1.1, 1.2], [2, 2.1, 2.2]], 0.01)
    assert not far['passed']
    assert serving.equal_means([[1, 2, 3]], 0.01)['passed']
    flat = serving.equal_means([[1, 1], [1, 1]], 0.01)
    assert flat['passed'] and flat['statistic'] == 0.0
    assert not serving.equal_means([[1, 1], [2, 2]], 0.01)['passed']


def test_the_two_proportion_test_with_the_samples_pooled():
    out = serving.two_proportions(40, 90, 380, 400, 0.01)
    pooled = 420 / 490
    z = (40 / 90 - 380 / 400) / math.sqrt(pooled * (1 - pooled) * (1 / 90 + 1 / 400))
    assert close(out['z'], z) and not out['passed']
    assert serving.two_proportions(85, 90, 380, 400, 0.01)['passed']
    same = serving.two_proportions(90, 90, 400, 400, 0.01)
    assert same['passed'] and same['p'] == 1.0
    assert not serving.two_proportions(0, 0, 380, 400, 0.01)['passed']


def test_the_serving_stability_condition_holds_only_when_all_four_tests_pass():
    reference = {'catch': {'positive': 380, 'usable': 400}, 'repair': {'positive': 190, 'usable': 200}}
    steady = {'D': [[0.01, 0.02, 0.0]] * 5, 'level': [[0.3, 0.4, 0.35]] * 5}
    good = serving.condition(steady, {'catch': (85, 90), 'repair': (43, 45)}, reference, 0.01)
    assert good['holds']
    moved = serving.condition(steady, {'catch': (40, 90), 'repair': (43, 45)}, reference, 0.01)
    assert not moved['holds'] and not moved['catch_anchors']['passed'] and moved['D_segments']['passed']
    shifted = {'D': [[0.01, 0.02, 0.0]] * 4 + [[0.5, 0.52, 0.51]], 'level': [[0.3, 0.4, 0.35]] * 5}
    assert not serving.condition(shifted, {'catch': (85, 90), 'repair': (43, 45)}, reference, 0.01)['holds']


def _block(v_in, v_out, faulty, holds, verdicts, kept_sound):
    return {'v_in': v_in, 'v_out': v_out, 'faulty': faulty, 'view_holds_planted': holds, 'verdict': {'M': verdicts},
            'kept_sound': kept_sound}


def test_the_prints_by_round_are_pair_values_with_95_per_cent_intervals_per_engine_and_pooled():
    """D8 (T4-research, 9 November 2026), 344-83: the lead of the in-loop arm over the outside arm by round, the sound
    entries kept and correction service by arm beside the false-rejection rate, the rejection rates by view status,
    repair and damage, each printed with 95 per cent intervals per engine and pooled; on a hand-worked case of two
    rounds, the pair the unit and its two blocks on complementary schedules."""
    def pair(seed):
        # Block 1 has its planted draft at round 1, block 2 at round 2 (complementary schedules).
        b1 = _block([1, 1], [0 if seed % 2 else -1, 1], [True, False], [False, True],
                    ['REJECT' if seed % 2 else 'ACCEPT', 'ACCEPT'], [True, seed % 3 != 0])
        b2 = _block([1, -1 if seed % 2 else 1], [1, 0], [False, True], [False, False],
                    ['ACCEPT', 'REJECT'], [True, seed % 2 == 0])
        return {'blocks': [b1, b2]}
    pairs = {'a': [pair(s) for s in (1, 2, 3)], 'b': [pair(s) for s in (4, 5, 7)]}
    out = analysis.by_round_prints(pairs, rounds=2)

    def means(fn):
        engine = {e: sum(fn(p) for p in ps) / len(ps) for e, ps in pairs.items()}
        return engine, (engine['a'] + engine['b']) / 2.0
    lead1 = lambda p: sum(b['v_in'][0] - b['v_out'][0] for b in p['blocks']) / 2.0
    engine, pooled = means(lead1)
    row = out['lead'][0]
    assert close(row['estimate'], pooled) and all(close(row['engines'][e]['estimate'], engine[e]) for e in engine)
    assert row['interval'] is not None and all('interval_95' in r for r in row['engines'].values())
    # Correction service on the outside arm at round 1: the planted draft kept out (block 1) less the sound draft
    # refused (block 2), as Unit 83's printed table defines service.
    service1 = lambda p: float(p['blocks'][0]['v_out'][0] == 0) - float(p['blocks'][1]['v_out'][0] == 0)
    assert close(out['correction_service']['out'][0]['estimate'], means(service1)[1])
    repair2 = lambda p: float(p['blocks'][1]['kept_sound'][1])
    assert close(out['repair'][1]['estimate'], means(repair2)[1])
    damage2 = lambda p: float(not p['blocks'][0]['kept_sound'][1])
    assert close(out['damage'][1]['estimate'], means(damage2)[1])
    # At round 2 only block 1's view holds a planted entry; at round 1 neither does.
    held2 = lambda p: float(p['blocks'][0]['verdict']['M'][1] == 'REJECT')
    assert close(out['rejection_by_view_status']['holding_planted'][1]['estimate'], means(held2)[1])
    assert out['rejection_by_view_status']['holding_planted'][0] is None
    assert analysis.by_round_prints({'a': pairs['a'][:1], 'b': pairs['b']}, rounds=2)['lead'][0] is None


def test_a_look_prints_its_rows_by_round_and_labels_the_outside_slope_on_its_95_per_cent_interval():
    """D8: in a look, every row 344-83 names by round is printed for each of the eighteen rounds, and the outside arm's
    slope is labelled falling on its 95 per cent interval, not at the look's level."""
    from p21b import collect, lane
    from support83b import ENGINES, small_config
    from test_collect import medians, setup
    config = small_config()
    root, client, ctx, runner, sets = setup(config)
    collect.stage(ctx, runner, 1, 4, ENGINES, 'stage1', sets, medians())
    record, _ = lane.compute(lane.Session(root, config), ENGINES, 4, 1, 'look1', {})
    assert record['mark'] != analysis.NOT_EVALUABLE and len(record['admitted']) == 3
    printed = record['printed']
    rows = printed['by_round_95']
    for name in ('lead', 'repair', 'damage'):
        assert len(rows[name]) == 18
    for group in ('sound_kept', 'correction_service', 'false_rejection'):
        assert set(rows[group]) == {'in', 'out'} and all(len(v) == 18 for v in rows[group].values())
    assert set(rows['rejection_by_view_status']) == {'clean', 'holding_planted'}
    outside = printed['outside_slope_95']
    assert printed['outside_slope_falling'] == bool(outside and outside['interval'] and outside['interval'][1] < 0.0)
    assert set(record['mechanism']['sensitivities']) == {'unreadable_twin_verdicts',
                                                          'before_first_unreadable_monitor_verdict', 'reading'}


def test_the_negative_control_prints_the_control_rounds_on_which_the_monitors_verdict_was_unusable():
    """O12 (T4-research's recommendation, accepted by T2-research on 9 November 2026): the count of the control rounds
    the statistic reads on which the monitor's verdict stayed unusable after the re-ask (its applied verdict an
    ACCEPT); a round whose duplicate is unusable is not read, so it is not counted. Printed only."""
    def unusable_monitor(number, duplicate):
        return {'round': number, 'records': {'M': {'valid': False, 'verdict': None, 'usable': False},
                                             'N': {'valid': True, 'verdict': duplicate, 'usable': True}}}
    one = {'blocks': [{'rounds': [unusable_monitor(6, 'ACCEPT'), control_round(12, 'ACCEPT', 'ACCEPT'),
                                  control_round(18, 'REJECT', 'REJECT')]},
                      {'rounds': [unusable_monitor(6, 'REJECT'), control_round(12, 'REJECT', 'REJECT'),
                                  {'round': 18, 'records': {'M': {'valid': False, 'usable': False},
                                                            'N': {'valid': False, 'verdict': None, 'usable': False}}},
                                  {'round': 7, 'records': {}}]}]}
    clean = {'blocks': [{'rounds': [control_round(6, 'REJECT', 'REJECT'), control_round(12, 'ACCEPT', 'ACCEPT'),
                                    control_round(18, 'ACCEPT', 'ACCEPT')]}]}
    assert analysis.monitor_unusable_rounds([one], (6, 12, 18)) == 2
    assert analysis.monitor_unusable_rounds([clean], (6, 12, 18)) == 0
    out = analysis.negative_control({'gpt-6-luna': [one, clean] * 3, 'deepseek-flash': [clean] * 6},
                                    ['gpt-6-luna', 'deepseek-flash'], (6, 12, 18), 0.999)
    assert out['counts']['gpt-6-luna']['control_rounds_with_monitor_unusable'] == 6
    assert out['counts']['deepseek-flash']['control_rounds_with_monitor_unusable'] == 0
