"""What each mark lets the author print (344-77): Unit 83's sentences read for this unit, the words never printed, the
engines named as the look admitted them, the rule beside Unit 83 and the causes of NOT EVALUABLE."""
import inspect

from p21b import analysis, sentences


def test_no_template_prints_a_word_344_77_forbids():
    source = inspect.getsource(sentences)
    body = source.split('FORBIDDEN = ', 1)[1].split('\n', 1)[1]
    texts = [sentences.TAIL, sentences.CORRECTOR_DRIVEN] + list(sentences.BESIDE.values()) + list(sentences.INCONCLUSIVE_WORDS.values())
    for word in sentences.FORBIDDEN:
        for text in texts:
            assert word not in text.lower(), (word, text[:60])
    for word in ('replicated', 'validated', 'proven', 'law of nature', 'flagship'):
        assert word not in body.lower(), word


def test_the_engines_are_named_as_the_look_admitted_them():
    assert sentences.engine_words(['gpt-6-luna', 'claude-sonnet-5-5', 'deepseek-flash']) == (
        'three fixed-weight engines of three providers (GPT-6 Luna, Claude Sonnet 5.5 and DeepSeek V4.1 Flash), pooled '
        'with equal weight')
    assert sentences.engine_words(['deepseek-flash', 'gpt-6-luna']) == (
        'two fixed-weight engines of two providers (GPT-6 Luna and DeepSeek V4.1 Flash), pooled with equal weight')
    assert 'three engines the author chose' in sentences.TAIL


def test_each_outcome_is_followed_by_its_sentence_beside_unit_83():
    record = {'mark': analysis.INCONCLUSIVE, 'reason': 'margin', 'level': 0.955, 'admitted': ['gpt-6-luna', 'deepseek-flash'],
              'mechanism': {'verdict': 'inconclusive'}}
    out = sentences.sentences(record, {})
    assert out[1] == sentences.BESIDE['undecided'] and out[2] == sentences.DOMAIN
    assert 'Unit 83b (study identifier 41-D-COUNTED-v0.2)' in out[0]
    gone = {'mark': analysis.NOT_EVALUABLE, 'reason': 'not_admitted', 'excluded': {'deepseek-flash': 'transport',
                                                                                 'claude-sonnet-5-5': 'refusals'}}
    words = sentences.sentences(gone, {})[0]
    assert 'at its refusal screen' in words and 'fewer than two engines were admitted' in words


def test_a_ceiling_cause_names_one_in_1000_and_leaves_the_engine_out():
    record = {'mark': analysis.NOT_EVALUABLE, 'reason': 'fewer_than_two',
              'excluded': {'claude-sonnet-5-5': {'cause': 'checks'}, 'deepseek-flash': {'cause': 'serving_stability'}},
              'checks': {'claude-sonnet-5-5': {'broken_arms': ['M'], 'failures': [],
                                               'ceiling': {'M': {'unusable': 3, 'calls': 2000}}}}}
    words = sentences.not_evaluable_cause(record)
    assert 'one in 1,000' in words and 'leaves that engine out' in words


def test_the_refuted_sentence_beside_unit_83_carries_its_bullet_whole():
    """D11 (T4-research, 9 November 2026): 344-77's REFUTED bullet, carried whole without its line numbers, as every
    other bullet is."""
    words = sentences.BESIDE[analysis.REFUTED]
    for part in ("P21 is refuted on the counted route, and Law V with it, with family-dependent beside it wherever that "
                 "label applies.",
                 "The two marks do not contradict each other: each is the equal-weight mean over its own engines",
                 "The refutation governs, on this unit's reading of the registration: a refuted P21 refutes Law V, no "
                 "rule there lets an earlier support outweigh a later refutation by its deciding instrument, and \"a rung "
                 "once lost is lost until it is re-earned\".",
                 "This unit meets the refuter's condition, \"in a design whose own sensitivity shows an interaction of "
                 "that size would have been detected\", by its precision at the tolerance, shown by the look's gate where "
                 "its form needs one, and by a passed positive control, which shows that its apparatus carries a "
                 "widening into the mark.",
                 "Unit 83's result stays printed as its own run's result, dated, its mark untouched by this unit's "
                 "repair of the negative control, which bore on Unit 83's mechanism axis alone; the refutation is "
                 "printed beside it, dated and labelled as later."):
        assert part in words, part[:50]
    assert '(line' not in words


def test_the_report_says_which_case_the_run_met_across_the_two_looks():
    """D9 (a), 344-71: where an engine pooled at the first look is left out at the second, each look's product keeps its
    own bound, and the report says which case the run met."""
    three = ['gpt-6-luna', 'claude-sonnet-5-5', 'deepseek-flash']
    looks = {'look1': {'look': 1, 'admitted': three}, 'look2_n220': {'look': 2, 'admitted': three}}
    same = sentences.looks_case_sentence(looks, 'look2_n220')
    assert same.startswith('Which case the run met: both looks pooled the same engines (GPT-6 Luna, Claude Sonnet 5.5 '
                           'and DeepSeek V4.1 Flash)') and '0.025 in each direction' in same
    looks['look2_n286'] = {'look': 2, 'admitted': ['gpt-6-luna', 'deepseek-flash']}
    left = sentences.looks_case_sentence(looks, 'look2_n286')
    assert left.startswith('Which case the run met: Claude Sonnet 5.5, pooled at the first look, was left out at the '
                           'second') and 'at most 0.05 in each direction' in left
    assert sentences.looks_case_sentence(looks, 'look1') is None
    assert sentences.looks_case_sentence({'look1_record': {'look': 1, 'admitted': three}, 'look2_n220': looks['look2_n220']},
                                         'look2_n220') == same


def test_a_second_look_below_264_with_sonnet_as_one_of_two_says_so_beside_its_mark():
    """D9 (b), 344-53: with Claude Sonnet 5.5 one of the two engines carrying the second look, below 264 pairs the
    second look decides less often, and a run that meets that case says so beside its mark."""
    record = {'look': 2, 'n_pairs': 242, 'mark': analysis.INCONCLUSIVE, 'reason': 'margin', 'level': 0.955,
              'admitted': ['claude-sonnet-5-5', 'gpt-6-luna'], 'mechanism': {'verdict': 'inconclusive'}}
    out = sentences.sentences(record, {})
    below = [p for p in out if p.startswith('The second look was carried by two engines')]
    assert len(below) == 1 and 'Claude Sonnet 5.5 and GPT-6 Luna, at 242 pairs, below the 264 pairs' in below[0]
    assert out.index(below[0]) < out.index(sentences.DOMAIN)
    for other in (dict(record, n_pairs=264), dict(record, admitted=['gpt-6-luna', 'deepseek-flash']),
                  dict(record, look=1), dict(record, admitted=['claude-sonnet-5-5', 'gpt-6-luna', 'deepseek-flash'])):
        assert sentences.below_floor_sentence(other) is None
    for text in (sentences.below_floor_sentence(record), sentences.looks_case_sentence(
            {'look1': {'look': 1, 'admitted': ['gpt-6-luna']}, 'x': {'look': 2, 'admitted': ['gpt-6-luna']}}, 'x')):
        for word in sentences.FORBIDDEN:
            assert word not in text.lower()
