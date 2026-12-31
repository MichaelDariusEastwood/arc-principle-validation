#!/usr/bin/env python3
"""Paper II, version 2.26: two checks made on the stored result files of March 2026, after the runs. Neither is registered.

  python3 arc_paper_ii_shared_setting_check.py RESULTS_FOLDER

1. The parallel arm's N = 1 and the sequential arm's minimal level are one configuration, run twice. The endpoint estimates are
   given as run, with the two counts exchanged, and with the two runs pooled.
2. The error model E = E0 R^-a is fitted to Gemini 3 Flash's five depth levels by binomial likelihood, which keeps the levels
   without errors that a logarithm drops. The interval is the 95 per cent profile interval. The answers at a level are treated as
   independent, so the interval is, if anything, too narrow.
It reads the files and calls no model.
"""
import json
import sys
from math import log
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, minimize_scalar


def load(folder, model):
    return json.loads((Path(folder) / ('arc_paper_ii_%s.json' % model)).read_text())


def slope(e1, e2, r1, r2):
    return log(e1 / e2) / log(r2 / r1) if e1 and e2 else None


def shared_setting(d, n):
    seq = [(round((1 - v['accuracy']) * n), v['avg_tokens']) for v in d['sequential'].values()]
    par = [(round((1 - v['accuracy']) * n), v['avg_total_tokens']) for v in d['parallel'].values()]
    last = lambda arm: [x for x in arm[1:] if x[0]][-1]  # the deepest level with an error
    (s0, rs), (p0, rp), s1, p1 = seq[0], par[0], last(seq), last(par)
    out = {}
    for name, a, b in (('as run', s0, p0), ('exchanged', p0, s0), ('pooled', (s0 + p0) / 2, (s0 + p0) / 2)):
        ra, rb = ((rs + rp) / 2,) * 2 if name == 'pooled' else (rs, rp)
        out[name] = tuple(round(x, 2) + 0.0 for x in (slope(a, s1[0], ra, s1[1]), slope(b, p1[0], rb, p1[1])))
    return {'wrong': (s0, p0), 'n': n, **out}


def likelihood_fit(wrong, tokens, n):
    k, x = np.array(wrong), np.log(np.array(tokens) / tokens[0])

    def best(a):
        def nll(l0):
            p = np.exp(l0 - a * x)
            return 1e9 if (p >= 1).any() else -(k * np.log(p) + (n - k) * np.log1p(-p)).sum()
        return minimize_scalar(nll, bounds=(-9, -0.01), method='bounded', options={'xatol': 1e-10}).fun
    fit = minimize_scalar(best, bounds=(-1, 6), method='bounded')
    edge = lambda a: best(a) - fit.fun - 1.920729
    return {'estimate': round(fit.x, 2), 'interval': (round(brentq(edge, -2, fit.x), 2), round(brentq(edge, fit.x, 9), 2)),
            'likelihood_ratio_against_zero': round(2 * (best(0.0) - fit.fun), 1)}


if __name__ == '__main__':
    if len(sys.argv) != 2 or sys.argv[1].startswith('-'):
        sys.exit(__doc__)
    folder = sys.argv[1]
    for model, n in (('gemini', 54), ('deepseek', 54), ('groq-qwen3', 90)):
        print(model, json.dumps(shared_setting(load(folder, model), n)))
    g = load(folder, 'gemini')['sequential'].values()
    wrong, tokens = [round((1 - v['accuracy']) * 54) for v in g], [v['avg_tokens'] for v in g]
    print('gemini, all five levels', json.dumps(likelihood_fit(wrong, tokens, 54)))
    print('gemini, the three fitted levels', json.dumps(likelihood_fit(wrong[:3], tokens[:3], 54)))
