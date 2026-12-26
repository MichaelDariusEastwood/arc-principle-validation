"""The operating characteristic at the realised values (design 7.9; text 344-83): before any label is read, the frozen
code re-runs the registered rule's simulation at the realised catch rates and replicate log ratios, and prints it. It is
prediction-side: an operating characteristic in assumed worlds, never a result.

The model is the design simulation's (design 8.1, parametrisation P1), carried to the realised values. Fault f, reviewer
k, one call: X_k = sqrt(r_k) W_k(f) + sqrt(1 - r_k) e, with e a fresh standard normal for every call and W(f) standard
normal with correlation matrix C over the six reviewers; a call misses when X_k exceeds the threshold that gives the
reviewer's realised miss rate. r_k is solved so that the reviewer's two calls on one fault have its realised replicate
log ratio at its realised miss rate (the design used one r at a catch rate of one half), and each pair's call-level
correlation is solved so that its registered quantity takes the world's stated value exactly at the realised miss rates.
Missing decisions fall at random at each reviewer's realised missing share. The worlds are the design's anchors (design
8.2): support (every pair within and across the engines at 0.05), severity (one pair at 0.30, the rest at 0.05), the edge
(one pair at exactly 0.20) and the edge for a wrong refutation (all six primary pairs at 0.20, the pairs across at 0.05).
Each world runs OC_RUNS simulated studies (part A's fix), drawn from the twister of the label `sham|oc|<world>`.

The bivariate normal probability is the design simulation's: Gauss-Legendre quadrature (64 nodes) of the integral of
the density along the correlation, with the nodes computed here by Newton's method; the normal quantile is the standard
library's. The rule applied to each simulated study is this package's own (stats.py and verdict.py), so the
characteristic printed is that of the code that reads the run.
"""
import math
from statistics import NormalDist

from . import config, stats, verdict

_NORMAL = NormalDist()
_NODES = 64


def _legendre(n):
    nodes, weights = [], []
    for i in range(1, n + 1):
        x = math.cos(math.pi * (i - 0.25) / (n + 0.5))
        for _ in range(100):
            p0, p1 = 1.0, x
            for j in range(2, n + 1):
                p0, p1 = p1, ((2 * j - 1) * x * p1 - (j - 1) * p0) / j
            dp = n * (x * p1 - p0) / (x * x - 1.0)
            step = p1 / dp
            x -= step
            if abs(step) < 1e-15:
                break
        p0, p1 = 1.0, x
        for j in range(2, n + 1):
            p0, p1 = p1, ((2 * j - 1) * x * p1 - (j - 1) * p0) / j
        dp = n * (x * p1 - p0) / (x * x - 1.0)
        nodes.append(x)
        weights.append(2.0 / ((1.0 - x * x) * dp * dp))
    return nodes, weights


GL_X, GL_W = _legendre(_NODES)


def ndtr(x):
    return _NORMAL.cdf(x)


def ndtri(p):
    return _NORMAL.inv_cdf(p)


def phi2(h, k, rho):
    """P(X < h, Y < k) for a standard bivariate normal with correlation rho, |rho| < 1."""
    total = 0.0
    for x, w in zip(GL_X, GL_W):
        r = 0.5 * rho * (x + 1.0)
        total += 0.5 * rho * w * math.exp(-(h * h - 2.0 * r * h * k + k * k) / (2.0 * (1.0 - r * r))) / math.sqrt(1.0 - r * r)
    return ndtr(h) * ndtr(k) + total / (2.0 * math.pi)


def delta_of(mi, mj, rho):
    """The registered quantity of two calls missing at rates mi and mj with call-level correlation rho."""
    joint = phi2(ndtri(mi), ndtri(mj), rho)
    return math.log(joint / (mi * mj)) if joint > 0 else -math.inf


def solve_rho(mi, mj, d, lo, hi, iters=60):
    """The call-level correlation in [lo, hi] at which the registered quantity is d; None where d is out of reach."""
    dlo, dhi = delta_of(mi, mj, lo), delta_of(mi, mj, hi)
    if d < dlo - 1e-9 or d > dhi + 1e-9:
        return None
    a, b = lo, hi
    for _ in range(iters):
        mid = 0.5 * (a + b)
        if delta_of(mi, mj, mid) < d:
            a = mid
        else:
            b = mid
    return 0.5 * (a + b)


def cholesky(c):
    n = len(c)
    low = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = c[i][j] - sum(low[i][k] * low[j][k] for k in range(j))
            if i == j:
                if s <= 1e-9:
                    return None
                low[i][j] = math.sqrt(s)
            else:
                low[i][j] = s / low[j][j]
    return low


WORLDS = (
    ('support', 0.05, {}),
    ('severity', 0.05, {('H-R1', 'H-R2'): 0.30}),
    ('edge', 0.05, {('H-R1', 'H-R2'): 0.20}),
    ('edge6', 0.05, {p: 0.20 for p in config.PRIMARY_PAIRS}),
)


def build(miss_rates, replicate_ratios, default, special):
    """(r per reviewer, the Cholesky factor of C), or (None, why) where the world cannot exist at the realised values."""
    reviewers = config.CORRECTORS
    r = {}
    for k in reviewers:
        m, rep = miss_rates[k], replicate_ratios.get(k)
        if m is None or not 0 < m < 1 or rep is None:
            return None, 'reviewer %s has no realised miss rate or replicate log ratio' % k
        z = solve_rho(m, m, rep, 1e-6, 0.999)
        if z is None:
            return None, 'reviewer %s: its replicate log ratio %.3f cannot be reached at its miss rate' % (k, rep)
        r[k] = z
    index = {k: n for n, k in enumerate(reviewers)}
    c = [[1.0 if i == j else 0.0 for j in range(len(reviewers))] for i in range(len(reviewers))]
    for pair in config.PRIMARY_PAIRS + config.CROSS_PAIRS:
        i, j = pair
        bound = 0.999 * math.sqrt(r[i] * r[j])
        rho = solve_rho(miss_rates[i], miss_rates[j], special.get(pair, default), -bound, bound)
        if rho is None:
            return None, 'the pair %s and %s cannot hold its stated log ratio at the realised miss rates' % pair
        c[index[i]][index[j]] = c[index[j]][index[i]] = rho / math.sqrt(r[i] * r[j])
    low = cholesky(c)
    if low is None:
        return None, 'the stated log ratios give no valid correlation matrix at the realised values'
    return (r, low), None


def _calls(rng, low, r, tau, missing, n, fault_draws=None):
    """One call of every reviewer on n faults: (misses by reviewer, the faults' latent vectors)."""
    reviewers = config.CORRECTORS
    gauss, rand = rng.gauss, rng.random
    sr = [math.sqrt(r[k]) for k in reviewers]
    sn = [math.sqrt(1.0 - r[k]) for k in reviewers]
    th = [tau[k] for k in reviewers]
    mp = [missing[k] for k in reviewers]
    misses = [dict() for _ in reviewers]
    latent = fault_draws if fault_draws is not None else []
    for f in range(n):
        if fault_draws is None:
            z = [gauss(0.0, 1.0) for _ in reviewers]
            w = [sum(low[i][k] * z[k] for k in range(i + 1)) for i in range(len(reviewers))]
            latent.append(w)
        else:
            w = fault_draws[f]
        for i in range(len(reviewers)):
            misses[i][f] = None if rand() < mp[i] else (sr[i] * w[i] + sn[i] * gauss(0.0, 1.0) > th[i])
    return {k: misses[i] for i, k in enumerate(reviewers)}, latent


def one_study(rng, built, miss_rates, missing, discrimination_valid, n_f, n_g, n_rep):
    r, low = built
    tau = {k: ndtri(1.0 - miss_rates[k]) for k in config.CORRECTORS}
    f_items = list(range(n_f))
    mf, latent = _calls(rng, low, r, tau, missing, n_f)
    second, _ = _calls(rng, low, r, tau, missing, n_rep, fault_draws=latent[:n_rep])
    rep_items = list(range(n_rep))
    pairs_f = {p: stats.pair_reading(mf[p[0]], mf[p[1]], f_items) for p in config.PRIMARY_PAIRS}
    rep = {k: stats.replicate_reading(mf[k], second[k], rep_items) for k in config.CORRECTORS}
    miss_share_f = {k: sum(v is None for v in mf[k].values()) / n_f for k in config.CORRECTORS}
    valid_f = {k: discrimination_valid[k] and miss_share_f[k] <= config.MISSING_CEILING for k in config.CORRECTORS}
    panels = {p: {'admitted': True, 'complete': True,
                  'valid_F': all(valid_f[k] for k in config.CORRECTORS if k.startswith(p + '-'))}
              for p in config.PANELS}
    flagged = [p for p in config.PRIMARY_PAIRS if pairs_f[p]['label'] == config.CORRELATED]
    pairs_g, valid_g = {}, {}
    if flagged:
        mg, _ = _calls(rng, low, r, tau, missing, n_g)
        g_items = list(range(n_g))
        for p in flagged:
            pairs_g[p] = stats.pair_reading(mg[p[0]], mg[p[1]], g_items)
        for k in config.CORRECTORS:
            valid_g[k] = valid_f[k] and sum(v is None for v in mg[k].values()) / n_g <= config.MISSING_CEILING
    state = {
        'pipeline_gate_held': True, 'calibrator_admitted': True, 'calibration_complete': True, 'panels': panels,
        'pairs_F': pairs_f, 'pairs_G': pairs_g, 'reviewers_valid_G': valid_g,
        'attainability': {p: stats.attainability(rep[p[0]], rep[p[1]]) for p in config.PRIMARY_PAIRS},
        'sensitivity': {p: stats.sensitivity(pairs_f[p]['a'], pairs_f[p]['b'], pairs_f[p]['N'])
                        for p in config.PRIMARY_PAIRS},
    }
    return verdict.mark(state)['mark']


def realised(miss_rates, replicate_ratios, missing, discrimination_valid, rng_for, *, runs=config.OC_RUNS,
             n_f=config.F_PLANTED, n_g=config.G_PLANTED, n_rep=config.REPLICATE):
    """The share of each mark in each anchor world at the realised values. `rng_for(world)` gives the world's
    twister. Prediction-side."""
    out = {'status': 'prediction-side: an operating characteristic in assumed worlds, never a result',
           'runs_per_world': runs, 'worlds': {}}
    for name, default, special in WORLDS:
        built, why = build(miss_rates, replicate_ratios, default, special)
        if built is None:
            out['worlds'][name] = {'feasible': False, 'why': why}
            continue
        rng = rng_for(name)
        counts = {m: 0 for m in (config.SUPPORTED, config.REFUTED, config.INCONCLUSIVE, config.NOT_EVALUABLE)}
        for _ in range(runs):
            counts[one_study(rng, built, miss_rates, missing, discrimination_valid, n_f, n_g, n_rep)] += 1
        out['worlds'][name] = {'feasible': True, 'shares': {m: c / runs for m, c in counts.items()}}
    return out
