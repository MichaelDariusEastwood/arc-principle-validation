"""Independent finite-domain regression checks for the statements Paper X adds in version 1.19.

Beside test_theorems_independent.py (19 October 2026, 104 cases), whose bytes this file leaves unchanged: it reuses
that file's solver guard and depth-clock integrator and adds the cases for what version 1.19 states. No harness
imports. These are numerical regression tests on finite ranges, NOT proofs of limits, model validation or an AI
safety certificate; the paper's derivations carry the limits.

  - Corollary 1 read from the stock's own equation, for every margin (the first file's Corollary 1 case multiplies the
    fraction by C, so its second assertion cannot fail; this case integrates the magnitude itself);
  - the magnitude weighted by capability, C D, bounded if and only if beta_C >= k + 2 (Remark 1);
  - the round clock, C = I R^alpha, is this model with k = -1/alpha, and the two rungs of Law III, the ARC Ceiling,
    under each identification of its exponent chi with beta_C or with beta_C + 1 (Remark 1);
  - several uncoupled, non-negative risks under one capability: the weakest link (Remark 2), and, with level
    drift, what each risk needs: beta_C,j > max(k, 0) with positive gain drift, and with level drift alone only that
    A_j + r grow without bound (the remark's last sentence as version 1.19 corrects it, lens finding H5, decision E1188);
  - the magnitude under level drift, bounded if and only if beta_C >= 1 + max(k, 0) when both drifts are positive,
    and the level-drift case with a declining specific growth rate and a weakening corrector (Section 3.4, Appendix A.1);
  - rounds: a pass removes at most the whole stock (Section 9, Rounds and the reading point).

Run from the code folder: python -m pytest -q test_theorems_independent.py test_theorems_independent_v1_19.py
"""
from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose

from test_theorems_independent import _solve, integrate_fraction

G1 = 0.05


def _round_clock_stock(alpha, chi, a, R_end, d0=0.05, n=301):
    """The ORIGINAL stock equation on the round clock: C = R^alpha (I = 1), dD/dR = g1 dC/dR - a C^chi D."""
    u = np.linspace(0.0, np.log(R_end), n)

    def rhs(u, y):
        R = np.exp(u)
        C = R ** alpha
        return [R * (G1 * alpha * R ** (alpha - 1) - a * C ** chi * y[0])]

    D = _solve(rhs, u, [d0], method="Radau")[0]
    return np.exp(u) ** alpha, D


# The round clock is this paper's model with k = -1/alpha and b = alpha I^(1/alpha) (here I = 1, so b = alpha).
@pytest.mark.parametrize("alpha", [1.5, 2.0, 3.0])
@pytest.mark.parametrize("chi", [-0.9, -0.25, 0.25, 0.75])
def test_round_clock_is_this_model_with_k_minus_one_over_alpha(alpha, chi):
    a = 0.5
    C, D = _round_clock_stock(alpha, chi, a, R_end=1e3)
    tau, C2, d = integrate_fraction(G1, 0, 0, a, chi, alpha, -1.0 / alpha,
                                    C0=1.0, d0=0.05, tau_end=np.log(C[-1]), n=C.size)
    assert_allclose(C2, C, rtol=1e-12)
    assert_allclose(D / C, d, rtol=5e-7, atol=1e-13)


# Corollary 1 from the stock's own equation, for margins below, at and above k + 1, and at and below k (version 1.19:
# for beta_C <= k the fraction tends to a positive constant and D grows in proportion to C).
@pytest.mark.parametrize("margin", [-0.25, 0.0, 0.5, 1.0, 1.5])
def test_corollary1_magnitude_read_from_the_stock_equation(margin):
    alpha, a = 2.0, 0.5                                   # k = -1/2, b = alpha = 2
    b = alpha
    C, D = _round_clock_stock(alpha, -0.5 + margin, a, R_end=1e4)
    if margin > 0:
        lead = (G1 * b / a) * C[-1] ** (1 - margin)
        assert abs(D[-1] / lead - 1) < 0.02
    if margin == 1.0:
        assert abs(D[-1] - G1 * b / a) < 0.02 * G1 * b / a      # D -> g1 b/A0 at beta_C = k + 1
    elif 0 < margin < 1.0:
        assert D[-1] > 20 * D[150]                            # the magnitude grows while the fraction falls
        assert D[-1] / C[-1] < 0.1 * D[150] / C[150]
    elif margin > 1.0:
        assert D[-1] < D[150] / 20                            # the magnitude falls
    elif margin == 0.0:
        assert abs(D[-1] / C[-1] - G1 * b / (a + b)) < 1e-6   # d -> g1 b/(A0 + b): D grows as C
        assert D[-1] > 1e3 * D[0]
    else:
        assert D[-1] / C[-1] > 0.8 * G1                       # d -> g1 from below: D grows as C
        assert D[-1] > 1e3 * D[0]


# The fraction, the magnitude and the magnitude weighted by capability: exponents -(beta-k), 1+k-beta, 2+k-beta.
@pytest.mark.parametrize("k", [-0.5, 0.0, 0.5])
@pytest.mark.parametrize("margin", [0.5, 1.0, 1.5, 2.0, 2.5])
def test_fraction_magnitude_and_weighted_magnitude_exponents(k, margin):
    A0, b = 1.0, 1.0
    tau, C, d = integrate_fraction(G1, 0, 0, A0, k + margin, b, k, tau_end=9)
    lead = (G1 * b / A0) * C[-1] ** (-margin)
    assert abs(d[-1] / lead - 1) < 0.02                      # d ~ C^-(beta-k)
    D, CD = C * d, C * C * d
    assert abs(D[-1] / ((G1 * b / A0) * C[-1] ** (1 - margin)) - 1) < 0.02
    assert abs(CD[-1] / ((G1 * b / A0) * C[-1] ** (2 - margin)) - 1) < 0.02
    if margin == 1.0:
        assert abs(D[-1] - G1 * b / A0) < 0.02 * G1          # the magnitude settles: beta_C = k + 1
    if margin == 2.0:
        assert abs(CD[-1] - G1 * b / A0) < 0.02 * G1         # the weighted magnitude settles: beta_C = k + 2


# Law III's two rungs on the round clock, alpha < 1/(1 - chi) and alpha < 1/(2 - chi), against this paper's criteria.
@pytest.mark.parametrize("alpha", [0.7, 1.5, 2.0, 3.0])
@pytest.mark.parametrize("margin", [-0.4, 0.3, 0.8, 1.3, 1.8, 2.3])
def test_law3_rungs_under_both_identifications(alpha, margin):
    k = -1.0 / alpha                                         # the round clock
    beta_c = k + margin

    def below(n, chi):                                       # alpha < 1/(n - chi), with no ceiling for chi >= n
        return chi >= n or alpha < 1.0 / (n - chi)

    # (i) chi = beta_C: the exponent read at a fixed stock of faults
    assert below(1, beta_c) == (margin > 1)                  # relative rung <-> the absolute criterion, D -> 0
    assert below(2, beta_c) == (margin > 2)                  # absolute rung <-> C D -> 0
    # (ii) chi = beta_C + 1: the exponent read at a fixed misaligned share of a growing system
    assert below(1, beta_c + 1) == (margin > 0)              # relative rung <-> the relative criterion, d -> 0
    assert below(2, beta_c + 1) == (margin > 1)              # absolute rung <-> the absolute criterion, D -> 0


# Several uncoupled, non-negative risks under one capability (one k): the weakest link decides.
def _risks(betas, gains, k=0.5, d0=0.01, tau_end=24.0, n=401):
    betas, gains = np.asarray(betas, float), np.asarray(gains, float)
    tau = np.linspace(0, tau_end, n)
    y = _solve(lambda t, y: gains - (1 + np.exp((betas - k) * t)) * y,
               tau, np.full(betas.size, d0), method="Radau")
    return np.exp(tau), y


@pytest.mark.parametrize("betas,vanishes", [
    ([1.2, 0.8, 0.6], True), ([1.2, 0.8, 0.5], False), ([1.2, 0.8, 0.2], False), ([2.5, 2.0, 1.4], True),
])
def test_weakest_link_for_uncoupled_non_negative_risks(betas, vanishes):
    gains = [0.02, 0.03, 0.01]
    C, y = _risks(betas, gains)
    total = y.sum(axis=0)
    m = min(betas) - 0.5
    j = int(np.argmin(betas))
    if vanishes:
        s_j = np.asarray(betas) - 0.5
        refined = np.sum(np.asarray(gains) / (C[-1] ** s_j + 1 - s_j))   # each d_j ~ g_j/(q_j + 1 - s_j)
        assert abs(total[-1] / refined - 1) < 0.02
        assert y[j, -1] / total[-1] > 0.9                                # the slowest margin carries the total
        tail = C > C[-1] ** 0.7
        slope = np.polyfit(np.log(C[tail]), np.log(total[tail]), 1)[0]
        assert abs(slope + m) < 0.02                                     # and sets the rate, C^-(min margin)
    else:
        assert abs(total[-1] - gains[j] / (2.0 if m == 0 else 1.0)) < 2e-4


def test_weakest_link_minimum_runs_over_risks_with_positive_drift_only():
    C, y = _risks([1.2, 0.2], [0.02, 0.0])
    assert y[1, -1] < 1e-9 and y.sum(axis=0)[-1] < 1e-6      # beta_2 < k, yet no drift: it vanishes


def test_weakest_link_necessity_fails_for_signed_components():
    C, y = _risks([0.2, 0.2], [0.05, -0.05], d0=0.0)
    assert abs(y.sum(axis=0)[-1]) < 1e-10 and abs(y[0, -1]) > 0.04   # the sum vanishes, its parts do not


# The magnitude under level drift: with both drifts positive, bounded if and only if beta_C >= 1 + max(k, 0).
@pytest.mark.parametrize("k,beta", [(-0.5, 0.6), (-0.5, 1.0), (-0.5, 1.2), (0.5, 1.2), (0.5, 1.5), (0.5, 1.8), (0.0, 1.0)])
def test_absolute_magnitude_under_level_drift(k, beta):
    g2 = 0.03
    tau, C, d = integrate_fraction(G1, g2, 0, 1.0, beta, 1.0, k, d0=0.01, tau_end=24, n=401)
    D = C * d
    lead = G1 * C[-1] ** (1 + k - beta) + g2 * C[-1] ** (1 - beta)
    assert abs(D[-1] / lead - 1) < 0.02
    bounded = beta >= 1 + max(k, 0.0)
    assert (D[-1] < 2 * (G1 + g2)) == bounded


def test_level_drift_alone_with_k_above_one_is_bounded_without_strong_correction():
    tau, C, d = integrate_fraction(0, 0.03, 0, 1.0, 0.3, 1.0, 1.5, d0=0.01, tau_end=20, n=401)
    assert (C * d).max() < 0.01 + 0.03 / 0.5 + 1e-9          # D0 + g2 C0^(1-k)/(b(k-1))


def test_level_drift_with_declining_growth_rate_and_correction_is_unbounded():
    # Appendix A.1's example: beta_C = k = -1/2, gamma1 = 0, gamma2 = A0 = b = C0 = 1, so d' = e^(tau/2) - 2d and
    # d = 0.4 e^(tau/2) + (d0 - 0.4) e^(-2 tau): the fraction grows without bound with no compounding.
    tau, C, d = integrate_fraction(0, 1.0, 0, 1.0, -0.5, 1.0, -0.5, d0=0.05, tau_end=20, n=401)
    exact = 0.4 * np.exp(tau / 2) + (0.05 - 0.4) * np.exp(-2 * tau)
    assert_allclose(d, exact, rtol=1e-7, atol=1e-11)
    assert d[-1] > 1e3 * d[0]


# Several risks with level drift (Remark 2, its last sentence as version 1.19 corrects it): each fraction obeys
# the scalar equation d' = g1 + g2/r - (1 + q) d in the depth clock. A risk with positive gain drift vanishes only if
# beta_C,j > max(k, 0) (Section 3.4); a risk with level drift alone vanishes whenever A_j + r grows without bound, so
# for k > 0 it needs no condition on its exponent (forcing g2/r falls as C^-k while the decay rate stays at least one).
@pytest.mark.parametrize("g1,k,beta,vanishes", [
    (0.0, 0.5, -0.5, True),     # level drift alone: r grows while A falls, so A + r grows; beta < max(k, 0)
    (0.0, -0.5, 0.5, True),     # level drift alone: A grows
    (0.0, 0.0, 0.0, False),     # level drift alone: A + r stays A0 + b, so d -> g2/(A0 + b)
    (G1, 0.5, 0.3, False),      # gain drift too: beta < k, A + r grows, the gain part floors near g1
    (G1, -0.5, -0.2, False),    # gain drift too: beta > k but beta < 0, the level part grows
    (G1, 0.5, 0.8, True),       # gain drift too: beta > max(k, 0)
])
def test_level_drift_risk_needs_depend_on_its_gain_drift(g1, k, beta, vanishes):
    g2, A0, b = 0.03, 1.0, 1.0
    tau, C, d = integrate_fraction(g1, g2, 0, A0, beta, b, k, d0=0.01, tau_end=24, n=401)
    grows = (A0 * C[-1] ** beta + b * C[-1] ** k) > 100 * (A0 + b)   # A + r grows without bound on this range
    if g1 == 0:
        assert vanishes == grows                                       # level drift alone: only A + r decides
    else:
        assert vanishes == (beta > max(k, 0.0))                        # positive gain drift: beta_C > max(k, 0)
    if vanishes:
        assert d[-1] < 1e-2 * max(d.max(), g2)
        tail = C > C[-1] ** 0.7
        assert np.polyfit(np.log(C[tail]), np.log(d[tail]), 1)[0] < -0.2   # still falling as a power of C
    else:
        assert d[-1] > 0.9 * min(g2 / (A0 + b), G1)                      # it does not vanish


# Rounds: a pass removes at most the whole stock (Section 9, Rounds and the reading point).
@pytest.mark.parametrize("g,f", [(0.05, 0.2), (0.3, 0.9), (1.0, 1.0)])
def test_round_fixed_points_before_and_after_the_pass(g, f):
    d_after = d_before = 0.0
    for _ in range(4000):
        d_after = (1 - f) * (d_after + G1 * g) / (1 + g)
        d_before = ((1 - f) * d_before + G1 * g) / (1 + g)
    assert_allclose(d_after, (1 - f) * G1 * g / (g + f), atol=1e-14)
    assert_allclose(d_before, G1 * g / (g + f), atol=1e-14)


@pytest.mark.parametrize("mu,after_slope", [(0.0, 0.5), (0.5, 0.0), (1.5, -1.0)])
def test_round_counted_magnitude_with_capped_share(mu, after_slope):
    alpha = 2.0                                              # k = -1/2 on the round clock
    n = np.arange(1, 200001, dtype=float)
    C, dC = n ** alpha, (n + 1) ** alpha - n ** alpha
    miss = 0.1 * C ** (-mu)                                  # misses per pass, 1 - f
    D, before, after = 0.0, np.empty(n.size), np.empty(n.size)
    for i in range(n.size):
        before[i] = D + G1 * dC[i]
        D = miss[i] * before[i]
        after[i] = D
    Cn = (n + 1) ** alpha
    tail = slice(n.size // 10, None)
    fit = lambda y: np.polyfit(np.log(Cn[tail]), np.log(y[tail]), 1)[0]  # noqa: E731
    assert abs(fit(before) - 0.5) < 0.01                     # at least the round's arrivals: k + 1
    assert abs(fit(after) - after_slope) < 0.01              # bounded iff mu >= k + 1
    assert abs(fit(Cn * after) - (after_slope + 1)) < 0.01   # C D bounded iff mu >= k + 2


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
