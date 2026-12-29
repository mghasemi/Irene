"""Tests for Irene.residual_certificate.

Validates the constructive residual-polynomial / positive-definite matrix
machinery of Huang (arXiv:2612.20930) against its two worked examples
(Example 3.4 and Example 4.4) and the elementary bounds of Appendices A-B.
"""

import math

import sympy as sp

from Irene.residual_certificate import (
    coeff_norm1,
    corollary_1_2_bound,
    derivative_bounds,
    global_residual,
    hermite_interpolation,
    local_residual,
    matrix_representation,
    minimizer_count_bound,
    minimizer_separation_bound,
    minimizer_separation_constant,
    optimality_parameters,
    positive_definite_correction,
    tau_from_parameters,
    theorem_1_1_bound,
)


def test_lemma_a1_derivative_bounds():
    x, y = sp.symbols("x y")
    p = x ** 2 * y - 3 * x + 1
    b = derivative_bounds(p, [x, y])
    assert b["degree"] == 3
    assert b["norm1"] == 5
    assert b["grad_bound"] == 15
    assert b["hessian_bound"] == 30
    assert b["hessian_lipschitz"] == 30


def test_appendix_b_minimizer_bounds():
    # Example 3.4: n=1, d=2, |I|=2, |E|=0 -> s <= 2^2 * 2^2 = 16.
    assert minimizer_count_bound(1, 2, 2) == 16
    # Example 4.4: n=2, d=4, |I|=1 -> s <= 2 * 4^4 = 512.
    assert minimizer_count_bound(2, 4, 1) == 512

    # K2 for Example 3.4 (n=1, d=2, |E|=0, |I|=2).
    K1 = 12
    assert minimizer_separation_constant(1, 2, 0, 2) == 12 * 2 * 5 * 4 * (
        1 + 2 * 2 * (1 + K1 ** 2) ** 2
    )
    sep = minimizer_separation_bound(1, 2, 0, 2, C=2, alpha=1, beta=1, theta=1)
    K2 = minimizer_separation_constant(1, 2, 0, 2)
    assert sp.simplify(sep - sp.Rational(1, 1) / (sp.Integer(2) ** 12 * K2)) == 0


def test_hermite_interpolation_identities():
    t = sp.Symbol("t")
    nodes = [sp.Integer(0), sp.Rational(1, 2), sp.Integer(1)]
    Ls, Es = hermite_interpolation(nodes, t)
    for i, a_i in enumerate(nodes):
        for k, a_k in enumerate(nodes):
            delta = 1 if i == k else 0
            assert sp.simplify(Ls[i].subs(t, a_k) - delta) == 0
            assert sp.simplify(Es[i].subs(t, a_k) - delta) == 0
            assert sp.simplify(sp.diff(Es[i], t).subs(t, a_k)) == 0


def test_example_3_4_optimality_parameters():
    x = sp.Symbol("x")
    f = x + x ** 2
    pars = optimality_parameters(
        f, [x, 1 - x], [], [0], [1, 0], [x]
    )
    assert pars["alpha"] == 1
    assert pars["beta"] == 1
    assert pars["theta"] == 1
    assert pars["M"] == 2
    assert pars["tau"] == sp.Rational(11, 4)
    assert pars["tau"] == tau_from_parameters(2, 1, 1, 1)
    assert pars["LICQ"] and pars["SC"] and pars["SOSC"]
    assert pars["active_ineq"] == [0]


def test_example_3_4_residual_and_localization():
    x = sp.Symbol("x")
    f = x + x ** 2
    tau = sp.Rational(11, 4)

    r0 = local_residual(f, 0, [x, 1 - x], [], [1, 0], tau, [x])
    res = global_residual(
        f, 0, [x, 1 - x], [], [[0]], [[1, 0]], tau,
        sp.Rational(1, 2), sp.Rational(3, 4), [x],
    )

    # q_1 = 1 - (11/4) x, q_2 = 0
    assert sp.simplify(res["q"][0] - (1 - tau * x)) == 0
    assert sp.simplify(res["q"][1]) == 0

    # s1 = x (1 - 11x/4)^2, r1 = 13/2 x^2 - 121/16 x^3
    assert sp.simplify(res["s1"] - x * (1 - tau * x) ** 2) == 0
    assert sp.simplify(
        res["r1"] - (sp.Rational(13, 2) * x ** 2 - sp.Rational(121, 16) * x ** 3)
    ) == 0
    assert sp.simplify(r0 - res["r1"]) == 0

    assert res["D1"] == 3
    assert res["norm_s1"] == sp.Rational(225, 16)
    assert res["N"] == 29
    assert sp.simplify(res["omega"] - (1 - x ** 2 / 4) ** 29) == 0

    r = res["r"]
    assert r.subs(x, 0) == 0
    assert sp.diff(r, x).subs(x, 0) == 0
    assert sp.diff(r, x, 2).subs(x, 0) == 13

    # Global growth bound of the example: r >= (3/32) x^2 on [0, 1].
    h = sp.cancel((sp.expand(r - sp.Rational(3, 32) * x ** 2)) / x ** 2)
    assert h.subs(x, 0) == sp.Rational(205, 32)
    assert sp.Poly(h, x, domain="QQ").count_roots(0, 1) == 0
    assert h.subs(x, 1) > 0


def test_example_4_4_matrix_representation():
    x1, x2 = sp.symbols("x1 x2")
    f = (x1 * (x1 - sp.Rational(1, 2)) + (x2 - x1) - (x2 - x1) ** 2) ** 2 \
        + (x2 - x1) ** 2
    minimizers = [(0, 0), (sp.Rational(1, 2), sp.Rational(1, 2))]

    data = matrix_representation(f, minimizers, [x1, x2])
    v = data["v"]
    A = data["A"]

    assert sp.simplify(v[0] - x1 * (x1 - sp.Rational(1, 2))) == 0
    assert sp.simplify(v[1] - (x2 - x1)) == 0

    expected_A22 = 2 - 2 * x1 * (x1 - sp.Rational(1, 2)) \
        - 2 * (x2 - x1) + (x2 - x1) ** 2
    assert A[0, 0] == 1
    assert A[0, 1] == 1 and A[1, 0] == 1
    assert sp.simplify(A[1, 1] - expected_A22) == 0

    # Identity r = v^T A v and the sample evaluations of the paper.
    v_mat = sp.Matrix(v)
    assert sp.simplify((v_mat.T * A * v_mat)[0] - f) == 0
    assert A.subs({x1: 0, x2: 0}) == sp.Matrix([[1, 1], [1, 2]])
    assert A.subs({x1: sp.Rational(1, 2), x2: sp.Rational(1, 2)}) == \
        sp.Matrix([[1, 1], [1, 2]])
    assert A.subs({x1: -1, x2: 0}) == sp.Matrix([[1, 1], [1, -2]])
    assert A.subs({x1: -1, x2: 0}).det() < 0  # indefinite at feasible (-1, 0)

    assert data["C_v"] == 8
    assert data["v_norm1"] == sp.Rational(7, 2)
    assert data["A_norm1"] == 14
    assert data["deg_A"] == 2


def test_example_4_4_positive_definite_correction():
    x1, x2 = sp.symbols("x1 x2")
    f = (x1 * (x1 - sp.Rational(1, 2)) + (x2 - x1) - (x2 - x1) ** 2) ** 2 \
        + (x2 - x1) ** 2
    minimizers = [(0, 0), (sp.Rational(1, 2), sp.Rational(1, 2))]
    data = matrix_representation(f, minimizers, [x1, x2])
    v = sp.Matrix(data["v"])

    # Paper's explicit choice tau_H = 2.
    pd = positive_definite_correction(
        data["A"], data["v"], theta=1, delta_rho=sp.Rational(1, 2),
        s=2, C_v=data["C_v"], tau_H=2,
    )
    H = pd["H"]
    a = x1 * (x1 - sp.Rational(1, 2))
    b = x2 - x1
    paper_det = 2 * (a + b - b ** 2 - sp.Rational(1, 2)) ** 2 + sp.Rational(1, 2) + b ** 2
    assert sp.simplify(sp.expand(H.det() - paper_det)) == 0
    assert sp.simplify(H[0, 0] - (1 + 2 * (x2 - x1) ** 2)) == 0
    assert sp.simplify((v.T * H * v)[0] - f) == 0

    # Explicit tau_H and mu from eq. (4.12).
    pd_auto = positive_definite_correction(
        data["A"], data["v"], theta=1, delta_rho=sp.Rational(1, 2),
        s=2, C_v=data["C_v"],
    )
    # mu = min{theta, delta}/(16 s^2 |v|_1^2) = (1/2)/(16*4*(49/4)) = 1/1568
    assert pd_auto["mu"] == sp.Rational(1, 1568)
    assert sp.simplify((v.T * pd_auto["H"] * v)[0] - f) == 0
    assert pd_auto["deg_H"] == 4

    # H is positive definite at sampled points of the unit ball.
    import numpy as np

    Hn = sp.lambdify((x1, x2), pd_auto["H"], "numpy")
    rng = np.random.default_rng(0)
    for _ in range(200):
        p = rng.normal(size=2)
        p = p / np.linalg.norm(p) * (rng.uniform() ** 0.5)
        assert np.linalg.eigvalsh(Hn(p[0], p[1])).min() > 0


def test_explicit_order_bounds_are_astronomical():
    # Example 3.4 with the most optimistic Lojasiewicz data E = kappa = 1:
    # the bound is still a power-tower-scale number.
    thm = theorem_1_1_bound(
        n=1, n_eq=0, n_ineq=2, d=2, C=2,
        alpha=1, beta=1, theta=1, s=1, eta=1,
        E=1, kappa=1, delta_rho=sp.Rational(3, 4),
    )
    assert math.isfinite(thm["log10_log10_bound"])
    assert thm["log10_log10_bound"] > 10  # bound exceeds 10^(10^10)

    cor = corollary_1_2_bound(
        n=1, n_eq=0, n_ineq=2, d=2, C=2,
        alpha=1, beta=1, theta=1, E=1, kappa=1,
        delta_rho_star=sp.Rational(3, 4),
    )
    assert cor["s_max"] == 16
    assert math.isfinite(cor["log10_log10_bound"])
    assert cor["log10_log10_bound"] > 100  # bound exceeds 10^(10^100)
