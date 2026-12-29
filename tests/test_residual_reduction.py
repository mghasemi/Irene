"""Tests for the opt-in residual-certificate order reduction path."""

import sympy as sp

from Irene.grouprings import CommutativeSemigroup, SemigroupAlgebra
from Irene.matrix_sos import matrix_sos_margin
from Irene.program import OptimizationProblem
from Irene.relaxation_api import RelaxationEngine
from Irene.relaxations import RelaxationConfig
from Irene.residual_certificate import (
    matrix_representation,
    positive_definite_correction,
)
from Irene.residual_reduction import certify_with_residual


def _example_4_4_problem():
    """Irene problem for Huang (2026) Example 4.4."""
    S = CommutativeSemigroup(["x", "y"])
    SA = SemigroupAlgebra(S)
    x, y = SA["x"], SA["y"]
    f = (x * (x - 0.5) + (y - x) - (y - x) ** 2) ** 2 + (y - x) ** 2
    c = 1 - x ** 2 - y ** 2
    prog = OptimizationProblem(SA)
    prog.set_objective(f)
    prog.add_constraints([c])
    return prog


def test_matrix_sos_margin_example_4_4():
    x, y = sp.symbols("x y")
    f = (x * (x - sp.Rational(1, 2)) + (y - x) - (y - x) ** 2) ** 2 \
        + (y - x) ** 2
    data = matrix_representation(
        f, [(0, 0), (sp.Rational(1, 2), sp.Rational(1, 2))], [x, y]
    )
    pd = positive_definite_correction(
        data["A"], data["v"], theta=1, delta_rho=sp.Rational(1, 2),
        s=2, C_v=data["C_v"], tau_H=2,
    )
    H = pd["H"]
    con = 1 - x ** 2 - y ** 2

    # Matrix degree 2 certifies H - mu I in the matrix quadratic module.
    r2 = matrix_sos_margin(H, ineqs=[con], gens=[x, y], degree=2)
    assert r2.success
    assert r2.mu is not None and r2.mu > 0.1
    assert r2.residual is not None and r2.residual < 1e-6

    # Degree 1 cannot represent a quartic matrix polynomial.
    r1 = matrix_sos_margin(H, ineqs=[con], gens=[x, y], degree=1)
    assert not r1.success


def test_engine_default_flag_is_off():
    prog = _example_4_4_problem()
    engine = RelaxationEngine(prog, order=1, solver="CLARABEL", verbosity=0)
    res = engine.solve("sos", order=1)
    assert res.success
    assert abs(res.value) < 1e-4
    assert "residual_certificate" not in res.solver_info
    assert "residual_reduction_attempted" not in res.solver_info


def test_engine_optin_residual_reduction_reduces_matrix_degree():
    prog = _example_4_4_problem()
    cfg = RelaxationConfig(residual_reduction=True)
    engine = RelaxationEngine(
        prog, order=4, solver="CLARABEL", verbosity=0, config=cfg
    )
    res = engine.solve("sos", order=4)
    assert res.success
    assert abs(res.value) < 1e-7
    info = res.solver_info
    assert info["residual_certificate"] is True
    assert info["reduced_order"] is True
    assert info["requested_order"] == 4
    assert info["matrix_degree"] == 2
    assert info["matrix_degree"] < info["requested_order"]
    assert info["effective_order"] == 4
    assert info["effective_order"] <= info["requested_order"]
    cert = res.certificate
    assert cert["mu"] > 0
    assert cert["f_min_exact"] == 0
    assert len(cert["minimizers"]) == 2


def test_certify_with_residual_reduces_effective_order():
    prog = _example_4_4_problem()
    out = certify_with_residual(prog, requested_order=5, solver="CLARABEL")
    assert out.success
    assert out.value is not None and abs(out.value) < 1e-7
    assert out.matrix_degree == 2
    assert out.effective_order == 4
    assert out.effective_order < out.requested_order
    assert out.probe_order == 1
    assert out.certificate["matrix_sdp_residual"] < 1e-6


def test_engine_optin_falls_back_when_order_budget_too_small():
    prog = _example_4_4_problem()
    cfg = RelaxationConfig(residual_reduction=True)
    engine = RelaxationEngine(
        prog, order=3, solver="CLARABEL", verbosity=0, config=cfg
    )
    res = engine.solve("sos", order=3)
    assert res.success
    assert abs(res.value) < 1e-4
    info = res.solver_info
    assert info.get("residual_certificate") is not True
    assert info.get("residual_reduction_attempted") is True
    assert "matrix degree budget exhausted" in info.get("residual_reduction_message", "")


def _active_constraint_problem():
    """min 0.5*(x^2+y^2)+x s.t. x>=0, 1-x^2-y^2>=0; min 0 at (0,0)."""
    S = CommutativeSemigroup(["x", "y"])
    SA = SemigroupAlgebra(S)
    x, y = SA["x"], SA["y"]
    f = 0.5 * (x ** 2 + y ** 2) + x
    prog = OptimizationProblem(SA)
    prog.set_objective(f)
    prog.add_constraints([x, 1 - x ** 2 - y ** 2])
    return prog


def test_harder_active_constraint_boundary_minimum():
    """Harder instance: active inequality, nonzero multiplier, localization."""
    prog = _active_constraint_problem()
    out = certify_with_residual(prog, requested_order=7, solver="CLARABEL")
    assert out.success
    assert out.value is not None and abs(out.value) < 1e-7
    assert out.matrix_degree == 5
    assert out.effective_order == 6
    assert out.effective_order < out.requested_order
    assert out.probe_order == 1
    cert = out.certificate
    assert cert["minimizers"] == [(0, 0)]
    assert cert["multipliers"] == [[1, 0]]
    assert cert["q"] == [1 - sp.Symbol("x"), 0]
    assert cert["mu"] is not None and cert["mu"] > 0.4
    assert cert["localization_term_order"] == 6
    assert cert["rho"] == 1.5
    assert cert["matrix_sdp_residual"] < 1e-6
    assert cert["matrix_sdp_psd_dim"] == 102

    # Algebraic soundness of the certificate identity:
    # f - f_min = v^T H v + omega^2 * s1.
    xs, ys = sp.symbols("x y")
    f_sym = sp.Rational(1, 2) * (xs ** 2 + ys ** 2) + xs
    v_mat = sp.Matrix(cert["v"])
    assert sp.expand(
        (v_mat.T * cert["H"] * v_mat)[0]
        + cert["omega"] ** 2 * cert["s1"]
        - f_sym
    ) == 0


def test_harder_linear_on_ball_fails_fast_and_falls_back():
    """Boundary optimum with large localization degree -> fast budget cutoff."""
    S = CommutativeSemigroup(["x", "y"])
    SA = SemigroupAlgebra(S)
    x, y = SA["x"], SA["y"]
    prog = OptimizationProblem(SA)
    prog.set_objective(-3 * x - 4 * y)
    prog.add_constraints([1 - x ** 2 - y ** 2])
    out = certify_with_residual(prog, requested_order=4, solver="CLARABEL")
    assert not out.success
    assert "localization degree budget exceeded" in out.message

    cfg = RelaxationConfig(residual_reduction=True)
    engine = RelaxationEngine(
        prog, order=4, solver="CLARABEL", verbosity=0, config=cfg
    )
    res = engine.solve("sos", order=4)
    assert res.success
    assert abs(res.value + 5.0) < 1e-4
    assert res.solver_info.get("residual_certificate") is not True
    assert res.solver_info.get("residual_reduction_attempted") is True


def test_harder_coordinate_reordering_and_3d_example():
    """Sheared Example 4.4 (permuted projection) and a 3-variable extension."""
    # Sheared: F(x,y) = f44(y, x+y), minimizers (0,0) and (0,1/2);
    # first coordinates coincide, so the reducer must permute to (y,x).
    S = CommutativeSemigroup(["x", "y"])
    SA = SemigroupAlgebra(S)
    x, y = SA["x"], SA["y"]
    u = y
    v = x + y
    f = (u * (u - 0.5) + v - u - (v - u) ** 2) ** 2 + (v - u) ** 2
    prog = OptimizationProblem(SA)
    prog.set_objective(f)
    prog.add_constraints([1 - x ** 2 - y ** 2])
    out = certify_with_residual(prog, requested_order=4, solver="CLARABEL")
    assert out.success
    assert abs(out.value) < 1e-7
    assert out.minimizers == [(0, 0), (sp.Rational(1, 2), 0)]
    assert out.matrix_degree == 2
    assert out.effective_order == 4

    # 3-variable extension has matrix SOS dimension 3 with PSD dimension 42.
    S3 = CommutativeSemigroup(["x", "y", "z"])
    SA3 = SemigroupAlgebra(S3)
    x3, y3, z3 = SA3["x"], SA3["y"], SA3["z"]
    f3 = (x3 * (x3 - 0.5) + (y3 - x3) - (y3 - x3) ** 2 + z3 ** 2) ** 2 \
        + (y3 - x3) ** 2 + z3 ** 2
    prog3 = OptimizationProblem(SA3)
    prog3.set_objective(f3)
    prog3.add_constraints([1 - x3 ** 2 - y3 ** 2 - z3 ** 2])
    out3 = certify_with_residual(prog3, requested_order=5, solver="CLARABEL")
    assert out3.success
    assert abs(out3.value) < 1e-7
    assert out3.matrix_degree == 2
    assert out3.effective_order == 4
    assert out3.certificate["matrix_sdp_psd_dim"] == 42
