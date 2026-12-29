"""Tests for Irene.relaxations.SDPRelaxations — Lasserre hierarchy core."""
import pytest

from sympy import Eq, sqrt, symbols

from Irene.relaxations import SDPRelaxations


@pytest.fixture
def gens():
    """Two sympy generators (x, y)."""
    return list(symbols('x y'))


class TestSDPRelaxationsInit:
    """Construction and basic attribute checks."""

    def test_basic_init(self, gens):
        rlx = SDPRelaxations(gens)
        assert rlx.NumGenerators == 2
        assert rlx.MmntOrd == 0
        assert rlx.Solution is None

    def test_moments_ord(self, gens):
        rlx = SDPRelaxations(gens)
        rlx.MomentsOrd(3)
        assert rlx.MmntOrd == 3

    def test_moments_ord_invalid(self, gens):
        rlx = SDPRelaxations(gens)
        with pytest.raises(AssertionError):
            rlx.MomentsOrd(0)

    def test_reduce_exp_preserves_non_lex_groebner_order(self):
        """Ideal members must reduce to 0 when MonomialOrder is not lex."""
        x, y = symbols("x y")
        rlx = SDPRelaxations([x, y], relations=[x**2 - y**3, x * y - 1])
        rlx.SetMonoOrd("grlex")
        assert rlx.MonomialOrder == "grlex"
        assert str(rlx.Groebner.order) == "grlex"
        ideal_member = (x + 2 * y) * (x * y - 1)
        assert rlx.ReduceExp(ideal_member) == 0


class TestSDPRelaxationsUnconstrained:
    """Unconstrained polynomial minimization via Lasserre hierarchy."""

    def test_x2_plus_y2(self, gens):
        x, y = gens
        rlx = SDPRelaxations(gens)
        rlx.SetObjective(x**2 + y**2)
        rlx.MomentsOrd(1)
        rlx.InitSDP()
        f_min = rlx.Minimize()
        assert f_min is not None
        assert abs(f_min) < 1e-4

    def test_x2_minus_2x_plus_1(self, gens):
        x, y = gens
        rlx = SDPRelaxations(gens)
        rlx.SetObjective(x**2 - 2*x + 1)
        rlx.MomentsOrd(2)
        rlx.InitSDP()
        f_min = rlx.Minimize()
        assert f_min is not None
        assert abs(f_min) < 1e-3

    def test_strictly_positive(self, gens):
        x, y = gens
        rlx = SDPRelaxations(gens)
        rlx.SetObjective((x - 1)**2 + (y + 2)**2 + 3)
        rlx.MomentsOrd(2)
        rlx.InitSDP()
        f_min = rlx.Minimize()
        assert f_min is not None
        assert abs(f_min - 3.0) < 1e-2


class TestSDPRelaxationsConstrained:
    """Constrained minimization with inequality constraints."""

    def test_ball_constraint(self, gens):
        x, y = gens
        rlx = SDPRelaxations(gens)
        rlx.SetObjective(x + y)
        rlx.AddConstraint(1 - x**2 - y**2 >= 0)
        assert len(rlx.Constraints) == 1
        rlx.MomentsOrd(2)
        # CVXOPT native CvxOpt() may fail to converge on constrained SDPs;
        # use CLARABEL (via CVXPY) for numerical stability on this test.
        rlx.SetSDPSolver('CLARABEL')
        rlx.InitSDP()
        f_min = rlx.Minimize()
        # min x+y on the unit ball is -sqrt(2)
        assert f_min is not None and abs(float(f_min) + sqrt(2).evalf()) < 1e-2

    def test_box_constraint(self, gens):
        x, y = gens
        rlx = SDPRelaxations(gens)
        rlx.SetObjective(x)  # min x on [-1, 1]^2 is -1
        rlx.AddConstraint(1 - x >= 0)
        rlx.AddConstraint(x + 1 >= 0)
        rlx.AddConstraint(1 - y >= 0)
        rlx.AddConstraint(y + 1 >= 0)
        assert len(rlx.Constraints) == 4
        rlx.MomentsOrd(2)
        rlx.InitSDP()
        f_min = rlx.Minimize()
        assert f_min is not None
        assert abs(float(f_min) + 1.0) < 1e-3

    def test_add_constraint_rejects_bare_polynomial(self, gens):
        """Bare polynomials must fail loudly instead of being silently dropped."""
        x, y = gens
        rlx = SDPRelaxations(gens)
        with pytest.raises(TypeError, match="relational constraint"):
            rlx.AddConstraint(1 - x**2 - y**2)
        # Nothing may be recorded on a rejected call.
        assert rlx.Constraints == []
        assert rlx.OrgConst == []

    def test_add_constraint_rejects_bool_from_double_equals(self, gens):
        """`expr == 0` evaluates to bool in SymPy; require Eq(expr, 0)."""
        x, _ = gens
        rlx = SDPRelaxations(gens)
        with pytest.raises(TypeError, match="relational constraint"):
            rlx.AddConstraint(x**2 - 1 == 0)
        assert rlx.OrgConst == []

    def test_add_constraint_accepts_equality(self, gens):
        x, _ = gens
        rlx = SDPRelaxations(gens)
        rlx.AddConstraint(Eq(x**2 - 1, 0))
        assert len(rlx.OrgConst) == 1
        assert len(rlx.Constraints) == 2  # +eps and -eps relaxation


class TestDecompose:
    """SOS decomposition after Minimize()."""

    @pytest.mark.xfail(reason="Decompose has IndexError for simple problems in original code")
    def test_decompose_returns_dict(self, gens):
        x, y = gens
        rlx = SDPRelaxations(gens)
        rlx.SetObjective(x**2 + y**2)
        rlx.AddConstraint(1 - x >= 0)  # Need at least one constraint for Decompose
        rlx.MomentsOrd(1)
        rlx.InitSDP()
        rlx.Minimize()
        sos = rlx.Decompose()
        assert isinstance(sos, dict)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
