"""Matrix sum-of-squares feasibility via CVXPY.

Solves the massless (feasibility / maximal-margin) SDP

    maximize mu
    subject to
        F(x) - mu I  =  S_0(x) + sum_{j in I} c_j(x) S_j(x)
                                  + sum_{j in E} c_j(x) S_j(x),

where ``S_0`` and every ``S_j`` (j in I) are SOS matrices and the equality
blocks ``S_j`` (j in E) are symmetric polynomial matrices.  Degree bounds are
controlled by the scalar ``degree`` parameter: ``deg S_0 <= 2*degree`` and
``deg(c_j S_j) <= 2*degree``.

This is the matrix Putinar/matrix-SOS oracle used by the residual-certificate
reduction path (Huang, arXiv:2612.20930, Sections 2.2 and 4).  It is an opt-in
computational component: it is only invoked when
``RelaxationConfig.residual_reduction`` is enabled.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cvxpy as cp
import numpy as np
import sympy as sp


@dataclass
class MatrixSOSResult:
    """Result of :func:`matrix_sos_margin`."""

    success: bool
    mu: Optional[float] = None
    status: str = ""
    residual: Optional[float] = None
    solver: str = ""
    degree: int = 0
    psd_blocks: int = 0
    psd_dim: int = 0
    message: str = ""
    block_values: List[np.ndarray] = field(default_factory=list)


def _exponent_tuples(n: int, max_degree: int) -> List[Tuple[int, ...]]:
    """All exponent tuples in ``N^n`` with total degree at most ``max_degree``."""
    if max_degree < 0:
        return []
    out: List[Tuple[int, ...]] = []

    def rec(i: int, remaining: int, cur: List[int]) -> None:
        if i == n:
            out.append(tuple(cur))
            return
        for a in range(remaining + 1):
            cur.append(a)
            rec(i + 1, remaining - a, cur)
            cur.pop()

    rec(0, max_degree, [])
    return out


def _poly_terms(expr, gens) -> Dict[Tuple[int, ...], float]:
    """Coefficient dictionary ``{exponent_tuple: float}`` of a SymPy polynomial."""
    expr = sp.expand(sp.sympify(expr))
    if expr == 0:
        return {}
    poly = sp.Poly(expr, *gens)
    return {tuple(e): float(c) for e, c in poly.terms()}


def _solver_candidates(solver: Optional[str]) -> List[str]:
    installed = set(cp.installed_solvers())
    order: List[str] = []
    if solver:
        s = solver.upper()
        # Irene solver names are lower-case in the public API.
        aliases = {"CVXOPT": "CVXOPT", "CLARABEL": "CLARABEL", "SCS": "SCS"}
        if s in aliases:
            order.append(aliases[s])
    for s in ("CLARABEL", "SCS", "CVXOPT"):
        if s in installed and s not in order:
            order.append(s)
    return order


def matrix_sos_margin(
    F,
    ineqs: Sequence = (),
    eqs: Sequence = (),
    gens: Sequence = (),
    degree: int = 1,
    solver: Optional[str] = None,
    residual_tol: float = 1e-6,
    mu_tol: float = 1e-7,
) -> MatrixSOSResult:
    """Find the largest ``mu`` with ``F - mu I`` a matrix-SOS modulo constraints.

    Parameters
    ----------
    F : SymPy Matrix
        Symmetric ``m x m`` polynomial matrix.
    ineqs : sequence of SymPy expressions
        Constraints ``c_j(x) >= 0``.
    eqs : sequence of SymPy expressions
        Constraints ``c_j(x) = 0``.
    gens : sequence of SymPy symbols
        Variables in ``F`` and the constraints.
    degree : int
        Matrix-SOS degree parameter ``t``: ``deg S_0 <= 2t`` and
        ``deg(c_j S_j) <= 2t``.
    solver : str, optional
        Preferred CVXPY solver (``'CLARABEL'``, ``'SCS'``, ``'CVXOPT'``).
    residual_tol : float
        Maximum coefficient residual accepted as a certified identity.
    mu_tol : float
        Minimum positive margin ``mu`` required for success.

    Returns
    -------
    MatrixSOSResult
    """
    gens = list(gens)
    ineqs = list(ineqs)
    eqs = list(eqs)
    n = len(gens)
    F = sp.Matrix(F)
    m = F.shape[0]
    if F.shape != (m, m):
        raise ValueError("F must be a square matrix")
    for i in range(m):
        for j in range(i + 1, m):
            if sp.simplify(sp.expand(F[i, j] - F[j, i])) != 0:
                raise ValueError("F must be symmetric")

    zero_exp = tuple(0 for _ in range(n))
    accum: Dict[Tuple[int, int, Tuple[int, ...]], object] = defaultdict(lambda: 0)
    target: Dict[Tuple[int, int, Tuple[int, ...]], float] = {}

    for a in range(m):
        for b in range(m):
            for exp, coeff in _poly_terms(F[a, b], gens).items():
                target[(a, b, exp)] = float(coeff)

    mu = cp.Variable()
    # Move -mu I to the left-hand side: S0 + sum c_j S_j + mu I = F.
    for a in range(m):
        key = (a, a, zero_exp)
        accum[key] = accum[key] + mu

    blocks: List[cp.Variable] = []
    psd_dim = 0

    def _add_sos_block(mult_terms: Dict[Tuple[int, ...], float], e: int) -> None:
        nonlocal psd_dim
        if e < 0 or not mult_terms:
            return
        basis = _exponent_tuples(n, e)
        N = len(basis)
        if N == 0:
            return
        Q = cp.Variable((N * m, N * m), PSD=True)
        blocks.append(Q)
        psd_dim += N * m
        for a in range(m):
            for b in range(m):
                for i in range(N):
                    bi = basis[i]
                    for k in range(N):
                        bk = basis[k]
                        base = tuple(bi[d] + bk[d] for d in range(n))
                        var = Q[a * N + i, b * N + k]
                        for mexp, mc in mult_terms.items():
                            exp = tuple(base[d] + mexp[d] for d in range(n))
                            key = (a, b, exp)
                            accum[key] = accum[key] + mc * var

    def _add_symmetric_block(mult_terms: Dict[Tuple[int, ...], float], dmax: int) -> None:
        if dmax < 0 or not mult_terms:
            return
        exps = _exponent_tuples(n, dmax)
        for a in range(m):
            for b in range(a, m):
                for exp in exps:
                    var = cp.Variable()
                    for mexp, mc in mult_terms.items():
                        e2 = tuple(exp[d] + mexp[d] for d in range(n))
                        accum[(a, b, e2)] = accum[(a, b, e2)] + mc * var
                        if a != b:
                            accum[(b, a, e2)] = accum[(b, a, e2)] + mc * var

    # S_0, SOS matrix of degree <= 2*degree.
    _add_sos_block({zero_exp: 1.0}, degree)

    for j, c in enumerate(ineqs):
        ct = _poly_terms(c, gens)
        if not ct:
            continue
        dc = max(sum(e) for e in ct)
        _add_sos_block(ct, (2 * degree - dc) // 2)

    for j, c in enumerate(eqs):
        ct = _poly_terms(c, gens)
        if not ct:
            continue
        dc = max(sum(e) for e in ct)
        _add_symmetric_block(ct, 2 * degree - dc)

    keys = set(target) | set(accum)
    constraints = []
    for key in sorted(keys):
        lhs = accum.get(key, 0)
        rhs = target.get(key, 0.0)
        if isinstance(lhs, (int, float)):
            if abs(float(lhs) - float(rhs)) > 1e-12:
                return MatrixSOSResult(
                    success=False,
                    status="trivial_infeasible",
                    degree=degree,
                    psd_blocks=len(blocks),
                    psd_dim=psd_dim,
                    message=f"unmatchable coefficient for monomial {key[2]} in entry {key[0:2]}",
                )
        else:
            constraints.append(lhs == rhs)

    prob = cp.Problem(cp.Maximize(mu), constraints + [mu >= 0])
    last_exc: Optional[Exception] = None
    for s in _solver_candidates(solver):
        try:
            prob.solve(solver=s)
            if prob.status in ("optimal", "optimal_inaccurate"):
                mu_val = float(mu.value)
                max_res = 0.0
                for key in keys:
                    lhs = accum.get(key, 0)
                    if hasattr(lhs, "value") and lhs.value is not None:
                        lhs_val = float(lhs.value)
                    elif isinstance(lhs, (int, float)):
                        lhs_val = float(lhs)
                    else:
                        lhs_val = 0.0
                    max_res = max(max_res, abs(lhs_val - target.get(key, 0.0)))
                ok = (mu_val > mu_tol) and (max_res <= residual_tol)
                block_values = []
                try:
                    block_values = [np.array(Q.value) for Q in blocks]
                except Exception:
                    pass
                return MatrixSOSResult(
                    success=bool(ok),
                    mu=mu_val,
                    status=str(prob.status),
                    residual=max_res,
                    solver=s,
                    degree=degree,
                    psd_blocks=len(blocks),
                    psd_dim=psd_dim,
                    message=(
                        f"matrix SOS certificate at degree {degree} with mu={mu_val:.3e}"
                        if ok
                        else f"matrix SOS SDP solved but margin/residual check failed "
                             f"(mu={mu_val:.3e}, residual={max_res:.3e})"
                    ),
                    block_values=block_values,
                )
            if prob.status in ("infeasible", "infeasible_inaccurate"):
                return MatrixSOSResult(
                    success=False,
                    status=str(prob.status),
                    solver=s,
                    degree=degree,
                    psd_blocks=len(blocks),
                    psd_dim=psd_dim,
                    message=f"matrix SOS SDP infeasible at degree {degree} (solver={s})",
                )
        except Exception as exc:  # try the next solver
            last_exc = exc
            continue

    return MatrixSOSResult(
        success=False,
        status="solver_error",
        degree=degree,
        psd_blocks=len(blocks),
        psd_dim=psd_dim,
        message=f"matrix SOS SDP failed to solve: {last_exc}",
    )
