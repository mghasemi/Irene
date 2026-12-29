"""Constructive residual-polynomial certificates for exact SOS relaxations.

This module implements the *computational* content of L. Huang,
"Quantitative bounds on the exact relaxation order of the Sum-of-Squares
hierarchy" (arXiv:2612.20930, 2026):

* the KKT-based optimality parameters ``alpha, beta, theta, M`` (eq. (3.8))
  and the correction parameter ``tau`` (eq. (3.9));
* the local residual polynomial ``r0`` (eq. (3.3)) and the Hermite-interpolated
  global residual polynomials ``r1``, ``omega``, ``r`` (eqs. (3.10)-(3.18));
* the polynomial vector ``v`` with zero set ``X*`` and the symmetric matrix
  representations ``r = v^T A v`` and ``r = v^T H v`` with ``H >= mu I`` on the
  feasible set (Section 4, eqs. (4.1)-(4.13));
* the elementary coefficient/derivative bounds of Appendix A (Lemma A.1),
  the Bezzout minimizer-count bound (Lemma B.1), the separation constant
  ``K2`` (Lemma B.2), and evaluators for the explicit a-priori order bounds of
  Theorem 1.1 and Corollary 1.2 (returned in log space: the constants are
  astronomical by design).

Why this is useful to Irene
---------------------------
Given an approximate minimizer set and its KKT multipliers, these routines
construct an explicit certificate object (a polynomial residual ``r`` and a
positive-definite matrix factor ``H``) from which a finite-order SOS
certificate for ``f - f_min`` can be assembled.  This provides an a-posteriori
certification / diagnostics path that is independent of solving a high-order
scalar Lasserre SDP: it tests the LICQ/SC/SOSC hypotheses numerically, builds
the low-degree witness polynomials of the proof, and verifies the identities
symbolically.  The a-priori order bounds from Theorem 1.1 / Corollary 1.2 are
implemented for completeness and benchmarking; their constants (``C_0``,
``K``, ``E``, ``kappa``) make them far too loose to steer the relaxation order.

The module works with plain SymPy expressions (rational arithmetic is
preserved whenever the input data are rational).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import sympy as sp


# ---------------------------------------------------------------------------
# Basic coefficient-norm helpers (Lemma A.1)
# ---------------------------------------------------------------------------

def _coerce_gens(gens):
    return list(gens)


def _poly(expr, gens):
    """Expand ``expr`` and return a SymPy Poly in ``gens`` (EX domain ok)."""
    return sp.Poly(sp.expand(sp.sympify(expr)), *gens)


def coeff_norm1(expr, gens) -> sp.Expr:
    """Coefficient 1-norm ``||p||_1 = sum_alpha |p_alpha|``."""
    gens = _coerce_gens(gens)
    p = _poly(expr, gens)
    total = sp.Integer(0)
    for c in p.coeffs():
        total += sp.Abs(sp.expand(c))
    return sp.simplify(total)


def polynomial_degree(expr, gens) -> int:
    """Total degree of ``expr`` in ``gens`` (0 for the zero polynomial)."""
    gens = _coerce_gens(gens)
    p = _poly(expr, gens)
    if p.is_zero:
        return 0
    return int(p.total_degree())


def derivative_bounds(expr, gens) -> Dict[str, sp.Expr]:
    """Coefficient-norm bounds from Lemma A.1.

    For ``q`` of degree ``d`` and coefficient 1-norm ``N = ||q||_1``,
    Lemma A.1 gives on the unit ball ``B_n``:

    * ``||grad q(x)|| <= d N``,
    * ``||Hess q(x)||_2 <= d (d - 1) N``,
    * ``||Hess q(x) - Hess q(y)||_2 <= d (d - 1) (d - 2) N ||x - y||``.

    Returns a dict with keys ``degree``, ``norm1``, ``grad_bound``,
    ``hessian_bound``, ``hessian_lipschitz``.
    """
    gens = _coerce_gens(gens)
    d = polynomial_degree(expr, gens)
    n1 = coeff_norm1(expr, gens)
    hess = sp.Integer(d * (d - 1)) * n1
    lip = sp.Integer(max(0, d * (d - 1) * (d - 2))) * n1
    return {
        "degree": d,
        "norm1": n1,
        "grad_bound": sp.Integer(d) * n1,
        "hessian_bound": hess,
        "hessian_lipschitz": lip,
    }


def vector_coeff_norm1(vec, gens) -> sp.Expr:
    """``|v|_1 = sum_j ||v_j||_1`` for a polynomial vector."""
    return sp.Add(*[coeff_norm1(vj, gens) for vj in vec])


def matrix_coeff_norm1(mat, gens) -> sp.Expr:
    """``|A|_1 = sum_{i,j} ||A_{ij}||_1`` for a polynomial matrix."""
    m, n = mat.shape
    return sp.Add(*[coeff_norm1(mat[i, j], gens) for i in range(m) for j in range(n)])


# ---------------------------------------------------------------------------
# Appendix B: number and separation of minimizers
# ---------------------------------------------------------------------------

def minimizer_count_bound(n: int, d: int, n_ineq: int) -> int:
    """Bézout bound ``s <= 2^{|I|} d^{2n}`` (Lemma B.1)."""
    return int(2 ** n_ineq * d ** (2 * n))


def minimizer_separation_constant(n: int, d: int, n_eq: int, n_ineq: int) -> sp.Expr:
    """The constant ``K_2`` of Lemma B.2, eq. (B.2)."""
    K1 = sp.Integer(d ** 2 * (1 + n * d))
    inner = (
        1
        + n_ineq * d * (1 + K1 ** 2) ** 2
        + n_eq * (d + 2 * K1 ** 2)
    )
    return sp.Max(K1, sp.Integer(12 * d * (3 * d - 1) * (3 * d - 2)) * inner)


def minimizer_separation_bound(
    n: int,
    d: int,
    n_eq: int,
    n_ineq: int,
    C,
    alpha,
    beta,
    theta,
) -> sp.Expr:
    """Lower bound ``eta_{X*} >= K_2^{-1} (alpha beta theta / C)^{12}``."""
    K2 = minimizer_separation_constant(n, d, n_eq, n_ineq)
    return sp.simplify((alpha * beta * theta / C) ** 12 / K2)


# ---------------------------------------------------------------------------
# Optimality parameters (Section 3.1, eqs. (3.1)-(3.9))
# ---------------------------------------------------------------------------

def tau_from_parameters(M, theta, beta, alpha) -> sp.Expr:
    """Uniform correction parameter ``tau`` from eq. (3.9)."""
    M, theta, beta, alpha = map(sp.sympify, (M, theta, beta, alpha))
    return sp.simplify((M + 2 * M ** 2 / theta + theta) / (4 * beta * alpha ** 2))


def _sym_eigs(mat):
    """Eigenvalues of a symmetric SymPy matrix (exact where possible).

    Falls back to ``nroots`` only if the symbolic eigen-decomposition fails.
    """
    try:
        ev = mat.eigenvals()
        vals = []
        for val, mult in ev.items():
            vals.extend([sp.simplify(val)] * int(mult))
        return vals
    except Exception:  # pragma: no cover - defensive fallback
        np_mat = np.array(mat.tolist(), dtype=float)
        return [sp.Float(v) for v in np.linalg.eigvalsh(np_mat)]


def _eig_real_min(vals) -> sp.Expr:
    return min(vals, key=lambda w: float(sp.N(w)))


def _eig_abs_max(vals) -> sp.Expr:
    return max(vals, key=lambda w: abs(complex(sp.N(w))))


def optimality_parameters(
    f,
    ineqs: Sequence,
    eqs: Sequence,
    minimizer: Sequence,
    multipliers: Sequence,
    gens: Sequence,
    tol: float = 1e-9,
) -> Dict[str, object]:
    """Compute the quantitative optimality parameters at one candidate minimizer.

    Follows (3.1)/(3.7)-(3.9):

    * ``alpha``: smallest singular value of ``grad c_{J(x*)}`` (capped at 1),
      where ``J(x*)`` collects the equality constraints and the active
      inequality constraints;
    * ``beta``: minimum KKT multiplier on active inequalities (capped at 1;
      1 when no inequality is active);
    * ``theta``: smallest eigenvalue of the Lagrangian Hessian restricted to
      the tangent space ``T_{x*} = ker(grad c_J^T)`` (capped at 1; 1 when the
      tangent space is trivial);
    * ``M``: spectral norm of the Lagrangian Hessian at ``x*``;
    * ``tau``: the uniform correction parameter (eq. (3.9)).

    ``multipliers`` is aligned with ``list(ineqs) + list(eqs)``; inactive
    inequality multipliers should be zero (complementary slackness).

    Rational input data produce exact rational/radical parameter
    expressions; the eigenvalues are computed symbolically.
    The routine also reports the LICQ / strict-complementarity / SOSC
    booleans.  It is a *diagnostic*: it evaluates a numerical (SymPy) point
    and checks whether the hypotheses of Theorem 1.1 hold there.
    """
    gens = _coerce_gens(gens)
    ineqs = list(ineqs)
    eqs = list(eqs)
    xstar = list(minimizer)
    lam = [sp.sympify(v) for v in multipliers]
    if len(lam) != len(ineqs) + len(eqs):
        raise ValueError(
            "multipliers must be aligned with list(ineqs) + list(eqs): "
            f"expected {len(ineqs) + len(eqs)} entries, got {len(lam)}"
        )
    subs = {g: sp.sympify(val) for g, val in zip(gens, xstar)}

    def _at(expr, point_subs=None):
        return sp.expand(sp.sympify(expr).subs(point_subs or subs))

    def _is_zero(expr):
        try:
            return abs(complex(sp.N(expr))) <= tol
        except (TypeError, ValueError):
            return sp.simplify(expr) == 0

    # Active constraints: all equalities plus inequalities vanishing at x*.
    active_ineq = [j for j, c in enumerate(ineqs) if _is_zero(_at(c))]
    J_ineq = list(active_ineq)
    J_eq = list(range(len(eqs)))
    J = J_ineq + J_eq
    constraints = ineqs + eqs

    # Gradients of active constraints, as columns of G.
    grad_cols = []
    for idx in J:
        c = constraints[idx]
        gvec = sp.Matrix([sp.diff(c, g) for g in gens]).subs(subs)
        grad_cols.append(gvec)

    if grad_cols:
        G = sp.Matrix.hstack(*grad_cols)
        GTG = G.T * G
        eigs_GTG = _sym_eigs(GTG)
        lam_min = _eig_real_min(eigs_GTG)
        min_sv = sp.sqrt(lam_min) if float(sp.N(lam_min)) > 0 else sp.Integer(0)
        LICQ = float(sp.N(min_sv)) > 1e-8
        alpha = sp.Integer(1) if float(sp.N(min_sv)) >= 1 else sp.simplify(min_sv)
    else:
        G = None
        LICQ = True
        alpha = sp.Integer(1)

    # Strict complementarity on active inequalities.
    active_lam = [lam[j] for j in J_ineq]
    if active_lam:
        beta_raw = min(active_lam, key=lambda w: float(sp.N(w)))
        SC = float(sp.N(beta_raw)) > 1e-9
        beta = sp.Integer(1) if float(sp.N(beta_raw)) >= 1 else beta_raw
    else:
        beta_raw = sp.Integer(1)
        SC = True
        beta = sp.Integer(1)

    # Lagrangian and its Hessian at x*.
    L = sp.sympify(f)
    for j, c in enumerate(constraints):
        L -= lam[j] * sp.sympify(c)
    hess_expr = sp.hessian(L, gens) if len(gens) else sp.zeros(0, 0)
    H_lag = sp.Matrix(hess_expr).subs(subs)
    eigs_H = _sym_eigs(H_lag) if H_lag.shape[0] else []
    M = sp.simplify(_eig_abs_max(eigs_H)) if eigs_H else sp.Integer(0)

    # Tangent space T = ker(G^T), or R^n when there are no active constraints.
    if G is not None:
        ns = G.nullspace()
        B = sp.Matrix.hstack(*ns) if ns else sp.zeros(len(gens), 0)
    else:
        B = sp.eye(len(gens))

    if B.shape[1] == 0:
        theta_raw = sp.Integer(1)
        SOSC = True
    else:
        reduced = sp.simplify(B.T * H_lag * B)
        eigs_red = _sym_eigs(reduced)
        theta_raw = sp.simplify(_eig_real_min(eigs_red))
        SOSC = float(sp.N(theta_raw)) > 1e-9
    theta = sp.simplify(theta_raw) if float(sp.N(theta_raw)) < 1 else sp.Integer(1)

    tau = tau_from_parameters(M, theta, beta, alpha)

    return {
        "alpha": alpha,
        "beta": beta,
        "theta": theta,
        "M": M,
        "tau": tau,
        "active_ineq": active_ineq,
        "J": J,
        "LICQ": bool(LICQ),
        "SC": bool(SC),
        "SOSC": bool(SOSC),
        "min_singular_value": sp.simplify(min_sv) if grad_cols else sp.oo,
        "theta_raw": theta_raw,
        "eigvals_lagrangian_hessian": eigs_H,
    }


# ---------------------------------------------------------------------------
# Hermite interpolation (eq. (3.10))
# ---------------------------------------------------------------------------

def hermite_interpolation(nodes: Sequence, t):
    """Lagrange polynomials ``L_i`` and Hermite polynomials ``E_i``.

    ``L_i(t) = prod_{k != i} (t - a_k)/(a_i - a_k)`` and
    ``E_i(t) = (1 - 2 L_i'(a_i)(t - a_i)) L_i(t)^2``.
    """
    t = sp.sympify(t)
    a = [sp.sympify(v) for v in nodes]
    s = len(a)
    Ls: List[sp.Expr] = []
    Es: List[sp.Expr] = []
    for i in range(s):
        Li = sp.Integer(1)
        for k in range(s):
            if k != i:
                Li *= (t - a[k]) / (a[i] - a[k])
        Li = sp.expand(sp.cancel(Li))
        Lip = sp.diff(Li, t)
        Ei = sp.expand((1 - 2 * Lip.subs(t, a[i]) * (t - a[i])) * Li ** 2)
        Ls.append(sp.expand(Li))
        Es.append(sp.expand(Ei))
    return Ls, Es


# ---------------------------------------------------------------------------
# Residual polynomials (Section 3)
# ---------------------------------------------------------------------------

def local_residual(
    f,
    fmin,
    ineqs: Sequence,
    eqs: Sequence,
    multipliers: Sequence,
    tau,
    gens: Sequence,
):
    """Local residual polynomial ``r0`` from eq. (3.3).

    ``r0 = f - f_min - sum_{j in I} lam_j (1 - tau c_j)^2 c_j
                        - sum_{j in E} (lam_j - 2 tau c_j) c_j``.
    ``multipliers`` is aligned with ``list(ineqs) + list(eqs)``.
    """
    gens = _coerce_gens(gens)
    f, fmin, tau = sp.sympify(f), sp.sympify(fmin), sp.sympify(tau)
    ineqs = list(ineqs)
    eqs = list(eqs)
    lam = [sp.sympify(v) for v in multipliers]
    r0 = f - fmin
    for j, c in enumerate(ineqs):
        r0 -= lam[j] * (1 - tau * c) ** 2 * c
    offset = len(ineqs)
    for j, c in enumerate(eqs):
        r0 -= (lam[offset + j] - 2 * tau * c) * c
    return sp.expand(r0)


def global_residual(
    f,
    fmin,
    ineqs: Sequence,
    eqs: Sequence,
    minimizers: Sequence[Sequence],
    multipliers: Sequence[Sequence],
    tau,
    rho,
    delta_rho,
    gens: Sequence,
    max_residual_order: Optional[int] = None,
) -> Dict[str, object]:
    """Build the global residual polynomial ``r`` of Section 3.2.

    Parameters
    ----------
    f, fmin : SymPy expressions
        Objective and its optimal value.
    ineqs, eqs : sequences of SymPy expressions
        Inequality constraints ``c_j >= 0`` and equality constraints ``c_j = 0``.
    minimizers : list of points
        ``X* = {x^(1), ..., x^(s)}``.  The first coordinates must be pairwise
        distinct (otherwise apply an orthogonal rotation first, as in Section 5).
    multipliers : list of lists
        ``multipliers[i]`` holds the KKT multipliers at ``x^(i)``, aligned with
        ``list(ineqs) + list(eqs)``.
    tau : number or SymPy expression
        Uniform correction parameter from eq. (3.9).
    rho : positive number
        Localization radius satisfying (3.14) (estimate ``Delta_rho`` at this
        radius).
    delta_rho : positive number
        Objective separation gap ``Delta_rho`` at ``rho``.  If there is no
        feasible point at distance >= rho from ``X*``, pass 1 by convention.
    gens : sequence of SymPy symbols.
    max_residual_order : int, optional
        When provided, abort before expanding the localization factor if the
        estimated residual degree / localization-term order would exceed the
        scalar relaxation order budget.  The returned dict then has
        ``skipped=True`` and ``omega=None``, ``r=None``.

    Returns
    -------
    dict with keys ``q``, ``psi``, ``s1``, ``r1``, ``omega``, ``r``, ``N``,
    ``rho``, ``delta_rho``, ``D1``, ``norm_s1`` and ``tau``.
    """
    gens = _coerce_gens(gens)
    f, fmin, tau = sp.sympify(f), sp.sympify(fmin), sp.sympify(tau)
    ineqs = list(ineqs)
    eqs = list(eqs)
    x1 = gens[0]
    s = len(minimizers)
    if s == 0:
        raise ValueError("at least one minimizer is required")
    nodes = [sp.sympify(m[0]) for m in minimizers]
    if len(set(nodes)) != s:
        raise ValueError(
            "first coordinates of minimizers must be pairwise distinct; "
            "apply an orthogonal rotation U first (Section 5)"
        )
    _, Es = hermite_interpolation(nodes, x1)

    q = []
    for j, c in enumerate(ineqs):
        qj = sp.Integer(0)
        for i in range(s):
            lam = sp.sympify(multipliers[i][j])
            if lam == 0:
                continue
            qj += Es[i] * sp.sqrt(lam) * (1 - tau * c)
        q.append(sp.expand(qj))

    psi = []
    offset = len(ineqs)
    for j, c in enumerate(eqs):
        psij = sp.Integer(0)
        for i in range(s):
            lam = sp.sympify(multipliers[i][offset + j])
            psij += Es[i] * (lam - 2 * tau * c)
        psi.append(sp.expand(psij))

    s1 = sp.Integer(0)
    for c, qj in zip(ineqs, q):
        s1 += c * qj ** 2
    s1 = sp.expand(s1)

    r1 = f - fmin - s1
    for c, psij in zip(eqs, psi):
        r1 -= psij * c
    r1 = sp.expand(r1)

    norm_s1 = coeff_norm1(s1, gens)
    D1 = polynomial_degree(r1, gens)
    arg = max(1.0, 2.0 * s ** 2 * float(sp.N(norm_s1)) / float(delta_rho))
    N = int(math.ceil((2.0 / float(rho) ** 2) * math.log(arg)))

    deg_omega = 2 * s * N if N > 0 else 0
    deg_s1 = polynomial_degree(s1, gens) if sp.simplify(s1) != 0 else 0
    loc_order = 0
    for c, qj in zip(ineqs, q):
        if sp.simplify(qj) != 0:
            dc = polynomial_degree(c, gens)
            dq = polynomial_degree(qj, gens)
            loc_order = max(loc_order, deg_omega + dq + (dc + 1) // 2)
    eq_order = 0
    for c, psij in zip(eqs, psi):
        if sp.simplify(psij) != 0:
            eq_order = max(eq_order, polynomial_degree(psij, gens) + polynomial_degree(c, gens))
    deg_f = polynomial_degree(f - fmin, gens) if sp.simplify(f - fmin) != 0 else 0
    deg_r_est = max(deg_f, 2 * deg_omega + deg_s1, eq_order)

    if max_residual_order is not None and (
        loc_order > max_residual_order or deg_r_est > 2 * max_residual_order
    ):
        return {
            "q": q,
            "psi": psi,
            "s1": s1,
            "r1": r1,
            "omega": None,
            "r": None,
            "N": N,
            "rho": rho,
            "delta_rho": delta_rho,
            "D1": D1,
            "norm_s1": norm_s1,
            "tau": tau,
            "skipped": True,
            "deg_omega": deg_omega,
            "loc_order": loc_order,
            "deg_r_est": deg_r_est,
        }

    if N == 0:
        omega = sp.Integer(1)
    else:
        prod = sp.Integer(1)
        for i in range(s):
            dist_sq = sum((g - sp.sympify(minimizers[i][k])) ** 2
                          for k, g in enumerate(gens))
            wi = (1 - dist_sq / 4) ** N
            prod *= (1 - wi)
        omega = sp.expand(1 - prod)

    r = f - fmin - omega ** 2 * s1
    for c, psij in zip(eqs, psi):
        r -= psij * c
    r = sp.expand(r)

    return {
        "q": q,
        "psi": psi,
        "s1": s1,
        "r1": r1,
        "omega": omega,
        "r": r,
        "N": N,
        "rho": rho,
        "delta_rho": delta_rho,
        "D1": D1,
        "norm_s1": norm_s1,
        "tau": tau,
        "skipped": False,
        "deg_omega": deg_omega,
        "loc_order": loc_order,
        "deg_r_est": deg_r_est,
    }


# ---------------------------------------------------------------------------
# Positive-definite matrix representation (Section 4)
# ---------------------------------------------------------------------------

def _decompose_rhat(r_hat, zs):
    """Decompose ``r_hat(z)`` as in Lemma 4.2.

    Returns ``(phi0, phij, phijk)`` where ``phi0`` is a polynomial in ``z1``,
    ``phij[j]`` (0-based index, ``j >= 1``) is a polynomial in ``z1``, and
    ``phijk[(j, k)]`` (``1 <= j <= k <= n-1``) is a polynomial in all ``z``.
    """
    n = len(zs)
    poly = sp.Poly(sp.expand(r_hat), *zs)
    phi0 = sp.Integer(0)
    phij = {j: sp.Integer(0) for j in range(1, n)}
    phijk: Dict[Tuple[int, int], sp.Expr] = {}

    for exps, coeff in poly.terms():
        deg_rest = sum(exps[1:])
        if deg_rest == 0:
            phi0 += coeff * zs[0] ** exps[0]
        elif deg_rest == 1:
            j = next(k for k in range(1, n) if exps[k] == 1)
            phij[j] += coeff * zs[0] ** exps[0]
        else:
            multi = [k for k in range(1, n) if exps[k] >= 2]
            rem = list(exps)
            if multi:
                j = min(multi)
                pair = (j, j)
                rem[j] -= 2
            else:
                ks = [k for k in range(1, n) if exps[k] >= 1]
                j, k = ks[0], ks[1]
                pair = (min(j, k), max(j, k))
                rem[j] -= 1
                rem[k] -= 1
            term = coeff
            for idx, e in enumerate(rem):
                if e:
                    term *= zs[idx] ** e
            phijk[pair] = sp.expand(phijk.get(pair, sp.Integer(0)) + term)

    return sp.expand(phi0), {j: sp.expand(v) for j, v in phij.items()}, {
        pair: sp.expand(v) for pair, v in phijk.items()
    }


def matrix_representation(r, minimizers: Sequence[Sequence], gens: Sequence) -> Dict[str, object]:
    """Build ``v``, ``A``, ``C_v`` with ``r = v^T A v`` (Section 4, Lemma 4.2).

    The first coordinates of ``minimizers`` must be pairwise distinct.

    Returns a dict with keys ``v``, ``A``, ``C_v``, ``L``, ``b``, ``v_norm1``,
    ``A_norm1``, ``deg_A``.
    """
    gens = _coerce_gens(gens)
    n = len(gens)
    x1 = gens[0]
    s = len(minimizers)
    nodes = [sp.sympify(m[0]) for m in minimizers]
    if len(set(nodes)) != s:
        raise ValueError("first coordinates of minimizers must be pairwise distinct")
    Ls, _ = hermite_interpolation(nodes, x1)

    L = sp.expand(sp.prod([x1 - a for a in nodes]))
    b_polys = []
    for j in range(1, n):
        bj = sp.Integer(0)
        for i in range(s):
            bj += sp.sympify(minimizers[i][j]) * Ls[i]
        b_polys.append(sp.expand(bj))

    v = [L] + [sp.expand(gens[j] - b_polys[j - 1]) for j in range(1, n)]

    zeta = sp.Integer(1)
    if s >= 2:
        zeta = min(abs(nodes[i] - nodes[k]) for i in range(s) for k in range(i + 1, s))
    sum_sq = sp.Integer(0)
    for bj in b_polys:
        dbj = sp.diff(bj, x1)
        sum_sq += coeff_norm1(dbj, gens) ** 2
    C_v = sp.simplify((2 / zeta) ** (s - 1) * (1 + sp.sqrt(sum_sq)))

    # Change of variables z = Phi(x), Phi^{-1}(z) = (z1, z2 + b2(z1), ...)
    zs = sp.symbols(f"_z1:{n + 1}")
    Phi = [x1] + [sp.expand(gens[j] - b_polys[j - 1]) for j in range(1, n)]
    Phi_inv = [zs[0]] + [sp.expand(zs[j] + b_polys[j - 1].subs(x1, zs[0]))
                         for j in range(1, n)]
    r_hat = sp.expand(sp.sympify(r).subs(dict(zip(gens, Phi_inv)), simultaneous=True))

    phi0, phij, phijk = _decompose_rhat(r_hat, zs)

    Lz = sp.expand(L.subs(x1, zs[0]))
    Ahat = sp.zeros(n, n)
    Ahat[0, 0] = sp.cancel(phi0 / Lz ** 2)
    for j in range(1, n):
        Ahat[0, j] = Ahat[j, 0] = sp.cancel(phij[j] / (2 * Lz))
    for pair, val in phijk.items():
        j, k = pair
        if j == k:
            Ahat[j, j] = sp.expand(val)
        else:
            Ahat[j, k] = Ahat[k, j] = sp.expand(val / 2)

    A = Ahat.subs(dict(zip(zs, Phi)), simultaneous=True)
    A = sp.Matrix(n, n, lambda i, j: sp.expand(sp.cancel(A[i, j])))

    v_mat = sp.Matrix(v)
    check = sp.expand((v_mat.T * A * v_mat)[0] - sp.sympify(r))
    if sp.simplify(check) != 0:
        raise ArithmeticError(f"r = v^T A v identity failed; residual {check}")

    v_norm1 = vector_coeff_norm1(v, gens)
    A_norm1 = matrix_coeff_norm1(A, gens)
    deg_A = max(polynomial_degree(A[i, j], gens) for i in range(n) for j in range(n))

    return {
        "v": v,
        "A": A,
        "C_v": C_v,
        "L": L,
        "b": b_polys,
        "v_norm1": sp.simplify(v_norm1),
        "A_norm1": sp.simplify(A_norm1),
        "deg_A": int(deg_A),
    }


def positive_definite_correction(
    A,
    v,
    theta,
    delta_rho,
    s: int,
    C_v,
    tau_H: Optional[object] = None,
) -> Dict[str, object]:
    """Construct ``H = A + tau_H (||v||^2 I - v v^T)`` of eq. (4.13).

    If ``tau_H`` is None, the explicit value of eq. (4.12) is used::

        mu    = min{theta, Delta_rho} / (16 s^2 |v|_1^2)
        tau_H = 4 C_v^2 s^2 |v|_1^2 (deg A)^2 |A|_1^3 / (theta mu)

    Returns a dict with keys ``H``, ``mu``, ``tau_H``, ``deg_H``, ``H_norm1``.
    """
    A = sp.Matrix(A)
    v = sp.Matrix(v)
    n = v.shape[0]
    gens = None  # only used for norms below when supplied via exprs
    # Determine coefficient norms from the entries themselves (no gens needed:
    # use the symbols appearing in v and A).
    syms = sorted(
        set().union(*[sp.sympify(e).free_symbols for e in list(v) + list(A)]),
        key=lambda t: t.name,
    )

    def _norm1(expr):
        expr = sp.expand(expr)
        if expr == 0:
            return sp.Integer(0)
        p = sp.Poly(expr, *syms) if syms else None
        if p is None:
            return sp.Abs(expr)
        return sp.Add(*[sp.Abs(c) for c in p.coeffs()])

    v_norm1 = sp.Add(*[_norm1(vj) for vj in v])
    A_norm1 = sp.Add(*[_norm1(A[i, j]) for i in range(n) for j in range(n)])
    deg_A = 0
    for i in range(n):
        for j in range(n):
            expr = sp.expand(A[i, j])
            if expr != 0:
                deg_A = max(deg_A, sp.Poly(expr, *syms).total_degree() if syms else 0)

    mu = sp.simplify(sp.Min(sp.sympify(theta), sp.sympify(delta_rho)) / (16 * s ** 2 * v_norm1 ** 2))
    if tau_H is None:
        if deg_A == 0:
            tau_H_val = sp.Integer(0)
        else:
            tau_H_val = sp.simplify(
                4 * sp.sympify(C_v) ** 2 * s ** 2 * v_norm1 ** 2
                * deg_A ** 2 * A_norm1 ** 3
                / (sp.sympify(theta) * mu)
            )
    else:
        tau_H_val = sp.sympify(tau_H)

    v_sq = sum(vj ** 2 for vj in v)
    H = sp.Matrix(n, n, lambda i, j: sp.expand(
        A[i, j] + tau_H_val * ((v_sq if i == j else 0) - v[i] * v[j])
    ))
    deg_v = 0
    for vj in v:
        expr = sp.expand(vj)
        if expr != 0:
            deg_v = max(deg_v, sp.Poly(expr, *syms).total_degree() if syms else 0)
    return {
        "H": H,
        "mu": mu,
        "tau_H": tau_H_val,
        "deg_H": int(max(deg_A, 2 * deg_v)),
        "H_norm1": sp.simplify(sp.Add(*[_norm1(H[i, j]) for i in range(n) for j in range(n)])),
    }


# ---------------------------------------------------------------------------
# Explicit order bounds (Theorem 1.1 / Corollary 1.2), in log space
# ---------------------------------------------------------------------------

def _log10_bound_summary(pref_log10: float, exp_log10: float, term_log10: float) -> Dict[str, float]:
    """Summarize ``prefactor * term**exponent`` without overflow.

    ``exp_log10`` is ``log10(exponent)`` and ``term_log10`` is
    ``log10( (1+Delta^{-1})/rho )``.  Returns ``log10_bound`` when it fits in a
    float, and always ``log10_log10_bound = log10(log10(bound))``.
    """
    # log10(bound) = pref_log10 + exponent * term_log10
    if exp_log10 < 300:
        exponent = 10.0 ** exp_log10
        log10_bound = pref_log10 + exponent * term_log10
        return {
            "log10_prefactor": pref_log10,
            "log10_exponent": exp_log10,
            "log10_term": term_log10,
            "log10_bound": log10_bound,
            "log10_log10_bound": math.log10(log10_bound) if log10_bound > 0 else float("-inf"),
        }
    # exponent overflows float: log10(log10(bound)) ~ log10(exponent*term_log10)
    log10_log10 = exp_log10 + math.log10(max(term_log10, 1e-300))
    return {
        "log10_prefactor": pref_log10,
        "log10_exponent": exp_log10,
        "log10_term": term_log10,
        "log10_bound": float("inf"),
        "log10_log10_bound": log10_log10,
    }


def _K_constant(n: int, d: int, n_eq: int, n_ineq: int) -> float:
    """K from eq. (5.13)."""
    K1 = d ** 2 * (1 + n * d)
    nd2 = n ** (d / 2.0)
    bracket = (
        1.0
        + 4.0 * n_ineq * d * (1.0 + nd2 * K1 ** 2) ** 2
        + 2.0 * n_eq * (d + 2.0 * nd2 * K1 ** 2)
    )
    return 4.0 * (4.0 + 3.0 * d) ** 3 * nd2 * bracket


def theorem_1_1_bound(
    n: int,
    n_eq: int,
    n_ineq: int,
    d: int,
    C: float,
    alpha: float,
    beta: float,
    theta: float,
    s: int,
    eta: float,
    E: float,
    kappa: float,
    delta_rho: float,
    C0: float = 1.0,
) -> Dict[str, float]:
    """Evaluate the a-priori upper bound of Theorem 1.1, eq. (1.4).

    ``delta_rho`` must be ``Delta_{tilde rho}`` at the implied radius
    ``tilde rho`` (see eq. (1.5)).  Because the right-hand side is a
    power-tower-scale number even for tiny inputs, the result is returned in
    log space.
    """
    K = _K_constant(n, d, n_eq, n_ineq)
    log10_tilde_inv = (
        math.log10(K)
        + 7.0 * math.log10(s)
        + 12.0 * math.log10(C / (alpha * beta * theta))
        + (4 * s - 2) * math.log10(2.0 * s ** 2 * math.sqrt(2.0 * n) / eta)
    )
    # exponent = 1310 * E * s * rho^{-2} * ln(1/rho), rho = 10**(-log10_tilde_inv)
    log10_exponent = (
        math.log10(1310.0 * E * s)
        + 2.0 * log10_tilde_inv
        + math.log10(math.log(10.0) * log10_tilde_inv)
    )
    log10_term = math.log10((1.0 + delta_rho ** -1) / (10.0 ** (-log10_tilde_inv))) if log10_tilde_inv < 300 else (
        math.log10(1.0 + delta_rho ** -1) + log10_tilde_inv
    )
    pref = 4.0 * C0 * (2 * n_eq + n_ineq) ** 3 * n ** 2 * d ** 6 * kappa ** 7
    out = _log10_bound_summary(math.log10(pref), log10_exponent, log10_term)
    out.update({
        "K": K,
        "log10_rho_tilde_inv": log10_tilde_inv,
        "rho_tilde_inv": 10.0 ** log10_tilde_inv if log10_tilde_inv < 300 else float("inf"),
    })
    return out


def corollary_1_2_bound(
    n: int,
    n_eq: int,
    n_ineq: int,
    d: int,
    C: float,
    alpha: float,
    beta: float,
    theta: float,
    E: float,
    kappa: float,
    delta_rho_star: float,
    C0: float = 1.0,
) -> Dict[str, float]:
    """Evaluate the explicit bound of Corollary 1.2, eq. (1.6)-(1.7).

    Uses the worst-case minimizer count ``s_max = 2^{|I|} d^{2n}`` and the
    separation bound of Lemma B.2.
    """
    log10_smax = n_ineq * math.log10(2.0) + 2.0 * n * math.log10(d)
    s_max = 2 ** n_ineq * d ** (2 * n)
    K = _K_constant(n, d, n_eq, n_ineq)
    K2 = float(minimizer_separation_constant(n, d, n_eq, n_ineq))
    # rho_*^{-1} = K * s^7 * (2 s^2 sqrt(2n) K2)^{4s-2} * (C/(a b t))^{48s-12}
    log10_rho_inv = (
        math.log10(K)
        + 7.0 * log10_smax
        + (4 * s_max - 2) * math.log10(2.0 * s_max ** 2 * math.sqrt(2.0 * n) * K2)
        + (48 * s_max - 12) * math.log10(C / (alpha * beta * theta))
    )
    # exponent = 1310 * E * s_max * rho^{-2} * ln(1/rho)
    log10_exponent = (
        math.log10(1310.0 * E)
        + log10_smax
        + 2.0 * log10_rho_inv
        + math.log10(math.log(10.0) * log10_rho_inv)
    )
    log10_term = math.log10(1.0 + delta_rho_star ** -1) + log10_rho_inv
    pref = 4.0 * C0 * (2 * n_eq + n_ineq) ** 3 * n ** 2 * d ** 6 * kappa ** 7
    out = _log10_bound_summary(math.log10(pref), log10_exponent, log10_term)
    out.update({
        "K": K,
        "K2": K2,
        "s_max": s_max,
        "log10_s_max": log10_smax,
        "log10_rho_star_inv": log10_rho_inv,
    })
    return out
