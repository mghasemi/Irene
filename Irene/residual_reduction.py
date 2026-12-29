"""Opt-in residual-certificate reduction of SOS relaxation order.

This module wires the constructive residual-polynomial machinery of
``Irene.residual_certificate`` (Huang, arXiv:2612.20930, Sections 3-4) into a
user-invoked certificate path:

1. A cheap probe relaxation at low order produces candidate minimizers.
2. The candidates are rationalized and checked to satisfy the KKT system
   exactly; the LICQ / strict-complementarity / SOSC parameters are computed.
3. The residual polynomial ``r``, localization factor ``omega``, polynomial
   vector ``v`` with zero set ``X*``, and matrix representation
   ``r = v^T A v`` are constructed symbolically.
4. A matrix-SOS SDP certifies ``H - mu I`` in the matrix quadratic module for
   ``H = A + tau (||v||^2 I - v v^T)``; this yields a scalar SOS certificate for
   ``f - f_min`` at effective order ``t + deg(v)`` (and the localization terms'
   order), where ``t`` is the matrix-SOS degree solved in Step 4.

If the certificate succeeds at a matrix degree ``t`` strictly below the
requested scalar order and the induced scalar certificate fits within the
requested order, the engine returns the certified exact value without building
the higher-order scalar SDP.  Otherwise the caller falls back to the standard
relaxation.  The path is enabled only through
``RelaxationConfig.residual_reduction = True`` (default ``False``).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import sympy as sp

from .matrix_sos import matrix_sos_margin
from .residual_certificate import (
    global_residual,
    matrix_representation,
    optimality_parameters,
    polynomial_degree,
    tau_from_parameters,
)


@dataclass
class ResidualReductionResult:
    """Outcome of :func:`certify_with_residual`."""

    success: bool = False
    value: Optional[float] = None
    requested_order: Optional[int] = None
    effective_order: Optional[int] = None
    matrix_degree: Optional[int] = None
    probe_order: Optional[int] = None
    minimizers: Optional[List[Tuple]] = None
    message: str = ""
    certificate: Dict[str, Any] = field(default_factory=dict)
    diagnostics: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Problem conversion and probe relaxation
# ---------------------------------------------------------------------------

def _rationalize_expr(expr, tol: float = 1e-9):
    """Replace floating-point coefficients by nearby exact rationals."""
    expr = sp.sympify(expr)
    floats = expr.atoms(sp.Float)
    if not floats:
        return expr
    subs = {
        fl: sp.nsimplify(float(fl), rational=True, tolerance=tol)
        for fl in floats
    }
    return sp.expand(expr.xreplace(subs))


def _problem_to_sympy(prog, coefficient_tol: float = 1e-9):
    """Extract SymPy objective and constraints from an OptimizationProblem.

    Semigroup-algebra coefficients are stored as floats.  The residual path
    needs exact KKT data, so floating-point coefficients are rationalized
    within ``coefficient_tol``; the resulting certificate is exact for the
    rationalized problem.
    """
    sga = prog.sga
    names = list(sga.gens)
    gens = [sp.Symbol(name) for name in names]
    sym_map = {name: sym for name, sym in zip(names, gens)}
    f = sp.expand(_rationalize_expr(prog.to_sympy(prog.objective, sym_map), coefficient_tol))
    constraints = []
    for c in prog.constraints:
        expr = _rationalize_expr(prog.to_sympy(c, sym_map), coefficient_tol)
        expr = sp.expand(expr)
        if sp.simplify(expr) != 0:
            constraints.append(expr)
    return gens, f, constraints


def _probe_points(prog, probe_order: int, solver: Optional[str]) -> List[Tuple[float, ...]]:
    """Solve a low-order relaxation and extract candidate minimizers."""
    from .relaxations import SDPRelaxations

    solver_candidates = []
    if solver:
        solver_candidates.append(solver)
    for s in ("CLARABEL", "cvxopt"):
        if s not in solver_candidates:
            solver_candidates.append(s)

    last_exc = None
    for s in solver_candidates:
        try:
            rlx = SDPRelaxations.from_problem(prog)
            rlx.MomentsOrd(probe_order)
            rlx.SetSDPSolver(s)
            rlx.InitSDP()
            val = rlx.Minimize()
            if rlx.Solution is None or str(rlx.Solution.Status) != "Optimal":
                continue
            rlx.Solution.ExtractSolution("LH")
            support = rlx.Solution.Support
            if not support:
                continue
            gens = list(prog.sga.gens)
            raw = []
            for item in support:
                dicts = list(item) if isinstance(item, (tuple, list)) else [item]
                vals = []
                found_all = True
                for name in gens:
                    found = None
                    for d in dicts:
                        if isinstance(d, dict):
                            for k, v in d.items():
                                kn = getattr(k, "name", str(k))
                                if kn == name:
                                    found = float(v)
                                    break
                        if found is not None:
                            break
                    if found is None:
                        found_all = False
                        break
                    vals.append(found)
                if found_all:
                    raw.append(tuple(vals))
            if raw:
                return raw
        except Exception as exc:  # try next solver
            last_exc = exc
            continue
    if last_exc is not None:
        raise last_exc
    return []


def _rationalize_points(points: Sequence[Sequence[float]], tol: float = 1e-3):
    """Snap floating candidate points to nearby rationals and deduplicate."""
    out: List[Tuple[sp.Rational, ...]] = []
    for p in points:
        rp = tuple(
            sp.nsimplify(float(v), rational=True, tolerance=tol) for v in p
        )
        if rp not in out:
            out.append(rp)
    out.sort(key=lambda p: tuple(float(v) for v in p))
    return out


def _ensure_distinct_first_coords(gens, points, f, constraints):
    """Reorder coordinates so the first coordinates of points are distinct."""
    s = len(points)
    n = len(gens)
    for idx in range(n):
        if len({p[idx] for p in points}) == s:
            if idx == 0:
                return gens, points, f, constraints
            order = [idx] + [k for k in range(n) if k != idx]
            new_gens = [gens[k] for k in order]
            new_points = [tuple(p[k] for k in order) for p in points]
            return new_gens, new_points, f, constraints
    return None


# ---------------------------------------------------------------------------
# Exact KKT and parameter helpers
# ---------------------------------------------------------------------------

def _kkt_data(f, constraints, gens, point):
    """Exact KKT multipliers and optimality parameters at a rational point."""
    subs = {g: sp.sympify(v) for g, v in zip(gens, point)}
    vals = [sp.simplify(c.subs(subs)) for c in constraints]
    for v in vals:
        if float(sp.N(v)) < -1e-9:
            return None
    active = [j for j, v in enumerate(vals) if sp.simplify(v) == 0]

    grads = [
        sp.Matrix([sp.diff(c, g) for g in gens]).subs(subs) for c in constraints
    ]
    gf = sp.Matrix([sp.diff(f, g) for g in gens]).subs(subs)
    lam = [sp.Integer(0)] * len(constraints)

    if active:
        G = sp.Matrix.hstack(*[grads[j] for j in active])
        try:
            sol, params = G.gauss_jordan_solve(gf)
        except Exception:
            return None
        if params:
            return None
        if sp.simplify(G * sol - gf) != sp.zeros(len(gens), 1):
            return None
        for idx, j in enumerate(active):
            lj = sp.simplify(sol[idx])
            if float(sp.N(lj)) < -1e-9:
                return None
            lam[j] = lj
    else:
        if sp.simplify(gf) != sp.zeros(len(gens), 1):
            return None

    residual = gf - sum(
        (lam[j] * grads[j] for j in range(len(constraints))),
        sp.zeros(len(gens), 1),
    )
    if sp.simplify(residual) != sp.zeros(len(gens), 1):
        return None

    pars = optimality_parameters(f, constraints, [], list(point), lam, gens)
    if not (pars["LICQ"] and pars["SC"] and pars["SOSC"]):
        return None
    if float(sp.N(pars["theta"])) <= 0 or float(sp.N(pars["beta"])) <= 0:
        return None
    return {
        "point": point,
        "multipliers": lam,
        "params": pars,
        "active": active,
    }


def _estimate_delta_rho(f, fmin, constraints, gens, points, rho, n_samples=1200, seed=0):
    """Heuristic conservative estimate of the separation gap Delta_rho."""
    rng = np.random.default_rng(seed)
    nv = len(gens)
    try:
        f_fn = sp.lambdify(gens, f, "numpy")
        c_fns = [sp.lambdify(gens, c, "numpy") for c in constraints]
        pts_np = np.array([[float(v) for v in p] for p in points], dtype=float)
    except Exception:
        return 1.0
    best = None
    for _ in range(n_samples):
        x = rng.uniform(-1.0, 1.0, size=nv)
        try:
            if any(float(cf(*x)) < -1e-9 for cf in c_fns):
                continue
            if pts_np.size:
                dmin = float(np.min(np.linalg.norm(pts_np - x, axis=1)))
                if dmin < rho:
                    continue
            val = float(f_fn(*x)) - float(fmin)
            if best is None or val < best:
                best = val
        except Exception:
            continue
    if best is None or best <= 0:
        return 1.0
    return max(1e-6, 0.5 * best)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

_TAU_GRID = (2.0, 1.0, 5.0, 10.0, 50.0, 100.0, 0.5, 0.1)


def certify_with_residual(
    prog,
    requested_order: int,
    solver: Optional[str] = None,
    probe_orders: Optional[Sequence[int]] = None,
) -> ResidualReductionResult:
    """Attempt a residual-certificate reduction for an OptimizationProblem.

    Parameters
    ----------
    prog : OptimizationProblem
        Problem with objective and inequality constraints (each constraint is a
        polynomial expression meaning ``>= 0``).
    requested_order : int
        Scalar SOS relaxation order the caller intended to solve.
    solver : str, optional
        Preferred solver for the probe relaxation / matrix-SOS SDP.
    probe_orders : sequence of int, optional
        Orders at which to extract candidate minimizers (default ``(1, 2)``,
        capped by ``requested_order``).

    Returns
    -------
    ResidualReductionResult
        ``success=True`` means a verified matrix-SOS certificate was found with
        ``matrix_degree < requested_order`` and ``effective_order <=
        requested_order``; the certified global minimum is ``value``.
    """
    t0 = time.time()
    diag: Dict[str, Any] = {}

    if requested_order is None or int(requested_order) < 1:
        return ResidualReductionResult(
            success=False,
            requested_order=requested_order,
            message="residual reduction requires a positive requested order",
        )

    if getattr(prog, "relations", None):
        return ResidualReductionResult(
            success=False,
            requested_order=requested_order,
            message="residual reduction does not support quotient relations yet",
        )

    try:
        gens, f, constraints = _problem_to_sympy(prog)
    except Exception as exc:
        return ResidualReductionResult(
            success=False,
            requested_order=requested_order,
            message=f"could not convert problem to SymPy: {exc}",
        )

    nvars = len(gens)
    if nvars == 0:
        return ResidualReductionResult(
            success=False,
            requested_order=requested_order,
            message="problem has no generators",
        )

    if probe_orders is None:
        probe_orders = [1, 2]
    orders: List[int] = []
    for o in probe_orders:
        oo = min(int(o), int(requested_order))
        if oo >= 1 and oo not in orders:
            orders.append(oo)

    last_message = "no candidate minimizers extracted"
    for probe_order in orders:
        try:
            raw_points = _probe_points(prog, probe_order, solver)
        except Exception as exc:
            last_message = f"probe relaxation order {probe_order} failed: {exc}"
            continue
        if not raw_points:
            last_message = f"probe relaxation order {probe_order} returned no support"
            continue

        points = _rationalize_points(raw_points)
        diag["probe_order"] = probe_order
        diag["raw_points"] = raw_points
        diag["rational_points"] = points

        ensured = _ensure_distinct_first_coords(gens, points, f, constraints)
        if ensured is None:
            last_message = "minimizers could not be separated by a coordinate projection"
            continue
        g_use, pts_use, f_use, cons_use = ensured

        kkt_list = []
        ok = True
        for p in pts_use:
            data = _kkt_data(f_use, cons_use, g_use, p)
            if data is None:
                ok = False
                break
            kkt_list.append(data)
        if not ok:
            last_message = "rationalized candidates failed exact KKT / LICQ-SC-SOSC checks"
            continue

        fvals = [
            sp.simplify(
                f_use.subs({g: sp.sympify(v) for g, v in zip(g_use, p)})
            )
            for p in pts_use
        ]
        if any(sp.simplify(fv - fvals[0]) != 0 for fv in fvals[1:]):
            last_message = "candidate minimizers do not share the same objective value"
            continue
        fmin = fvals[0]
        s = len(pts_use)

        alpha = min((d["params"]["alpha"] for d in kkt_list), key=lambda w: float(sp.N(w)))
        beta = min((d["params"]["beta"] for d in kkt_list), key=lambda w: float(sp.N(w)))
        theta = min((d["params"]["theta"] for d in kkt_list), key=lambda w: float(sp.N(w)))
        M = max((d["params"]["M"] for d in kkt_list), key=lambda w: float(sp.N(w)))
        tau = tau_from_parameters(M, theta, beta, alpha)

        if s >= 2:
            dists = []
            for i in range(s):
                for j in range(i + 1, s):
                    d2 = sum((pts_use[i][k] - pts_use[j][k]) ** 2 for k in range(nvars))
                    dists.append(float(sp.N(sp.sqrt(d2))))
            dmin = min(dists)
            base_rho = max(1e-4, 0.5 * dmin)
            raw_rhos = [base_rho, max(base_rho, 0.75 * dmin), max(base_rho, min(2.0, 1.25 * dmin))]
        else:
            raw_rhos = [0.5, 1.0, 1.5]
        rho_candidates: List[float] = []
        for r in raw_rhos:
            if r > 0 and all(abs(r - q) > 1e-12 for q in rho_candidates):
                rho_candidates.append(float(r))
        diag["rho_candidates"] = rho_candidates

        for rho in rho_candidates:
            delta_rho = _estimate_delta_rho(f_use, fmin, cons_use, g_use, pts_use, rho)
            diag["rho"] = rho
            diag["delta_rho"] = delta_rho

            try:
                res = global_residual(
                    f_use,
                    fmin,
                    cons_use,
                    [],
                    [list(p) for p in pts_use],
                    [d["multipliers"] for d in kkt_list],
                    tau,
                    rho,
                    delta_rho,
                    g_use,
                    max_residual_order=requested_order,
                )
            except Exception as exc:
                last_message = f"residual construction failed: {exc}"
                continue
            if res.get("skipped"):
                last_message = (
                    f"localization degree budget exceeded (N={res['N']}, "
                    f"deg(omega)={res['deg_omega']}, localization order={res['loc_order']}, "
                    f"estimated residual degree={res['deg_r_est']})"
                )
                continue

            try:
                mrep = matrix_representation(res["r"], [list(p) for p in pts_use], g_use)
            except Exception as exc:
                last_message = f"matrix representation failed: {exc}"
                continue

            v = mrep["v"]
            A = mrep["A"]
            deg_v = max(polynomial_degree(vj, g_use) for vj in v)
            deg_A = mrep["deg_A"]
            omega = res["omega"]
            deg_omega = polynomial_degree(omega, g_use) if sp.simplify(omega) != 0 else 0

            # Order contributed by the localization terms c_j (omega q_j)^2.
            k_terms = 0
            for c, qj in zip(cons_use, res["q"]):
                if sp.simplify(qj) != 0:
                    dc = polynomial_degree(c, g_use)
                    dq = polynomial_degree(qj, g_use)
                    k_terms = max(k_terms, deg_omega + dq + (dc + 1) // 2)

            if k_terms > requested_order:
                last_message = (
                    f"localization term order {k_terms} exceeds requested order "
                    f"{requested_order}"
                )
                continue

            v_sq = sum(vi ** 2 for vi in v)
            A = sp.Matrix(A)
            v_mat = sp.Matrix(v)
            H_deg_bound = max(deg_A, 2 * deg_v)
            t_min = (H_deg_bound + 1) // 2
            t_max = requested_order - deg_v
            if t_min > t_max:
                last_message = (
                    f"matrix degree budget exhausted (t_min={t_min}, t_max={t_max}, "
                    f"deg(v)={deg_v})"
                )
                continue

            for t in range(t_min, t_max + 1):
                for tau_h in _TAU_GRID:
                    H = sp.Matrix(
                        nvars,
                        nvars,
                        lambda i, j: sp.expand(
                            A[i, j] + tau_h * ((v_sq if i == j else sp.Integer(0)) - v[i] * v[j])
                        ),
                    )
                    ms = matrix_sos_margin(
                        H,
                        ineqs=cons_use,
                        eqs=[],
                        gens=g_use,
                        degree=t,
                        solver=solver,
                    )
                    if not ms.success:
                        last_message = ms.message
                        continue

                    k_eff = max(deg_v, t + deg_v, k_terms)
                    if k_eff > requested_order:
                        last_message = (
                            f"induced scalar certificate order {k_eff} exceeds requested "
                            f"order {requested_order}"
                        )
                        continue
                    if t >= requested_order:
                        last_message = "matrix degree does not reduce the requested order"
                        continue

                    return ResidualReductionResult(
                        success=True,
                        value=float(sp.N(fmin)),
                        requested_order=requested_order,
                        effective_order=int(k_eff),
                        matrix_degree=int(t),
                        probe_order=int(probe_order),
                        minimizers=[tuple(p) for p in pts_use],
                        message=(
                            f"residual certificate verified: matrix degree {t} < requested "
                            f"order {requested_order}, effective scalar order {k_eff}, "
                            f"mu={ms.mu:.3e}"
                        ),
                        certificate={
                            "f_min_exact": fmin,
                            "minimizers": [tuple(p) for p in pts_use],
                            "multipliers": [d["multipliers"] for d in kkt_list],
                            "residual": res["r"],
                            "s1": res["s1"],
                            "omega": res["omega"],
                            "q": res["q"],
                            "v": list(v),
                            "A": A,
                            "H": H,
                            "tau_H": tau_h,
                            "mu": ms.mu,
                            "matrix_degree": int(t),
                            "effective_order": int(k_eff),
                            "localization_term_order": int(k_terms),
                            "matrix_sdp_solver": ms.solver,
                            "matrix_sdp_residual": ms.residual,
                            "matrix_sdp_psd_dim": ms.psd_dim,
                            "probe_order": int(probe_order),
                            "rho": rho,
                            "delta_rho": delta_rho,
                            "alpha": alpha,
                            "beta": beta,
                            "theta": theta,
                            "M": M,
                            "tau": tau,
                        },
                        diagnostics=diag,
                    )
            last_message = last_message or "matrix SOS certificate not found within budget"

    return ResidualReductionResult(
        success=False,
        requested_order=requested_order,
        message=last_message,
        diagnostics=diag,
    )
