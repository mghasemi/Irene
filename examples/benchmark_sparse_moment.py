#!/usr/bin/env python3
"""Dense-vs-sparse moment SDP benchmark (Baumbach & Bender, Section 5.1).

Compares the sparse moment SDP (same ``SparseMomentSDP`` on the family's
semigroup algebra ``R[A]``) with the dense baseline (``A = D = {(1,0),(0,1)}``,
i.e. the full polynomial ring) on random two-equation systems supported on the
paper's families A1, A2 and A3:

    D  = {(1,0),(0,1)}                    (dense baseline)
    A1 = {(1,0),(0,1),(1,1)}              (affine bihomogeneous support)
    A2 = {(1,0),(1,1)}
    A3 = {(2,1),(1,1),(1,2)}

For each family and A-degree D we record the SDP dimensions (number of moment
variables, moment-matrix size, number of equality constraints) and, when the
solve succeeds, the solver wall time. Plots are written to
``/home/mehdi/Code/Python/Plots/`` by default (project plot convention).

Usage::

    python examples/benchmark_sparse_moment.py
    python examples/benchmark_sparse_moment.py --quick
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import sympy as sp

from Irene.sparse_moment import (SparseMomentSDP, ToricSetup, deg_A,
                                 moment_indices)

DENSE = ((1, 0), (0, 1))
FAMILIES = {
    "A1": ((1, 0), (0, 1), (1, 1)),
    "A2": ((1, 0), (1, 1)),
    "A3": ((2, 1), (1, 1), (1, 2)),
}
DEFAULT_DEGREES = {"A1": (2, 3, 4), "A2": (2, 3, 4), "A3": (2, 3)}
QUICK_DEGREES = {"A1": (2, 3), "A2": (2, 3), "A3": (2,)}
PLOTS_DIR = "/home/mehdi/Code/Python/Plots"
X, Y = sp.symbols("x y")


def _ambient_monomial(exp):
    return X ** int(exp[0]) * Y ** int(exp[1])


def sample_system(A, degree, seed):
    """Two random polynomials in R[A]_degree (deterministic per seed)."""
    monoms = list(moment_indices(A, degree)[0])
    rng = np.random.default_rng(seed)
    polys = []
    for _ in range(2):
        coeffs = rng.standard_normal(len(monoms))
        f = sp.Integer(0)
        for e, c in zip(monoms, coeffs):
            f += sp.Float(float(round(c, 8))) * _ambient_monomial(e)
        polys.append(sp.expand(f))
    return polys


def _sdp_dimensions(sdp):
    return {
        "vars": int(sdp.n_monomials_t),
        "matrix_dim": int(len(sdp.s_positions)),
        "equalities": int(sdp.h_count),
    }


def _solve_or_fail(sdp):
    t0 = time.perf_counter()
    try:
        res = sdp.solve()
        dt = time.perf_counter() - t0
        return {
            "status": res.status,
            "time": round(float(dt), 6),
            "rank": None if res.rank_Ms is None else int(res.rank_Ms),
        }
    except Exception as exc:  # solver failure is a benchmark datum
        return {
            "status": "Exception: %s" % type(exc).__name__,
            "time": round(float(time.perf_counter() - t0), 6),
            "rank": None,
            "error": str(exc)[:200],
        }


def run_benchmark(degrees, solve=True, seed=2026):
    rows = []
    for name, A in FAMILIES.items():
        rho = ToricSetup.from_exponents(A).rho_A
        for degree in degrees[name]:
            fs = sample_system(A, degree, seed + 100 * degree + sum(map(sum, A)))
            t_sparse = 2 * max(degree, rho)
            sparse_sdp = SparseMomentSDP(fs, A, t_sparse)
            # Dense baseline: full polynomial ring R[x,y] at the dense degree.
            D_dense = max(deg_A(f, DENSE) for f in fs)
            t_dense = 2 * D_dense
            dense_sdp = SparseMomentSDP(fs, DENSE, t_dense)
            row = {
                "family": name,
                "degree": int(degree),
                "rho_A": int(rho),
                "sparse_t": int(t_sparse),
                "dense_t": int(t_dense),
                "sparse": _sdp_dimensions(sparse_sdp),
                "dense": _sdp_dimensions(dense_sdp),
            }
            row["vars_ratio"] = round(row["sparse"]["vars"] / row["dense"]["vars"], 4)
            row["matrix_ratio"] = round(
                row["sparse"]["matrix_dim"] / row["dense"]["matrix_dim"], 4)
            if solve:
                row["sparse_solve"] = _solve_or_fail(sparse_sdp)
                # Skip dense solve for very large dense SDPs (A3 deg>=3 can be
                # 190+ variables); dimension comparison is still recorded.
                if row["dense"]["vars"] <= 160:
                    row["dense_solve"] = _solve_or_fail(dense_sdp)
                else:
                    row["dense_solve"] = {
                        "status": "skipped (large dense SDP)",
                        "time": None,
                        "rank": None,
                    }
            rows.append(row)

            print("%-2s D=%d  sparse[t=%2d vars=%3d mat=%2d eq=%3d]  "
                  "dense[t=%2d vars=%3d mat=%2d eq=%3d]  vars_ratio=%.3f"
                  % (name, degree, t_sparse, row["sparse"]["vars"],
                     row["sparse"]["matrix_dim"], row["sparse"]["equalities"],
                     t_dense, row["dense"]["vars"],
                     row["dense"]["matrix_dim"], row["dense"]["equalities"],
                     row["vars_ratio"]))
    return rows


def make_plots(rows, plots_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(plots_dir, exist_ok=True)
    labels = ["%s·%d" % (r["family"], r["degree"]) for r in rows]
    xpos = np.arange(len(rows))
    w = 0.38

    fig, ax = plt.subplots(figsize=(max(7, 1.1 * len(rows)), 4.2))
    ax.bar(xpos - w / 2, [r["sparse"]["vars"] for r in rows], w,
           label="sparse R[A]", color="#2b6cb0")
    ax.bar(xpos + w / 2, [r["dense"]["vars"] for r in rows], w,
           label="dense R[x,y]", color="#c53030")
    ax.set_yscale("log")
    ax.set_xticks(xpos)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylabel("number of SDP moment variables (log)")
    ax.set_title("Sparse vs dense moment SDP dimension (families A1/A2/A3)")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    dim_path = os.path.join(plots_dir, "sparse_moment_sdp_dimensions.png")
    fig.savefig(dim_path, dpi=150)
    plt.close(fig)

    time_rows = [r for r in rows
                 if r.get("sparse_solve", {}).get("time") is not None
                 and r.get("dense_solve", {}).get("time") is not None]
    time_path = None
    if time_rows:
        fig, ax = plt.subplots(figsize=(max(7, 1.1 * len(time_rows)), 4.2))
        xp = np.arange(len(time_rows))
        ax.bar(xp - w / 2, [r["sparse_solve"]["time"] for r in time_rows], w,
               label="sparse R[A]", color="#2b6cb0")
        ax.bar(xp + w / 2, [r["dense_solve"]["time"] for r in time_rows], w,
               label="dense R[x,y]", color="#c53030")
        ax.set_yscale("log")
        ax.set_xticks(xp)
        ax.set_xticklabels(["%s·%d" % (r["family"], r["degree"])
                            for r in time_rows], rotation=45, ha="right")
        ax.set_ylabel("solver time [s] (log)")
        ax.set_title("Sparse vs dense moment SDP solve time")
        ax.legend()
        ax.grid(True, axis="y", alpha=0.3)
        fig.tight_layout()
        time_path = os.path.join(plots_dir, "sparse_moment_solve_times.png")
        fig.savefig(time_path, dpi=150)
        plt.close(fig)

    return dim_path, time_path


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--quick", action="store_true",
                    help="use the smaller degree set (2,3; A3:2)")
    ap.add_argument("--no-solve", action="store_true",
                    help="build SDPs/dimensions only (no solver calls)")
    ap.add_argument("--plots-dir", default=PLOTS_DIR)
    ap.add_argument("--json", default=None,
                    help="path to write JSON results (default: plots-dir)")
    args = ap.parse_args()

    degrees = QUICK_DEGREES if args.quick else DEFAULT_DEGREES
    rows = run_benchmark(degrees, solve=not args.no_solve)
    if not any(r["sparse"]["vars"] < r["dense"]["vars"] for r in rows):
        raise SystemExit("benchmark did not observe any sparse dimension reduction")

    json_path = args.json or os.path.join(
        args.plots_dir, "sparse_moment_benchmark.json")
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    with open(json_path, "w") as fh:
        json.dump(rows, fh, indent=2)
    try:
        dim_path, time_path = make_plots(rows, args.plots_dir)
        print("saved:", dim_path)
        if time_path:
            print("saved:", time_path)
    except Exception as exc:
        print("plotting skipped:", type(exc).__name__, exc)
    print("saved:", json_path)


if __name__ == "__main__":
    main()
