# Changelog

All notable changes to Irene are documented here.
Versioning follows [Semantic Versioning](https://semver.org/).

## [1.6.0] — 2026-12-31

### Added

- `Irene.sparse_moment.solve_sparse_real_roots` / `randomized_single_root`: when `A` is omitted it is now inferred from the union of nonzero support exponents over the sorted ambient variables (with the torus caveat documented: inferred `R[A]` may be smaller than the ambient ring). Added `examples/benchmark_sparse_moment.py` comparing sparse vs dense moment SDP dimensions and solve times for paper families A1/A2/A3 (plots saved under `/home/mehdi/Code/Python/Plots/`), plus the `doc/examples.rst` sparse-moment entry and tests for multivar inference and the torus caveat.
- `Irene.sparse_moment.randomized_single_root`: Algorithm 2 of Baumbach & Bender (arXiv:2609.33313) — randomized single real toric root via a Gaussian objective on `R[A]_{2s}`, rank-one moment test over `max{D, rho_A} <= k <= floor(t/2)`, maximal-ideal generators, BWE diagnostics, and infeasibility handling; exported as `RandomizedSingleRootResult` / `randomized_single_root`. Tests added in `Irene/tests/test_sparse_moment.py` (5 seeds on `x^3-x`, `s=2`, reproducibility, maximal ideal, no-real-root case, input validation). Docs updated in `doc/sparse_moment.rst`.
- `Irene.residual_certificate`: constructive residual-polynomial certificates for exact SOS relaxations (Huang, arXiv:2612.20930). Provides KKT optimality parameters (`optimality_parameters`), Hermite interpolation, local/global residual polynomials (`local_residual`, `global_residual`), the positive-definite matrix representation `r = v^T H v` (`matrix_representation`, `positive_definite_correction`), Lemma A.1 derivative bounds, Appendix B minimizer count/separation bounds, and log-space evaluators for the explicit order bounds of Theorem 1.1 / Corollary 1.2. Validated against the paper's Examples 3.4 and 4.4 in `tests/test_residual_certificate.py`.
- `Irene.matrix_sos` and `Irene.residual_reduction`: opt-in residual-certificate order reduction, enabled by `RelaxationConfig(residual_reduction=True)` (default `False`). The engine extracts candidate minimizers from a low-order probe relaxation, rationalizes coefficients/points, verifies exact KKT/optimality parameters, builds the residual `r` and matrix factor `H`, and solves a matrix-SOS SDP (`matrix_sos_margin`) for `H - mu I` in the matrix quadratic module. On success it returns the certified exact value with `solver_info["matrix_degree"] < order` and `solver_info["effective_order"] <= order` without building the higher-order scalar SDP; on failure it falls back to the standard relaxation. Includes a degree-budget guard that aborts before expanding localization factors when they exceed the requested order, coordinate-permutation handling for colliding minimizer projections, and a `rho` candidate search. Covered by `tests/test_residual_reduction.py`, including the active-constraint boundary problem `min 0.5(x^2+y^2)+x` s.t. `x>=0, 1-x^2-y^2>=0` (requested order 7 -> matrix degree 5, effective order 6), a 3-variable two-minimizer extension, a sheared coordinate-reordering instance, and a boundary optimum that falls back cleanly.

### Changed

- `requires-python` corrected from `>=3.10` to `>=3.11`, and the `Python :: 3.10` classifier dropped. The pinned `cvxpy==1.9.2` declares `Requires-Python >=3.11`, so 3.10 was never installable; `CONTRIBUTING.md` and the CI matrix already stated 3.11+.

### Fixed

- `SDPRelaxations.AddConstraint` (inherited by `DSDPRelaxations`) now raises `TypeError` for non-relational arguments instead of silently dropping them and solving an unconstrained SDP. Bare polynomials must be passed as `expr >= 0`; equalities must use `sympy.Eq(expr, 0)` (not `expr == 0`, which is a bool) or quotient `relations=[...]`. Direct-constructor tests were updated to relational constraints and strengthened (`tests/test_relaxations.py`), and existing bare-polynomial call sites in `Irene/nonpopsdp.py`, `dsdp_ade_demo_tractable.py`, `benchmarks/archive/benchmark_backends.py`, and `run_phase_c_benchmark.py` were corrected.
- `SymbolicEngine.reduced` now propagates the Gröbner basis monomial order (or an explicit `order=` argument) to `sympy.reduced` instead of falling back to lex. Previously, with `SDPRelaxations.SetMonoOrd("grlex" | "grevlex")`, ideal members could reduce to a nonzero remainder (e.g. `(x+2y)(xy-1)` in `<x²-y³, xy-1>` reduced to `-x+y⁴`), corrupting quotient-reduced bases. Regression tests added in `tests/test_relaxations.py` and `Irene/tests/test_symbolic_engine.py`.

## [1.5.1] — 2026-12-03

Metadata and documentation release. No changes to the optimization code paths.

### Added

- `Irene.__version__`, read from installed distribution metadata (`importlib.metadata`), with a source-tree fallback.
- `CODE_OF_CONDUCT.md` (Contributor Covenant 2.1), `SUPPORT.md`, `AI_POLICY.md`.
- Issue templates (bug report, feature request) and a pull-request template.
- README sections for citation, project history, support, and contributing.

### Changed

- PyPI classifiers added to `pyproject.toml` (development status, audience, Python versions, topics).
- Package description no longer describes the current line as a "modernized rewrite"; it states what the package does.

## [1.5.0] — 2026-10-12

### Fixed

- **Newton-polytope over-pruning in relaxation bases** (decision #5): the pruner could silently drop monomials required for certification, producing invalid relaxations on some inputs. It now returns a certified-safe basis and falls back to the unpruned basis when no safe reduction is available. Verified: P3 values at orders 1–3 are finite and equal to baseline for Motzkin, Choi–Lam, and Robinson; full test suite passes (274 passed, 2 skipped, 1 xpassed).
- **Silent fallback in `newton_polytope()`**: non-ring inputs previously triggered an implicit fallback to the unpruned basis. The API now raises `TypeError`/`ValueError` with a clear message; internal pipeline call sites (which pass ring elements) are unaffected, and all benchmark cells remain byte-identical before/after the change.

### Changed

- Documentation examples in ``relaxation_api.rst`` and ``newton_polytope.rst`` were rewritten against measured output from the current code: estimated/fabricated numbers removed, and every documented value is now pinned by regression fixtures (``tests/test_documented_examples.py``) so CI fails if a documented number drifts.
- Lasserre citations corrected to Crossref-verified entries: *Convergent SDP-relaxations in polynomial optimization with sparsity*, SIAM J. Optim. 17(3), 822–843 (2006, DOI `10.1137/05064504x`); and *Global optimization with polynomials and the problem of moments*, SIAM J. Optim. 11(3), 796–817 (2001).

## [1.4.0]

Last release published to PyPI — see <https://pypi.org/project/Irene/> for the project page.
No detailed changelog was maintained before this file; refer to git history for changes up to 1.4.0.
