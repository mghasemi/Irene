============================
Examples and Validation
============================

This chapter lists runnable entry points that exercise the three method families.
All example scripts live in the ``examples/`` directory at the repository root
(except the benchmark runners, which live in ``benchmarks/``).

Recommended Example Sequence
=============================

1. ``examples/Rosenbrock.py`` — SDP hierarchy on a classic benchmark.
2. ``examples/GPExample.py`` — geometric relaxation flow via GP.
3. ``examples/SONCExample.py`` and ``examples/SONCExample33.py`` — SONC circuit-polynomial relaxations.

API Quick Reference
===================

.. csv-table::
   :header: "Script", "Primary classes", "Solver dependency"

   "``examples/Rosenbrock.py``", "``SDPRelaxations``", "CVXPY/CLARABEL (default) or CVXOPT"
   "``examples/GPExample.py``", "``OptimizationProblem``, ``GPRelaxations``", "GP solver backend"
   "``examples/SONCExample.py``", "``OptimizationProblem``, ``SONCRelaxations``", "GP solver backend"
   "``examples/SONCExample33.py``", "``OptimizationProblem``, ``SONCRelaxations``", "GP solver backend"

SDP Example
===========

Run from the repository root with the virtual environment activated::

    source .venv/bin/activate
    python examples/Rosenbrock.py

Expected behavior:

1. Initializes an ``SDPRelaxations`` object with semigroup-algebra expressions.
2. Solves an SDP lower-bound problem via the selected solver (CLARABEL by default).
3. Prints solver summary, objective values, and timing information.

Geometric Programming Example
==============================

Run::

    python examples/GPExample.py

Expected behavior:

1. Builds an ``OptimizationProblem`` from semigroup-algebra expressions.
2. Constructs a ``GPRelaxations`` model with transformation matrix :math:`H`.
3. Prints transformation matrix information and GP solution details.

SONC Examples
=============

Run::

    python examples/SONCExample.py
    python examples/SONCExample33.py

Expected behavior:

1. Builds constrained SONC models from semigroup-algebra expressions.
2. Prints a certified lower bound when the solver succeeds.
3. Reports runtime and solver status if GP solving is unavailable in the current environment.

Example 3.3 Traceability
========================

The script ``examples/SONCExample33.py`` is aligned with the Section 3.3 benchmark
used in the repository and is paired with checks in ``tests/test_sonc_section3.py``.

Benchmark Gallery System
========================

Irene includes a gallery-based benchmark runner for systematic comparison
across relaxation families:

* ``benchmarks/gallery.yaml`` — YAML configuration defining problem sets, parameters, and solver options.
* ``benchmarks/run_gallery.py`` — Entry point that loads the gallery config and runs all configured benchmarks.

Run::

    python benchmarks/run_gallery.py

This exercises SDP, GP, SONC, and SOSONC relaxations on a curated set of problems
and writes structured results to ``benchmarks/results/``.

Backend Comparison Benchmark
============================

The cross-backend benchmark (SymEngine vs SymPy) has been archived to
``benchmarks/archive/`` since the rewrite branch was merged into master.
The gallery runner remains the primary benchmark entry point::

    python benchmarks/run_gallery.py

Additional Examples
===================

The following scripts exercise mean polynomial forms, separating polynomials,
and other specialized relaxation techniques:

* ``examples/pqforms.py`` — Power-mean form certificates for nonnegativity.
* ``examples/SOSONCSchickSeparating.py`` — Schick's SOS+SONC separating example.
* ``examples/Rosenbrock.py``, ``examples/Giunta.py``, ``examples/Parsopoulos.py`` — Classic benchmark problems.
* ``examples/McCormick.py`` — McCormick relaxation on non-convex objective.

Sparse Moment Method Examples
=============================

The sparse moment method (Baumbach & Bender, arXiv:2609.33313) computes real
points of sparse polynomial systems in a semigroup algebra ``R[A]``.

.. code-block:: python

   import sympy as sp
   from Irene.sparse_moment import solve_sparse_real_roots, randomized_single_root

   x, y = sp.symbols("x y")

   # Explicit A: x^4 - 5x^2 + 4 in R[x^2, x^3]
   out = solve_sparse_real_roots([x**4 - 5*x**2 + 4], A=[(2, 0), (3, 0)])
   print(sorted(v["z1"] for v in out.roots))    # [-2.0, -1.0, 1.0, 2.0]

   # A omitted: inferred from the union of nonzero support exponents.
   out2 = solve_sparse_real_roots([x*y - 1, x - y])
   print(len(out2.roots))                       # 2 roots in z = (y, x, x*y)

   single = randomized_single_root([x**3 - x], A=[(1,)], s=1, seed=1)
   print(single.root, single.bwe)               # {'z1': -1.0} 0.0

Torus caveat: when ``A`` is inferred from supports, ``R[A]`` may be smaller
than the ambient polynomial ring (e.g. ``x**2 - 1`` infers ``A=((2,),)`` and
returns the toric point ``z1 = x**2 = 1``, not the two ambient roots
``x = ±1``). Pass ``A`` explicitly when ambient roots are required.

Validation and benchmark commands::

    python examples/verify_article_examples.py
    python examples/benchmark_sparse_moment.py --quick

The benchmark compares sparse vs dense moment SDP dimensions and solve times
for families A1/A2/A3 and writes plots to ``/home/mehdi/Code/Python/Plots/``
(``sparse_moment_sdp_dimensions.png``, ``sparse_moment_solve_times.png``).

Regression Validation
=====================

Run the test suite from the repository root with the virtual environment activated::

    source .venv/bin/activate
    python -m pytest Irene/tests/ tests/ -q

This is the recommended consistency check after modifying optimization modules
or documentation examples. Individual test files can be run separately, e.g.::

    python -m pytest tests/test_sosonc.py -v

Python snippets by task
=======================

Each block below is complete and runnable against the installed package; the printed output shown is
what the current release produces.

**Reduce the relaxation basis with the Newton polytope.** The Motzkin polynomial at degree 6 needs 28
monomials; structure-aware pruning keeps 10.

.. code-block:: python

   from Irene.grouprings import CommutativeSemigroup, SemigroupAlgebra
   from Irene.newton_polytope import prune_basis_from_polys

   sg = CommutativeSemigroup(["x", "y"])
   sga = SemigroupAlgebra(sg)
   x, y = sga["x"], sga["y"]

   motzkin = x**4 * y**2 + x**2 * y**4 + 1 - 3 * x**2 * y**2

   pruner = prune_basis_from_polys([motzkin], num_vars=2, max_degree=6)
   print(pruner.full_basis_size, "->", pruner.pruned_basis_size)

Output::

   28 -> 10

**Detect correlative sparsity before building an SDP.** Polynomials whose supports fall into
disconnected variable groups admit a block-diagonal relaxation.

.. code-block:: python

   from Irene.grouprings import CommutativeSemigroup, SemigroupAlgebra
   from Irene.sparsity import detect_sparsity_from_polys

   sg = CommutativeSemigroup(["x", "y"])
   sga = SemigroupAlgebra(sg)
   x, y = sga["x"], sga["y"]

   motzkin = x**4 * y**2 + x**2 * y**4 + 1 - 3 * x**2 * y**2
   disk = 1 - x**2 - y**2

   sp = detect_sparsity_from_polys([motzkin, disk], num_vars=2)
   print("is_sparse:", sp.is_sparse, "| components:", sp.components)
   print(sp.summary())

Output::

   is_sparse: True | components: [[0], [1]]
   {'num_vars': 2, 'num_components': 2, 'is_sparse': True, 'component_sizes': [1, 1], 'components': [[0], [1]], 'edges': 0}

