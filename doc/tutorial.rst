============================
Tutorial: install to a bound
============================

This page walks through Irene end to end: install it, build a constrained polynomial problem,
compute a certified lower bound, and read the result. Two complete examples follow — one through the
SONC (circuit-polynomial) relaxation, one through the moment/SOS hierarchy — plus the failure modes
you will actually meet.

Installation
============

::

   pip install irene

Add the solver extras if you want the conic backends used by the SDP examples::

   pip install "irene[solvers]"
   pip install "irene[symengine]"     # optional, faster symbolic backend

Check what you have::

   python -c "import Irene; print(Irene.__version__)"

Problem 1 — a SONC bound
========================

We minimise :math:`f = 1 + 2x^2y^4 + \tfrac12 x^3y^2` subject to
:math:`\tfrac13 - x^6y^2 \ge 0`. This is Section 3, Example 3.3 of the SONC paper, whose answer can
be checked by hand.

The modern interface takes a ``SemigroupAlgebra``, its generators, and constraints as **ring
elements meaning “this expression is non-negative”** (``g >= 0``; not ``g <= 0``).

.. code-block:: python

   from Irene.grouprings import CommutativeSemigroup, SemigroupAlgebra
   from Irene.program import OptimizationProblem
   from Irene.sonc import SONCRelaxations

   S = CommutativeSemigroup(["x", "y"])
   SA = SemigroupAlgebra(S)
   x, y = SA["x"], SA["y"]

   f = 1 + 2 * x**2 * y**4 + 0.5 * x**3 * y**2
   g1 = (1.0 / 3.0) - x**6 * y**2          # means g1 >= 0

   problem = OptimizationProblem(SA)
   problem.set_objective(f)
   problem.add_constraints([g1])

   bound = SONCRelaxations(problem, verbosity=0).solve()
   print(f"SONC lower bound: {bound:.6f}")

Output::

   SONC lower bound: 0.938438

The last digits move by ~1e-8 between runs (solver tolerance, not model error). Treat any bound as
“approximately this value” unless you fix solver tolerances explicitly.

Problem 2 — an SOS bound through the moment hierarchy
=====================================================

Now minimise :math:`x` on :math:`[-1, 1]`, whose exact answer is :math:`-1`. This uses the
``SDPRelaxations`` interface, which predates the ring-element API: variables are SymPy symbols and each
constraint is passed as an explicit comparison.

.. code-block:: python

   from sympy import Symbol
   from Irene import SDPRelaxations

   x = Symbol("x")

   Rlx = SDPRelaxations([x])
   Rlx.SetObjective(x)
   Rlx.AddConstraint(1 - x**2 >= 0)        # x in [-1, 1]
   Rlx.Parallel = False
   Rlx.SetSDPSolver("cvxopt")
   Rlx.InitSDP()
   Rlx.Minimize()

   print(f"status: {Rlx.Solution.Status}")
   print(f"primal: {float(Rlx.Solution.Primal):.6f}")

Output (the solver's convergence log is printed first, then)::

   status: Optimal
   primal: -1.000000

What the two interfaces mean by “constraint”
============================================

==========================  ==========================================
Interface                   How a constraint is written
==========================  ==========================================
``OptimizationProblem``     a ring element, understood as ``>= 0``
``SDPRelaxations``          an explicit comparison: ``expr >= 0``
``SONCRelaxations``         consumes an ``OptimizationProblem``
==========================  ==========================================

Mixing the conventions is the most common source of a nonsensical bound: a constraint written in the
wrong direction inverts the feasible set, and the relaxation happily returns a bound for a problem you
did not mean to ask.

On the legacy ``SDPRelaxations`` interface, a bare polynomial passed to ``AddConstraint`` now raises
``TypeError`` instead of being silently dropped: write ``expr >= 0`` for inequalities and
``sympy.Eq(expr, 0)`` for equalities (note that ``expr == 0`` evaluates to a Python bool in SymPy).
Equality relations that define the quotient algebra belong in ``relations=[...]``.

Reading the result, and what goes wrong
=======================================

- **``status``** — ``Optimal`` means the SDP was solved; it does **not** mean the bound is tight. A
  relaxation value is a lower bound (for a minimisation), and the gap to the true optimum can be
  non-zero at low order.
- **A stability warning** — Irene prints a warning when the moment matrix condition number exceeds
  a threshold. The number that follows is still what the solver returned, but on badly conditioned
  instances it can be far below the true optimum (a valid but vacuous bound). Raise the relaxation
  order, reduce the problem with ``RelaxationConfig``, or switch solver before trusting it.
- **Solver choice** — ``cvxopt`` is the default for ``SDPRelaxations``; ``clarabel`` is recommended in
  ``RelaxationEngine`` when structural feasibility matters. A solver reporting infeasible on a problem
  that is clearly feasible usually means the relaxation order is too low, not that the problem is
  infeasible.
- **Order** — ``order=t`` controls the hierarchy depth. Increasing it tightens the bound at the cost of
  a larger SDP; order 1–2 is enough to reproduce the examples in the literature, order 3+ is where
  conditioning starts to matter.

Where to go next
================

- ``doc/relaxation_api.rst`` — the unified ``RelaxationEngine`` when you want ``sos``, ``sonc`` and the
  hybrid methods on one problem.
- ``doc/examples.rst`` — the runnable scripts in ``examples/``, one per method family.
- ``doc/benchmarks.rst`` — the benchmark gallery and how to reproduce its numbers.
- ``doc/code.rst`` — API reference generated from the module docstrings.
