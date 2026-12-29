===================================================
Residual-Certificate Order Reduction (Opt-in)
===================================================

This chapter documents an opt-in path that lets the SOS engine attempt to
certify exactness with a smaller matrix-SOS SDP than the requested scalar
relaxation order. It implements the constructive residual-polynomial and
positive-definite matrix representation of L. Huang, *Quantitative bounds on
the exact relaxation order of the Sum-of-Squares hierarchy*
(`arXiv:2612.20930 <https://arxiv.org/abs/2612.20930>`__, 2026).

The feature is **disabled by default**. Enable it explicitly through
:class:`RelaxationConfig`:

.. code-block:: python

   from Irene.grouprings import CommutativeSemigroup, SemigroupAlgebra
   from Irene.program import OptimizationProblem
   from Irene.relaxation_api import RelaxationEngine
   from Irene.relaxations import RelaxationConfig

   sg = CommutativeSemigroup(["x", "y"])
   sga = SemigroupAlgebra(sg)
   x, y = sga["x"], sga["y"]

   # min 0.5*(x^2+y^2) + x  s.t.  x >= 0, 1 - x^2 - y^2 >= 0
   prog = OptimizationProblem(sga)
   prog.set_objective(0.5 * (x**2 + y**2) + x)
   prog.add_constraints([x, 1 - x**2 - y**2])

   config = RelaxationConfig(residual_reduction=True)   # default False
   engine = RelaxationEngine(prog, order=7, solver="clarabel", config=config)
   result = engine.solve("sos", order=7)

   print(result.value)                              # certified optimum: 0.0
   print(result.solver_info["effective_order"])     # 6
   print(result.solver_info["matrix_degree"])       # 5 < requested order 7

How it works
============

When ``residual_reduction=True``, ``RelaxationEngine.solve("sos", order=k)``
first attempts
:func:`Irene.residual_reduction.certify_with_residual` before building the
order-``k`` scalar SDP:

1. **Probe relaxation.** A cheap low-order relaxation (order 1, then order 2 if
   needed) is solved and candidate minimizers are extracted from the moment
   matrix.
2. **Exact KKT check.** Candidate points and floating-point coefficients are
   rationalized, the KKT system is solved exactly, and the quantitative
   optimality parameters :math:`(\alpha,\beta,\theta,M)` are computed by
   :func:`Irene.residual_certificate.optimality_parameters` (LICQ, strict
   complementarity and the second-order sufficient condition are required).
3. **Residual construction.** The local/global residual polynomials and the
   matrix representation of Sections 3--4 of the paper are built:

   .. math::

      r = f - f_{\min} - \omega^2 \sum_{j\in\mathcal I} q_j^2 c_j
          - \sum_{j\in\mathcal E} \psi_j c_j,
      \qquad r = v^{\mathsf T} A v,
      \qquad H = A + \tau_H\bigl(\|v\|^2 I_n - v v^{\mathsf T}\bigr).

4. **Matrix-SOS certificate.** :func:`Irene.matrix_sos.matrix_sos_margin`
   solves the CVXPY SDP maximizing :math:`\mu` subject to

   .. math::

      H(x) - \mu I = S_0(x) + \sum_{j\in\mathcal I} c_j(x) S_j(x)
                     + \sum_{j\in\mathcal E} c_j(x) S_j(x),

   with SOS matrix blocks at matrix degree :math:`t` (``deg S_0 <= 2t`` and
   ``deg(c_j S_j) <= 2t``).
5. **Accept or fall back.** The induced scalar SOS certificate order is

   .. math::

      k_{\mathrm{eff}} = \max\Bigl\{\deg v,\; t+\deg v,\;
      \max_{j:\,q_j\ne 0}\bigl(\deg(\omega q_j) + \lceil \deg c_j/2\rceil\bigr)\Bigr\}.

   If ``t < requested_order`` and ``k_eff <= requested_order``, the certified
   exact value is returned and the order-``k`` scalar SDP is skipped. Otherwise
   the engine runs the standard relaxation and records the reason in
   ``solver_info["residual_reduction_message"]``.

Diagnostics
===========

On success, ``result.solver_info`` contains:

- ``residual_certificate=True`` and ``reduced_order=True``
- ``requested_order``, ``effective_order``, ``matrix_degree``
- ``probe_order`` and the matrix-SDP solver name

``result.certificate`` is a dictionary with the exact rational minimizers and
multipliers, the residual polynomials ``r``, ``s1``, ``omega``, ``q``, the
vector ``v``, matrices ``A`` and ``H``, the chosen ``tau_H`` and ``mu``, the
matrix-SDP coefficient residual, and the optimality parameters.

On fallback, the standard SOS result is returned with
``solver_info["residual_reduction_attempted"] = True`` and a diagnostic string
in ``solver_info["residual_reduction_message"]``.  The fallback never changes
the value of the standard relaxation; it only records why the reduction was not
used.

Stand-alone API
===============

The building blocks can be used independently of the engine:

- ``Irene.residual_certificate``: ``optimality_parameters``, ``local_residual``,
  ``global_residual``, ``hermite_interpolation``, ``matrix_representation``,
  ``positive_definite_correction``, ``derivative_bounds``,
  ``minimizer_count_bound``, ``minimizer_separation_constant``,
  ``theorem_1_1_bound``, ``corollary_1_2_bound``.
- ``Irene.matrix_sos``: ``matrix_sos_margin(F, ineqs, eqs, gens, degree)``.
- ``Irene.residual_reduction``: ``certify_with_residual(prog, requested_order)``
  and the ``ResidualReductionResult`` dataclass.

Measured behavior
=================

All numbers below were produced by the test suite and the runs recorded in
``tests/test_residual_reduction.py`` (Clarabel matrix-SOS solver):

.. list-table::
   :header-rows: 1

   * - Instance
     - Requested order
     - Outcome
   * - Example 4.4 (2 variables, two interior minimizers)
     - 4
     - ``matrix_degree=2``, ``effective_order=4``, value ``0.0``, ``mu=0.188``
   * - 3-variable extension of Example 4.4
     - 5
     - ``matrix_degree=2``, ``effective_order=4``, PSD dimension 42
   * - Sheared Example 4.4 (coincident first coordinates)
     - 4
     - coordinate permutation applied; ``matrix_degree=2``, ``effective_order=4``
   * - ``min 0.5(x^2+y^2)+x`` with active ``x >= 0`` and ball constraint
     - 7
     - active multiplier ``[1,0]``, ``rho=1.5``, ``matrix_degree=5``, ``effective_order=6``, ``mu=0.5``
   * - ``min -3x-4y`` on the unit ball (boundary optimum)
     - 4
     - localization degree budget exceeded; falls back to standard relaxation, value ``-5.0``

Soundness and limitations
=========================

- The certificate identity
  :math:`f - f_{\min} = v^{\mathsf T} H v + \omega^2 \sum q_j^2 c_j`
  is checked symbolically during construction, and the matrix-SOS equality is
  accepted only when its coefficient residual is below ``1e-6``.  The scalar
  SOS certificate follows because :math:`v^{\mathsf T} S_j v` is SOS whenever
  :math:`S_j` is an SOS matrix.
- Semigroup-algebra coefficients are stored as floats and candidate minimizers
  come from a numerical probe; both are rationalized (coefficient tolerance
  ``1e-9``, point tolerance ``1e-3``).  The returned certificate is exact for
  the rationalized instance.
- The path requires exact rational KKT minimizers satisfying LICQ, strict
  complementarity and SOSC.  Quotient relations are not supported, and the
  construction follows the paper's unit-ball scaling convention.
- A residual certificate of order :math:`k_{\mathrm{eff}}` proves
  :math:`k_{\mathrm{cert}} \le k_{\mathrm{eff}}`; it cannot be smaller than the
  true minimal exact order.  Its practical benefit is replacing the requested
  higher-order scalar SDP with a smaller matrix-SOS SDP at degree
  :math:`t = k_{\mathrm{eff}} - \deg v` and producing an explicit symbolic
  certificate.
- If the localization factor drives the residual degree above the requested
  order (common for active constraints with large :math:`\tau`), the path
  aborts quickly and falls back to the standard relaxation.

See :doc:`references` for the bibliographic entry.
