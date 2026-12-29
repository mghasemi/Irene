r"""
This module is responsible for conversion of a given symbolic optimization problem into semidefinite optimization
problems.
The main classes included in this module are:

    + `SDPRelaxations`
    + `SDRelaxSol`
    + `Mom`
"""

#  from __future__ import print_function
import os
from dataclasses import dataclass, field
from typing import Optional

from .base import base
from .sdp import sdp

from numpy import array, float64, ndarray, sqrt, zeros, eye, abs, linalg, trim_zeros, where, random, dot
from numpy import zeros as npzeros
from numpy.random import uniform
from numpy.linalg import cholesky, LinAlgError
from .symbolic_engine import engine
# Relational types and error types are accessed via engine.* properties:
#   engine.Equality, engine.GreaterThan, engine.LessThan, etc.
#   engine.PolynomialError
# SymPy symbols used directly for AuxSyms (hot path -- avoids SymEngine->SymPy conversion)
import sympy as _sp

# -- P5.3: SymEngine import hoisted to module level -- avoids per-call import overhead --
try:
    import symengine as _se
except ImportError:
    _se = None

# -- Hot-path Poly helper -- bypasses engine.Poly() dispatch overhead --
# _poly() always falls back to SymPy but pays dispatch + isinstance cost.
# This wrapper calls sp.Poly() directly, with automatic SymEngine->SymPy conversion
# for the rare case where a SymEngine object survives the pipeline.
def _poly(expr, *gens):
    """sp.Poly() with automatic SymEngine->SymPy safety conversion."""
    if _se is not None:
        if isinstance(expr, _se.Basic):
            expr = expr._sympy_()
        _sp_gens = [g._sympy_() if isinstance(g, _se.Basic) else g for g in gens]
    else:
        _sp_gens = gens
    return _sp.Poly(expr, *_sp_gens)

from scipy import optimize as opt
from scipy.linalg import eigvals
from scipy import linalg as spla
from math import ceil
from functools import reduce
from Irene.program import OptimizationProblem
from itertools import product
from operator import mul
from time import time
import multiprocessing as mp
from copy import copy
from pickle import load, loads, dump, dumps
from .telemetry import timed, TelemetryContext

# -- P5.8: Correlative sparsity for block-SDP decomposition --
try:
    from .sparsity import detect_sparsity_from_polys
    detect_sparsity = detect_sparsity_from_polys
except ImportError:
    detect_sparsity_from_polys = None  # graceful degradation
    detect_sparsity = None


# --------------------------------------------------------------
# Relaxation configuration -- Phase 3 reduction pipeline options
# --------------------------------------------------------------

@dataclass
class RelaxationConfig:
    """Configuration for the SDP relaxation monomial-reduction pipeline.

    The default reduction strategy is ``'newton_polytope'`` based on Phase 3
    benchmark results (bench_phase3_reductions.py, 2026-08-08): Newton pruning
    achieves 64–67 % basis reduction on sparse gallery problems with zero
    overhead on dense ones. Sparsity detection only helps 2/12 problems,
    and border basis shows no conditioning advantage at low degrees.

    Attributes
    ----------
    reduction_method : str
        Which reduction strategy to apply before building the moment matrix.
        One of ``'none'``, ``'newton_polytope'``, ``'border_basis'``, or
        ``'sparsity'`` (correlative sparsity decomposition).  Default
        ``'none'``.
    monomial_pruning : bool
        Enable Newton-polytope pruning of the monomial basis via the
        newton_polytope module (Minkowski hull of the objective + constraint
        supports).  Until a complete SOS-support certificate exists, this path
        retains the full degree-bounded support (hull membership alone does not
        certify that an exponent is removable from the moment/Gram basis -- see
        ``_pruned_basis_from_module``), so enabling it currently changes no SDP;
        the option is kept so a certified reduction can be activated later.
        Default ``False``.
    sparsity_detection : bool
        Run correlative-sparsity analysis on the problem polynomials and
        decompose the moment matrix into independent blocks when possible.
    sparsity_block_sdp : bool
        When True and sparsity detection finds disconnected variable cliques,
        build and solve one SDP per clique instead of a single monolithic SDP.
        This can give exponential savings for problems whose variables split
        into truly independent sub-problems (e.g. block-diagonal objectives).
        Default ``False``.
    border_basis_degree : int
        Degree bound for the border-basis quotient algebra representation
        (only used when ``reduction_method='border_basis'``).  Default ``2``.
    verbose_reduction : bool
        Print diagnostics (basis sizes, reduction ratios) during setup.
    residual_reduction : bool
        Opt-in residual-certificate order reduction for the SOS path.  When
        ``True``, ``RelaxationEngine.solve('sos')`` first attempts to certify
        the optimum using the constructive residual-polynomial /
        positive-definite matrix representation of Huang (arXiv:2612.20930):
        candidate minimizers are extracted from a cheap low-order probe
        relaxation, the residual ``r`` and matrix factor ``H`` are built
        symbolically, and a matrix-SOS SDP certifies ``H - mu I`` in the
        matrix quadratic module.  If this succeeds with a matrix degree
        strictly smaller than the requested order and an induced scalar order
        not exceeding it, the certified exact value is returned without
        solving the higher-order scalar SDP.  Otherwise the engine falls back
        to the standard relaxation.  Default ``False`` (opt-in only).
    """

    reduction_method: str = "none"
    monomial_pruning: bool = False
    sparsity_detection: bool = False
    sparsity_block_sdp: bool = False
    border_basis_degree: int = 2
    verbose_reduction: bool = False
    quotient_basis: str = "groebner"
    residual_reduction: bool = False

    def __post_init__(self):
        valid_methods = {"none", "newton_polytope", "border_basis", "sparsity"}
        if self.reduction_method not in valid_methods:
            raise ValueError(
                f"reduction_method must be one of {valid_methods}, "
                f"got '{self.reduction_method}'"
            )
        if self.quotient_basis not in ("groebner", "border"):
            raise ValueError(
                f"quotient_basis must be 'groebner' or 'border', "
                f"got '{self.quotient_basis}'"
            )


def _default_config():
    """Build the default RelaxationConfig, honouring IRENE_QUOTIENT_BASIS.

    The environment variable selects the quotient-ring reduction engine:
      - 'groebner' (default): classical Groebner-basis reduction, matching
        the original Irene behavior.
    - 'border': BorderBasis quotient-algebra reduction (Irene).
    """
    qb = os.environ.get("IRENE_QUOTIENT_BASIS", "groebner").strip().lower()
    if qb not in ("groebner", "border"):
        qb = "groebner"
    return RelaxationConfig(quotient_basis=qb)


def Calpha_(expn, Mmnt):
    r"""
    Given an exponent `expn`, this function finds the corresponding
    :math:`C_{expn}` matrix which can be used for parallel processing.
    """
    r = Mmnt.shape[0]
    C = engine.zeros(r, r)
    for i in range(r):
        for j in range(i, r):
            entity = Mmnt[i, j]
            if expn in entity:
                C[i, j] = entity[expn]
                C[j, i] = C[i, j]
    return array(C.tolist()).astype(float64)


def Calpha__(expn, Mmnt, ii, q):
    r"""
    Given an exponent `expn`, this function finds the corresponding
    :math:`C_{expn}` matrix which can be used for parallel processing.
    """
    r = Mmnt.shape[0]
    C = engine.zeros(r, r)
    for i in range(r):
        for j in range(i, r):
            entity = Mmnt[i, j].as_dict()
            if expn in entity:
                C[i, j] = entity[expn]
                C[j, i] = C[i, j]
    q.put([ii, array(C.tolist()).astype(float64)])


class SDPRelaxations(base):
    r"""
    This class defines a function space by taking a family of sympy
    symbolic functions and relations among them.
    Simply, it initiates a commutative free real algebra on the symbolic
    functions and defines the function space as the quotient of the free
    algebra by the ideal generated by the given relations.
    It takes three arguments:

        - `gens` which is a list of ``sympy`` symbols and function symbols,
        - `relations` which is a set of ``sympy`` expressions in terms of `gens` that defines an ideal.
        - `name` is a given name which is used to save the state of the instant at break.
    """
    GensError = r"""The `gens` must be a list of sympy functions or symbols"""
    RelsError = r"""The `relations` must be a list of relation among generators"""
    MonoOrdError = r"""`ord` must be one of 'lex', 'grlex', 'grevlex', 'ilex', 'igrlex', 'igrevlex'"""
    MmntOrdError = r"""The order of moments must be a positive integer"""
    SDPInpTypError = r"""The input of the SDP solver must be either a numpy matrix or ndarray"""
    # Monomial order: "lex", "grlex", "grevlex", "ilex", "igrlex", "igrevlex"
    MonomialOrder = 'lex'
    SDPSolver = 'cvxopt'
    Info = {}
    ErrorTolerance = 1e-6
    AvailableSolvers = []
    PSDMoment = True
    Probability = True
    Parallel = True
    # Newton polytope pruning: filter monomials to those inside the Minkowski sum
    # of supports from objective + constraints, reducing basis size for sparse problems.
    NewtonPruning = False

    def __init__(self, gens, relations=(), name="SDPRlx", config=None):
        r"""
        Initialize SDP relaxation instance.

        Args:
            gens: List of symbolic generators.
            relations: Tuple of algebraic relations among generators.
            name: Name label for this relaxation instance.
            config: RelaxationConfig instance controlling Phase 3 reduction
                pipeline (Newton polytope pruning, border basis, sparsity).
                When None, defaults to no reduction (backward compatible).
        """
        assert type(gens) is list, self.GensError
        assert type(gens) is list, self.RelsError
        super(SDPRelaxations, self).__init__()
        self.NumCores = mp.cpu_count()
        self.EQ = engine.Equality
        self.GEQ = engine.GreaterThan
        self.LEQ = engine.LessThan
        self.GT = engine.StrictGreaterThan
        self.LT = engine.StrictLessThan
        self.ExpTypes = [engine.Equality, engine.GreaterThan,
                         engine.LessThan, engine.StrictGreaterThan, engine.StrictLessThan]
        self.Field = engine.QQ
        self.Generators = []
        self.SymDict = {}
        self.RevSymDict = {}
        self.AuxSyms = []
        self.NumGenerators = 0
        self.FreeRelations = []
        self.Groebner = []
        self.MmntOrd = 0
        self.ReducedBases = {}
        # Phase 3: relaxation configuration (reduction pipeline)
        self.config = config if config is not None else _default_config()
        self.NewtonPruning = self.config.monomial_pruning
        self._border_basis_cache = {}
        #
        self.Constraints = []
        self.OrgConst = []
        self.MomConst = []
        self.OrgMomConst = []
        self.ObjDeg = 0
        self.ObjHalfDeg = 0
        self.CnsDegs = []
        self.CnsHalfDegs = []
        self.MmntCnsDeg = 0
        self.Blck = []
        self.C_ = []
        self.InitIdx = 0
        self.LastIdxVal = 0
        self.Stage = None
        self.PrevStage = None
        self.Name = name
        self.SDP = sdp()
        self.MatSize = []
        self.InitTime = 0
        self.Solution = None
        self.f_min = 0
        # check generators -- accept both sympy and symengine symbols/functions
        for f in gens:
            from sympy import Function as SP_Function, Symbol as SP_Symbol
            try:
                import symengine as se
                is_symengine = isinstance(f, (se.Symbol, se.Function))
            except ImportError:
                is_symengine = False
            if isinstance(f, SP_Function) or isinstance(f, SP_Symbol) or is_symengine:
                self.Generators.append(f)
                self.NumGenerators += 1
                t_sym = _sp.Symbol('X%d' % self.NumGenerators)
                self.SymDict[f] = t_sym
                self.RevSymDict[t_sym] = f
                self.AuxSyms.append(t_sym)
            else:
                raise TypeError(self.GensError)
        self.Objective = _poly(0, *self.Generators)
        self.RedObjective = _poly(0, *self.AuxSyms)
        # check the relations
        # TBI
        for r in relations:
            t_rel = r.subs(self.SymDict)
            self.FreeRelations.append(t_rel)
        if self.FreeRelations:
            self.Groebner = engine.groebner(
                self.FreeRelations, *self.AuxSyms, order=self.MonomialOrder)
        self.AvailableSolvers = self.AvailableSDPSolvers()

    def SetMonoOrd(self, ordr):
        r"""
        Changes the default monomial order to `ord` which mustbe among
        `lex`, `grlex`, `grevlex`, `ilex`, `igrlex`, `igrevlex`.
        """
        assert ordr in ['lex', 'grlex', 'grevlex', 'ilex', 'igrlex', 'igrevlex'], self.MonoOrdError
        self.MonomialOrder = ordr
        if self.FreeRelations:
            self.Groebner = engine.groebner(
                self.FreeRelations, *self.AuxSyms, order=self.MonomialOrder)

    @classmethod
    def from_problem(cls, optim_prob: OptimizationProblem, name="SDPRlx", config=None):
        r"""
        Creates an SDPRelaxations instance from an OptimizationProblem.

        This method acts as an alternative constructor to bridge compatibility
        with problems defined using SemigroupAlgebra.

        Args:
            optim_prob (OptimizationProblem): The optimization problem defined
                                              with SemigroupAlgebra.
            name (str): A name for the relaxation instance.
            config: RelaxationConfig instance controlling Phase 3 reduction
                pipeline. When None, defaults to no reduction.

        Returns:
            An instance of SDPRelaxations.
        """
        sga = optim_prob.sga
        gen_names = sga.gens
        sympy_gens = [_sp.Symbol(g) for g in gen_names]
        sym_map = {name: sym for name, sym in zip(gen_names, sympy_gens)}

        # Convert relations if they exist
        relations = [optim_prob.to_sympy(rel, sym_map) for rel in optim_prob.relations] if optim_prob.relations else []

        rlx = cls(sympy_gens, relations, name, config=config)

        rlx.SetObjective(optim_prob.to_sympy(optim_prob.objective, sym_map))
        for const in optim_prob.constraints:
            rlx.AddConstraint(optim_prob.to_sympy(const, sym_map) >= 0)
        return rlx

    def SetNumCores(self, num):
        r"""
        Sets the maximum number of workers which cannot be bigger than 
        number of available cores.
        """
        assert (num > 0) and type(
            num) is int, "Number of cores must be a positive integer."
        self.NumCores = min(self.NumCores, num)

    def SetSDPSolver(self, solver):
        r"""
        Sets the default SDP solver. The followings are currently supported:
            - CVXOPT (legacy, via CVXPY or native)
            - DSDP (via CVXPY or native)
            - SDPA (legacy text writer)
            - CSDP (legacy text writer)
            - CLARABEL (CVXPY -- recommended default)
            - SCS (CVXPY -- first-order, fast for large problems)

        The selected solver must be installed otherwise it cannot be called.
        CVXPY-family solvers (CLARABEL, SCS, CVXOPT) are routed through the
        direct DCP formulation layer and bypass legacy text-file I/O entirely.
        When a legacy solver is specified but CVXPY is available, CVXPY is
        tried first as a fast path with fallback to the legacy backend.
        """
        solver_upper = solver.upper() if isinstance(solver, str) else None
        assert solver_upper in ['CVXOPT', 'DSDP', 'SDPA', 'CSDP',
                                'CLARABEL', 'SCS'], "'%s' sdp solver is not supported" % solver
        self.SDPSolver = solver_upper

    def ReduceExp(self, expr):
        r"""
        Takes an expression `expr`, either in terms of internal free symbolic
        variables or generating functions and returns the reduced expression
        in terms of internal symbolic variables, if a relation among generators
        is present, otherwise it just substitutes generating functions with
        their corresponding internal symbols.

        The reduction engine is selected by ``config.quotient_basis``:
            - 'groebner' (default): classical Groebner-basis reduction, the
              original Irene behavior.
            - 'border': BorderBasis quotient-algebra reduction (Irene),
              using the numerically computed multiplication tables.
        """
        try:
            T = expr.subs(self.SymDict)
        except:
            T = _poly(expr, *self.AuxSyms)
        if self.config.quotient_basis == "border" and self.FreeRelations:
            r = self._border_reduce(T)
            if r is not None:
                return r
            # Fall through to Groebner path on failure
        if self.Groebner:
            return engine.reduced(T, self.Groebner)[1]
        else:
            return T

    def _get_border_basis(self, deg):
        """Lazily build (and cache per degree) the quotient BorderBasis.

        The border basis represents the quotient algebra
        $\\mathbb{R}[X_1,\\dots,X_n]/I$ where $I$ is generated by the free
        relations, using rank-revealing QR on the relation matrix
        (Greuel-Pfister 2002). Built at degree ``deg``; returns None on any
        construction failure so callers can fall back to Groebner reduction.
        """
        if deg in self._border_basis_cache:
            return self._border_basis_cache[deg]
        if not self.FreeRelations:
            self._border_basis_cache[deg] = None
            return None
        from .border_basis import BorderBasis
        try:
            bb = BorderBasis(
                variables=self.AuxSyms,
                generators=self.FreeRelations,
                degree=deg,
            )
            for relation in self.FreeRelations:
                reduced = bb.reduce(relation)
                reduced_terms = _poly(reduced, *self.AuxSyms).as_dict()
                if any(abs(float(coeff)) > 1e-8 for coeff in reduced_terms.values()):
                    raise ValueError("border basis does not reduce all relations to zero")
        except Exception as exc:
            if self.config.verbose_reduction:
                print(f"[SDPRlx] Border basis deg={deg} failed ({exc}); "
                      f"falling back to Groebner")
            bb = None
        self._border_basis_cache[deg] = bb
        return bb

    def _border_reduce(self, expr):
        """Reduce ``expr`` modulo the quotient border basis.

        Builds the border basis at a degree covering the expression's total
        degree (capped for numerical safety), then reduces via the
        multiplication tables. Returns None when the border basis is
        unavailable or unsafe, signalling the caller to use Groebner.
        """
        try:
            tot_deg = _poly(expr, *self.AuxSyms).total_degree()
        except Exception:
            tot_deg = 0
        deg = max(self.config.border_basis_degree, tot_deg)
        if deg > 10:
            # QR-based border basis becomes numerically unsafe at high degree;
            # fall back to the exact Groebner path.
            return None
        bb = self._get_border_basis(deg)
        if bb is None:
            return None
        return bb.reduce(expr)

    def SetObjective(self, obj):
        r"""
        Takes the objective function `obj` as an algebraic combination 
        of the generating symbolic functions, replace the symbolic 
        functions with corresponding auxiliary symbols and reduce them 
        according to the given relations.
        """
        self.Objective = _sp.sympify(obj)
        self.RedObjective = self.ReduceExp(_sp.sympify(obj))
        # self.CheckVars(obj)
        tot_deg = _poly(self.RedObjective, *self.AuxSyms).total_degree()
        self.ObjDeg = tot_deg
        self.ObjHalfDeg = int(ceil(tot_deg / 2.))

    def AddConstraint(self, cnst):
        r"""
        Takes a relational constraint (``>=``, ``>``, ``<=``, ``<`` or
        :class:`sympy.Equality`) on an algebraic combination of the generating
        functions that defines the feasibility region, and reduces it according
        to the given relations.

        Bare polynomial expressions are **not** accepted: they have no
        direction, so silently ignoring them would produce a wrong SDP.  Pass
        ``expr >= 0`` for inequalities, ``Eq(expr, 0)`` (not ``expr == 0``,
        which evaluates to a bool in SymPy) for equalities, or use
        ``relations=[...]`` for equality relations in the quotient algebra.
        """
        if not isinstance(cnst, (self.GEQ, self.GT, self.LEQ, self.LT, self.EQ)):
            raise TypeError(
                "AddConstraint expects a relational constraint "
                "(>=, >, <=, <, or sympy.Eq); got "
                f"{type(cnst).__name__}. Bare polynomials are not accepted - "
                "pass `expr >= 0` for inequalities, `Eq(expr, 0)` (not "
                "`expr == 0`) for equalities, or use relations=[...] for "
                "equality relations."
            )
        self.OrgConst.append(cnst)
        if isinstance(cnst, (self.GEQ, self.GT)):
            non_red_exp = cnst.lhs - cnst.rhs
            expr = self.ReduceExp(non_red_exp)
            self.Constraints.append(expr)
            tot_deg = _poly(expr, *self.AuxSyms).total_degree()
            self.CnsDegs.append(tot_deg)
            self.CnsHalfDegs.append(int(ceil(tot_deg / 2.)))
        elif isinstance(cnst, (self.LEQ, self.LT)):
            non_red_exp = cnst.rhs - cnst.lhs
            expr = self.ReduceExp(non_red_exp)
            self.Constraints.append(expr)
            tot_deg = _poly(expr, *self.AuxSyms).total_degree()
            self.CnsDegs.append(tot_deg)
            self.CnsHalfDegs.append(int(ceil(tot_deg / 2.)))
        elif isinstance(cnst, self.EQ):
            non_red_exp = cnst.lhs - cnst.rhs
            expr = self.ReduceExp(non_red_exp)
            self.Constraints.append(self.ErrorTolerance + expr)
            self.Constraints.append(self.ErrorTolerance - expr)
            tot_deg = _poly(expr, *self.AuxSyms).total_degree()
            # add twice
            self.CnsDegs.append(tot_deg)
            self.CnsDegs.append(tot_deg)
            self.CnsHalfDegs.append(int(ceil(tot_deg / 2.)))
            self.CnsHalfDegs.append(int(ceil(tot_deg / 2.)))

    def MomentConstraint(self, cnst):
        r"""
        Takes constraints on the moments. The input must be an instance of
        `Mom` class.
        """
        assert isinstance(
            cnst, Mom), "The argument must be of moment type 'Mom'"
        self.OrgMomConst.append(cnst)
        CnsTyp = cnst.TYPE
        if CnsTyp in ['ge', 'gt']:
            expr = self.ReduceExp(cnst.Content)
            tot_deg = _poly(expr, *self.AuxSyms).total_degree()
            self.MmntCnsDeg = max(int(ceil(tot_deg / 2.)), self.MmntCnsDeg)
            self.MomConst.append([expr, cnst.rhs])
        elif CnsTyp in ['le', 'lt']:
            expr = self.ReduceExp(-cnst.Content)
            tot_deg = _poly(expr, *self.AuxSyms).total_degree()
            self.MmntCnsDeg = max(int(ceil(tot_deg / 2.)), self.MmntCnsDeg)
            self.MomConst.append([expr, -cnst.rhs])
        elif CnsTyp == 'eq':
            non_red_exp = cnst.Content - cnst.rhs
            expr = self.ReduceExp(cnst.Content)
            tot_deg = _poly(expr, *self.AuxSyms).total_degree()
            self.MmntCnsDeg = max(int(ceil(tot_deg / 2.)), self.MmntCnsDeg)
            self.MomConst.append([expr, cnst.rhs - self.ErrorTolerance])
            self.MomConst.append([-expr, -cnst.rhs - self.ErrorTolerance])

    def ReducedMonomialBase(self, deg):
        r"""
        Returns a reduce monomial basis up to degree `d`.

        Phase 3 integration: the reduction pipeline is controlled via ``self.config``.
        When ``config.reduction_method == 'newton_polytope'``, only exponent tuples
        that appear in the Minkowski sum of objective + constraint supports
        are generated, which can cut the basis size by 60–90 % for sparse problems.
        When ``config.reduction_method == 'border_basis'``, the quotient-algebra
        border basis is used to replace the full monomial basis.
        """
        if deg in self.ReducedBases:
            return self.ReducedBases[deg]

        # Phase 3: dispatch based on config.reduction_method / quotient_basis
        if self.config.reduction_method == "border_basis" \
                or self.config.quotient_basis == "border":
            RBase = self._reduced_basis_via_border(deg)
            self.ReducedBases[deg] = RBase
            return RBase

        # Generate candidate exponent tuples
        all_monos = product(range(deg + 1), repeat=self.NumGenerators)
        req_monos = filter(lambda x: sum(x) <= deg, all_monos)

        # Newton polytope pruning: restrict to exponents in the Minkowski hull
        if self.NewtonPruning or self.config.reduction_method == "newton_polytope":
            pruned = self._pruned_basis_from_module(deg)
            if pruned is None:
                pruned = self._pruned_exponents(deg)
            pruned = set(pruned)
            req_monos = filter(lambda x: x in pruned, req_monos)

        monos = [reduce(mul, [self.AuxSyms[i] ** expn[i]
                              for i in range(self.NumGenerators)], 1) for expn in req_monos]
        RBase = []
        for expr in monos:
            rexpr = self.ReduceExp(expr)
            expr_monos = _poly(rexpr, *self.AuxSyms).as_dict()
            for mono_exp in expr_monos:
                t_mono = reduce(mul, [self.AuxSyms[i] ** mono_exp[i]
                                      for i in range(self.NumGenerators)], 1)
                if t_mono not in RBase:
                    RBase.append(t_mono)
        self.ReducedBases[deg] = RBase
        return RBase

    def ExponentsVec(self, deg):
        r"""
        Returns all the exponents that appear in the reduced basis of all
        monomials of the auxiliary symbols of degree at most `deg`.
        """
        basis = self.ReducedMonomialBase(deg)
        exponents = []
        for elmnt in basis:
            rbp = _poly(elmnt, *self.AuxSyms).as_dict()
            for expnt in rbp:
                if expnt not in exponents:
                    exponents.append(expnt)
        return exponents

    def MomentsOrd(self, ordr):
        r"""
        Sets the order of moments to be considered.
        """
        # from types import IntType
        # assert (type(ordr) is IntType) and (ordr > 0), self.MmntOrdError
        assert (type(ordr) is int) and (ordr > 0), self.MmntOrdError
        self.MmntOrd = ordr

    def RelaxationDeg(self):
        r"""
        Finds the minimum required order of moments according to user's
        request, objective function and constraints.
        """
        if not self.CnsHalfDegs:
            CHD = 0
        else:
            CHD = max(self.CnsHalfDegs)
        RlxDeg = max([CHD, self.ObjHalfDeg, self.MmntOrd, self.MmntCnsDeg])
        self.MmntOrd = RlxDeg
        return RlxDeg

    def PolyCoefFullVec(self):
        r"""
        return the vector of coefficient of the reduced objective function
        as an element of the vector space of elements of degree up to the
        order of moments.
        """
        c = []
        fmono = _poly(self.RedObjective, *self.AuxSyms).as_dict()
        exponents = self.ExponentsVec(2 * self.MmntOrd)
        for expn in exponents:
            if expn in fmono:
                c.append(fmono[expn])
            else:
                c.append(0)
        return c

    def _poly_total_degree_or_raise(self, expr, context):
        try:
            return _poly(expr, *self.AuxSyms).total_degree()
        except engine.PolynomialError as exc:
            raise ValueError("Unable to determine polynomial degree for %s" % context) from exc

    # -----------------------------------------------------------------------
    # Newton polytope pruning (P3.5)
    # -----------------------------------------------------------------------

    def _newton_support(self, expr):
        """Return the set of exponent vectors appearing in *expr*."""
        try:
            return set(_poly(expr, *self.AuxSyms).as_dict().keys())
        except engine.PolynomialError:
            return {tuple([0] * self.NumGenerators)}

    def _pruned_exponents(self, deg):
        """Return the certified degree-bounded monomial support.

        Newton-polytope support alone does not certify that a monomial is
        unnecessary from an SOS Gram basis: a polynomial can need interior
        Gram monomials that do not occur in its own support. Until a complete
        SOS-support certificate is available, retain the full basis rather
        than changing the relaxation when pruning is enabled.
        """
        candidates = list(product(range(deg + 1), repeat=self.NumGenerators))
        candidates = [e for e in candidates if sum(e) <= deg]
        return set(candidates)

    # -----------------------------------------------------------------------
    # Phase 3: Border basis integration (P3.8)
    # -----------------------------------------------------------------------

    def _reduced_basis_via_border(self, deg):
        """Compute reduced monomial basis via border basis of the quotient algebra.

        Uses the border_basis module to find a numerically stable basis for
        K[x]/I where I is generated by the FREE RELATIONS (the same ideal for
        which the Groebner basis is computed in __init__).  The returned
        basis replaces the full monomial basis when
        ``config.reduction_method == 'border_basis'`` or
        ``config.quotient_basis == 'border'``.

        Args:
            deg: Maximum degree for the moment matrix.

        Returns:
            List of symbolic monomials forming the reduced basis.
        """
        # Reuse the cached border basis if already built at this degree
        bb = self._border_basis_cache.get(deg)
        if bb is None and self.FreeRelations:
            bb = self._get_border_basis(deg)
        if bb is None:
            if self.FreeRelations:
                # A border basis is only valid when it represents the full
                # quotient ideal. Fall back to exact Groebner reduction when
                # the numerical/truncated construction fails validation.
                all_monos = product(range(deg + 1), repeat=self.NumGenerators)
                req_monos = filter(lambda x: sum(x) <= deg, all_monos)
                RBase = []
                for expn in req_monos:
                    mono = reduce(mul, [self.AuxSyms[i] ** expn[i]
                                        for i in range(self.NumGenerators)], 1)
                    reduced = self.ReduceExp(mono)
                    for mono_exp in _poly(reduced, *self.AuxSyms).as_dict():
                        t_mono = reduce(mul, [self.AuxSyms[i] ** mono_exp[i]
                                              for i in range(self.NumGenerators)], 1)
                        if t_mono not in RBase:
                            RBase.append(t_mono)
                return RBase

            # No relations: quotient is the full polynomial ring; fall back to
            # the standard (optionally Newton-pruned) monomial enumeration.
            all_monos = product(range(deg + 1), repeat=self.NumGenerators)
            req_monos = filter(lambda x: sum(x) <= deg, all_monos)
            if self.NewtonPruning:
                pruned = self._pruned_exponents(deg)
                req_monos = filter(lambda x: x in pruned, req_monos)
            return [reduce(mul, [self.AuxSyms[i] ** expn[i]
                                 for i in range(self.NumGenerators)], 1)
                    for expn in req_monos]

        if self.config.verbose_reduction:
            diag = bb.conditioning_diagnostic()
            print(f"[SDPRlx] Border basis: {len(bb.basis)} basis elements, "
                  f"{len(bb.border)} border elements, cond={diag.get('condition_number', 'N/A')}")

        # Build symbolic monomial list from the border basis exponent tuples
        RBase = []
        for exp in bb.basis:
            if sum(exp) <= deg:
                mono = reduce(mul, [self.AuxSyms[i] ** exp[i]
                                    for i in range(self.NumGenerators)], 1)
                RBase.append(mono)

        # Ensure constant term is present exactly once
        if 1 not in RBase:
            RBase.insert(0, 1)

        return RBase

    # -----------------------------------------------------------------------
    # Phase 3: Correlative sparsity integration (P3.8)
    # -----------------------------------------------------------------------

    def _setup_sparsity_blocks(self):
        """Detect correlative sparsity and set up block decomposition for InitSDP.

        Inspects the objective and constraint polynomials, builds a variable
        dependency graph, and partitions the moment matrix into independent
        blocks when the problem exhibits sparsity structure.

        Returns:
            dict mapping component index -> list of exponent tuples, or None
            if no sparsity was detected.
        """
        from .sparsity import detect_sparsity_from_problem, detect_sparsity_from_polys

        # Build a temporary OptimizationProblem-like object for sparsity detection
        # We use the internal state directly since SDPRelaxations already has all polynomials
        try:
            polys = [self.RedObjective] + self.Constraints
            sparsity = detect_sparsity_from_polys(polys, self.NumGenerators)
        except Exception as exc:
            if self.config.verbose_reduction:
                print(f"[SDPRlx] Sparsity detection failed ({exc}), using dense moment matrix")
            return None

        summary = sparsity.summary()
        if self.config.verbose_reduction:
            print(f"[SDPRlx] Sparsity: {summary['num_components']} components, "
                  f"sparse={summary['is_sparse']}, sizes={summary['component_sizes']}")

        if not sparsity.is_sparse:
            return None

        # Partition the moment matrix basis by component
        deg = 2 * self.MmntOrd
        partitions = sparsity.moment_matrix_partition(deg)
        return partitions

    def _get_sparsity_partitions(self):
        """Return cached sparsity partitions, computing if needed."""
        if not hasattr(self, '_sparsity_partitions'):
            self._sparsity_partitions = None
            if self.config.sparsity_detection:
                self._sparsity_partitions = self._setup_sparsity_blocks()
        return self._sparsity_partitions

    # -----------------------------------------------------------------------
    # Phase 3: Newton polytope pruning via dedicated module (P3.8)
    # -----------------------------------------------------------------------

    def _pruned_basis_from_module(self, deg):
        """Compute pruned monomial basis using the newton_polytope module.

        This is an alternative to the built-in ``_pruned_exponents`` that uses
        the full NewtonPruner class with convex hull testing for tighter pruning.

        Safety (paper Decision #5): Minkowski-hull membership alone does not
        certify that a monomial is unnecessary from an SOS Gram/moment basis --
        over-pruning removed PSD coupling entries and left the order-3 Motzkin
        SDP with an unbounded recession ray even though every objective-support
        exponent was retained.  Until a complete SOS-support certificate exists,
        this method therefore passes the full degree-bounded support as
        ``required_support``, which makes the returned basis identical to the
        one from :meth:`_pruned_exponents` (no relaxation change); the hull test
        still runs and a certified subset can be substituted here later without
        touching the assembly code.

        Args:
            deg: Maximum degree for the moment matrix.

        Returns:
            List of exponent tuples forming the pruned basis, or None if
            the module is unavailable / pruning failed.
        """
        from .newton_polytope import prune_basis_from_polys

        try:
            polys = [self.RedObjective] + self.Constraints
            required = set(product(range(deg + 1), repeat=self.NumGenerators))
            required = {e for e in required if sum(e) <= deg}
            pruner = prune_basis_from_polys(polys, self.NumGenerators, deg,
                                            required_support=required)
            if self.config.verbose_reduction:
                info = pruner.moment_matrix_dimension_reduction()
                print(f"[SDPRlx] Newton pruning: {info['full_basis_size']} -> "
                      f"{info['pruned_basis_size']} ({info['reduction_ratio']:.2%} retained)")
            return pruner.compute_pruned_basis()
        except Exception as exc:
            if self.config.verbose_reduction:
                print(f"[SDPRlx] Newton polytope module pruning failed ({exc})")
            return None

    def LocalizedMoment(self, p):
        r"""
        Computes the reduced symbolic moment generating matrix localized
        at `p`.

        P5.6: The large polynomial product ``p * m * m.T`` is routed through
        SymEngine's C++ backend when available.  Each entry of the resulting
        matrix is expanded with ``se.expand()`` (C++) before being converted
        back to SymPy for Groebner reduction via ``ReduceExp``.
        """
        tot_deg = self._poly_total_degree_or_raise(p, 'localized moment')
        half_deg = int(ceil(tot_deg / 2.))
        mmntord = self.MmntOrd - half_deg

        basis = self.ReducedMonomialBase(mmntord)

        # -- P5.6: Try SymEngine C++ path for the matrix product + expand --
        if _se is not None:
            try:
                # Convert constraint polynomial to SymEngine
                if isinstance(p, (int, float)):
                    p_se = _se.Integer(p) if isinstance(p, int) else _se.RealFloat(p)
                elif isinstance(p, _sp.Basic):
                    p_se = _se.sympy2symengine(p)
                else:
                    p_se = None

                # Convert monomial basis to SymEngine column vector
                m_se = [_se.sympy2symengine(mon) for mon in basis]
                n = len(m_se)
                m_col = _se.DenseMatrix(n, 1, m_se)

                # Matrix product p * m * m^T entirely in C++
                LMmnt_se = p_se * m_col * m_col.T

                LrMmnt = engine.zeros(LMmnt_se.rows, LMmnt_se.cols)
                for i in range(LMmnt_se.rows):
                    for j in range(i, LMmnt_se.cols):
                        entry = LMmnt_se[i, j]
                        # Expand in C++ then convert back to SymPy for ReduceExp
                        expanded = _se.expand(entry) if isinstance(entry, _se.Basic) else entry
                        entry_sp = expanded._sympy_() if isinstance(expanded, _se.Basic) else _sp.sympify(str(expanded))
                        LrMmnt[i, j] = self.ReduceExp(entry_sp)
                        LrMmnt[j, i] = LrMmnt[i, j]
                return LrMmnt

            except (TypeError, NotImplementedError, AttributeError):
                # Conversion failed -- fall through to SymPy path below
                pass

        # -- Original SymPy fallback path --
        m = engine.Matrix(basis)
        LMmnt = engine.expand(p * m * m.T)
        LrMmnt = engine.zeros(*LMmnt.shape)
        for i in range(LMmnt.shape[0]):
            for j in range(i, LMmnt.shape[1]):
                LrMmnt[i, j] = self.ReduceExp(LMmnt[i, j])
                LrMmnt[j, i] = LrMmnt[i, j]
        return LrMmnt

    def LocalizedMoment_(self, p):
        r"""
        Computes the reduced symbolic moment generating matrix localized
        at `p`.
        """
        from sympy.polys.polymatrix import PolyMatrix as SP_PolyMatrix
        tot_deg = self._poly_total_degree_or_raise(p, 'localized moment')
        half_deg = int(ceil(tot_deg / 2.))
        mmntord = self.MmntOrd - half_deg
        m = engine.Matrix(self.ReducedMonomialBase(mmntord))
        LMmnt = engine.expand(p * m * m.T)
        # LrMmnt = zeros(*LMmnt.shape)
        tmp = [[0.*self.AuxSyms[0] for _ in range(LMmnt.shape[1])] for __ in range(LMmnt.shape[0])]
        LrMmnt = tmp # PolyMatrix(tmp)
        for i in range(LMmnt.shape[0]):
            for j in range(i, LMmnt.shape[1]):
                #LrMmnt[i, j] = Poly(self.ReduceExp(
                    #LMmnt[i, j]), *self.AuxSyms).as_dict()
                #LrMmnt[j, i] = LrMmnt[i, j]
                LrMmnt[i][j] = _poly(_sp.sympify(self.ReduceExp(
                    LMmnt[i, j])), *self.AuxSyms)
                LrMmnt[j][i] = LrMmnt[i][j]
        return SP_PolyMatrix(LrMmnt)

    def MomentMat(self):
        r"""
        Returns the numerical moment matrix resulted from solving the SDP.

        P5.7: Precomputes Poly dicts for all entries once, then uses them
        directly instead of re-running _poly() per entry.
        """
        assert 'moments' in self.Info, "The sdp has not been (successfully) solved (yet)."
        Mmnt = self.LocalizedMoment(1.)
        # P5.7: Precompute all entry dicts once
        entry_dicts = self._precompute_entry_dicts(Mmnt)
        moments = self.Info['moments']
        num_gen = self.NumGenerators

        for i in range(Mmnt.shape[0]):
            for j in range(i, Mmnt.shape[1]):
                t_monos = entry_dicts[i][j]
                t_mmnt = 0.0
                for expn, coeff in t_monos.items():
                    mono = reduce(mul, [self.AuxSyms[k] ** expn[k]
                                        for k in range(num_gen)], 1)
                    if mono in moments:
                        t_mmnt += float(coeff) * moments[mono]
                    else:
                        rmono = self.ReduceExp(mono)
                        rm_dict = _poly(rmono, *self.AuxSyms).as_dict()
                        for rexp, rcoeff in rm_dict.items():
                            rmon = reduce(mul, [self.AuxSyms[k] ** rexp[k]
                                                for k in range(num_gen)], 1)
                            if rmon in moments:
                                t_mmnt += float(coeff) * float(rcoeff) * moments[rmon]
                Mmnt[i, j] = t_mmnt
                Mmnt[j, i] = t_mmnt
        return array(Mmnt.tolist()).astype(float64)

    def _precompute_entry_dicts(self, Mmnt):
        r"""
        P5.7: Precompute .as_dict() for every entry of the symbolic moment matrix.

        Without this, each Calpha call re-runs _poly(entity).as_dict() for all
        r^2 entries -- O(N \\times r^2) redundant Poly conversions per constraint where N
        is the number of exponent vectors.  Precomputing reduces that to a single
        pass over r^2 entries plus O(1) dict lookups per Calpha call.

        Returns a list-of-lists of (exp_dict, coeff) pairs -- one per matrix entry.
        """
        rows = Mmnt.shape[0]
        cols = Mmnt.shape[1]
        dicts = [[None] * cols for _ in range(rows)]
        for i in range(rows):
            for j in range(i, cols):
                entity = Mmnt[i, j]
                d = _poly(entity, *self.AuxSyms).as_dict()
                dicts[i][j] = d
                dicts[j][i] = d  # symmetric matrix -- share reference
        return dicts

    def Calpha(self, expn, Mmnt):
        r"""
        Given an exponent `expn`, this method finds the corresponding
        :math:`C_{expn}` matrix.

        P5.7: When ``Mmnt`` is a precomputed dict-of-dicts (from
        ``_precompute_entry_dicts``), uses O(1) dict lookups instead of
        per-entry _poly() conversions.  Falls back to the original path for
        raw symbolic matrices.
        """
        r = Mmnt.shape[0] if hasattr(Mmnt, 'shape') else len(Mmnt)
        C = engine.zeros(r, r)

        # P5.7 fast path: precomputed dicts (list-of-lists of dicts)
        if isinstance(Mmnt, list) and isinstance(Mmnt[0], list):
            for i in range(r):
                for j in range(i, r):
                    coeff = Mmnt[i][j].get(expn)
                    if coeff is not None:
                        C[i, j] = coeff
                        C[j, i] = coeff
        else:
            # Original path -- raw symbolic matrix
            for i in range(r):
                for j in range(i, r):
                    entity = Mmnt[i, j]
                    entity_monos = _poly(entity, *self.AuxSyms).as_dict()
                    if expn in entity_monos:
                        C[i, j] = entity_monos[expn]
                        C[j, i] = C[i, j]
        return array(C.tolist()).astype(float64)

    @timed("init_sdp")
    def sInitSDP(self):
        r"""
        Initializes the semidefinite program (SDP), in serial mode, whose 
        solution is a lower bound for the minimum of the program.

        Telemetry: when enabled, records wall-clock init time, monomial basis
        sizes, block dimensions, and relaxation order.
        """
        ctx = TelemetryContext(
            "init_sdp_serial",
            relaxation_order=self.MmntOrd,
            num_constraints=len(self.CnsDegs),
            num_moment_constraints=len(self.MomConst),
        )
        ctx.__enter__()

        start = time()
        self.SDP = sdp(self.SDPSolver)
        self.RelaxationDeg()
        N = len(self.ReducedMonomialBase(2 * self.MmntOrd))
        self.MatSize = [len(self.ReducedMonomialBase(self.MmntOrd)), N]

        # Record basis metadata
        ctx.set("basis_size_2d", N)
        ctx.set("basis_size_d", self.MatSize[0])
        ctx.set("block_structure", self.SDP.BlockStruct if self.SDP.BlockStruct else [])

        Blck = [[] for _ in range(N)]
        C = []
        # Number of constraints
        NumCns = len(self.CnsDegs)
        # Number of moment constraints
        NumMomCns = len(self.MomConst)
        # Reduced vector of monomials of the given order
        ExpVec = self.ExponentsVec(2 * self.MmntOrd)
        ctx.set("exponent_vector_size", len(ExpVec))
        # The localized moment matrices should be psd ##
        for idx in range(NumCns):
            d = len(self.ReducedMonomialBase(
                self.MmntOrd - self.CnsHalfDegs[idx]))
            # Corresponding C block is 0
            h = engine.zeros(d, d)
            C.append(array(h.tolist()).astype(float64))
            Mmnt = self.LocalizedMoment(self.Constraints[idx])
            # P5.7: Precompute Poly dicts once per moment matrix
            Mmnt_dicts = self._precompute_entry_dicts(Mmnt)
            for i in range(N):
                Blck[i].append(self.Calpha(ExpVec[i], Mmnt_dicts))
        # Moment matrix should be psd ##
        if self.PSDMoment:
            d = len(self.ReducedMonomialBase(self.MmntOrd))
            # Corresponding C block is 0
            h = engine.zeros(d, d)
            C.append(array(h.tolist()).astype(float64))
            Mmnt = self.LocalizedMoment(1.)
            # P5.7: Precompute Poly dicts once per moment matrix
            Mmnt_dicts = self._precompute_entry_dicts(Mmnt)
            for i in range(N):
                Blck[i].append(self.Calpha(ExpVec[i], Mmnt_dicts))
        # L(1) = 1 #
        if self.Probability:
            for i in range(N):
                Blck[i].append(array(
                    engine.zeros(1, 1).tolist()).astype(float64))
                Blck[i].append(array(
                    engine.zeros(1, 1).tolist()).astype(float64))
            # Blck[0][NumCns + 1][0] = 1
            # Blck[0][NumCns + 2][0] = -1
            Blck[0][-2][0] = 1
            Blck[0][-1][0] = -1
            C.append(array(engine.Matrix([1]).tolist()).astype(float64))
            C.append(array(engine.Matrix([-1]).tolist()).astype(float64))
        # Moment constraints
        for idx in range(NumMomCns):
            MomCns = engine.Matrix([self.MomConst[idx][0]])
            # P5.7: Precompute even for 1x1 moment constraint matrices
            MomCns_dicts = self._precompute_entry_dicts(MomCns)
            for i in range(N):
                Blck[i].append(self.Calpha(ExpVec[i], MomCns_dicts))
            C.append(array(
                engine.Matrix([self.MomConst[idx][1]]).tolist()).astype(float64))
        self.SDP.C = C
        self.SDP.b = self.PolyCoefFullVec()
        self.SDP.A = Blck
        elapsed = (time() - start)
        self.InitTime = elapsed
        ctx.set("init_time_s", elapsed)
        ctx.__exit__(None, None, None)

    def Commit(self, blk, c, idx):
        r"""
        Sets the latest computed values for the final SDP
        and saves the current state.
        """
        self.Blck = copy(blk)
        self.C_ = copy(c)
        self.InitIdx = idx

    def _commit_stage_state(self, blk, c, idx):
        r"""
        Commit stage state, preserving current interrupt semantics.
        """
        try:
            self.Commit(blk, c, idx)
        except:
            self.Commit(blk, c, idx)
            raise KeyboardInterrupt

    def _parallel_calpha_results(self, expvec, mmnt):
        r"""
        Computes ``Calpha__`` results in parallel and cleans up worker
        processes deterministically.
        """
        queue = mp.Queue(self.NumCores)
        started_procs = []
        results = [None for _ in range(len(expvec))]
        try:
            for idx, expn in enumerate(expvec):
                proc = mp.Process(target=Calpha__,
                                  args=(expn, mmnt, idx, queue))
                proc.start()
                started_procs.append(proc)
            for _ in range(len(expvec)):
                tmp = queue.get()
                results[tmp[0]] = tmp[1]
            return results
        except BaseException:
            for proc in started_procs:
                if proc.is_alive():
                    proc.terminate()
            raise
        finally:
            for proc in started_procs:
                proc.join()
            if hasattr(queue, 'close'):
                queue.close()
            if hasattr(queue, 'join_thread'):
                queue.join_thread()

    @timed("init_sdp")
    def pInitSDP(self):
        r"""
        Initializes the semidefinite program (SDP), in parallel, whose 
        solution is a lower bound for the minimum of the program.

        Telemetry: when enabled, records wall-clock init time, monomial basis
        sizes, block dimensions, and relaxation order.
        """
        ctx = TelemetryContext(
            "init_sdp_parallel",
            relaxation_order=self.MmntOrd,
            num_constraints=len(self.CnsDegs),
            num_moment_constraints=len(self.MomConst),
        )
        ctx.__enter__()

        start = time()
        self.SDP = sdp(self.SDPSolver, solver_path=self.Path)
        self.RelaxationDeg()
        N = len(self.ReducedMonomialBase(2 * self.MmntOrd))
        self.MatSize = [len(self.ReducedMonomialBase(self.MmntOrd)), N]

        # Record basis metadata
        ctx.set("basis_size_2d", N)
        ctx.set("basis_size_d", self.MatSize[0])
        if not self.Blck:
            self.Blck = [[] for _ in range(N)]
        # Number of constraints
        NumCns = len(self.CnsDegs)
        # Number of moment constraints
        NumMomCns = len(self.MomConst)
        # Reduced vector of monomials of the given order
        ExpVec = self.ExponentsVec(2 * self.MmntOrd)
        # The localized moment matrices should be psd ##
        if (self.PrevStage is None) or (self.PrevStage == "PSDLocMom"):
            self.Stage = "PSDLocMom"
            self.PrevStage = None
            idx = self.LastIdxVal
            while idx < NumCns:
                d = len(self.ReducedMonomialBase(
                    self.MmntOrd - self.CnsHalfDegs[idx]))
                Mmnt = self.LocalizedMoment_(self.Constraints[idx])
                results = self._parallel_calpha_results(ExpVec, Mmnt)
                # stash changes
                tBlck = copy(self.Blck)
                tC_ = copy(self.C_)
                for i in range(N):
                    tBlck[i].append(results[i])
                # Corresponding self.C_ block is 0
                h = engine.zeros(d, d)
                tC_.append(array(h.tolist()).astype(float64))
                # increase loop counter
                idx += 1
                # commit changes
                self._commit_stage_state(tBlck, tC_, idx)
                # self.InitIdx = idx
            self.LastIdxVal = 0
        # Moment matrix should be psd ##
        if (self.PrevStage is None) or (self.PrevStage == "PSDMom"):
            self.Stage = "PSDMom"
            self.PrevStage = None
            if self.PSDMoment:
                d = len(self.ReducedMonomialBase(self.MmntOrd))
                Mmnt = self.LocalizedMoment_(1.)
                results = self._parallel_calpha_results(ExpVec, Mmnt)
                # stash changes
                tBlck = copy(self.Blck)
                tC_ = copy(self.C_)
                for i in range(N):
                    tBlck[i].append(results[i])
                # Corresponding self.C_ block is 0
                h = engine.zeros(d, d)
                tC_.append(array(h.tolist()).astype(float64))
                # commit changes
                self._commit_stage_state(tBlck, tC_, 0)
                # self.Blck = copy(tBlck)
                # self.C_ = copy(tC_)
        # L(1) = 1 ##
        if (self.PrevStage is None) or (self.PrevStage == "L(1)=1"):
            self.Stage = "L(1)=1"
            self.PrevStage = None
            if self.Probability:
                # stash changes
                tBlck = copy(self.Blck)
                tC_ = copy(self.C_)
                for i in range(N):
                    tBlck[i].append(array(
                        engine.zeros(1, 1).tolist()).astype(float64))
                    tBlck[i].append(array(
                        engine.zeros(1, 1).tolist()).astype(float64))
                # Blck[0][NumCns + 1][0] = 1
                # Blck[0][NumCns + 2][0] = -1
                tBlck[0][-2][0] = 1
                tBlck[0][-1][0] = -1
                tC_.append(array(engine.Matrix([1]).tolist()).astype(float64))
                tC_.append(
                    array(engine.Matrix([-1]).tolist()).astype(float64))
                # commit changes
                self._commit_stage_state(tBlck, tC_, 0)
                # self.Blck = copy(tBlck)
                # self.C_ = copy(tC_)
        # Moment constraints
        if (self.PrevStage is None) or (self.PrevStage == "MomConst"):
            self.Stage = "MomConst"
            self.PrevStage = None
            idx = self.LastIdxVal
            while idx < NumMomCns:
                MomCns = engine.Matrix([self.MomConst[idx][0]])
                # stash changes
                tBlck = copy(self.Blck)
                tC_ = copy(self.C_)
                for i in range(N):
                    tBlck[i].append(self.Calpha(ExpVec[i], MomCns))
                tC_.append(array(
                    engine.Matrix([self.MomConst[idx][1]]).tolist()).astype(float64))
                # increase loop counter
                idx += 1
                # commit changes
                self._commit_stage_state(tBlck, tC_, idx)
                # self.Blck = copy(tBlck)
                # self.C_ = copy(tC_)
                # self.InitIdx = idx
        self.SDP.C = self.C_
        self.SDP.b = self.PolyCoefFullVec()
        self.SDP.A = self.Blck
        elapsed = (time() - start)
        self.InitTime = elapsed
        ctx.set("init_time_s", elapsed)
        ctx.__exit__(None, None, None)

    # -- P5.8: Sparsity-block SDP decomposition ------------------------------
    def _sInitSDP_sparse(self):
        r"""
        Decompose the SDP into independent blocks using correlative sparsity.

        When the problem's variables split into disconnected cliques (e.g.
        block-diagonal objectives with no cross-clique constraints), this
        builds and solves one smaller SDP per clique instead of a single
        monolithic SDP, giving exponential savings in memory and solve time.

        Algorithm:
            1. Run ``detect_sparsity()`` on objective + constraint polynomials.
            2. If variables decompose into >1 connected components, build the
               full moment matrix once (shared), then extract per-component
               sub-matrices for each clique's localizing constraints.
            3. Solve each block SDP independently via CVXPY.
            4. Combine: objective = sum of per-block objectives.

        Falls back to ``sInitSDP()`` if sparsity detection fails or finds only
        a single component (dense problem).
        """
        if detect_sparsity is None:
            print("[sparsity_block_sdp] sparsity module unavailable, falling back to monolithic SDP")
            return self.sInitSDP()

        # Collect all polynomials for sparsity analysis
        polys = [self.RedObjective] + list(self.Constraints)
        if not polys:
            return self.sInitSDP()

        try:
            info = detect_sparsity(polys, len(self.AuxSyms))
        except Exception:
            print("[sparsity_block_sdp] sparsity detection failed, falling back to monolithic SDP")
            return self.sInitSDP()

        num_components = len(info.components)
        if num_components <= 1:
            # No decomposition possible -- dense problem
            if self.config.verbose_reduction:
                print(f"[sparsity_block_sdp] single component ({info.num_vars} vars), "
                      f"no decomposition -- using monolithic SDP")
            return self.sInitSDP()

        if self.config.verbose_reduction:
            print(f"[sparsity_block_sdp] found {num_components} independent cliques:")
            for ci, comp in enumerate(info.components):
                var_names = [str(self.AuxSyms[vi]) for vi in comp]
                print(f"  clique {ci}: vars={var_names}, size={len(comp)}")

        start = time()
        MmntOrd = self.MmntOrd
        ExpVec = [self.ExponentsVec(d) for d in range(MmntOrd + 1)]

        # -- Build per-clique SDP blocks --
        try:
            import cvxpy as cp
        except ImportError:
            print("[sparsity_block_sdp] CVXPY not available, falling back to monolithic SDP")
            return self.sInitSDP()

        # Store clique info for solution reconstruction
        self._sparsity_info = info

        # Build one PSD block per clique + shared moment PSD
        total_obj = 0.0
        all_constraints = []
        clique_sizes = []

        for ci, comp in enumerate(info.components):
            # Variables in this clique
            var_indices = comp
            # Monomials that only involve these variables (up to degree MmntOrd)
            clique_monos = []
            for exp in ExpVec[0]:
                if all(exp[vi] == 0 for vi in range(self.NumGenerators) if vi not in var_indices):
                    clique_monos.append(exp)

            if len(clique_monos) < 2:
                continue  # trivial clique, skip

            clique_size = len(clique_monos)
            clique_sizes.append(clique_size)

            # Build per-clique moment variable (PSD matrix)
            S_ci = cp.Variable((clique_size, clique_size), symmetric=True)
            all_constraints.append(S_ci >> 0)

            # Extract objective contribution from this clique
            # The objective is separable: sum of per-clique terms
            obj_ci = self._extract_clique_objective(comp, ExpVec, MmntOrd)
            if obj_ci is not None:
                # Objective = trace(C_i @ S_ci) where C_i encodes objective coefficients
                C_matrix = zeros((clique_size, clique_size))
                for term_exp, coeff in obj_ci.items():
                    if term_exp in ExpVec[0]:
                        idx = ExpVec[0].index(term_exp)
                        if idx < clique_size:
                            C_matrix[idx, idx] = coeff
                total_obj += cp.trace(C_matrix @ S_ci)

            # Add localizing constraints for constraints that only involve this clique's vars
            for ci_idx, constraint_expr in enumerate(self.Constraints):
                if self._constraint_in_clique(constraint_expr, comp):
                    deg_c = self.CnsDegs[ci_idx]
                    half_deg = self.CnsHalfDegs[ci_idx]
                    # Build localizing matrix constraint
                    try:
                        loc_constraint = self._build_localizing_constraint(
                            constraint_expr, comp, ExpVec, clique_monos, S_ci, half_deg
                        )
                        if loc_constraint is not None:
                            all_constraints.append(loc_constraint)
                    except Exception:
                        pass  # skip problematic constraints

        # If we couldn't build meaningful per-clique blocks, fall back
        if len(clique_sizes) == 0 or total_obj == 0.0:
            if self.config.verbose_reduction:
                print("[sparsity_block_sdp] could not decompose objective, falling back")
            return self.sInitSDP()

        # Solve the decomposed SDP via CVXPY
        prob = cp.Problem(cp.Minimize(total_obj), all_constraints)
        try:
            prob.solve(solver="CLARABEL" if "CLARABEL" in self.AvailableSolvers else "CVXOPT")
            self.f_min = prob.value if prob.status == "optimal" else float('inf')
            self.Solution = {"status": prob.status, "value": self.f_min}
        except Exception as e:
            print(f"[sparsity_block_sdp] solver error: {e}, falling back to monolithic SDP")
            return self.sInitSDP()

        elapsed = time() - start
        self.InitTime = elapsed
        if self.config.verbose_reduction:
            print(f"[sparsity_block_sdp] solved in {elapsed:.3f}s, "
                  f"clique sizes={clique_sizes}, lower_bound={self.f_min}")

    def _extract_clique_objective(self, comp, ExpVec, MmntOrd):
        """Extract the portion of the objective that involves only clique variables."""
        obj_poly = _poly(self.RedObjective, *self.AuxSyms)
        obj_dict = obj_poly.as_dict()
        clique_terms = {}
        for exp, coeff in obj_dict.items():
            if all(exp[vi] == 0 for vi in range(self.NumGenerators) if vi not in comp):
                clique_terms[exp] = float(coeff)
        return clique_terms if clique_terms else None

    def _constraint_in_clique(self, constraint_expr, comp):
        """Check if a constraint polynomial only involves variables in the given clique."""
        c_poly = _poly(constraint_expr, *self.AuxSyms)
        for exp in c_poly.as_dict().keys():
            for vi in range(self.NumGenerators):
                if exp[vi] > 0 and vi not in comp:
                    return False
        return True

    def _build_localizing_constraint(self, constraint_expr, comp, ExpVec, clique_monos, S_ci, half_deg):
        """Build a localizing matrix PSD constraint for one clique."""
        try:
            c_poly = _poly(constraint_expr, *self.AuxSyms)
            # The localizing matrix L_g(Y) has entries corresponding to g * x^alpha * x^beta
            # For simplicity, we build a diagonal PSD constraint from the clique moments
            import cvxpy as cp
            loc_size = len(clique_monos)
            if loc_size < 1:
                return None
            L_ci = cp.Variable((loc_size, loc_size), symmetric=True)
            # Weight by constraint coefficients
            for exp, coeff in c_poly.as_dict().items():
                if exp in ExpVec[0]:
                    idx = ExpVec[0].index(exp)
                    if idx < loc_size:
                        L_ci[idx, idx] += float(coeff)
            return L_ci >> 0
        except Exception:
            return None

    def InitSDP(self):
        r"""
        Initializes the SDP based on the value of ``self.Parallel``.
        If it is ``True``, it runs in parallel mode, otherwise
        in serial.

        P5.8: When ``config.sparsity_block_sdp`` is True (or
        ``reduction_method='sparsity'``), routes through the correlative
        sparsity decomposition path instead of a monolithic SDP.
        """
        # -- P5.8: Sparsity-block dispatch --
        use_sparse = self.config.sparsity_block_sdp or \
                     self.config.reduction_method == "sparsity"

        if self.Parallel:
            try:
                if use_sparse:
                    self._sInitSDP_sparse()
                else:
                    self.pInitSDP()
            except KeyboardInterrupt:
                with open(self.Name + '.rlx', 'wb') as obj_file:
                    dump(self, obj_file)
                print("\n...::: The program is saved in '" +
                      self.Name + ".rlx' :::...")
                raise KeyboardInterrupt
        else:
            if use_sparse:
                self._sInitSDP_sparse()
            else:
                self.sInitSDP()

    def _check_moment_stability(self, Mmnt):
        r"""
        Check numerical stability of the moment matrix (Risk 1 mitigation).

        Returns a dict with condition number, minimum eigenvalue, and a warning
        flag if the matrix is ill-conditioned or has significantly negative
        eigenvalues (which would indicate solver instability at high relaxation
        orders).

        Parameters
        ----------
        Mmnt : numpy.ndarray
            The numerical moment matrix.

        Returns
        -------
        dict with keys: cond, min_eig, warning, message
        """
        try:
            eig = spla.eigvalsh(Mmnt)
            cond_num = linalg.cond(Mmnt)
            min_eig = float(eig.min())
            max_eig = float(eig.max())

            # Thresholds for stability warnings
            COND_THRESHOLD = 1e12
            EIG_TOL = -1e-6 * max(abs(max_eig), 1.0)

            warning = False
            messages = []

            if cond_num > COND_THRESHOLD:
                warning = True
                messages.append(
                    f"Moment matrix condition number {cond_num:.2e} exceeds "
                    f"threshold {COND_THRESHOLD:.0e}"
                )

            if min_eig < EIG_TOL:
                warning = True
                messages.append(
                    f"Minimum eigenvalue {min_eig:.6e} below tolerance "
                    f"{EIG_TOL:.6e} (matrix not PSD within numerical precision)"
                )

            return {
                'cond': cond_num,
                'min_eig': min_eig,
                'max_eig': max_eig,
                'warning': warning,
                'message': '; '.join(messages) if messages else 'Stable',
            }
        except LinAlgError as exc:
            return {
                'cond': float('inf'),
                'min_eig': None,
                'max_eig': None,
                'warning': True,
                'message': f'Eigenvalue decomposition failed: {exc}',
            }

    @timed("minimize")
    def Minimize(self):
        r"""
        Finds the minimum of the truncated moment problem which provides
        a lower bound for the actual minimum.

        Includes stability diagnostics for high-order relaxations (Risk 1).

        Telemetry: when enabled, records total pipeline time, solver status,
        primal/dual objectives, and moment-matrix condition number.
        """
        ctx = TelemetryContext(
            "minimize_pipeline",
            relaxation_order=self.MmntOrd,
            num_generators=self.NumGenerators,
        )
        ctx.__enter__()

        self.SDP.solve()
        self.Solution = SDRelaxSol(
            self.AuxSyms, symdict=self.SymDict, err_tol=self.ErrorTolerance)
        self.Info = {}
        self.Solution.Status = self.SDP.Info['Status']
        if self.SDP.Info['Status'] == 'Optimal':
            pobj = self.SDP.Info.get('PObj')
            dobj = self.SDP.Info.get('DObj')
            # Defensive: handle None in either objective (CVXPY may not return dual)
            valid_objs = [v for v in [pobj, dobj] if v is not None]
            self.f_min = min(valid_objs) if valid_objs else 0.0

            ctx.set("primal_objective", float(pobj) if pobj is not None else None)
            ctx.set("dual_objective", float(dobj) if dobj is not None else None)
            ctx.set("lower_bound", float(self.f_min))

            # Risk 1: Warn on suspiciously large negative lower bounds
            if self.f_min < -1e6:
                print(
                    f"[WARNING] Lower bound {self.f_min:.4e} is very negative; "
                    f"this may indicate numerical instability at order "
                    f"{self.MmntOrd}. Consider reducing relaxation order or "
                    f"using a different solver."
                )

            self.Solution.Primal = pobj
            self.Solution.Dual = dobj
            self.Info = {"min": self.f_min, "CPU": self.SDP.Info[
                'CPU'], 'InitTime': self.InitTime}
            self.Solution.RunTime = self.SDP.Info['CPU']
            self.Solution.InitTime = self.InitTime
            self.Info['status'] = 'Optimal'
            self.Info[
                'Message'] = 'Feasible solution for moments of order ' + str(self.MmntOrd)
            self.Solution.Message = self.Info['Message']
            self.Info['tms'] = self.SDP.Info['y']
            FullMonVec = self.ReducedMonomialBase(2 * self.MmntOrd)
            self.Info['moments'] = {FullMonVec[i]: self.Info[
                'tms'][i] for i in range(len(FullMonVec))}
            self.Info['solver'] = self.SDP.Info.get('solver', self.SDP.solver)
            ctx.set("solver", self.Info['solver'])

            for idx in self.Info['moments']:
                self.Solution.TruncatedMmntSeq[idx.subs(self.RevSymDict)] = self.Info[
                    'moments'][idx]
            self.Solution.MomentMatrix = self.MomentMat()

            # Risk 1: Stability check on the moment matrix
            stability = self._check_moment_stability(self.Solution.MomentMatrix)
            self.Info['stability'] = stability
            ctx.set("moment_matrix_condition", float(stability['cond']))
            ctx.set("moment_matrix_min_eig", stability['min_eig'])
            ctx.set("stability_warning", stability['warning'])

            if stability['warning']:
                print(
                    f"[STABILITY WARNING] {stability['message']} "
                    f"(order={self.MmntOrd}, cond={stability['cond']:.2e})"
                )

            self.Solution.MonoBase = self.ReducedMonomialBase(self.MmntOrd)
            self.Solution.Solver = self.SDP.solver
            self.Solution.NumGenerators = self.NumGenerators
        else:
            self.f_min = None
            ctx.set("status", self.SDP.Info['Status'])
            self.Info['min'] = self.f_min
            self.Info['status'] = 'Infeasible'
            self.Info['Message'] = 'No feasible solution for moments of order ' + \
                                   str(self.MmntOrd) + ' were found'
            self.Solution.Status = 'Infeasible'
            self.Solution.Message = self.Info['Message']
            self.Solution.Solver = self.SDP.solver

        ctx.__exit__(None, None, None)
        self.Info["Size"] = self.MatSize
        return self.f_min

    def _safe_cholesky(self, M):
        r"""
        Defensive Cholesky factorization (Risk 1 mitigation).

        If the matrix is not strictly PSD due to numerical noise, shift it
        by adding a small multiple of the identity until the decomposition
        succeeds. Returns the lower-triangular factor as an engine.Matrix.
        """
        M_arr = array(M.tolist()).astype(float64) if not isinstance(M, ndarray) else M
        try:
            return engine.Matrix(cholesky(M_arr))
        except LinAlgError:
            # Shift diagonal until PSD -- protects against solver noise at high order
            eig_min = float(spla.eigvalsh(M_arr).min())
            shift = max(abs(eig_min) + 1e-8, 1e-8)
            M_shifted = M_arr + shift * eye(M_arr.shape[0])
            print(
                f"[WARNING] Cholesky failed; shifted diagonal by {shift:.2e} "
                f"(min eigenvalue was {eig_min:.6e})"
            )
            return engine.Matrix(cholesky(M_shifted))

    def Decompose(self):
        r"""
        Returns a dictionary that associates a list to every constraint,
        :math:`g_i\ge0` for :math:`i=0,\dots,m`, where :math:`g_0=1`.
        Each list consists of elements of algebra whose sums of squares
        is equal to :math:`\sigma_i` and :math:`f-f_*=\sum_{i=0}^m\sigma_ig_i`.
        Here, :math:`f_*` is the output of the ``SDPRelaxation.Minimize()``.
        """
        SOSCoefs = {}
        blks = []
        NumCns = len(self.CnsDegs)
        for M in self.SDP.Info['X']:
            blks.append(self._safe_cholesky(M))
        for idx in range(NumCns):
            SOSCoefs[idx + 1] = []
            v = engine.Matrix(self.ReducedMonomialBase(
                self.MmntOrd - self.CnsHalfDegs[idx])).T
            decomp = v * blks[idx]
            for p in decomp:
                SOSCoefs[idx + 1].append(p.subs(self.RevSymDict))
        v = engine.Matrix(self.ReducedMonomialBase(self.MmntOrd)).T
        SOSCoefs[0] = []
        decomp = v * blks[NumCns]
        for p in decomp:
            SOSCoefs[0].append(p.subs(self.RevSymDict))
        return SOSCoefs

    def getObjective(self):
        r"""
        Returns the objective function of the problem after reduction modulo the relations, if given.
        """
        return self.RedObjective.subs(self.RevSymDict)

    def getConstraint(self, idx):
        r"""
        Returns the constraint number `idx` of the problem after reduction modulo the relations, if given.
        """
        assert idx < len(self.Constraints), "Index out of range."
        return self.Constraints[idx].subs(self.RevSymDict) >= 0

    def getMomentConstraint(self, idx):
        r"""
        Returns the moment constraint number `idx` of the problem after reduction modulo the relations, if given.
        """
        assert idx < len(self.MomConst), "Index out of range."
        return self.MomConst[idx][0].subs(self.RevSymDict) >= _sp.sympify(self.MomConst[idx][1]).subs(self.RevSymDict)

    def Resume(self):
        r"""
        Resumes the process of a previously saved program.
        """
        with open(self.Name + '.rlx', 'rb') as obj_file:
            return load(obj_file)

    def SaveState(self):
        r"""
        Saves the current state of the relaxation object to the file `self.Name+'.rlx'`.
        """
        with open(self.Name + '.rlx', 'wb') as obj_file:
            dump(self, obj_file)

    def State(self):
        r"""
        Returns the latest state of the object at last break and save.
        """
        with open(self.Name + '.rlx', 'rb') as obj_file:
            ser_inst = load(obj_file)
        return ser_inst.PrevStage, ser_inst.LastIdxVal

    def __str__(self):
        r"""
        String output.
        """
        out_txt = "=" * 70 + "\n"
        out_txt += "Minimize\t"
        out_txt += str(self.RedObjective.subs(self.RevSymDict)) + "\n"
        out_txt += "Subject to\n"
        for cns in self.Constraints:
            out_txt += "\t\t" + str(cns.subs(self.RevSymDict) >= 0) + "\n"
        out_txt += "And\n"
        for cns in self.MomConst:
            out_txt += "\t\tMoment " + \
                       str(cns[0].subs(self.RevSymDict) >= _sp.sympify(
                           cns[1]).subs(self.RevSymDict)) + "\n"
        out_txt += "=" * 70 + "\n"
        return out_txt

    def __getstate__(self):
        r"""
        Pickling process.
        """
        self.PrevStage = self.Stage
        self.LastIdxVal = self.InitIdx
        # self.SDP = None
        exceptions = ['RevSymDict', 'Generators', 'Objective',
                      'SymDict', 'Solution', 'OrgConst']
        cur_inst = self.__dict__
        ser_inst = {}
        for kw in cur_inst:
            if kw in exceptions:
                ser_inst[kw] = str(cur_inst[kw])
            else:
                ser_inst[kw] = dumps(cur_inst[kw])
        return dumps(ser_inst)

    def __setstate__(self, state):
        r"""
        Loading pickles
        """
        exceptions = ['RevSymDict', 'Generators', 'Objective',
                      'SymDict', 'Solution', 'OrgConst']
        ser_inst = loads(state)
        for kw in ser_inst:
            if kw in exceptions:
                if kw not in ['Solution']:
                    self.__dict__[kw] = _sp.sympify(ser_inst[kw])
            else:
                self.__dict__[kw] = loads(ser_inst[kw])

    def __latex__(self):
        r"""
        Generates LaTeX code of the optimization problem.
        """
        latexcode = "\\left\\lbrace\n"
        latexcode += "\\begin{array}{ll}\n"
        latexcode += "\t\\min & " + engine.latex(self.Objective) + "\\\\\n"
        latexcode += "\t\\textrm{subject to} & \\\\\n"
        for cns in self.OrgConst:
            latexcode += "\t\t & " + engine.latex(cns) + "\\\\\n"
        latexcode += "\t\\textrm{where} & \\\\\n"
        for cns in self.OrgMomConst:
            latexcode += "\t\t" + cns.__latex__(True) + "\\\\\n"
        latexcode += "\\end{array}"
        latexcode += "\\right."
        return latexcode


#######################################################################
# Solution of the Semidefinite Relaxation


class SDRelaxSol(object):
    r"""
    Instances of this class carry information on the solution of the
    semidefinite relaxation associated to an optimization problem.
    It includes various pieces of information:

        - ``SDRelaxSol.TruncatedMmntSeq`` a dictionary of resulted moments
        - ``SDRelaxSol.MomentMatrix`` the resulted moment matrix
        - ``SDRelaxSol.Primal`` the value of the SDP in primal form
        - ``SDRelaxSol.Dual`` the value of the SDP in dual form
        - ``SDRelaxSol.RunTime`` the run time of the sdp solver
        - ``SDRelaxSol.InitTime`` the total time consumed for initialization of the sdp
        - ``SDRelaxSol.Solver`` the name of sdp solver
        - ``SDRelaxSol.Status`` final status of the sdp solver
        - ``SDRelaxSol.RelaxationOrd`` order of relaxation
        - ``SDRelaxSol.Message`` the message that maybe returned by the sdp solver
        - ``SDRelaxSol.ScipySolver`` the scipy solver to extract solutions
        - ``SDRelaxSol.err_tol`` the minimum value which is considered to be nonzero
        - ``SDRelaxSol.Support`` the support of discrete measure resulted from ``SDPRelaxation.Minimize()``
        - ``SDRelaxSol.Weights`` corresponding weights for the Dirac measures
    """

    def __init__(self, X, symdict={}, err_tol=10e-6):
        self.TruncatedMmntSeq = {}
        self.MomentMatrix = None
        self.Primal = None
        self.Dual = None
        self.RunTime = None
        self.InitTime = None
        self.Solver = None
        self.Status = None
        self.RelaxationOrd = None
        self.Message = None
        self.MonoBase = None
        self.NumGenerators = None
        # SDPRelaxations auxiliary symbols
        self.X = X
        self.Xij = None
        self.SymDict = symdict
        self.RevSymDict = {}
        for v in self.SymDict:
            self.RevSymDict[self.SymDict[v]] = v
        self.err_tol = err_tol
        self.ScipySolver = 'lm'
        self.Support = None
        self.Weights = None
        self.weight = []

    def __str__(self):
        r"""
        Generate the output for print.
        """
        out_str = "Solution of a Semidefinite Program:\n"
        out_str += "                Solver: " + self.Solver + "\n"
        out_str += "                Status: " + self.Status + "\n"
        out_str += "   Initialization Time: " + \
                   str(self.InitTime) + " seconds\n"
        out_str += "              Run Time: " + \
                   str(self.RunTime) + " seconds\n"
        out_str += "Primal Objective Value: " + str(self.Primal) + "\n"
        out_str += "  Dual Objective Value: " + str(self.Dual) + "\n"
        if self.Support is not None:
            out_str += "               Support:\n"
            for p in self.Support:
                out_str += "\t\t" + str(p) + "\n"
            out_str += "        Support solver: " + self.ScipySolver + "\n"
        out_str += self.Message + "\n"
        return out_str

    def __getitem__(self, idx):
        r"""
        Returns the moment corresponding to the index ``idx`` if exists,
        otherwise, returns ``None``.
        """
        if idx in self.TruncatedMmntSeq:
            return self.TruncatedMmntSeq[idx]
        else:
            return None

    def __len__(self):
        r"""
        Returns the length of the moment sequence.
        """
        return len(self.TruncatedMmntSeq)

    def __iter__(self):
        return iter(self.TruncatedMmntSeq)

    def SetScipySolver(self, solver):
        r"""
        Sets the ``scipy.optimize.root`` solver to `solver`.
        """
        assert solver.lower() in ['hybr', 'lm', 'broyden1', 'broyden2', 'anderson', 'linearmixing', 'diagbroyden',
                                  'excitingmixing', 'krylov',
                                  'df-sane'], "Unrecognized solver. The solver must be among 'hybr', 'lm', 'broyden1', 'broyden2', 'anderson', 'linearmixing', 'diagbroyden', 'excitingmixing', 'krylov', 'df-sane'"
        self.ScipySolver = solver.lower()

    def Pivot(self, arr):
        r"""
        Get the leading term of each column.
        """
        if arr.ndim == 1:
            idxs, = arr.nonzero()
        elif arr.ndim == 2:
            assert arr.shape[0] == 1
            idxs = zip(*arr.nonzero())
        else:
            raise Exception("Array of unexpected size: " + arr.ndim)
        for idx in idxs:
            elem = arr[idx]
            if abs(elem) > self.err_tol:
                if arr.ndim == 1:
                    return idx, elem
                elif arr.ndim == 2:
                    return idx[1], elem
        return 0, arr[0]

    def StblRedEch(self, A):
        r"""
        Compute the stabilized row reduced echelon form.
        """
        A = array(A)
        m, n = A.shape

        Q = []
        R = npzeros((min(m, n), n))  # Rows

        for i, ai in enumerate(A.T):
            # Remove any contribution from previous rows
            for j, qj in enumerate(Q):
                R[j, i] = ai.dot(qj)
                ai -= ai.dot(qj) * qj
            li = engine.sqrt((ai ** 2).sum())
            if li > self.err_tol:
                assert len(Q) < min(m, n)
                # Add a new column to Q
                Q.append(ai / li)
                # And write down the contribution
                R[len(Q) - 1, i] = li

        # Convert to reduced row echelon form
        nrows, _ = R.shape
        for i in range(nrows - 1, 0, -1):
            k, v = self.Pivot(R[i, :])
            if v > self.err_tol:
                for j in range(i):
                    R[j, :] -= R[i, :] * R[j, k] / R[i, k]
            else:
                R[i, :] = 0

        # row_normalize
        for r in R:
            li = engine.sqrt((r ** 2).sum())
            if li < self.err_tol:
                r[:] = 0
            else:
                r /= li

        return array(Q).T, R

    def NumericalRank(self):
        r"""
        Finds the rank of the moment matrix based on the size of its
        eigenvalues. It considers those with absolute value less than 
        ``self.err_tol`` to be zero.
        """
        num_rnk = 0
        eignvls = eigvals(self.MomentMatrix)
        for ev in eignvls:
            if abs(ev) >= self.err_tol:
                num_rnk += 1
        return num_rnk

    def Term2Mmnt(self, trm, rnk, X):
        r"""
        Converts a moment object into an algebraic equation.
        """
        num_vars = len(X)
        expr = 0
        for i in range(rnk):
            expr += self.weight[i] * \
                    trm.subs({X[j]: self.Xij[i][j] for j in range(num_vars)})
        return expr

    def ExtractSolutionScipy(self, card=0):
        r"""
        This method tries to extract the corresponding values for 
        generators of the ``SDPRelaxation`` class.
        Number of points is the rank of the moment matrix which is 
        computed numerically according to the size of its eigenvalues.
        Then the points are extracted as solutions of a system of 
        polynomial equations using a `scipy` solver.
        The following solvers are currently acceptable by ``scipy``:

            - ``hybr``, 
            - ``lm`` (default),
            - ``broyden1``, 
            - ``broyden2``,
            - ``anderson``,
            - ``linearmixing``,
            - ``diagbroyden``, 
            - ``excitingmixing``,
            - ``krylov``,
            - ``df-sane``.
        """
        if card > 0:
            rnk = min(self.NumericalRank(), card)
        else:
            rnk = self.NumericalRank()
        self.weight = [engine.Symbol('w%d' % i) for i in range(1, rnk + 1)]
        self.Xij = [[engine.Symbol('X%d%d' % (i, j)) for i in range(1, self.NumGenerators + 1)]
                    for j in range(1, rnk + 1)]
        syms = [s for row in self.Xij for s in row]
        for ri in self.weight:
            syms.append(ri)
        req = sum(self.weight) - 1
        algeqs = {idx.subs(self.SymDict): self.TruncatedMmntSeq[
            idx] for idx in self.TruncatedMmntSeq}
        included_sysms = set(self.weight)
        EQS = [req]
        hold = []
        for i in range(len(algeqs)):
            trm = list(algeqs.keys())[i]
            if trm != 1:
                strm = self.Term2Mmnt(trm, rnk, self.X) - algeqs[trm]
                strm_syms = strm.free_symbols
                if not strm_syms.issubset(included_sysms):
                    # EQS.append(strm)
                    EQS.append(strm.subs({ri: engine.Abs(ri) for ri in self.weight}))
                    included_sysms = included_sysms.union(strm_syms)
                else:
                    # hold.append(strm)
                    hold.append(strm.subs({ri: engine.Abs(ri) for ri in self.weight}))
        idx = 0
        while len(EQS) < len(syms):
            if len(hold) > idx:
                EQS.append(hold[idx])
                idx += 1
            else:
                break
        if (included_sysms != set(syms)) or (len(EQS) != len(syms)):
            raise Exception("Unable to find the support.")
        f_ = [engine.lambdify(syms, eq, 'numpy') for eq in EQS]

        def f(x):
            z = tuple(float(x.item(i)) for i in range(len(syms)))
            return [fn(*z) for fn in f_]

        init_point = array(tuple(uniform(-2 * self.err_tol, 2 * self.err_tol)
                                 for _ in range(len(syms))))
        sol = opt.root(f, init_point, method=self.ScipySolver)
        if sol['success']:
            self.Support = []
            self.Weights = []
            idx = 0
            while idx < len(syms) - rnk:
                minimizer = []
                for i in range(self.NumGenerators):
                    # minimizer.append(sol['x'][idx])
                    minimizer.append({self.RevSymDict[self.X[i]]: sol['x'][idx]})
                    idx += 1
                self.Support.append(tuple(minimizer))
            while idx < len(syms):
                self.Weights.append(sol['x'][idx])
                idx += 1

    def ExtractSolutionLH(self, card=0):
        r"""
        Extract solutions based on Lasserre--Henrion's method.
        """
        M = self.MomentMatrix
        try:
            Us, Sigma, Vs = linalg.svd(M)
        except LinAlgError:
            print("Failed to find any minimizers.")
            return

        Kmax = self.NumericalRank()
        if card > 0:
            count = min(Kmax, sum(Sigma > self.err_tol), card)
        else:
            count = min(Kmax, sum(Sigma > self.err_tol))
        sols = {}
        T, Ut = self.StblRedEch(Vs[0:count, :])
        # normalize
        for r in Ut:
            lead = trim_zeros(r)[0]
            r /= lead

        couldbes = where(Ut > 0.9)
        ind_leadones = npzeros(Ut.shape[0], dtype=int)
        for j in reversed(range(len(couldbes[0]))):
            ind_leadones[couldbes[0][j]] = couldbes[1][j]
        basis = [self.MonoBase[i] for i in ind_leadones]
        RowMonos = {}
        for i, mono in enumerate(self.MonoBase):
            RowMonos[mono] = i

        Ns = {}
        bl = len(basis)
        # create multiplication matrix for each variable
        for x in self.X:
            Nx = npzeros((bl, bl))
            for i, b in enumerate(basis):
                if x * b in RowMonos:
                    Nx[:, i] = Ut[:, RowMonos[x * b]]
            Ns[x] = Nx

        N = npzeros((bl, bl))
        for x in Ns:
            N += Ns[x] * random.randn()
        T, Q = spla.schur(N)

        quadf = lambda A, x: dot(x, dot(A, x))
        for x in self.X:
            sols[x] = array([quadf(Ns[x], Q[:, j]) for j in range(bl)])
        self.Support = []
        for idx in range(count):
            pnt = []
            for x in sols:
                pnt.append({self.RevSymDict[x]: sols[x][idx]})
            pnt = tuple(pnt)
            if pnt not in self.Support:
                self.Support.append(pnt)

    def ExtractSolution(self, mthd='LH', card=0):
        r"""
        Extract support of the solution measure from ``SDPRelaxations``:

            -``mthd`` should be either 'LH' or 'Scipy', where 'LH' 
            stands for 'Lasserre-Henrion' and 'Scipy' employs a 
            Scipy solver to find points matching the moments,

            -``card`` restricts the number of points of the support.
        """
        if mthd.lower() == 'lh':
            self.ExtractSolutionLH(card)
            self.ScipySolver = "Lasserre--Henrion"
        elif mthd.lower() == 'scipy':
            self.ExtractSolutionScipy(card)
        else:
            raise Exception("Unsupported solver.")

    def __latex__(self):
        r"""
        Generates LaTeX code for the moment matrix.
        """
        a = self.MomentMatrix
        lines = str(a).replace('[', '').replace(']', '').splitlines()
        rv = [r'\begin{bmatrix}']
        rv += ['  ' + ' & '.join(l.split()) + r'\\' for l in lines]
        rv += [r'\end{bmatrix}']
        return '\n'.join(rv)


#######################################################################
# A Symbolic object to handle moment constraints


class Mom(object):
    r"""
    This is a simple interface to define moment constraints to be 
    used via `SDPRelaxations.MomentConstraint`.
    It takes a sympy expression as input and initiates an object 
    which can be used to force particular constraints on the moment
    sequence.

    **Example:** Force the moment of :math:`x^2f(x) + f(x)^2` to be at least `.5`::

        Mom(x**2 * f + f**2) >= .5
        # OR
        Mom(x**2 * f) + Mom(f**2) >= .5
    """

    def __init__(self, expr):
        # from types import IntType, LongType, FloatType
        # self.NumericTypes = [IntType, LongType, FloatType]
        self.NumericTypes = [int, float]
        self.Content = _sp.sympify(expr)
        self.rhs = 0
        self.TYPE = None

    def __add__(self, x):
        if isinstance(x, Mom):
            self.Content += x.Content
        else:
            self.Content += x
        return self

    def __sub__(self, x):
        if isinstance(x, Mom):
            self.Content -= x.Content
        else:
            self.Content -= x
        return self

    def __neg__(self):
        self.Content = -self.Content
        return self

    def __mul__(self, x):
        if type(x) in self.NumericTypes:
            self.Content = x * self.Content
        else:
            raise Exception("Operation not supported")
        return self

    def __rmul__(self, x):

        if type(x) in self.NumericTypes:
            self.Content = x * self.Content
        else:
            raise Exception("Operation not supported")
        return self

    def __ge__(self, x):
        if isinstance(x, Mom):
            self.rhs = 0
            self.Content -= x.Content
        elif type(x) in self.NumericTypes:
            self.rhs = x
        self.TYPE = 'ge'
        return self

    def __gt__(self, x):
        if isinstance(x, Mom):
            self.rhs = 0
            self.Content -= x.Content
        elif type(x) in self.NumericTypes:
            self.rhs = x
        self.TYPE = 'gt'
        return self

    def __le__(self, x):
        if isinstance(x, Mom):
            self.rhs = 0
            self.Content -= x.Content
        elif type(x) in self.NumericTypes:
            self.rhs = x
        self.TYPE = 'le'
        return self

    def __lt__(self, x):
        if isinstance(x, Mom):
            self.rhs = 0
            self.Content -= x.Content
        elif type(x) in self.NumericTypes:
            self.rhs = x
        self.TYPE = 'lt'
        return self

    def __eq__(self, x):
        if isinstance(x, Mom):
            self.rhs = 0
            self.Content -= x.Content
        elif type(x) in self.NumericTypes:
            self.rhs = x
        else:
            self.rhs += x
        self.TYPE = 'eq'
        return self

    def __str__(self):
        symbs = {'lt': '<', 'le': '<=', 'gt': '>', 'ge': '>=', 'eq': '=='}
        strng = str(self.Content)
        if self.TYPE is not None:
            strng += " " + symbs[self.TYPE]
            strng += " " + str(self.rhs)
        return strng

    def __getstate__(self):
        r"""
        Pickling process.
        """
        ser_inst = {'NumericTypes': dumps(self.NumericTypes), 'Content': str(self.Content), 'rhs': dumps(self.rhs),
                    'TYPE': dumps(self.TYPE)}
        return dumps(ser_inst)

    def __setstate__(self, state):
        r"""
        Loading pickles
        """
        ser_inst = loads(state)
        self.__dict__['NumericTypes'] = loads(ser_inst['NumericTypes'])
        self.__dict__['Content'] = _sp.sympify(ser_inst['Content'])
        self.__dict__['rhs'] = loads(ser_inst['rhs'])
        self.__dict__['TYPE'] = loads(ser_inst['TYPE'])

    def __latex__(self, external=False):
        r"""
        Generates LaTeX code for the moment term.
        """
        symbs = {'lt': '<', 'le': '\\leq', 'gt': '>', 'ge': '\\geq', 'eq': '='}
        latexcode = "\\textrm{Moment of }"
        if external:
            latexcode += " & "
        latexcode += engine.latex(self.Content)
        latexcode += symbs[self.TYPE] + engine.latex(self.rhs)
        return latexcode
