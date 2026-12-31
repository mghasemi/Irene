"""Irene: polynomial optimization via SOS, SONC and geometric-programming hierarchies."""

from importlib.metadata import PackageNotFoundError, version as _dist_version

try:
    __version__ = _dist_version("Irene")
except PackageNotFoundError:  # running from a source tree with no installed metadata
    __version__ = "1.6.0"

from .base import LaTeX
from .sdp import sdp
from .relaxations import SDPRelaxations, SDRelaxSol, Mom
from .sosonc import SOSONCRelaxations, SOSONCRelaxSol
from .dsdp import DSDPRelaxations, DSDPMeanRelaxation, DSDPKKTRelaxation
from .grouprings import *
from .program import *
from .matrices import *
from .telemetry import timed, TelemetryContext, get_telemetry, clear_telemetry, export_json
from .residual_certificate import (
    optimality_parameters,
    local_residual,
    global_residual,
    matrix_representation,
    positive_definite_correction,
    hermite_interpolation,
    derivative_bounds,
    minimizer_count_bound,
    minimizer_separation_constant,
    minimizer_separation_bound,
    theorem_1_1_bound,
    corollary_1_2_bound,
)
from .matrix_sos import MatrixSOSResult, matrix_sos_margin
from .residual_reduction import ResidualReductionResult, certify_with_residual
from .sparse_moment import (ToricSetup, toric_ideal, deg_A, moment_indices,
                            prolongations, SparseMomentSDP, SparseMomentResult,
                            test_theorem_327, RankTestResult,
                            solve_algorithm1, Algorithm1Result,
                            SparseBorderBasis, SparseRootsResult,
                            RandomizedSingleRootResult, randomized_single_root,
                            recover_all_sparse_roots, solve_sparse_real_roots)
