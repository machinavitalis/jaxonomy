# SPDX-License-Identifier: MIT

from .bake_off import BakeOff, bake_off
from .compare import RunComparison, SignalComparison, Tolerance, compare_results
from .convergence import ToleranceConvergence, tolerance_convergence
from .batch import (
    attach_provenance_to_batch,
    BatchCostEstimate,
    BatchMember,
    BatchSimulationResults,
    BatchStepMetrics,
    estimate_batch_cost,
    simulate_batch,
)
from .fast_restart import FastRestartSimulator, RecompileWarning, fast_restart
from .simulate_distributed import simulate_distributed
from .simulator import (
    clear_simulate_cache,
    estimate_max_major_steps,
    Simulator,
    simulate,
    simulate_jacfwd,
    scalar_cost_simulate,
)
from .simulate_variants import simulate_variant_sweep
from .trajectory import Trajectory, record_trajectory, trajectory_grid
from .static_sweep import SweepKernel, simulate_static_sweep
from .cloud_runner import simulate_cloud
from .testing_systems import Decay
from ..backend import ODESolver, ODESolverOptions


from .dae_drift import (
    algebraic_row_mask,
    compute_constraint_residual,
    constraint_residual_norm,
)
from .errors import SimulationError
from .early_stop import EarlyStop, EarlyStopWarning, EventBurst
from .results_recorder import RecordingCutWarning
from .event_gradient import (
    event_time_gradient,
    event_time_jacobian,
    event_times_gradient,
    multi_event_time_gradient,
    simulate_with_event_time_grad,
    vmap_event_time_gradient,
    vmap_event_times_gradient,
)
from .lazy_results import LazyResults
from .timing import SimulateTimings
from .provenance import (
    bundle_results,
    compare_manifests,
    diff_models,
    ModelDiff,
    ParameterChange,
    compute_provenance,
    load_manifest,
    ManifestMismatch,
    MovedPart,
    moved_parts,
    ProvenanceManifest,
    ResultsWithProvenance,
    verify_manifest,
)
from .sliding_mode import SlidingMode, SlidingModeWarning
from .step_sizes import MinStep, StepCollapse, StepSizeProfile, step_size_profile
from .seeding import (
    derive_block_seed,
    member_seed,
    seed_context,
    unseeded_random_blocks,
    UnseededRandomBlockError,
    UnseededRandomWarning,
)
from .types import (
    ResultsOptions,
    SimulationResults,
    SimulatorOptions,
    ResultsMode,
)

__all__ = [
    "BakeOff",
    "bake_off",
    "ToleranceConvergence",
    "tolerance_convergence",
    "algebraic_row_mask",
    "attach_provenance_to_batch",
    "BatchCostEstimate",
    "BatchMember",
    "BatchSimulationResults",
    "BatchStepMetrics",
    "bundle_results",
    "clear_simulate_cache",
    "compare_manifests",
    "compare_results",
    "RunComparison",
    "SignalComparison",
    "Tolerance",
    "diff_models",
    "ModelDiff",
    "ParameterChange",
    "compute_constraint_residual",
    "compute_provenance",
    "constraint_residual_norm",
    "derive_block_seed",
    "EarlyStop",
    "EarlyStopWarning",
    "RecordingCutWarning",
    "estimate_batch_cost",
    "estimate_max_major_steps",
    "EventBurst",
    "event_time_gradient",
    "event_time_jacobian",
    "event_times_gradient",
    "fast_restart",
    "FastRestartSimulator",
    "RecompileWarning",
    "Decay",
    "load_manifest",
    "ManifestMismatch",
    "MovedPart",
    "moved_parts",
    "member_seed",
    "multi_event_time_gradient",
    "ODESolver",
    "ODESolverOptions",
    "LazyResults",
    "ProvenanceManifest",
    "ResultsOptions",
    "ResultsMode",
    "ResultsWithProvenance",
    "seed_context",
    "SimulationError",
    "SimulateTimings",
    "SimulationResults",
    "simulate",
    "SlidingMode",
    "SlidingModeWarning",
    "MinStep",
    "StepCollapse",
    "StepSizeProfile",
    "step_size_profile",
    "simulate_batch",
    "simulate_distributed",
    "simulate_cloud",
    "simulate_jacfwd",
    "scalar_cost_simulate",
    "record_trajectory",
    "Trajectory",
    "trajectory_grid",
    "simulate_static_sweep",
    "SweepKernel",
    "simulate_variant_sweep",
    "simulate_with_event_time_grad",
    "Simulator",
    "SimulatorOptions",
    "unseeded_random_blocks",
    "UnseededRandomBlockError",
    "UnseededRandomWarning",
    "verify_manifest",
    "vmap_event_time_gradient",
    "vmap_event_times_gradient",
]
