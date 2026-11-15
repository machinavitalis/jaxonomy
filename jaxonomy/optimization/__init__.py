# SPDX-License-Identifier: MIT

from .framework import (
    DistributionConfig,
    Evosax,
    Optax,
    OptaxWithStochasticVars,
    Optimizable,
    OptimizableWithStochasticVars,
    OptimizationResult,
    Scipy,
    NLopt,
    IPOPT,
    Transform,
    CompositeTransform,
    IdentityTransform,
    LogTransform,
    LogitTransform,
    NegativeNegativeLogTransform,
    NormalizeTransform,
)
from .framework.base.metrics import MetricsWriter
from .multi_start import MultiStart, MultiStartResult
from .sensitivity import compute_sensitivity, SensitivityResult
from .confidence import compute_confidence_intervals, ConfidenceIntervalResult
from .validation import (
    fit_percent,
    free_run,
    FreeRunResult,
    whiteness_test,
    WhitenessResult,
    validation_report,
    ValidationReport,
    detrend,
    tare,
    Tare,
    resample,
)
from .objectives import (
    ise_objective,
    lqr_objective,
    tracking_mse,
    weighted_sum,
)
from .pid_autotuning import (
    AutoTuner,
    FilterChoice,
    GainSchedule,
    LightlyDampedMode,
    NotchSuggestion,
    SetpointWeights,
    StepCheck,
    StepSearch,
    StepTarget,
    tune_gain_schedule,
)
from .training import Trainer
from .parameter_tuning import tune_parameters, TuningResult, co_design, CoDesignResult
from .worst_case import WorstCase, worst_case_search
from .pareto import ParetoFront, non_dominated, pareto_front
from .implicit import implicit_solver

# RLEnv requires optional heavy dependencies (flax, brax).
# Import lazily so missing deps don't break the rest of jaxonomy.optimization.
try:
    from .rl_env import PolicyTraining, RLEnv, mlp_policy, train_policy
except ImportError:  # flax / brax not installed
    RLEnv = PolicyTraining = mlp_policy = train_policy = None  # type: ignore[assignment,misc]

__all__ = [
    "Trainer",
    "Optimizable",
    "OptimizableWithStochasticVars",
    "OptimizationResult",
    "Optax",
    "OptaxWithStochasticVars",
    "Scipy",
    "Evosax",
    "NLopt",
    "IPOPT",
    "DistributionConfig",
    "MetricsWriter",
    "AutoTuner",
    "FilterChoice",
    "GainSchedule",
    "LightlyDampedMode",
    "NotchSuggestion",
    "SetpointWeights",
    "StepCheck",
    "StepSearch",
    "StepTarget",
    "tune_gain_schedule",
    "tune_parameters",
    "TuningResult",
    "co_design",
    "CoDesignResult",
    "WorstCase",
    "worst_case_search",
    "ParetoFront",
    "non_dominated",
    "pareto_front",
    "implicit_solver",
    "MultiStart",
    "MultiStartResult",
    "compute_sensitivity",
    "SensitivityResult",
    "compute_confidence_intervals",
    "ConfidenceIntervalResult",
    "fit_percent",
    "free_run",
    "FreeRunResult",
    "whiteness_test",
    "WhitenessResult",
    "validation_report",
    "ValidationReport",
    "detrend",
    "tare",
    "Tare",
    "resample",
    "ise_objective",
    "lqr_objective",
    "tracking_mse",
    "weighted_sum",
    "Transform",
    "CompositeTransform",
    "IdentityTransform",
    "LogTransform",
    "LogitTransform",
    "NegativeNegativeLogTransform",
    "NormalizeTransform",
    "RLEnv",
    "PolicyTraining",
    "mlp_policy",
    "train_policy",
]
