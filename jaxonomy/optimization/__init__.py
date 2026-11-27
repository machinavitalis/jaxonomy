# SPDX-License-Identifier: MIT

from typing import TYPE_CHECKING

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
from .parameter_tuning import tune_parameters, TuningResult, co_design, CoDesignResult, CoDesignStep
from .worst_case import WorstCase, worst_case_search
from .pareto import ParetoFront, ParetoStep, non_dominated, pareto_front
from .implicit import implicit_solver

# The RL environment is built on flax and Brax, and importing Brax imports
# MuJoCo and MJX: they load on first use of one of these names, not with the
# package. Each is None where flax or Brax is not installed.
_RL_NAMES = ("PolicyTraining", "RLEnv", "mlp_policy", "train_policy")

if TYPE_CHECKING:  # what the names are, for readers of the source and the API reference
    from .rl_env import PolicyTraining, RLEnv, mlp_policy, train_policy


def __getattr__(name):
    if name not in _RL_NAMES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    try:
        from . import rl_env
    except ImportError:  # flax / brax not installed
        values = dict.fromkeys(_RL_NAMES)
    else:
        values = {n: getattr(rl_env, n) for n in _RL_NAMES}
    globals().update(values)
    return values[name]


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
    "CoDesignStep",
    "WorstCase",
    "worst_case_search",
    "ParetoFront",
    "non_dominated",
    "pareto_front",
    "ParetoStep",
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
