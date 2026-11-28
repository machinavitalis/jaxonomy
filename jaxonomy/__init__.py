# SPDX-License-Identifier: MIT

from typing import TYPE_CHECKING

from . import _init  # noqa: F401
from .framework import (
    LeafSystem,
    DiagramBuilder,
    ImplicitLoopSolve,
    Parameter,
    parameters,
    ports,
    submodel_function,
)
from .framework.validation import validate_diagram
from .framework.state_machine_builder import StateMachineBuilder
from .backend import numpy_api as backend, set_backend

from .simulation import (
    BatchSimulationResults,
    Simulator,
    clear_simulate_cache,
    compare_results,
    event_time_gradient,
    event_time_jacobian,
    event_times_gradient,
    multi_event_time_gradient,
    simulate,
    simulate_batch,
    simulate_distributed,
    simulate_cloud,
    Decay,
    simulate_jacfwd,
    scalar_cost_simulate,
    simulate_static_sweep,
    simulate_with_event_time_grad,
    estimate_batch_cost,
    estimate_max_major_steps,
    ODESolver,
    ODESolverOptions,
    SimulatorOptions,
    vmap_event_time_gradient,
    vmap_event_times_gradient,
)
from . import uq
from . import analysis
from .analysis import influence_graph
from .precision import (
    precision_info,
    assert_float64_active,
    PrecisionInfo,
    precision_policy,
    active_precision_policy,
)
from .jit_cache import enable_persistent_jit_cache
from .version import __version__

if TYPE_CHECKING:  # what ``_LAZY`` loads on use, for static tools
    from . import acausal, library
    from .cli import load_model, load_model_from_dir
    from .library.linear_system import LinearizedSystem, linearize
    from .library.linearization_workflow import discretize, with_observer
    from .library.nmpc import trajopt

# Loaded on first use (PEP 562): the block library, the trajectory optimiser,
# the model loader and the acausal compiler (``jaxonomy.acausal``, a submodule
# below) are heavy, and many processes never touch them.
_LAZY = {
    "trajopt": ".library.nmpc",
    "linearize": ".library.linear_system",
    "LinearizedSystem": ".library.linear_system",
    "discretize": ".library.linearization_workflow",
    "with_observer": ".library.linearization_workflow",
    "load_model": ".cli",
    "load_model_from_dir": ".cli",
}


def __getattr__(name):
    import importlib
    import importlib.util

    if name in _LAZY:
        value = getattr(importlib.import_module(_LAZY[name], __name__), name)
    elif not name.startswith("_") and importlib.util.find_spec(f"{__name__}.{name}") is not None:
        value = importlib.import_module(f".{name}", __name__)  # a submodule, as ``jaxonomy.library``
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_LAZY) | set(__all__))


__all__ = [
    "__version__",
    "load_model",
    "load_model_from_dir",
    "linearize",
    "LinearizedSystem",
    "discretize",
    "with_observer",
    "LeafSystem",
    "DiagramBuilder",
    "ImplicitLoopSolve",
    "StateMachineBuilder",
    "BatchSimulationResults",
    "Simulator",
    "SimulatorOptions",
    "event_time_gradient",
    "event_time_jacobian",
    "event_times_gradient",
    "multi_event_time_gradient",
    "simulate",
    "clear_simulate_cache",
    "compare_results",
    "simulate_batch",
    "simulate_distributed",
    "simulate_cloud",
    "Decay",
    "simulate_jacfwd",
    "scalar_cost_simulate",
    "simulate_static_sweep",
    "simulate_with_event_time_grad",
    "trajopt",
    "estimate_batch_cost",
    "estimate_max_major_steps",
    "ODESolver",
    "ODESolverOptions",
    "backend",
    "set_backend",
    "Parameter",
    "parameters",
    "ports",
    "validate_diagram",
    "acausal",
    "uq",
    "analysis",
    "influence_graph",
    "precision_info",
    "assert_float64_active",
    "PrecisionInfo",
    "precision_policy",
    "active_precision_policy",
    "submodel_function",
    "enable_persistent_jit_cache",
    "vmap_event_time_gradient",
    "vmap_event_times_gradient",
]
