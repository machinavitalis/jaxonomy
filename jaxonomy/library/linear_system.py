# SPDX-License-Identifier: MIT

"""Blocks and utilities for working with linear systems."""

from abc import ABC, abstractmethod
from functools import partial
from typing import TYPE_CHECKING, Any, Optional
import dataclasses
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from ..framework import LeafSystem, parameters
from ..logging import logger
from jaxonomy.lazy_loader import LazyLoader
from jaxonomy.framework.error import StaticError, ErrorCollector
from jaxonomy.backend import numpy_api as npa

if TYPE_CHECKING:
    import control
    import scipy.signal as signal
else:
    control = LazyLoader(
        "control", globals(), "control"
    )  # For formatting state-space systems

    signal = LazyLoader(
        "signal", globals(), "scipy.signal"
    )  # For converting transfer functions to state-space

__all__ = [
    "LTISystem",
    "LTISystemDiscrete",
    "TransferFunction",
    "TransferFunctionDiscrete",
    "linearize",
    "PID",
    "PIDContinuous",
    "Derivative",
    "derivative_filter",
    "LinearizedSystem",
]


def _reshape(A, B, C, D):
    # Size checks. UI allows vectors, but here we need matrices, so reshape as needed.
    # Accept plain lists/scalars too — __init__ passes the raw constructor args
    # (the initialize() path already resolves them to arrays).
    A, B, C, D = npa.asarray(A), npa.asarray(B), npa.asarray(C), npa.asarray(D)
    if len(A.shape) == 1:
        n = 1
        A = A.reshape((n, n))
    else:
        n = A.shape[0]
    if len(B.shape) == 1:
        m = 1
        B = B.reshape((n, m))
    else:
        m = B.shape[1]
    if len(C.shape) == 1:
        p = 1
        C = C.reshape((p, n))
    else:
        p = C.shape[0]
    if len(D.shape) == 1:
        D = D.reshape((p, m))

    assert A.shape == (n, n)
    assert B.shape == (n, m)
    assert C.shape == (p, n)
    assert D.shape == (p, m)

    return A, B, C, D, n, m, p


class LTISystemBase(LeafSystem, ABC):
    """Base class for linear time-invariant systems."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.declare_input_port()  # Single input port (u)

    @abstractmethod
    def _eval_output(self, time, state, *inputs, **params):
        """Evaluate the output of the system. Contonuous and discrete systems have
        different implementations."""
        pass

    @property
    @abstractmethod
    def ss(self):
        """State-space representation of the system."""
        pass

    def __repr__(self):
        return self.ss.__repr__()

    def __str__(self):
        return self.ss.__str__()

    def _repr_latex_(self):
        return self.ss._repr_latex_()

    def get_feedthrough(self):
        return [(0, 0)] if self.is_feedthrough else []

    def _init_state(self, A, B, C, D, initialize_states=None):
        (self.A, self.B, self.C, self.D, self.n, self.m, self.p) = _reshape(A, B, C, D)

        self.is_feedthrough = bool(not npa.allclose(D, 0.0))
        self.scalar_output = self.p == 1

        if initialize_states is None:
            initialize_states = npa.zeros(self.n)
        else:
            initialize_states = npa.array(initialize_states)
        # Broadcast to size (n,) if only a scalar-valued list, numpy array,
        # jax array, or float is provided at initialization
        if initialize_states.size == 1 and self.n > 1:
            initialize_states = npa.ones(self.n) * initialize_states.ravel()

        self.initialize_states = initialize_states


class LTISystem(LTISystemBase):
    """Continuous-time linear time-invariant system.

    Implements the following system of ODEs:
    ```
        ẋ = Ax + Bu
        y = Cx + Du
    ```

    Input ports:
        (0) u: Input vector of size m

    Output ports:
        (0) y: Output vector of size p.  Note that this is feedthrough from the input
            port if and only if D is nonzero.

    Parameters:
        A: State matrix of size n x n
        B: Input matrix of size n x m
        C: Output matrix of size p x n
        D: Feedthrough matrix of size p x m
        initialize_states: Initial state vector of size n (default: 0)
    """

    @parameters(dynamic=["A", "B", "C", "D"], static=["initialize_states"])
    def __init__(self, A, B, C, D, initialize_states=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._output_port_idx = self.declare_output_port(
            self._eval_output
        )  # Single output port (y)
        self._continuous_state_id = (
            self.declare_continuous_state()
        )  # Single continuous state (x)
        # Expose the state-space matrices immediately. They are otherwise only
        # populated in initialize() (at context-creation time), which made
        # ``linearize(...).to_lti().A`` raise AttributeError before simulation;
        # initialize() re-derives them from the resolved parameters.
        (self.A, self.B, self.C, self.D, self.n, self.m, self.p) = _reshape(A, B, C, D)

    def _init_state(self, A, B, C, D, initialize_states=None):
        super()._init_state(A, B, C, D, initialize_states)
        self.configure_output_port(
            self._output_port_idx,
            self._eval_output,
            default_value=npa.zeros(self.p) if self.p > 1 else 0.0,
            requires_inputs=self.is_feedthrough,
        )
        self.configure_continuous_state(
            self._continuous_state_id,
            ode=self.ode,
            default_value=self.initialize_states,
        )

    def initialize(self, A, B, C, D, initialize_states=None, **kwargs):
        self._init_state(A, B, C, D, initialize_states)
        self.parameters["A"].set(self.A)
        self.parameters["B"].set(self.B)
        self.parameters["C"].set(self.C)
        self.parameters["D"].set(self.D)

    def _eval_output(self, time, state, *inputs, **params):
        return self._eval_output_base(params["C"], params["D"], state, *inputs)

    def _eval_output_base(self, C, D, state, *inputs):
        x = state.continuous_state
        y = npa.matmul(C, npa.atleast_1d(x))

        if self.is_feedthrough:
            (u,) = inputs
            y += npa.matmul(D, npa.atleast_1d(u))

        # Handle the special case of scalar output
        if self.scalar_output:
            y = npa.atleast_1d(y)[0]

        return y

    def ode(self, time, state, u, **params):
        x = state.continuous_state
        A, B = params["A"], params["B"]
        Ax = npa.matmul(A, npa.atleast_1d(x))
        Bu = npa.matmul(B, npa.atleast_1d(u))
        return Ax + Bu

    @property
    def ss(self):
        """State-space representation of the system."""
        return control.ss(self.A, self.B, self.C, self.D)


class TransferFunction(LTISystem):
    """Continuous-time LTI system specified as a transfer function.

    The transfer function is converted to state-space form using `scipy.signal.tf2ss`.
    https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.tf2ss.html

    The resulting system will be in canonical controller form with matrices
    (A, B, C, D), which are then used to create an LTISystem.  Note that this only
    supports single-input, single-output systems.

    Input ports:
        (0) u: Input vector (scalar)

    Output ports:
        (0) y: Output vector (scalar).  Note that this is feedthrough from the input
            port iff D is nonzero.

    Parameters:
        num: Numerator polynomial coefficients, in descending powers of s
        den: Denominator polynomial coefficients, in descending powers of s
    """

    # tf2ss is not implemented in jax.scipy.signal so num and den can't be
    # dynamic parameters.
    @parameters(static=["num", "den"])
    def __init__(self, num, den, *args, **kwargs):
        A, B, C, D = signal.tf2ss(num, den)
        self._num = num
        self._den = den
        super().__init__(A, B, C, D, *args, **kwargs)

    def initialize(self, num, den, **kwargs):
        A, B, C, D = signal.tf2ss(num, den)
        self._num = num
        self._den = den
        self._init_state(A, B, C, D)
        self.parameters["A"].set(self.A)
        self.parameters["B"].set(self.B)
        self.parameters["C"].set(self.C)
        self.parameters["D"].set(self.D)


class PID(LTISystem):
    """Continuous-time PID controller.

    The PID controller is implemented as a state-space system with matrices
    (A, B, C, D), which are then used to create a (second-order) LTISystem.
    Note that this only supports single-input, single-output PID controllers.

    The PID controller implements the following control law:
    ```
        u = kp * e + ki * ∫e + kd * ė
    ```
    where e is the error signal, and ∫e and ė are the integral and derivative
    of the error signal, respectively.

    With a filter coefficient of `n` (to make the transfer function proper), the
    state-space form of the system is:
    ```
    A = [[0, 1], [0, -n]]
    B = [[0], [1]]
    C = [[ki * n, (kp * n + ki) - (kp + kd * n) * n]]
    D = [[kp + kd * n]]
    ```

    Since D is nonzero, the block is feedthrough.

    Input ports:
        (0) e: Error signal (scalar)

    Output ports:
        (0) u: Control signal (scalar)

    Parameters:
        kp: Proportional gain
        ki: Integral gain
        kd: Derivative gain
        n: Derivative filter coefficient
        initial_state: Initial state of the integral term (default: 0)
    """

    @parameters(
        dynamic=["kp", "ki", "kd", "n"],
        static=["initial_state"],
    )
    def __init__(
        self,
        kp,
        ki,
        kd,
        n,
        initial_state=0.0,
        enable_external_initial_state=False,
        **kwargs,
    ):
        if enable_external_initial_state:
            raise NotImplementedError(
                "External initial state not yet implemented for PID"
            )

        A, B, C, D = self._get_abcd(kp, ki, kd, n)
        initialize_states = npa.array([initial_state, 0.0])
        super().__init__(A, B, C, D, initialize_states=initialize_states, **kwargs)

    def _get_abcd(self, kp, ki, kd, n):
        A = npa.array([[0.0, 1.0], [0.0, -n]])
        B = npa.array([[0.0], [1.0]])
        C = npa.array([(ki * n), ((kp * n + ki) - (kp + kd * n) * n)])
        D = npa.array([(kp + kd * n)])
        return A, B, C, D

    def _eval_output(self, time, state, *inputs, **params):
        kp, ki, kd, n = params["kp"], params["ki"], params["kd"], params["n"]

        A, B, C, D = self._get_abcd(kp, ki, kd, n)
        A, B, C, D, _, _, _ = _reshape(A, B, C, D)

        return self._eval_output_base(C, D, state, *inputs)

    def ode(self, time, state, u, **params):
        kp, ki, kd, n = params["kp"], params["ki"], params["kd"], params["n"]

        A, B, C, D = self._get_abcd(kp, ki, kd, n)
        A, B, C, D, _, _, _ = _reshape(A, B, C, D)

        return super().ode(time, state, u, A=A, B=B)

    def initialize(self, kp, ki, kd, n, initial_state, **kwargs):
        A, B, C, D = self._get_abcd(kp, ki, kd, n)
        initialize_states = npa.array([initial_state, 0.0])
        self._init_state(A, B, C, D, initialize_states)


#: Alias for :class:`PID` — continuous-time PID controller.
#: ``PIDContinuous`` is provided for symmetry with ``PIDDiscrete``.
PIDContinuous = PID


class Derivative(LTISystem):
    """Causal estimate of the derivative of a signal in continuous time.

    This is implemented as a state-space system with matrices (A, B, C, D),
    which are then used to create a (first-order) LTISystem.  Note that this
    only supports single-input, single-output derivative blocks.

    The derivative is implemented as a filter with a filter coefficient of `N`,
    which is used to construct the following proper transfer function:
    ```
        H(s) = Ns / (s + N)
    ```
    As N -> ∞, the transfer function approaches a pure differentiator.  However,
    this system becomes increasingly stiff and difficult to integrate, so it is
    recommended to select a value of N based on the time scales of the system.

    From the transfer function, `scipy.signal.tf2ss` is used to convert to
    state-space form and create an LTISystem.

    Input ports:
        (0) u: Input (scalar)

    Output ports:
        (0) y: Output (scalar), estimating the time derivative du/dt
    """

    # tf2ss is not implemented in jax.scipy.signal so filter_coefficient can't be
    # a dynamic parameter.
    @parameters(static=["filter_coefficient"])
    def __init__(self, filter_coefficient=100, *args, **kwargs):
        N = filter_coefficient
        num = [N, 0]
        den = [1, N]
        A, B, C, D = signal.tf2ss(num, den)
        super().__init__(A, B, C, D, *args, **kwargs)

    def _eval_output(self, time, state, *inputs, **params):
        return self._eval_output_base(self.C, self.D, state, *inputs)

    def ode(self, time, state, u, **params):
        return super().ode(time, state, u, A=self.A, B=self.B)

    def initialize(self, filter_coefficient, **kwargs):
        N = filter_coefficient
        num = [N, 0]
        den = [1, N]

        A, B, C, D = signal.tf2ss(num, den)
        self._init_state(A, B, C, D)

    def check_types(
        self,
        context,
        error_collector: ErrorCollector = None,
    ):
        inputs = self.collect_inputs(context)
        (u,) = inputs

        if not npa.ndim(u) == 0:
            with ErrorCollector.context(error_collector):
                raise StaticError(
                    message="Derivative must have scalar input.",
                    system=self,
                )


@dataclass
class LinearizedSystem:
    """
    State-space linearization result.

    For a continuous-time linsys (``dt is None``):

        dx/dt = Ax + Bu,    y = Cx + Du

    For a discrete-time linsys (``dt`` is a positive float — produced by
    :func:`jaxonomy.library.linearization_workflow.discretize`):

        x[k+1] = Ax[k] + Bu[k],    y[k] = Cx[k] + Du[k]

    Attributes:
        A: State matrix (n_states, n_states)
        B: Input matrix (n_states, n_inputs)
        C: Output matrix (n_outputs, n_states)
        D: Feedthrough matrix (n_outputs, n_inputs)
        operating_point: dict with state and input values
                         used for linearization
        dt: Sampling period in seconds when the linsys is discrete-time;
            ``None`` for continuous-time. Default ``None`` so existing
            constructor calls remain byte-equivalent.
        delays: For :func:`linearize`, the delay each ZeroOrderHold and
            TransportDelay on the path adds, by block name path, in seconds:
            ``linearize`` passes them with gain 1 and leaves the delay to the
            caller (half the sample period for a ZeroOrderHold, its
            ``delay_seconds`` for a TransportDelay). Empty when
            ``pade_order > 0`` put them in the model.
    """
    A: Any   # jax.Array
    B: Any
    C: Any
    D: Any
    operating_point: dict
    dt: Optional[float] = None
    delays: dict = dataclasses.field(default_factory=dict)

    def __repr__(self) -> str:
        # The generated dataclass repr dumps the full A/B/C/D arrays (~100
        # lines for a modest model), which buries slips like printing a bound
        # method.  Report shapes and the time base instead.
        n = getattr(self.A, "shape", (None,))[0]
        m = getattr(self.B, "shape", (None, None))[-1]
        p = getattr(self.C, "shape", (None,))[0]
        return (
            f"{type(self).__name__}(n_states={n}, n_inputs={m}, "
            f"n_outputs={p}, dt={self.dt!r})"
        )

    @property
    def is_discrete(self) -> bool:
        """True if this LinearizedSystem carries a sampling period."""
        return self.dt is not None

    def to_lti(self) -> "LTISystem":
        """Convert to Jaxonomy LTISystem block."""
        return LTISystem(
            A=self.A, B=self.B, C=self.C, D=self.D
        )

    def eigenvalues(self):
        """
        Compute eigenvalues of A matrix.
        Returns complex array of shape (n_states,).
        """
        import jax.numpy as jnp
        return jnp.linalg.eigvals(self.A)

    @property
    def is_stable(self) -> bool:
        """
        True if the system is stable.  For continuous-time linsys
        (``dt is None``) the criterion is ``Re(eig(A)) < 0``; for a
        discrete-time linsys (``dt is not None``) it is
        ``|eig(A)| < 1``.
        """
        import jax.numpy as jnp
        eigs = self.eigenvalues()
        if self.dt is None:
            return bool(jnp.all(jnp.real(eigs) < 0))
        return bool(jnp.all(jnp.abs(eigs) < 1.0))

    def to_scipy_lti(self):
        """Convert to :class:`scipy.signal.StateSpace` for frequency-domain analysis.

        Returns a ``scipy.signal.StateSpace`` object, which supports MIMO systems
        (multiple inputs and/or multiple outputs) as well as SISO systems.  Use this
        for Bode plots, Nyquist diagrams, step/impulse responses, etc.

        Note:
            ``scipy.signal.lti`` is SISO-only and is **not** used here.
            ``scipy.signal.StateSpace`` (a subclass of ``lti``) is the correct target
            for state-space (A, B, C, D) representations with any number of I/Os.

        Requires scipy to be installed.
        """
        try:
            from scipy import signal
            import numpy as np
            return signal.StateSpace(
                np.array(self.A), np.array(self.B),
                np.array(self.C), np.array(self.D),
            )
        except ImportError:
            raise ImportError(
                "scipy is required for to_scipy_lti(). "
                "Install with: pip install scipy"
            )


# A pytree, so ``jax.vmap(lambda p: linearize(...))`` returns one
# LinearizedSystem whose matrices carry the grid axis first (a family of
# models; ``eigenvalues()`` then gives every member's poles).
jax.tree_util.register_pytree_node(
    LinearizedSystem,
    lambda s: (
        (s.A, s.B, s.C, s.D, s.operating_point),
        (s.dt, tuple(sorted(s.delays.items()))),
    ),
    lambda aux, children: LinearizedSystem(
        *children, dt=aux[0], delays=dict(aux[1])
    ),
)


class _restore_input_ports:
    """Put every input port of ``system`` (and of its subsystems) back as it
    was on entry, on a normal exit or an exception: fixed to the same value,
    or not fixed.  ``InputPort.fixed`` unfixes a port on exit whatever it was
    before, and an exception inside a traced residual skips any restore that
    follows it."""

    def __init__(self, system):
        self.ports = []
        todo = [system]
        while todo:
            sys_ = todo.pop()
            self.ports.extend(sys_.input_ports)
            todo.extend(getattr(sys_, "nodes", ()))

    def __enter__(self):
        self.saved = [
            (p, p.is_fixed, p._callback, p.default_value, p.prerequisites_of_calc)
            for p in self.ports
        ]
        return self

    def __exit__(self, *exc):
        for port, was_fixed, callback, default, prereqs in self.saved:
            if not was_fixed:
                if port.is_fixed:
                    port.unfix()
                continue
            port._callback = callback
            port.default_value = default
            port.prerequisites_of_calc = prereqs
            port.is_fixed = True
        return False


def linearize(
    system,
    base_context,
    name: str = None,
    output_index: int = None,
    input_port = None,
    output_port = None,
    *,
    pade_order: int = 0,
    input_value=None,
) -> "LinearizedSystem":
    """Linearize the system about an operating point specified by the base context.

    ``input_value`` is the input at the operating point; by default, what
    ``input_port`` evaluates to in ``base_context``.  Passing it (e.g. the
    ``u`` of a :func:`findop` result) linearizes at that input without
    fixing the port, which is what lets ``jax.vmap`` sweep the input over a
    grid: the result is then one LinearizedSystem whose matrices carry the
    grid axis first, a family of models (``eigenvalues()`` gives each one's
    poles).  Every input port is left fixed or not as it was on entry, also
    when linearization fails.

    Blocks with no continuous-time linearization are never zeroed in silence.
    A ZeroOrderHold or a TransportDelay on the path from the input or a state
    to a state or the output gets the standard continuous treatment: gain 1
    (Simulink's default, Padé order 0), with the delay it adds reported in
    ``LinearizedSystem.delays``; ``pade_order=n`` instead puts an order-``n``
    Padé approximant of each delay into the model, as ``n`` extra states per
    signal element appended after the system's own. Every other discrete or
    discontinuous block on the path (UnitDelay, a discrete filter, Quantizer,
    Relay, ...) is held at its operating-point output, i.e. zero gain, and
    named in one warning.

    Note: Deprecated return type. Previously returned LTISystem directly, now returns 
    a LinearizedSystem object. Use `.to_lti()` on the result if you need an LTISystem block.
    """
    if input_port is None:
        assert len(system.input_ports) == 1, (
            "Linearization requires specifying input_port for systems with multiple inputs. "
            f"System {system.name} has {len(system.input_ports)} input ports."
        )
        input_port = system.input_ports[0]

    if output_port is None:
        if len(system.output_ports) > 1:
            if output_index is None:
                logger.warning(
                    "Multiple output ports detected when linearizing system %s, "
                    "using first port as output",
                    system.name,
                )
        if output_index is None:
            output_index = 0
        output_port = system.output_ports[output_index]

    with _restore_input_ports(system):
        return _linearize(
            system, base_context, input_port, output_port, pade_order, input_value
        )


def _linearize(system, base_context, input_port, output_port, pade_order, input_value):
    xc0 = base_context.continuous_state
    u0 = jnp.asarray(
        input_port.eval(base_context) if input_value is None else input_value
    )
    if not jnp.issubdtype(u0.dtype, jnp.inexact):
        port_name = ".".join([*input_port.system.name_path, input_port.name])
        raise TypeError(
            f"linearize(): input port {port_name} carries a value of shape "
            f"{u0.shape} and dtype {u0.dtype}; linearize perturbs the input, "
            f"so it needs a floating-point array."
        )

    # --- validate operating point ---
    from jax.flatten_util import ravel_pytree
    import warnings
    import jax.core

    xc0_flat, _ = ravel_pytree(xc0)

    # T-109-followup-linearize-traceable: gate the host-side guards
    # behind a non-tracer check so ``jax.jit(linearize)`` /
    # ``jax.grad(linearize)`` can trace cleanly. Under any trace
    # (``jit``'s ``DynamicJaxprTracer``, ``grad``'s ``LinearizeTracer``,
    # ``vmap``'s ``BatchTracer``) the ``isfinite`` check and the
    # equilibrium-residual warning are no-ops: they exist purely to
    # give a human a clearer error/warning at eager call time, not to
    # enforce a runtime invariant. The traced path returns the same
    # A/B/C/D Jacobians (which are the actual mathematical output);
    # the user's outer driver is free to run an in-trace
    # ``jnp.isfinite`` check downstream if they want one.
    #
    # Note: we use ``isinstance(x, jax.core.Tracer)`` rather than
    # ``jax.core.is_concrete(x)`` because the latter returns ``True``
    # for ``LinearizeTracer`` (the grad pass), where ``float(x)`` still
    # blows up with ``ConcretizationTypeError``. The ``Tracer`` base
    # class is the reliable cross-trace marker.
    def _is_traced(x):
        return isinstance(x, jax.core.Tracer)

    _concrete = not _is_traced(xc0_flat)

    if _concrete and not bool(jnp.all(jnp.isfinite(xc0_flat))):
        raise ValueError(
            f"linearize(): operating-point state x0 contains non-finite values "
            f"({xc0_flat}). Ensure the base_context has a valid continuous state."
        )

    passed, held = _blocks_without_continuous_linearization(
        system, input_port, output_port
    )
    if held:
        warnings.warn(
            "linearize(): these blocks have no continuous-time linearization "
            "and were held at their operating-point output (zero gain): "
            + ", ".join(f"{_block_label(b)} ({type(b).__name__})" for b in held)
            + ". Linearize a discrete-time model, or replace them with a "
            "continuous equivalent, for their dynamics.",
            UserWarning,
            stacklevel=3,
        )
    delays = {
        _block_label(b): _delay_of(b, base_context) for b in passed
    }
    pade = (
        [_pade_realization(delays[_block_label(b)], pade_order) for b in passed]
        if pade_order > 0 else []
    )
    if pade:
        with input_port.fixed(u0), _pass_through(passed):
            u_in0 = [jnp.asarray(b.input_ports[0].eval(base_context)) for b in passed]
        z0 = tuple(
            # Padé states at the equilibrium of the delay's input.
            jnp.kron(jnp.ravel(u), jnp.asarray(np.linalg.solve(-Ap, Bp))[:, 0])
            for (Ap, Bp, _, _), u in zip(pade, u_in0)
        )
        xc0 = (xc0, z0)

    # Map from (state, inputs) to (state derivatives, outputs)
    @jax.jit
    def f(xc, u):
        if pade:
            xc, z = xc
        context = base_context.with_continuous_state(xc)
        with input_port.fixed(u), _pass_through(passed, pade, z if pade else None) as zdot:
            xdot = system.eval_time_derivatives(context)
            y = output_port.eval(context)
            if pade:
                xdot = (xdot, tuple(zd(context) for zd in zdot))
        return xdot, y

    # --- equilibrium check: warn if ẋ(x0, u0) is not near zero ---
    xdot0, _ = f(xc0, u0)
    xdot0_flat, _ = ravel_pytree(xdot0)
    if not _is_traced(xdot0_flat):
        residual = float(jnp.max(jnp.abs(xdot0_flat)))
        if residual > 1e-4:
            warnings.warn(
                f"linearize(): the operating point does not appear to be an equilibrium — "
                f"max|ẋ(x₀, u₀)| = {residual:.3e}. "
                f"The returned A, B, C, D are exact Jacobians at this point, but a "
                f"physically meaningful linearization requires ẋ(x₀, u₀) ≈ 0. "
                f"Consider finding an equilibrium first (e.g. by simulating to steady state).",
                UserWarning,
                stacklevel=3,
            )

    @jax.jit
    def jac(xc, u):
        primals, tangents = jax.jvp(f, (xc0, u0), (xc, u))
        return tangents

    A, B, C, D = _jvp_to_ss(jac, xc0, u0)
    operating_point = {"x": xc0[0] if pade else xc0, "u": u0}

    return LinearizedSystem(
        A=A, B=B, C=C, D=D, operating_point=operating_point,
        delays={} if pade else delays,
    )


def _block_label(block) -> str:
    return ".".join(block.name_path)


def _blocks_without_continuous_linearization(system, input_port, output_port):
    """Leaves on a path from the input or a state to a state or the output
    that have no continuous-time linearization: ``(passed, held)``, the
    ZeroOrderHold / TransportDelay blocks passed with gain 1 and the others,
    held at their operating-point output."""
    from ..framework.diagram import Diagram
    from ..framework.flatten import (
        leaf_connections, _resolve_input_locator, _resolve_output_locator,
    )
    from .dynamics import TransportDelay, ZeroOrderHold
    from .nonlinearities import Quantizer

    if not isinstance(system, Diagram):
        return [], []
    leaves = list(system.leaf_systems)
    downstream, upstream = {}, {}
    for (in_sys, _), (out_sys, _) in leaf_connections(system):
        downstream.setdefault(out_sys.system_id, set()).add(in_sys.system_id)
        upstream.setdefault(in_sys.system_id, set()).add(out_sys.system_id)

    def _entry_leaves(port):
        if port.system is system:  # an exported diagram port
            locs = [loc for loc, i in system._input_port_map.items() if i == port.index]
            return {leaf.system_id for loc in locs
                    for leaf, _ in _resolve_input_locator(system, loc)}
        return {port.system.system_id}

    def _exit_leaf(port):
        if port.system is system:
            loc = next(loc for loc, i in system._output_port_map.items() if i == port.index)
            return {_resolve_output_locator(system, loc)[0].system_id}
        return {port.system.system_id}

    states = {leaf.system_id for leaf in leaves if leaf.has_continuous_state}

    def _reach(start, edges):
        seen, todo = set(start), list(start)
        while todo:
            for nxt in edges.get(todo.pop(), ()):
                if nxt not in seen:
                    seen.add(nxt)
                    todo.append(nxt)
        return seen

    on_path = _reach(_entry_leaves(input_port) | states, downstream) & _reach(
        _exit_leaf(output_port) | states, upstream
    )
    passed, held = [], []
    for leaf in leaves:
        if leaf.system_id not in on_path:
            continue
        if isinstance(leaf, (ZeroOrderHold, TransportDelay)):
            passed.append(leaf)
        elif (
            leaf.has_discrete_state
            or any(getattr(p, "cache_index", None) is not None for p in leaf.output_ports)
            # A block whose output follows a mode (Relay, a state machine).
            # A zero crossing alone only locates a kink (Saturate, Abs).
            or getattr(leaf, "_default_mode", None) is not None
            or isinstance(leaf, Quantizer)
        ):
            held.append(leaf)
    return passed, held


def _delay_of(block, context) -> float:
    from .dynamics import ZeroOrderHold

    if isinstance(block, ZeroOrderHold):
        return float(block.dt) / 2.0  # the average delay of a sample-and-hold
    return float(np.asarray(context[block.system_id].parameters["delay_seconds"]))


def _pade_realization(tau: float, order: int):
    """State-space realization of the order-``order`` Padé approximant of
    ``exp(-s tau)`` (controllable canonical form)."""
    from math import factorial

    n = int(order)
    c = [
        factorial(2 * n - k) * factorial(n)
        / (factorial(2 * n) * factorial(k) * factorial(n - k))
        for k in range(n + 1)
    ]
    den = np.array([c[k] * tau**k for k in range(n + 1)])  # ascending in s
    num = np.array([c[k] * (-tau) ** k for k in range(n + 1)])
    a, b = den / den[n], num / den[n]
    D = b[n]
    resid = b - D * a
    A = np.zeros((n, n))
    A[:-1, 1:] = np.eye(n - 1)
    A[-1, :] = -a[:n]
    B = np.zeros((n, 1))
    B[-1, 0] = 1.0
    C = resid[:n].reshape(1, n)
    return A, B, C, np.array([[D]])


class _pass_through:
    """Within the block, each ``passed`` block's output is its input (gain 1),
    or with Padé realizations its approximant driven by its input; yields the
    Padé state derivative callbacks."""

    def __init__(self, passed, pade=(), z=None):
        self.passed, self.pade, self.z = passed, pade, z

    def __enter__(self):
        self.saved = [b.output_ports[0]._callback for b in self.passed]
        zdots = []
        for j, block in enumerate(self.passed):
            port_in = block.input_ports[0]
            if self.pade:
                Ap, Bp, Cp, Dp = (jnp.asarray(M) for M in self.pade[j])
                z = self.z[j]

                def _out(ctx, port_in=port_in, z=z, Cp=Cp, Dp=Dp):
                    u = jnp.asarray(port_in.eval(ctx))
                    m = u.size
                    y = jnp.kron(jnp.eye(m), Cp) @ z + Dp[0, 0] * jnp.ravel(u)
                    return y.reshape(u.shape).astype(u.dtype)

                def _zdot(ctx, port_in=port_in, z=z, Ap=Ap, Bp=Bp):
                    u = jnp.ravel(jnp.asarray(port_in.eval(ctx)))
                    m = u.size
                    return jnp.kron(jnp.eye(m), Ap) @ z + jnp.kron(jnp.eye(m), Bp) @ u

                zdots.append(_zdot)
            else:
                def _out(ctx, port_in=port_in):
                    return port_in.eval(ctx)
            block.output_ports[0]._callback = _out
        return zdots

    def __exit__(self, *exc):
        for block, cb in zip(self.passed, self.saved):
            block.output_ports[0]._callback = cb
        return False


def derivative_filter(N, dt, filter_type="forward"):
    """Discrete filter coefficients that approximate a time derivative.

    filter_type: "forward", "backward", "bilinear", or "none"

    This is used by the DerivativeDiscrete and PIDDiscrete blocks to
    create recursive filters for estimating the derivative of a signal.
    """

    # Unfiltered forward Euler (finite differencing)
    if filter_type == "none":
        b = [1, -1]
        a = [dt, 0]
    # Filtered forward Euler
    elif filter_type == "forward":
        b = [N, -N]
        a = [1, (N * dt - 1)]
    # Filtered backward Euler
    elif filter_type == "backward":
        b = [N, -N]
        a = [(1 + N * dt), -1]
    # Filtered bilinear transform
    elif filter_type == "bilinear":
        b = [2 * N, -2 * N]
        a = [(2 + N * dt), (-2 + N * dt)]
    else:
        raise ValueError(f"Unknown filter type {filter_type}")

    return b, a


@partial(jax.jit, static_argnums=(0,))
def _jvp_to_ss(J, xc0, u0):
    """Create a state-space realization from a function that evaluates the jacobian-vector product of a system.

    The ordering is not unique, but is deterministically chosen by the order of the flattened state vector produced
    by `ravel_pytree`."""
    from jax.flatten_util import ravel_pytree

    vec, unflatten = ravel_pytree(xc0)
    # A scalar (0-d) input, as a Gain or an Integrator gives, is one entry.
    u_vec, u_unflatten = ravel_pytree(u0)
    _, y0 = J(xc0, u0)  # One forward evaluation
    y0, _ = ravel_pytree(y0)

    n = vec.size
    p = u_vec.size
    m = y0.size
    A = jnp.zeros((n, n))
    B = jnp.zeros((n, p))
    C = jnp.zeros((m, n))
    D = jnp.zeros((m, p))

    ucp = u_unflatten(jnp.zeros_like(u_vec))
    for i in range(n):
        xcp = jnp.zeros_like(vec).at[i].set(1.0)
        xdot, y = J(unflatten(xcp), ucp)
        xdot, _ = ravel_pytree(xdot)
        y, _ = ravel_pytree(y)
        A = A.at[:, i].set(xdot)
        C = C.at[:, i].set(y)

    xcp = jnp.zeros_like(vec)
    for i in range(p):
        ucp = u_unflatten(jnp.zeros_like(u_vec).at[i].set(1.0))
        xdot, y = J(unflatten(xcp), ucp)
        xdot, _ = ravel_pytree(xdot)
        y, _ = ravel_pytree(y)
        B = B.at[:, i].set(xdot)
        D = D.at[:, i].set(y)

    return (A, B, C, D)


class LTISystemDiscrete(LTISystemBase):
    """Discrete-time linear time-invariant system.

    Implements the following system of ODEs:
    ```
        x[k+1] = A x[k] + B u[k]
        y[k] = C x[k] + D u[k]
    ```

    Input ports:
        (0) u[k]: Input vector of size m

    Output ports:
        (0) y[k]: Output vector of size p.  Note that this is feedthrough from the
                  input port if and only if D is nonzero.

    Parameters:
        A: State matrix of size n x n
        B: Input matrix of size n x m
        C: Output matrix of size p x n
        D: Feedthrough matrix of size p x m
        dt: Sampling period
        initialize_states: Initial state vector of size n (default: 0)
    """

    @parameters(dynamic=["A", "B", "C", "D"], static=["initialize_states"])
    def __init__(self, A, B, C, D, dt, initialize_states=None, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.dt = dt
        self.declare_periodic_update(
            self._update,
            period=dt,
            offset=0.0,
        )

        self._output_port_idx = self.declare_output_port(
            self._eval_output
        )  # Single output port (y)

    def _init_state(self, A, B, C, D, initialize_states=None):
        super()._init_state(A, B, C, D, initialize_states)
        self.declare_discrete_state(
            default_value=self.initialize_states,
        )  # Single discrete state (x)
        self.configure_output_port(
            self._output_port_idx,
            self._eval_output,
            period=self.dt,
            offset=0.0,
            default_value=npa.zeros(self.p) if self.p > 1 else 0.0,
            requires_inputs=self.is_feedthrough,
        )

    def initialize(self, A, B, C, D, initialize_states=None, **kwargs):
        self._init_state(A, B, C, D, initialize_states)
        self.parameters["A"].set(self.A)
        self.parameters["B"].set(self.B)
        self.parameters["C"].set(self.C)
        self.parameters["D"].set(self.D)

    def _eval_output(self, time, state, *inputs, **params):
        x = state.discrete_state
        # Read the matrices into locals. Assigning them onto ``self`` lets a
        # tracer escape the trace it belongs to: the next concrete use of
        # ``self.C`` (a re-trace, or ``ss``) then converts a dead tracer and
        # raises TracerArrayConversionError. Surfaced by an FMU slave, which
        # re-traces once per communication step.
        C, D = params["C"], params["D"]
        y = npa.matmul(C, npa.atleast_1d(x))

        if self.is_feedthrough:
            (u,) = inputs
            y += npa.matmul(D, npa.atleast_1d(u))

        # Handle the special case of scalar output
        if self.scalar_output:
            y = y[0]

        return y

    def _update(self, time, state, u, **params):
        x = state.discrete_state
        A, B = params["A"], params["B"]  # locals, not self — see _eval_output
        Ax = npa.matmul(A, npa.atleast_1d(x))
        Bu = npa.matmul(B, npa.atleast_1d(u))
        return Ax + Bu

    @property
    def ss(self):
        """State-space representation of the system."""
        return control.ss(self.A, self.B, self.C, self.D, self.dt)


class TransferFunctionDiscrete(LTISystemDiscrete):
    """Implements a Discrete Time Transfer Function.

    https://en.wikipedia.org/wiki/Z-transform#Transfer_function

    The resulting system will be in canonical controller form with matrices
    (A, B, C, D), which are then used to create an LTISystem.  Note that this only
    supports single-input, single-output systems.

    Input ports:
        (0) u[k]: Input vector (scalar)

    Output ports:
        (0) y[k]: Output vector (scalar). Note that this is feedthrough from the input
            port if and only if D is nonzero.

    Parameters:
        dt:
            Sampling period of the discrete system.
        num:
            Numerator polynomial coefficients, in descending powers of z
        den:
            Denominator polynomial coefficients, in descending powers of z
        initialize_states:
            Initial state vector (default: 0)
    """

    # tf2ss is not implemented in jax.scipy.signal so num and den can't be
    # dynamic parameters.
    @parameters(static=["num", "den"])
    def __init__(self, dt, num, den, initialize_states=None, *args, **kwargs):
        A, B, C, D = signal.tf2ss(num, den)
        super().__init__(A, B, C, D, dt, initialize_states, *args, **kwargs)

    def _eval_output(self, time, state, *inputs, **params):
        return super()._eval_output(
            time, state, *inputs, A=self.A, B=self.B, C=self.C, D=self.D
        )

    def _update(self, time, state, u, **params):
        return super()._update(time, state, u, A=self.A, B=self.B)

    def initialize(self, num, den, **kwargs):
        A, B, C, D = signal.tf2ss(num, den)
        self._init_state(A, B, C, D)
