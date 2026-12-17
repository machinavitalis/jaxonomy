# SPDX-License-Identifier: MIT

"""Blocks and utilities for working with linear systems."""

from abc import ABC, abstractmethod
import contextlib
from functools import partial
from typing import TYPE_CHECKING, Any, Literal, Optional
import dataclasses
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from ..framework import DependencyTicket, LeafSystem, parameters
from ..framework.system_base import UpstreamEvalError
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


_ANTI_WINDUP_METHODS = ("none", "back_calc", "clamping")


def _check_anti_windup(block, method, gain, min_gain=0.0):
    """Refuse an unknown anti-windup method, or a back-calculation time
    constant at or below ``min_gain`` (0, or half the sample period for a
    discrete block, below which the correction overshoots every tick)."""
    if method not in _ANTI_WINDUP_METHODS:
        raise ValueError(
            f"{block}: anti_windup_method must be one of "
            f"{_ANTI_WINDUP_METHODS!r}; got {method!r}"
        )
    if method == "back_calc" and isinstance(gain, (int, float)) and gain <= min_gain:
        raise ValueError(
            f"{block}: anti_windup_gain, the back-calculation time constant Tt, "
            f"must be above {min_gain:g} s; got {gain!r}"
        )


def _configure_anti_windup(block, name, parameters, min_gain=0.0):
    """Take the block's anti-windup method from its static parameter, as a
    context is created: one set on the built block (``Parameter.set``) runs
    from the next context, as any static parameter does. A block built
    without one has no such parameter and keeps ``"none"``."""
    method = parameters.get("anti_windup_method")
    if method is None:
        return
    _check_anti_windup(name, method, parameters.get("anti_windup_gain"), min_gain)
    block._anti_windup_method = method if block._limited else "none"


def _clip(u, output_min, output_max):
    """``u`` within the output limits that are set (``None``: no limit)."""
    if output_max is not None:
        u = npa.minimum(u, output_max)
    if output_min is not None:
        u = npa.maximum(u, output_min)
    return u


def _per_ki(correction, ki):
    """``correction`` to the integral term ``ki * e_int``, as a change of
    ``e_int``: divided by ``ki`` (no change where ``ki`` is 0, which has no
    integral term to wind up). Written with ``min`` and ``max`` and no
    comparison, so the update stays within the smooth operations code
    generators take: ``m`` is exactly 1 for ``|ki| >= 1e-12``, where the
    result is exactly ``correction / ki``, and 0 at ``ki = 0``."""
    m = npa.minimum(1.0, npa.maximum(ki, -ki) * 1e12)
    return m * correction / (ki + (1.0 - m))


def _integral_rate(method, e, u_unsat, u_sat, ki, tt, layer=None):
    """The rate of change of the error integral that ``ki`` multiplies,
    under the anti-windup ``method``, given the output before (``u_unsat``)
    and after (``u_sat``) the limits.

    ``"back_calc"``: ``e - (u_unsat - u_sat) / (ki tt)``: while saturated,
    the integral term ``ki * integral`` approaches the value that gives the
    saturated output with time constant ``tt``, whatever ``ki``.
    ``"clamping"``: 0 while the output is saturated and the integral term
    would push it further into the limit, ``e`` otherwise. With ``layer``
    (an output amount), the rate falls linearly from ``e`` at the limit to
    0 at ``layer`` beyond it instead of switching: in continuous time a
    clamped integrator slides along the limit, and a switch there would
    hold an adaptive solver to steps of a fraction of a microsecond.
    ``"none"``: ``e``.

    The clamping is written with ``abs``, ``max``, ``min`` and arithmetic, no
    comparison, ``sign`` or ``where``, so the update stays within the
    operations code generators take (a discrete PID's step lowers to C). It
    selects what the comparisons selected, exactly (see :func:`_pushing`).
    """
    if method == "back_calc":
        return e - _per_ki((u_unsat - u_sat) / tt, ki)
    if method == "clamping":
        excess = u_unsat - u_sat
        pushing = _pushing(ki * e, excess)
        if layer is None:
            return _unless_pushing(e, pushing)
        fade = npa.minimum(npa.maximum(1.0 - npa.abs(excess) / layer, 0.0), 1.0)
        return e * (pushing * fade + (1.0 - pushing))
    return e


def _unit_sign(x):
    """``sign(x)`` without a comparison, exactly, and with no derivative, as
    ``sign`` has none. ``x`` scaled by powers of two that take the smallest
    subnormal to 1 and held within [-1, 1] is exactly -1, 0 or 1 (an infinite
    ``x`` its sign, a NaN 0 through the integer, as a comparison with NaN is
    false); taken through an integer, it carries no tangent, so a gradient
    never meets the scaling."""
    info = npa.finfo(npa.result_type(x, 1.0))
    scaled = npa.minimum(
        npa.maximum(x * (1.0 / info.tiny) * float(2.0**info.nmant), -1.0), 1.0
    )
    return scaled.astype(npa.int32).astype(scaled.dtype)


def _pushing(term_rate, excess):
    """1 where the output is beyond a limit (``excess`` nonzero) and the
    integral term moves (``term_rate``, ``ki * e``) the same way, deeper into
    it; 0 elsewhere: the product of the two signs is 1 exactly there and 0 or
    -1 elsewhere. It has no derivative, as the comparisons it replaces had
    none."""
    return npa.maximum(_unit_sign(term_rate) * _unit_sign(excess), 0.0)


def _unless_pushing(x, pushing):
    """``x`` where ``pushing`` is 0, 0 where it is 1: ``x`` times 1 or 0, which
    is exact, so a sum it is added to rounds as it did with a ``where`` (fused
    or not, a product by 1 adds nothing to round)."""
    return x * (1.0 - pushing)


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
        (1) The initial state, when ``enable_external_initial_state`` is
            True. It is read once, when the context is created, and does
            not feed through to the output.

    Output ports:
        (0) u: Control signal (scalar)
        (1) integrator, when ``enable_output_integrator`` is True: the
            integral of the error that ``ki`` multiplies (``u = kp e +
            ki * integrator + kd * filtered de/dt``), ``n x[0] + x[1]`` of
            the realization above; it starts at ``n * initial_state``.

    Parameters:
        kp: Proportional gain
        ki: Integral gain
        kd: Derivative gain
        n: Derivative filter coefficient
        initial_state: Initial state of the integral term (default: 0)
        enable_external_initial_state: Take the initial state from input
            port 1 instead of the ``initial_state`` parameter (default:
            False).
        enable_output_integrator: Add output port 1, the integrator, so a
            run can record it (default: False).
        output_min: Lower limit of the control signal; ``None`` (default)
            for none. With either limit set, port 0 is the limited signal.
        output_max: Upper limit of the control signal; ``None`` (default)
            for none.
        anti_windup_method: What the integrator does while the output is
            limited (default ``"none"``: it integrates the error as if it
            were not). A no-op unless ``output_min`` or ``output_max`` is
            set.

            * ``"back_calc"``: back-calculation. The integrator is fed
              ``e - (u - u_limited) / (ki * anti_windup_gain)``, so the
              integral term approaches the value that gives the limited
              output with time constant ``anti_windup_gain``.
            * ``"clamping"``: conditional integration. The integrator
              stops while the output is limited and the error would drive
              it further into the limit.
        anti_windup_gain: The back-calculation time constant ``Tt``, in
            seconds (default 1.0); a common choice is between
            ``sqrt(Ti Td)`` and ``Ti = kp / ki``.
    """

    @parameters(
        dynamic=["kp", "ki", "kd", "n", "output_min", "output_max"],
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
        enable_output_integrator=False,
        output_min: Optional[float] = None,
        output_max: Optional[float] = None,
        anti_windup_method: Literal["none", "back_calc", "clamping"] = "none",
        anti_windup_gain: float = 1.0,
        **kwargs,
    ):
        _check_anti_windup("PID", anti_windup_method, anti_windup_gain)
        A, B, C, D = self._get_abcd(kp, ki, kd, n)
        initialize_states = npa.array([initial_state, 0.0])
        super().__init__(A, B, C, D, initialize_states=initialize_states, **kwargs)
        self._limited = output_min is not None or output_max is not None
        self._anti_windup_method = anti_windup_method if self._limited else "none"
        if anti_windup_method != "none":
            # Declared only when asked for, so a PID without anti-windup keeps
            # the parameters (and the document and fingerprint) it had.
            self.declare_static_parameter("anti_windup_method", anti_windup_method)
            self.declare_dynamic_parameter("anti_windup_gain", anti_windup_gain)
        self.initial_state_index = None
        if enable_external_initial_state:
            self.initial_state_index = self.declare_input_port()
        self.integrator_output_index = None
        if enable_output_integrator:
            self.integrator_output_index = self.declare_output_port(
                self._eval_integrator,
                name="integrator",
                requires_inputs=False,
                prerequisites_of_calc=[DependencyTicket.xc],
            )

    def _eval_integrator(self, time, state, *inputs, **params):
        x = state.continuous_state
        return params["n"] * x[0] + x[1]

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

        # the error only; an initial-state port is not read here
        u = self._eval_output_base(C, D, state, *inputs[:1])
        if self._limited:
            u = _clip(u, params.get("output_min"), params.get("output_max"))
        return u

    def ode(self, time, state, u, *_initial_state, **params):
        kp, ki, kd, n = params["kp"], params["ki"], params["kd"], params["n"]

        A, B, C, D = self._get_abcd(kp, ki, kd, n)
        A, B, C, D, _, _, _ = _reshape(A, B, C, D)

        xdot = super().ode(time, state, u, A=A, B=B)
        if self._anti_windup_method == "none":
            return xdot
        # The integral I = n x[0] + x[1] has I' = e; anti-windup changes that
        # rate, through x[0] so that the derivative filter's state n x[1] is
        # left alone (at n = 0 there is no filter and I is x[1]).
        e = npa.reshape(u, ())
        x = state.continuous_state
        u_unsat = npa.reshape(npa.matmul(C, x), ()) + npa.reshape(D, ()) * e
        lo, hi = params.get("output_min"), params.get("output_max")
        u_sat = _clip(u_unsat, lo, hi)
        # The clamp fades out over 0.1 % of the limits' size beyond them.
        sizes = [npa.abs(lim) for lim in (lo, hi) if lim is not None]
        scale = sizes[0] if len(sizes) == 1 else npa.maximum(*sizes)
        rate = _integral_rate(
            self._anti_windup_method, e, u_unsat, u_sat, ki,
            params["anti_windup_gain"], layer=1e-3 * scale + 1e-12,
        )
        change = rate - e
        m = npa.minimum(1.0, npa.maximum(n, -n) * 1e12)
        return xdot + npa.stack([m * change / (n + (1.0 - m)), (1.0 - m) * change])

    def initialize(self, kp, ki, kd, n, initial_state, **kwargs):
        _configure_anti_windup(self, "PID", kwargs)
        A, B, C, D = self._get_abcd(kp, ki, kd, n)
        initialize_states = npa.array([initial_state, 0.0])
        self._init_state(A, B, C, D, initialize_states)
        if self.initial_state_index is not None:
            # The output reads the error only: the initial-state port
            # must not count as feedthrough.
            self.configure_output_port(
                self._output_port_idx,
                self._eval_output,
                default_value=0.0,
                requires_inputs=[0] if self.is_feedthrough else False,
                prerequisites_of_calc=(
                    [self.input_ports[0].ticket]
                    if self.is_feedthrough
                    else [DependencyTicket.nothing]
                ),
            )

    def initialize_static_data(self, context):
        """Set the initial state from the input port, if specified via config"""
        if self.initial_state_index is not None:
            try:
                initial_state = self.eval_input(context, self.initial_state_index)
                self.configure_continuous_state_default_value(
                    self._continuous_state_id,
                    npa.array([npa.reshape(initial_state, ()), 0.0]),
                )
                local_context = context[self.system_id].with_continuous_state(
                    self._default_continuous_state
                )
                context = context.with_subcontext(self.system_id, local_context)
            except UpstreamEvalError:
                # The diagram has only been partially created; the port is
                # read again when the root context is created.
                logger.debug(
                    "PID.initialize_static_data: UpstreamEvalError. "
                    "Continuing without default value initialization."
                )
        return super().initialize_static_data(context)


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
        delay: A pure delay of the whole transfer, in seconds: the model
            is ``(C (sI - A)^-1 B + D) e^{-s delay}``. :func:`linearize` sets
            it to the sum of the TransportDelay blocks in ``delays`` when
            each lies in series on every path from the input to the output
            and on no loop inside the system, so that the delays factor out
            of the transfer; ``0.0`` otherwise (the per-block delays are
            then left to the caller). :func:`loop_margins` and
            :func:`frequency_response` apply it.
    """
    A: Any   # jax.Array
    B: Any
    C: Any
    D: Any
    operating_point: dict
    dt: Optional[float] = None
    delays: dict = dataclasses.field(default_factory=dict)
    delay: float = 0.0

    def __repr__(self) -> str:
        # The generated dataclass repr dumps the full A/B/C/D arrays (~100
        # lines for a modest model), which buries slips like printing a bound
        # method.  Report shapes and the time base instead.
        shape = getattr(self.A, "shape", (None,))
        n = shape[-1] if len(shape) >= 2 else shape[0]
        m = getattr(self.B, "shape", (None, None))[-1]
        p = getattr(self.C, "shape", (None,))
        p = p[-2] if len(p) >= 2 else p[0]
        # A family from ``jax.vmap(linearize)`` carries its grid axes first.
        family = f"family={tuple(shape[:-2])}, " if len(shape) > 2 else ""
        return (
            f"{type(self).__name__}({family}n_states={n}, n_inputs={m}, "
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
        (s.dt, tuple(sorted(s.delays.items())), s.delay),
    ),
    lambda aux, children: LinearizedSystem(
        *children, dt=aux[0], delays=dict(aux[1]), delay=aux[2]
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
    discrete_blocks: str = "hold",
    open_at=None,
    openings=(),
    sample_time=None,
    rate_conversion: str = "zoh",
) -> "LinearizedSystem":
    """Linearize the system about an operating point specified by the base context.

    ``open_at`` (an output port of a block inside ``system``) makes it an
    analysis point: the loop is opened at that signal, the inputs it feeds
    are driven by an injected input instead, and the result is the loop
    transfer ``L`` there, from the injected input around the loop back to
    the signal, with the negative-feedback sign of :func:`loop_margins`
    (the signal returns as ``-L`` times the injected one). It is taken at
    ``base_context``, the trim of the closed loop, with the injected input
    at the signal's value there, so the opened loop stays at that trim; no
    second diagram is built. ``input_port``, ``output_port`` and
    ``input_value`` do not apply. ``openings`` (more output ports) opens
    other loops at the same time: the inputs each of those signals feeds are
    held at its value at the trim, so a cascade's inner loop is read with
    the loops outside it open, as it is designed.

    ``input_port`` defaults to the system's one input port; a system with
    several must name one. A system with none (a closed loop whose reference
    is a source) is linearized with no input: ``B`` and ``D`` have no
    columns.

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

    ``discrete_blocks="tustin"`` instead carries each single-rate discrete
    block on the path (float inputs, one output, a float discrete state
    updated at one period, no mode: a ``Notch``, a discrete filter or
    transfer function, a UnitDelay, a ``PIDController2DOF`` with its
    setpoint and measurement taken together) through its continuous equivalent at its sample
    period: the Tustin (bilinear) transform of its linearization, prewarped
    at the frequency of its pole nearest the unit circle when that pole is
    complex (so a notch or resonant filter keeps its centre frequency), plain
    otherwise.  Its states are appended after the system's own (and after
    any Padé states); one warning names the blocks and the method.  The
    equivalent reproduces the block's own response ``G(e^{jωΔt})`` (exactly
    at the prewarp frequency, through the bilinear frequency warping away
    from it), not the hold of its sampled output, whose average delay of
    ``Δt/2`` it leaves out.  Blocks that are not single-rate filters stay
    held.

    ``sample_time=Δt`` linearizes at that rate instead, as Simulink Control
    Design's ``SampleTime`` option does: the result is a discrete-time
    model (``dt`` set) whose margins and responses read directly.  Each
    single-rate sampled block on the path at that rate (a ``PIDDiscrete``,
    a discrete filter, a ``ZeroOrderHold``, ...) is carried exactly by its
    own update and its output held between ticks, and the continuous part is
    discretized by ``rate_conversion``, the zero-order hold (``"zoh"``, the
    only method): the continuous states move over a period with the
    injected input and the sampled outputs held.  The input is taken at the
    ticks and held, and the output read just after each tick.  A loop opened
    at a sampled controller's output is then the controller times the
    zero-order-hold equivalent of the plant, ``D(z) G(z)``.  A sampled block
    on the path at another rate is refused (no rate conversion between
    sample times is made); a block with no sampled realization (a
    ``Quantizer``, a ``Relay``) is held, named in one warning.
    ``pade_order`` and ``discrete_blocks="tustin"`` do not apply with it.

    Note: Deprecated return type. Previously returned LTISystem directly, now returns 
    a LinearizedSystem object. Use `.to_lti()` on the result if you need an LTISystem block.
    """
    if open_at is not None:
        if input_port is not None or output_port is not None or input_value is not None:
            raise ValueError(
                "linearize(): open_at opens the loop at a signal and linearizes "
                "from there back to it; input_port, output_port and input_value "
                "do not apply with it."
            )
        if discrete_blocks not in ("hold", "tustin"):
            raise ValueError(
                "linearize(): discrete_blocks must be 'hold' or 'tustin'; got "
                f"{discrete_blocks!r}."
            )
        sample_time = _sample_time(sample_time, rate_conversion, pade_order, discrete_blocks)
        with _restore_input_ports(system), contextlib.ExitStack() as held:
            opened = _OpenedLoop(system, open_at)
            others = [_OpenedLoop(system, sig) for sig in openings]
            # Each other loop is held open at its signal's value at the trim.
            values = [other.eval(base_context) for other in others]
            for other, value in zip(others, values):
                held.enter_context(other.fixed(value))
            opened.cuts = tuple(other.source for other in others)
            T = _linearize(
                system, base_context, opened, opened.measured, pade_order,
                None, discrete_blocks, opened=opened, sample_time=sample_time,
            )
        return dataclasses.replace(T, C=-T.C, D=-T.D)

    if input_port is None:
        if not system.input_ports:
            # A closed model: its linear model has no input columns.
            if input_value is not None:
                raise ValueError(
                    f"linearize(): {system.name} has no input port, so "
                    "input_value does not apply."
                )
            input_port = _NoInput()
        elif len(system.input_ports) > 1:
            names = ", ".join(port.name for port in system.input_ports)
            raise ValueError(
                f"linearize(): {system.name} has {len(system.input_ports)} input "
                f"ports ({names}); pass input_port=... to say which one to "
                "linearize from."
            )
        else:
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

    if discrete_blocks not in ("hold", "tustin"):
        raise ValueError(
            "linearize(): discrete_blocks must be 'hold' or 'tustin'; got "
            f"{discrete_blocks!r}."
        )
    sample_time = _sample_time(sample_time, rate_conversion, pade_order, discrete_blocks)
    with _restore_input_ports(system):
        return _linearize(
            system, base_context, input_port, output_port, pade_order,
            input_value, discrete_blocks, sample_time=sample_time,
        )


def _sample_time(sample_time, rate_conversion, pade_order, discrete_blocks):
    """``sample_time`` as a float, checked with the options it goes with;
    ``None`` for a continuous-time linearization."""
    if sample_time is None:
        return None
    if rate_conversion != "zoh":
        raise ValueError(
            "linearize(): rate_conversion must be 'zoh' (the zero-order "
            f"hold); got {rate_conversion!r}."
        )
    dt = _concrete_float(sample_time)
    if dt is None or not np.isfinite(dt) or dt <= 0:
        raise ValueError(
            "linearize(): sample_time must be a positive number of seconds "
            f"(the rate to linearize at); got {sample_time!r}."
        )
    if pade_order:
        raise ValueError(
            "linearize(): pade_order applies to a continuous-time model; "
            "with sample_time a TransportDelay is passed with its delay."
        )
    if discrete_blocks != "hold":
        raise ValueError(
            "linearize(): discrete_blocks='tustin' makes a continuous "
            "equivalent; with sample_time each sampled block is carried at "
            "its own rate."
        )
    return dt


class _NoInput:
    """The input of a system with no input port: empty, so the linear model
    has no ``B`` or ``D`` columns. Stands in for the input port
    :func:`_linearize` perturbs."""

    system = None
    name = "no input"

    def eval(self, context):
        return jnp.zeros((0,))

    @contextlib.contextmanager
    def fixed(self, u):
        yield


class _OpenedLoop:
    """The analysis point ``signal`` of ``system``, opened: every leaf input
    port the signal feeds is driven by one injected input (``fixed``), and
    the signal is measured at its source (``measured``). Stands in for the
    input port :func:`_linearize` perturbs."""

    def __init__(self, system, signal):
        from ..framework.diagram import Diagram
        from ..framework.flatten import leaf_connections, _resolve_output_locator

        if not isinstance(system, Diagram):
            raise ValueError("linearize(): open_at needs a diagram with a loop to open.")
        if getattr(signal, "direction", None) != "out":
            raise TypeError(
                "linearize(): open_at takes the output port of a block inside "
                f"the diagram (the signal to open the loop at); got {signal!r}."
            )
        src, idx = _resolve_output_locator(system, (signal.system, signal.index))
        self.connections = leaf_connections(system)
        self.source = (src, idx)
        self.consumers = [
            in_sys.input_ports[i]
            for (in_sys, i), (out_sys, j) in self.connections
            if out_sys is src and j == idx
        ]
        label = ".".join([*signal.system.name_path, signal.name])
        if not self.consumers:
            raise ValueError(
                f"linearize(): the signal {label} feeds no block inside "
                f"{system.name}, so there is no loop to open there."
            )
        self.measured = src.output_ports[idx]
        self.system = signal.system
        self.name = signal.name
        self.label = label
        self.cuts = ()  # the other loops opened with it (``openings``)

    def eval(self, context):
        return self.measured.eval(context)

    @contextlib.contextmanager
    def fixed(self, u):
        for port in self.consumers:
            port.fix_value(u)
        try:
            yield
        finally:
            for port in self.consumers:
                port.unfix()


def _series_delay(system, passed, base_context, entry, exit_id, connections, cuts=()):
    """The sum of the TransportDelay blocks in ``passed`` when each lies on
    every path from the ``entry`` leaves to the ``exit_id`` leaf and on no
    cycle (so their delays factor out of the transfer), else ``0.0``.
    ``cuts`` drops the connections out of those output locators (opened
    loops)."""
    from .dynamics import TransportDelay

    delays = [b for b in passed if isinstance(b, TransportDelay)]
    if not delays or len(delays) != len(passed):
        return 0.0
    edges = {}
    for (in_sys, _), (out_sys, j) in connections:
        if any(out_sys is c[0] and j == c[1] for c in cuts):
            continue
        edges.setdefault(out_sys.system_id, set()).add(in_sys.system_id)

    def reach(start, skip=None):
        seen, todo = set(), [s for s in start if s != skip]
        while todo:
            node = todo.pop()
            if node in seen:
                continue
            seen.add(node)
            todo.extend(n for n in edges.get(node, ()) if n != skip and n not in seen)
        return seen

    for block in delays:
        bid = block.system_id
        if bid in reach(edges.get(bid, ())):
            return 0.0  # on a loop inside the system
        if exit_id in reach(entry, skip=bid):
            return 0.0  # a path from the input to the output avoids it
    return float(sum(_delay_of(b, base_context) for b in delays))


def _linearize(
    system, base_context, input_port, output_port, pade_order, input_value,
    discrete_blocks, opened=None, sample_time=None,
):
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

    if opened is not None:
        entry = {p.system.system_id for p in opened.consumers}
    elif isinstance(input_port, _NoInput):
        entry = set()
    else:
        entry = None
    passed, held = _blocks_without_continuous_linearization(
        system, input_port, output_port, entry=entry,
    )
    if sample_time is not None:
        return _linearize_sampled(
            system, base_context, input_port, output_port, u0, passed, held,
            sample_time, opened,
        )
    converted = []
    if discrete_blocks == "tustin" and held:
        with input_port.fixed(u0), _pass_through(passed):
            for b in held:
                eq = _tustin_equivalent(b, base_context)
                if eq is not None:
                    converted.append((b, eq))
        done = {id(b) for b, _ in converted}
        held = [b for b in held if id(b) not in done]
    if held:
        warnings.warn(
            "linearize(): these blocks have no continuous-time linearization "
            "and were held at their operating-point output (zero gain): "
            + ", ".join(f"{_block_label(b)} ({type(b).__name__})" for b in held)
            + ". Linearize a discrete-time model, or replace them with a "
            "continuous equivalent, for their dynamics"
            + (
                "." if discrete_blocks == "tustin" else
                " (discrete_blocks='tustin' does so for a discrete filter)."
            ),
            UserWarning,
            stacklevel=3,
        )
    if converted:
        warnings.warn(
            "linearize(): these discrete blocks were linearized through their "
            "continuous equivalent at their sample period, by the Tustin "
            "(bilinear) transform, prewarped at the frequency of the pole "
            "nearest the unit circle when it is complex: "
            + ", ".join(
                f"{_block_label(b)} ({type(b).__name__}, dt={eq.dt:g} s, "
                + (
                    f"prewarped at {eq.prewarp:.6g} rad/s)"
                    if isinstance(eq.prewarp, float) and eq.prewarp > 0
                    else "not prewarped)" if isinstance(eq.prewarp, float)
                    else "prewarp traced)"
                )
                for b, eq in converted
            )
            + ". Their states follow the system's own; the half-sample "
            "delay of each block's held output is not included.",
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
    else:
        z0 = ()
    extra = bool(pade) or bool(converted)
    if extra:
        # Discrete equivalents in deviation form: their states are 0 at the
        # operating point.
        q0 = tuple(jnp.zeros(eq.Ac.shape[0], dtype=eq.Ac.dtype) for _, eq in converted)
        xc0 = (xc0, z0, q0)

    # Map from (state, inputs) to (state derivatives, outputs). The context is
    # an argument, not a constant, so another version of the same model (its
    # numbers changed) runs the same programs.
    @jax.jit
    def f(ctx, xc, u):
        if extra:
            xc, z, q = xc
        context = ctx.with_continuous_state(xc)
        with input_port.fixed(u), _pass_through(
            passed, pade, z if pade else None
        ) as zdot, _discrete_equivalents(converted, q if extra else ()) as qdot:
            xdot = system.eval_time_derivatives(context)
            y = output_port.eval(context)
            if extra:
                xdot = (
                    xdot,
                    tuple(zd(context) for zd in zdot),
                    tuple(qd(context) for qd in qdot),
                )
        return xdot, y

    # --- equilibrium check: warn if ẋ(x0, u0) is not near zero ---
    xdot0, _ = f(base_context, xc0, u0)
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
    def jac(ctx, x0, v0, xc, u):
        primals, tangents = jax.jvp(lambda x, v: f(ctx, x, v), (x0, v0), (xc, u))
        return tangents

    A, B, C, D = _jvp_to_ss(jac, xc0, u0, base_context)
    operating_point = {"x": xc0[0] if extra else xc0, "u": u0}

    delay = 0.0
    if passed and not pade:
        delay = _transfer_delay(
            system, base_context, input_port, output_port, passed, opened
        )

    return LinearizedSystem(
        A=A, B=B, C=C, D=D, operating_point=operating_point,
        delays={} if pade else delays, delay=delay,
    )


def _transfer_delay(system, base_context, input_port, output_port, passed, opened):
    """The pure delay of the transfer from ``input_port`` to ``output_port``
    that the TransportDelay blocks in ``passed`` add (``_series_delay``)."""
    from ..framework.diagram import Diagram
    from ..framework.flatten import leaf_connections, _resolve_input_locator

    if isinstance(input_port, _NoInput):
        return 0.0
    if opened is not None:
        entry = {p.system.system_id for p in opened.consumers}
        exit_id, connections, cuts = (
            opened.source[0].system_id, opened.connections,
            (opened.source, *opened.cuts),
        )
    elif isinstance(system, Diagram):
        connections, cuts = leaf_connections(system), ()
        if input_port.system is system:
            entry = {
                leaf.system_id
                for loc, i in system._input_port_map.items() if i == input_port.index
                for leaf, _ in _resolve_input_locator(system, loc)
            }
        else:
            entry = {input_port.system.system_id}
        exit_id = _exit_leaf_id(system, output_port)
    else:
        return 0.0
    return _series_delay(
        system, passed, base_context, entry, exit_id, connections, cuts
    )


@dataclass(frozen=True)
class _SampledRealization:
    """A single-rate sampled block at its own rate, in deviation form: at
    each tick its state moves as ``q' = Ad q + Bd u`` and its outputs, every
    port's flattened in port order, are set to ``y = Cd q + Dd u`` and held
    until the next tick, ``u`` being its input at the tick (``y0`` its
    outputs at the operating point, ``like`` each port's shape and dtype)."""

    Ad: Any
    Bd: Any
    Cd: Any
    Dd: Any
    y0: Any
    dt: float
    like: tuple


def _sampled_realization(block, context):
    """The realization of a single-rate sampled block (its outputs held
    between ticks), or ``None`` when ``block`` is not one: the blocks
    :func:`_tustin_equivalent` takes, with any number of outputs, less one
    with an output that, read between ticks, follows its input. Called with
    the system's input fixed, so the block's input evaluates."""
    from jax.flatten_util import ravel_pytree

    parts = _single_rate_parts(block, context, several_outputs=True)
    if parts is None:
        return None
    updates, outs, dt, sub, xd0, u0s = parts
    xd_flat, unravel_xd = ravel_pytree(xd0)
    splits = np.cumsum([int(np.prod(u.shape)) for u in u0s])[:-1].tolist()

    def with_state(xd):
        if not updates:
            return context
        return context.with_subcontext(
            block.system_id, sub.with_discrete_state(unravel_xd(xd))
        )

    def with_inputs(stack, u):
        for port, part, u_in in zip(block.input_ports, jnp.split(u, splits), u0s):
            stack.enter_context(port.fixed(part.reshape(u_in.shape)))

    def step(xd, u):
        # The update and the output events all read the state before the tick;
        # an output without its own event is read after it, from the new state.
        with contextlib.ExitStack() as stack:
            with_inputs(stack, u)
            ctx = with_state(xd)
            xd_next = (
                ravel_pytree(updates[0].callback(ctx).discrete_state)[0]
                if updates else xd
            )
            ys = [
                out.event.callback(ctx).cache[out.cache_index]
                if out.event is not None else out.eval(with_state(xd_next))
                for out in outs
            ]
        return xd_next, [jnp.asarray(y) for y in ys]

    def tick(xd, u):
        xd_next, ys = step(xd, u)
        return xd_next, jnp.concatenate([jnp.ravel(y) for y in ys])

    u_flat = jnp.concatenate([jnp.ravel(u) for u in u0s])
    xd_next0, ys0 = step(xd_flat, u_flat)
    y0 = jnp.concatenate([jnp.ravel(y) for y in ys0])
    (Ad, Bd), (Cd, Dd) = jax.jacfwd(tick, argnums=(0, 1))(xd_flat, u_flat)
    unheld = [out for out in outs if out.event is None]
    if unheld:
        def between(u):
            with contextlib.ExitStack() as stack:
                with_inputs(stack, u)
                return jnp.concatenate([
                    jnp.ravel(jnp.asarray(out.eval(with_state(xd_next0)))) for out in unheld
                ])

        follows = jax.jacfwd(between)(u_flat)
        if not isinstance(follows, jax.core.Tracer) and np.any(np.asarray(follows) != 0):
            return None  # not held between ticks: no sampled realization
    like = tuple((tuple(jnp.shape(y)), y.dtype) for y in ys0)
    return _SampledRealization(Ad, Bd, Cd, Dd, y0, dt, like)


class _held_outputs:
    """Within the block, each output of each sampled block is the held value
    its slice of ``yv`` gives, in the port's own shape and dtype."""

    def __init__(self, sampled, yv):
        self.sampled, self.yv = sampled, yv

    def __enter__(self):
        self.saved = [
            (port, port._callback) for b, _ in self.sampled for port in b.output_ports
        ]
        start = 0
        for block, r in self.sampled:
            for port, (shape, dtype) in zip(block.output_ports, r.like):
                size = int(np.prod(shape))
                value = self.yv[start:start + size]
                start += size

                def _out(ctx, value=value, shape=shape, dtype=dtype):
                    return value.reshape(shape).astype(dtype)

                port._callback = _out
        return self

    def __exit__(self, *exc):
        for port, cb in self.saved:
            port._callback = cb
        return False


def _linearize_sampled(
    system, base_context, input_port, output_port, u0, passed, held,
    sample_time, opened,
):
    """The discrete-time linearization at ``sample_time`` (see
    :func:`linearize`): each sampled block on the path at that rate carried
    by its own update, the continuous part discretized by zero-order hold."""
    from jax.flatten_util import ravel_pytree
    from jax.scipy.linalg import expm
    import warnings
    from .dynamics import ZeroOrderHold

    T = float(sample_time)
    candidates = [b for b in passed if isinstance(b, ZeroOrderHold)] + list(held)
    passed = [b for b in passed if not isinstance(b, ZeroOrderHold)]
    sampled, still, other_rate, back = [], [], [], []
    with input_port.fixed(u0), _pass_through(passed):
        for b in candidates:
            r = _sampled_realization(b, base_context)
            if r is None:
                (back if isinstance(b, ZeroOrderHold) else still).append(b)
            elif not np.isclose(r.dt, T, rtol=1e-9, atol=0.0):
                other_rate.append((b, r.dt))
            else:
                sampled.append((b, r))
    passed += back  # a hold with no sampled realization passes, as in continuous time
    if other_rate:
        raise ValueError(
            f"linearize(): sample_time={T:g} s, but these sampled blocks on "
            "the path run at another rate: "
            + ", ".join(
                f"{_block_label(b)} ({type(b).__name__}, every {dt:g} s)"
                for b, dt in other_rate
            )
            + ". Linearize at their rate (rate conversion between sample "
            "times is not made)."
        )
    if still:
        warnings.warn(
            "linearize(): these blocks have no sampled linearization at "
            f"{T:g} s and were held at their operating-point output (zero "
            "gain): "
            + ", ".join(f"{_block_label(b)} ({type(b).__name__})" for b in still)
            + ".",
            UserWarning,
            stacklevel=4,
        )

    xc0 = base_context.continuous_state
    x0, unravel_x = ravel_pytree(xc0)
    w0 = jnp.ravel(u0)
    y0 = (
        jnp.concatenate([jnp.ravel(r.y0) for _, r in sampled])
        if sampled else jnp.zeros(0, dtype=x0.dtype if x0.size else w0.dtype)
    )

    def F(x, w, yv):
        context = base_context.with_continuous_state(unravel_x(x))
        with input_port.fixed(w.reshape(jnp.shape(u0)).astype(jnp.asarray(u0).dtype)), \
                _pass_through(passed), _held_outputs(sampled, yv):
            xdot = ravel_pytree(system.eval_time_derivatives(context))[0] if x.size else x
            z = jnp.ravel(jnp.asarray(output_port.eval(context)))
            ins = [
                jnp.ravel(jnp.asarray(port.eval(context)))
                for block, _ in sampled for port in block.input_ports
            ]
        u_in = jnp.concatenate(ins) if ins else jnp.zeros(0, dtype=z.dtype)
        return xdot, z, u_in

    (A, Bw, E), (C, Dw, H), (Cu, Du, Fy) = jax.jacfwd(F, argnums=(0, 1, 2))(x0, w0, y0)

    def block_diag(mats, rows, cols):
        out = jnp.zeros((rows, cols), dtype=A.dtype)
        i = j = 0
        for M in mats:  # each 2-D, from jacfwd of flat vectors
            out = out.at[i:i + M.shape[0], j:j + M.shape[1]].set(M)
            i, j = i + M.shape[0], j + M.shape[1]
        return out

    n, nw, ny = x0.size, w0.size, y0.size
    nq = sum(r.Ad.shape[0] for _, r in sampled)
    nu = Cu.shape[0]
    Ad = block_diag([r.Ad for _, r in sampled], nq, nq)
    Bd = block_diag([r.Bd for _, r in sampled], nq, nu)
    Cd = block_diag([r.Cd for _, r in sampled], ny, nq)
    Dd = block_diag([r.Dd for _, r in sampled], ny, nu)

    # Zero-order hold over one period: the continuous states move with the
    # injected input and the sampled outputs held.
    M = jnp.zeros((n + nw + ny,) * 2, dtype=A.dtype)
    M = M.at[:n, :n].set(A).at[:n, n:n + nw].set(Bw).at[:n, n + nw:].set(E)
    eM = expm(M * T)
    Phi, Gw, Gy = eM[:n, :n], eM[:n, n:n + nw], eM[:n, n + nw:]

    # At a tick every sampled block reads its input from the values before
    # the tick: the continuous state, the injected input and the outputs the
    # sampled blocks held until then (``yh``), which are kept as states only
    # when one sampled block feeds another.
    keep_yh = isinstance(Fy, jax.core.Tracer) or bool(np.any(np.asarray(Fy) != 0))
    nh = ny if keep_yh else 0
    Fh = Fy if keep_yh else jnp.zeros((nu, 0), dtype=A.dtype)
    # y = Dd Cu x + Cd q + Dd Fh yh + Dd Du w
    Yx, Yq, Yh, Yw = Dd @ Cu, Cd, Dd @ Fh, Dd @ Du
    Ad_rows = [
        jnp.hstack([Phi + Gy @ Yx, Gy @ Yq, Gy @ Yh]),
        jnp.hstack([Bd @ Cu, Ad, Bd @ Fh]),
    ]
    B_rows = [Gw + Gy @ Yw, Bd @ Du]
    if keep_yh:
        Ad_rows.append(jnp.hstack([Yx, Yq, Yh]))
        B_rows.append(Yw)
    A_s = jnp.vstack(Ad_rows) if n + nq + nh else jnp.zeros((0, 0), dtype=A.dtype)
    B_s = jnp.vstack(B_rows) if n + nq + nh else jnp.zeros((0, nw), dtype=A.dtype)
    C_s = jnp.hstack([C + H @ Yx, H @ Yq, H @ Yh])
    D_s = Dw + H @ Yw

    delay = _transfer_delay(system, base_context, input_port, output_port, passed, opened) if passed else 0.0
    delays = {_block_label(b): _delay_of(b, base_context) for b in passed}
    return LinearizedSystem(
        A=A_s, B=B_s, C=C_s, D=D_s, operating_point={"x": xc0, "u": u0},
        dt=T, delays=delays, delay=delay,
    )


def _exit_leaf_id(system, output_port):
    from ..framework.flatten import _resolve_output_locator

    if output_port.system is system:
        loc = next(loc for loc, i in system._output_port_map.items() if i == output_port.index)
        return _resolve_output_locator(system, loc)[0].system_id
    return _resolve_output_locator(system, (output_port.system, output_port.index))[0].system_id


def _block_label(block) -> str:
    return ".".join(block.name_path)


def _blocks_without_continuous_linearization(system, input_port, output_port, entry=None):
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

    entry = _entry_leaves(input_port) if entry is None else set(entry)
    on_path = _reach(entry | states, downstream) & _reach(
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


@dataclass(frozen=True)
class _DiscreteEquivalent:
    """Continuous equivalent of a discrete block, in deviation form about
    its operating-point input ``u0`` and output ``y0``."""

    Ac: Any
    Bc: Any
    Cc: Any
    Dc: Any
    u0: Any
    y0: Any
    dt: float
    prewarp: Any  # rad/s; 0.0 for plain Tustin


def _concrete_float(value):
    try:
        return float(np.asarray(getattr(value, "get", lambda: value)()))
    except Exception:  # a traced or symbolic period
        return None


def _single_rate_parts(block, context, several_outputs=False):
    """``(updates, outputs, dt, subcontext, discrete_state, inputs)`` of a
    single-rate discrete block at the operating point in ``context``, or
    ``None`` when ``block`` is not one (several output ports unless
    ``several_outputs``, a mode, zero crossings, several rates, a non-float
    state or input)."""
    from ..framework import LeafSystem

    if not isinstance(block, LeafSystem):
        return None
    if not block.input_ports or not block.output_ports:
        return None
    if len(block.output_ports) != 1 and not several_outputs:
        return None
    if getattr(block, "_default_mode", None) is not None or block.has_zero_crossing_events:
        return None
    updates = [ev for ev in block._state_update_events if ev is not None]
    outs = list(block.output_ports)
    periods = [ev.event_data.period for ev in updates]
    periods += [out.event.event_data.period for out in outs if out.event is not None]
    periods = [_concrete_float(p) for p in periods]
    if len(updates) > 1 or not periods or None in periods or len(set(periods)) != 1:
        return None
    dt = periods[0]
    if not dt > 0:
        return None

    sub = context[block.system_id]
    xd0 = sub.discrete_state if updates else ()
    leaves = jax.tree_util.tree_leaves(xd0)
    if not all(jnp.issubdtype(jnp.asarray(x).dtype, jnp.inexact) for x in leaves):
        return None
    # Every input, flattened in port order: a block of several (a 2-DOF
    # PID's setpoint and measurement) is carried with all of them.
    u0s = [jnp.asarray(port.eval(context)) for port in block.input_ports]
    if not all(jnp.issubdtype(u.dtype, jnp.inexact) for u in u0s):
        return None
    return updates, outs, dt, sub, xd0, u0s


def _tustin_equivalent(block, context):
    """The Tustin continuous equivalent of a single-rate discrete block at
    the operating point in ``context``, or ``None`` when ``block`` is not one
    (several ports, a mode, zero crossings, several rates, a non-float state).
    Called with the system's input fixed, so the block's input evaluates."""
    from jax.flatten_util import ravel_pytree

    parts = _single_rate_parts(block, context)
    if parts is None:
        return None
    updates, (out,), dt, sub, xd0, u0s = parts
    xd_flat, unravel_xd = ravel_pytree(xd0)
    sizes = [int(np.prod(u.shape)) for u in u0s]
    splits = np.cumsum(sizes)[:-1].tolist()

    def _step(xd, u):
        ctx = context
        if updates:
            ctx = context.with_subcontext(
                block.system_id, sub.with_discrete_state(unravel_xd(xd))
            )
        with contextlib.ExitStack() as stack:
            for port, part, u_in in zip(block.input_ports, jnp.split(u, splits), u0s):
                stack.enter_context(port.fixed(part.reshape(u_in.shape)))
            xd_next = updates[0].callback(ctx).discrete_state if updates else ()
            if out.event is not None:
                y = out.event.callback(ctx).cache[out.cache_index]
            else:
                y = out.eval(ctx)
        return ravel_pytree(xd_next)[0], jnp.asarray(y)

    def F(xd, u):
        xd_next, y = _step(xd, u)
        return xd_next, jnp.ravel(y)

    u_flat = jnp.concatenate([jnp.ravel(u) for u in u0s])
    _, y0 = _step(xd_flat, u_flat)
    (Ad, Bd), (Cd, Dd) = jax.jacfwd(F, argnums=(0, 1))(xd_flat, u_flat)
    n = Ad.shape[0]
    eye = jnp.eye(n, dtype=Ad.dtype)
    prewarp = jnp.asarray(0.0)
    if n:
        # Prewarp at the pole nearest the unit circle, when it is complex.
        z = jnp.linalg.eigvals(Ad)
        angle = jnp.abs(jnp.angle(z))
        ok = (angle > 1e-6) & (angle < 0.9 * jnp.pi) & (jnp.abs(z) > 0)
        score = jnp.where(ok, -jnp.abs(1.0 - jnp.abs(z)), -jnp.inf)
        best = jnp.argmax(score)
        prewarp = jnp.where(jnp.isfinite(score[best]), angle[best] / dt, 0.0)
        if not isinstance(Ad, jax.core.Tracer) and np.linalg.cond(np.asarray(eye + Ad)) > 1e12:
            return None  # a pole at z = -1 has no bilinear equivalent
    k = jnp.where(prewarp > 0, prewarp / jnp.tan(prewarp * dt / 2.0), 2.0 / dt)
    M = jnp.linalg.inv(eye + Ad) if n else eye
    Ac = k * M @ (Ad - eye)
    Bc = M @ Bd
    Cc = 2.0 * k * Cd @ M
    Dc = Dd - Cd @ M @ Bd
    if not isinstance(prewarp, jax.core.Tracer):
        prewarp = float(prewarp)
    return _DiscreteEquivalent(Ac, Bc, Cc, Dc, u_flat, y0, dt, prewarp)


class _discrete_equivalents:
    """Within the block, each converted block's output is its continuous
    equivalent driven by its input, with states ``q``; yields their state
    derivative callbacks."""

    def __init__(self, converted, q):
        self.converted, self.q = converted, q

    def __enter__(self):
        self.saved = [b.output_ports[0]._callback for b, _ in self.converted]
        qdots = []
        for (block, eq), q in zip(self.converted, self.q):
            ports_in = tuple(block.input_ports)

            def _du(ctx, ports_in=ports_in, eq=eq):
                u = [jnp.ravel(jnp.asarray(port.eval(ctx))) for port in ports_in]
                return jnp.concatenate(u) - eq.u0

            def _out(ctx, q=q, eq=eq, _du=_du):
                y = jnp.ravel(eq.y0) + eq.Cc @ q + eq.Dc @ _du(ctx)
                return y.reshape(jnp.shape(eq.y0)).astype(jnp.asarray(eq.y0).dtype)

            def _qdot(ctx, q=q, eq=eq, _du=_du):
                return eq.Ac @ q + eq.Bc @ _du(ctx)

            block.output_ports[0]._callback = _out
            qdots.append(_qdot)
        return qdots

    def __exit__(self, *exc):
        for (block, _), cb in zip(self.converted, self.saved):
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
def _jvp_to_ss(jvp, xc0, u0, context):
    """Create a state-space realization from a function that evaluates the jacobian-vector product of a system,
    ``jvp(context, xc0, u0, xc, u)`` at the operating point ``(xc0, u0)`` of ``context``.

    The ordering is not unique, but is deterministically chosen by the order of the flattened state vector produced
    by `ravel_pytree`."""
    def J(xc, u):
        return jvp(context, xc0, u0, xc, u)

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

    @parameters(dynamic=["A", "B", "C", "D"], static=["initialize_states", "dt"])
    def __init__(self, A, B, C, D, dt, initialize_states=None, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # A model document gives `dt` as a 0-d array, which python-control's
        # `ss` (built when the simulator describes the timed events) refuses
        # as a time base: a concrete scalar period is held as a float.
        if (
            isinstance(dt, (np.ndarray, np.generic, jax.Array))
            and not isinstance(dt, jax.core.Tracer)
            and np.ndim(dt) == 0
        ):
            dt = float(dt)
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
