# SPDX-License-Identifier: MIT

import ast
import importlib
from importlib.util import find_spec as try_import
import inspect
import json
from types import MappingProxyType

import numpy as np

from jaxonomy import Parameter, library, LeafSystem
from jaxonomy.framework import ZeroCrossingTriggeredSubsystem
from jaxonomy.framework.error import BlockParameterError
from jaxonomy.dashboard.serialization import model_json
import jaxonomy.library.state_machine as sm_lib
from jaxonomy.library.state_estimators.utils import FILTER_OPTIONS
from jaxonomy.dashboard.serialization import strict_state_machine
from jaxonomy.logging import logger
from jaxonomy.acausal import (
    electrical,
    hydraulic,
    rotational,
    translational,
    thermal,
)
from jaxonomy.acausal.component_library.equation_component import (
    ComponentDefinitionError,
    EquationComponent,
)
from jaxonomy.models import Battery

# The ClassNameBlock functions are thin layers between a serialized JSON
# description of the block and its actual implementation in Jaxonomy. In
# most cases, there should not be a need for such a wrapper. But in some
# cases, the JSON description is a bit different from the implemented block
# for a variety of reasons:
# - a flag selects an implementation or another (eg. PythonScript),
# - the json description contains strings in place of special objects (eg. ROS2
#   uses type arguments),
#
# `_fcn_map` at the bottom is the one registry of `kind <-> class`: the loader
# resolves a JSON `type` through it, and the exporter (to_model_json) derives
# `class -> kind` from the classes each entry declares, so the two cannot
# drift apart. An entry declares its classes through `_wrap*` (which records
# the wrapped class) or the `_loads(...)` decorator for hand-written loaders.
# An entry without classes is load-only (an alias such as core.CosineWave).


def _loads(*block_classes: type):
    """Declare which block classes a loader entry builds.

    The first class is the one the loader builds for a document; any further
    classes export under the same kind (e.g. `MuJoCo` next to `MJX`, which the
    loader tells apart by the `use_mjx` parameter).
    """

    def _decorate(fcn):
        fcn.block_classes = block_classes
        return fcn

    return _decorate


def _load_only(fcn):
    """A legacy alias kind: the loader accepts it, the exporter never emits it."""
    fcn.block_classes = ()
    return fcn


def _process_user_define_ports(block_spec: model_json.Node):
    inputs_ = [d.name for d in block_spec.inputs]
    outputs_ = [d.name for d in block_spec.outputs]
    return inputs_, outputs_


@_loads(library.CustomPythonBlock, library.CustomJaxBlock)
def PythonScriptBlock(
    block_spec: model_json.Node,
    dt: float = None,
    discrete_interval: float = None,  # dt vs. discrete_interval is confusing
    init_script: str = "",
    user_statements: str = "",
    finalize_script: str = "",  # presently ignored
    accelerate_with_jax: bool = False,
    **kwargs,
):
    inputs_, outputs_ = _process_user_define_ports(block_spec)

    common_kwargs = {
        "name": kwargs.pop("name", None),
        "ui_id": kwargs.pop("ui_id", None),
    }

    if accelerate_with_jax:
        return _wrap(library.CustomJaxBlock)(
            inputs=inputs_,
            outputs=outputs_,
            dt=discrete_interval if dt is None else dt,
            init_script=init_script,
            user_statements=user_statements,
            finalize_script=finalize_script,
            accelerate_with_jax=accelerate_with_jax,
            time_mode=block_spec.time_mode,
            dynamic_parameters=kwargs,
            **common_kwargs,
        )

    # not traceable so extra parameters should be static
    return _wrap(library.CustomPythonBlock)(
        inputs=inputs_,
        outputs=outputs_,
        dt=discrete_interval if dt is None else dt,
        init_script=init_script,
        user_statements=user_statements,
        finalize_script=finalize_script,
        accelerate_with_jax=accelerate_with_jax,
        time_mode=block_spec.time_mode,
        static_parameters=kwargs,
        **common_kwargs,
    )


@_loads(library.Integrator)
def IntegratorBlock(initial_states, **kwargs):
    return _wrap(library.Integrator)(
        initial_state=initial_states,
        **kwargs,
    )


def CosineWaveBlock(**kwargs):
    kwargs["phase"] = np.pi / 2 + kwargs["phase"]
    return _wrap(library.Sine)(
        **kwargs,
    )


@_loads(library.DataSource)
def DataSourceBlock(**kwargs):
    # avoid user-visible warning (this parameter is for cloud integration)
    _ = kwargs.pop("data_integration_id", None)
    return _wrap(library.DataSource)(**kwargs)


@_loads(library.Demultiplexer)
def DemuxBlock(block_spec, **kwargs):
    n_out = len(block_spec.outputs)
    return _wrap(library.Demultiplexer)(
        n_out,
        **kwargs,
    )


@_loads(library.Demux)
def StackDemuxBlock(block_spec, **kwargs):
    n_out = len(block_spec.outputs)
    return _wrap(library.Demux)(
        n_out,
        **kwargs,
    )


@_loads(library.Stack)
def StackBlock(block_spec, axis, **kwargs):
    n_in = len(block_spec.inputs)
    return _wrap(library.Stack)(
        n_in,
        axis,
        **kwargs,
    )


@_loads(library.TransferFunction)
def TransferFunctionBlock(numerator_coefficients, denominator_coefficients, **kwargs):
    return _wrap(library.TransferFunction)(
        numerator_coefficients,
        denominator_coefficients,
        **kwargs,
    )


@_loads(library.LTISystem)
def StateSpaceBlock(A, B, C, D, initial_states=None, **kwargs):
    return _wrap(library.LTISystem)(
        A,
        B,
        C,
        D,
        initialize_states=initial_states,
        **kwargs,
    )


@_loads(library.ModelicaFMU)
def ModelicaFMUBlock(
    file_name: str,
    discrete_interval: float,
    block_spec: model_json.Node,
    name: str = None,
    fmu_guid: str = None,
    start_time: float = 0.0,
    **kwargs,
):
    input_names = [d.name for d in block_spec.inputs]
    output_names = [d.name for d in block_spec.outputs]

    return _wrap(library.ModelicaFMU)(
        file_name=file_name,
        dt=discrete_interval,
        name=name,
        input_names=input_names,
        output_names=output_names,
        start_time=start_time,
        parameters=kwargs,
    )


@_loads(library.IntegratorDiscrete)
def IntegratorDiscreteBlock(discrete_interval, initial_states, **kwargs):
    # T-037-followup: prefer per-block `dt` over the model-wide discrete_interval.
    dt = kwargs.pop("dt", None)
    return _wrap(library.IntegratorDiscrete)(
        dt=dt if dt is not None else discrete_interval,
        initial_state=initial_states,
        **kwargs,
    )


@_loads(library.PIDDiscrete)
def PIDDiscreteBlock(
    block_spec,
    discrete_interval,
    Kp,
    Ki,
    Kd,
    filter_type="none",
    filter_coefficient=1.0,
    **kwargs,
):
    dt = kwargs.pop("dt", None)
    _ = kwargs.pop(
        "tuning_time", None
    )  # not a param of the block, so remove if present.
    return _wrap(library.PIDDiscrete)(
        kp=Kp,
        ki=Ki,
        kd=Kd,
        dt=dt if dt is not None else discrete_interval,
        filter_type=filter_type,
        filter_coefficient=filter_coefficient,
        **kwargs,
    )


@_loads(library.PID)
def PIDBlock(Kp, Ki, Kd, N=100, **kwargs):
    _ = kwargs.pop(
        "tuning_time", None
    )  # not a param of the block, so remove if present.
    return _wrap(library.PID)(
        kp=Kp,
        ki=Ki,
        kd=Kd,
        n=N,
        **kwargs,
    )


@_loads(library.DiscreteInitializer)
def DiscreteInitializerBlock(discrete_interval, initial_state, **kwargs):
    dt = kwargs.pop("dt", None)
    return _wrap(library.DiscreteInitializer)(
        initial_state=initial_state,
        dt=dt if dt is not None else discrete_interval,
        **kwargs,
    )


@_loads(library.TransferFunctionDiscrete)
def TransferFunctionDiscreteBlock(
    discrete_interval, numerator_coefficients, denominator_coefficients, **kwargs
):
    dt = kwargs.pop("dt", None)
    return _wrap(library.TransferFunctionDiscrete)(
        dt=dt if dt is not None else discrete_interval,
        num=numerator_coefficients,
        den=denominator_coefficients,
        **kwargs,
    )


@_loads(library.Sensor)
def SensorBlock(discrete_interval, **kwargs):
    # A document holds the shape as a list and the seed as a number; the
    # block takes them as a tuple of ints and an int, and writes them so.
    dt = kwargs.pop("dt", None)
    seed = kwargs.pop("seed", None)
    shape = kwargs.pop("shape", ())

    if seed is not None:
        seed = int(seed)
    if shape is not None:
        shape = tuple(int(n) for n in np.ravel(shape))

    return _wrap(library.Sensor)(
        dt=dt if dt is not None else discrete_interval,
        seed=seed,
        shape=shape,
        **kwargs,
    )


@_loads(library.RandomNumber)
def RandomNumberBlock(discrete_interval, distribution, **kwargs):
    # Custom wrapper for some deserialization and type conversions
    dt = kwargs.pop("dt", None)
    seed = kwargs.pop("seed", None)
    shape = kwargs.pop("shape", ())
    dtype = kwargs.pop("dtype", None)

    if seed is not None:
        seed = int(seed)
    if shape is not None:
        shape = tuple(map(int, shape))
    if dtype is not None:
        dtype = np.dtype(dtype)

    return _wrap(library.RandomNumber)(
        dt=dt if dt is not None else discrete_interval,
        distribution=distribution,
        seed=seed,
        shape=shape,
        dtype=dtype,
        **kwargs,
    )


def _wrap_ros2_block(cls: type, io_ports: model_json.IOPort, **kwargs):
    # The ROS2 blocks are very experimental and require a complex setup before use.
    # This glue code is super hacky and intended for quick demos. We can absolutely
    # release this and example notebooks (using the dashboard API) but we need to
    # make it clear this is an unstable feature.

    topic = kwargs.pop("topic", None)
    msg_type = kwargs.pop("msg_type", None)
    message_class: type = None

    rclpy = try_import("rclpy")
    geometry_msgs = try_import("geometry_msgs")
    std_msgs = try_import("std_msgs")
    if rclpy is None or geometry_msgs is None or std_msgs is None:
        raise ImportError("ROS2 blocks require rclpy, geometry_msgs and std_msgs")

    # FIXME/TODO: primitive types are not actually supported...
    # if msg_type == "std_msgs/Float64":
    #     message_class = std_msgs.msg.Float64
    # elif msg_type == "std_msgs/Int32":
    #     message_class = std_msgs.msg.Int32
    # elif msg_type == "std_msgs/String":
    #     message_class = std_msgs.msg.String

    ns = ".".join(msg_type.split("/")[:-1])
    classname = msg_type.split("/")[-1]
    try:
        module = importlib.import_module(ns)
        message_class = getattr(module, classname)
    except ImportError as e:
        raise ImportError(f"Could not import message class {msg_type}") from e
    except AttributeError as e:
        raise AttributeError(f"Could not find class {msg_type} in module {ns}") from e

    # FIXME: abusing port parameters to carry ros2 message field/type info
    # A proper fix would be not to set these awkward definitions on this block
    # but rather on a bus creator block. Note: the implementation requires
    # use of ordered dicts where the order matches that of the I/O ports.
    fields: dict[str, str] = {}
    for io_port in io_ports:
        field = io_port.parameters.get("field_name", None)
        dtype = io_port.parameters.get("dtype", None)
        if field is None or dtype is None:
            raise ValueError("Field name and data type must be provided for all inputs")
        fields[field.value] = dtype.value

    return _wrap_discrete(cls)(
        topic=topic, msg_type=message_class, fields=fields, **kwargs
    )


@_loads(library.Ros2Publisher)
def Ros2PublisherBlock(block_spec: model_json.Node, **kwargs):
    return _wrap_ros2_block(library.Ros2Publisher, block_spec.inputs, **kwargs)


@_loads(library.Ros2Subscriber)
def Ros2SubscriberBlock(block_spec: model_json.Node, **kwargs):
    return _wrap_ros2_block(library.Ros2Subscriber, block_spec.outputs, **kwargs)


@_loads(library.WhiteNoise)
def WhiteNoiseBlock(discrete_interval, **kwargs):
    # Custom wrapper for some deserialization and type conversions
    corr_time = kwargs.pop("correlation_time", None)
    noise_power = kwargs.pop("noise_power", 1.0)
    num_samples = int(kwargs.pop("num_samples", 10))
    seed = kwargs.pop("seed", None)
    shape = kwargs.pop("shape", ())
    dtype = kwargs.pop("dtype", None)

    if dtype is not None:
        dtype = np.dtype(dtype)

    return _wrap(library.WhiteNoise)(
        correlation_time=(corr_time if corr_time is not None else discrete_interval),
        noise_power=noise_power,
        num_samples=num_samples,
        seed=seed,
        shape=shape,
        dtype=dtype,
        **kwargs,
    )


@_loads(library.KalmanFilter)
def KalmanFilterBlock(discrete_interval, **kwargs):
    # Custom wrapper for some deserialization and type conversions

    dt = kwargs.pop("dt", None)  # needed for all
    if dt is None:
        dt = discrete_interval

    matrices_provided = kwargs.pop("matrices_provided", True)
    use_ihkf = kwargs.pop("use_ihkf", False)

    # For continuous-time plant
    plant_submodel_uuid = kwargs.pop("plant_submodel_uuid", None)
    discretization_method = kwargs.pop("discretization_method", "zoh")
    x_eq = kwargs.pop("x_eq", None)
    u_eq = kwargs.pop("u_eq", None)

    # For input matrices
    A = kwargs.pop("A")
    B = kwargs.pop("B")
    C = kwargs.pop("C", None)
    D = kwargs.pop("D", None)

    # For both continuous-time plant and input matrices
    G = kwargs.pop("G", None)
    Q = kwargs.pop("Q", None)
    R = kwargs.pop("R", None)
    x_hat_0 = kwargs.pop("x_hat_0", None)

    # only needed if use_ihkf is False
    P_hat_0 = kwargs.pop("P_hat_0", None)

    # Convert list inputs to numpy arrays
    if x_eq is not None:
        x_eq = np.array(x_eq)
    if u_eq is not None:
        u_eq = np.array(u_eq)
    if A is not None:
        A = np.array(A)
    if B is not None:
        B = np.array(B)
    if C is not None:
        C = np.array(C)
    if D is not None:
        D = np.array(D)
    if G is not None:
        G = np.array(G)
    if Q is not None:
        Q = np.array(Q)
    if R is not None:
        R = np.array(R)
    if x_hat_0 is not None:
        x_hat_0 = np.array(x_hat_0)
    if P_hat_0 is not None:
        P_hat_0 = np.array(P_hat_0)

    if matrices_provided:
        if use_ihkf:
            return _wrap(library.InfiniteHorizonKalmanFilter)(
                dt=dt,
                A=A,
                B=B,
                C=C,
                D=D,
                G=G,
                Q=Q,
                R=R,
                x_hat_0=x_hat_0,
                **kwargs,
            )
        else:
            return _wrap(library.KalmanFilter)(
                dt=dt,
                A=A,
                B=B,
                C=C,
                D=D,
                G=G,
                Q=Q,
                R=R,
                x_hat_0=x_hat_0,
                P_hat_0=P_hat_0,
                **kwargs,
            )
    else:
        # NOTE: there is no way to specify custom parameters or re-run the
        # submodel init script at this point.
        plant = library.ReferenceSubdiagram.create_diagram(
            plant_submodel_uuid,
            instance_parameters={},
            instance_name="ct_plant_for_kf",
        )
        if use_ihkf:
            kf = _wrap(
                library.InfiniteHorizonKalmanFilter.global_filter_for_continuous_plant
            )(
                plant,
                x_eq,
                u_eq,
                dt,
                G=G,
                Q=Q,
                R=R,
                x_hat_0=x_hat_0,
                **kwargs,
            )
        else:
            kf = _wrap(library.KalmanFilter.global_filter_for_continuous_plant)(
                plant,
                x_eq,
                u_eq,
                dt,
                G=G,
                Q=Q,
                R=R,
                x_hat_0=x_hat_0,
                P_hat_0=P_hat_0,
                discretization_method=discretization_method,
                **kwargs,
            )

        return kf


def _filter_on_plant(
    filter_cls,
    plant,
    discrete_interval,
    dt=None,
    G=None,
    Q=None,
    R=None,
    block_spec=None,
    **kwargs,
):
    """A nonlinear Kalman filter whose plant is the node's own sub-diagram
    (``PLANT_KINDS``) and whose noise terms G, Q and R are literal arrays.
    The filter's options (its validity input, its innovation and covariance
    outputs) are passed on by name: `for_continuous_plant` takes them as
    keyword arguments, which `_filter_init_kwargs` would drop."""
    build = filter_cls.for_continuous_plant
    options = {k: kwargs.pop(k) for k in FILTER_OPTIONS if k in kwargs}
    kwargs = _filter_init_kwargs(build, kwargs)
    return build(
        plant=plant,
        dt=dt if dt is not None else discrete_interval,
        G_func=G,
        Q_func=Q,
        R_func=R,
        **_convert_bools({**kwargs, **options}),
    )


@_loads(library.UnscentedKalmanFilter)
def UnscentedKalmanFilterBlock(discrete_interval, plant=None, **kwargs):
    if plant is not None:
        return _filter_on_plant(
            library.UnscentedKalmanFilter, plant, discrete_interval, **kwargs
        )

    # Custom wrapper for some deserialization and type conversions

    dt = kwargs.pop("dt", None)  # needed for all
    if dt is None:
        dt = discrete_interval

    # For continuous-time plant
    plant_submodel_uuid = kwargs.pop("plant_submodel_uuid", None)
    discretization_method = kwargs.pop("discretization_method", "zoh")

    # wheter noise statistics are provided discreteized
    discretized_noise = kwargs.pop("discretized_noise", False)

    # noise matrices
    G = kwargs.pop("G", None)
    Q = kwargs.pop("Q", None)
    R = kwargs.pop("R", None)
    x_hat_0 = kwargs.pop("x_hat_0", None)
    P_hat_0 = kwargs.pop("P_hat_0", None)

    plant = library.ReferenceSubdiagram.create_diagram(
        plant_submodel_uuid,
        instance_parameters={},
        instance_name="ct_plant_for_ukf",
    )

    # NOTE: we unwrap the parameters inside the lambda in order to try making
    # it possible to optimize or sweep over (ensemble sims), but this is not
    # tested yet. There are likely other challenges.

    ukf = _wrap(library.UnscentedKalmanFilter.for_continuous_plant)(
        plant=plant,
        dt=dt,
        G_func=lambda t: Parameter.unwrap(G),
        Q_func=lambda t: Parameter.unwrap(Q),
        R_func=lambda t: Parameter.unwrap(R),
        x_hat_0=x_hat_0,
        P_hat_0=P_hat_0,
        discretization_method=discretization_method,
        discretized_noise=discretized_noise,
    )

    return ukf


@_loads(library.ExtendedKalmanFilter)
def ExtendedKalmanFilterBlock(discrete_interval, plant=None, **kwargs):
    if plant is not None:
        return _filter_on_plant(
            library.ExtendedKalmanFilter, plant, discrete_interval, **kwargs
        )

    # Custom wrapper for some deserialization and type conversions

    dt = kwargs.pop("dt", None)  # needed for all
    if dt is None:
        dt = discrete_interval

    # For continuous-time plant
    plant_submodel_uuid = kwargs.pop("plant_submodel_uuid", None)
    discretization_method = kwargs.pop("discretization_method", "zoh")

    # wheter noise statistics are provided discreteized
    discretized_noise = kwargs.pop("discretized_noise", False)

    # noise matrices
    G = kwargs.pop("G", None)
    Q = kwargs.pop("Q", None)
    R = kwargs.pop("R", None)
    x_hat_0 = kwargs.pop("x_hat_0", None)
    P_hat_0 = kwargs.pop("P_hat_0", None)

    plant = library.ReferenceSubdiagram.create_diagram(
        plant_submodel_uuid,
        instance_parameters={},
        instance_name="ct_plant_for_ukf",
    )

    ekf = _wrap(library.ExtendedKalmanFilter.for_continuous_plant)(
        plant=plant,
        dt=dt,
        G_func=lambda t: Parameter.unwrap(G),
        Q_func=lambda t: Parameter.unwrap(Q),
        R_func=lambda t: Parameter.unwrap(R),
        x_hat_0=x_hat_0,
        P_hat_0=P_hat_0,
        discretization_method=discretization_method,
        discretized_noise=discretized_noise,
    )

    return ekf


@_loads(library.LinearDiscreteTimeMPC, library.LinearDiscreteTimeMPC_OSQP)
def LinearDiscreteTimeMPCBlock(A, B, N, dt, **kwargs):
    # A document holds the discrete-time prediction model the block solves
    # with; a model with the MPC's own dt is used as it is.
    A, B = np.asarray(A), np.asarray(B)
    n, m = B.shape
    model = library.LinearizedSystem(
        A=A, B=B, C=np.eye(n), D=np.zeros((n, m)), operating_point={}, dt=dt
    )
    return _wrap(library.LinearDiscreteTimeMPC)(
        lin_sys=model, N=int(N), dt=dt, **kwargs
    )


@_loads(library.TransportDelay)
def TransportDelayBlock(discrete_interval, history_length=None, **kwargs):
    # A buffer length arrives as a float array; the block keeps it as an int.
    dt = kwargs.pop("dt", None)
    if history_length is not None:
        history_length = int(history_length)
    return _wrap(library.TransportDelay)(
        dt if dt is not None else discrete_interval,
        history_length=history_length,
        **kwargs,
    )


def _delay_line_kwargs(kwargs, discrete_interval):
    # A document holds the shape as a list of floats, the step counts as
    # numbers, and omits `dt` when it is the model's discrete interval.
    dt = kwargs.pop("dt", None)
    shape = kwargs.pop("signal_shape", ())
    kwargs["signal_shape"] = tuple(int(n) for n in np.ravel(shape))
    kwargs["dt"] = discrete_interval if dt is None else float(dt)
    return kwargs


@_loads(library.ShiftRegister)
def ShiftRegisterBlock(discrete_interval, n_steps, **kwargs):
    return _wrap(library.ShiftRegister)(
        int(n_steps), **_delay_line_kwargs(kwargs, discrete_interval)
    )


@_loads(library.MaskedDelayBuffer)
def MaskedDelayBufferBlock(discrete_interval, max_steps, **kwargs):
    return _wrap(library.MaskedDelayBuffer)(
        int(max_steps), **_delay_line_kwargs(kwargs, discrete_interval)
    )


@_loads(library.VariableTransportDelay)
def VariableTransportDelayBlock(discrete_interval, history_length=None, **kwargs):
    # A buffer length arrives as a float array; the block keeps it as an int.
    dt = kwargs.pop("dt", None)
    if history_length is not None:
        history_length = int(history_length)
    return _wrap(library.VariableTransportDelay)(
        dt if dt is not None else discrete_interval,
        history_length=history_length,
        **kwargs,
    )


@_loads(library.LTISystemDiscrete)
def StateSpaceDiscreteBlock(
    discrete_interval, A, B, C, D, initial_states=None, **kwargs
):
    dt = kwargs.pop("dt", None)
    return _wrap(library.LTISystemDiscrete)(
        A,
        B,
        C,
        D,
        dt=dt if dt is not None else discrete_interval,
        initialize_states=initial_states,
        **kwargs,
    )


@_loads(library.BandLimitedNoise)
def BandLimitedNoiseBlock(seed=None, shape=(), **kwargs):
    # integer-valued parameters arrive as float arrays
    return _wrap(library.BandLimitedNoise)(
        seed=None if seed is None else int(seed),
        shape=tuple(map(int, shape)),
        **kwargs,
    )


@_loads(library.BatteryPack)
def BatteryPackBlock(n_series, n_parallel, seed=0, **kwargs):
    # integer-valued parameters arrive as float arrays
    return _wrap(library.BatteryPack)(
        n_series=int(n_series), n_parallel=int(n_parallel), seed=int(seed), **kwargs
    )


@_loads(library.RuntimeAssurance)
def RuntimeAssuranceBlock(
    lower=None,
    upper=None,
    margin=0.0,
    hysteresis=0.1,
    block_spec=None,
    discrete_interval=None,
    **kwargs,
):
    # The box form only: the safe set's barrier function `h` is code, which
    # a document never carries.
    if "h" in kwargs:
        raise ValueError(
            f"RuntimeAssurance {kwargs.get('name')!r}: a document gives the safe "
            "set as the box `lower` <= x <= `upper`; a barrier function `h` is "
            "code and has no document form"
        )
    kwargs = _filter_init_kwargs(library.RuntimeAssurance, kwargs)
    return library.RuntimeAssurance(
        lower=lower,
        upper=upper,
        margin=margin,
        hysteresis=hysteresis,
        **_convert_bools(kwargs),
    )


@_loads()
def RateTransitionBlock(
    input_dt,
    output_dt,
    initial_state=0.0,
    hold="zoh",
    dtype=None,
    block_spec=None,
    discrete_interval=None,
    **kwargs,
):
    # The factory returns a ZeroOrderHold, FirstOrderHold, Decimator or
    # UnitDelay by the two rates, so the kind has no class of its own; the
    # exporter writes it from the block's `rate_transition_arguments`.
    return library.RateTransition(
        float(input_dt),
        float(output_dt),
        initial_state=initial_state,
        hold=hold,
        dtype=None if dtype is None else np.dtype(dtype),
        **_convert_bools(kwargs),
    )


def _wrap_container(block_cls):
    """A container kind: the loader builds the node's sub-diagram and passes it
    as ``submodel`` (see ``CONTAINER_KINDS``)."""

    def _wrapped(submodel, n_inputs, block_spec=None, discrete_interval=None, **kwargs):
        kwargs = _filter_init_kwargs(block_cls, kwargs)
        return block_cls(submodel, n_inputs=int(n_inputs), **_convert_bools(kwargs))

    return _loads(block_cls)(_wrapped)


def IOPortBlock(**kwargs):
    if "description" in kwargs:
        kwargs.pop("description")
    if "port_id" in kwargs:
        kwargs.pop("port_id")
    if "default_value" in kwargs:
        kwargs.pop("default_value")
    return _wrap(library.IOPort)(
        **kwargs,
    )


@_loads(library.PyTwin)
def PyTwinBlock(discrete_interval, **kwargs):
    # Custom wrapper for some deserialization and type conversions
    dt = kwargs.pop("dt", None)
    pytwin_file = kwargs.pop("pytwin_file")
    pytwin_config = kwargs.pop("pytwin_config", None)
    parameters = kwargs.pop("parameters", None)
    inputs = kwargs.pop("inputs", None)

    if parameters is not None:
        parameters = parameters.item()

    if inputs is not None:
        inputs = inputs.item()

    return _wrap(library.PyTwin)(
        pytwin_file=pytwin_file,
        dt=dt if dt is not None else discrete_interval,
        pytwin_config=pytwin_config,
        parameters=parameters,
        inputs=inputs,
        **kwargs,
    )


def _contains_bool_ops(source_code: str):
    try:
        # Parse the source code into an AST
        tree = ast.parse(source_code)

        # Define a visitor class to traverse the AST
        class BoolOpVisitor(ast.NodeVisitor):
            def __init__(self):
                self.found = False

            def visit_BoolOp(self, node):
                if isinstance(node.op, (ast.And, ast.Or)):
                    self.found = True
                # Continue traversing
                self.generic_visit(node)

            def visit_UnaryOp(self, node):
                if isinstance(node.op, ast.Not):
                    self.found = True
                # Continue traversing
                self.generic_visit(node)

        # Create an instance of the visitor and traverse the AST
        visitor = BoolOpVisitor()
        visitor.visit(tree)

        return visitor.found

    except SyntaxError as e:
        print(f"SyntaxError while parsing the source code: {e}")
        return False


def _extract_assigned_vars(code_str):
    # Parse the code string into an AST (Abstract Syntax Tree)
    tree = ast.parse(code_str)

    # List to hold the names of the variables assigned
    assigned_vars = []

    # Walk through the nodes of the AST and find assignments
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            # For each target in the assignment, collect its id (variable name)
            for target in node.targets:
                if isinstance(target, ast.Name):
                    assigned_vars.append(target.id)

    return set(assigned_vars)


def _create_action(registry, action, input_names, output_names, trace_safe_bool_ops=False):
    # get outputs assigned in this action
    assigned_vars = _extract_assigned_vars(action)
    filtered_output_names = [
        output for output in output_names if output in assigned_vars
    ]

    return_str = [f'"{output}": {output}' for output in filtered_output_names]
    return_str = ", ".join(return_str)
    fname = "__sm_action__"
    args = ", ".join(input_names + output_names)
    action = action.strip()
    if action.endswith(";"):
        action = action[:-1]
    func_string = f"def {fname}({args}): {action}; return {{ {return_str} }}"
    # the names StateMachineBuilder accepts besides the ports, bound for the
    # path the action runs on (traced exactly when trace_safe_bool_ops)
    env = {**globals(), **sm_lib.source_env(traced=trace_safe_bool_ops)}
    if trace_safe_bool_ops:
        # Rewrite python and/or/not so the action stays traceable when it is
        # executed under JIT (zero-crossing reset maps, accelerate_with_jax).
        func_string = sm_lib.rewrite_bool_ops(func_string, mode="exec")
        env.update(sm_lib.TRACE_SAFE_BOOL_ENV)
    # NOTE: this is executed in the sandbox so it's safe
    exec(func_string, env)
    return registry.register_action(eval(fname, env), source=action)


def _smooth_guard_residual_src(guard_src: str) -> str | None:
    """Return a smooth residual expression for a *simple comparison* guard.

    A StateMachine guard like ``"x > 0.5"`` is compiled to a boolean predicate
    whose gradient is identically zero, which blocks the event-time (saltation)
    gradient (T-NEW-sm-smooth-guard).  When the guard is a single comparison
    ``LHS OP RHS`` with ``OP ∈ {<, >, <=, >=}``, its zero-crossing coincides
    with ``LHS - RHS == 0``, so ``LHS - RHS`` is a smooth residual the
    event-time formula ``dt_e/dp = -∇g/D`` can differentiate.  The overall sign
    of the residual is irrelevant (``∇g`` and ``D`` flip together), so the
    comparison direction need not be matched.  Returns ``None`` for anything
    that is not a single ``<``/``>``/``<=``/``>=`` comparison (chained
    comparisons, ``==``/``!=``, boolean combinations, membership, etc.) — those
    have no single smooth threshold and keep the legacy (no-gradient) behaviour.
    """
    try:
        tree = ast.parse(guard_src, mode="eval")
    except SyntaxError:
        return None
    body = tree.body
    if not isinstance(body, ast.Compare):
        return None
    if len(body.ops) != 1 or len(body.comparators) != 1:
        return None  # chained comparison (a < b < c)
    if not isinstance(body.ops[0], (ast.Lt, ast.Gt, ast.LtE, ast.GtE)):
        return None  # ==, !=, is, in, ...
    try:
        left = ast.unparse(body.left)
        right = ast.unparse(body.comparators[0])
    except Exception:
        return None
    return f"({left}) - ({right})"


def _create_partial_transitions(
    registry: sm_lib.StateMachineRegistry,
    data: model_json.StateMachineTransition,
    input_names: list[str],
    output_names: list[str],
    dst: int,
    warn_bool_ops: bool,
    trace_safe_bool_ops: bool = False,
):
    inputs = ", ".join(input_names)
    outputs = ", ".join(output_names)
    guard_src = f"lambda {inputs}, {outputs}: {data.guard}"
    guard_env = {**globals(), **sm_lib.source_env(traced=trace_safe_bool_ops)}
    if trace_safe_bool_ops:
        # Guards are evaluated under JAX tracing in the zero-crossing
        # ("agnostic") path and when accelerate_with_jax=True; python's
        # short-circuit and/or/not would raise TracerBoolConversionError
        # there, so rewrite them to trace-safe logical_* calls.
        guard_src = sm_lib.rewrite_bool_ops(guard_src, mode="eval")
        guard_env.update(sm_lib.TRACE_SAFE_BOOL_ENV)
    # NOTE: this is executed in the sandbox so it's safe
    guard = eval(guard_src, guard_env)
    # Smooth residual for the event-time gradient (T-NEW-sm-smooth-guard); only
    # for single-comparison guards, else None (no event-time gradient surface).
    grad_guard = None
    residual_src = _smooth_guard_residual_src(data.guard)
    if residual_src is not None:
        # NOTE: this is executed in the sandbox so it's safe
        grad_guard = eval(f"lambda {inputs}, {outputs}: {residual_src}", guard_env)
    guard_id = registry.register_guard(guard, grad_guard)

    if warn_bool_ops and _contains_bool_ops(data.guard):
        logger.warning(
            "Boolean operators detected in guard condition: '%s'. "
            "Use bitwise operators when accelerate_with_jax=True.",
            data.guard,
        )

    action_ids = []
    for action in data.actions:
        action_ids.append(
            _create_action(
                registry,
                action,
                input_names,
                output_names,
                trace_safe_bool_ops=trace_safe_bool_ops,
            )
        )
        if warn_bool_ops and _contains_bool_ops(action):
            logger.warning(
                "Boolean operators detected in action: '%s'. "
                "Use bitwise operators when accelerate_with_jax=True.",
                action,
            )

    return sm_lib.StateMachineTransition(
        guard_id=guard_id, action_ids=action_ids, dst=dst
    )


# function for 'loaded json dataclasses' -> 'used in block dataclasses'
def _create_state_machine_data(
    load_sm: model_json.StateMachine,
    input_names: list[str],
    output_names: list[str],
    warn_bool_ops: bool,
    trace_safe_bool_ops: bool = False,
):
    # process the state machine diagram
    # first enumerate the states with integers since we need a type that
    # can be stored in a jaxonomy state (i.e. not string)
    states_lookup = {node.uuid: idx for idx, node in enumerate(load_sm.nodes)}
    transitions_lookup = {trns.uuid: trns for trns in load_sm.links}

    registry = sm_lib.StateMachineRegistry()

    # create the simplified state machine rep.
    states = {}
    initial_state = None
    initial_actions = [
        _create_action(registry, action, input_names, output_names)
        for action in load_sm.entry_point.actions
    ]
    for node in load_sm.nodes:
        idx = states_lookup[node.uuid]
        node_uuid = node.uuid

        transitions = []

        if node_uuid == load_sm.entry_point.dest_id:
            if initial_state is not None:
                raise ValueError("sm cannot have more that one entry point")
            initial_state = idx

        for exit_trsn_uuid in node.exit_priority_list:
            load_trns = transitions_lookup[exit_trsn_uuid]
            transition = _create_partial_transitions(
                registry,
                load_trns,
                input_names,
                output_names,
                states_lookup[load_trns.destNodeId],
                warn_bool_ops,
                trace_safe_bool_ops=trace_safe_bool_ops,
            )
            transitions.append(transition)
        state = sm_lib.StateMachineState(name=node.name, transitions=transitions)
        states[idx] = state

    return sm_lib.StateMachineData(
        registry=registry,
        states=states,
        initial_state=initial_state,
        initial_actions=initial_actions,
    )


@_loads(library.StateMachine)
def StateMachineBlock(
    block_spec: model_json.Node,
    dt: str = None,
    discrete_interval: float = None,
    state_machine_diagram: model_json.StateMachine = None,
    strict: bool = False,
    **kwargs,
):
    inputs_, outputs_ = _process_user_define_ports(block_spec)
    at_steps = bool(_convert_bools({"v": kwargs.pop("at_steps", False)})["v"])
    time_mode = block_spec.time_mode
    if at_steps:
        # No period: the model-wide interval is not this block's.
        dt, discrete_interval = None, None
    chart = getattr(state_machine_diagram, "chart", None)
    if chart is not None and at_steps and time_mode == "discrete":
        # A chart on a period it does not have wakes at every major step.
        woken = sm_lib.chart_waking_at_steps(chart)
        if woken is not chart:
            chart, time_mode = woken, "agnostic"
    if chart is not None:
        # A machine in chart form: its guards and actions are read through a
        # grammar (library.state_chart), by this loader and the strict one.
        program = sm_lib.compile_chart(chart, time_mode)
        if program.inputs != inputs_ or program.outputs != outputs_:
            raise sm_lib.ChartError(
                f"the node's ports ({inputs_} in, {outputs_} out) are not the "
                f"chart's ({program.inputs} in, {program.outputs} out)"
            )
        kwargs.pop("accelerate_with_jax", None)
        return _wrap(library.StateMachine)(
            sm_data=None,
            chart=program,
            dt=float(dt) if dt is not None else discrete_interval,
            time_mode=time_mode,
            definition=state_machine_diagram,
            **kwargs,
        )
    accelerate_with_jax = kwargs.get("accelerate_with_jax", False)
    # Guards and transition actions run under JAX tracing in the
    # zero-crossing ("agnostic") path and when accelerate_with_jax=True;
    # rewrite python bool ops to trace-safe logical_* calls there. The
    # discrete non-accelerated path runs concretely (pure_callback) and is
    # left byte-identical.
    trace_safe_bool_ops = (
        accelerate_with_jax or block_spec.time_mode == "agnostic"
    )
    if strict:
        # literal-only guards and actions, compiled without running source
        sm_data = strict_state_machine.create_state_machine_data(
            state_machine_diagram,
            inputs_,
            outputs_,
            trace_safe_bool_ops=trace_safe_bool_ops,
        )
    else:
        sm_data = _create_state_machine_data(
            state_machine_diagram,
            inputs_,
            outputs_,
            accelerate_with_jax,
            trace_safe_bool_ops=trace_safe_bool_ops,
        )

    return _wrap(library.StateMachine)(
        sm_data=sm_data,
        inputs=inputs_,
        outputs=outputs_,
        dt=float(dt) if dt is not None else discrete_interval,
        time_mode=block_spec.time_mode,
        definition=state_machine_diagram,
        at_steps=at_steps,
        **kwargs,
    )


@_loads(library.FilterDiscrete)
def FilterDiscreteBlock(block_spec, discrete_interval, b_coefficients, **kwargs):
    dt = kwargs.pop("dt", None)
    filter_type = kwargs.pop("filter_type", None)
    _ = kwargs.pop("a_coefficients", None)  # b_coefficients only used for IIR filter
    if filter_type == "IIR":
        raise NotImplementedError("IIR filter not implement")
    return _wrap(library.FilterDiscrete)(
        dt=dt if dt is not None else discrete_interval,
        b_coefficients=b_coefficients,
        **kwargs,
    )


@_loads(library.PyTorch)
def PyTorchBlock(block_spec, **kwargs):
    num_inputs = kwargs.pop("num_inputs", None)
    num_outputs = kwargs.pop("num_outputs", None)

    if num_inputs is None:
        num_inputs = len(block_spec.inputs)
    else:
        num_inputs = int(num_inputs)

    if num_outputs is None:
        num_outputs = len(block_spec.outputs)
    else:
        num_outputs = int(num_outputs)

    return _wrap(library.PyTorch)(
        num_inputs=num_inputs,
        num_outputs=num_outputs,
        **kwargs,
    )


@_loads(library.TensorFlow)
def TensorFlowBlock(block_spec, **kwargs):
    num_inputs = kwargs.pop("num_inputs", None)
    num_outputs = kwargs.pop("num_outputs", None)

    if num_inputs is None:
        num_inputs = len(block_spec.inputs)
    else:
        num_inputs = int(num_inputs)

    if num_outputs is None:
        num_outputs = len(block_spec.outputs)
    else:
        num_outputs = int(num_outputs)

    block = _wrap(library.TensorFlow)(**kwargs)

    file_name = kwargs["file_name"]
    add_batch_dim_to_inputs = _convert_bools(kwargs)["add_batch_dim_to_inputs"]

    if add_batch_dim_to_inputs:
        if block.num_inputs - 1 == num_inputs and block.num_outputs == num_outputs:
            return block
        else:
            raise ValueError(
                f"Number of inputs and outputs in block are {(num_inputs, num_outputs)} "
                f"but expected {(block.num_inputs-1, block.num_outputs)} after reading "
                f"the signature of the SavedModel {file_name}. Note that the parameter "
                f"`add_batch_dim_to_inputs` is set to `true`."
            )
    else:
        if block.num_inputs == num_inputs and block.num_outputs == num_outputs:
            return block
        else:
            raise ValueError(
                f"Number of inputs and outputs in block are {(num_inputs, num_outputs)} "
                f"but expected {(block.num_inputs, block.num_outputs)} after reading "
                f"the signature of the SavedModel {file_name}. Note that the parameter "
                f"`add_batch_dim_to_inputs` is set to `false`."
            )


@_loads(library.MJX, library.MuJoCo)
def MuJoCoBlock(
    block_spec: model_json.Node,
    file_name: str,
    dt: float = None,
    discrete_interval: float = None,
    use_mjx: bool = True,
    **kwargs,
):
    if file_name is None:
        raise ValueError("MuJoCo block requires an XML file path")

    known_outports = [
        "qpos",
        "qvel",
        "act",
        "sensor_data",
        "video",
    ]
    custom_output_scripts = {}
    for i, output in enumerate(block_spec.outputs):
        if output.kind == "dynamic" or output.name not in known_outports:
            script = output.parameters.get("script", None)
            if not script or not script.is_string:
                raise ValueError(
                    f"Output port {output.name} ({i}) requires a valid script "
                    "that defines the numerical callback function `output_fn`."
                )
            custom_output_scripts[output.name] = script.value

    if use_mjx is False:
        # Non-MJX MuJoCo block is always discrete (acts like an FMU)
        return _wrap(library.MuJoCo)(
            file_name=file_name,
            dt=discrete_interval if dt is None else dt,
            custom_output_scripts=custom_output_scripts,
            **kwargs,
        )

    return _wrap(library.MJX)(
        file_name=file_name,
        dt=dt,
        custom_output_scripts=custom_output_scripts,
        **kwargs,
    )


@_loads(library.VideoSink)
def VideoSinkBlock(
    block_spec: model_json.Node,
    dt: float = None,
    discrete_interval: float = None,
    file_name: str = None,
    **kwargs,
):
    dt = discrete_interval if dt is None else dt
    file_name = "artifacts/" + (block_spec.name if file_name is None else file_name)
    return _wrap(library.VideoSink)(dt=dt, file_name=file_name, **kwargs)


# model json parsing implicitly casts poly_order and max_iter to float but
# they are expected to be integers
@_loads(library.Sindy)
def SindyBlock(
    block_spec: model_json.Node,
    poly_order: float = None,
    max_iter: float = None,
    **kwargs,
):
    if poly_order is not None:
        kwargs["poly_order"] = int(poly_order)
    if max_iter is not None:
        kwargs["max_iter"] = int(max_iter)

    return _wrap(library.Sindy)(**kwargs)


def _truth_table_rows(rows, n_inputs: int, name: str) -> list[tuple]:
    """A core.TruthTable node's rows: JSON text holding a list of
    ``{"pattern": [true, "X", false], "output": 1.0}``, one pattern entry per
    input port, an array output as a nested list. Parsed with ``json``, never
    evaluated, so the strict loader reads it as the permissive one does."""

    def _refused(what):
        return BlockParameterError(
            message=f"core.TruthTable {name!r}: {what}", parameter_name="rows"
        )

    if not isinstance(rows, str):
        raise _refused(
            "rows must be a string parameter holding the rows as JSON text, "
            f"got {rows!r}"
        )
    try:
        entries = json.loads(rows)
    except json.JSONDecodeError as exc:
        raise _refused(f"rows is not JSON ({exc})") from None
    if not isinstance(entries, list):
        raise _refused(f"rows must be a JSON list of rows, got {json.dumps(entries)}")

    parsed = []
    for i, entry in enumerate(entries):
        if not isinstance(entry, dict) or set(entry) != {"pattern", "output"}:
            raise _refused(
                f"row {i} must be an object with the keys pattern and output, "
                f"got {json.dumps(entry)}"
            )
        pattern, output = entry["pattern"], entry["output"]
        if not (
            isinstance(pattern, list)
            and len(pattern) == n_inputs
            and all(p is True or p is False or p == "X" for p in pattern)
        ):
            raise _refused(
                f"row {i} pattern must list {n_inputs} entries, one per input "
                f'port, each true, false or "X"; got {json.dumps(pattern)}'
            )
        try:
            kind = np.asarray(output).dtype.kind
        except (TypeError, ValueError):  # a ragged nested list
            kind = None
        if kind not in ("b", "i", "f"):
            raise _refused(
                f"row {i} output must be a number or a nested list of numbers, "
                f"got {json.dumps(output)}"
            )
        parsed.append((tuple(pattern), output))
    return parsed


@_loads(library.TruthTable)
def TruthTableBlock(block_spec: model_json.Node, rows, default_output, **kwargs):
    input_names = [port.name for port in block_spec.inputs]
    return _wrap(library.TruthTable)(
        rows=_truth_table_rows(rows, len(input_names), kwargs.get("name")),
        n_inputs=len(input_names),
        default_output=default_output,
        input_names=input_names,
        **kwargs,
    )


EXPRESSION_KIND = "core.Expression"


@_loads(library.Expression)
def ExpressionBlock(
    block_spec: model_json.Node,
    expression="",
    discrete_interval=None,
    name=None,
    ui_id=None,
    **parameters,
):
    """A core.Expression node: its formula is a string parameter, read by the
    block's own grammar and never evaluated, so both loaders read it the same
    way. The node's other parameters are the formula's, and its input ports
    the formula's inputs, in order."""
    return library.Expression(
        expression,
        input_names=[port.name for port in block_spec.inputs],
        parameters=parameters,
        name=name,
        ui_id=ui_id,
    )


# A component written as data, and its node's parameters: each a string
# holding a JSON list, which the loader hands over unevaluated (DEC-036).
ACAUSAL_COMPONENT_KIND = "acausal.Component"
ACAUSAL_COMPONENT_FIELDS = ("ports", "parameters", "variables", "equations")


@_loads(EquationComponent)
def AcausalComponentBlock(ev, block_spec: model_json.Node = None, name=None, **definition):
    """An acausal.Component node, read with ``json`` and the equation grammar
    of ``equation_component`` and never evaluated, so both loaders read it
    the same way. The node's port lists, when it has any, are the
    definition's ports, side by side and in order."""
    unknown = sorted(set(definition) - set(ACAUSAL_COMPONENT_FIELDS))
    if unknown:
        raise ComponentDefinitionError(
            f"the parameters {unknown} are not part of an acausal.Component, "
            f"which takes {', '.join(ACAUSAL_COMPONENT_FIELDS)}",
            unknown[0],
        )
    parts = {}
    for field in ACAUSAL_COMPONENT_FIELDS:
        text = definition.get(field, "[]")
        if not isinstance(text, str):
            raise ComponentDefinitionError(
                f"{field} must be a string parameter holding a JSON list, got "
                f"{text!r}",
                field,
            )
        try:
            parts[field] = json.loads(text)
        except (ValueError, RecursionError) as exc:
            raise ComponentDefinitionError(f"{field} is not JSON ({exc})", field) from None
        if not isinstance(parts[field], list):
            raise ComponentDefinitionError(f"{field} must be a JSON list, got {text}", field)
    comp = EquationComponent(ev, name=name, **parts)
    if block_spec is not None and (block_spec.inputs or block_spec.outputs):
        _check_component_ports(block_spec, comp)
    return comp


def _check_component_ports(block_spec: model_json.Node, comp: EquationComponent):
    for side, listed, sign in (
        ("inputs", block_spec.inputs, -1),
        ("outputs", block_spec.outputs, 1),
    ):
        declared = [
            comp.port_idx_to_name[i]
            for i in sorted(comp.port_idx_to_name, key=abs)
            if i * sign > 0
        ]
        names = [port.name for port in listed]
        acausal = all(
            getattr(port.variant, "variant_kind", None) == "acausal"
            and getattr(port.variant, "acausal_domain", None)
            in (None, str(comp.ports[port.name].domain))
            for port in listed
            if port.name in comp.ports
        )
        if names != declared or not acausal:
            raise ComponentDefinitionError(
                f"the node's {side} are {names} but the definition's ports on "
                f"that side are {declared}; list each port on the node as an "
                "acausal port of its domain, in the definition's order",
                "ports",
            )


def CustomLeafSystemBlock(
    block_spec: model_json.Node,
    inline: bool = False,
    source_code: str = None,
    class_name: str = None,
    file_path: str = None,
    **kwargs,
):
    if not inline:
        if not file_path or not class_name:
            raise ValueError(
                "CustomLeafSystem block requires a file path and class name"
            )
        if not file_path.endswith(".py"):
            raise ValueError("CustomLeafSystem file_path must have a .py extension")
        file_path = file_path[:-3]

        module_path = file_path.replace("/", ".")
        module = importlib.import_module(module_path)
        cls = getattr(module, class_name)
    else:
        if class_name in globals():
            raise ValueError(f"class name '{class_name}' is reserved")

        _globals = {**globals()}
        exec(source_code, _globals, _globals)

        if class_name not in _globals:
            raise ValueError(f"could not find '{class_name}'")

        cls = _globals.get(class_name)

    if not issubclass(cls, LeafSystem):
        raise ValueError(f"{class_name} must inherit LeafSystem")

    return _wrap(cls)(**kwargs)


# FIXME: why do we have this? And is it actually necessary? Bools should be evaluated
# in the param evaluation stage, not here. Bools should not be of type string. WC-448
# The keys that name or describe a block: always text, whatever they spell.
_TEXT_KEYS = frozenset({"name", "ui_id", "description"})


def _convert_bools(params: dict):
    bools = {
        "true": True,
        "false": False,
        "True": True,
        "False": False,
    }
    return {
        k: bools.get(v, v) if isinstance(v, str) and k not in _TEXT_KEYS else v
        for k, v in params.items()
    }


def _filter_init_kwargs(cls: type, kwargs: dict):
    # Filters the parameters actually accepted by __init__ of the given block
    # class. This prevents failing simulations in case of a slightly invalid
    # JSON model.

    fn = cls.__init__ if isinstance(cls, type) else cls
    cls_init_param_defs = inspect.signature(fn).parameters

    allowed_kwargs = set(["ui_id", "name"])
    cls_init_param_names = set(cls_init_param_defs.keys())
    allowed_param_names = cls_init_param_names | allowed_kwargs

    unsupported_kwargs = []
    new_kwargs = {}
    for arg_name in kwargs.keys():
        if arg_name not in allowed_param_names:
            unsupported_kwargs.append(arg_name)
        else:
            new_kwargs[arg_name] = kwargs[arg_name]

    # NOTE: If you see this warnings followed by an error with the same parameter
    # names as listed here, then the proper fix is to explicitly add the parameters
    # to the function signature, not to modify _filter_init_kwargs.

    if len(unsupported_kwargs) > 0:
        logger.warning(
            "Found unsupported parameters for %s: %s, "
            "they will be not be passed to the block constructor.",
            cls.__name__,
            unsupported_kwargs,
        )

    return new_kwargs


def _wrap(block_cls):
    def _wrapped(*args, block_spec=None, discrete_interval=None, **kwargs):
        kwargs = _filter_init_kwargs(block_cls, kwargs)
        return block_cls(*args, **_convert_bools(kwargs))

    return _loads(block_cls)(_wrapped)


def _wrap_reshape(block_cls):
    # A document holds a tuple of dimensions as an array of floats.
    def _wrapped(*args, block_spec=None, discrete_interval=None, shape=None, **kwargs):
        kwargs = _filter_init_kwargs(block_cls, kwargs)
        if shape is not None and not isinstance(shape, str):
            shape = tuple(int(n) for n in np.ravel(shape))
        return block_cls(shape, *args, **_convert_bools(kwargs))

    return _loads(block_cls)(_wrapped)


def _wrap_axis(block_cls):
    # A document holds the axis as a float; the block takes an int.
    def _wrapped(*args, block_spec=None, discrete_interval=None, axis=None, **kwargs):
        kwargs = _filter_init_kwargs(block_cls, kwargs)
        if axis is not None:
            kwargs["axis"] = int(axis)
        return block_cls(*args, **_convert_bools(kwargs))

    return _loads(block_cls)(_wrapped)


def _wrap_reducer(block_cls):
    def _wrapped(*args, block_spec=None, discrete_interval=None, **kwargs):
        n_in = len(block_spec.inputs)
        kwargs = _filter_init_kwargs(block_cls, kwargs)
        return block_cls(n_in, **_convert_bools(kwargs))

    return _loads(block_cls)(_wrapped)


def _wrap_discrete(block_cls):
    def _wrapped(*args, block_spec=None, discrete_interval=None, **kwargs):
        kwargs = _filter_init_kwargs(block_cls, kwargs)
        # T-037-followup: prefer per-block `dt` from the JSON parameters when
        # present; fall back to the model-wide `discrete_interval`. This lets
        # blocks (UnitDelay, ZeroOrderHold, EdgeDetection, RateLimiter,
        # DiscreteClock, DerivativeDiscrete, ...) round-trip a per-block dt
        # rather than always sourcing it from `model.configuration.sample_time`.
        kwargs = _convert_bools(kwargs)
        dt = kwargs.pop("dt", None)
        takes_steps = "at_steps" in inspect.signature(block_cls.__init__).parameters
        if kwargs.get("at_steps"):
            # No period of its own: the model-wide interval is not this block's.
            dt = None
        elif dt is None:
            dt = discrete_interval
        if dt is None and not (takes_steps and kwargs.get("at_steps")):
            raise BlockParameterError(
                f"{block_cls.__name__} has no sample time: the block gives no "
                "dt and the model has no discrete interval"
                + (
                    "; give it a dt, or at_steps=True to update it at every "
                    "major step"
                    if takes_steps
                    else "; its update reads the period, so it cannot update "
                    "at major steps and needs a dt"
                )
            )
        return block_cls(dt, **kwargs)

    return _loads(block_cls)(_wrapped)


# Mapping of block types to their corresponding block creation functions
# MappingProxyType makes this dictionary read-only
_fcn_map = MappingProxyType(
    {
        "core.Abs": _wrap(library.Abs),
        "core.Adder": _wrap_reducer(library.Adder),
        "core.Arithmetic": _wrap_reducer(library.Arithmetic),
        "core.Battery": _wrap(Battery),
        "core.BatteryCell": _wrap(library.BatteryCell),
        "core.BatteryPack": BatteryPackBlock,
        # bus creator
        # bus selector
        "core.BandLimitedNoise": BandLimitedNoiseBlock,
        "core.Chirp": _wrap(library.Chirp),
        "core.Clock": _wrap(library.Clock),
        "core.CustomLeafSystem": CustomLeafSystemBlock,
        "core.DiscreteClock": _wrap_discrete(library.DiscreteClock),
        "core.Comparator": _wrap(library.Comparator),
        # conditional
        "core.Constant": _wrap(library.Constant),
        "core.CoordinateRotation": _wrap(library.CoordinateRotation),
        "core.CoordinateRotationConversion": _wrap(
            library.CoordinateRotationConversion
        ),
        "core.CosineWave": CosineWaveBlock,
        "core.CrossProduct": _wrap(library.CrossProduct),
        "core.DataSource": DataSourceBlock,
        "core.DeadZone": _wrap(library.DeadZone),
        # "core.Delay": _wrap(library.None),
        "core.Demux": DemuxBlock,
        "core.Derivative": _wrap(library.Derivative),
        "core.DerivativeDiscrete": _wrap_discrete(library.DerivativeDiscrete),
        "core.DiscreteGust": _wrap(library.DiscreteGust),
        "core.DiscreteInitializer": DiscreteInitializerBlock,
        "core.DiscreteTimeLinearQuadraticRegulator": _wrap(
            library.DiscreteTimeLinearQuadraticRegulator
        ),
        "core.DotProduct": _wrap(library.DotProduct),
        "core.DrydenTurbulence": _wrap(library.DrydenTurbulence),
        # drive cycle
        "core.EdgeDetection": _wrap_discrete(library.EdgeDetection),
        "core.EnabledSubsystem": _wrap_container(library.EnabledSubsystem),
        "core.Exponent": _wrap(library.Exponent),
        "core.Expression": ExpressionBlock,
        "core.Fault": _wrap(library.Fault),
        "core.FilterDiscrete": FilterDiscreteBlock,
        "core.Gain": _wrap(library.Gain),
        # group implemented in model_interface.py
        "core.IfThenElse": _wrap(library.IfThenElse),
        # image segmentation
        # image source
        "core.Inport": IOPortBlock,
        "core.Integrator": IntegratorBlock,
        "core.IntegratorDiscrete": IntegratorDiscreteBlock,
        # iterator [and its loop control blocks]
        # linearized sysyem
        # State estimators from Kalman filter family
        "core.KalmanFilter": KalmanFilterBlock,
        "core.InfiniteHorizonKalmanFilter": _wrap(library.InfiniteHorizonKalmanFilter),
        "core.UnscentedKalmanFilter": UnscentedKalmanFilterBlock,
        "core.ExtendedKalmanFilter": ExtendedKalmanFilterBlock,
        "core.Luenberger": _wrap_discrete(library.Luenberger),
        "core.LinearDiscreteTimeMPC": LinearDiscreteTimeMPCBlock,
        "core.LinearQuadraticGaussian": _wrap(library.LinearQuadraticGaussian),
        "core.LinearQuadraticRegulator": _wrap(library.LinearQuadraticRegulator),
        "core.Log": _wrap(library.Logarithm),
        "core.LogicalOperator": _wrap(library.LogicalOperator),
        "core.LogicalReduce": _wrap(library.LogicalReduce),
        "core.LookupTable1d": _wrap(library.LookupTable1d),
        "core.LookupTable2d": _wrap(library.LookupTable2d),
        # loop blah, iterator blocks
        "core.MatrixConcatenation": _wrap_reducer(library.MatrixConcatenation),
        "core.MatrixInversion": _wrap(library.MatrixInversion),
        "core.MatrixMultiplication": _wrap_reducer(library.MatrixMultiplication),
        "core.MatrixTransposition": _wrap(library.MatrixTransposition),
        "core.MinMax": _wrap_reducer(library.MinMax),
        "core.ModelicaFMU": ModelicaFMUBlock,
        "core.Mux": _wrap_reducer(library.Multiplexer),
        "core.MuJoCo": MuJoCoBlock,
        # object detection
        "core.Offset": _wrap(library.Offset),
        "core.Outport": IOPortBlock,
        "core.PID": PIDBlock,
        "core.PID_Discrete": PIDDiscreteBlock,
        "core.PIDController2DOF": _wrap(library.PIDController2DOF),
        "core.Power": _wrap(library.Power),
        "core.PyTorch": PyTorchBlock,
        "core.TensorFlow": TensorFlowBlock,
        "core.MLP": _wrap(library.MLP),
        "core.ONNX": _wrap(library.ONNX),
        "core.Product": _wrap_reducer(library.Product),
        "core.ProductOfElements": _wrap_axis(library.ProductOfElements),
        "core.Pulse": _wrap(library.Pulse),
        "core.PythonScript": PythonScriptBlock,
        "core.PyTwin": PyTwinBlock,
        "core.Quantizer": _wrap(library.Quantizer),
        "core.Ramp": _wrap(library.Ramp),
        "core.RandomNumber": RandomNumberBlock,
        "core.RateTransition": RateTransitionBlock,
        "core.RuntimeAssurance": RuntimeAssuranceBlock,
        "core.RateLimiter": _wrap_discrete(library.RateLimiter),
        "core.Reciprocal": _wrap(library.Reciprocal),
        # "core.ReferenceSubmodel": implemented in model_interface.py
        "core.Relay": _wrap(library.Relay),
        # replicator
        "core.RigidBody": _wrap(library.RigidBody),
        "core.Ros2Publisher": Ros2PublisherBlock,
        "core.Ros2Subscriber": Ros2SubscriberBlock,
        "core.Saturate": _wrap(library.Saturate),
        "core.Sawtooth": _wrap(library.Sawtooth),
        "core.ScalarBroadcast": _wrap(library.ScalarBroadcast),
        "core.Sensor": SensorBlock,
        "core.SignalDatatypeConversion": _wrap(library.SignalDatatypeConversion),
        "core.SineWave": _wrap(library.Sine),
        "core.SINDy": SindyBlock,
        "core.Reshape": _wrap_reshape(library.Reshape),
        "core.Slice": _wrap(library.Slice),
        "core.SquareRoot": _wrap(library.SquareRoot),
        "core.Atan2": _wrap(library.Atan2),
        "core.Buffer": _wrap(library.Buffer),
        "core.ComplexConjugate": _wrap(library.ComplexConjugate),
        "core.Hypotenuse": _wrap(library.Hypotenuse),
        "core.Modulus": _wrap(library.Modulus),
        "core.Remainder": _wrap(library.Remainder),
        "core.Sign": _wrap(library.Sign),
        "core.SineCosine": _wrap(library.SineCosine),
        "core.ComplexToMagnitudeAngle": _wrap(library.ComplexToMagnitudeAngle),
        "core.ComplexToRealImag": _wrap(library.ComplexToRealImag),
        "core.CrossingDetector": _wrap(library.CrossingDetector),
        "core.DirectLookupTable": _wrap(library.DirectLookupTable),
        "core.IndexAssignment": _wrap(library.IndexAssignment),
        "core.Selector": _wrap(library.Selector),
        "core.Memory": _wrap(library.Memory),
        "core.Merge": _wrap(library.Merge),
        "core.MagnitudeAngleToComplex": _wrap(library.MagnitudeAngleToComplex),
        "core.RealImagToComplex": _wrap(library.RealImagToComplex),
        "core.SecondOrderIntegrator": _wrap(library.SecondOrderIntegrator),
        "core.Unbuffer": _wrap(library.Unbuffer),
        "core.Stack": StackBlock,
        "core.StackDemux": StackDemuxBlock,
        "core.StackMux": _wrap_reducer(library.Mux),
        "core.StandardAtmosphere": _wrap(library.StandardAtmosphere),
        "core.StateMachine": StateMachineBlock,
        "core.StateSpace": StateSpaceBlock,
        "core.StateSpaceDiscrete": StateSpaceDiscreteBlock,
        "core.ShiftRegister": ShiftRegisterBlock,
        "core.MaskedDelayBuffer": MaskedDelayBufferBlock,
        "core.VariableTransportDelay": VariableTransportDelayBlock,
        "core.Step": _wrap(library.Step),
        "core.Stop": _wrap(library.Stop),
        "core.SumOfElements": _wrap_axis(library.SumOfElements),
        "core.TransferFunction": TransferFunctionBlock,
        "core.TransferFunctionDiscrete": TransferFunctionDiscreteBlock,
        "core.TransportDelay": TransportDelayBlock,
        "core.TriggeredSubsystem": _wrap_container(library.TriggeredSubsystem),
        "core.Trigonometric": _wrap(library.Trigonometric),
        "core.TruthTable": TruthTableBlock,
        "core.UnitDelay": _wrap_discrete(library.UnitDelay),
        "core.VideoSink": VideoSinkBlock,
        "core.VideoSource": _wrap(library.VideoSource),
        "core.VonKarmanTurbulence": _wrap(library.VonKarmanTurbulence),
        "core.WhiteNoise": WhiteNoiseBlock,
        "core.WindShear": _wrap(library.WindShear),
        "core.ZeroCrossingTriggeredSubsystem": _wrap_container(
            ZeroCrossingTriggeredSubsystem
        ),
        "core.ZeroOrderHold": _wrap_discrete(library.ZeroOrderHold),
        # An acausal component written as data
        "acausal.Component": AcausalComponentBlock,
        # Acausal electrical blocks
        # "BLDC" is the legacy Collimator-era JSON type name for the
        # combined motor-inverter model that was ported as IntegratedMotor
        # (T-135) — same contract: trq_req_norm causal input, pos/neg pins,
        # shaft flange, optional heat port.
        "acausal.electrical.AveragedChopper": _wrap(electrical.AveragedChopper),
        "acausal.electrical.BLDC": _load_only(_wrap(electrical.IntegratedMotor)),
        "acausal.electrical.Battery": _wrap(electrical.Battery),
        "acausal.electrical.Capacitor": _wrap(electrical.Capacitor),
        "acausal.electrical.CurrentSensor": _wrap(electrical.CurrentSensor),
        "acausal.electrical.CurrentSource": _wrap(electrical.CurrentSource),
        "acausal.electrical.Ground": _wrap(electrical.Ground),
        "acausal.electrical.IdealDiode": _wrap(electrical.IdealDiode),
        "acausal.electrical.IdealMotor": _wrap(electrical.IdealMotor),
        "acausal.electrical.Inductor": _wrap(electrical.Inductor),
        "acausal.electrical.IntegratedMotor": _wrap(electrical.IntegratedMotor),
        "acausal.electrical.Resistor": _wrap(electrical.Resistor),
        "acausal.electrical.VoltageSensor": _wrap(electrical.VoltageSensor),
        "acausal.electrical.VoltageSource": _wrap(electrical.VoltageSource),
        # Acausal hydraulic blocks
        "acausal.hydraulic.Accumulator": _wrap(hydraulic.Accumulator),
        "acausal.hydraulic.HydraulicActuatorLinear": _wrap(
            hydraulic.HydraulicActuatorLinear
        ),
        "acausal.hydraulic.HydraulicProperties": _wrap(hydraulic.HydraulicProperties),
        "acausal.hydraulic.MassflowSensor": _wrap(hydraulic.MassflowSensor),
        "acausal.hydraulic.Pipe": _wrap(hydraulic.Pipe),
        "acausal.hydraulic.PressureSensor": _wrap(hydraulic.PressureSensor),
        "acausal.hydraulic.PressureSource": _wrap(hydraulic.PressureSource),
        "acausal.hydraulic.Pump": _wrap(hydraulic.Pump),
        # Acausal rotational blocks
        "acausal.rotational.Damper": _wrap(rotational.Damper),
        "acausal.rotational.Engine": _wrap(rotational.Engine),
        "acausal.rotational.FixedAngle": _wrap(rotational.FixedAngle),
        "acausal.rotational.Friction": _wrap(rotational.Friction),
        "acausal.rotational.Gear": _wrap(rotational.Gear),
        "acausal.rotational.IdealPlanetary": _wrap(rotational.IdealPlanetary),
        "acausal.rotational.IdealWheel": _wrap(rotational.IdealWheel),
        "acausal.rotational.Inertia": _wrap(rotational.Inertia),
        "acausal.rotational.MotionSensor": _wrap(rotational.MotionSensor),
        "acausal.rotational.Propeller": _wrap(rotational.Propeller),
        "acausal.rotational.SpeedSource": _wrap(rotational.SpeedSource),
        "acausal.rotational.Spring": _wrap(rotational.Spring),
        "acausal.rotational.TorqueSensor": _wrap(rotational.TorqueSensor),
        "acausal.rotational.TorqueSource": _wrap(rotational.TorqueSource),
        # Acausal thermal blocks
        "acausal.thermal.HeatCapacitor": _wrap(thermal.HeatCapacitor),
        "acausal.thermal.HeatflowSensor": _wrap(thermal.HeatflowSensor),
        "acausal.thermal.HeatflowSource": _wrap(thermal.HeatflowSource),
        "acausal.thermal.Insulator": _wrap(thermal.Insulator),
        "acausal.thermal.Radiation": _wrap(thermal.Radiation),
        "acausal.thermal.TemperatureSensor": _wrap(thermal.TemperatureSensor),
        "acausal.thermal.TemperatureSource": _wrap(thermal.TemperatureSource),
        # Acausal translational blocks
        "acausal.translational.Damper": _wrap(translational.Damper),
        "acausal.translational.FixedPosition": _wrap(translational.FixedPosition),
        "acausal.translational.ForceSensor": _wrap(translational.ForceSensor),
        "acausal.translational.ForceSource": _wrap(translational.ForceSource),
        "acausal.translational.Friction": _wrap(translational.Friction),
        "acausal.translational.Mass": _wrap(translational.Mass),
        "acausal.translational.MotionSensor": _wrap(translational.MotionSensor),
        "acausal.translational.SpeedSource": _wrap(translational.SpeedSource),
        "acausal.translational.Spring": _wrap(translational.Spring),
        # Quanser blocks
        "quanser.QubeServoModel": _wrap(library.QubeServoModel),
        "quanser.QuanserHAL": _wrap_discrete(library.QuanserHAL),
    }
)


def get_block_fcn(node_type: str):
    return _fcn_map[node_type]


def _build_kind_map() -> MappingProxyType:
    kinds: dict[type, str] = {}
    for kind, fcn in _fcn_map.items():
        for cls in getattr(fcn, "block_classes", ()):
            if not isinstance(cls, type):
                continue  # optional dependency missing: library stub, not a class
            if cls in kinds:
                raise RuntimeError(
                    f"{cls.__name__} is registered under two kinds: "
                    f"{kinds[cls]} and {kind}"
                )
            kinds[cls] = kind
    return MappingProxyType(kinds)


# class -> kind, derived from _fcn_map; the exporter's only source of kinds.
_kind_map = _build_kind_map()


def kind_for_class(block_cls: type) -> str | None:
    """The JSON kind a block class exports as, or None if it has no entry.

    Matches the exact class: a subclass of a registered block is not that
    block (its constructor and parameters may differ), so the exporter falls
    back to core.CustomLeafSystem for it.
    """
    return _kind_map.get(block_cls)


def registered_kinds() -> list[str]:
    return list(_fcn_map)


def class_for_kind(kind: str) -> type | None:
    """The block class the loader builds for ``kind``; ``None`` for a legacy
    alias, which has no class of its own."""
    classes = getattr(_fcn_map[kind], "block_classes", ())
    return classes[0] if classes else None


# Kinds the strict loader (from_model_json.load_model_strict) accepts: blocks
# that compute from their numeric parameters alone. Every other registered
# kind is listed in STRICT_EXCLUDED with the reason; a kind added to _fcn_map
# must be classified in one of the two (test_strict_loader checks that).
STRICT_EXCLUDED = MappingProxyType(
    {
        "core.CustomLeafSystem": "imports or execs user code named by the document",
        "core.PythonScript": "runs the document's Python source",
        "core.DataSource": "reads a file named by the document",
        "core.ModelicaFMU": "loads a native FMU binary named by the document",
        "core.MuJoCo": "reads a model file named by the document; port scripts are Python source",
        "core.ONNX": "loads a model file named by the document",
        "core.PyTorch": "unpickles a model file named by the document",
        "core.TensorFlow": "loads a SavedModel directory named by the document",
        "core.PyTwin": "loads a .twin file named by the document",
        "core.VideoSink": "writes a file named by the document",
        "core.VideoSource": "reads a file named by the document",
        "core.Ros2Publisher": "imports a module named by the document and talks to ROS 2",
        "core.Ros2Subscriber": "imports a module named by the document and talks to ROS 2",
        "quanser.QuanserHAL": "hardware I/O",
    }
)

STRICT_KINDS = frozenset(k for k in _fcn_map if k not in STRICT_EXCLUDED)

# Kinds whose node owns a sub-diagram (its submodel), held in the document the
# way a core.Group's is: under `submodels`, referenced by the node's uuid.
CONTAINER_KINDS = frozenset(
    {
        "core.EnabledSubsystem",
        "core.TriggeredSubsystem",
        "core.ZeroCrossingTriggeredSubsystem",
    }
)

# Nonlinear Kalman filters whose node owns its continuous plant the same way:
# a sub-diagram under `submodels` referenced by the node's uuid, built with
# for_continuous_plant from the node's literal parameters (G, Q, R arrays and
# the method's other arguments). A node naming a registered reference
# submodel instead (`plant_submodel_uuid`) loads on the permissive path only.
PLANT_KINDS = frozenset({"core.ExtendedKalmanFilter", "core.UnscentedKalmanFilter"})
