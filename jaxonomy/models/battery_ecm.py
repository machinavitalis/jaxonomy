# SPDX-License-Identifier: MIT

import jax
import jax.numpy as jnp
import numpy as np

from jaxonomy.framework import LeafSystem


def _evenly_spaced(start, stop, num):
    """``jnp.linspace(start, stop, num)`` as NumPy, in JAX's default float dtype
    and by its arithmetic (``start + i * step``, the last point ``stop``): the
    same values, and no program compiled to make them."""
    dt = np.dtype(jax.dtypes.canonicalize_dtype(np.float64)).type
    out = dt(start) + np.arange(num, dtype=dt) * ((dt(stop) - dt(start)) / dt(num - 1))
    out[-1] = dt(stop)
    return out


class Battery(LeafSystem):
    """
    Continuous-time system for an Equivalent Circuit Model of a battery.
    open-circuit voltage, Resistances and Capacitances are linearly
    interpolated against SoC from provided input data.
    """

    def __init__(
        self,
        soc_0=1.0,  # initial value of SoC
        vc1_0=0.0,  # initial value of voltage across capacitor
        Q=100.0,  # total capacity of the battery
        soc_points=_evenly_spaced(0.0, 1.0, 11),  # discrete SoC points at which v_0, Rs, R1, and C1 are specified
        v0_points=5.0 * np.ones(11),  # discrete values of v0 at soc_points
        Rs_points=15e-03 * np.ones(11),  # discrete values of Rs at soc_points
        R1_points=25e-03 * np.ones(11),  # discrete values of R1 at soc_points
        C1_points=3e03 * np.ones(11),  # discrete values of C1 at soc_points
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        self.soc_0 = soc_0
        self.vc1_0 = vc1_0
        self.Q = Q

        self.soc_points = soc_points
        # fixed at construction; declared so that a model document carries them
        self.declare_static_parameters(
            soc_0=soc_0, vc1_0=vc1_0, Q=Q, soc_points=soc_points
        )
        self.declare_dynamic_parameter(
            "v0_points", v0_points
        )  # declare as parameters so that these can be changed in the context
        self.declare_dynamic_parameter("Rs_points", Rs_points)
        self.declare_dynamic_parameter("R1_points", R1_points)
        self.declare_dynamic_parameter("C1_points", C1_points)

        self.declare_input_port()  # input port for the discharge current

        self.declare_continuous_state(
            shape=(2,),  # Two continuous states: soc and vc1
            ode=self.ode,
            default_value=jnp.array([self.soc_0, self.vc1_0]),
        )

        self.declare_output_port(
            self._eval_output_soc, default_value=0.5
        )  # output port for soc
        self.declare_output_port(
            self._eval_output_vt, default_value=2.5
        )  # output port for terminal voltage vt

    def _eval_output_soc(
        self, time, state, current, **params
    ):  # output port evaluation for soc
        x = state.continuous_state
        soc = x[0]
        return soc

    def _eval_output_vt(
        self, time, state, current, **params
    ):  # output port evaluation for vt
        x = state.continuous_state
        soc = x[0]
        vc1 = x[1]

        v0 = jnp.interp(soc, self.soc_points, params["v0_points"])
        Rs = jnp.interp(soc, self.soc_points, params["Rs_points"])

        vt = v0 - current * Rs - vc1  # compute terminal voltage
        return vt

    def ode(self, time, state, current, **params):  # ODE system in soc and vt
        x = state.continuous_state
        soc = x[0]
        vc1 = x[1]

        R1 = jnp.interp(soc, self.soc_points, params["R1_points"])
        C1 = jnp.interp(soc, self.soc_points, params["C1_points"])
        dot_soc = -current / 3600.0 / self.Q  # compute d/dt (soc)
        dot_vc1 = current / C1 - vc1 / R1 / C1  # compute d/dt (vc1)
        return jnp.array([dot_soc, dot_vc1])


def soc_estimator(
    cell: Battery,
    dt: float,
    *,
    voltage_noise_std: float,
    current_noise_std: float,
    initial_soc: float,
    capacity_std: float = 0.05,
    initial_soc_std: float = 0.25,
    name: str = "soc_estimator",
    **kwargs,
):
    """An extended Kalman filter that estimates ``cell``'s state of charge from
    its measured current and terminal voltage, sampled every ``dt`` seconds.

    The filter's model is ``cell`` itself (its capacity and tables, the
    datasheet a designer knows), a :class:`Battery` with state ``[soc, vc1]``;
    its noise comes from the sensors:

    - the current sensor's noise ``current_noise_std`` (A per sample) enters
      both states the way the current does, ``dt * [-1 / (3600 Q), 1 / C1]``
      (the smallest ``C1`` of the table);
    - the capacity's relative uncertainty ``capacity_std`` makes the coulomb
      count drift, taken at a 1 C current: ``capacity_std * dt / 3600`` of
      charge per sample;
    - the voltage sensor's noise ``voltage_noise_std`` (V) is the measurement
      noise.

    The initial covariance is ``initial_soc_std`` on the charge and, on the RC
    voltage, what the largest ``R1`` of the table holds at 1 C.

    Returns an :class:`~jaxonomy.library.ExtendedKalmanFilter` (a model
    document holds it, with the cell's model inline): input 0 the measured
    current (A, positive on discharge), input 1 the measured terminal voltage
    (V); output 0 the estimate ``[soc, vc1]``. ``kwargs`` go to the filter
    (``enable_output_state_covariance=True`` adds the covariance, whose
    ``[0, 0]`` is the charge's variance).

    Measured bounds (``test/models/test_soc_estimator.py``): a 3 Ah cell under
    1 C pulses, its voltage read at 1 Hz with 5 mV of noise, the filter
    started 0.4 off the true charge: within 0.03 of it by 30 s and from then
    on; from 300 s on, within 0.002 on the cell's own model, within 0.01 on a
    cell with 5 % more or less capacity than the model, and within 0.02 on a
    cell with 10 % more capacity and 10 % more series resistance read by a
    current sensor with 50 mA of noise. The voltage corrects the charge in
    proportion to the open-circuit curve's slope, so where the curve is flat
    the estimate follows the coulomb count.
    """
    import numpy as np

    from ..library import ExtendedKalmanFilter
    from ..framework import DiagramBuilder

    for label, value in (("voltage_noise_std", voltage_noise_std),
                         ("current_noise_std", current_noise_std),
                         ("initial_soc_std", initial_soc_std), ("dt", dt)):
        if not float(value) > 0:
            raise ValueError(f"soc_estimator: {label} must be positive, got {value!r}")
    if not float(capacity_std) >= 0:
        raise ValueError(f"soc_estimator: capacity_std must be zero or more, got {capacity_std!r}")
    if not 0.0 <= float(initial_soc) <= 1.0:
        raise ValueError(f"soc_estimator: initial_soc must be in [0, 1], got {initial_soc!r}")

    Q = float(cell.Q)
    tables = {
        k: np.asarray(cell.dynamic_parameters[k].get())
        for k in ("v0_points", "Rs_points", "R1_points", "C1_points")
    }
    b = DiagramBuilder()
    model = b.add(Battery(
        soc_0=float(initial_soc), vc1_0=0.0, Q=Q, soc_points=np.asarray(cell.soc_points),
        name="cell_model", **{k: jnp.asarray(v) for k, v in tables.items()},
    ))
    b.export_input(model.input_ports[0], "current")
    b.export_output(model.output_ports[1], "vt")
    plant = b.build(name=f"{name}_model")

    # The sampled noise, as the filter steps it (``discretized_noise``).
    g = float(dt) * np.array([-1.0 / (3600.0 * Q), float(np.max(1.0 / tables["C1_points"]))])
    Qd = float(current_noise_std) ** 2 * np.outer(g, g)
    Qd[0, 0] += (float(capacity_std) * float(dt) / 3600.0) ** 2
    Rd = np.array([[float(voltage_noise_std) ** 2]])
    vc1_std = float(np.max(tables["R1_points"])) * Q
    P0 = np.diag([float(initial_soc_std) ** 2, vc1_std**2])
    return ExtendedKalmanFilter.for_continuous_plant(
        plant, float(dt), G_func=np.eye(2), Q_func=Qd, R_func=Rd,
        x_hat_0=np.array([float(initial_soc), 0.0]), P_hat_0=P0,
        discretization_method="euler", discretized_noise=True, name=name, **kwargs,
    )
