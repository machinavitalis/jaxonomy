# Jaxonomy Skill

You are using Jaxonomy, a JAX-native engine for modeling and simulating hybrid
dynamical systems by block-diagram composition. This file is your operating
manual for *using* the library. Read it before suggesting any Jaxonomy code.
(If you are *modifying* Jaxonomy itself, read `AGENTS.md` and the `AGENTS/`
docs instead.)

## What Jaxonomy does

Jaxonomy composes continuous physics, discrete control, and event-driven logic
into a single model, and runs it on JAX — JIT-compilable, `vmap`-batchable, and
**differentiable end to end**. Its thesis: modeling and simulation is most
useful when it is optimization-ready, so every output, objective, and
constraint is differentiable w.r.t. parameters, initial conditions, and network
weights by default.

It is the engine at the base of a larger stack (robotics and embedded
deployment layer on top of it). For the full architecture, design philosophy,
and invariants, read `AGENTS/CONTEXT.md` — don't restate it here.

## When to use Jaxonomy

Use it when the user is:

- Building a block-diagram model of a dynamical system (continuous, discrete,
  or hybrid) and simulating it.
- Closing a control loop — LQR, MPC, PID, or a Kalman/EKF/UKF estimator around
  a plant.
- Differentiating *through* a simulation: parameter calibration against data,
  trajectory optimization, controller tuning, neural ODE / SINDy, digital-twin
  updates.
- Acausal / multi-physics modeling (electrical, thermal, fluid, mechanical) via
  `jaxonomy.acausal`.
- Uncertainty quantification (Monte Carlo, Sobol, LHS, qMC) via `jaxonomy.uq`.
- Batch/ensemble simulation with `vmap`, or GPU/TPU-accelerated runs.

## When NOT to use Jaxonomy

- **Just integrating an ODE.** Use Diffrax directly. Jaxonomy adds
  block-diagram composition, hybrid dynamics, events, and state machines on top
  of a solver — if none of that is needed, it's overhead.
- **Robotics with joints/actuators/contacts/kinematic chains.** Use Jaxterity,
  the robotics layer built on top of Jaxonomy. Don't re-implement URDF import,
  articulated dynamics, or WBC here.
- **Embedded codegen / cross-compilation to silicon.** That's a downstream
  deployment concern, out of scope for Jaxonomy.
- **A hosted/cloud simulation platform, web UI, or collaborative editor.** Not
  what this library is; see `AGENTS/CONTEXT.md` ("What Jaxonomy is NOT").

## Core API surface, in order of how often agents will use it

### Build a diagram, create a context, simulate

```python
import jaxonomy as jx

builder = jx.DiagramBuilder()
plant      = builder.add(jx.library.LTISystem(A, B, C, D))
controller = builder.add(jx.library.LinearQuadraticRegulator(A, B, Q, R))
builder.connect(plant.output_ports[0], controller.input_ports[0])
builder.connect(controller.output_ports[0], plant.input_ports[0])

diagram = builder.build()
context = diagram.create_context()          # holds state + parameters
results = jx.simulate(
    diagram,
    context,
    (0.0, 5.0),                             # t_span, a (start, stop) tuple
    recorded_signals={"x": plant.output_ports[0]},
)
print(results.time.shape, results.outputs["x"].shape)
```

- `DiagramBuilder.add(block)` returns a handle whose `.input_ports[i]` /
  `.output_ports[i]` you wire with `builder.connect(src_out, dst_in)`.
- The `Context` is an immutable carrier of state and parameters — thread it
  through; don't mutate it in place.
- `jx.simulate(system, context, t_span, ...)` is the entry point; the whole call
  is differentiable and `jit`/`vmap`-friendly. The time span is a
  `(start, stop)` tuple, passed positionally or as `t_span=` — there is no
  `stop_time`, `start_time`, or `end_time` keyword.
- **Nothing is recorded unless you ask for it.** Without `recorded_signals=`,
  the run still succeeds but `results.time` and `results.outputs` are both
  `None`. This is the most common reason a first Jaxonomy script appears to
  produce nothing.

### Results options: the solver's steps or a fixed grid

By default (`ResultsMode.auto`) a row is recorded at every solver step and
event, so `results.time` is wherever the solver chose to step — it changes
with `rtol`, the solver, and even the machine. To compare runs, or to key
rows on time, ask for a fixed grid:

```python
from jaxonomy.simulation import ResultsMode, ResultsOptions

results = jx.simulate(
    diagram, context, (0.0, 10.0),
    recorded_signals={"x": plant.output_ports[0]},
    results_options=ResultsOptions(
        mode=ResultsMode.fixed_interval, fixed_results_interval=0.01,
    ),
)
# results.time is t0 + k * 0.01 for k = 0..1000, exact on integer nanoseconds
```

- Rows are evaluated from the solver's own continuous extension (Dopri5 /
  scipy RK45 dense output, the BDF interpolating polynomial; a cubic Hermite
  for fixed-step `rk4`), so their error is of the solver's own order rather
  than a linear interpolation's, and the solver takes exactly the steps it
  takes in `auto` mode.
- An instant on a discrete update or a zero-crossing reset gets the state
  after it; rows are never interpolated across an event. A terminal event
  ends the grid at the last instant reached.
- The interval (and `t0`) must be whole nanoseconds; `t_end` is a row only
  when it falls on the grid. `max_results_interval` (which caps the step in
  `auto` mode) is ignored here, with a warning.
- The row count is static, so with `postprocess=False` `results.time` and
  `results.outputs` are fixed-shape `(N + 1, ...)` arrays under `jax.jit`,
  `jax.vmap` and `jax.jacfwd`; `simulate_batch` members share the grid.
  Reverse mode (`jax.grad`) needs `SimulatorOptions(enable_autodiff=True)`
  and the final context, or `record_trajectory`: through a fixed grid, or
  without `enable_autodiff`, `simulate` raises a `ValueError` saying so.

### Library blocks

Standard blocks live under `jx.library`, split by category (sources, math_ops,
logic, routing, dynamics, nonlinearities, tables); `jx.library.primitives`
re-exports them for back-compat. Controls/estimation blocks (LQR, MPC, PID,
Kalman/EKF/UKF) are library blocks too — prefer them over hand-rolling. A
cell's state of charge has one packaged:
`jx.models.soc_estimator(cell, dt, voltage_noise_std=, current_noise_std=,
initial_soc=)`, an EKF around the equivalent-circuit `jx.models.Battery`.
A sensor slower than its filter (a 5 Hz fix into a 100 Hz Kalman filter)
sends its measurement through a `RateTransition` and its
`Sensor(fresh_output=True)` flag to the filter's `valid` input
(`enable_validity=True`), so each fix corrects once, on the tick it arrives
(`docs/examples/sensor_fusion_two_rates.ipynb`).
`LinearQuadraticGaussian(state_output=True)` puts its estimate on an output,
`x_hat`.
To test logic against faults, put a `jx.library.Fault` on each signal (a
stuck, frozen, offset, scaled, dropped or noisy reading, from a time or a
trigger), run one scenario per `FaultSpec` as one batch with
`simulate_faults`, and read each scenario's deadline with
`check_safe_state` (on a fixed results grid for exact times).

### Atmosphere and wind

`jx.library.StandardAtmosphere` (kind `core.StandardAtmosphere`) gives the
International Standard Atmosphere up to 20 km from geometric altitude above
mean sea level: temperature (K), pressure (Pa), density (kg/m³) and speed of
sound (m/s), with `delta_temperature` for a non-standard day at unchanged
pressure; `isa_atmosphere`, `isa_density`, `isa_speed_of_sound`, ... are the
same as pure functions. `WindShear` (`core.WindShear`, and `wind_shear`) is a
steady wind from the height above ground, by a power or a logarithmic law: the
air's velocity in the world frame, east-north-up, m/s (north-east-down:
`[w[1], w[0], -w[2]]`), which a vehicle subtracts from its own velocity.
`from_direction` is the compass bearing the wind blows *from*, rad.
`dryden_low_altitude(height, wind_speed_6m)` is MIL-F-8785C's low-altitude
turbulence as `DrydenTurbulence`'s own arguments; its `[u, v, w]` are along the
mean wind, across it and vertical, so rotate them before adding them to a
world-frame wind. `VonKarmanTurbulence` (`core.VonKarmanTurbulence`) takes the
same arguments, with rational filters for the von Kármán spectra (within 5 % up
to `w L / V = 10`, 3 to 4 % under `sigma^2` in variance) and a default length of
762 m.

```python
import jaxonomy as jx
from jaxonomy import library as lib

assert abs(float(lib.isa_density(3000.0, 10.0)) - 0.877) < 1e-3

b = jx.DiagramBuilder()
height = b.add(lib.Constant(30.0, name="height"))
air = b.add(lib.StandardAtmosphere(name="air"))
shear = b.add(lib.WindShear(8.0, reference_height=10.0, from_direction=4.712, name="wind"))
gusts = b.add(lib.DrydenTurbulence(
    0.05, airspeed=20.0, seed=1, name="gusts",
    **lib.dryden_low_altitude(30.0, 7.7),   # 7.7 m/s at 6 m: light turbulence
))
rough = b.add(lib.VonKarmanTurbulence(      # the same arguments
    0.05, airspeed=20.0, seed=1, name="von_karman",
    **lib.dryden_low_altitude(30.0, 7.7),
))
b.connect(height.output_ports[0], air.input_ports[0])   # ground at sea level
b.connect(height.output_ports[0], shear.input_ports[0])
diagram = b.build()
res = jx.simulate(
    diagram, diagram.create_context(), (0.0, 5.0),
    recorded_signals={"density": air.output_ports[2], "wind": shear.output_ports[0],
                      "gust": gusts.output_ports[0], "rough": rough.output_ports[0]},
)
assert res.outputs["wind"][-1, 0] > 8.0        # from the west: blowing east
assert res.outputs["gust"].shape[1] == res.outputs["rough"].shape[1] == 3
```

### Signal-processing and indexing blocks

`SecondOrderIntegrator` (`core.SecondOrderIntegrator`) integrates an
acceleration to a position and a velocity, each optionally limited
(`position_lower`/`position_upper`, `velocity_lower`/`velocity_upper`); a
position limit also removes the velocity into it. `CrossingDetector`
(`core.CrossingDetector`) locates a signal crossing `offset` (`direction`
"rising", "falling" or "either") and reports `crossed` (true at that instant),
`count` and `last_time`; bound `max_major_step_length` when no block has
continuous state. `RealImagToComplex`, `ComplexToRealImag`,
`MagnitudeAngleToComplex` and `ComplexToMagnitudeAngle` convert complex
signals. `DirectLookupTable` selects an element, row or sub-table by zero-based
integer index (`out_of_range` "clip" or "error"); `IndexAssignment` writes a
value into chosen `indices` of a vector or `rows`/`cols` of a matrix. `Buffer`
collects samples into frames of `frame_size` with `overlap`, and `Unbuffer`
spreads frames back into samples. `Integrator` also takes `enable_wrap` (wrap
between `lower_limit` and `upper_limit`), `reset_edge` ("rising", "falling",
"either", "level") and `enable_external_initial_state`.

```python
import numpy as np
import jaxonomy as jx
from jaxonomy import library as lib

b = jx.DiagramBuilder()
accel = b.add(lib.Constant(1.0, name="accel"))
mass = b.add(lib.SecondOrderIntegrator(velocity_upper=2.0, name="mass"))
b.connect(accel.output_ports[0], mass.input_ports[0])
frames = b.add(lib.Buffer(4, overlap=2, dt=0.5, name="frames"))
b.connect(mass.output_ports[1], frames.input_ports[0])
diagram = b.build()
res = jx.simulate(
    diagram, diagram.create_context(), (0.0, 4.0),
    options=jx.SimulatorOptions(max_major_step_length=0.1),
    recorded_signals={"v": mass.output_ports[1], "frame": frames.output_ports[0]},
)
assert abs(float(np.max(res.outputs["v"])) - 2.0) < 1e-6   # held at the limit
assert res.outputs["frame"].shape[1:] == (4,)
```

### Element-wise, logic and delay blocks

`Modulus` (sign of the divisor, `mod(-7, 3) = 2`), `Remainder` (sign of the
dividend, `rem(-7, 3) = -1`), `Hypotenuse`, `ComplexConjugate`, `Atan2(y, x)`
(`[-pi, pi]`), `SineCosine` (outputs `sin`, `cos`) and `Sign` are element-wise
blocks, kinds `core.<name>`. `Power(None)` reads its exponent from a second
input; `Exponent("10")` is ten to the input. `LogicalOperator` takes `n_in`
inputs and `"xnor"`; `n_in=1` reduces one vector over its elements.
`DeadZone(lower_value=..., upper_value=...)` has separate edges, `Demux(widths=[1,
3, 2])` uneven outputs, `Saturate(upper_limit=1.0)` one limit, and `MinMax(1,
"max")` is the extremum of one signal. `IntegratorDiscrete` takes
`method="backward_euler" | "trapezoidal"`, `gain`, `reset_edge` and
`enable_external_initial_state`; `ShiftRegister` and `MaskedDelayBuffer` take
`enable_reset` and `enable_enable` inputs, the latter its length (up to
`max_steps`) from a port. A `UnitDelay` shows `initial_state` on `[0, dt)` and
`u(0)` on `[dt, 2dt)`. `Comparator(operator="==", atol=0, rtol=0)` is exact
equality. For a normal source with a stated mean, variance and seed use
`RandomSource(dt, "normal", {"mean": m, "std": sqrt(var)}, seed=k)`; for band-limited
white noise `WhiteNoise(correlation_time, noise_power=A, seed=k)` (variance `A`).

```python
import numpy as np
import jaxonomy as jx
from jaxonomy import library as lib

b = jx.DiagramBuilder()
t = b.add(lib.Clock(name="t"))
rem = b.add(lib.Remainder(name="rem"))
three = b.add(lib.Constant(3.0, name="three"))
b.connect(t.output_ports[0], rem.input_ports[0])
b.connect(three.output_ports[0], rem.input_ports[1])
acc = b.add(lib.IntegratorDiscrete(1.0, 0.0, method="trapezoidal", name="acc"))
b.connect(t.output_ports[0], acc.input_ports[0])
diagram = b.build()
res = jx.simulate(
    diagram, diagram.create_context(), (0.0, 4.0),
    recorded_signals={"rem": rem.output_ports[0], "acc": acc.output_ports[0]},
)
np.testing.assert_allclose(res.outputs["rem"], [0, 1, 2, 0, 1])
np.testing.assert_allclose(res.outputs["acc"], [0, 0.5, 2, 4.5, 8])   # t**2 / 2
```

### Step-wise, indexing and shape blocks

`Memory(initial_value)` has no sample time: over each major step its output is
the input at the step before. A major step ends at an event (a timed update, a
zero-crossing) or at `max_major_step_length`, so the result depends on the step
sequence of the run; on a fixed `max_major_step_length = h` it is `u(t - h)`.
Compare its input with its output for a previous-value test or an edge.
`Merge(n_in, initial_output)` takes `n_in` signals and a run flag for each (the
enable or trigger of the subsystem that made it) and holds its last flagged value.
`Selector(select="element" | "row" | "column")` and
`IndexAssignment(index_from="input", select=...)` take their index from a signal
(`out_of_range="clip"` or `"error"`); `Reshape((3, 2))` or `Reshape("column")`
keeps the element order; `SumOfElements(axis=0)` and `ProductOfElements(axis=1)`
reduce along one dimension; `Power(exponent_from_port=True)` takes its exponent
from a second input. `ShiftRegister`, `MaskedDelayBuffer`, `VariableTransportDelay`
and `LTISystemDiscrete` save to model JSON (kinds `core.ShiftRegister`,
`core.MaskedDelayBuffer`, `core.VariableTransportDelay`, `core.StateSpaceDiscrete`).
A `TriggeredSubsystem` whose submodel diagram holds discrete state advances it
once per trigger event.

A discrete block with no period of its own, in a model with no fixed step, is
refused unless it says it updates at each major step: `at_steps=True` (no `dt`)
on `ZeroOrderHold` (seeded by `initial_value`), `UnitDelay` (behaves as
`Memory`), `EnabledSubsystem(mode="hold")` (no `hold_period`),
`StateMachine(...)` and `StateMachine.from_chart(...)` (a period wake becomes
`"wake": "step"`). A block whose update reads its period (`IntegratorDiscrete`,
`DerivativeDiscrete`, `FilterDiscrete`, `PIDDiscrete`, `LTISystemDiscrete`,
`TransportDelay`, `ShiftRegister`, `Decimator`, ...) takes no `at_steps`: a major
step has no fixed length, so its coefficients have no value. With a fixed
`max_major_step_length = h` the steps lie on `t0 + k h`: a located zero crossing
ends a step but the next one ends at the next grid time, and per-step updates
store nothing at the crossing. `MinMax` of several inputs is element-wise;
a container (`EnabledSubsystem`, `TriggeredSubsystem`) refuses by block name a
submodel with updates at several rates or at every major step.

```python
import numpy as np
import jaxonomy as jx
from jaxonomy import library as lib
from jaxonomy.simulation import SimulatorOptions

b = jx.DiagramBuilder()
t = b.add(lib.Clock(name="t"))
mem = b.add(lib.Memory(-1.0, name="mem"))
b.connect(t.output_ports[0], mem.input_ports[0])
tab = b.add(lib.Constant(np.arange(12.0).reshape(3, 4), name="tab"))
row = b.add(lib.Constant(2.0, name="row"))
sel = b.add(lib.Selector("row", name="sel"))
b.connect(tab.output_ports[0], sel.input_ports[0])
b.connect(row.output_ports[0], sel.input_ports[1])
tot = b.add(lib.SumOfElements(axis=0, name="tot"))
tab2 = b.add(lib.Constant(np.arange(6.0).reshape(2, 3), name="tab2"))
b.connect(tab2.output_ports[0], tot.input_ports[0])
diagram = b.build()
res = jx.simulate(
    diagram, diagram.create_context(), (0.0, 1.0),
    options=SimulatorOptions(max_major_step_length=0.25),
    recorded_signals={
        "mem": mem.output_ports[0], "sel": sel.output_ports[0], "tot": tot.output_ports[0],
    },
)
np.testing.assert_allclose(res.outputs["mem"], [-1.0, 0.0, 0.25, 0.5, 0.5], atol=1e-9)
np.testing.assert_allclose(res.outputs["sel"][-1], [8.0, 9.0, 10.0, 11.0])
np.testing.assert_allclose(res.outputs["tot"][-1], [3.0, 5.0, 7.0])
```

### Electric propulsion

`jaxonomy.acausal.rotational.Propeller` (kind `acausal.rotational.Propeller`)
is a propeller or fan as a load on a shaft: `thrust = CT·ρ·n²·D⁴` (a causal
output, N) and `torque = CQ·ρ·n·|n|·D⁵` with `n = ω/2π` in rev/s, from
constant coefficients or from `J_table`/`CT_table`/`CQ_table` against the
advance ratio `J = V/(nD)`; `CQ = CP/2π`. Density and axial airspeed are
parameters, or causal inputs with `enable_density_port` /
`enable_airspeed_port` (an enabled input must be connected).
`propulsion.propeller_rotor_constants` gives `k_f`, `k_m` of `T = k_f·ω²`,
`Q = k_m·ω²` for a rigid-body model. `electrical.AveragedChopper`
(`acausal.electrical.AveragedChopper`) is the speed controller averaged over
its switching: `v2 = duty·v1`, `i1 = duty·i2`, duty clipped to [0, 1].
`propulsion.electric_propulsion_unit` wires battery → supply resistance →
chopper → motor → propeller inertia → propeller with sensors; the returned
unit finds the signals on the compiled system: `duty` in; `thrust`, `speed`,
`battery_current`, `battery_voltage`, `motor_current`, `soc` out. One of `n`
units on a shared pack is a pack of `1/n` the capacity and `n` times the
resistance. The motor has no no-load current.

```python
import math

import jaxonomy as jx
from jaxonomy import library as lib
from jaxonomy.acausal import (
    AcausalCompiler, AcausalDiagram, EqnEnv, electrical, propulsion, rotational,
)

ev, ad = EqnEnv(), AcausalDiagram()
unit = propulsion.electric_propulsion_unit(
    ev, ad,
    battery=electrical.Battery(
        ev, name="battery", AH=1.25, OCV_soc=[0.0, 1.0], OCV_volts=[10.5, 12.6],
        R=0.06, initial_soc=1.0, initial_soc_fixed=True, enable_soc_port=True),
    motor=electrical.IdealMotor(
        ev, name="motor", R=0.14, K=60 / (2 * math.pi * 920), L=2e-5, J=1e-5,
        initial_velocity=0.0, initial_velocity_fixed=True),
    propeller=rotational.Propeller(ev, name="propeller", D=0.254, CT=0.124, CQ=0.008),
    supply_resistance=0.02,
    propeller_inertia=2.5e-5,
)
system = AcausalCompiler(ev, ad)(name="drive")

b = jx.DiagramBuilder()
b.add(system)
duty = b.add(lib.Constant(0.6, name="duty"))
b.connect(duty.output_ports[0], unit.input_port(system, "duty"))
diagram = b.build()
res = jx.simulate(
    diagram, diagram.create_context(), (0.0, 1.0),
    options=jx.SimulatorOptions(math_backend="jax", ode_solver_method="bdf"),
    recorded_signals={s: unit.output_port(system, s) for s in ("thrust", "speed")},
)

k_f, k_m = propulsion.propeller_rotor_constants(0.124, 0.008, 0.254)
thrust, speed = res.outputs["thrust"][-1], res.outputs["speed"][-1]
assert abs(thrust - k_f * speed**2) < 1e-9 and 4.0 < thrust < 6.5   # N
```

Time to a cut-off voltage ends a run through `library.Stop`, and `jax.grad`
does not follow that end time (it gives 0): differentiate the voltage at the
end and apply `simulation.event_gradient.event_time_gradient`. Check a
gradient through a long closed loop against a finite difference, and keep
`rtol` at 1e-8 or looser for it.

### Analysis and optimization

- `linearize(...)` → a `LinearizedSystem`; analytical helpers (`bode_data`,
  `nyquist_data`, `step_response`, `frequency_response`, …) return plain dicts
  of arrays (no matplotlib inside Jaxonomy — you plot).
- Margins and step metrics are functions, not hand-rolled loops:
  `loop_margins(L)` → `LoopMargins` (gain / phase / delay margins, crossover
  frequencies, Ms, Mt, closed-loop bandwidth) for a SISO negative-feedback loop
  given as a `LinearizedSystem`, an LTI block, or `bode_data` / `nyquist_data`
  / `FrequencyResponse` data; `step_metrics(t, y)` → `StepMetrics` (rise and
  settling time, overshoot, peak, steady-state error) for any recorded step,
  linear or from a nonlinear `simulate` run. python-control conventions: gain
  margin as a factor (`.gain_margin_db` for dB), 10–90 % rise, 2 % band.
  Missing crossovers are `inf`; a trace that never settles gives
  `settled=False` and `settling_time=inf`, so a requirement assert fails
  rather than passing on a made-up number. A closed loop is opened at one
  of its own signals, at its trim, with no second diagram:
  `linearize(closed, trim_ctx, open_at=block.output_ports[0])` is the loop
  transfer `loop_margins` reads (`openings=[...]` holds other loops open);
  a `TransportDelay` in series comes back as `L.delay`, which `loop_margins`
  applies (or pass `delay=`). A subsystem of a model (a loaded one too) is
  analysed alone through `model.subsystem("plant")` (a dot path below the
  model): a top-level copy whose exported ports are its inputs and outputs,
  which `linearize`, `findop` and `simulate` take. A model with no input
  port (a loop whose reference is a source) trims and linearizes with no
  input: `B` and `D` have no columns.

  ```python
  import numpy as np
  import jaxonomy as jx

  L = jx.library.TransferFunction([4.0], [1.0, 3.0, 3.0, 1.0])  # loop C(s)G(s)
  m = jx.library.loop_margins(L)  # gain_margin 2.0, phase_margin 27.1 deg
  assert m.closed_loop_stable and m.gain_margin_db > 6.0 and m.sensitivity_peak < 3.5

  t = np.linspace(0.0, 30.0, 3001)  # or res.time, res.outputs["y"]
  y = 1.0 - np.exp(-t) * (np.cos(2 * t) + 0.5 * np.sin(2 * t))
  s = jx.library.step_metrics(t, y, final_value=1.0)  # overshoot 20.8 %
  assert s.settled and s.settling_time < 4.0
  ```
- A convergence check is one call, not a loop:
  `jx.simulation.tolerance_convergence(system, ctx, t_span, recorded_signals,
  options=opts)` runs the model at the options' tolerances and a decade either
  side (or `tolerances=[(rtol, atol), ...]`, loose to tight) on one fixed grid;
  `.changes[name]` is each signal's largest change per tightening as a
  fraction of its range, `.converged(0.01)` and `.worst` read it.
- Conservation checks ship in `jaxonomy.testing`: `assert_conserved(system,
  ctx, t_span, invariant, solver=...)` for an invariant of the state, and
  `energy_balance(t, supplied={...}, delivered={...}, stored={...})` for a
  balance from recorded power (integrated) and stored-energy traces (their
  change), `.assert_closes(rel_tol)` naming each term and the residual.
- `influence_graph(system, context)` → an `InfluenceGraph`: the model's
  dependency structure with autodiff Jacobians on every edge. Use it to answer
  "what actually drives this signal" quantitatively rather than structurally —
  `.slice(target, threshold)` (vs `.structural_slice(target)` for the boolean
  over-approximation), `.attribute(target, source)` (signed per-path chain
  rule), `.dominant_paths`, `.dead_edges`, `.bottlenecks`. Read the module
  docstring before reading a weight: weights are dimensionless elasticities by
  default, edges into a continuous state are scaled by `tau` (which makes a
  path's product its gain at ω = 1/`tau`), and anything non-differentiable is
  labelled `local_gradient=False` rather than silently zeroed.
  `analysis.influence_subgraph(graph, focus, budget_tokens=…)`
  serializes a bounded, citable neighbourhood when you need to reason about one
  part of a model too large to read whole.
- Because `simulate` is differentiable, parameter estimation, trajectory
  optimization, and controller tuning are just gradient-based optimizations
  over the simulation — use JAX autodiff / the provided tuning helpers.
- Fit parameters to a measurement with `jaxonomy.optimization.tune_parameters`:
  give it a `residual_fn` over signals recorded on a grid
  (`recorded_signals`, `record_interval`; the recording is differentiable,
  `jx.simulation.record_trajectory`) and the result carries the covariance at
  the optimum (Gauss–Newton), standard errors, confidence intervals, and the
  parameters the data does not determine (`unidentifiable_params`).
  `docs/examples/motor_identification_tune_parameters.ipynb` identifies a DC
  motor's torque constant, friction and inertia this way, each residual divided
  by its sensor's noise, and judges the fit on a run held out of it.

  ```python
  import numpy as np
  import jaxonomy as jx
  from jaxonomy import library as lib
  from jaxonomy.optimization import tune_parameters

  p = {"K": jx.Parameter(1.0), "a": jx.Parameter(1.0)}  # x' = a (K - x)
  b = jx.DiagramBuilder()
  one = b.add(lib.Constant(1.0)); k = b.add(lib.Gain(p["K"]))
  err = b.add(lib.Adder(2, operators="+-")); rate = b.add(lib.Gain(p["a"]))
  x = b.add(lib.Integrator(0.0, name="x"))
  b.connect(one.output_ports[0], k.input_ports[0]); b.connect(k.output_ports[0], err.input_ports[0])
  b.connect(x.output_ports[0], err.input_ports[1]); b.connect(err.output_ports[0], rate.input_ports[0])
  b.connect(rate.output_ports[0], x.input_ports[0])
  plant = b.build(parameters=p)

  t = np.arange(0.0, 4.0 + 1e-9, 0.05)  # the measurement: K = 2, a = 1.5, noise 0.05
  y = 2.0 * (1 - np.exp(-1.5 * t)) + 0.05 * np.random.default_rng(0).standard_normal(t.size)
  fit = tune_parameters(
      plant, plant.create_context(), (0.0, 4.0), {"K": 1.0, "a": 1.0},
      set_params=lambda ctx, v: ctx.with_parameters(v),
      residual_fn=lambda traj: traj.outputs["x"] - y,
      recorded_signals={"x": x.output_ports[0]}, record_interval=0.05,
      bounds={"K": (0.1, 10.0), "a": (0.1, 10.0)}, verbose=False,
  )
  lo, hi = fit.confidence_intervals["K"]  # 95 % (confidence_level=): holds the true K in 95 % of noise draws
  assert lo < float(fit.params["K"]) < hi and fit.unidentifiable_params == []
  ```
- Identify a model from data with `jaxonomy.library.dmdc`, `edmd` or SINDy:
  `jaxonomy.library.sindy.train` fits arrays and `sindy.train_from_csv` a CSV
  (it reads the file as data and runs nothing from it), and the `Sindy` block
  runs a fit in a diagram: `Sindy(coefficients=..., feature_names=...,
  base_feature_names=...)` with the fit's last three values, which a model
  document holds and `load_model_strict` loads. `refine_output_error` and
  `jaxonomy.optimization.validation_report` refine and score a discrete fit
  on held-out data. `jaxonomy/cli/run_fit_sindy.py` is a job entry point that
  unpickles its arguments: give it only files you wrote yourself.

For exact signatures, see the docs at py.jaxonomy.com and the `examples/`
notebooks — prefer those over guessing an API.

## Key gotchas

- **Backend-neutrality: `npa` vs `jnp` vs `np`.** Inside models, numeric code
  goes through the `npa` abstraction, not `jnp` directly — it's a load-bearing
  invariant. If you write library-style code, follow the pattern in
  `AGENTS/PATTERNS.md`; as a *user* composing existing blocks you rarely touch
  it, but don't assume raw `jnp` everywhere.
- **State is NamedTuple-shaped, not mutable objects.** Read state out of the
  results / context; don't try to assign into it.
- **Differentiability is the default and the point.** If a construct would
  break gradients (Python-side branching on traced values, in-place mutation),
  reach for the block/pattern that preserves them.
- **Random blocks are not reproducible unless seeded.** A `RandomNumber`,
  `WhiteNoise` or stochastic source built without `seed=` draws one from
  `numpy.random`, so two runs differ. Pass `seed=N` to `simulate` to fix every
  such block from one integer (`simulate(..., seed=7)`: same `N`, same
  bits), or `require_seed=True` to refuse a run that is not fixed. A block
  given its own `seed=` keeps it, unless it was built with
  `fold_in_batch_index=True`. `simulate_batch(..., seed=N)` runs member `i`
  with `member_seed(N, i)`, so `simulate(diagram.with_parameters(row), ...,
  seed=res.seeds[i])` replays row `i`; `res.parameters` holds each row's
  swept values, and `estimate_batch_cost(...)` prices a batch before it runs.

## Common pitfalls & idioms

Hard-won usage tips (harvested from prior consumer sessions):

- **A diagram copy per sweep value is slow on large models.**
  `diagram.with_parameters({"block.p": v})` in a Python loop reuses the compiled
  kernel, but copies the diagram and creates a context for every value (44 ms at
  159 blocks, against 3 ms through the context). For a long sweep change the
  value through the context, or use `simulate_batch` / `jax.vmap` from the start.
  `scipy.optimize.minimize_scalar` pays the same cost per evaluation.
- **Update sub-system parameters by dot-path on the *outer* diagram:**
  `outer.with_parameters({"inner.gain.gain": jnp.array(5.0)})` — don't reach into
  `outer["inner"]` (you'll get a stale outer diagram). The dot-path form also
  composes under `vmap`, and `simulate_batch` / `FastRestartSimulator.run` take
  the same path; an unknown name raises a `KeyError` listing the closest ones.
- **`declare_periodic_update` needs an explicit `offset=0.0`.** Omitting it
  constructs fine but crashes at the first step deep in the scheduler.
- **Traced-mode guards:** gate host-side checks with
  `isinstance(x, jax.core.Tracer)`, *not* `jax.core.is_concrete` — the latter is
  `True` under `jax.grad`'s tracer and silently breaks gradients.
- **`LookupTable1d.interp_1d` takes `method=`**, not `mode=` (the rest of the
  library uses `mode=` on `Quantizer`/`Saturate`, so the typo is natural).
- **Symmetric saturation shorthand:** `Saturate(limit=L)` instead of
  `upper_limit=+L, lower_limit=-L`.
- **`simulate` specifics:** `context` is a required positional arg (no
  context-less shortcut), the time span is one `(start, stop)` tuple rather than
  two scalars, and `options` must be a `SimulatorOptions`, not a dict. Results
  come back empty — `res.time is None` — unless you pass
  `recorded_signals={name: port}`; with it, read `res.time` and
  `res.outputs[name]`.
- **Long / stiff / multi-rate runs:** bump `SimulatorOptions(buffer_length=...)`
  (the recorder silently truncates to the *tail* when its ring buffer fills) and
  use `ode_solver_method="bdf"` for stiff fast+slow coupling (the explicit
  default collapses its step size; `results.early_stop.collapse` names the
  window, state and cause, and `step_size_profile(system, context, t_span)`
  returns every step to plot). A zero-hysteresis `Relay` in a feedback loop
  chatters: by default `simulate` holds it on its switching surface once it
  is found chattering (a `SlidingModeWarning` says so, `results.sliding`
  lists it); `SimulatorOptions(sliding_mode=False)` keeps the switching.
- **A batch on every CPU core:** `jax.config.update("jax_num_cpu_devices", k)`
  as the program's first JAX call, then `simulate_batch(..., use_vmap=True,
  devices=k)`; `estimate_batch_cost(..., devices=k)` prices it first.
- **Stateful feedback controller as a LeafSystem:** declare integrator state
  with `declare_continuous_state(..., ode=cb, requires_inputs=True)` and the
  command with `declare_output_port(..., requires_inputs=True,
  prerequisites_of_calc=[DependencyTicket.xc])`. Wiring controller↔plant is *not*
  an algebraic loop if the plant exposes state via
  `declare_continuous_state_output` (a state output, not feedthrough).

## When to escalate to the human

- A model that won't `jit` or `vmap` cleanly and the cause isn't an obvious
  Python-control-flow-over-traced-values mistake.
- Numerical divergence or stiffness that looks like a solver/tolerance choice
  rather than a modeling bug.
- Any request that implies robotics-specific structure — redirect to Jaxterity
  rather than bolting kinematics into a Jaxonomy model.

## Where to find more

- `AGENTS/CONTEXT.md` — architecture, design philosophy, what it is and is NOT.
- `AGENTS/PATTERNS.md` — coding conventions (`npa`, `LeafSystem`, state).
- `CLAIMS.md` / `KNOWN_GAPS.md` — what Jaxonomy actually does vs. what it does
  not (read both before relying on a surface).
- `README.md` + `examples/` — quick start and end-to-end notebooks.
- Docs: py.jaxonomy.com.
