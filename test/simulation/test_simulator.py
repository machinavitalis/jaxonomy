# SPDX-License-Identifier: MIT

import pytest
import numpy as np
import jax.numpy as jnp
import matplotlib.pyplot as plt
import jaxonomy
from jaxonomy.library import (
    Integrator,
    Sine,
    Gain,
    DiscreteClock,
    UnitDelay,
)
from jaxonomy.backend import numpy_api as npa
from jaxonomy.logging import logger
from jaxonomy.simulation import SimulatorOptions, ResultsOptions, ResultsMode
from jaxonomy.testing.markers import skip_if_not_jax

pytestmark = pytest.mark.minimal


class TestContinuousTime:
    @pytest.mark.parametrize("enable_tracing", [True, False])
    def test_leaf_system(self, enable_tracing, dtype=npa.float64):
        if enable_tracing:
            skip_if_not_jax()

        a = 1.5

        class ScalarLinear(jaxonomy.LeafSystem):
            def __init__(self):
                super().__init__(name="ScalarLinear")
                self.declare_continuous_state(shape=(), ode=self.ode, dtype=dtype)

            def ode(self, time, state):
                xc = state.continuous_state
                return -a * xc

        model = ScalarLinear()
        x0 = dtype(2.0)
        t0 = dtype(0.0)
        ctx = model.create_context(time=t0)
        ctx = ctx.with_continuous_state(x0)

        tf = 1.5

        options = jaxonomy.SimulatorOptions(
            rtol=1e-6,
            atol=1e-8,
            enable_tracing=enable_tracing,
        )
        results = jaxonomy.simulate(model, ctx, (0.0, tf), options=options)
        ctx = results.context

        assert ctx.time == tf

        x = ctx.continuous_state
        assert npa.allclose(x, x0 * npa.exp(-a * tf), rtol=1e-4, atol=1e-6)

    def test_flat_diagram(self, dtype=jnp.float64):
        # Continuous-time integration with double integrator model
        # from primitives

        builder = jaxonomy.DiagramBuilder()
        Sin_0 = builder.add(Sine(name="Sin_0"))

        v0 = dtype(-1.0)
        x0 = dtype(0.0)

        Integrator_0 = builder.add(Integrator(v0, name="Integrator_0"))  # v
        Integrator_1 = builder.add(Integrator(x0, name="Integrator_1"))  # x

        builder.connect(Sin_0.output_ports[0], Integrator_0.input_ports[0])
        builder.connect(Integrator_0.output_ports[0], Integrator_1.input_ports[0])

        diagram = builder.build()
        ctx = diagram.create_context()

        tf = 10.0
        options = jaxonomy.SimulatorOptions(rtol=1e-6, atol=1e-8)
        results = jaxonomy.simulate(diagram, ctx, (0.0, tf), options=options)
        ctx = results.context
        logger.debug(ctx.state)

        assert ctx.time == tf
        x = ctx[Integrator_1.system_id].continuous_state
        v = ctx[Integrator_0.system_id].continuous_state

        assert jnp.allclose(x, -jnp.sin(tf), rtol=1e-4, atol=1e-6)
        assert jnp.allclose(v, -jnp.cos(tf), rtol=1e-4, atol=1e-6)

    def test_flat_diagram_full_output(self, dtype=jnp.float64):
        builder = jaxonomy.DiagramBuilder()
        Sin_0 = builder.add(Sine(name="Sin_0"))

        v0 = dtype(-1.0)
        x0 = dtype(0.0)

        Integrator_0 = builder.add(Integrator(v0, name="Integrator_0"))  # v
        Integrator_1 = builder.add(Integrator(x0, name="Integrator_1"))  # x

        builder.connect(Sin_0.output_ports[0], Integrator_0.input_ports[0])
        builder.connect(Integrator_0.output_ports[0], Integrator_1.input_ports[0])

        diagram = builder.build()
        ctx = diagram.create_context()

        tf = 10.0
        recorded_signals = {
            "Integrator_0": Integrator_0.output_ports[0],
            "Integrator_1": Integrator_1.output_ports[0],
        }
        options = jaxonomy.SimulatorOptions(rtol=1e-6, atol=1e-8)
        results = jaxonomy.simulate(
            diagram, ctx, (0.0, tf), recorded_signals=recorded_signals, options=options
        )

        ctx = results.context
        assert ctx.time == tf
        x = ctx[Integrator_1.system_id].continuous_state
        v = ctx[Integrator_0.system_id].continuous_state

        assert jnp.allclose(x, -jnp.sin(tf), rtol=1e-4, atol=1e-6)
        assert jnp.allclose(v, -jnp.cos(tf), rtol=1e-4, atol=1e-6)

        ts = results.time
        xs = results.outputs["Integrator_1"]
        vs = results.outputs["Integrator_0"]
        assert jnp.allclose(xs, -jnp.sin(ts), rtol=1e-4, atol=1e-6)
        assert jnp.allclose(vs, -jnp.cos(ts), rtol=1e-4, atol=1e-6)

    def test_nested_diagram(self, dtype=jnp.float64):
        builder = jaxonomy.DiagramBuilder()

        v0 = dtype(-1.0)
        x0 = dtype(0.0)

        Integrator_0 = builder.add(Integrator(v0, name="Integrator_0"))  # v
        Integrator_1 = builder.add(Integrator(x0, name="Integrator_1"))  # x

        builder.connect(Integrator_0.output_ports[0], Integrator_1.input_ports[0])
        builder.export_input(Integrator_0.input_ports[0], "plant:input")

        plant = builder.build(name="plant")

        builder = jaxonomy.DiagramBuilder()

        Sin_0 = builder.add(Sine(name="Sin_0"))
        builder.add(plant)
        builder.connect(Sin_0.output_ports[0], plant.input_ports[0])

        diagram = builder.build()
        ctx = diagram.create_context()

        tf = 10.0
        options = jaxonomy.SimulatorOptions(rtol=1e-6, atol=1e-8)
        results = jaxonomy.simulate(diagram, ctx, (0.0, tf), options=options)
        ctx = results.context
        logger.debug(ctx.state)

        assert ctx.time == tf
        x = ctx[Integrator_1.system_id].continuous_state
        v = ctx[Integrator_0.system_id].continuous_state

        assert jnp.allclose(x, -jnp.sin(tf), rtol=1e-4, atol=1e-6)
        assert jnp.allclose(v, -jnp.cos(tf), rtol=1e-4, atol=1e-6)


class SimpleDiscreteTimeSystem(jaxonomy.LeafSystem):
    def __init__(self, x0=0.0, period=1.0):
        super().__init__(name="plant")

        self.declare_discrete_state(default_value=x0)

        self.declare_output_port(
            self.output,
            period=period,
            offset=0.0,
            name="y",
        )
        self.declare_periodic_update(
            self.update,
            period=period,
            offset=0.0,
        )

    # x[n+1] = x^3[n]
    def update(self, time, state, *inputs):
        x = state.discrete_state
        return x**3

    # y[n] = x[n]
    def output(self, time, state, *inputs):
        return state.discrete_state


class TestDiscreteTime:
    # See also models/test_discrete_time.py

    def test_advance(self):
        # Instantiate the System
        model = SimpleDiscreteTimeSystem()

        # Create a context for this system
        context = model.create_context()
        xd0 = 0.9
        context = context.with_discrete_state(xd0)

        # Create a simulator
        options = jaxonomy.SimulatorOptions(max_major_steps=100)
        simulator = jaxonomy.Simulator(model, options=options)
        sim_state = simulator.initialize(context)
        context = sim_state.context

        assert context.time == 0.0

        # Advance the simulator
        sim_state = simulator.advance_to(1.5, context)
        context = sim_state.context

        xd = context.discrete_state
        assert xd == (xd0**3) ** 3

    def test_restart(self):
        # Instantiate the System
        model = SimpleDiscreteTimeSystem()

        # Create a context for this system
        context = model.create_context()
        xd0 = 0.9
        context = context.with_discrete_state(xd0)

        # Create a simulator
        options = jaxonomy.SimulatorOptions(max_major_steps=100)
        simulator = jaxonomy.Simulator(model, options=options)
        sim_state = simulator.initialize(context)
        context = sim_state.context

        assert context.time == 0.0

        # Advance the simulator to just before the second update
        sim_state = simulator.advance_to(1.0, context)
        context = sim_state.context
        xd1 = context.discrete_state
        assert xd1 == xd0**3

        # Advance the simulator to just after the second update
        sim_state = simulator.advance_to(1.001, context)
        context = sim_state.context
        xd2 = context.discrete_state
        assert xd2 == xd1**3

    def test_long_simulation(self):
        # Make sure that if we run a simulation for ~10 years, we don't get overflow
        # in the integer time representation.
        tf = 3.156e8  # 10 years
        dt = 0.01 * tf
        system = DiscreteClock(dt)
        context = system.create_context()

        # T-B6-followup-int-time-scale-auto: the default int_time_scale="auto"
        # now sizes the integer-time scale to the horizon, so the 10-year sim
        # runs without the user having to bump the scale by hand.
        results = jaxonomy.simulate(
            system,
            context,
            (0.0, tf),
        )
        assert jnp.allclose(results.context.time, tf)

        # An explicitly-pinned scale that is too fine for the horizon still
        # raises the representability error (so the diagnostic is preserved
        # for users who pin a scale by hand).
        with pytest.raises(RuntimeError):
            jaxonomy.simulate(
                system,
                context,
                (0.0, tf),
                options=jaxonomy.SimulatorOptions(int_time_scale=1e-12),
            )

        # And an explicit nanosecond scale also works.
        ns_scale = 1e-9
        options = jaxonomy.SimulatorOptions(int_time_scale=ns_scale)
        results = jaxonomy.simulate(
            system,
            context,
            (0.0, tf),
            options=options,
        )
        assert jnp.allclose(results.context.time, tf)


class DampedLinear(jaxonomy.LeafSystem):
    def __init__(self, a=1.0, name="plant"):
        super().__init__(name=name)

        self.a = a

        self.declare_input_port(name=f"{name}:tau")  # One input named "tau".

        self.declare_continuous_state((), ode=self.ode)  # Two state variables.

        # One output named "x"
        self.declare_continuous_state_output(name=f"{name}:y")

    def ode(self, time, state, u):
        logger.debug(state)
        x = state.continuous_state
        return -self.a * x + u


class Actuator(jaxonomy.LeafSystem):
    def __init__(self, name="actuator"):
        super().__init__(name=name)

        self.declare_discrete_state(default_value=0.0)

        self.declare_output_port(
            self.output,
            period=10.0,
            offset=10.0,
            name=f"{name}:y",
        )
        self.declare_periodic_update(
            self.update,
            period=10.0,
            offset=10.0,
        )

    # x[n+1] = x[n] + 1.0
    def update(self, time, state, *inputs):
        x = state.discrete_state
        return x + 1.0

    # y[n] = x[n]
    def output(self, time, state, *inputs):
        return state.discrete_state


class TestHybridTime:
    def _make_diagram(self, dt=0.1):
        builder = jaxonomy.DiagramBuilder()

        plant = builder.add(DampedLinear())

        actuator = builder.add(Actuator())

        builder.connect(actuator.output_ports[0], plant.input_ports[0])
        return builder.build()

    @pytest.mark.parametrize("enable_tracing", [True, False])
    def test_heavy_damping(self, enable_tracing):
        # Stop just short of the final update so that the final state should
        # match the final input.
        tf = 99.9
        dt = 2.0
        diagram = self._make_diagram(dt=dt)
        logger.info("*** Built diagram ***")

        plant = diagram["plant"]
        actuator = diagram["actuator"]

        # Create a context for this system
        context = diagram.create_context()
        plant_context = context[plant.system_id].with_continuous_state(1.0)
        context = context.with_subcontext(plant.system_id, plant_context)
        act_context = context[actuator.system_id].with_discrete_state(0.0)
        context = context.with_subcontext(actuator.system_id, act_context)
        logger.info("*** Created context ***")

        options = SimulatorOptions(
            enable_tracing=enable_tracing,
            atol=1e-8,
            rtol=1e-6,
        )
        recorded_signals = {
            "plant": diagram["plant"].output_ports[0],
            "actuator": diagram["actuator"].output_ports[0],
        }
        results = jaxonomy.simulate(
            diagram,
            context,
            (0.0, tf),
            options=options,
            recorded_signals=recorded_signals,
        )
        context = results.context

        # Check that the final state in the solution approaches the input
        xf = context[plant.system_id].continuous_state
        (uf,) = context[actuator.system_id].cache
        assert jnp.allclose(xf, uf)

        # Check that the final entry in the "solution" matches final state
        assert jnp.allclose(results.outputs["plant"][-1], xf)
        assert jnp.allclose(results.outputs["actuator"][-1], uf)


def test_ffwd(show_plot=False):
    """
    test simple feed forward model (no states, no discrete blocks)
    to verify that some results data is proiduced as expected.
    """
    builder = jaxonomy.DiagramBuilder()
    sw = builder.add(Sine(name="sw"))
    gain = builder.add(Gain(name="gain", gain=2.0))
    # int_ = builder.add(Integrator(0.0, name="Integrator_0"))

    builder.connect(sw.output_ports[0], gain.input_ports[0])
    # builder.connect(gain.output_ports[0], int_.input_ports[0])

    tf = 10.0
    dt = 0.1
    diagram = builder.build()
    logger.info("*** Built diagram ***")

    # Create a context for this system
    context = diagram.create_context()
    logger.info("*** Created context ***")

    options = SimulatorOptions(
        max_major_step_length=dt,
    )
    recorded_signals = {"sw": sw.output_ports[0], "gain": gain.output_ports[0]}
    results = jaxonomy.simulate(
        diagram,
        context,
        (0.0, tf),
        options=options,
        recorded_signals=recorded_signals,
    )

    if show_plot:
        time = results.time
        fig02, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 12))

        ax1.plot(time, results.outputs["sw"], label="sw", marker="x")
        ax1.grid(True)
        ax1.legend()

        ax2.plot(time, results.outputs["gain"], label="gain", marker="x")
        ax2.grid(True)
        ax2.legend()

        plt.show()

    # Check that the results match the expectation
    assert len(results.outputs["sw"]) == 101
    assert jnp.allclose(results.outputs["sw"], jnp.sin(results.time))
    assert jnp.allclose(results.outputs["gain"], jnp.sin(results.time) * 2)


def test_discrete_clock_unitdelay_solution(show_plot=False):
    """
    test simple discrete system for verifying the returned solution.
    """
    dt = 1.0
    builder = jaxonomy.DiagramBuilder()
    dclk = builder.add(DiscreteClock(dt=dt))
    ud = builder.add(UnitDelay(dt=dt, initial_state=0.0))

    builder.connect(dclk.output_ports[0], ud.input_ports[0])

    tf = 10.0

    diagram = builder.build()
    context = diagram.create_context()

    # there are no events, so we should be able to predict the required major
    # steps accurately. tf/dt=10/1=10, then add one for the last sample, so 11.
    options = SimulatorOptions(
        max_major_steps=11,
        save_time_series=True,
    )
    recorded_signals = {
        "dclk": dclk.output_ports[0],
        "ud": ud.output_ports[0],
    }
    results = jaxonomy.simulate(
        diagram,
        context,
        (0.0, tf),
        options=options,
        recorded_signals=recorded_signals,
    )

    # analytical solution
    time = results.time
    print(f"time.shape={time.shape} before")
    print(f"time=\n{time}")

    # if the results samples are missing the last time sample,
    # create a new time vector which includes it, so that the
    # expected solutions here are computed including last time
    # sample.
    if time[-1] < tf:
        last_time_sample = np.array([tf])
        time_sol = np.concatenate((time, last_time_sample))
        print(f"time_sol.shape={time_sol.shape} after")
    else:
        time_sol = time

    # compute the discrete expected solution
    time_sol = np.arange(11.0)
    dclk_sol = time_sol
    ud_sol = np.roll(dclk_sol, 1)
    ud_sol[0] = 0.0

    print(f"time_sol=\n{time_sol}")
    print(f"dclk_sol=\n{dclk_sol}")
    print(f"ud_sol=\n{ud_sol}")

    if show_plot:
        fig02, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 12))

        ax1.plot(time, results.outputs["dclk"], label="dclk", marker="x")
        ax1.plot(time_sol, dclk_sol, label="dclk_sol", marker="o")
        ax1.grid(True)
        ax1.set_ylim(bottom=-1, top=11)
        ax1.legend()

        ax2.plot(time, results.outputs["ud"], label="ud", marker="x")
        ax2.plot(time_sol, ud_sol, label="ud_sol", marker="o")
        ax2.grid(True)
        ax2.set_ylim(bottom=-1, top=11)
        ax2.legend()

        plt.show()

    # Check that the results match the expectation
    assert jnp.allclose(time, time_sol)
    assert jnp.allclose(results.outputs["dclk"], dclk_sol)
    assert jnp.allclose(results.outputs["ud"], ud_sol)


def test_hybrid_oscillator_discrete_clock_solution(show_plot=False):
    """
    test simple hybrid system with analytical solution.
    """
    dt = 1.0
    builder = jaxonomy.DiagramBuilder()
    int0 = builder.add(Integrator(name="int0", initial_state=0.0))
    int1 = builder.add(Integrator(name="int1", initial_state=1.0))
    gain = builder.add(Gain(name="gain", gain=-4.0))
    dclk = builder.add(DiscreteClock(dt=dt))
    ud = builder.add(UnitDelay(dt=dt, initial_state=0.0))

    builder.connect(gain.output_ports[0], int0.input_ports[0])
    builder.connect(int0.output_ports[0], int1.input_ports[0])
    builder.connect(int1.output_ports[0], gain.input_ports[0])
    builder.connect(dclk.output_ports[0], ud.input_ports[0])

    tf = 10.0

    diagram = builder.build()
    context = diagram.create_context()

    # there are no events, so we should be able to predict the required major
    # steps accurately. tf/dt=10/1=10, then add one for the last sample, so 11.
    options = SimulatorOptions(
        max_major_steps=11,
        save_time_series=True,
        atol=1e-8,
        rtol=1e-6,
        # buffer_length defaults to max_major_steps (11), but the continuous
        # oscillator records many minor steps per major step, overflowing it and
        # truncating results.time — size it to hold the whole trajectory.
        buffer_length=20000,
    )
    recorded_signals = {
        "int0": int0.output_ports[0],
        "int1": int1.output_ports[0],
        "dclk": dclk.output_ports[0],
        "ud": ud.output_ports[0],
    }
    results = jaxonomy.simulate(
        diagram,
        context,
        (0.0, tf),
        options=options,
        recorded_signals=recorded_signals,
    )

    # analytical solution
    time = results.time
    print(f"time.shape={time.shape} before")

    # if the results samples are missing the last time sample,
    # create a new time vector which includes it, so that the
    # expected solutions here are computed including last time
    # sample.
    if time[-1] < tf:
        last_time_sample = np.array([tf])
        time_sol = np.concatenate((time, last_time_sample))
        print(f"time_sol.shape={time_sol.shape} after")
    else:
        time_sol = time

    # compute extected continuous solution using sim time samples
    # so we have arrays same length and can comute error.
    int0_sol = np.sin(time * 2.0) * -2.0
    int1_sol = np.cos(time * 2.0)

    # compute the discrete expected solution using the time samples
    # thta we expected in the solution.
    dclk_sol = np.floor(time_sol)
    ud_sol = np.zeros(time_sol.shape)
    # "delay" the dclk_sol samples by a unit time 'dt'
    for idx, t in enumerate(dclk_sol):
        _idx = np.argmin(np.abs(dclk_sol - t + dt))
        ud_sol[idx] = dclk_sol[_idx]

    print(f"time_sol=\n{time_sol}")
    print(f"dclk_sol=\n{dclk_sol}")
    print(f"ud_sol=\n{ud_sol}")

    if show_plot:
        fig02, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 12))

        ax1.plot(time, results.outputs["dclk"], label="dclk")
        ax1.plot(time_sol, dclk_sol, label="dclk_sol")
        ax1.grid(True)
        ax1.set_ylim(bottom=-1, top=11)
        ax1.legend()

        ax2.plot(time, results.outputs["ud"], label="ud")
        ax2.plot(time_sol, ud_sol, label="ud_sol")
        ax2.grid(True)
        ax2.set_ylim(bottom=-1, top=11)
        ax2.legend()

        # fig02, (ax3, ax4, ax5) = plt.subplots(3, 1, figsize=(9, 12))

        # ax3.plot(time, int0_sol - results.outputs["int0"], label="err")
        # ax3.grid(True)
        # ax3.legend()

        # ax4.plot(time, int1_sol - results.outputs["int1"], label="err")
        # ax4.grid(True)
        # ax4.legend()

        # ax5.plot(time, results.outputs["int0"], label="int0")
        # ax5.plot(time, int0_sol, label="int0_sol")
        # ax5.grid(True)
        # ax5.legend()

        plt.show()

    # Check that the results match the expectation
    assert jnp.allclose(results.outputs["int0"], int0_sol, atol=1e-4)
    assert jnp.allclose(results.outputs["int1"], int1_sol, atol=1e-4)
    assert jnp.allclose(results.outputs["dclk"], dclk_sol)
    assert jnp.allclose(results.outputs["ud"], ud_sol)


def test_notimplemented_output_mode():
    sys = Sine()
    context = sys.create_context()
    results_options = ResultsOptions(mode=ResultsMode.discrete_steps_only)

    with pytest.raises(NotImplementedError) as e:
        jaxonomy.simulate(
            sys,
            context,
            (0.0, 0.1),
            results_options=results_options,
        )

    print(e)

    assert (
        "Simulation output mode discrete_steps_only is not supported. "
        "Supported modes are 'auto' and 'fixed_interval'." in str(e)
    )


def test_dirty_static_params_should_raise():
    """
    Test simulate raises an error if a static parameter is dirty.
    """

    @jaxonomy.ports(inputs=0, outputs=1)
    @jaxonomy.parameters(static=["s"])
    class MySystem(jaxonomy.LeafSystem):
        def __init__(self, s, *args, **kwargs):
            super().__init__(*args, **kwargs)

        def initialize(self, s, **kwargs):
            self.s = s
            self.configure_output_port(
                0,
                lambda t, s: self.s,
                requires_inputs=True,
            )

    p = jaxonomy.Parameter(1.0)
    builder = jaxonomy.DiagramBuilder()
    builder.add(MySystem(p))
    diagram = builder.build(name="MyModel")

    context = diagram.create_context()
    p.set(2.0)

    with pytest.raises(ValueError) as e:
        jaxonomy.simulate(
            diagram,
            context,
            (0.0, 1.0),
        )

    assert (
        "Some static parameters have been updated. Please create a new context."
        in str(e)
    )


def test_change_static_parameter():
    @jaxonomy.ports(inputs=0, outputs=1)
    @jaxonomy.parameters(static=["s"])
    class MySystem(jaxonomy.LeafSystem):
        def __init__(self, s, *args, **kwargs):
            super().__init__(*args, **kwargs)

        def initialize(self, s, **kwargs):
            self.s = s
            self.configure_output_port(
                0,
                lambda t, s: self.s,
                requires_inputs=True,
            )

    p = jaxonomy.Parameter(1.0)

    builder = jaxonomy.DiagramBuilder()
    my_system = builder.add(MySystem(p, name="MySystem"))
    diagram = builder.build(name="MyModel", parameters={"p": p})

    context1 = diagram.create_context()
    results1 = jaxonomy.simulate(
        diagram,
        context1,
        (0.0, 1.0),
        recorded_signals={"x": my_system.output_ports[0]},
    )

    np.testing.assert_allclose(results1.outputs["x"], 1.0)

    p.set(3.0)
    context2 = diagram.create_context()

    results2 = jaxonomy.simulate(
        diagram,
        context2,
        (0.0, 1.0),
        recorded_signals={"x": my_system.output_ports[0]},
    )

    np.testing.assert_allclose(results2.outputs["x"], 3.0)


if __name__ == "__main__":
    # test_ffwd()
    # TestHybridTime().test_heavy_damping()
    # test_ffwd(show_plot=True)
    # test_discrete_clock_unitdelay_solution(show_plot=True)
    # test_hybrid_oscillator_discrete_clock_solution(show_plot=True)
    test_notimplemented_output_mode()
    pass
