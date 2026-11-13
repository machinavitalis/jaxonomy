# SPDX-License-Identifier: MIT

"""Test blocks that apply logical and bit operations to the signal.

Contains tests for:
- Logical Operator
- Logical Reducer
"""

import pytest
import numpy as np
import jaxonomy
from jaxonomy import library
from jaxonomy.framework.error import BlockParameterError

pytestmark = pytest.mark.minimal


class TestLogicalOperator:
    def test_scalar(self):
        builder = jaxonomy.DiagramBuilder()

        true_ = builder.add(library.Constant(name="true", value=True))
        false_ = builder.add(library.Constant(name="false", value=False))
        or_ = builder.add(library.LogicalOperator(function="or", name="or"))
        and_ = builder.add(library.LogicalOperator(function="and", name="and"))
        not_ = builder.add(library.LogicalOperator(function="not", name="not"))
        xor_ = builder.add(library.LogicalOperator(function="xor", name="xor"))
        nor_ = builder.add(library.LogicalOperator(function="nor", name="nor"))
        nand_ = builder.add(library.LogicalOperator(function="nand", name="nand"))

        builder.connect(true_.output_ports[0], or_.input_ports[0])
        builder.connect(false_.output_ports[0], or_.input_ports[1])

        builder.connect(true_.output_ports[0], and_.input_ports[0])
        builder.connect(false_.output_ports[0], and_.input_ports[1])

        builder.connect(true_.output_ports[0], not_.input_ports[0])

        builder.connect(true_.output_ports[0], xor_.input_ports[0])
        builder.connect(false_.output_ports[0], xor_.input_ports[1])

        builder.connect(true_.output_ports[0], nor_.input_ports[0])
        builder.connect(false_.output_ports[0], nor_.input_ports[1])

        builder.connect(true_.output_ports[0], nand_.input_ports[0])
        builder.connect(false_.output_ports[0], nand_.input_ports[1])

        diagram = builder.build()
        context = diagram.create_context()
        recorded_signals = {
            "or_": or_.output_ports[0],
            "and_": and_.output_ports[0],
            "not_": not_.output_ports[0],
            "xor_": xor_.output_ports[0],
            "nor_": nor_.output_ports[0],
            "nand_": nand_.output_ports[0],
        }
        results = jaxonomy.simulate(
            diagram, context, (0.0, 0.1), recorded_signals=recorded_signals
        )

        assert results.outputs["or_"][0]
        assert not results.outputs["and_"][0]
        assert not results.outputs["not_"][0]
        assert results.outputs["xor_"][0]
        assert not results.outputs["nor_"][0]
        assert results.outputs["nand_"][0]

    # @pytest.mark.xfail(reason="haven't resolved WC-227")
    def test_array(self):
        builder = jaxonomy.DiagramBuilder()

        arr_true = np.array([True, True, True])
        arr_false = np.array([False, False, False])
        trues = builder.add(library.Constant(name="true", value=arr_true))
        falses = builder.add(library.Constant(name="false", value=arr_false))

        or_ = builder.add(library.LogicalOperator(function="or", name="or"))
        and_ = builder.add(library.LogicalOperator(function="and", name="and"))
        not_ = builder.add(library.LogicalOperator(function="not", name="not"))
        xor_ = builder.add(library.LogicalOperator(function="xor", name="xor"))
        nor_ = builder.add(library.LogicalOperator(function="nor", name="nor"))
        nand_ = builder.add(library.LogicalOperator(function="nand", name="nand"))

        builder.connect(trues.output_ports[0], or_.input_ports[0])
        builder.connect(falses.output_ports[0], or_.input_ports[1])

        builder.connect(trues.output_ports[0], and_.input_ports[0])
        builder.connect(falses.output_ports[0], and_.input_ports[1])

        builder.connect(trues.output_ports[0], not_.input_ports[0])

        builder.connect(trues.output_ports[0], xor_.input_ports[0])
        builder.connect(falses.output_ports[0], xor_.input_ports[1])

        builder.connect(trues.output_ports[0], nor_.input_ports[0])
        builder.connect(falses.output_ports[0], nor_.input_ports[1])

        builder.connect(trues.output_ports[0], nand_.input_ports[0])
        builder.connect(falses.output_ports[0], nand_.input_ports[1])

        diagram = builder.build()
        context = diagram.create_context()
        recorded_signals = {
            "or_": or_.output_ports[0],
            "and_": and_.output_ports[0],
            "not_": not_.output_ports[0],
            "xor_": xor_.output_ports[0],
            "nor_": nor_.output_ports[0],
            "nand_": nand_.output_ports[0],
        }
        results = jaxonomy.simulate(
            diagram, context, (0.0, 0.1), recorded_signals=recorded_signals
        )

        or_sol = np.logical_or(arr_true, arr_false)
        and_sol = np.logical_and(arr_true, arr_false)
        not_sol = np.logical_not(arr_true)
        xor_sol = np.logical_xor(arr_true, arr_false)
        nor_sol = np.logical_not(np.logical_or(arr_true, arr_false))
        nand_sol = np.logical_not(np.logical_and(arr_true, arr_false))

        print(results.time)
        print(results.outputs["or_"][0])
        print(or_sol)

        assert np.all(results.outputs["or_"][0] == or_sol)
        assert np.all(results.outputs["and_"][0] == and_sol)
        assert np.all(results.outputs["not_"][0] == not_sol)
        assert np.all(results.outputs["xor_"][0] == xor_sol)
        assert np.all(results.outputs["nor_"][0] == nor_sol)
        assert np.all(results.outputs["nand_"][0] == nand_sol)

    def test_invalid_input(self):
        builder = jaxonomy.DiagramBuilder()
        with pytest.raises(BlockParameterError) as e:
            builder.add(
                library.LogicalOperator(function="some", name="LogicalOperator")
            )
            diagram = builder.build()
            diagram.create_context()
        print(e)
        # Success! The test failed as expected.
        assert (
            "LogicalOperator block LogicalOperator has invalid selection some for 'function'. Valid options: or, and, not, xor, nor, nand"
            in str(e)
        )


class TestLogicalReducer:
    def test_ops(self):
        builder = jaxonomy.DiagramBuilder()

        true_ = builder.add(library.Constant(name="true", value=True))
        arr_true = np.array([True, True, True])
        trues = builder.add(library.Constant(name="trues", value=arr_true))

        any_s = builder.add(library.LogicalReduce(function="any", name="any_s"))
        all_s = builder.add(library.LogicalReduce(function="all", name="all_s"))
        any_arr = builder.add(library.LogicalReduce(function="any", name="any_arr"))
        all_arr = builder.add(library.LogicalReduce(function="all", name="all_arr"))

        builder.connect(true_.output_ports[0], any_s.input_ports[0])
        builder.connect(trues.output_ports[0], any_arr.input_ports[0])

        builder.connect(true_.output_ports[0], all_s.input_ports[0])
        builder.connect(trues.output_ports[0], all_arr.input_ports[0])

        diagram = builder.build()
        context = diagram.create_context()
        recorded_signals = {
            "any_s": any_s.output_ports[0],
            "all_s": all_s.output_ports[0],
            "any_arr": any_arr.output_ports[0],
            "all_arr": all_arr.output_ports[0],
        }
        results = jaxonomy.simulate(
            diagram, context, (0.0, 0.1), recorded_signals=recorded_signals
        )

        assert results.outputs["any_s"][0]
        assert results.outputs["all_s"][0]

        any_arr_sol = np.any(arr_true)
        all_arr_sol = np.all(arr_true)

        assert np.all(results.outputs["any_arr"][0] == any_arr_sol)
        assert np.all(results.outputs["all_arr"][0] == all_arr_sol)

    def test_invalid_input(self):
        builder = jaxonomy.DiagramBuilder()
        with pytest.raises(BlockParameterError) as e:
            builder.add(library.LogicalReduce(function="some", name="LogicalReduce"))
            diagram = builder.build()
            diagram.create_context()
        print(e)
        # Success! The test failed as expected.
        assert (
            "LogicalReduce block LogicalReduce has invalid selection some for 'function'. Valid options: any, all"
            in str(e)
        )


class TestComparator:
    @pytest.mark.parametrize("with_state", [False, True])
    @pytest.mark.parametrize("operator", [">", "<=", "=="])
    def test_output_switches_at_the_crossing_with_nothing_continuous_downstream(
        self, operator, with_state
    ):
        # The comparison is only recorded: no ODE reads it, so only an event
        # of its own puts a step at the crossing.
        b = jaxonomy.DiagramBuilder()
        clock = b.add(library.Clock(name="clock"))
        two = b.add(library.Constant(2.0, name="two"))
        cmp = b.add(library.Comparator(operator=operator, atol=0.0, name="cmp"))
        b.connect(clock.output_ports[0], cmp.input_ports[0])
        b.connect(two.output_ports[0], cmp.input_ports[1])
        if with_state:
            one = b.add(library.Constant(1.0, name="one"))
            x = b.add(library.Integrator(0.0, name="x"))
            b.connect(one.output_ports[0], x.input_ports[0])
        d = b.build()
        tf = 6.0
        options = jaxonomy.SimulatorOptions()
        r = jaxonomy.simulate(
            d, d.create_context(), (0.0, tf), options=options,
            recorded_signals={"y": cmp.output_ports[0]},
        )
        t, y = np.asarray(r.time), np.asarray(r.outputs["y"])
        switched = np.flatnonzero(y != y[0])
        assert switched.size, "the output never switched"
        tol = tf / 2**options.zc_bisection_loop_count + 1e-12
        assert abs(t[switched[0]] - 2.0) <= tol, t[switched[0] - 1 : switched[0] + 1]


if __name__ == "__main__":
    TestLogicalOperator().test_scalar()
    TestLogicalOperator().test_array()
    TestLogicalOperator().test_invalid_input()

    TestLogicalReducer().test_ops()
    TestLogicalReducer().test_invalid_input()
