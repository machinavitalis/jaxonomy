# SPDX-License-Identifier: MIT

"""The algebraic-loop error names the cycle itself, the same way every time."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.framework.diagram import AlgebraicLoopError

pytestmark = pytest.mark.minimal

_BUILD = '''
import jaxonomy
from jaxonomy import library as lib
def build():
    b = jaxonomy.DiagramBuilder()
    v = b.add(lib.Integrator(0.0, name="v")); damper = b.add(lib.Gain(0.4, name="damper"))
    net = b.add(lib.Adder(3, operators="+--", name="net_force")); inv_m = b.add(lib.Gain(1.0, name="inv_mass"))
    drag = b.add(lib.Gain(0.5, name="added_mass_drag")); f = b.add(lib.Constant(0.0, name="force"))
    b.connect(f.output_ports[0], net.input_ports[0]); b.connect(v.output_ports[0], damper.input_ports[0])
    b.connect(damper.output_ports[0], net.input_ports[1]); b.connect(net.output_ports[0], inv_m.input_ports[0])
    b.connect(inv_m.output_ports[0], v.input_ports[0]); b.connect(inv_m.output_ports[0], drag.input_ports[0])
    b.connect(drag.output_ports[0], net.input_ports[2])
    return b.build()
'''
exec(_BUILD)  # defines build()


def _loop_error(diagram):
    with pytest.raises(AlgebraicLoopError) as e:
        diagram.create_context()
    return e.value


def test_algebraic_loop_error_lists_exactly_one_closed_cycle():
    names, messages = set(), set()
    for _ in range(20):
        err = _loop_error(build())  # noqa: F821
        names |= {item.name_path[-1] for item in err.loop}
        messages.add(str(err))
    assert names == {"net_force", "inv_mass", "added_mass_drag"}
    assert len(messages) == 1

    loop = [(i.name_path[-1], i.port_direction, i.port_index) for i in err.loop]
    # In order, from the canonical port, and closing where it began.
    assert loop == [
        ("added_mass_drag", "in", 0),
        ("added_mass_drag", "out", 0),
        ("net_force", "in", 2),
        ("net_force", "out", 0),
        ("inv_mass", "in", 0),
        ("inv_mass", "out", 0),
        ("added_mass_drag", "in", 0),
    ]
    assert "added_mass_drag.in[0] \u2192 added_mass_drag.out[0] \u2192 net_force.in[2]" in str(err)


def test_algebraic_loop_message_is_the_same_in_every_interpreter():
    """Set iteration order follows hash randomization; the report must not."""
    script = _BUILD + (
        "\ntry:\n    build().create_context()\nexcept Exception as e:\n    print(str(e))\n"
    )
    root = Path(__file__).resolve().parents[2]
    outs = set()
    for seed in ("0", "1", "12345"):
        env = dict(os.environ, PYTHONHASHSEED=seed)
        proc = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True,
            timeout=120, cwd=root, env=env,
        )
        lines = [ln for ln in proc.stdout.splitlines() if "Algebraic loop" in ln]
        assert lines, proc.stdout[-2000:] + proc.stderr[-2000:]
        outs.add(lines[-1])
    assert len(outs) == 1


def test_algebraic_loop_error_reports_each_loop():
    b = jaxonomy.DiagramBuilder()
    g1 = b.add(lib.Gain(1.0, name="g1"))
    g2 = b.add(lib.Gain(1.0, name="g2"))
    h = b.add(lib.Gain(1.0, name="h"))
    b.connect(g1.output_ports[0], g2.input_ports[0])
    b.connect(g2.output_ports[0], g1.input_ports[0])
    b.connect(h.output_ports[0], h.input_ports[0])
    err = _loop_error(b.build(name="root"))
    assert len(err.loops) == 2
    assert [{i.name_path[-1] for i in loop} for loop in err.loops] == [{"g1", "g2"}, {"h"}]
    msg = str(err)
    assert "2 algebraic loops" in msg
    assert "g1.out[0] \u2192 g2.in[0]" in msg and "h.in[0] \u2192 h.out[0]" in msg
    assert err.loop == err.loops[0]
