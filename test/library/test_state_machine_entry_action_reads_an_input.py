# SPDX-License-Identifier: MIT

"""An entry action of the initial state that reads an input is refused by
name.

The initial state's entry actions run when the chart is built, before any
input has a value, so ``t_enter = t`` with ``t`` an input cannot run then.
The chart is refused naming itself, the state, the action and the input,
and the way out, where it failed inside JAX with "None is not a valid value
for jnp.array".
"""

import pytest

import jaxonomy
from jaxonomy.framework.error import BlockInitializationError

pytestmark = pytest.mark.minimal


def test_an_initial_entry_action_that_reads_an_input_names_its_cause():
    smb = jaxonomy.StateMachineBuilder()
    s0, s1 = smb.add_state("standby"), smb.add_state("off")
    s0.on_entry = ["t_enter = t"]
    smb.set_initial_state(s0)
    smb.add_transition(s0, s1, guard="t - t_enter >= 2.0")
    with pytest.raises(BlockInitializationError) as info:
        smb.build(name="chart")
    msg = str(info.value)
    for part in ("'chart'", "'standby'", "'t_enter = t'", "input 't'", "a constant"):
        assert part in msg, msg


def test_an_initial_entry_action_of_constants_still_builds():
    smb = jaxonomy.StateMachineBuilder()
    s0, s1 = smb.add_state("standby"), smb.add_state("off")
    s0.on_entry = ["t_enter = 0.0"]
    smb.set_initial_state(s0)
    smb.add_transition(s0, s1, guard="t - t_enter >= 2.0")
    smb.build(name="chart")
