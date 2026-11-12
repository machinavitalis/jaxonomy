# SPDX-License-Identifier: MIT

from __future__ import annotations
from typing import Callable

from ..framework import LeafSystem, DependencyTicket

__all__ = [
    "SourceBlock",
    "FeedthroughBlock",
    "ReduceBlock",
]


class SourceBlock(LeafSystem):
    """Simple blocks with a single time-dependent output"""

    def __init__(self, func: Callable, **kwargs):
        """Create a source block with a time-dependent output.

        Args:
            func (Callable):
                A function of time and parameters that returns a single value.
                Signature should be `func(time, **parameters) -> Array`.
        """
        super().__init__(**kwargs)
        self._output_port_idx = self.declare_output_port(
            None,
            name="out_0",
            prerequisites_of_calc=[DependencyTicket.time],
            requires_inputs=False,
        )
        self.replace_op(func)

    def replace_op(self, func):
        # A bound method, not a closure over ``func``: ``copy.deepcopy`` (as in
        # ``Diagram.with_parameters``) rebinds it, and ``func`` with it when that
        # is a method of this block, to the copy.
        self._block_op = func
        self.configure_output_port(
            self._output_port_idx,
            self._source_output,
            prerequisites_of_calc=[DependencyTicket.time],
            requires_inputs=False,
        )

    def _source_output(self, time, state, *inputs, **parameters):
        return self._block_op(time, **parameters)


class FeedthroughBlock(LeafSystem):
    """Simple feedthrough blocks with a function of a single input"""

    def __init__(self, func, parameters={}, **kwargs):
        super().__init__(**kwargs)
        self.declare_input_port()
        self._output_port_idx = self.declare_output_port(
            None,
            prerequisites_of_calc=[self.input_ports[0].ticket],
            requires_inputs=True,
        )
        self.replace_op(func)

    def replace_op(self, func):
        # A bound method, not a closure: see ``SourceBlock.replace_op``.
        self._block_op = func
        self.configure_output_port(
            self._output_port_idx,
            self._feedthrough_output,
            prerequisites_of_calc=[self.input_ports[0].ticket],
            requires_inputs=True,
        )

    def _feedthrough_output(self, time, state, *inputs, **parameters):
        return self._block_op(*inputs, **parameters)


class ReduceBlock(LeafSystem):
    def __init__(self, n_in, op, parameters={}, **kwargs):
        super().__init__(**kwargs)

        for i in range(n_in):
            self.declare_input_port()

        self._output_port_idx = self.declare_output_port(
            None,
            prerequisites_of_calc=[port.ticket for port in self.input_ports],
            requires_inputs=True,
        )

        self.replace_op(op)

    def replace_op(self, op):
        # A bound method, not a closure: see ``SourceBlock.replace_op``.
        self._block_op = op
        self.configure_output_port(
            self._output_port_idx,
            self._reduce_output,
            prerequisites_of_calc=[port.ticket for port in self.input_ports],
            requires_inputs=True,
        )

    def _reduce_output(self, time, state, *inputs, **parameters):
        return self._block_op(inputs, **parameters)
