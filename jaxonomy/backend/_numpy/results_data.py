# SPDX-License-Identifier: MIT

from __future__ import annotations
from typing import TYPE_CHECKING
import dataclasses

import numpy as np

from ..results_data import AbstractResultsData
from .python_functions import scan

if TYPE_CHECKING:
    from ..typing import Array
    from ...framework import ContextBase, SystemCallback


__all__ = ["NumpyResultsData"]


# Inherits docstring from `AbstractResultsData`
@dataclasses.dataclass
class NumpyResultsData(AbstractResultsData):
    @staticmethod
    def initialize(
        context: ContextBase,
        recorded_signals: dict[str, SystemCallback],
        max_major_steps: int = None,
        max_checkpoints: int = None,
    ) -> NumpyResultsData:
        # ``max_major_steps`` is the buffer length; only fixed-interval mode
        # (which writes rows by index) uses it, to preallocate.
        return NumpyResultsData(recorded_signals, n_rows=max_major_steps)

    def update(self, context: ContextBase) -> NumpyResultsData:
        """Update the simulation solution with the results of a simulation step.

        This stores the results of a single major step in a solution array.
        It will loop over all "minor" steps in the ODE and reconstruct the signals
        at each step, storing the results in the solution buffer.  If a pure discrete
        system is being simulated, then only a single data point will be saved per
        major step.

        Args:
            context (ContextBase):
                The simulation context at the end of the simulation step.

        Returns:
            NumpyResultsData: The updated simulation solution data.
        """
        signals = self.eval_sources(context)

        # Add an empty leading dimension to the signals for concatenation
        ts = np.expand_dims(context.time, axis=0)
        for key in self.source_dict:
            signals[key] = np.expand_dims(signals[key], axis=0)

        if self.time is None:
            # Need to initialize the results
            time = ts
            outputs = {key: np.asarray(y) for key, y in signals.items()}

        else:
            # Extend the existing arrays
            time = np.concatenate([self.time, ts], axis=0)
            outputs = {
                key: np.concatenate([self.outputs[key], y], axis=0)
                for key, y in signals.items()
            }

        return dataclasses.replace(self, outputs=outputs, time=time)

    # ResultsMode.fixed_interval: next grid instant to write, the integer end
    # of the current major step (see ``ResultsRecorder``) and the row count.
    fixed_index: int = None
    fixed_bound: int = None
    n_rows: int = None

    def with_fixed_interval_state(self) -> NumpyResultsData:
        """Mark this buffer as written by grid index (fixed-interval mode)."""
        return dataclasses.replace(self, fixed_index=0, fixed_bound=0)

    def write_at(self, index, context: ContextBase, time) -> NumpyResultsData:
        """Write row ``index`` (fixed-interval mode) with the signals in ``context``.

        Rows are preallocated on the first write from ``n_rows``; unwritten
        rows keep ``time = inf`` and are trimmed by ``finalize``.
        """
        signals = self.eval_sources(context)
        index = int(index)
        time_buf, outputs = self.time, self.outputs
        if time_buf is None:
            time_buf = np.full((self.n_rows,), np.inf)
            outputs = {
                key: np.zeros((self.n_rows, *np.shape(y)), dtype=np.asarray(y).dtype)
                for key, y in signals.items()
            }
        # The NumPy backend runs eagerly and keeps no reference to earlier
        # buffers, so the rows are written in place.
        time_buf[index] = time
        for key, y in signals.items():
            outputs[key][index] = y
        return dataclasses.replace(self, time=time_buf, outputs=outputs)

    def finalize(self) -> tuple[Array, dict[str, Array]]:
        if self.fixed_index is not None and self.time is not None:
            valid = np.isfinite(self.time)
            return self.time[valid], {k: v[valid] for k, v in self.outputs.items()}
        return self.time, self.outputs

    @classmethod
    def _scan(cls, *args, **kwargs):
        return scan(*args, **kwargs)
