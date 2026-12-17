"""Selecting and writing elements of array signals by integer index."""

from __future__ import annotations

import jax
import numpy as np

from ..backend import numpy_api as npa
from ..framework import LeafSystem, parameters
from ..framework.error import BlockParameterError

__all__ = ["DirectLookupTable", "IndexAssignment"]


def _raise_out_of_range(bad, index, size, name):
    if bad:
        raise IndexError(
            f"{name}: index {index} is out of range for an axis of size {size}"
        )


class DirectLookupTable(LeafSystem):
    """Select an element, a row or a sub-table of a table by integer index.

    With `n_indices` index inputs the output is `table[i_0, ..., i_{n-1}]`, so a
    1-D table with one index gives an element, a matrix with one index gives a
    row, and an N-D table with fewer indices than axes gives the sub-table.
    Indices count from zero.

    Input ports:
        (0..n_indices-1) The integer indices, one per leading axis (a float is
            truncated toward zero).

    Output ports:
        (0) The selected element or sub-table.

    Parameters:
        table:
            The array to select from.
        n_indices:
            The number of leading axes that index inputs address.  Default 1.
        out_of_range:
            "clip" (default) moves an index outside an axis to its nearest end;
            "error" raises an `IndexError` instead.  The check runs on the host
            through a callback, so under `jit` it surfaces when the program is
            run to completion, as a runtime error.
    """

    @parameters(static=["n_indices", "out_of_range"], dynamic=["table"])
    def __init__(self, table, n_indices=1, out_of_range="clip", **kwargs):
        super().__init__(**kwargs)
        shape = np.shape(table)
        n_indices = int(n_indices)
        if out_of_range not in ("clip", "error"):
            raise BlockParameterError(
                message="DirectLookupTable out_of_range must be 'clip' or "
                f"'error', got {out_of_range!r}.",
                system=self,
                parameter_name="out_of_range",
            )
        if not 1 <= n_indices <= len(shape):
            raise BlockParameterError(
                message=f"DirectLookupTable: n_indices must be between 1 and "
                f"the table's {len(shape)} axes, got {n_indices}.",
                system=self,
                parameter_name="n_indices",
            )
        for _ in range(n_indices):
            self.declare_input_port()
        self._out = self.declare_output_port(None, name="out_0")

    def initialize(self, table, n_indices, out_of_range):
        def _select(_time, _state, *indices, **params):
            tab = npa.asarray(params["table"])
            picked = []
            for axis, raw in enumerate(indices):
                i = npa.asarray(raw).astype(int)
                size = tab.shape[axis]
                if out_of_range == "error":
                    jax.debug.callback(
                        _raise_out_of_range,
                        (i < 0) | (i >= size),
                        i,
                        size,
                        self.name,
                    )
                picked.append(npa.clip(i, 0, size - 1))
            return tab[tuple(picked)]

        self.configure_output_port(
            self._out,
            _select,
            prerequisites_of_calc=[p.ticket for p in self.input_ports],
            requires_inputs=True,
        )


class IndexAssignment(LeafSystem):
    """Write a value into chosen elements of a vector or matrix signal.

    The output is a copy of the signal with the chosen elements replaced.
    For a vector, `indices` lists the positions.  For a matrix, `rows` and
    `cols` choose the rows and the columns, and the value is written to every
    chosen row and column pair (their outer product); leave one as None to
    take all of it.  Indices count from zero.

    Input ports:
        (0) The signal to write into.
        (1) The value.  A scalar, or an array of the chosen elements' shape
            (`len(indices)`, or `(len(rows), len(cols))`).

    Output ports:
        (0) The signal with the value written in.

    Parameters:
        indices:
            For a vector signal, the positions to write.
        rows, cols:
            For a matrix signal, the rows and the columns to write.
    """

    @parameters(static=["indices", "rows", "cols"])
    def __init__(self, indices=None, rows=None, cols=None, **kwargs):
        super().__init__(**kwargs)
        if indices is None and rows is None and cols is None:
            raise BlockParameterError(
                message="IndexAssignment needs `indices` (vector) or `rows` "
                "and/or `cols` (matrix).",
                system=self,
                parameter_name="indices",
            )
        if indices is not None and (rows is not None or cols is not None):
            raise BlockParameterError(
                message="IndexAssignment takes `indices` or `rows`/`cols`, "
                "not both.",
                system=self,
                parameter_name="indices",
            )
        self.declare_input_port(name="signal")
        self.declare_input_port(name="value")
        self._out = self.declare_output_port(None, name="out_0")

    def initialize(self, indices, rows, cols):
        if indices is not None:
            idx = (np.atleast_1d(np.asarray(indices, dtype=int)),)
        else:
            idx = None

        def _assign(_time, _state, signal, value, **_params):
            x = npa.asarray(signal)
            v = npa.asarray(value)
            if idx is not None:
                if x.ndim < 1:
                    raise ValueError(
                        "IndexAssignment with `indices` needs a vector signal; "
                        f"got a scalar (shape {x.shape})."
                    )
                return x.at[idx[0]].set(v)
            if x.ndim < 2:
                raise ValueError(
                    "IndexAssignment with `rows`/`cols` needs a matrix signal; "
                    f"got shape {x.shape}."
                )
            r = np.arange(x.shape[0]) if rows is None else np.atleast_1d(rows)
            c = np.arange(x.shape[1]) if cols is None else np.atleast_1d(cols)
            return x.at[np.ix_(r.astype(int), c.astype(int))].set(v)

        self.configure_output_port(
            self._out,
            _assign,
            prerequisites_of_calc=[p.ticket for p in self.input_ports],
            requires_inputs=True,
        )
