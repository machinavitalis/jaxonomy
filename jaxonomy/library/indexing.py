"""Selecting and writing elements of array signals by integer index."""

from __future__ import annotations

import jax
import numpy as np

from ..backend import numpy_api as npa
from ..framework import LeafSystem, parameters
from ..framework.error import BlockParameterError

__all__ = ["DirectLookupTable", "IndexAssignment", "Selector"]


def _raise_out_of_range(bad, index, size, name):
    if bad:
        raise IndexError(
            f"{name}: index {index} is out of range for an axis of size {size}"
        )


_SELECTS = ("element", "row", "column")


def _checked_index(raw, size, out_of_range, name):
    """An input's integer index on an axis of ``size``: clipped to it, or an
    error raised from the host when it lies outside."""
    i = npa.asarray(raw).astype(int)
    if out_of_range == "error":
        jax.debug.callback(
            _raise_out_of_range, npa.any((i < 0) | (i >= size)), i, size, name
        )
    return npa.clip(i, 0, size - 1)


def _check_options(block, select, out_of_range, owner):
    if select not in _SELECTS:
        raise BlockParameterError(
            message=f"{owner} select must be one of {_SELECTS}, got {select!r}.",
            system=block,
            parameter_name="select",
        )
    if out_of_range not in ("clip", "error"):
        raise BlockParameterError(
            message=f"{owner} out_of_range must be 'clip' or 'error', got "
            f"{out_of_range!r}.",
            system=block,
            parameter_name="out_of_range",
        )


class Selector(LeafSystem):
    """Pick elements, rows or columns of a signal by an index from a second input.

    With `select="element"` the signal is a vector and the output is `u[i]`;
    with `"row"` it is a matrix and the output is `u[i, :]`; with `"column"`
    the output is `u[:, i]`.  A scalar index gives the element, row or column;
    a vector of indices gives that many of them, stacked along the first axis
    (`u[i]`, `u[i, :]`) or the last (`u[:, i]`).  Indices count from zero and
    a float index is truncated toward zero.

    Input ports:
        (0) "signal": the vector or matrix to pick from.
        (1) "index": the integer index, scalar or vector.

    Output ports:
        (0) The picked element(s), row(s) or column(s).

    Parameters:
        select:
            "element" (default), "row" or "column".
        out_of_range:
            "clip" (default) moves an index outside the axis to its nearest
            end; "error" raises an `IndexError`.  The check runs on the host
            through a callback, so under `jit` it surfaces when the program is
            run to completion, as a runtime error.
    """

    @parameters(static=["select", "out_of_range"])
    def __init__(self, select="element", out_of_range="clip", **kwargs):
        super().__init__(**kwargs)
        _check_options(self, select, out_of_range, "Selector")
        self.declare_input_port(name="signal")
        self.declare_input_port(name="index")
        self._out = self.declare_output_port(None, name="out_0")

    def initialize(self, select, out_of_range):
        def _pick(_time, _state, signal, index, **_params):
            x = npa.asarray(signal)
            need = 1 if select == "element" else 2
            if x.ndim < need:
                raise ValueError(
                    f"Selector with select={select!r} needs a signal with at "
                    f"least {need} dimension(s); got shape {x.shape}."
                )
            axis = 1 if select == "column" else 0
            i = _checked_index(index, x.shape[axis], out_of_range, self.name)
            return x[:, i] if select == "column" else x[i]

        self.configure_output_port(
            self._out,
            _pick,
            prerequisites_of_calc=[p.ticket for p in self.input_ports],
            requires_inputs=True,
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

    With `index_from="input"` the positions come from a signal instead: a
    third input "index" holds the position(s) of `select` (`"element"` of a
    vector, `"row"` or `"column"` of a matrix, the other axis staying as
    `cols` or `rows` says, all of it by default).  The index is an integer
    (a float is truncated toward zero), scalar or vector.

    Input ports:
        (0) The signal to write into.
        (1) The value.  A scalar, or an array of the chosen elements' shape
            (`len(indices)`, or `(len(rows), len(cols))`).
        (2) The index, only if `index_from="input"`.

    Output ports:
        (0) The signal with the value written in.

    Parameters:
        indices:
            For a vector signal, the positions to write.
        rows, cols:
            For a matrix signal, the rows and the columns to write.
        index_from:
            "parameter" (default) takes the positions from `indices`, `rows`
            and `cols`; "input" reads those of `select` from the index port.
        select:
            With `index_from="input"`: "element" (vector), "row" or "column".
        out_of_range:
            With `index_from="input"`: "clip" (default) moves an index outside
            its axis to the nearest end; "error" raises an `IndexError` (from
            the host, so under `jit` when the program is run to completion).
    """

    @parameters(
        static=["indices", "rows", "cols", "index_from", "select", "out_of_range"]
    )
    def __init__(
        self,
        indices=None,
        rows=None,
        cols=None,
        index_from="parameter",
        select="element",
        out_of_range="clip",
        **kwargs,
    ):
        super().__init__(**kwargs)
        if index_from not in ("parameter", "input"):
            raise BlockParameterError(
                message="IndexAssignment index_from must be 'parameter' or "
                f"'input', got {index_from!r}.",
                system=self,
                parameter_name="index_from",
            )
        if index_from == "input":
            _check_options(self, select, out_of_range, "IndexAssignment")
            if indices is not None or (
                select == "row" and rows is not None
            ) or (select == "column" and cols is not None) or (
                select == "element" and (rows is not None or cols is not None)
            ):
                raise BlockParameterError(
                    message="IndexAssignment with index_from='input' takes the "
                    f"{select} from the port; give no static positions for it.",
                    system=self,
                    parameter_name="index_from",
                )
        elif indices is None and rows is None and cols is None:
            raise BlockParameterError(
                message="IndexAssignment needs `indices` (vector) or `rows` "
                "and/or `cols` (matrix).",
                system=self,
                parameter_name="indices",
            )
        elif indices is not None and (rows is not None or cols is not None):
            raise BlockParameterError(
                message="IndexAssignment takes `indices` or `rows`/`cols`, "
                "not both.",
                system=self,
                parameter_name="indices",
            )
        self.declare_input_port(name="signal")
        self.declare_input_port(name="value")
        if index_from == "input":
            self.declare_input_port(name="index")
        self._out = self.declare_output_port(None, name="out_0")

    def initialize(
        self, indices, rows, cols, index_from="parameter", select="element",
        out_of_range="clip",
    ):
        if indices is not None:
            idx = (np.atleast_1d(np.asarray(indices, dtype=int)),)
        else:
            idx = None

        def _assign(_time, _state, signal, value, *index, **_params):
            x = npa.asarray(signal)
            v = npa.asarray(value)
            if index_from == "input":
                return _assign_from_input(x, v, index[0])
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

        def _assign_from_input(x, v, raw):
            need = 1 if select == "element" else 2
            if x.ndim < need:
                raise ValueError(
                    f"IndexAssignment with select={select!r} needs a signal "
                    f"with at least {need} dimension(s); got shape {x.shape}."
                )
            axis = 1 if select == "column" else 0
            i = _checked_index(raw, x.shape[axis], out_of_range, self.name)
            if select == "element":
                return x.at[i].set(v)
            if select == "row":
                c = np.arange(x.shape[1]) if cols is None else np.atleast_1d(cols)
                return x.at[i, c.astype(int)].set(v) if np.ndim(i) == 0 else (
                    x.at[npa.asarray(i)[:, None], c.astype(int)[None, :]].set(v)
                )
            r = np.arange(x.shape[0]) if rows is None else np.atleast_1d(rows)
            return x.at[r.astype(int), i].set(v) if np.ndim(i) == 0 else (
                x.at[r.astype(int)[:, None], npa.asarray(i)[None, :]].set(v)
            )

        self.configure_output_port(
            self._out,
            _assign,
            prerequisites_of_calc=[p.ticket for p in self.input_ports],
            requires_inputs=True,
        )
