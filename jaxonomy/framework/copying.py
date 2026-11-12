# SPDX-License-Identifier: MIT

"""Deep copies of systems whose callbacks close over the system.

``copy.deepcopy`` treats a function as atomic, so a closure that captures a
block (``self``) keeps calling the original block from a copy, and an event
keeps the original's ``system_id``.  ``Diagram.with_parameters`` deep-copies a
diagram, so its copy would read the original's state.  Events and callbacks
copy themselves through :func:`copy_fields`, which rebinds a closure or a
``functools.partial`` to the copies the deepcopy memo already holds and maps
system ids to the copies' ids.
"""

from __future__ import annotations

import copy
import functools
import types

# Key, in a deepcopy memo, of the map from a copied system's id to its copy's.
_SYSTEM_IDS = "jaxonomy.copying.system_ids"


def record_system_copy(memo: dict, old_id, new_id) -> None:
    memo.setdefault(_SYSTEM_IDS, {})[old_id] = new_id


def copied_system_id(memo: dict, system_id):
    return memo.get(_SYSTEM_IDS, {}).get(system_id, system_id)


def rebind(fn, memo: dict):
    """``fn``, with what its closure or partial refers to replaced by copies.

    An object the memo has a copy of is replaced by that copy; a nested
    function or partial is rebound in turn; anything else is shared, as a
    deep copy of a function shares it.
    """
    if id(fn) in memo:
        return memo[id(fn)]
    if isinstance(fn, functools.partial):
        new = functools.partial(
            rebind(fn.func, memo),
            *(_rebind_value(a, memo) for a in fn.args),
            **{k: _rebind_value(v, memo) for k, v in fn.keywords.items()},
        )
    elif isinstance(fn, types.FunctionType) and fn.__closure__:
        contents = []
        for cell in fn.__closure__:
            try:
                contents.append(cell.cell_contents)
            except ValueError:  # an empty cell
                contents.append(cell)
        rebound = [
            c if isinstance(c, types.CellType) else _rebind_value(c, memo)
            for c in contents
        ]
        if all(a is b for a, b in zip(contents, rebound)):
            new = fn
        else:
            cells = tuple(
                c if isinstance(c, types.CellType) else types.CellType(c)
                for c in rebound
            )
            new = types.FunctionType(
                fn.__code__, fn.__globals__, fn.__name__, fn.__defaults__, cells
            )
            new.__kwdefaults__ = fn.__kwdefaults__
            new.__dict__.update(fn.__dict__)
            new.__qualname__ = fn.__qualname__
            new.__doc__ = fn.__doc__
    else:
        new = fn
    memo[id(fn)] = new
    return new


def _rebind_value(value, memo: dict):
    if id(value) in memo:
        return memo[id(value)]
    if isinstance(value, (functools.partial, types.FunctionType)):
        return rebind(value, memo)
    if isinstance(value, types.MethodType) and id(value.__self__) in memo:
        return types.MethodType(value.__func__, memo[id(value.__self__)])
    return value


def copy_fields(obj, memo: dict, system_id_fields=("system_id",)):
    """A deep copy of ``obj`` (an event or callback) for ``__deepcopy__``."""
    cls = type(obj)
    result = cls.__new__(cls)
    memo[id(obj)] = result
    for key, value in obj.__dict__.items():
        if key in system_id_fields:
            value = copied_system_id(memo, value)
        elif isinstance(value, (functools.partial, types.FunctionType)):
            value = rebind(value, memo)
        else:
            value = copy.deepcopy(value, memo)
        object.__setattr__(result, key, value)
    return result
