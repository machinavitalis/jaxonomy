# SPDX-License-Identifier: MIT

"""Every parameter of a model, with its value, unit and owner."""

from __future__ import annotations

import warnings
from typing import Any, NamedTuple

from .parameter import Parameter, parameter_units
from .units import Unit, UnitMismatchError

__all__ = ["ParameterInfo", "parameter_table"]


class ParameterInfo(NamedTuple):
    """One row of :meth:`SystemBase.parameter_table`.

    Attributes:
        path: Dotted path from the system the table was built for, the key
            ``with_parameters`` accepts (``"plant.spring.gain"``).
        owner: Dotted path of the block (or subsystem) that owns the
            parameter; ``""`` for the system's own parameters.
        name: The parameter's name on its owner.
        value: Its current value, resolved as ``get_parameter`` does.
        units: A :class:`~jaxonomy.framework.units.Unit`, or ``None`` when
            nothing declares or determines one.
        units_inferred: ``True`` when the unit was not declared on the
            parameter but follows from the diagram: an Integrator's
            ``initial_state`` is in the unit its output carries, and a gain
            on a feedback loop is in the ratio of its output and input
            units.
        static: ``True`` for a static (structural) parameter.
    """

    path: str
    owner: str
    name: str
    value: Any
    units: Any
    units_inferred: bool
    static: bool


def parameter_table(system) -> list[ParameterInfo]:
    """See :meth:`SystemBase.parameter_table`."""
    from .diagram import Diagram

    try:
        inferred = _inferred_parameter_units(system)
    except UnitMismatchError as exc:
        warnings.warn(
            f"Parameter units were not inferred: {exc}", UserWarning, stacklevel=3
        )
        inferred = {}

    rows: list[ParameterInfo] = []

    def visit(sys, path: list[str]):
        owner = ".".join(path)
        for static, params in (
            (False, sys.dynamic_parameters),
            (True, sys.static_parameters),
        ):
            for name, param in params.items():
                units = parameter_units(param)
                was_inferred = False
                if units is None:
                    units = inferred.get((sys.system_id, name))
                    was_inferred = units is not None
                rows.append(
                    ParameterInfo(
                        path=".".join(path + [name]),
                        owner=owner,
                        name=name,
                        value=Parameter.unwrap(param),
                        units=units,
                        units_inferred=was_inferred,
                        static=static,
                    )
                )
        if isinstance(sys, Diagram):
            for node in sys.nodes:
                visit(node, path + [node.name])

    visit(system, [])
    return rows


def _inferred_parameter_units(system) -> dict:
    """``{(system_id, name): unit}`` for the parameters whose unit the
    diagram determines although they declare none."""
    from .unit_propagation import _OUTPUT_UNIT_PARAMETERS, _affine, _solve_units

    solution = _solve_units(system)
    if solution is None:
        return {}
    out = {}
    for leaf in solution.leaves:
        if not leaf.output_ports:
            continue
        cls_name = type(leaf).__name__
        out_units = solution.unit_of(leaf.output_ports[0])
        if not isinstance(out_units, Unit):
            continue
        for name in _OUTPUT_UNIT_PARAMETERS.get(cls_name, ()):
            out[(leaf.system_id, name)] = out_units
        if cls_name == "Gain" and solution.params[leaf.system_id].get("gain_is_free"):
            in_units = solution.input_unit(leaf, 0)
            if isinstance(in_units, Unit) and not (_affine(in_units) or _affine(out_units)):
                out[(leaf.system_id, "gain")] = out_units / in_units
    return out
