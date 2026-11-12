# SPDX-License-Identifier: MIT

"""T-104 phase 2 — unit propagation through math blocks.

Phase 1 shipped connect-time consistency checking (DiagramBuilder.connect
calls assert_unit_compatible on source/destination port units). Phase 2
adds the *rules* that compute what units a math block's output should
carry given its input units and parameters — and a single walker
function that, after diagram build, propagates units through the
diagram and stamps each output port that doesn't already declare one.

Design:

* The per-block algebra lives as pure functions in this module — no
  framework state, easy to unit-test in isolation. Each rule has a
  documented signature. A rule may carry an ``inverse`` attribute,
  ``inverse(output_unit, input_units, params) -> list``, giving the input
  units its output unit implies; the walker then also propagates
  backward (an Integrator whose state is in metres needs m/s at its
  input).
* Units enter from declared port units (``declare_output_port(units=...)``,
  ``Constant(units=...)``) and from parameters that carry a unit
  (``Parameter(value, units=...)``) on a block's initial state, value or
  gain.
* An undeclared ``Gain`` passes its input unit through, except on a
  feedback loop of unit-propagating blocks: there the loop fixes the
  gain's unit (in ``x' = g * x`` the gain is in 1/s), so the walker
  leaves it free rather than assume a pure number that the loop
  contradicts.
* :func:`propagate_diagram_units` is the one-line entry point callers
  invoke after :meth:`DiagramBuilder.build`; ``simulate`` runs it once
  per diagram to report ``SimulationResults.units``.
* New block types register a rule via :func:`register_unit_rule`. This
  module pre-registers rules for the math-block set called out in the
  T-104 phase-2 phasing: ``Adder``, ``Gain``, ``Product``,
  ``Reciprocal``, ``Integrator``, ``Derivative`` (plus the obvious
  passthroughs).
"""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Callable, Optional, Sequence

from .units import (
    Unit,
    UnitMismatchError,
    are_units_compatible,
    assert_unit_compatible,
    resolve_unit,
)


__all__ = [
    "units_for_adder",
    "units_for_gain",
    "units_for_product",
    "units_for_reciprocal",
    "units_for_integrator",
    "units_for_derivative",
    "units_for_passthrough",
    "register_unit_rule",
    "get_unit_rule",
    "propagate_diagram_units",
    "recorded_signal_units",
    "UNIT_OF_TIME",
]


# Canonical unit-of-time used by integrator / derivative rules.  Lives
# here (not in units.py) because units.py owns the algebra and the
# canonical instances; this module owns the *application* of those
# instances to block-level propagation rules.
UNIT_OF_TIME = Unit(dims=(0, 0, 1, 0, 0, 0, 0), name="s")


def _affine(unit) -> bool:
    return isinstance(unit, Unit) and unit.offset != 0.0


def _delta(unit: Unit) -> Unit:
    """The unit of a difference of ``unit`` values: an affine unit (degC)
    without its offset, so a rate of a temperature is in K/s."""
    if _affine(unit):
        return Unit(dims=unit.dims, scale=unit.scale, currency=unit.currency)
    return unit


# ---------------------------------------------------------------------------
# Per-block algebra (pure functions).
# ---------------------------------------------------------------------------


def units_for_passthrough(
    input_units: Sequence[Optional[Unit]],
    params: Optional[dict] = None,
) -> Optional[Unit]:
    """Identity rule: a one-input passthrough block (Abs, Slice,
    IOPort, ZeroOrderHold, etc.) carries its input unit through
    unchanged. Returns ``None`` when no input unit is set, preserving
    the default-off byte-equivalence policy.
    """
    del params
    if not input_units:
        return None
    return input_units[0]


def _passthrough_inverse(output_unit, input_units, params=None):
    return [output_unit] + [None] * (len(input_units) - 1)


units_for_passthrough.inverse = _passthrough_inverse


def units_for_adder(
    input_units: Sequence[Optional[Unit]],
    params: Optional[dict] = None,
) -> Optional[Unit]:
    """Sum / difference: all inputs must share the same unit; the
    output carries that same unit.

    Sign flips (``Adder(operators="+-+")``) preserve units — subtracting
    metres from metres is still metres. Raises :class:`UnitMismatchError`
    on a unit-incompatible input set so the user discovers the bug at
    propagation time rather than as a confusing runtime error.

    Returns ``None`` when no input declares a unit (default-off
    byte-equivalence).
    """
    del params
    # Drop unset inputs; if none survive, no propagation needed.
    typed = [u for u in input_units if u is not None]
    if not typed:
        return None
    first = typed[0]
    for u in typed[1:]:
        # Raises UnitMismatchError on incompatibility; the caller
        # (propagate_diagram_units) lets it propagate up so users see
        # the conflict immediately.
        assert_unit_compatible(first, u, src_label="Adder input",
                               dst_label="Adder input")
    # A dimensionless input is compatible with anything; the sum carries
    # the unit of the inputs that declare one.
    return next(
        (u for u in typed if not getattr(u, "is_dimensionless", False)), first
    )


def _adder_inverse(output_unit, input_units, params=None):
    return [output_unit] * len(input_units)


units_for_adder.inverse = _adder_inverse


def units_for_gain(
    input_units: Sequence[Optional[Unit]],
    params: Optional[dict] = None,
) -> Optional[Unit]:
    """Gain: ``y = gain * u`` so ``units(y) = units(gain) * units(u)``.

    The gain unit comes from ``params['gain_units']``: the unit of the
    block's ``gain`` parameter when it declares one
    (``Gain(Parameter(10.0, units="N/m"))``), or a ``gain_units``
    attribute set on the block. Absent that, the gain is treated as
    dimensionless and the output unit equals the input unit (the common
    case — most Gain blocks are used for pure-numeric scaling) — unless
    ``params['gain_is_free']`` is set. The walker sets it where the
    diagram fixes an undeclared gain's unit itself: the gain sits on a
    feedback loop of unit-propagating blocks, or the wire it drives
    declares a unit (on its output port or on an input it feeds). The gain is then left free (its unit is the ratio of its
    output and input units) and this returns ``None``.
    """
    params = params or {}
    gain_unit = params.get("gain_units")
    if gain_unit is None and params.get("gain_is_free"):
        return None
    if not input_units or input_units[0] is None:
        return None
    if gain_unit is None or gain_unit.is_dimensionless:
        return input_units[0]
    if _affine(input_units[0]) or _affine(gain_unit):
        return None
    return gain_unit * input_units[0]


def _gain_inverse(output_unit, input_units, params=None):
    params = params or {}
    gain_unit = params.get("gain_units")
    if gain_unit is None:
        if params.get("gain_is_free"):
            return [None]
        return [output_unit]
    if gain_unit.is_dimensionless:
        return [output_unit]
    if _affine(output_unit) or _affine(gain_unit):
        return [None]
    return [output_unit / gain_unit]


units_for_gain.inverse = _gain_inverse


def _product_signs(n, params):
    operators = (params or {}).get("operators")
    if not operators:
        return [1] * n
    return [-1 if op == "/" else 1 for op in operators]


def units_for_product(
    input_units: Sequence[Optional[Unit]],
    params: Optional[dict] = None,
) -> Optional[Unit]:
    """Product: ``y = u1 * u2 * ... * un`` so ``units(y) = ∏ units(ui)``,
    with an input marked ``/`` in ``params['operators']`` (the block's
    ``operators``, e.g. ``"*/"``) dividing instead.

    Returns ``None`` unless every input carries a unit: an input with no
    unit could be anything, and the walker infers it from the output
    when the other inputs and the output are known.
    """
    if not input_units or any(u is None for u in input_units):
        return None
    if any(_affine(u) for u in input_units):
        return None
    signs = _product_signs(len(input_units), params)
    out = Unit()
    for u, sign in zip(input_units, signs):
        out = out * u if sign > 0 else out / u
    return out


def _product_inverse(output_unit, input_units, params=None):
    missing = [i for i, u in enumerate(input_units) if u is None]
    if len(missing) != 1 or _affine(output_unit):
        return [None] * len(input_units)
    if any(_affine(u) for u in input_units if u is not None):
        return [None] * len(input_units)
    signs = _product_signs(len(input_units), params)
    rest = Unit()
    for i, (u, sign) in enumerate(zip(input_units, signs)):
        if i != missing[0]:
            rest = rest * u if sign > 0 else rest / u
    factor = output_unit / rest  # the missing input raised to its sign
    out = [None] * len(input_units)
    out[missing[0]] = factor if signs[missing[0]] > 0 else Unit() / factor
    return out


units_for_product.inverse = _product_inverse


def units_for_reciprocal(
    input_units: Sequence[Optional[Unit]],
    params: Optional[dict] = None,
) -> Optional[Unit]:
    """Reciprocal: ``y = 1/u`` so ``units(y) = 1 / units(u)``.

    Implemented as ``dimensionless / units(u)`` via the existing Unit
    algebra; returns ``None`` when the input has no declared unit.
    """
    del params
    if not input_units or input_units[0] is None or _affine(input_units[0]):
        return None
    # ``Unit() / u`` gives ``1/u`` since Unit() is dimensionless.
    return Unit() / input_units[0]


def _reciprocal_inverse(output_unit, input_units, params=None):
    if _affine(output_unit):
        return [None] * len(input_units)
    return [Unit() / output_unit] + [None] * (len(input_units) - 1)


units_for_reciprocal.inverse = _reciprocal_inverse


def units_for_integrator(
    input_units: Sequence[Optional[Unit]],
    params: Optional[dict] = None,
) -> Optional[Unit]:
    """Integrator: ``y(t) = ∫ u(τ) dτ`` so ``units(y) = units(u) · seconds``.

    The first input is the integrand (the others, if any, are reset and
    hold controls). Returns ``None`` when the input has no declared unit.
    """
    del params
    if not input_units or input_units[0] is None:
        return None
    return _delta(input_units[0]) * UNIT_OF_TIME


def _integrator_inverse(output_unit, input_units, params=None):
    return [_delta(output_unit) / UNIT_OF_TIME] + [None] * (len(input_units) - 1)


units_for_integrator.inverse = _integrator_inverse


def units_for_derivative(
    input_units: Sequence[Optional[Unit]],
    params: Optional[dict] = None,
) -> Optional[Unit]:
    """Derivative (continuous): ``y(t) = du/dt`` so
    ``units(y) = units(u) / seconds``.
    """
    del params
    if not input_units or input_units[0] is None:
        return None
    return _delta(input_units[0]) / UNIT_OF_TIME


def _derivative_inverse(output_unit, input_units, params=None):
    if _affine(output_unit):
        return [None] * len(input_units)
    return [output_unit * UNIT_OF_TIME] + [None] * (len(input_units) - 1)


units_for_derivative.inverse = _derivative_inverse


# ---------------------------------------------------------------------------
# Rule registry — block-class-name → rule callable.
# ---------------------------------------------------------------------------


# Class-name lookup table.  Keyed by ``cls.__name__`` rather than by
# the class object itself so the registry can be populated before the
# block modules are imported (the registry lives in the framework
# layer; block classes live in the library layer, which depends on
# framework).
_RULES: dict[str, Callable[..., Optional[Unit]]] = {}


def register_unit_rule(
    block_class_name: str,
    rule: Callable[[Sequence[Optional[Unit]], Optional[dict]], Optional[Unit]],
) -> None:
    """Register ``rule`` as the unit-propagation function for
    ``block_class_name`` (matched by ``cls.__name__``).

    Last write wins; downstream libraries can override the built-in
    rules for their own block subclasses. A rule with an ``inverse``
    attribute (see the module docstring) also propagates backward.
    """
    _RULES[block_class_name] = rule


def get_unit_rule(
    block_class_name: str,
) -> Optional[Callable[..., Optional[Unit]]]:
    """Return the registered rule for ``block_class_name`` or ``None``
    when no rule has been registered (the walker then leaves the
    block's output unit untouched)."""
    return _RULES.get(block_class_name)


# Pre-register the math-block set called out in the T-104 phase-2
# phasing list. Block classes look these up by their own __name__ at
# propagation time, so registration here doesn't pull in the
# (heavier) block modules at framework import.
register_unit_rule("Adder", units_for_adder)
register_unit_rule("Gain", units_for_gain)
register_unit_rule("Product", units_for_product)
register_unit_rule("Reciprocal", units_for_reciprocal)
register_unit_rule("Integrator", units_for_integrator)
register_unit_rule("IntegratorDiscrete", units_for_integrator)
register_unit_rule("Derivative", units_for_derivative)
register_unit_rule("DerivativeDiscrete", units_for_derivative)
register_unit_rule("Abs", units_for_passthrough)
register_unit_rule("Slice", units_for_passthrough)
register_unit_rule("IOPort", units_for_passthrough)
register_unit_rule("ZeroOrderHold", units_for_passthrough)
register_unit_rule("UnitDelay", units_for_passthrough)
register_unit_rule("TransportDelay", units_for_passthrough)
register_unit_rule("Offset", units_for_passthrough)
register_unit_rule("Saturate", units_for_passthrough)
register_unit_rule("DeadZone", units_for_passthrough)


# Parameters whose value is in the unit of the block's output: a unit
# declared on one of them is the output's unit, and a parameter that
# declares none is reported in the unit the output carries.
_OUTPUT_UNIT_PARAMETERS: dict[str, tuple[str, ...]] = {
    "Constant": ("value",),
    "Sine": ("amplitude", "bias"),
    "Step": ("start_value", "end_value"),
    "Ramp": ("start_value",),
    "Integrator": ("initial_state", "lower_limit", "upper_limit"),
    "IntegratorDiscrete": ("initial_state", "lower_limit", "upper_limit"),
    "Offset": ("offset",),
    "Saturate": ("upper_limit", "lower_limit"),
    "DeadZone": ("half_range",),
}


# ---------------------------------------------------------------------------
# Diagram walker.
# ---------------------------------------------------------------------------


def propagate_diagram_units(diagram, *, overwrite: bool = False) -> int:
    """Walk ``diagram`` and propagate units through registered
    block-type rules.

    Units enter from declared port units and from parameters that carry
    one (an Integrator's ``initial_state``, a Constant's ``value``, a
    Gain's ``gain``; see :class:`~jaxonomy.framework.Parameter`). Each
    leaf block with a registered rule (:func:`get_unit_rule`) carries
    them from its inputs to its output and, when the rule has an
    inverse, from its output back to its inputs, until nothing changes.
    The result is stamped on every output port that did not declare a
    unit; a port nothing determines keeps ``units=None``. Subsystem
    ports carry the unit of the leaf port behind them. Re-running
    recomputes what an earlier run stamped.

    Args:
        diagram: A built :class:`Diagram` (typically the return value
            of :meth:`DiagramBuilder.build`), or a single block.
            Anything else is a no-op.
        overwrite: When ``False`` (default) a unit the user set on an
            output port wins. When ``True`` the walker also recomputes
            the output units of blocks that have a rule, useful for
            re-running propagation after a parameter swap.

    Returns:
        The number of output ports whose unit this call set or changed.

    Raises:
        UnitMismatchError: When two units that must agree do not (the
            inputs of an Adder, or a port's declared unit and the unit
            a block gives it); the message names both ports and where
            each unit was declared.
    """
    solution = _solve_units(diagram, overwrite=overwrite)
    if solution is None:
        return 0
    stamped = solution.stamp(overwrite)
    diagram._units_propagated = True
    return stamped


def recorded_signal_units(recorded_signals) -> Optional[dict]:
    """``{name: unit}`` for ``simulate``'s recorded signals (``None`` for
    a signal nothing determines a unit for).

    Propagation runs once per diagram, on the first call that needs it;
    a diagram that declares no unit costs one pass over its blocks, and
    later calls only read the recorded ports. Call
    :func:`propagate_diagram_units` again after changing units by hand.
    A unit mismatch does not stop the simulation: it is reported as a
    warning and the inferred units are left out.
    """
    if not recorded_signals:
        return None
    roots = {}
    for port in recorded_signals.values():
        system = getattr(port, "system", None)
        if system is not None:
            root = system.root
            roots[id(root)] = root
    for root in roots.values():
        if getattr(root, "_units_propagated", False):
            continue
        try:
            propagate_diagram_units(root)
        except UnitMismatchError as exc:
            import warnings

            warnings.warn(
                f"Signal units were not inferred for this run: {exc}",
                UserWarning,
                stacklevel=3,
            )
        root._units_propagated = True
    return {
        name: getattr(port, "units", None)
        for name, port in recorded_signals.items()
    }


class _UnitSolution:
    """Units the walker determined, keyed by ``id`` of leaf output ports."""

    def __init__(self, root, leaves, rules, params, feeds, units, origin):
        self.root = root
        self.leaves = leaves
        self.rules = rules
        self.params = params
        self.feeds = feeds
        self.units = units
        self.origin = origin

    def unit_of(self, port):
        return self.units.get(id(port))

    def input_unit(self, leaf, index):
        declared = getattr(leaf.input_ports[index], "units", None)
        if declared is not None:
            return declared
        src = self.feeds.get((leaf.system_id, index))
        return self.units.get(id(src)) if src is not None else None

    def stamp(self, overwrite: bool) -> int:
        count = 0
        for leaf in self.leaves:
            recompute = overwrite and leaf.system_id in self.rules
            for op in leaf.output_ports:
                count += _stamp(op, self.units.get(id(op)), recompute)
        from .diagram import Diagram

        if isinstance(self.root, Diagram):
            _stamp_exported_ports(self.root, self.feeds, overwrite)
        return count


def _stamp(port, unit, overwrite) -> int:
    """Set ``port.units`` to an inferred ``unit``, never over a unit the
    user set (unless ``overwrite``). Returns 1 if the unit changed."""
    current = getattr(port, "units", None)
    inferred_before = current is not None and current is getattr(
        port, "_inferred_units", None
    )
    if current is not None and not inferred_before and not overwrite:
        return 0
    if unit is None:
        if inferred_before:
            port.units = None
            port._inferred_units = None
            return 1
        return 0
    changed = current is None or not (current == unit)
    port.units = unit
    port._inferred_units = unit
    return int(changed)


def _declared_port_units(port, overwrite: bool):
    current = getattr(port, "units", None)
    if current is None or overwrite:
        return None
    if current is getattr(port, "_inferred_units", None):
        return None  # stamped by an earlier run: recomputed
    return current


def _same_quantity(a, b) -> bool:
    """Compatible, counting an affine unit (degC) and its difference unit
    (K) as one quantity: an integrated temperature rate lands on a state
    declared in degC."""
    if are_units_compatible(a, b):
        return True
    return (
        isinstance(a, Unit)
        and isinstance(b, Unit)
        and (_affine(a) or _affine(b))
        and a.dims == b.dims
        and a.currency == b.currency
        and a.scale == b.scale
    )


def _block_label(leaf) -> str:
    return f"{type(leaf).__name__} '{'.'.join(leaf.name_path)}'"


def _solve_units(root, *, overwrite: bool = False) -> Optional[_UnitSolution]:
    """Determine the unit of every leaf output port in ``root`` that its
    declared units, parameter units and block rules fix. ``None`` when
    nothing in ``root`` declares a unit."""
    from .diagram import Diagram
    from .system_base import SystemBase

    if isinstance(root, Diagram):
        leaves = list(_iter_leaves(root))
    elif isinstance(root, SystemBase):
        leaves = [root]
    else:
        return None

    rules = {}
    params = {}
    units = {}
    origin = {}  # id(port) -> where a derived unit was declared
    param_facts = []  # (output port, unit, "parameter x.initial_state")
    declares = False
    for leaf in leaves:
        cls_name = type(leaf).__name__
        rule = get_unit_rule(cls_name)
        if rule is not None:
            rules[leaf.system_id] = rule
        p = _block_params_for_units(leaf)
        params[leaf.system_id] = p
        for op in leaf.output_ports:
            u = _declared_port_units(op, overwrite and rule is not None)
            if u is not None:
                units[id(op)] = u
                declares = True
        if any(getattr(ip, "units", None) is not None for ip in leaf.input_ports):
            declares = True
        if p.get("gain_units") is not None:
            declares = True
        if leaf.output_ports:
            for name in _OUTPUT_UNIT_PARAMETERS.get(cls_name, ()):
                u = p.get(f"{name}_units")
                if u is not None:
                    path = ".".join(leaf.name_path)
                    param_facts.append(
                        (leaf.output_ports[0], u, f"parameter {path}.{name}")
                    )
                    declares = True
    if not declares:
        return None

    feeds = {}
    if isinstance(root, Diagram):
        from .flatten import leaf_connections

        feeds = {
            (in_sys.system_id, in_idx): out_sys.output_ports[out_idx]
            for (in_sys, in_idx), (out_sys, out_idx) in leaf_connections(root)
            if out_idx < len(out_sys.output_ports)
        }
    by_id = {leaf.system_id: leaf for leaf in leaves}
    readers = defaultdict(list)  # id(output port) -> reading leaves
    for (dst_id, _), src in feeds.items():
        if dst_id in by_id:
            readers[id(src)].append(by_id[dst_id])
    for sid in _rule_leaves_on_loops(rules, feeds):
        params[sid]["gain_is_free"] = True
    # A unit declared on the wire a gain drives (its own output port, or an
    # input it feeds) says what the gain does to its input.
    for leaf in leaves:
        if any(id(op) in units for op in leaf.output_ports):
            params[leaf.system_id]["gain_is_free"] = True
    for (dst_id, idx), src in feeds.items():
        dst = by_id.get(dst_id)
        if dst is not None and getattr(dst.input_ports[idx], "units", None) is not None:
            params[src.system.system_id]["gain_is_free"] = True

    fwd, inv = deque(), deque()
    queued_fwd, queued_inv = set(), set()

    def push(leaf):
        sid = leaf.system_id
        rule = rules.get(sid)
        if rule is None:
            return
        if sid not in queued_fwd:
            queued_fwd.add(sid)
            fwd.append(leaf)
        if getattr(rule, "inverse", None) is not None and sid not in queued_inv:
            queued_inv.add(sid)
            inv.append(leaf)

    def where(port) -> str:
        return origin.get(id(port)) or _port_label(port)

    def merge(port, unit, how, came_from):
        current = units.get(id(port))
        if current is None:
            units[id(port)] = unit
            origin[id(port)] = came_from
            push(port.system)
            for reader in readers.get(id(port), ()):
                push(reader)
            return
        if _same_quantity(current, unit):
            return
        held = (
            f" (declared at {origin[id(port)]})"
            if id(port) in origin
            else " (declared there)"
        )
        raise UnitMismatchError(
            f"Unit mismatch at {_port_label(port)}: it carries {current!r}{held} "
            f"but {how} gives it {unit!r} (declared at {came_from}).",
            system=port.system,
            port_index=port.index,
            port_direction="out",
        )

    def sources_of(leaf):
        return [feeds.get((leaf.system_id, i)) for i in range(len(leaf.input_ports))]

    def input_units(leaf, sources):
        out = []
        for ip, src in zip(leaf.input_ports, sources):
            declared = getattr(ip, "units", None)
            if declared is not None:
                out.append(declared)
            else:
                out.append(units.get(id(src)) if src is not None else None)
        return out

    def forward(leaf):
        sources = sources_of(leaf)
        ins = input_units(leaf, sources)
        typed = [u if isinstance(u, Unit) else None for u in ins]
        try:
            out = rules[leaf.system_id](typed, params[leaf.system_id])
        except UnitMismatchError as exc:
            raise _locate_mismatch(leaf, sources, ins, exc, origin) from None
        if out is None:
            return
        came_from = _block_label(leaf)
        for ip, src, u in zip(leaf.input_ports, sources, typed):
            if u is not None:
                declared_here = getattr(ip, "units", None) is not None
                came_from = _port_label(ip) if declared_here or src is None else where(src)
                break
        for op in leaf.output_ports:
            merge(op, out, _block_label(leaf), came_from)

    def backward(leaf):
        inverse = getattr(rules[leaf.system_id], "inverse", None)
        if inverse is None or not leaf.output_ports:
            return
        out_port = leaf.output_ports[0]
        out = units.get(id(out_port))
        if not isinstance(out, Unit):
            return
        sources = sources_of(leaf)
        typed = [
            u if isinstance(u, Unit) else None for u in input_units(leaf, sources)
        ]
        implied = inverse(out, typed, params[leaf.system_id]) or ()
        for ip, src, unit in zip(leaf.input_ports, sources, implied):
            if unit is None:
                continue
            how = f"{_block_label(leaf)} (for its input {ip.name})"
            declared = getattr(ip, "units", None)
            if isinstance(declared, Unit):
                if not _same_quantity(declared, unit):
                    raise UnitMismatchError(
                        f"Unit mismatch at {_port_label(ip)}: it declares "
                        f"{declared!r} but {_block_label(leaf)} needs {unit!r} "
                        f"there for its output {_port_label(out_port)} "
                        f"(declared at {where(out_port)}).",
                        system=leaf,
                        port_index=ip.index,
                        port_direction="in",
                    )
                continue
            if src is not None:
                merge(src, unit, how, where(out_port))

    # A declared input port fixes the unit of an undeclared port driving it.
    for leaf in leaves:
        for ip, src in zip(leaf.input_ports, sources_of(leaf)):
            declared = getattr(ip, "units", None)
            if isinstance(declared, Unit) and src is not None and id(src) not in units:
                merge(src, declared, f"input {_port_label(ip)}", _port_label(ip))
    for port, unit, came_from in param_facts:
        merge(port, unit, came_from, came_from)
    for leaf in leaves:
        push(leaf)

    # Forward to a fixed point after every backward step, so that two units
    # meeting at an Adder are reported there, naming both of its inputs.
    while True:
        while fwd:
            leaf = fwd.popleft()
            queued_fwd.discard(leaf.system_id)
            forward(leaf)
        if not inv:
            break
        leaf = inv.popleft()
        queued_inv.discard(leaf.system_id)
        backward(leaf)

    return _UnitSolution(root, leaves, rules, params, feeds, units, origin)


def _rule_leaves_on_loops(rules: dict, feeds: dict) -> set:
    """``system_id`` of every block with a rule that sits on a feedback
    loop made only of blocks with rules (Tarjan's strongly connected
    components on the leaf graph). A loop through a block with no rule
    (a plant, a controller) relates no units around it, so it does not
    count."""
    succ = defaultdict(set)
    for (dst_id, _), src in feeds.items():
        src_id = src.system.system_id
        if src_id in rules and dst_id in rules:
            succ[src_id].add(dst_id)
    index, low = {}, {}
    stack, on_stack = [], set()
    on_loops = set()
    counter = 0
    for start in rules:
        if start in index:
            continue
        index[start] = low[start] = counter
        counter += 1
        stack.append(start)
        on_stack.add(start)
        work = [(start, iter(succ[start]))]
        while work:
            node, children = work[-1]
            descended = False
            for child in children:
                if child not in index:
                    index[child] = low[child] = counter
                    counter += 1
                    stack.append(child)
                    on_stack.add(child)
                    work.append((child, iter(succ[child])))
                    descended = True
                    break
                if child in on_stack:
                    low[node] = min(low[node], index[child])
            if descended:
                continue
            work.pop()
            if work:
                parent = work[-1][0]
                low[parent] = min(low[parent], low[node])
            if low[node] == index[node]:
                component = []
                while True:
                    member = stack.pop()
                    on_stack.discard(member)
                    component.append(member)
                    if member == node:
                        break
                if len(component) > 1 or node in succ[node]:
                    on_loops.update(component)
    return on_loops


def _port_label(port) -> str:
    return f"{'.'.join(port.system.name_path)}.{port.name}"


def _locate_mismatch(leaf, sources, input_units, exc, declared_at=None):
    """Re-raise a rule's mismatch naming both conflicting input ports, the
    ports driving them and where each unit was declared, located on
    ``leaf``."""
    typed = [i for i, u in enumerate(input_units) if u is not None]
    first = typed[0] if typed else None
    other = next(
        (j for j in typed[1:] if not are_units_compatible(input_units[first], input_units[j])),
        None,
    )
    if first is None or other is None:
        return UnitMismatchError(str(exc.message or exc), system=leaf)

    def _side(i):
        ip = leaf.input_ports[i]
        src = sources[i]
        via = ""
        if src is not None:
            origin = (declared_at or {}).get(id(src))
            via = f" (from {_port_label(src)}" + (
                f", declared at {origin})" if origin else ")"
            )
        return f"{_port_label(ip)}{via} has units {resolve_unit(input_units[i])!r}"

    return UnitMismatchError(
        f"Unit mismatch at {type(leaf).__name__} '{'.'.join(leaf.name_path)}': "
        f"{_side(first)} but {_side(other)}",
        system=leaf,
        port_index=other,
        port_direction="in",
    )


def _stamp_exported_ports(diagram, feeds, overwrite):
    """Carry propagated units onto the exported ports of ``diagram`` and
    of every subsystem in it, so ``subsystem.output_ports[i].units`` reads
    what its inner port carries."""
    from .diagram import Diagram
    from .flatten import _resolve_input_locator, _resolve_output_locator

    for loc, idx in diagram._output_port_map.items():
        leaf, port_index = _resolve_output_locator(diagram, loc)
        unit = getattr(leaf.output_ports[port_index], "units", None)
        _stamp(diagram.output_ports[idx], unit, overwrite)
    for loc, idx in diagram._input_port_map.items():
        for leaf, port_index in _resolve_input_locator(diagram, loc):
            src = feeds.get((leaf.system_id, port_index))
            unit = getattr(src, "units", None)
            if unit is not None:
                _stamp(diagram.input_ports[idx], unit, overwrite)
    for node in diagram.nodes:
        if isinstance(node, Diagram):
            _stamp_exported_ports(node, feeds, overwrite)


def _iter_leaves(diagram):
    """Yield every leaf in ``diagram`` (recursively flattening nested
    sub-diagrams). Order follows the natural tree-traversal order."""
    # Lazy import.
    from .diagram import Diagram

    for node in diagram.nodes:
        if isinstance(node, Diagram):
            yield from _iter_leaves(node)
        else:
            yield node


def _block_params_for_units(block) -> dict:
    """Return what the unit rules consult about ``block``: the unit
    declared on each of its parameters, as ``"<name>_units"`` (a Gain's
    ``gain`` in N/m gives ``gain_units``); a ``gain_units`` attribute set
    on the block, which wins over its parameter; and a Product's
    ``operators``. Empty when the block declares none of these.
    """
    from .parameter import Parameter, parameter_units

    out: dict = {}
    for name, param in block.parameters.items():
        units = parameter_units(param)
        if units is not None:
            out[f"{name}_units"] = units
    gain_units = getattr(block, "gain_units", None)
    if gain_units is not None:
        out["gain_units"] = gain_units
    operators = Parameter.unwrap(block.static_parameters.get("operators"))
    if isinstance(operators, str):
        out["operators"] = operators
    return out
