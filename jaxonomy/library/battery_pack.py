# SPDX-License-Identifier: MIT

from __future__ import annotations
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from ..framework import LeafSystem, DependencyTicket, parameters
from ..framework.error import BlockParameterError
from ..backend import numpy_api as npa
from .battery_cell import Ah_to_As, BatteryCell

if TYPE_CHECKING:
    from ..backend.typing import Array


__all__ = ["BatteryPack"]

# BatteryCell's two current filters, x' = A x + B u, y = C x: the polarization
# current (time constant 20 s) and the loop-breaking current (0.1 s).
_CURRENT_FILTER = BatteryCell.FirstOrderFilter(-0.05, 1.0, 0.05)
_LB_FILTER = BatteryCell.FirstOrderFilter(-10.0, 1.0, 10.0)
_CHG_MODE_Q_GAIN = 0.1


def _lognormal_factor(spread: float, draw: np.ndarray) -> np.ndarray:
    """Unit-mean lognormal factors with relative standard deviation ``spread``,
    from standard normal ``draw``; exactly 1 when ``spread`` is 0."""
    sigma2 = np.log1p(spread**2)
    return np.exp(np.sqrt(sigma2) * draw - 0.5 * sigma2)


class BatteryPack(LeafSystem):
    """A pack of ``n_parallel`` strings of ``n_series`` Li-ion cells.

    Every cell follows `BatteryCell`'s equations (Tremblay and Dessaint, 2009)
    with its own state of charge, capacity and resistance; cell ``[i, j]`` is
    the i-th cell of string ``j``. A pack of one string with no spread is
    ``n_series`` BatteryCells in series: its voltage is ``n_series`` times the
    cell's and each cell's SOC is the cell's.

    Current split: string ``j`` has open-circuit voltage ``E_j`` (the sum of its
    cells' voltages without the resistive drop) and resistance ``R_j`` (the sum
    of its cells' ``R``). With ``g_j = 1 / R_j`` and ``G = sum_j g_j``, the strings
    share the pack current ``I`` so that their terminal voltages are equal,
    ``V = (sum_j g_j E_j - I) / G`` and ``I_j = g_j (E_j - V)``, evaluated as
    ``I_j = (g_j / G) I + g_j (E_j - Ē)`` with ``Ē = sum_k (g_k / G) E_k``: the
    string currents sum to ``I`` (to rounding) and no algebraic loop is solved.
    With one string the string current is the pack current.

    Filtered currents: BatteryCell filters its current twice, into the
    polarization current ``i*`` and the loop-breaking current that sets the
    resistive drop at its voltage output. Here each string has one pair of
    filters driven by its string current: cells in series carry the same
    current and the filters are linear with zero initial state, so one pair per
    string is what every cell of the string would hold. The split above uses
    the instantaneous resistive drop; the voltage output keeps BatteryCell's
    loop-breaking form, as the conductance-weighted mean of the string voltages,
    each the sum of its cells' BatteryCell voltages at the filtered string
    current. So the voltage output does not depend on the input directly, as
    for BatteryCell.

    Spread: cell capacities are ``Q * f`` and resistances ``R * h``, with ``f``
    and ``h`` unit-mean lognormal factors of relative standard deviation
    ``capacity_spread`` and ``resistance_spread`` (``exp(σ z - σ²/2)``,
    ``σ² = ln(1 + spread²)``), so every cell is positive. ``z`` is one draw of
    shape ``(2, n_series, n_parallel)`` from ``numpy.random.default_rng(seed)``,
    capacity first, so capacity and resistance are independent and the same
    seed gives the same pack. `cell_capacity` and `cell_resistance` give the
    result.

    As in BatteryCell, each SOC is held within [0, 1]. The model's open-circuit
    voltage falls without bound as a cell nears empty, so the current split of
    a parallel pack is defined only while every cell holds charge.

    Input ports:
        (0) The pack current (A). Positive is discharge.

    Output ports:
        (0) ``voltage``: the pack terminal voltage (V).
        (1) ``soc``: each cell's state of charge, shape (n_series, n_parallel).
        (2) ``string_current``: the current through each string (A), shape
            (n_parallel,). It depends on the input directly.

    Parameters:
        n_series: cells in series in each string.
        n_parallel: strings in parallel.
        E0, K, Q, R, A, B: each cell's BatteryCell parameters. Each is a scalar
            or an array that broadcasts to (n_series, n_parallel); ``Q`` and
            ``R`` are the nominal values the spread multiplies.
        tau: accepted for parity with BatteryCell, which does not use it
            either: the polarization current's time constant is 20 s.
        initial_SOC: the initial state of charge, a scalar or an array that
            broadcasts to (n_series, n_parallel).
        capacity_spread: relative standard deviation of the cell capacities.
        resistance_spread: relative standard deviation of the cell resistances.
        seed: seed of the spread draw.
    """

    class PackStateType(NamedTuple):
        soc: Array  # (n_series, n_parallel)
        i_star: Array  # (n_parallel,)
        i_lb: Array  # (n_parallel,)

    @parameters(
        dynamic=["E0", "K", "Q", "R", "tau", "A", "B"],
        static=[
            "n_series",
            "n_parallel",
            "initial_SOC",
            "capacity_spread",
            "resistance_spread",
            "seed",
        ],
    )
    def __init__(
        self,
        n_series: int,
        n_parallel: int,
        E0: float = 3.366,
        K: float = 0.0076,
        Q: float = 2.3,
        R: float = 0.01,
        tau: float = 30.0,
        A: float = 0.26422,
        B: float = 26.5487,
        initial_SOC: float = 1.0,
        capacity_spread: float = 0.0,
        resistance_spread: float = 0.0,
        seed: int = 0,
        **kwargs,
    ):
        super().__init__(**kwargs)

        self.n_series = self._count("n_series", n_series)
        self.n_parallel = self._count("n_parallel", n_parallel)
        shape = (self.n_series, self.n_parallel)
        for name, value in (
            ("E0", E0), ("K", K), ("Q", Q), ("R", R), ("A", A), ("B", B),
            ("initial_SOC", initial_SOC),
        ):
            self._check_broadcasts(name, value, shape)

        draw = np.random.default_rng(int(seed)).standard_normal((2, *shape))
        self._capacity_factor = _lognormal_factor(
            self._spread("capacity_spread", capacity_spread), draw[0]
        )
        self._resistance_factor = _lognormal_factor(
            self._spread("resistance_spread", resistance_spread), draw[1]
        )

        self.declare_input_port()  # Pack current

        self.declare_output_port(
            self._voltage_output,
            prerequisites_of_calc=[DependencyTicket.xc],
            requires_inputs=False,
            name="voltage",
        )
        self.declare_output_port(
            self._soc_output,
            prerequisites_of_calc=[DependencyTicket.xc],
            requires_inputs=False,
            name="soc",
        )
        self.declare_output_port(
            self._string_current_output,
            prerequisites_of_calc=[DependencyTicket.xc, DependencyTicket.u],
            requires_inputs=True,
            name="string_current",
        )

    def _count(self, name, value) -> int:
        if np.ndim(value) != 0 or float(value) != int(value) or int(value) < 1:
            raise BlockParameterError(
                message=(
                    f"BatteryPack block {self.name!r} requires {name} to be a "
                    f"positive whole number; got {value!r}."
                ),
                parameter_name=name,
            )
        return int(value)

    def _spread(self, name, value) -> float:
        if np.ndim(value) != 0 or not (0.0 <= float(value) < np.inf):
            raise BlockParameterError(
                message=(
                    f"BatteryPack block {self.name!r} requires {name} to be a "
                    f"non-negative relative standard deviation; got {value!r}."
                ),
                parameter_name=name,
            )
        return float(value)

    def _check_broadcasts(self, name, value, shape):
        try:
            fits = np.broadcast_shapes(np.shape(value), shape) == shape
        except ValueError:
            fits = False
        if not fits:
            raise BlockParameterError(
                message=(
                    f"BatteryPack block {self.name!r} requires {name} to be a "
                    f"scalar or to broadcast to (n_series, n_parallel) = {shape}; "
                    f"got shape {np.shape(value)}."
                ),
                parameter_name=name,
            )

    @property
    def cell_capacity(self) -> np.ndarray:
        """Each cell's capacity (Ah), shape (n_series, n_parallel)."""
        return np.asarray(self.dynamic_parameters["Q"].get()) * self._capacity_factor

    @property
    def cell_resistance(self) -> np.ndarray:
        """Each cell's internal resistance (Ohms), shape (n_series, n_parallel)."""
        return np.asarray(self.dynamic_parameters["R"].get()) * self._resistance_factor

    def initialize(self, initial_SOC, **_parameters):
        shape = (self.n_series, self.n_parallel)
        initial_state = self.PackStateType(
            soc=npa.zeros(shape) + initial_SOC,
            i_star=npa.zeros(self.n_parallel),  # Filtered string currents
            i_lb=npa.zeros(self.n_parallel),  # Filtered for loop-breaking
        )
        self.declare_continuous_state(
            default_value=initial_state,
            as_array=False,
            ode=self._ode,
        )

    def _cells(self, parameters):
        """Each cell's capacity and resistance."""
        Q = parameters["Q"] * self._capacity_factor
        R = parameters["R"] * self._resistance_factor
        return Q, R

    def _cell_terms(self, xc, Q, parameters):
        """BatteryCell's voltage terms for every cell: the polarization, the
        exponential zone and the dynamic polarization."""
        K = parameters["K"]
        A = parameters["A"]
        B = parameters["B"]

        i_star = _CURRENT_FILTER.C * xc.i_star  # one per string

        soc = npa.clip(xc.soc, 0.0, 1.0)
        i_int = Q * (1 - soc)

        vdyn_den = npa.where(i_star >= 0, Q - i_int, i_int + _CHG_MODE_Q_GAIN * Q)
        vdyn = i_star * K * Q / vdyn_den

        polarization = i_int * K * Q / (Q - i_int)
        exponential = A * npa.exp(-B * i_int)
        return polarization, exponential, vdyn

    def _string_currents(self, xc, current, parameters) -> Array:
        if self.n_parallel == 1:
            return npa.reshape(current, (1,))
        Q, R = self._cells(parameters)
        polarization, exponential, vdyn = self._cell_terms(xc, Q, parameters)
        emf = npa.sum(parameters["E0"] - polarization + exponential - vdyn, axis=0)
        g = 1.0 / npa.sum(R, axis=0)
        w = g / npa.sum(g)
        return w * current + g * (emf - npa.sum(w * emf))

    def _ode(self, _time, state, *inputs, **parameters) -> PackStateType:
        xc = state.continuous_state
        Q, _ = self._cells(parameters)

        (u,) = inputs
        i_string = self._string_currents(xc, u, parameters)

        soc_der_unsat = -i_string / (Q * Ah_to_As)

        # SoC must be between 0 and 1
        llim_violation = (xc.soc <= 0.0) & (soc_der_unsat < 0.0)
        ulim_violation = (xc.soc >= 1.0) & (soc_der_unsat > 0.0)
        soc_der = npa.where(llim_violation | ulim_violation, 0.0, soc_der_unsat)

        i_star_der = _CURRENT_FILTER.A * xc.i_star + _CURRENT_FILTER.B * i_string
        i_lb_der = _LB_FILTER.A * xc.i_lb + _LB_FILTER.B * i_string

        return self.PackStateType(soc=soc_der, i_star=i_star_der, i_lb=i_lb_der)

    def _voltage_output(self, _time, state, *_inputs, **parameters) -> Array:
        E0 = parameters["E0"]
        xc = state.continuous_state
        Q, R = self._cells(parameters)
        polarization, exponential, vdyn = self._cell_terms(xc, Q, parameters)

        # Loop-breaking current, one per string
        i_lb = _LB_FILTER.C * xc.i_lb

        vbatt_ulim = 2 * E0  # Reasonable upper limit on cell voltage
        vbatt_presat = E0 - R * i_lb - polarization + exponential - vdyn
        v_string = npa.sum(npa.clip(vbatt_presat, 0.0, vbatt_ulim), axis=0)

        g = 1.0 / npa.sum(R, axis=0)
        return npa.sum(g / npa.sum(g) * v_string)

    def _soc_output(self, _time, state, *_inputs, **_parameters) -> Array:
        return state.continuous_state.soc

    def _string_current_output(self, _time, state, *inputs, **parameters) -> Array:
        (u,) = inputs
        return self._string_currents(state.continuous_state, u, parameters)
