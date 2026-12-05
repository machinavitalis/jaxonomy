# SPDX-License-Identifier: MIT

from typing import TYPE_CHECKING
from numbers import Number
from jaxonomy.lazy_loader import LazyLoader
from .base import (
    SymKind,
    EqnKind,
)
from .component_base import ComponentBase
from ..error import AcausalModelError
from jaxonomy.backend import numpy_api as npa
from jaxonomy.backend.typing import ArrayLike

if TYPE_CHECKING:
    import sympy as sp
else:
    sp = LazyLoader("sp", globals(), "sympy")

"""
Discussion on the design of the electrical components relative to Modelica Standard Library (MLS).

MSL Pin.mo defines the I(flow), and V(potential). We do the similar in ElecPort, but the symbols are passed in from
the component, to the port, so we get I1, I2, V1, V2.

MSL TwoPin.mo and OnePort.mo define the component I and V symbols. We do similar, but define V in ElecTwoPin,
and use the I1 from component for I.

In this way, the Resistor and Capacitor end up with essentially an analogous set of symbols, and
an equivalent set of equations relative to the MSL components.

Elecdtrical Domain variables:
flow:Units = current:Amps
potential:Units = voltage:Volts
"""


class ElecTwoPin(ComponentBase):
    """Partial component class for an electrical component with two
    pins, or two electrical terminals.
    """

    def __init__(
        self,
        ev,
        name,
        p1="p",
        p2="n",
        V_ic=None,
        V_ic_fixed=False,
        I_ic=None,
        I_ic_fixed=False,
    ):
        super().__init__()
        self.Vp, self.Ip = self.declare_electrical_port(
            ev, p1, I_ic=I_ic, I_ic_fixed=I_ic_fixed
        )
        self.Vn, self.In = self.declare_electrical_port(ev, p2)
        self.V = self.declare_symbol(
            ev, "V", name, kind=SymKind.var, ic=V_ic, ic_fixed=V_ic_fixed
        )

        self.add_eqs(
            [
                sp.Eq(self.Vp.s - self.Vn.s, self.V.s),
                sp.Eq(0, self.Ip.s + self.In.s),
            ]
        )
        # This defines that, in the WebApp, p1 is on the left and p2 on the right of the block.
        self.port_idx_to_name = {-1: p1, 1: p2}


class Battery(ElecTwoPin):
    """
    Component modeling battery cell using an Equivalent Circuit Model (ECM).
    The governing equations are:
        1. Vt = OCV(SOC) - I*R - Up(I), where:
            I is the current
            Vt is terminal voltage
            Up is polarization voltage
            OCV is open circuit voltage, a lookup table of SOC
            R is the internal resistance
        2. d(Up)/dt = I/Cp - Up/(Rp*Cp).
            Cp is the capacitance of the RC pair forming the polarization voltage.
            Rp is the resistance of the RC pair.
        3. d(SOC)dt = I/(AH*3600), this is known as "Coulomb Counting".
            AH is the Amp-Hours of the cell.

    Temperature effects are presently neglected. Or put another way, this only models the cell at one fixed
    temperature.
    OCV hysteresis observed in some Lithium chemistries, most commonly LiFePO4, is not yet modeled.
    SOC is not bounded: it runs below 0 and above 1, and the OCV table holds its end values.

    The RC pair starts relaxed (Up = 0 V). Set initial_soc_fixed=True unless the rest of the
    network is meant to determine the initial SOC: with it False and nothing else fixing a
    start, the compiler may hold the terminal voltage at open circuit and move SOC instead
    (AcausalSystem.chosen_starts names what it held).

    Args
        AH (float):
            the Amp-Hours capacity of the cell.
        OCV_soc (array):
            The SOC break points of the OCV lookup table.
        OCV_volts (array):
            The voltage points of the OCV lookup table.
        R,Rp,Cp (float, array):
            These can be provided as either scalars, or an arrays. If as arrays,
            then their values are lookup tables of SOC, and SOC_v must be provided.
            See equations above for definitions of symbols.
        SOC_v (array):
            SOC break point for parameter lookup tables. See above.
        initial_soc (float):
            The initial value of the SOC state.
        iniital_soc_fixed (bool):
            Whether the initial_soc condition is fixed or not.
        enable_<some>_port (bool):
            whether to expose a causal port that outputs <some> variable which can be used
            for control or debugging.
    """

    def __init__(
        self,
        ev,
        name=None,
        AH=1.0,
        OCV_soc=[0.0, 1.0],
        OCV_volts=[10.0, 15.0],
        R=0.01,
        Rp=1e-6,
        Cp=1e-6,
        SOC_v=None,
        initial_soc=0.5,
        initial_soc_fixed=False,
        enable_soc_port=False,
        enable_Up_port=False,
        enable_ocv_port=False,
    ):
        self.name = self.__class__.__name__ if name is None else name
        V_ic = npa.interp(initial_soc, npa.array(OCV_soc), npa.array(OCV_volts))
        super().__init__(ev, self.name, V_ic=V_ic, I_ic=0.0)

        # declare symbols for the state variables
        SOC = self.declare_symbol(
            ev,
            "SOC",
            self.name,
            kind=SymKind.var,
            ic=initial_soc,
            ic_fixed=initial_soc_fixed,
        )
        dSOC = self.declare_symbol(
            ev,
            "dSOC",
            self.name,
            kind=SymKind.var,
            int_sym=SOC,
            ic=0.0,
        )
        SOC.der_sym = dSOC
        Up_ = self.declare_symbol(
            ev,
            "Up_",
            self.name,
            kind=SymKind.var,
            # The RC pair starts relaxed. Left free, the compiler may hold the
            # terminal voltage's open-circuit guess and solve this from it.
            ic=0.0,
            ic_fixed=True,
        )
        dUp = self.declare_symbol(
            ev,
            "dUp",
            self.name,
            kind=SymKind.var,
            int_sym=Up_,
            ic=0.0,  # assign string IC of 0.0
            ic_fixed=False,
        )
        Up_.der_sym = dUp

        # declare symbols for the paramsters
        AH = self.declare_symbol(
            ev,
            "AH",
            self.name,
            kind=SymKind.param,
            val=AH,
            validator=lambda AH: AH > 0.0,
            invalid_msg=f"Component {self.__class__.__name__} {self.name} must have AH>0",
        )
        OCV_lut = self.declare_1D_lookup_table(
            ev, SOC.s, "OCV_soc", OCV_soc, "OCV_volts", OCV_volts, "OCV_lut"
        )

        scalar_types = (Number, ArrayLike)
        R_is_scalar = isinstance(R, scalar_types)
        Rp_is_scalar = isinstance(Rp, scalar_types)
        Cp_is_scalar = isinstance(Cp, scalar_types)
        params_are_scalars = [R_is_scalar, Rp_is_scalar, Cp_is_scalar]
        if any(params_are_scalars) and not all(params_are_scalars):
            raise AcausalModelError(
                message=f"Component {self.__class__.__name__} must have R,Rp,Cp all scalars, or all arrays."
            )
        if all(params_are_scalars):
            # declare the scalar symbols for the params
            R = self.declare_symbol(
                ev,
                "R",
                self.name,
                kind=SymKind.param,
                val=R,
                validator=lambda R: R > 0.0,
                invalid_msg=f"Component {self.__class__.__name__} {self.name} must have R>0",
            )
            Rp = self.declare_symbol(
                ev,
                "Rp",
                self.name,
                kind=SymKind.param,
                val=Rp,
                validator=lambda Rp: Rp > 0.0,
                invalid_msg=f"Component {self.__class__.__name__} {self.name} must have Rp>0",
            )
            Cp = self.declare_symbol(
                ev,
                "Cp",
                self.name,
                kind=SymKind.param,
                val=Cp,
                validator=lambda Cp: Cp > 0.0,
                invalid_msg=f"Component {self.__class__.__name__} {self.name} must have Cp>0",
            )
        else:
            # declare lookup tables for R,Rp, and Cp
            if not len(R) == len(Rp) == len(Cp) == len(SOC_v):
                raise AcausalModelError(
                    message=f"Component {self.__class__.__name__} must have R,Rp,Cp,SOC_v arrays all be same length."
                )

            R = self.declare_1D_lookup_table(
                ev, SOC.s, "SOC_v", SOC_v, "R_v", R, "R_lut"
            )
            Rp = self.declare_1D_lookup_table(
                ev, SOC.s, "SOC_v", SOC_v, "Rp_v", Rp, "Rp_lut"
            )
            Cp = self.declare_1D_lookup_table(
                ev, SOC.s, "SOC_v", SOC_v, "Cp_v", Cp, "Cp_lut"
            )

        self.add_eqs(
            [
                sp.Eq(dSOC.s, self.Ip.s / AH.s / 3600),  # eqn 3
                sp.Eq(
                    self.V.s,
                    OCV_lut.s + R.s * self.Ip.s + Up_.s,
                ),  # eqn 1
                sp.Eq(dUp.s, self.Ip.s / Cp.s - Up_.s / (Rp.s * Cp.s)),  # eqn 2
            ]
        )

        if enable_soc_port:
            soc = self.declare_symbol(ev, "soc", self.name, kind=SymKind.outp)
            self.declare_equation(sp.Eq(soc.s, SOC.s), kind=EqnKind.outp)
        if enable_Up_port:
            Up = self.declare_symbol(ev, "Up", self.name, kind=SymKind.outp)
            self.declare_equation(sp.Eq(Up_.s, Up.s), kind=EqnKind.outp)
        if enable_ocv_port:
            ocv = self.declare_symbol(ev, "ocv", self.name, kind=SymKind.outp)
            self.declare_equation(sp.Eq(ocv.s, OCV_lut.s), kind=EqnKind.outp)


class Diode(ElecTwoPin):
    """Shockley diode with a parallel leakage resistance.

    https://en.wikipedia.org/wiki/Shockley_diode_equation

    Characteristic (Shockley exponential with a limited exp)::

        i_d   = Ids * (limexp(V / Vt) - 1)
        i_pin = i_d + V / Rp

    Args:
        Ids (number): Saturation current in amps (> 0).
        Rp (number): Parallel leakage resistance in ohms (> 0).
        Vt (number): Thermal voltage in volts (> 0).

    Numerics (T-134):
        ``limexp`` is a SPICE-``pnjlim``-style limited exponential: it equals
        the exact ``exp(x)`` below a breakpoint ``x_max=40`` (V < 40·Vt = 1.6 V
        at the default Vt) and continues as the C¹ tangent line
        ``exp(x_max)·(1 + (x − x_max))`` above it. This keeps ``i_d`` *finite*
        in deep forward bias instead of overflowing float64 (the raw
        ``exp(V/Vt)`` hits ``inf`` at V≳28.4 V), with **no** change to behaviour
        in the normal operating range (a physical diode sits well below 1.6 V).

        Note this only hardens against overflow/NaN. The diode is still a *stiff*
        device: a hard-switching AC rectifier (e.g. a sine source through a small
        series resistor into a capacitor) forces the integrator into very small
        steps around each forward/reverse transition (the capacitor charges so
        conduction narrows to brief peak spikes).

        **Multi-cycle recipe (T-134)**: use ``ode_solver_method="bdf"`` AND cap
        the step with ``max_minor_step_size`` below the switching-transition
        width — around 1/300 of the source period works for the reference
        rectifier (e.g. ``3e-4`` s at 10 Hz), completing a 100-cycle run in
        ~1 s wall-clock. Without the cap, BDF's error controller can *accept*
        a step that leaps across a conduction transition, driving the state
        unphysical and ending the run with a non-finite state (the solver
        terminates rather than hangs; transiently failed steps retry at
        half-step before terminating).
    """

    def __init__(self, ev, name=None, Ids=1e-6, Rp=1e8, Vt=0.04):
        self.name = self.__class__.__name__ if name is None else name
        super().__init__(ev, self.name)
        Ids = self.declare_symbol(
            ev,
            "Ids",
            self.name,
            kind=SymKind.param,
            val=Ids,
            validator=lambda Ids: Ids > 0.0,
            invalid_msg=f"Component {self.__class__.__name__} {self.name} must have Ids>0",
        )
        Rp = self.declare_symbol(
            ev,
            "Rp",
            self.name,
            kind=SymKind.param,
            val=Rp,
            validator=lambda Rp: Rp > 0.0,
            invalid_msg=f"Component {self.__class__.__name__} {self.name} must have Rp>0",
        )
        Vt = self.declare_symbol(
            ev,
            "Vt",
            self.name,
            kind=SymKind.param,
            val=Vt,
            validator=lambda Vt: Vt > 0.0,
            invalid_msg=f"Component {self.__class__.__name__} {self.name} must have Vt>0",
        )
        id_ = self.declare_symbol(ev, "id", self.name, kind=SymKind.var)
        # T-134: limited (C¹) exponential to tame the Shockley stiffness. The
        # raw exp(V/Vt) is unbounded — under an AC drive the solver's Newton
        # iterates overshoot into deep forward bias where exp overflows float64
        # (V≳28V) / is catastrophically stiff, and the simulation hangs. Replace
        # it with a SPICE-`pnjlim`-style limited exponential: exact below the
        # breakpoint x_max, and a tangent-line continuation above it so the
        # current stays finite and grows only linearly in deep forward bias.
        # The continuation is C¹ (value and slope match exp(x_max) at x_max), so
        # the Newton Jacobian stays smooth. x_max=40 ⇒ exact for V<40·Vt (1.6 V
        # at the default Vt=0.04), well above any physical forward drop.
        x = self.V.s / Vt.s
        x_max = 40.0
        exp_lim = sp.Piecewise(
            (sp.exp(x_max) * (1.0 + (x - x_max)), x > x_max),
            (sp.exp(x), True),
        )
        self.add_eqs(
            [
                sp.Eq(id_.s, Ids.s * (exp_lim - 1.0)),
                sp.Eq(self.Ip.s, id_.s + self.V.s / Rp.s),
            ]
        )


class Capacitor(ElecTwoPin):
    """
    Ideal capacitor in electrical domain. The characteristic equation is:
    Derivative(v(t)) = i(t)*C, where C is the capacitance in Farads.

    Args:
        C (number):
            Capacitance in Farads.
        initial_voltage (number):
            Initial voltage of the capacitor.
    """

    def __init__(
        self, ev, name=None, C=1.0, initial_voltage=0.0, initial_voltage_fixed=False
    ):
        self.name = self.__class__.__name__ if name is None else name
        super().__init__(
            ev, self.name, V_ic=initial_voltage, V_ic_fixed=initial_voltage_fixed
        )
        C = self.declare_symbol(
            ev,
            "C",
            self.name,
            kind=SymKind.param,
            val=C,
            validator=lambda C: C > 0.0,
            invalid_msg=f"Component {self.__class__.__name__} {self.name} must have C>0",
        )
        dV = self.declare_symbol(
            ev,
            "dV",
            self.name,
            kind=SymKind.var,
            int_sym=self.V,
            ic=0.0,
        )
        self.V.der_sym = dV
        self.add_eqs([sp.Eq(self.Ip.s, C.s * dV.s)])


class CurrentSensor(ElecTwoPin):
    """
    Ideal current sensor in electrical domain.
    """

    def __init__(self, ev, name=None):
        self.name = self.__class__.__name__ if name is None else name
        super().__init__(ev, self.name)
        i = self.declare_symbol(ev, "i", self.name, kind=SymKind.outp)
        # the current output is the current at either pin. chose Ip.s at pin 'p'
        # for sign convention. Use declare_equation() so we can set the EqnKind
        # as 'output'.
        self.declare_equation(sp.Eq(i.s, self.Ip.s), kind=EqnKind.outp)
        # current sensor has no effect on the system. it is inline, but has not
        # voltage across it, this is the 'ideal' part.
        self.declare_equation(sp.Eq(self.Vp.s, self.Vn.s))


class CurrentSource(ElecTwoPin):
    """
    Ideal current source in electrical domain.

    Uses the Modelica passive-sign convention: ``i`` is the current flowing
    **into** the positive pin ``cs.p`` from the external circuit.  To drive
    conventional current **out** of ``cs.p`` (i.e., to inject current into a
    node connected to ``cs.p``), pass a **negative** value of ``i``.

    Example — inject 2 A into a parallel R‖C load::

        cs = CurrentSource(ev, name="cs", i=-2.0)   # drives 2 A into node
    """

    def __init__(
        self,
        ev,
        name=None,
        i=1.0,  # noqa
        enable_current_port=False,
    ):
        # NOTE: CurrentSource uses the Modelica passive-sign convention.
        # Eq(self.Ip.s, i.s) sets the current flowing INTO cs.p equal to i.
        # A positive i means the source *draws* i amps from cs.p; use i < 0
        # to *supply* current to the node at cs.p.  As with any current source,
        # the voltage across it is determined by the rest of the circuit — a
        # closed loop with at least one resistive element and a Ground reference
        # is required for a structurally determined voltage.

        self.name = self.__class__.__name__ if name is None else name
        super().__init__(ev, self.name)

        if enable_current_port:
            i = self.declare_symbol(ev, "i", self.name, kind=SymKind.inp, val=i)
        else:
            i = self.declare_symbol(ev, "i", self.name, kind=SymKind.param, val=i)

        self.add_eqs([sp.Eq(self.Ip.s, i.s)])


class Ground(ComponentBase):
    """
    *ground* reference in electrical domain.

    Note: the only 'single' pin component in electrical domain.
    """

    def __init__(self, ev, name=None):
        super().__init__()
        self.name = self.__class__.__name__ if name is None else name
        v, i = self.declare_electrical_port(ev, "p")
        self.add_eqs([sp.Eq(0, v.s)])
        self.port_idx_to_name = {-1: "p"}


class IdealDiode(ElecTwoPin):
    """
    Ideal diode in electrical domain. Similar to Modelica IdealDiode.

    Args:
        Vknee (number):
            Knee voltage in volts.
        Ron (number):
            Resistance in forward bias.
        Roff (number):
            Resistance in reverse bias.
    """

    def __init__(self, ev, name=None, Vknee=0.7, Ron=1e-6, Roff=1e9):
        self.name = self.__class__.__name__ if name is None else name
        super().__init__(ev, self.name)
        Vknee = self.declare_symbol(
            ev,
            "Vknee",
            self.name,
            kind=SymKind.param,
            val=Vknee,
            validator=lambda Vknee: Vknee > 0.0,
            invalid_msg=f"Component {self.__class__.__name__} {self.name} must have Vknee>0",
        )
        Ron = self.declare_symbol(
            ev,
            "Ron",
            self.name,
            kind=SymKind.param,
            val=Ron,
            validator=lambda Ron: Ron > 0.0,
            invalid_msg=f"Component {self.__class__.__name__} {self.name} must have Ron>0",
        )
        Roff = self.declare_symbol(
            ev,
            "Roff",
            self.name,
            kind=SymKind.param,
            val=Roff,
            validator=lambda Roff: Roff > 0.0,
            invalid_msg=f"Component {self.__class__.__name__} {self.name} must have Roff>0",
        )
        s = self.declare_symbol(ev, "s", self.name, kind=SymKind.var)
        Vcond = self.declare_conditional(
            ev,
            s.s < 0.0,
            1.0,
            Ron.s,
            cond_name="Vcond",
        )

        Icond = self.declare_conditional(
            ev,
            s.s < 0.0,
            1.0 / Roff.s,
            1.0,
            cond_name="Icond",
        )

        self.add_eqs(
            [
                sp.Eq(self.V.s, s.s * Vcond.s + Vknee.s),
                sp.Eq(self.Ip.s, s.s * Icond.s + Vknee.s / Roff.s),
            ]
        )


class IdealMotor(ComponentBase):
    """
    Ideal 4-quadrant motor with inertia, but no visous losses. The governing equations:
        trq = Kt*I
        backEMF = Ke*w
        V - backEMF = I*R
        heatflow = I*I*R

    Note on efficiency. In this simple case, power loss is I*I*R,
    but this is not explicitly computed, unless the heat_port is enabled.
    Because there are no electro-magnetic losses, this means mech power and
    BackEMF power are equal. Some algebra shows that Kt=Ke; therfore the
    component has only K as a parameter.

    Note on sign convention. I1 is used everywhere, to maintain consistent
    sign of the current in the equations.
    BackEFM and rotation velocity always have the same sign.
    Current and Torque always have the same sign.

    Args:
        R (number):
            Armateur resistance in Ohms.
        K (number):
            Torque constant with unit Nm/Amp, and Back ElectrocMotive Force
            (backEMF) constant with units Volts/(rad/s).
        L (number):
            Armateur inductance in Henry.
        J (number):
            Armateur inertia in Kg*m^2.
        enable_heat_port (bool):
            When true, exposes a thermal port which acts as a heatflow source.
        initial_angle (number):
            Initial angle of the armateur.
        initial_velocity (number):
            Initial velocity of the armateur.
    """

    def __init__(
        self,
        ev,
        name=None,
        R=1.0,
        K=1.0,
        L=1e-6,
        J=1.0,
        initial_velocity=0.0,
        initial_velocity_fixed=False,
        initial_angle=0.0,
        initial_angle_fixed=False,
        initial_current=0.0,
        initial_current_fixed=False,
        enable_heat_port=False,
    ):
        self.name = self.__class__.__name__ if name is None else name
        super().__init__()

        Vp, Ip = self.declare_electrical_port(
            ev,
            "pos",
            I_ic=initial_current,
            I_ic_fixed=initial_current_fixed,
        )
        Vn, In = self.declare_electrical_port(ev, "neg")
        trq, ang, w, alpha = self.declare_rotational_port(
            ev,
            "shaft",
            w_ic=initial_velocity,
            w_ic_fixed=initial_velocity_fixed,
            ang_ic=initial_angle,
            ang_ic_fixed=initial_angle_fixed,
        )
        self.port_idx_to_name = {-1: "pos", -2: "neg", 1: "shaft"}

        R = self.declare_symbol(
            ev,
            "R",
            self.name,
            kind=SymKind.param,
            val=R,
            validator=lambda R: R > 0.0,
            invalid_msg=f"Component {self.__class__.__name__} {self.name} must have R>0",
        )
        K = self.declare_symbol(
            ev,
            "K",
            self.name,
            kind=SymKind.param,
            val=K,
            validator=lambda K: K > 0.0,
            invalid_msg=f"Component {self.__class__.__name__} {self.name} must have K>0",
        )
        L = self.declare_symbol(
            ev,
            "L",
            self.name,
            kind=SymKind.param,
            val=L,
            validator=lambda L: L > 0.0,
            invalid_msg=f"Component {self.__class__.__name__} {self.name} must have L>0",
        )
        J = self.declare_symbol(
            ev,
            "J",
            self.name,
            kind=SymKind.param,
            val=J,
            validator=lambda J: J > 0.0,
            invalid_msg=f"Component {self.__class__.__name__} {self.name} must have J>0",
        )
        backEMF = self.declare_symbol(
            ev, "backEMF", self.name, kind=SymKind.var, ic=0.0
        )
        dI = self.declare_symbol(
            ev, "dI", self.name, kind=SymKind.var, int_sym=Ip, ic=0.0
        )

        self.add_eqs(
            [
                # NOTE: flow vars are negative for flow going out of the component,
                # since torque flows out of the motor when I1 is positive, we
                # need the minus sign on 't'.
                sp.Eq(-trq.s, K.s * Ip.s - J.s * alpha.s),  # torque balance
                sp.Eq(backEMF.s, K.s * w.s),
                sp.Eq(
                    Vp.s - Vn.s - backEMF.s, Ip.s * R.s + dI.s * L.s
                ),  # voltage balance
                sp.Eq(0, Ip.s + In.s),
            ]
        )

        if enable_heat_port:
            port_name = "heat"
            T, Q = self.declare_thermal_port(ev, port_name)
            # NOTE: flow vars are negative for flow going out of the component,
            # since heat flows out of the resistor, we
            # need the minus sign on 'Q'.
            self.add_eqs([sp.Eq(-Q.s, Ip.s * Ip.s * R.s)])
            self.port_idx_to_name[2] = port_name


class Inductor(ElecTwoPin):
    """
    Ideal inductor in electrical domain. The characteristic equation is:
    Derivative(i(t))*L = v(t), where L is the inductance in Henry.

    Args:
        L (number):
            Inductance in Henry.
        initial_current (number):
            Initial current flowing through inductor.
    """

    def __init__(
        self, ev, name=None, L=1.0, initial_current=0.0, initial_current_fixed=False
    ):
        self.name = self.__class__.__name__ if name is None else name
        super().__init__(
            ev, self.name, I_ic=initial_current, I_ic_fixed=initial_current_fixed
        )
        L = self.declare_symbol(
            ev,
            "L",
            self.name,
            kind=SymKind.param,
            val=L,
            validator=lambda L: L > 0.0,
            invalid_msg=f"Component {self.__class__.__name__} {self.name} must have L>0",
        )
        dI = self.declare_symbol(
            ev, "dI", self.name, kind=SymKind.var, int_sym=self.Ip, ic=0.0
        )
        self.Ip.der_sym = dI
        self.add_eqs([sp.Eq(self.V.s, L.s * dI.s)])


class IntegratedMotor(ElecTwoPin):
    """
    Brushless Direct Current Motor (BLDC).
    Combined Motor-Inverter model for a 4 Quadrant BLDC motor. The governing equations:
        1. trq = trq_req_norm * peaktrq_lut(abs(speed))
        2. mech_pwr = trq * speed
        3. if mech_pwr >= 0:
                elec_pwr = mech_pwr / eff
           else:
                elec_pwr = mech_pwr * eff
        4. I = elec_pwr/V
        5. trq = J*alpha
        6. eff = eff_lut(abs(speed),abs(trq))
    optionally:
        6. heat = abs(elec_pwr - mech_pwr)

    This component requires the following lookup tables:
        peaktrq_lut: 1D lookup from speed[0:inf] to trq[0:inf]
        eff_lut: 2D lookup from (speed[0:inf],trq[0:inf]) to eff[0:1]
    where [a:b] means the range of the variable.
    The peaktrq_lut can be prvided as 2 vectors, or as 3 scalar parameters.
    The eff_lut can be provied as 2 vectors and a 2D matrix, or a single scalar.

    Inputs:
        trq_req: causal signal for torque request from external controller.

    From the rotational domain, the component is like a torque source, from the
    electrical domain, the component is like a current source. And optionally, from
    the thermal domain, the component is like a heat source.

    Note on sign convention.
        - positive electrical power flows into the component
        - positive mechanical power flows out of the component

    """

    def __init__(
        self,
        ev,
        name=None,
        J=0.05,
        peaktrq_spd=None,
        peaktrq_trq=None,
        peak_trq=None,
        peak_pwr=None,
        peak_spd=None,
        eff_spd=None,
        eff_trq=None,
        eff_eff=None,
        eff_k=None,
        enable_heat_port=False,
    ):
        self.name = self.__class__.__name__ if name is None else name
        super().__init__(ev, self.name, p1="pos", p2="neg")

        # process user provided parameters
        self.peaktrq_spd, self.peaktrq_trq = self._process_peak_trq(
            self.name,
            peaktrq_spd,
            peaktrq_trq,
            peak_trq,
            peak_pwr,
            peak_spd,
        )
        self.eff_k = self._process_eff(eff_spd, eff_trq, eff_eff, eff_k)
        # below is for testing the 2D LUT feature witho
        # eff_spd = npa.linspace(0, npa.max(self.peaktrq_spd), 20)
        # eff_trq = npa.linspace(0, npa.max(self.peaktrq_trq), 20)
        # eff_eff = npa.ones((len(eff_spd), len(eff_trq))) * self.eff_k
        # self.eff_k = None

        # declare component ports
        trq, ang, w, alpha = self.declare_rotational_port(
            ev,
            "shaft",
            w_ic=0.0,
            ang_ic=0.0,
        )
        self.port_idx_to_name = {-2: "pos", -3: "neg", 1: "shaft"}

        # create component symbols
        J = self.declare_symbol(
            ev,
            "J",
            self.name,
            kind=SymKind.param,
            val=J,
            validator=lambda J: J > 0.0,
            invalid_msg=f"Component {self.__class__.__name__} {self.name} must have J>0",
        )
        trq_lut = self.declare_1D_lookup_table(
            ev,
            sp.Abs(w.s),
            "peaktrq_spd",
            self.peaktrq_spd,
            "peaktrq_trq",
            self.peaktrq_trq,
            "trq_lut",
        )
        if self.eff_k is None:
            eff_lut = self.declare_2D_lookup_table(
                ev,
                sp.Abs(w.s),
                "eff_spd",
                eff_spd,
                sp.Abs(trq.s),
                "eff_trq",
                eff_trq,
                "eff_eff",
                eff_eff,
                "eff_lut",
            )
        else:
            eff_lut = self.declare_symbol(
                ev,
                "eff_k",
                self.name,
                kind=SymKind.param,
                val=self.eff_k,
                validator=lambda eff_k: eff_k > 0.5,
                invalid_msg=f"Component {self.__class__.__name__} {self.name} must have eff_k>0.5",
            )
        mech_pwr = self.declare_symbol(ev, "mech_pwr", self.name, kind=SymKind.var)
        trq_req_norm = self.declare_symbol(
            ev, "trq_req_norm", self.name, kind=SymKind.inp
        )
        elec_pwr = self.declare_conditional(
            ev,
            mech_pwr.s >= 0,
            mech_pwr.s / eff_lut.s,
            mech_pwr.s * eff_lut.s,
            cond_name="elec_pwr_cond",
            non_bool_zc_expr=mech_pwr.s,
        )  # eqn 3

        self.add_eqs(
            [
                sp.Eq(
                    0, trq.s + trq_req_norm.s * trq_lut.s - J.s * alpha.s
                ),  # eqn 1 & 5
                sp.Eq(mech_pwr.s, w.s * -trq.s),  # eqn 2
                sp.Eq(self.Ip.s, elec_pwr.s / (self.Vp.s - self.Vn.s)),  # eqn 4
            ]
        )

        if enable_heat_port:
            port_name = "heat"
            T, Q = self.declare_thermal_port(ev, port_name)
            # NOTE: flow vars are negative for flow going out of the component,
            # since heat flows out of the resistor, we
            # need the minus sign on 'Q'.
            self.add_eqs([sp.Eq(-Q.s, sp.Abs(elec_pwr.s - mech_pwr.s))])
            self.port_idx_to_name[2] = port_name

    def _process_peak_trq(
        self,
        name,
        peaktrq_spd,
        peaktrq_trq,
        peak_trq,
        peak_pwr,
        peak_spd,
    ):
        if peak_spd is None:
            peak_spd = 1000
        if peaktrq_spd is None:
            peaktrq_spd = npa.arange(0, peak_spd, 50)
        if peaktrq_trq is None:
            if peak_pwr is None:
                peak_pwr = 100e3  # Watts
            if peak_trq is None:
                peak_trq = 200  # Nm
            peak_trq_v = npa.ones_like(peaktrq_spd) * peak_trq  # Nm
            peak_pwrTrq_v = peak_pwr / npa.maximum(peaktrq_spd, 1.0)  # Nm
            peaktrq_trq = npa.minimum(peak_trq_v, peak_pwrTrq_v)

        if peaktrq_trq[-1] != 0.0:
            # zero torque at peak speed
            peaktrq_spd = npa.append(peaktrq_spd, peaktrq_spd[-1] * 1.02)
            peaktrq_trq = npa.append(peaktrq_trq, 0.0)

        if len(peaktrq_spd) != len(peaktrq_trq):
            raise ValueError(
                f"Component BLDC {self.name} peaktrq_spd and peaktrq_trq must be same length."
            )

        return peaktrq_spd, peaktrq_trq

    def _process_eff(self, eff_spd, eff_trq, eff_eff, eff_k):
        eff_params = [eff_spd, eff_trq, eff_eff]
        if any(eff_params) and not all(eff_params):
            raise ValueError(
                f"Component BLDC {self.name} eff_spd, eff_trq and eff_eff must be all defined, or all None."
            )
        if None in eff_params:
            # this means the component config models efficiency as constant scalar.
            if eff_k is None:
                eff_k = 0.9
        else:
            # this mean the component will use the eff_spd, eff_trq, eff_eff 2D lookup table
            eff_k = None

        return eff_k


class Resistor(ElecTwoPin):
    """
    Ideal resistor in electrical domain. The characteristic equation is:
    v(t) = i(t)*R, where R is the resistance in Ohms.

    When heat port is enabled, the thermal equation is:
    heatflow(t) = i(t)*i(t)*R.

    Args:
        R (number):
            Electrical resistance in Ohms.
        enable_heat_port (bool):
            When true, exposes a thermal port which acts as a heatflow source.
    """

    def __init__(self, ev, name=None, R=1.0, enable_heat_port=False):
        self.name = self.__class__.__name__ if name is None else name

        super().__init__(ev, self.name)
        R = self.declare_symbol(
            ev,
            "R",
            self.name,
            kind=SymKind.param,
            val=R,
            validator=lambda R: R > 0.0,
            invalid_msg=f"Component {self.__class__.__name__} {self.name} must have R>0",
        )
        self.add_eqs([sp.Eq(self.V.s, self.Ip.s * R.s)])

        if enable_heat_port:
            port_name = "heat"
            T, Q = self.declare_thermal_port(ev, port_name)
            # NOTE: flow vars are negative for flow going out of the component,
            # since heat flows out of the resistor, we
            # need the minus sign on 'Q'.
            self.add_eqs([sp.Eq(-Q.s, self.Ip.s * self.Ip.s * R.s)])
            self.port_idx_to_name[2] = port_name


class VoltageSensor(ElecTwoPin):
    """
    Ideal voltage sensor in electrical domain.
    """

    def __init__(self, ev, name=None):
        self.name = self.__class__.__name__ if name is None else name
        super().__init__(ev, self.name)

        v = self.declare_symbol(ev, "v", self.name, kind=SymKind.outp)
        self.declare_equation(sp.Eq(v.s, self.V.s), kind=EqnKind.outp)
        # ensure the sensor does not contribute to flow balance equations.
        self.add_eqs(
            [
                sp.Eq(self.Ip.s, 0),
                sp.Eq(self.In.s, 0),
            ]
        )


class VoltageSource(ElecTwoPin):
    """
    Ideal voltage source in electrical domain.

    Args:
        v (number):
            Voltage value when enable_voltage_port=False.
        enable_voltage_port (bool):
            When true, the voltage value is from a input signal. When false, voltage
            value is from 'v'.
    """

    def __init__(self, ev, name=None, v=1.0, enable_voltage_port=False):
        self.name = self.__class__.__name__ if name is None else name
        super().__init__(ev, self.name)

        if enable_voltage_port:
            v = self.declare_symbol(ev, "v", self.name, kind=SymKind.inp)
        else:
            v = self.declare_symbol(ev, "v", self.name, kind=SymKind.param, val=v)

        self.add_eqs([sp.Eq(self.V.s, v.s)])


class ACVoltageSource(ElecTwoPin):
    """
    Sinusoidal voltage source.

    V(t) = bias + amplitude * sin(2*pi*frequency*t + phase)
    """

    def __init__(
        self,
        ev,
        name=None,
        amplitude=1.0,
        frequency=1.0,
        phase=0.0,
        bias=0.0,
    ):
        self.name = self.__class__.__name__ if name is None else name
        super().__init__(ev, self.name)
        amplitude = self.declare_symbol(
            ev, "amplitude", self.name, kind=SymKind.param, val=amplitude
        )
        frequency = self.declare_symbol(
            ev,
            "frequency",
            self.name,
            kind=SymKind.param,
            val=frequency,
            validator=lambda f: f >= 0.0,
            invalid_msg=f"Component {self.__class__.__name__} {self.name} must have frequency>=0",
        )
        phase = self.declare_symbol(ev, "phase", self.name, kind=SymKind.param, val=phase)
        bias = self.declare_symbol(ev, "bias", self.name, kind=SymKind.param, val=bias)
        self.add_eqs(
            [
                sp.Eq(
                    self.V.s,
                    bias.s
                    + amplitude.s * sp.sin(2.0 * sp.pi * frequency.s * ev.t + phase.s),
                )
            ]
        )


class IdealSwitch(ElecTwoPin):
    """
    Controlled idealized switch with Ron/Roff resistance.
    """

    def __init__(
        self,
        ev,
        name=None,
        Ron=1e-6,
        Roff=1e6,
        control_threshold=0.5,
        enable_control_port=False,
        control=1.0,
    ):
        self.name = self.__class__.__name__ if name is None else name
        super().__init__(ev, self.name)
        Ron = self.declare_symbol(
            ev,
            "Ron",
            self.name,
            kind=SymKind.param,
            val=Ron,
            validator=lambda x: x > 0.0,
            invalid_msg=f"Component {self.__class__.__name__} {self.name} must have Ron>0",
        )
        Roff = self.declare_symbol(
            ev,
            "Roff",
            self.name,
            kind=SymKind.param,
            val=Roff,
            validator=lambda x: x > 0.0,
            invalid_msg=f"Component {self.__class__.__name__} {self.name} must have Roff>0",
        )
        control_threshold = self.declare_symbol(
            ev,
            "control_threshold",
            self.name,
            kind=SymKind.param,
            val=control_threshold,
        )
        if enable_control_port:
            control = self.declare_symbol(ev, "control", self.name, kind=SymKind.inp)
        else:
            control = self.declare_symbol(
                ev, "control", self.name, kind=SymKind.param, val=control
            )

        g_cond = self.declare_conditional(
            ev,
            control.s >= control_threshold.s,
            1.0 / Ron.s,
            1.0 / Roff.s,
            cond_name="g_cond",
        )
        self.add_eqs(
            [
                sp.Eq(self.Ip.s, g_cond.s * self.V.s),
            ]
        )


class IdealTransformer(ComponentBase):
    """
    Ideal two-winding transformer.
    n is the turns ratio V2 / V1.
    """

    def __init__(self, ev, name=None, n=1.0):
        self.name = self.__class__.__name__ if name is None else name
        super().__init__()
        Vp1, Ip1 = self.declare_electrical_port(ev, "p1")
        Vn1, In1 = self.declare_electrical_port(ev, "n1")
        Vp2, Ip2 = self.declare_electrical_port(ev, "p2")
        Vn2, In2 = self.declare_electrical_port(ev, "n2")
        self.port_idx_to_name = {-1: "p1", -2: "n1", 1: "p2", 2: "n2"}
        n = self.declare_symbol(
            ev,
            "n",
            self.name,
            kind=SymKind.param,
            val=n,
            validator=lambda x: x > 0.0,
            invalid_msg=f"Component {self.__class__.__name__} {self.name} must have n>0",
        )
        v1 = self.declare_symbol(ev, "v1", self.name, kind=SymKind.var)
        v2 = self.declare_symbol(ev, "v2", self.name, kind=SymKind.var)
        self.add_eqs(
            [
                sp.Eq(v1.s, Vp1.s - Vn1.s),
                sp.Eq(v2.s, Vp2.s - Vn2.s),
                sp.Eq(v2.s, n.s * v1.s),
                sp.Eq(Ip1.s, -n.s * Ip2.s),
                sp.Eq(0, Ip1.s + In1.s),
                sp.Eq(0, Ip2.s + In2.s),
            ]
        )


class AveragedChopper(ComponentBase):
    """
    Averaged (switching-free) DC/DC stage with a commanded duty ratio, such
    as the power stage of a motor speed controller averaged over its
    switching period:

        v2 = d * v1,   i1 = d * i2,   d = duty clipped to [0, 1]

    ``v1`` is the voltage across ``p1``-``n1`` (the supply side), ``v2`` the
    voltage across ``p2``-``n2`` (the load side), ``i1`` the current drawn
    from the supply and ``i2`` the current delivered to the load. The stage
    is lossless (``v1*i1 == v2*i2``) and passes current both ways, so a
    braking motor returns energy to the supply. Add series resistances for
    conduction losses. Each side needs its own ground or a common one.

    Ports:
        p1, n1: supply side.
        p2, n2: load side.
        duty: causal input, dimensionless.
    """

    def __init__(self, ev, name=None):
        self.name = self.__class__.__name__ if name is None else name
        super().__init__()
        Vp1, Ip1 = self.declare_electrical_port(ev, "p1")
        Vn1, In1 = self.declare_electrical_port(ev, "n1")
        Vp2, Ip2 = self.declare_electrical_port(ev, "p2")
        Vn2, In2 = self.declare_electrical_port(ev, "n2")
        self.port_idx_to_name = {-1: "p1", -2: "n1", 1: "p2", 2: "n2"}
        duty = self.declare_symbol(
            ev, "duty", self.name, kind=SymKind.inp, units="dimensionless"
        )
        v1 = self.declare_symbol(ev, "v1", self.name, kind=SymKind.var, units="V")
        v2 = self.declare_symbol(ev, "v2", self.name, kind=SymKind.var, units="V")
        # a function symbol, as a table is: the compiler knows no other kind
        # of function in an equation
        d = self.declare_symbol(
            ev,
            "d",
            self.name,
            sym=sp.Function("npa.clip")(duty.s, 0, 1),
            kind=SymKind.lut,
            units="dimensionless",
        ).s
        self.add_eqs(
            [
                sp.Eq(v1.s, Vp1.s - Vn1.s),
                sp.Eq(v2.s, Vp2.s - Vn2.s),
                sp.Eq(v2.s, d * v1.s),
                # currents are positive into a pin, so the load takes -Ip2
                sp.Eq(Ip1.s, -d * Ip2.s),
                sp.Eq(0, Ip1.s + In1.s),
                sp.Eq(0, Ip2.s + In2.s),
            ]
        )


class DCMotorSimple(ComponentBase):
    """
    Simple DC motor model (electrical + rotational) with viscous losses.
    """

    def __init__(
        self,
        ev,
        name=None,
        R=1.0,
        Kt=1.0,
        Ke=1.0,
        J=1.0,
        B=0.0,
        initial_velocity=0.0,
        initial_velocity_fixed=False,
        initial_angle=0.0,
        initial_angle_fixed=False,
        initial_current=0.0,
        initial_current_fixed=False,
    ):
        self.name = self.__class__.__name__ if name is None else name
        super().__init__()
        Vp, Ip = self.declare_electrical_port(
            ev,
            "pos",
            I_ic=initial_current,
            I_ic_fixed=initial_current_fixed,
        )
        Vn, In = self.declare_electrical_port(ev, "neg")
        trq, ang, w, alpha = self.declare_rotational_port(
            ev,
            "shaft",
            w_ic=initial_velocity,
            w_ic_fixed=initial_velocity_fixed,
            ang_ic=initial_angle,
            ang_ic_fixed=initial_angle_fixed,
        )
        self.port_idx_to_name = {-1: "pos", -2: "neg", 1: "shaft"}
        R = self.declare_symbol(ev, "R", self.name, kind=SymKind.param, val=R)
        Kt = self.declare_symbol(ev, "Kt", self.name, kind=SymKind.param, val=Kt)
        Ke = self.declare_symbol(ev, "Ke", self.name, kind=SymKind.param, val=Ke)
        J = self.declare_symbol(ev, "J", self.name, kind=SymKind.param, val=J)
        B = self.declare_symbol(ev, "B", self.name, kind=SymKind.param, val=B)
        self.add_eqs(
            [
                sp.Eq(0, Ip.s + In.s),
                sp.Eq(Vp.s - Vn.s, R.s * Ip.s + Ke.s * w.s),
                sp.Eq(-trq.s, Kt.s * Ip.s - J.s * alpha.s - B.s * w.s),
            ]
        )
