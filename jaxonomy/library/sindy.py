# SPDX-License-Identifier: MIT

"""
Wrappers for PySINDy
"""

import warnings
import numpy as np
import json
import re
from typing import TYPE_CHECKING

from ..backend import numpy_api as npa

from jaxonomy.framework import LeafSystem, parameters
from jaxonomy.lazy_loader import LazyLoader

from .utils import read_csv, extract_columns

if TYPE_CHECKING:
    import pysindy as ps
    import sympy as sp
else:
    ps = LazyLoader("ps", globals(), "pysindy")
    sp = LazyLoader("sp", globals(), "sympy")


__all__ = [
    "Sindy",
    "SindyFeatureError",
]


class SindyFeatureError(ValueError):
    """A SINDy feature name outside the feature grammar."""


# The feature grammar: what pysindy's polynomial and Fourier libraries write,
# alone or tensored. A feature is factors joined by single spaces; a factor is
# the constant ``1``, a base name with an optional integer power (``x0^2``), or
# ``sin(k name)`` / ``cos(k name)`` with an integer frequency ``k``. A base
# name is an identifier listed in ``base_feature_names``.
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_POWER = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)(?:\^([0-9]{1,2}))?\Z")
_TRIG = re.compile(r"(sin|cos)\(([0-9]{1,3}) ([A-Za-z_][A-Za-z0-9_]*)\)\Z")
_FEATURE_GRAMMAR = (
    "factors joined by single spaces, each the constant 1, a base name with "
    "an optional integer power (x0^2), or sin(k x0) / cos(k x0) with an "
    "integer k"
)


def _base_names(names, what) -> list[str]:
    """A list of names as the document or a caller gives it: a list, a tuple
    or an array of strings (the permissive loader gives an array)."""
    if isinstance(names, (str, bytes)) or not hasattr(names, "__iter__"):
        raise ValueError(f"SINDy {what} must be a list of strings, not {names!r}")
    out = [str(n) for n in np.asarray(names, dtype=object).ravel().tolist()]
    return out


def parse_feature(name: str, base_feature_names) -> tuple:
    """Parse one SINDy feature name from the closed feature grammar.

    Returns its factors, each ``("pow", i, p)`` for ``x_i ** p``,
    ``("sin", i, k)`` / ``("cos", i, k)`` for ``sin(k x_i)`` / ``cos(k x_i)``,
    where ``i`` indexes ``base_feature_names``; the constant ``1`` has no
    factors. Anything else raises :class:`SindyFeatureError` naming the name.
    Nothing is evaluated.
    """
    index = {n: i for i, n in enumerate(base_feature_names)}

    def refuse(why):
        raise SindyFeatureError(
            f"SINDy feature {name!r} is outside the feature grammar ({why}); "
            f"a feature is {_FEATURE_GRAMMAR}, over the base names "
            f"{list(base_feature_names)}"
        )

    if not isinstance(name, str) or not name or len(name) > 256:
        refuse("not a short, non-empty string")
    if name.strip() != name or "  " in name:
        refuse("stray spaces")
    # A trig factor holds one space itself; split on the others.
    tokens = re.findall(r"(?:sin|cos)\([^()]*\)|[^ ]+", name)
    if " ".join(tokens) != name:
        refuse("it does not split into factors")
    factors = []
    for token in tokens:
        if token == "1":
            continue
        trig = _TRIG.match(token)
        if trig:
            fn, k, base = trig.groups()
            if base not in index:
                refuse(f"{base!r} is not a base name")
            factors.append((fn, index[base], int(k)))
            continue
        power = _POWER.match(token)
        if power:
            base, p = power.groups()
            if base not in index:
                refuse(f"{base!r} is not a base name")
            factors.append(("pow", index[base], 1 if p is None else int(p)))
            continue
        refuse(f"factor {token!r}")
    return tuple(factors)


def _features_from_grammar(feature_names, base_feature_names):
    """The features as a function of ``[x, u]``, from the feature grammar."""
    for base in base_feature_names:
        if not _IDENTIFIER.match(base):
            raise SindyFeatureError(
                f"SINDy base feature name {base!r} is not an identifier"
            )
    if len(set(base_feature_names)) != len(base_feature_names):
        raise SindyFeatureError(
            f"SINDy base feature names repeat: {list(base_feature_names)}"
        )
    parsed = [parse_feature(name, base_feature_names) for name in feature_names]

    def features(x_and_u):
        out = []
        for factors in parsed:
            value = npa.ones_like(x_and_u[0])
            for fn, i, k in factors:
                v = x_and_u[i]
                if fn == "pow":
                    term = v if k == 1 else v**k
                elif fn == "sin":
                    term = npa.sin(k * v)
                else:
                    term = npa.cos(k * v)
                value = value * term
            out.append(value)
        return npa.stack(out)

    return features


def _reduce(base_feature_names, feature_names, coefficients):
    """
    Reduce the sparse SINDy coefficients
    by removing columns with all zeros
    """
    nx, _ = coefficients.shape
    nxu = len(base_feature_names)

    # Identify zero columns
    zero_columns = npa.all(coefficients == 0, axis=0)

    # Filter out zero columns from coefficients
    coefficients_filtered = coefficients[:, ~zero_columns]

    # Filter out corresponding feature names
    feature_names_filtered = [
        name for name, is_zero in zip(feature_names, zero_columns) if not is_zero
    ]

    # Handle the case where all coefficients are zero
    if len(feature_names_filtered) == 0:
        feature_names_filtered = base_feature_names
        coefficients_filtered = npa.zeros((nx, nxu))

    return feature_names_filtered, coefficients_filtered


def train(
    x_train,
    u_train=None,
    x_dot_train=None,
    time=None,
    discrete_time=False,
    differentiation_method=None,
    poly_order=None,
    fourier_n_frequencies=None,
    custom_basis_functions=None,
    threshold=0.1,
    alpha=0.05,
    max_iter=20,
    normalize_columns=False,
):
    """Train the SINDy model"""
    library = []

    if poly_order is not None:
        library.append(ps.PolynomialLibrary(degree=poly_order))

    if fourier_n_frequencies is not None:
        library.append(ps.FourierLibrary(n_frequencies=fourier_n_frequencies))

    if custom_basis_functions is not None:
        library.append(ps.CustomLibrary(library_functions=custom_basis_functions))

    optimizer = ps.STLSQ(
        threshold=threshold,
        alpha=alpha,
        max_iter=max_iter,
        normalize_columns=normalize_columns,
    )

    if differentiation_method is None:
        differentiation_method = "centered difference"

    ## TODO: Add support for other differentiation methods. Accept strings as input
    ## and convert them to appropriate differentiation objects.
    differentiation_objects_map = {
        "centered difference": ps.differentiation.FiniteDifference(order=2, axis=0),
        "finite_difference": ps.differentiation.FiniteDifference(order=1, axis=0),
        "savitzky_golay": ps.differentiation.SmoothedFiniteDifference(
            smoother_kws={"window_length": 11, "polyorder": 3}, axis=0
        ),
        "spectral": ps.differentiation.SpectralDerivative(axis=0),
    }

    if discrete_time:
        model = ps.DiscreteSINDy(
            optimizer=optimizer,
            feature_library=ps.feature_library.GeneralizedLibrary(library),
        )
    else:
        model = ps.SINDy(
            optimizer=optimizer,
            feature_library=ps.feature_library.GeneralizedLibrary(library),
            differentiation_method=differentiation_objects_map[differentiation_method],
        )

    # Convert npa arrays to numpy arrays explicitly for Sindy fit
    x_train = np.array(x_train)

    if u_train is not None:
        u_train = np.array(u_train)

    if x_dot_train is not None:
        x_dot_train = np.array(x_dot_train)

    time = np.array(time) if isinstance(time, npa.ndarray) else time
    if isinstance(time, np.ndarray) and time.ndim == 0:
        time = time.item()

    # pysindy < 2 defaulted `t` to unit spacing; 2.x takes it as a required
    # argument and rejects None. Samples with no supplied time sit one step
    # apart, which is what the old default meant.
    if time is None:
        time = 1

    if discrete_time:
        model.fit(x_train, u=u_train, x_next=x_dot_train, t=time)
    else:
        model.fit(x_train, u=u_train, x_dot=x_dot_train, t=time)

    base_feature_names = model.feature_names

    feature_names, coefficients = _reduce(
        base_feature_names, model.get_feature_names(), model.coefficients()
    )

    equations = model.equations()

    return equations, base_feature_names, feature_names, npa.array(coefficients)


def train_from_csv(
    file_name,
    header_as_first_row=False,
    state_columns=1,
    control_input_columns=None,
    dt=None,
    time_column=None,
    state_derivatives_columns=None,
    discrete_time=False,
    differentiation_method="centered difference",
    # optimizer parameters
    threshold=0.1,
    alpha=0.05,
    max_iter=20,
    normalize_columns=False,
    # Library parameters
    poly_order=2,
    fourier_n_frequencies=None,
    custom_basis_functions=None,
):
    df = read_csv(file_name, header_as_first_row=header_as_first_row)

    if time_column is not None:
        time_column_name = (
            time_column if isinstance(time_column, str) else df.columns[time_column]
        )
        df = df.drop_duplicates(subset=[time_column_name], keep="first")
        time = extract_columns(df, time_column)
    elif dt:
        time = dt
    else:
        time = None

    has_control_input = control_input_columns is not None

    u_train = extract_columns(df, control_input_columns) if has_control_input else None

    x_dot_train = (
        extract_columns(df, state_derivatives_columns)
        if state_derivatives_columns
        else None
    )

    x_train = extract_columns(df, state_columns)

    (
        equations,
        base_feature_names,
        feature_names,
        coefficients,
    ) = train(
        x_train,
        u_train,
        x_dot_train,
        time,
        discrete_time=discrete_time,
        differentiation_method=differentiation_method,
        poly_order=poly_order,
        fourier_n_frequencies=fourier_n_frequencies,
        custom_basis_functions=custom_basis_functions,
        threshold=threshold,
        alpha=alpha,
        max_iter=max_iter,
        normalize_columns=normalize_columns,
    )

    return equations, base_feature_names, feature_names, coefficients, has_control_input


def _validate_leafsystem_inputs(
    pretrained, pretrained_file_path, dt, time_column, poly_order, fourier_n_frequencies
):
    if (pretrained is True) and (pretrained_file_path is None):
        raise ValueError(
            "Please provide `pretrained_file_path` as boolean "
            "`pretrained` is set to True"
        )

    if (pretrained is False) and (pretrained_file_path is not None):
        raise ValueError(
            "Boolean `pretrained` is False but `pretrained_file_path` " "is provided."
        )

    if pretrained is False:
        if (dt is None) and (time_column is None):
            warnings.warn(
                "Neither fixed dt nor column for time data are provided. "
                "Default dt=1.0 will be used for SINDy training"
            )

    if (poly_order is None) and (fourier_n_frequencies is None):
        raise ValueError(
            "Please use atleast one of the Polynomial or Fourier libraries "
            "by setting `poly_order` and/or `fourier_n_frequencies` "
        )


def _validate_ui_pretrained_data(coefficients, feature_names, base_feature_names, name):
    ui_pretrained_data = [coefficients, feature_names, base_feature_names]
    all_ui_pretrained_data_is_none = all(v is None for v in ui_pretrained_data)
    all_ui_pretrained_data_is_not_none = all(v is not None for v in ui_pretrained_data)

    if not (all_ui_pretrained_data_is_none or all_ui_pretrained_data_is_not_none):
        raise ValueError(
            f"Only some pretrained data from UI was provided for SINDY block: {name}. "
            f"{ui_pretrained_data}"
        )
    return all_ui_pretrained_data_is_not_none


def _check_literal_shapes(
    coefficients, feature_names, base_feature_names, has_control_input, name
):
    """Literal coefficients agree with their names: one row per state, one
    column per feature, and the base names the states (then the inputs)."""
    if coefficients.ndim != 2:
        raise ValueError(
            f"SINDy block {name}: coefficients must be a matrix (one row per "
            f"state, one column per feature), not shape {coefficients.shape}"
        )
    nx, nf = coefficients.shape
    if nf != len(feature_names):
        raise ValueError(
            f"SINDy block {name}: {nf} coefficient columns for "
            f"{len(feature_names)} feature names"
        )
    nb = len(base_feature_names)
    if nb < nx or (not has_control_input and nb != nx):
        raise ValueError(
            f"SINDy block {name}: {nb} base feature names for {nx} states"
            + ("" if has_control_input else " and no input")
        )


class Sindy(LeafSystem):
    """A model identified from data by SINDy, with or without an input.

    This class implements the SINDy (sparse identification of nonlinear
    dynamics) algorithm with or without control inputs for continuous-time
    and discrete-time systems. A block holds its fit as coefficients and
    feature names, given literally or fitted from a CSV file or a
    pretrained file.

    The learned continuous-time dynamical system model will be of the form:

    ```
    dx/dt = f(x, u)
    ```
    where `x` is the state vector and `u` is the optional control input vector. The
    block will output the full state vector `x` of the system.

    The learned discrete-time dynamical system model will be of the form:

    ```
    x_{k+1} = f(x_k, u_k)
    ```

    where `x_k` is the state vector at time step `k` and `u_k` is the optional control
    vector. The block will update the output to `x_k` at an interval provided by the
    parameter `discrete_time_update_interval`.

    Input ports:
        (0) u: control vector for the system. This port is only available if the Sindy
            model is trained with control inputs, i.e. `control_input_columns` is not
            `None` during training.

    Output ports:
        (0) x: full state output of the system.

    Parameters:
        file_name (str):
            Path to the CSV file containing training data.

        header_as_first_row (bool):
            If True, the first row of the CSV file is treated as the header.

        state_columns (int | str | list[int] | list[str]):
            For training, either one of the following for CSV columns representing
            state variables `x`:
                - a string or integer (for a single column)
                - a list of strings or integers (for multiple columns)
                - a string representing a slice of columns, e.g. '0:3'


        control_input_columns (int | str | list[int] | list[str]):
            For training, either one of the following for CSV columns representing
            control inputs `u`:
                - a string or integer (for a single column)
                - a list of strings or integers (for multiple columns)
                - a string representing a slice of columns, e.g. '0:3'
            If None, then the SINDy model will be trained without control inputs.

        dt (float):
            Fixed value of dt if rows of the CSV file represent equidistant time steps.

        time_column (str, int):
            Column name (str) for column index (int) for time data `t`.
            If `time_column` is provided, then fixed `dt` above will be ignored.
            If neither `dt` nor `time_column` is provided, then the SINDy model will
            use a fixed detault time step of `dt=1`.

        state_derivatives_columns (int | str | list[int] | list[str]):
            For training, either one of the following for csv columns representing
            state derivatives `x_dot`:
                - a string or integer (for a single column)
                - a list of strings or integers (for multiple columns)
                - a string representing a slice of columns, e.g. '0:3'
            This field is optional. If provided, the SINDy model will estimate directly
            use these state derivatives for training. If not provided, the SINDy model
            will approximate the state derivatives `dot_x = dx/dt` from `x` by using
            the specified `differentiation_method`.

        discrete_time (bool):
            If True, the SINDy model will be trained for discrete-time systems. In
            this case, the dynamical system is treated as a map. Rather than
            predicting derivatives, the right hand side functions step the system
            forward by one time step. If False, dynamical system is assumed to be a
            flow (right-hand side functions predict continuous time derivatives).
            See documentation for `pysindy`.

        differentiation_method (str):
            Method to use for differentiating the state data `x` to obtain state
            derivatives `dot_x = dx/dt`. Available options are:
                'centered difference' (default)

        threshold (float):
            Threshold for the Sequentially thresholded least squares (STLSQ) algorithm
            used for training SINDy model.

        alpha (float):
            Regularization strength for the STLSQ algorithm.

        max_iter (int):
            Maximum number of iterations for the STLSQ algorithm.

        normalize_columns (bool):
            If True, normalize the columns of the data matrix before regression.

        poly_order (int):
            Degree of polynomial features. Set to `None` to omit this library.

        fourier_n_frequencies (int):
            Number of Fourier frequencies. Set to `None` to omit this library.

        custom_basis_functions (list of functions):
            A list of custom basis functions to use for training the SINDy model.
            For example to include `f(x) = 1/x` and `g(x) = exp(-x)`,
            provide [lambda x: 1.0/(x.0 + 1e-06), lamda x: jnp.exp(-x)]

            Currently only supported for jaxonomy interface. Calls from UI and
            pretrained model loading does not support custom basis functions.

        pretrained (bool):
            If True, use a pretrained model specified by the `pretrained_file_path`
            argument.

        pretrained_file_path (str, optional): Path to the pretrained model file.

        initial_state (ndarray):
                Initial state of the system for propagating the continuous-time
                or discrete-time system forward duiring simulation.

        discrete_time_update_interval (float):
            Interval at which the discrete-time model should be updated. Default
            is 1.0.

        equations (list of strings):
            (For internal UI use only) The identified system equations.

        base_feature_names (list of strings):
            (For internal UI use only) Features x_i and u_i.

        feature_names (list of strings):
            (For internal UI use only) Composed features with basis libraries.

        coefficients (ndarray):
            (For internal UI use only) Coefficients of the identified model.

        has_control_input (bool):
            (For internal UI use only) If True, the model was trained with control.
            For standard training from CSV file, this is inferred from the
            parameter `control_input_columns`.
    """

    @parameters(
        static=[
            "file_name",
            "header_as_first_row",
            "state_columns",
            "control_input_columns",
            "discrete_time",
            "dt",
            "time_column",
            "state_derivatives_columns",
            "differentiation_method",
            "threshold",
            "alpha",
            "max_iter",
            "normalize_columns",
            "poly_order",
            "fourier_n_frequencies",
            "pretrained",
            "equations",
            "discrete_time_update_interval",
            "pretrained_file_path",
            "coefficients",
            "base_feature_names",
            "feature_names",
            "has_control_input",
            "initial_state",
        ],
    )
    def __init__(
        self,
        file_name=None,
        header_as_first_row=False,
        state_columns=1,
        control_input_columns=None,
        dt=None,
        time_column=None,
        state_derivatives_columns=None,
        discrete_time=False,
        differentiation_method="centered difference",
        # optimizer parameters
        threshold=0.1,
        alpha=0.05,
        max_iter=20,
        normalize_columns=False,
        # Library parameters
        poly_order=2,
        fourier_n_frequencies=None,
        custom_basis_functions=None,
        pretrained=False,
        pretrained_file_path=None,
        # for parameters obtained from UI training
        equations=None,
        base_feature_names=None,
        feature_names=None,
        coefficients=None,
        has_control_input=True,
        # Simulation parameters
        initial_state=None,
        discrete_time_update_interval=1.0,
        **kwargs,
    ):
        super().__init__(**kwargs)

        ui_is_providing_pretrained_data = _validate_ui_pretrained_data(
            coefficients, feature_names, base_feature_names, self.name
        )

        # Literal coefficients need no training settings.
        if not ui_is_providing_pretrained_data:
            _validate_leafsystem_inputs(
                pretrained,
                pretrained_file_path,
                dt,
                time_column,
                poly_order,
                fourier_n_frequencies,
            )

        if ui_is_providing_pretrained_data:
            # Literal coefficients, as a document holds them: lists or arrays.
            self.equations = (
                None if equations is None else _base_names(equations, "equations")
            )
            self.base_feature_names = _base_names(
                base_feature_names, "base_feature_names"
            )
            self.feature_names = _base_names(feature_names, "feature_names")
            self.coefficients = npa.array(np.asarray(coefficients, dtype=float))
            self.has_control_input = bool(has_control_input)
            self.custom_basis_functions = None
            _check_literal_shapes(
                self.coefficients,
                self.feature_names,
                self.base_feature_names,
                self.has_control_input,
                self.name,
            )

        elif pretrained:
            with open(pretrained_file_path, "r") as f:
                deserialized_model = json.load(f)

            self.equations = deserialized_model["equations"]
            self.base_feature_names = deserialized_model["base_feature_names"]
            self.feature_names = deserialized_model["feature_names"]
            self.coefficients = npa.array(deserialized_model["coefficients"])
            self.has_control_input = deserialized_model["has_control_input"]
            self.custom_basis_functions = None

        else:
            (
                self.equations,
                self.base_feature_names,
                self.feature_names,
                self.coefficients,
                self.has_control_input,
            ) = train_from_csv(
                file_name,
                header_as_first_row=header_as_first_row,
                state_columns=state_columns,
                control_input_columns=control_input_columns,
                dt=dt,
                time_column=time_column,
                state_derivatives_columns=state_derivatives_columns,
                discrete_time=discrete_time,
                differentiation_method=differentiation_method,
                threshold=threshold,
                alpha=alpha,
                max_iter=max_iter,
                normalize_columns=normalize_columns,
                poly_order=poly_order,
                custom_basis_functions=custom_basis_functions,
                fourier_n_frequencies=fourier_n_frequencies,
            )
            self.custom_basis_functions = custom_basis_functions

        self.nx, _ = self.coefficients.shape

        if npa.all(self.coefficients == 0):
            warnings.warn(
                "No features were selected for the SINDy model. "
                "Please check the training data and the feature selection "
                "parameters."
            )

        if initial_state is not None:
            if len(initial_state) != self.nx:
                raise ValueError(
                    f"Provided initial state has {len(initial_state)} elements. "
                    f"Expected {self.nx} elements."
                )
        else:
            initial_state = npa.zeros(self.nx)

        if self.has_control_input:
            self.declare_input_port()  # one vector valued input port for u

        if discrete_time:
            self.declare_discrete_state(
                shape=(self.nx,),
                default_value=initial_state,
                as_array=True,
            )
            self.declare_periodic_update(
                (
                    self._discrete_update
                    if self.has_control_input
                    else lambda time, state, **params: self._discrete_update(
                        time, state, (), **params
                    )
                ),
                period=discrete_time_update_interval,
                offset=0.0,
            )
            self.declare_output_port(
                self._full_discrete_state_output,
                period=discrete_time_update_interval,
                offset=0.0,
                default_value=initial_state,
                requires_inputs=False,
            )

        else:
            self.declare_continuous_state(
                ode=(
                    self._ode
                    if self.has_control_input
                    else lambda time, state, **params: self._ode(
                        time, state, (), **params
                    )
                ),
                shape=(self.nx,),
                default_value=npa.array(initial_state),
            )
            self.declare_continuous_state_output()  # output of the state in ODE

        # The features $\Theta(x, u)$, so that
        # for continuous-time systems $\dot{x} = \xi \Theta(x,u)$ and
        # for discrete-time systems $x_{k+1} = \xi \Theta(x_k, u_k)$.
        # Names from the polynomial and Fourier libraries are parsed by the
        # feature grammar and nothing is evaluated. Literal coefficients (a
        # document's) take the grammar only; a pretrained file or a CSV fit
        # may fall back to SymPy for names outside it (custom basis functions).
        try:
            self.features_func = _features_from_grammar(
                self.feature_names, self.base_feature_names
            )
        except SindyFeatureError:
            if ui_is_providing_pretrained_data:
                raise
            self.features_func = self._features_from_sympy()

    def _features_from_sympy(self):
        sympy_base_features = sp.symbols(self.base_feature_names)

        # Convert feature names to sympy expressions
        sympy_feature_expressions = []
        for name in self.feature_names:
            # Replace spaces with multiplication
            name = name.replace(" ", "*")
            expr = sp.sympify(name)
            sympy_feature_expressions.append(expr)

        x_and_u_vec = sp.Matrix(sympy_base_features)
        custom_functions_dict = (
            {f"f{idx}": func for idx, func in enumerate(self.custom_basis_functions)}
            if self.custom_basis_functions
            else None
        )
        return sp.lambdify(
            (x_and_u_vec,),
            sympy_feature_expressions,
            modules=[custom_functions_dict, "jax"] if custom_functions_dict else "jax",
        )  # feature functions

    def _ode(self, _time, state, inputs, **_params):
        """
        The ODE system RHS. The RHS is given by `coefficients @ features`
        """
        x = state.continuous_state
        u = inputs
        x_and_u = npa.hstack([x, npa.asarray(u)])
        features_evaluated = self.features_func(x_and_u)
        features_evaluated = npa.atleast_1d(npa.asarray(features_evaluated))
        x_dot = npa.matmul(self.coefficients, features_evaluated)
        return x_dot

    def _discrete_update(self, _time, state, inputs, **_params):
        """
        Update map is given by `coefficients @ features`
        """
        x = state.discrete_state
        u = inputs
        x_and_u = npa.hstack([x, npa.asarray(u)])
        features_evaluated = self.features_func(x_and_u)
        features_evaluated = npa.atleast_1d(npa.asarray(features_evaluated))
        x_plus = npa.matmul(self.coefficients, features_evaluated)
        return x_plus

    def _full_discrete_state_output(self, _time, state, *_inputs, **_params):
        return state.discrete_state

    def serialize(self, filename):
        """
        Save the relevant class attributes post training
        so that model state can be restored
        """
        sindy_data = {
            "equations": self.equations,
            "base_feature_names": self.base_feature_names,
            "feature_names": self.feature_names,
            "coefficients": self.coefficients.tolist(),  # Can't serialize numpy arrays
            "has_control_input": self.has_control_input,
        }
        with open(filename, "w") as f:
            json.dump(sindy_data, f)

    @staticmethod
    def serialize_trained_pysindy_model(model, filename):
        """
        Serialize a PySindy model trained outside of Jaxonomy.
        The saved file can be used as a pretrained model in Jaxonomy.
        """

        feature_names, coefficients = _reduce(
            model.feature_names, model.get_feature_names(), model.coefficients()
        )

        has_control_input = model.model.n_input_features_ > 0

        sindy_data = {
            "equations": model.equations,
            "base_feature_names": model.feature_names,
            "feature_names": feature_names,
            "coefficients": coefficients.tolist(),  # Can't serialize numpy arrays
            "has_control_input": has_control_input,
        }

        with open(filename, "w") as f:
            json.dump(sindy_data, f)
