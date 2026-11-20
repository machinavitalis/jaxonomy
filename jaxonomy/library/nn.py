# SPDX-License-Identifier: MIT

"""Minimal example of a neural network block.

This uses equinox to start, but we should generalize to support other
JAX libraries as well as PyTorch, pending switchable backends.
"""

from typing import TYPE_CHECKING
import warnings
import numpy as np
import jax
from jax import random
import jax.numpy as jnp

from ..framework import parameters
from ..library import FeedthroughBlock
from ..lazy_loader import LazyLoader

if TYPE_CHECKING:
    import equinox as eqx
else:
    eqx = LazyLoader("eqx", globals(), "equinox")



_MLP_BUILDERS = {}


def _io_size(value, label, name):
    """An input or output size as ``eqx.nn.MLP`` takes it: a whole number, or ``"scalar"``."""
    if isinstance(value, str) and value == "scalar":
        return "scalar"
    try:
        return int(value)
    except (TypeError, ValueError):
        raise ValueError(
            f'MLP block {name!r}: {label} must be a whole number or "scalar", '
            f"got {value!r}."
        ) from None


def _mlp_builder(in_size, out_size, width_size, depth, activation_str,
                 final_activation_str, use_bias, use_final_bias, match_activation):
    """Jitted ``key -> eqx.nn.MLP`` for one architecture, built once per process."""
    k = (in_size, out_size, width_size, depth, activation_str, final_activation_str,
         use_bias, use_final_bias)
    if k not in _MLP_BUILDERS:
        activation = match_activation(activation_str)
        final_activation = match_activation(final_activation_str)

        def _make(key):
            return eqx.nn.MLP(
                in_size,
                out_size,
                width_size,
                depth,
                key=key,
                activation=activation,
                final_activation=final_activation,
                use_bias=use_bias,
                use_final_bias=use_final_bias,
            )

        _MLP_BUILDERS[k] = eqx.filter_jit(_make)
    return _MLP_BUILDERS[k]


_MLP_APPLY = {}


def _mlp_apply():
    """Jitted ``(mlp, inputs) -> mlp(inputs)``, shared by every MLP block.

    One program per network structure, so a copy of a block (or another block
    of the same architecture) reuses it instead of compiling its own.
    """
    if "f" not in _MLP_APPLY:
        _MLP_APPLY["f"] = eqx.filter_jit(lambda mlp, inputs: mlp(inputs))
    return _MLP_APPLY["f"]

def _with_weights(mlp, weights, name):
    """``mlp`` with its array leaves replaced by the flat vector ``weights``, in leaf order."""
    params, static = eqx.partition(mlp, eqx.is_array)
    leaves, treedef = jax.tree_util.tree_flatten(params)
    flat = np.asarray(weights, dtype=np.float64).reshape(-1)
    expected = sum(int(np.size(leaf)) for leaf in leaves)
    if flat.size != expected:
        raise ValueError(
            f"MLP block {name!r}: weights has {flat.size} numbers; this "
            f"architecture has {expected} parameters (layer by layer, each "
            f"weight matrix out x in, row-major, then its bias)."
        )
    if not np.isfinite(flat).all():
        raise ValueError(f"MLP block {name!r}: weights must be finite numbers.")
    out, at = [], 0
    for leaf in leaves:
        size = int(np.size(leaf))
        chunk = flat[at:at + size].reshape(np.shape(leaf))
        out.append(jnp.asarray(chunk, dtype=leaf.dtype))
        at += size
    return eqx.combine(jax.tree_util.tree_unflatten(treedef, out), static)


def mlp_weights(mlp) -> np.ndarray:
    """The flat ``weights`` vector of an ``eqx.nn.MLP`` (the inverse of the ``weights`` parameter)."""
    params, _ = eqx.partition(mlp, eqx.is_array)
    leaves = jax.tree_util.tree_leaves(params)
    return np.concatenate([np.asarray(leaf, dtype=np.float64).reshape(-1) for leaf in leaves])


class MLP(FeedthroughBlock):
    """
    A feedforward neural network block representing an Equinox multi-layer
    perceptron (MLP). The output `y` of the MLP is computed as

    ```
        y = MLP(x, theta)
    ```

    where `theta` are the parameters of the MLP, and `x` is the input to the MLP.
    This block is differentialble w.r.t. the MLP parameters `theta`. Note that `theta`,
    does not include the hyperparameters representing the architecture of the MLP.

    Input ports:
        (0) The input to the MLP.

    Output ports:
        (0) The output of the MLP.

    Parameters:
        in_size (int or "scalar"):
            The dimension of the input to the MLP, or ``"scalar"`` (equinox's
            spelling) for a scalar, shape ``()``, input.
        out_size (int or "scalar"):
            The dimension of the output of the MLP, or ``"scalar"`` for a
            scalar, shape ``()``, output that feeds a scalar input directly.
            A ``"scalar"`` size has the parameters of size 1 (same count,
            same ``weights`` layout, same draw from ``seed``).
        width_size (int):
            The width of every hidden layers of the MLP.
        depth (int):
            The depth of the MLP. This represents the number of hidden layers,
            including the output layer.
        seed (int):
            The seed for the random number generator for initialization of the
            MLP parameters (weights and biases of every layer).
            If None, a random 32-bit seed will be generated.
        activation_str (str):
            The activation function to use after each internal layer of the MLP.
            Possible values are ``"relu"``, ``"sigmoid"``, ``"tanh"``, ``"elu"``,
            ``"swish"``, ``"gelu"``, ``"leaky_relu"``, ``"rbf"``, and
            ``"identity"``. Default is ``"relu"``.
        final_activation_str (str):
            The activation function to use for the output layer of the MLP.
            Same choices as ``activation_str``. Default is ``"identity"``.
        use_bias (bool):
            Whether to add a bias to the internal layers of the MLP.
            Default is True.
        use_final_bias (bool):
            Wheter to add a bias to the output layer of the MLP.
            Default is True.
        file_name (str):
            Optional file name containing the serialized parameters of the MLP.
            If provided, the parameters are loaded from the file, and set as the
            parameters of the MLP. Default is None. The strict loader refuses
            a document that names one; give ``weights`` instead.
        weights (array):
            Optional literal parameters of the MLP, as one flat vector: layer
            by layer from the input, each layer's weight matrix (``out x in``,
            row-major) followed by its bias when the layer has one. Its length
            must be the architecture's parameter count. When given, the
            parameters are exactly these numbers (cast to the network's float
            type) and ``seed`` draws nothing (it defaults to 0), so the same
            weights give the same outputs. Default is None.
    """

    @parameters(
        static=[
            "in_size",
            "out_size",
            "width_size",
            "depth",
            "seed",
            "activation_str",
            "final_activation_str",
            "use_bias",
            "use_final_bias",
            "file_name",
            "weights",
        ],
    )
    def __init__(
        self,
        in_size=None,
        out_size=None,
        width_size=None,
        depth=None,
        seed=None,
        activation_str="relu",
        final_activation_str="identity",
        use_bias=True,
        use_final_bias=True,
        file_name=None,
        weights=None,
        **kwargs,
    ):
        """
        see https://docs.kidger.site/equinox/examples/serialisation/ for rationale
        of implementation here. We can't serialize the activation function, so we
        serialize a string representing a selection for activation function amongst
        a finite set of options.
        """
        super().__init__(None, **kwargs)
        # The Equinox MLP object is built in ``initialize()``, which runs when
        # ``create_context()`` is first called. Seed a sentinel so ``self.mlp``
        # access before then raises a clear error rather than AttributeError
        # (T-B4-followup-mlp-pre-context).
        self._mlp = None

    @property
    def mlp(self):
        """The underlying Equinox ``eqx.nn.MLP`` object.

        Built lazily in :meth:`initialize`, which runs the first time
        ``create_context()`` is called on a diagram containing this block.
        Accessing it before then raises a clear error pointing at
        ``create_context()`` (T-B4-followup-mlp-pre-context).
        """
        if self._mlp is None:
            raise AttributeError(
                f"MLP block {self.name!r}: the underlying Equinox network is "
                f"not built until the block is initialized. Call "
                f"`diagram.create_context()` (or `block.create_context()` for a "
                f"standalone block) first, then access `.mlp`. The architecture "
                f"hyperparameters (in_size / out_size / width_size / depth) are "
                f"available immediately; only the parameterised network object "
                f"is deferred."
            )
        return self._mlp

    def initialize(
        self,
        in_size=None,
        out_size=None,
        width_size=None,
        depth=None,
        seed=None,
        activation_str="relu",
        final_activation_str="identity",
        use_bias=True,
        use_final_bias=True,
        file_name=None,
        weights=None,
        mlp_params=None,
    ):
        # mlp_params is stored as a dynamic parameter.  The guard below
        # (`if "mlp_params" in self.dynamic_parameters`) ensures it is updated
        # rather than overwritten on subsequent calls (e.g. after optimization),
        # so optimized weights survive re-initialization of the block.

        if in_size is None or out_size is None or width_size is None or depth is None:
            raise ValueError("Must specify in_size, out_size, width_size, and depth.")
        else:
            # Cast to int for safety
            in_size = _io_size(in_size, "in_size", self.name)
            out_size = _io_size(out_size, "out_size", self.name)
            width_size = int(width_size)
            depth = int(depth)

        # file_name may come as an empty string through json parsing
        if file_name == "":
            file_name = None

        # Mapping from activation string to callable.
        # Extend here to add new activations; see https://jax.readthedocs.io/en/latest/jax.nn.html
        def _match_activation(activation_str):
            activation_mapping = {
                "relu": jax.nn.relu,
                "sigmoid": jax.nn.sigmoid,
                "tanh": jnp.tanh,
                "elu": jax.nn.elu,
                "swish": jax.nn.silu,
                "gelu": jax.nn.gelu,
                "leaky_relu": jax.nn.leaky_relu,
                "rbf": lambda x: jnp.exp(-(x**2)),
                "identity": lambda x: x,
            }
            if activation_str not in activation_mapping:
                warnings.warn(
                    f"Provided activation function {activation_str} not recognized. "
                    "Using Identity function as activation."
                )
            return activation_mapping.get(activation_str, lambda x: x)

        if weights is not None and file_name is not None:
            raise ValueError("Give the MLP's parameters as weights or as file_name, not both.")
        if weights is not None and seed is None:
            seed = 0  # the literal weights replace every drawn parameter
        seed = (
            np.random.randint(0, 2**32, dtype=np.int64) if seed is None else int(seed)
        )
        self.key = random.PRNGKey(seed)

        # One compiled program (cached per architecture) instead of an eager op
        # and compilation per layer initializer; the weights are the same.
        self._mlp = _mlp_builder(
            in_size,
            out_size,
            width_size,
            depth,
            activation_str,
            final_activation_str,
            bool(use_bias),
            bool(use_final_bias),
            _match_activation,
        )(self.key)

        if file_name is not None:
            with open(file_name, "rb") as fp:
                self._mlp = eqx.tree_deserialise_leaves(fp, self._mlp)

        if weights is not None:
            self._mlp = _with_weights(self._mlp, weights, self.name)

        # partition into a pytree of params and static components
        mlp_params, self.mlp_static = eqx.partition(self._mlp, eqx.is_array)

        if "mlp_params" in self.dynamic_parameters:
            self.dynamic_parameters["mlp_params"].set(mlp_params)
        else:
            self.declare_dynamic_parameter("mlp_params", mlp_params, as_array=False)

        def _eval(inputs, **parameters):
            # One compiled program per architecture, shared by every block and
            # every copy, for eager calls (type checking at context creation)
            # and traced ones alike.
            mlp = eqx.combine(parameters["mlp_params"], self.mlp_static)
            return _mlp_apply()(mlp, inputs)

        self.replace_op(_eval)

    def document_weights(self):
        """The flat ``weights`` vector a model document holds for this network.

        Once the block is built (its context made), the parameters it holds;
        before that, the ``weights`` it was given. None where the parameters
        come from ``file_name``, or from a ``seed`` not yet drawn, which the
        document then holds instead.
        """
        static = {k: p.get() for k, p in self.static_parameters.items()}
        if static.get("file_name"):
            return None
        if "mlp_params" not in self.dynamic_parameters:
            weights = static.get("weights")
            return None if weights is None else np.asarray(weights, dtype=np.float64)
        params = self.dynamic_parameters["mlp_params"].get()
        return np.concatenate(
            [np.asarray(leaf, dtype=np.float64).reshape(-1)
             for leaf in jax.tree_util.tree_leaves(params)]
        )

    def serialize(self, file_name, mlp_params=None):
        """
        Serialize only the parameters of the MLP. Note that the hyperparameters
        representing the architecture of the MLP are not serialized. This is because
        of the following use-cases imagined:
        (i) The user may train the Equinox MLP outside of Jaxonomy. In this case,
        it seems unnecessary to force the user to serialize the hyperparameters of the
        MLP in the strict form chosen by Jaxonomy. It would seem much easier
        for the user to just input these hyperparameters when creating the MLP block
        in Jaxonomy UI, and upload the naturally produced serialized parameters file
        by Equinox.
        (ii) The user may want to train the Equinox MLP within Jaxonomy in a notebook,
        and then use the block within Colimator UI. In this case, while serialization of
        the hyperparameters of the MLP would be a litte more convenient compared
        to manually inputting the hyperparameters in the UI, it seems like a small
        convenience relative to disadvantages of (i). Ideally the user should be
        able to use the API to push the learnt parameters.
        (iii) When we support training in the UI, the hyperparameters are naturally
        serialzed with `declare_configuraton_parameters`, and thus, in this case too,
        only serializatio of the MLP parameters is necessary.

        The choice of an optional `mlp_params` is to enable training of the
        models in a notebook and easily seralizing them for use in the UI.
        """

        if self._mlp is None:
            # The Equinox network is built lazily in ``initialize()``, which
            # normally runs on the first ``create_context()`` call. Build it
            # here from the declared parameters (mirroring
            # ``LeafContextFactory.create_node_context``) so that a
            # freshly-constructed block can be serialized directly.
            self.initialize(**self.parameters)

        if mlp_params is None:
            mlp = self._mlp
        else:
            mlp = eqx.combine(mlp_params, self.mlp_static)
        with open(file_name, "wb") as f:
            eqx.tree_serialise_leaves(f, mlp)
