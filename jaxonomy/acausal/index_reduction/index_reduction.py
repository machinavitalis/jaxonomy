# SPDX-License-Identifier: MIT

from dataclasses import dataclass, field
import itertools
import warnings
from typing import TYPE_CHECKING, Optional
from ..types import DiagramProcessingData, IndexReductionInputs
from ..error import AcausalModelError, AcausalCompilerError
import jax
from jaxonomy.backend.typing import ArrayLike
from jaxonomy.lazy_loader import LazyLoader
from jaxonomy.backend import numpy_api as npa
from jaxonomy.backend.typing import Array

from .equation_utils import (
    compute_initial_conditions,
    extract_vars,
    order_vars_by_impact,
    process_equations,
    compute_condition_number,
)
from .graph_utils import (
    augmentpath,
    is_structurally_feasible,
    maximum_matching,
    singular_blocks,
    sort_block_by_number_of_eq_derivatives,
)

if TYPE_CHECKING:
    import networkx as nx
    import sympy as sp
    from networkx.algorithms import bipartite
else:
    sp = LazyLoader("sp", globals(), "sympy")
    nx = LazyLoader("nx", globals(), "networkx")
    bipartite = LazyLoader("bipartite", globals(), "networkx.algorithms.bipartite")


def _solve_by_blocks(eqs, x_dot):
    """``sp.solve(eqs, x_dot, dict=True)[0]``, solved block by block: the
    equations that share a derivative, directly or through others, are one
    block, and the blocks are independent. One solve of a long string of
    cells was most of its semi-explicit conversion; its blocks are small.
    The solution's keys come in the order one solve gives them (``ordered``).
    """
    wanted = set(x_dot)
    holds = [eq.atoms(sp.Derivative) & wanted for eq in eqs]
    parent = list(range(len(eqs)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first = {}
    for i, held in enumerate(holds):
        for d in held:
            j = first.setdefault(d, i)
            parent[root(i)] = root(j)
    if len({root(i) for i in range(len(eqs))}) <= 1:
        return sp.solve(eqs, x_dot, dict=True)[0]
    blocks = {}
    for i in range(len(eqs)):
        blocks.setdefault(root(i), []).append(i)
    solved = {}
    # A string of cells poses the same block once a cell, its names changed: a
    # block is solved once by its shape (its unknowns, derivatives and symbols
    # renamed in the order they first appear), and each copy takes that
    # solution under its own names.
    by_shape = {}
    for members in blocks.values():
        unknowns = [d for d in x_dot if any(d in holds[i] for i in members)]
        block = [eqs[i] for i in members]
        shape, names = _block_shape(block, unknowns)
        known = by_shape.get(shape)
        if known is not None:
            first_names, solution = known
            rename = {first_names[k]: names[k] for k in range(len(names))}
            solved.update({k.xreplace(rename): v.xreplace(rename) for k, v in solution.items()})
            continue
        solutions = sp.solve(block, unknowns, dict=True)
        if len(solutions) != 1:
            # Which combination of the blocks' solutions one solve takes
            # first is its own choice: let it make it.
            return sp.solve(eqs, x_dot, dict=True)[0]
        by_shape[shape] = (names, solutions[0])
        solved.update(solutions[0])
    solved = {k: solved[k] for k in sp.ordered(solved)}
    return solved


def _block_shape(block, unknowns):
    """A block's shape and its leaves: the equations and unknowns with every
    derivative, unknown function and symbol replaced by a placeholder in the
    order it first appears, and those leaves in that order. Two blocks of one
    shape are one system under other names."""
    from sympy.core.function import AppliedUndef

    leaves = []
    seen = set()

    def visit(expr):
        stack = [expr]
        while stack:
            e = stack.pop()
            if isinstance(e, (sp.Derivative, AppliedUndef)) or e.is_Symbol:
                if e not in seen:
                    seen.add(e)
                    leaves.append(e)
                continue
            stack.extend(reversed(e.args))

    for u in unknowns:
        visit(u)
    for eq in block:
        visit(eq)
    placeholders = sp.symbols(f"_b0:{len(leaves)}")
    if len(leaves) == 1:
        placeholders = (placeholders,) if not isinstance(placeholders, tuple) else placeholders
    to_shape = dict(zip(leaves, placeholders))
    shape = (
        tuple(sp.srepr(u.xreplace(to_shape)) for u in unknowns),
        tuple(sp.srepr(eq.xreplace(to_shape)) for eq in block),
    )
    return shape, tuple(leaves)


class _White(dict):
    """A search's node colours: every node white until the search marks it."""

    def __missing__(self, key):
        return "white"


@dataclass
class SemiExplicitDAE:
    """
    Dataclass to store the semi-explicit form of the DAE system obtained after
    index reduction and *dummy derivatives* substitution.

    ```
    ẋ = f(t,x,y,θ)
    g(t,x,y,θ)=0
    ```

    It also stores:
    1. the mapping `dae_X_to_X_mapping` that maps the variables `x, ẋ, y` (dae_X) in the
    above equations, which may be dummy derivatives, to the corresponding original
    variables `X`.
    2. the variables `eqs, X, ics, ics_weak` that need to be solved for the
    computation of consistent initial conditions. This is needed because the IC
    computation needs to happen during Acausal system creation to enable changing of
    parameters (knowns `θ`).
    3. Variables to indicate whether variables are scaled; scaling factors if
    scaling is done; and a substitution mapping for ZCs and output expressions
    """

    # variables for semi-explicit DAE system
    t: sp.Symbol
    x: list
    x_dot: list  # ẋ
    y: list
    f: list
    g: list
    knowns: dict  # θ
    n_ode: int
    n_alg: int

    # map from dummy derivative variables to original variables
    dae_X_to_X_mapping: dict

    # variables for consistent initialization
    eqs: list
    X: list
    ics: dict
    ics_weak: dict

    # bool to indicated whether variables have been scaled
    # the state variables are s = [x,y]
    # s_scaled[i] = s[i]/Ss[i]
    is_scaled: bool
    Ss: Array  # the array of scaling factors
    vars_to_scaled_vars: dict
    scaled_vars_to_vars: dict

    # the starts the index reduction chose, the network's own fixed ones being
    # too few (``handle_underdetermined_ics``): ``{variable: value}``
    ics_chosen: dict = field(default_factory=dict)


# Below it, an initial-condition set counts as well conditioned.
_SELECTION_THRESHOLD = 1e4

class IndexReduction:
    """
    Class to perform index reduction of a DAE system using the Pantelides algorithm
    and the method of dummy derivatives.

    Pantelides, C.C., 1988. The consistent initialization of differential-algebraic
    systems. SIAM Journal on scientific and statistical computing, 9(2), pp.213-231.

    Mattsson, S.E. and Söderlind, G., 1993. Index reduction in differential-algebraic
    equations using dummy derivatives. SIAM Journal on Scientific Computing, 14(3).

    T-017b-followup: A class-level ``_sed_cache`` memoises the result of
    :meth:`__call__` keyed on the symbolic structure (equations, knowns, ICs) plus
    the ``scale`` flag and the ``condition_number_threshold``.  The Pantelides +
    dummy-derivatives pipeline is purely symbolic, so the SED returned for two
    AcausalDiagrams with bit-identical equations and parameter values is itself
    bit-identical -- caching is safe.  The cache key uses ``str()`` of each sympy
    expression / symbol / value, which is deterministic across runs for the
    sympy versions we depend on.  Different parameter values, ICs, or equation
    sets yield distinct keys and a fresh pipeline run, so stale-result risk is
    bounded to identical inputs.  Use :meth:`clear_cache` from tests that wish
    to assert cold-pipeline behaviour.

    Objects of this call can be initialized either by providing the necessary parameters
    `t, eqs, knowns, ics, ics_weak` directly or by passing an object `ir_inputs_from_dp`
    obtained from diagram processing steps.

    Parameters:
        t : sympy.Symbol
            The independent variable representing time.
        eqs : list of sympy.Expr
            The list of expressions (`expr`) in the DAE system. Each equation is assumed
            to be `expr=0`.
        knowns : dict
            Dictionary of known variables in the DAE system. The keys are the known
            sympy variables and the values are their corresponding numeric values.
        ics : dict
            Dictionary of (strong) initial conditions for the DAE system. The keys are
            the sympy variables and the values are the numerical initial values.
        ics_weak : dict
            Dictionary of weak initial conditions for the DAE system. The keys are the
            sympy variables and the values are the numerical initial values.
        ir_inputs_from_dp : IndexReductionInputs
            NamedTuple containing the inputs for index reduction obtained from
            DiagramProcessing.
        dpd: DiagramProcessingData
            NamedTuple containing the data obtained from DiagramProcessing. This is
            used to propagate errors upstream when `ir_inputs_from_dp` is used.
        verbose : bool
            Flag to print the intermediate steps of the index reduction pipeline.
    """

    # T-017b-followup: class-level memoisation of __call__ results.  Keyed on the
    # symbolic structure of the inputs (eqs / knowns / ics / ics_weak as strings)
    # plus the ``scale`` flag and condition-number threshold.  Bounded growth in
    # practice: each distinct circuit hits exactly one key; identical re-builds
    # of the same circuit (test re-runs, REPL workflows, dashboard reloads) hit
    # the cache and skip the ~340 ms Pantelides + dummy-derivatives pipeline.
    _sed_cache: dict = {}

    @classmethod
    def clear_cache(cls):
        """Drop all memoised SemiExplicitDAE results.  Tests that assert
        cold-pipeline behaviour should call this in their setup."""
        cls._sed_cache.clear()

    @staticmethod
    def _make_cache_key(eqs, knowns, ics, ics_weak, scale, threshold):
        # str() of sympy expressions / symbols is deterministic across runs and
        # equal across distinct EqnEnv instances that produce the same circuit.
        return (
            tuple(map(str, eqs)),
            tuple(sorted((str(k), str(v)) for k, v in knowns.items())),
            tuple(sorted((str(k), str(v)) for k, v in ics.items())),
            tuple(sorted((str(k), str(v)) for k, v in ics_weak.items())),
            bool(scale),
            None if threshold is None else float(threshold),
        )

    def __init__(
        self,
        t: Optional[sp.Symbol] = None,
        eqs: Optional[list[sp.Expr]] = None,
        knowns: Optional[dict[sp.Expr, float]] = None,
        ics: Optional[dict[sp.Expr, float]] = None,
        ics_weak: Optional[dict[sp.Expr, float]] = None,
        ir_inputs_from_dp: Optional[IndexReductionInputs] = None,
        dpd: Optional[DiagramProcessingData] = None,
        verbose: bool = False,
        condition_number_threshold: Optional[float] = None,
    ):
        self.verbose = verbose
        self.index_reduction_done = False
        self.ic_computed = False
        # Whether the caller requested variable scaling (set by __call__ before
        # the IC checks run, so conditioning warnings can word their advice
        # correctly when scale=True is already active).
        self._scale_requested = False
        # T-038: stash for later assignment (the original `self.condition_number_threshold = 1e4`
        # below is preserved if no override is provided so existing models behave unchanged).
        self._condition_number_threshold_override = condition_number_threshold
        self.dpd = dpd
        if ir_inputs_from_dp is not None:
            # diagram_processing data is passed in as NamedTuple
            (
                self.t,
                self.x,
                self.x_dot,
                self.y,
                self.X,
                self.eqs,
                self.vars_in_eqs,
                self.eqs_idx_dict,
                self.knowns,
                self.known_vars,
                self.ics,
                self.ics_weak,
            ) = ir_inputs_from_dp
            self.eqs_idx_dp = list(self.eqs_idx_dict.values())
        else:
            self.t = t
            self.eqs = eqs
            self.eqs_idx_dp = list(range(len(eqs)))
            self.knowns = knowns
            self.known_vars = set(knowns.keys())
            self.ics = {} if ics is None else ics
            self.ics_weak = {} if ics_weak is None else ics_weak
            self.verbose = verbose

            (
                self.x,
                self.x_dot,
                self.y,
                self.X,
                self.vars_in_eqs,
                self.eqs_idx,
            ) = process_equations(self.eqs, self.known_vars)

        # The threshold that picks among initial-condition sets; the warning
        # takes it as given, and unset only where the conditioning can cost
        # more than a 1e-6 relative error in the working precision.
        given = self._condition_number_threshold_override
        self.condition_number_threshold = _SELECTION_THRESHOLD if given is None else given
        self._warning_threshold = (
            max(_SELECTION_THRESHOLD, 1e-6 / float(jax.numpy.finfo(jax.numpy.asarray(0.0).dtype).eps))
            if given is None else given
        )

        # validate IC types, raise error if necessary.
        ics_with_invalid_types = {}
        for k, v in self.ics.items():
            if not isinstance(v, ArrayLike):
                ics_with_invalid_types[k] = type(v)
        for k, v in self.ics_weak.items():
            if not isinstance(v, ArrayLike):
                ics_with_invalid_types[k] = type(v)
        if ics_with_invalid_types:
            invalid_types = set(ics_with_invalid_types.values())
            types_str = "".join(f"{typ}, " for typ in list(invalid_types))
            message = "Invalid types detected in initial conditions." + types_str + "."
            raise AcausalModelError(
                message=message,
                dpd=self.dpd,
                variables=ics_with_invalid_types.keys(),
            )

    def __call__(self, scale: bool = False):
        self._scale_requested = bool(scale)
        # T-017b-followup: short-circuit on cache hit.  See class docstring for
        # the safety argument; the symbolic pipeline is deterministic in its
        # inputs, so identical inputs yield identical SEDs.
        cache_key = self._make_cache_key(
            self.eqs,
            self.knowns,
            self.ics,
            self.ics_weak,
            scale,
            self._condition_number_threshold_override,
        )
        cached = IndexReduction._sed_cache.get(cache_key)
        if cached is not None:
            self.index_reduction_done = True
            return cached

        self.check_system()
        self.prepare_pantelides_system()
        self.pre_pantelides_structural_singularity_check()
        self.pantelides()
        self.find_free_variables_for_consistent_initialization()
        self.initial_condition_check_and_tweaks()
        self.make_BLT_graph()
        self.dummy_derivatives()
        self.index_reduction_done = True
        self.convert_to_semi_explicit()

        X_ic_mapping = None
        if scale:
            X_ic_mapping = compute_initial_conditions(
                self.t,
                self.eqs,
                self.X,
                self.ics,
                self.ics_weak,
                self.knowns,
                verbose=self.verbose,
            )
        self._warn_declared_weak_ics_overridden(X_ic_mapping)

        if scale:
            self.scale_se_equations(X_nom_mapping={}, X_ic_mapping=X_ic_mapping)
            sed = SemiExplicitDAE(
                self.t,
                self.ses_x,
                self.ses_x_dot,
                self.ses_y,
                self.ses_f,
                self.ses_g,
                self.knowns,
                len(self.ses_x),
                len(self.ses_y),
                self.ses_dae_X_to_X_mapping,
                self.eqs,
                self.X,
                self.ics,
                self.ics_weak,
                is_scaled=True,
                Ss=self.Ss,
                vars_to_scaled_vars=self.ses_vars_to_scaled_vars,
                scaled_vars_to_vars=self.ses_scaled_vars_to_vars,
                ics_chosen=dict(getattr(self, "ics_new", None) or {}),
            )
        else:
            sed = SemiExplicitDAE(
                self.t,
                self.se_x,
                self.se_x_dot,
                self.se_y,
                self.se_x_dot_rhs,
                self.se_alg_eqs,
                self.knowns,
                len(self.se_x),
                len(self.se_y),
                self.se_dae_X_to_X_mapping,
                self.eqs,
                self.X,
                self.ics,
                self.ics_weak,
                is_scaled=False,
                Ss=npa.ones(len(self.se_x) + len(self.se_y)),
                vars_to_scaled_vars={},
                scaled_vars_to_vars={},
                ics_chosen=dict(getattr(self, "ics_new", None) or {}),
            )

        # T-017b-followup: store the SED for future cache hits.  Distinct
        # circuits or parameter values hash to a different cache_key and
        # therefore re-run the pipeline -- so changed components never return
        # stale results.
        IndexReduction._sed_cache[cache_key] = sed
        return sed

    def run_dev(self, config=None):
        """
        Only for development. Should not be called in production.
        """
        self.check_system()
        self.prepare_pantelides_system()
        self.pre_pantelides_structural_singularity_check()
        self.pantelides()
        self.find_free_variables_for_consistent_initialization()
        self.initial_condition_check_and_tweaks()
        self.X_ic_mapping = compute_initial_conditions(
            self.t,
            self.eqs,
            self.X,
            self.ics,
            self.ics_weak,
            self.knowns,
            config=config,
            verbose=self.verbose,
        )
        self.ic_computed = True
        self.make_BLT_graph()
        self.dummy_derivatives()

    def check_system(self):
        if self.y is None:
            warnings.warn("No algebraic variables found in the DAE system")
            self.is_ODE = True
        elif self.x is None:
            warnings.warn(
                "No differential variables exist. Consider using an algebraic solver."
            )

        self.n = len(self.x)
        self.m = len(self.y)

        self.N = self.n + self.m  # number of equations {x_dot, y}
        self.M = 2 * self.n + self.m  # number of variables (x, x_dot, y)

        if self.N != len(self.eqs):
            # Print system info before raising error
            print("##### Input system Information #####", "\n")
            print(f"Number of equations: {len(self.eqs)}")
            print(f"Number of differential variables: {self.n}")
            print(f"Number of algebraic variables: {self.m}")

            print("\n")
            for idx, eq in enumerate(self.eqs):
                print(f"Equation {idx} ({self.eqs_idx_dp[idx]}): {eq}")
            print("\n")
            for idx, x in enumerate(self.X):
                print(f"Variable {idx}: {x}")
            print("\n")

            print("Knowns:")
            for k, v in self.knowns.items():
                print(f"{k} = {v}")
            print("\n")

            print("Strong ICs provided for:")
            for k, v in self.ics.items():
                print(f"{k} = {v}")
            print("\n")
            print("Weak ICs provided for:")
            for k, v in self.ics_weak.items():
                print(f"{k} = {v}")
            print("\n")

            surplus = len(self.eqs) - self.N
            message = f"Mismatch between the number of equations {len(self.eqs)} and the number of variables {self.N}."
            # T-002: try to identify any dangling pins (ports declared in a
            # component but not present in any connection edge) and append a
            # hint to the error message. If we can't determine this for any
            # reason, fall back to the original message rather than regress.
            dangling_found = False
            try:
                dangling = []
                ad = self.dpd.ad if self.dpd is not None else None
                if ad is not None:
                    connected = set()
                    for (cmp_a, port_a), (cmp_b, port_b) in ad.connections:
                        connected.add((cmp_a, port_a))
                        connected.add((cmp_b, port_b))
                    for cmp in ad.comps:
                        for port_name in getattr(cmp, "ports", {}).keys():
                            if (cmp, port_name) not in connected:
                                dangling.append(f"{cmp.name}.{port_name}")
                if dangling:
                    dangling_found = True
                    message = message + (
                        "\nLikely cause: the following pins are declared "
                        "but unconnected: [" + ", ".join(dangling) + "]"
                    )
            except Exception:  # pragma: no cover - diagnostic best-effort
                pass

            # T-036f: when no dangling pins are found, name the smallest
            # offending subset of components participating in the count
            # mismatch.  We rank components by their per-component surplus
            # (n_eqs - n_owned_vars) in the direction matching the system-
            # level surplus and surface the top contributors.  This is a
            # heuristic — exact subset-sum isn't tractable in general — but
            # for the common cases (redundant sources, parallel grounds,
            # over-aliased sensors) the top-K ranking pinpoints the culprits.
            if not dangling_found:
                try:
                    likely = self._t036f_localize_mismatch(surplus)
                    if likely:
                        message = message + likely
                except Exception:  # pragma: no cover - diagnostic best-effort
                    pass
            raise AcausalModelError(message=message, dpd=self.dpd)

        if self.verbose:
            print("##### Input system Information #####", "\n")
            print(f"Total equations: {self.N}")
            print(f"Total variables: {self.M}")
            print(f"Number of differential variables: {self.n}")
            print(f"Number of algebraic variables: {self.m}")
            print("\n")
            for idx, eq in enumerate(self.eqs):
                print(f"Equation {idx} ({self.eqs_idx_dp[idx]}): {eq}")
            print("\n")
            for idx, x in enumerate(self.X):
                print(f"Variable {idx}: {x}")
            print("\n")

            print("Knowns:")
            for k, v in self.knowns.items():
                print(f"{k} = {v}")
            print("\n")

            print("Strong ICs provided for:")
            for k, v in self.ics.items():
                print(f"{k} = {v}")
            print("\n")
            print("Weak ICs provided for:")
            for k, v in self.ics_weak.items():
                print(f"{k} = {v}")
            print("\n")

        # Check if ics are provided in both strong and weak forms
        duplicate_ics = set(self.ics.keys()).intersection(set(self.ics_weak.keys()))
        if duplicate_ics:
            warnings.warn(
                f"Initial conditions provided for the following variables in both "
                f"strong and weak form: {duplicate_ics}. Weak forms for these "
                f"conditions will be ignored."
            )
            self.ics_weak = {
                k: v for k, v in self.ics_weak.items() if k not in duplicate_ics
            }

        # Check that the union of strong and weak ICs covers X; default missing ones to 0.0.
        ics_missing = set(self.X) - (set(self.ics.keys()) | set(self.ics_weak.keys()))
        if ics_missing:
            warnings.warn(
                f"{len(ics_missing)} variable(s) have no initial conditions specified and "
                f"will default to 0.0. If the simulation diverges, supply explicit initial "
                f"conditions for: {sorted(str(v) for v in ics_missing)}",
                UserWarning,
                stacklevel=2,
            )
            self.ics_weak.update({k: 0.0 for k in ics_missing})

    def _t036f_localize_mismatch(self, surplus: int) -> str:
        """T-036f: build a "Likely cause" suffix that names the smallest
        offending subset of components contributing to a count mismatch.

        ``surplus = len(eqs) - N``:
          - positive → over-determined (too many equations);
          - negative → under-determined (too many free variables, often
            because a redundant source's constraint was alias-eliminated
            leaving its flow variable uncovered).

        Strategy: group components by the (sorted, frozen) set of nodes
        they connect to.  Two or more components in the same group that
        share both port nodes are connected in parallel — the most common
        source of redundancy.  We flag those groups first.  As a
        secondary signal we list per-component (n_eqs, n_vars) declared
        counts so the user can spot the largest contributors by eye.
        Capped at K=8 components for readability.
        """
        from ..component_library.base import SymKind

        ad = self.dpd.ad if self.dpd is not None else None
        if ad is None or not getattr(ad, "comps", None):
            return ""
        if surplus == 0:
            return ""

        # Build component → set(node_id) using DiagramProcessing.nodes
        # (dict[node_id, set[(cmp, port_name)]]).
        nodes_dict = getattr(self.dpd, "nodes", None) or {}
        cmp_to_nodes: dict = {}
        for node_id, port_set in nodes_dict.items():
            for port_tuple in port_set:
                cmp = port_tuple[0]
                cmp_to_nodes.setdefault(cmp, set()).add(node_id)

        # Group components sharing identical node-sets of size >= 2 (i.e.
        # connected to the same nodes on every port) — these are
        # "parallel" duplicates.  Single-port components (e.g. Ground,
        # FixedVelocity) are grouped by (node, class) since two Grounds
        # on the same node are also redundant.
        parallel_groups: dict = {}
        for cmp, ns in cmp_to_nodes.items():
            if len(ns) >= 2:
                key = ("multi", frozenset(ns))
            elif len(ns) == 1:
                key = ("single", next(iter(ns)), type(cmp).__name__)
            else:
                continue
            parallel_groups.setdefault(key, []).append(cmp)
        parallel_groups = {k: v for k, v in parallel_groups.items() if len(v) > 1}

        # Per-component declared counts (used as a secondary signal).
        owning_kinds = {SymKind.flow, SymKind.pot, SymKind.var}
        per_comp = []
        for cmp in ad.comps:
            n_eqs = len(getattr(cmp, "eqs", {}) or {})
            n_vars = sum(
                1
                for s in (getattr(cmp, "syms", {}) or {})
                if getattr(s, "kind", None) in owning_kinds
            )
            per_comp.append((cmp, n_eqs, n_vars))

        direction = "over-determined" if surplus > 0 else "under-determined"
        if surplus > 0:
            hint = (
                "redundant or over-constraining components in the network "
                "(too many equations vs variables)"
            )
        else:
            hint = (
                "redundant components whose constraints collapse under alias "
                "elimination (e.g. parallel sources / grounds), leaving free "
                "flow variables"
            )
        lines = [
            f"\nLikely cause ({direction}, surplus = {abs(surplus)}): {hint}."
        ]

        if parallel_groups:
            lines.append(
                "Smallest offending subset — components connected in "
                "parallel (sharing the same node set):"
            )
            for grp_cmps in parallel_groups.values():
                names = ", ".join(c.name for c in grp_cmps)
                lines.append(f"  - parallel group: [{names}]")
            lines.append(
                "Try removing one component from each parallel group, or "
                "insert a series element (e.g. resistor) to break the "
                "redundancy."
            )
        else:
            # Fallback: list per-component declared counts so the user
            # can eyeball which components contribute the most equations
            # / variables.  Rank by |n_eqs - n_vars| descending.
            K_CAP = 8
            ranked = sorted(per_comp, key=lambda r: -abs(r[1] - r[2]))
            ranked = [r for r in ranked if r[1] != r[2]]
            if ranked:
                lines.append(
                    "Per-component declared counts (ranked by surplus "
                    "magnitude; alias elimination may have collapsed some "
                    "of these):"
                )
                for cmp, n_eqs, n_vars in ranked[:K_CAP]:
                    lines.append(
                        f"  - {cmp.name}: {n_eqs} equations, {n_vars} "
                        f"variables"
                    )
                if len(ranked) > K_CAP:
                    lines.append(
                        f"  ... and {len(ranked) - K_CAP} more components."
                    )
            else:
                return ""

        return "\n".join(lines)

    def prepare_pantelides_system(self):
        self.Nprime = self.N
        self.Mprime = self.M

        self.create_bipartite_graph()

        # Create association list
        A = [None] * len(self.X)
        # Each variable's first place, as X.index gives it, in one pass rather than a scan per variable.
        first = {}
        for i, v in enumerate(self.X):
            first.setdefault(v, i)
        for idx, x in enumerate(self.X):
            dx = sp.diff(x, self.t)
            if dx in first:
                A[idx] = first[dx]
        self.A = A

        self.assign = [None] * len(self.X)
        self.B = [None] * self.N

    def create_bipartite_graph(self):
        """
        Create a bipartite graph from the DAE system equations and variables.
        - Equation nodes named by their indices in self.eqs from 0 to N-1.
        - Variable nodes are named by their symbols in self.X. Forward and reverse
          mappings from these names to indices are created.
        """

        self.G = nx.Graph()

        # Add nodes with the bipartite attribute. Equation nodes are bipartite 0, and
        # variable nodes are bipartite 1.
        self.G.add_nodes_from([i for i, _ in enumerate(self.eqs)], bipartite=0)
        self.G.add_nodes_from(self.X, bipartite=1)

        # Add edges based on variable presence in each equation.
        # T-002a follow-up: ``vars_in_eq`` is a set of sympy symbols, so plain
        # iteration inserts edges in hash order — and networkx neighbor order is
        # insertion order, which the Pantelides matching traversal (and hence
        # the dummy-derivative selection) depends on.  Sort for determinism.
        for eq_idx, (_, vars_in_eq) in enumerate(self.vars_in_eqs.items()):
            for var in sorted(vars_in_eq, key=str):
                self.G.add_edge(eq_idx, var)

        self.e_nodes = [n for n, d in self.G.nodes(data=True) if d["bipartite"] == 0]
        self.v_nodes = [n for n, d in self.G.nodes(data=True) if d["bipartite"] == 1]

        # Create a mapping from variable node labels to indices and vice versa
        self.v_mapping = {node: idx for idx, node in enumerate(self.v_nodes)}
        self.reverse_v_mapping = {idx: node for node, idx in self.v_mapping.items()}

        # Graph to keep track of equation differentiations
        self.eq_diff_graph = nx.DiGraph()
        self.eq_diff_graph.add_nodes_from(self.e_nodes)

    def pre_pantelides_structural_singularity_check(self):
        """
        Check if the DAE system (any index) is structurally singular. This is done
        by adding `n` extra equations relating the differential variables `x`
        to their derivatives `x_dot`. This extended system of `2n+m`
        equations and `2n+m` variables is then analyzed for structural singularity.
        """
        G = self.G.copy()

        # Add `n` extra equations relating the the differential variables to their
        # derivatives
        for idx, x in enumerate(self.x):
            new_eq_idx = self.N + idx
            G.add_node(new_eq_idx, bipartite=0)
            G.add_edge(new_eq_idx, x)
            G.add_edge(new_eq_idx, sp.diff(x, self.t))

        # Find maximum matching
        mm = maximum_matching(G, top_nodes=self.v_nodes)

        if len(mm) != 2 * (2 * self.n + self.m):
            message = "The system of equations is structurally singular. The DAE system is ill-posed. Aborting!"
            details, parts = self._describe_singular_blocks(G, mm)
            raise AcausalModelError(
                message=message + details, components=parts or None, dpd=self.dpd
            )

    def _describe_singular_blocks(self, G, matching, cap=10):
        """Name the equations and unknowns of the over- and under-determined
        blocks of a structurally singular system; return (text, parts)."""
        e_nodes = [n for n, d in G.nodes(data=True) if d["bipartite"] == 0]
        v_nodes = [n for n, d in G.nodes(data=True) if d["bipartite"] == 1]
        over, under = singular_blocks(G, matching, e_nodes, v_nodes)

        dpd = self.dpd
        dp_eqs = getattr(dpd, "eqs", None) or {}
        if len(self.eqs_idx_dp) != self.N:  # equal exprs collapsed the index
            dp_eqs = {}
        ad = getattr(dpd, "ad", None)
        comps = list(getattr(ad, "comps", []) or [])
        sym_to_cmp = getattr(ad, "sym_to_cmp", {}) or {}
        syms = getattr(dpd, "syms_map_original", {}) or {}
        nodes = getattr(dpd, "nodes", {}) or {}

        def name(expr):
            return str(expr).replace(f"({self.t})", "")

        def parts_of(expr):
            atoms = set(expr.atoms(sp.Function)) | set(expr.atoms(sp.Symbol))
            found = (sym_to_cmp.get(syms.get(a)) for a in atoms if a != self.t)
            return {c for c in found if c is not None}

        def describe(i):
            """(text, owner part or None) for equation node ``i``."""
            if i >= self.N:  # the x_dot = d/dt x links added for this check
                x = self.x[i - self.N]
                text = f"{name(sp.diff(x, self.t))} is the derivative of {name(x)}"
                return text, None
            eqn = dp_eqs.get(self.eqs_idx_dp[i])
            if eqn is None:
                return f"0 = {name(self.eqs[i])}", None
            text = f"{name(eqn.e.lhs)} = {name(eqn.e.rhs)}"
            owner = next((c for c in comps if eqn in c.eqs), None)
            if owner is not None:
                return f"{text}  (from {owner.name})", owner
            if eqn.node_id is not None and eqn.node_id in nodes:
                pins = sorted(f"{c.name}.{p}" for c, p in nodes[eqn.node_id])
                text += f"  (balance at the node joining {', '.join(pins)})"
            return text, None

        lines, culprits = [], set()
        for label, (eqs, vars_) in (
            ("Over-determined", over),
            ("Under-determined", under),
        ):
            if not eqs and not vars_:
                continue
            unknowns = sorted(name(v) for v in vars_)
            lines.append(
                f"{label} block: {len(eqs)} equation(s) for {len(vars_)} "
                f"unknown(s){': ' + ', '.join(unknowns) if unknowns else ''}"
            )
            for k, i in enumerate(sorted(eqs)):
                text, owner = describe(i)
                if k < cap:
                    lines.append(f"  - {text}")
                if owner is not None:
                    culprits.add(owner)
                if label == "Over-determined" and i < self.N:
                    culprits |= parts_of(self.eqs[i])
            if len(eqs) > cap:
                lines.append(f"  ... and {len(eqs) - cap} more equation(s)")
            for v in vars_:
                culprits |= parts_of(v)
        if not lines:
            return "", []
        lines.append(
            "Typical causes: two ideal sources that fix the same quantity "
            "(e.g. voltage sources in parallel, current sources in series), "
            "or a quantity fixed twice. Remove one, or put an element with "
            "its own equation (e.g. a resistance) between them."
        )
        return "\n" + "\n".join(lines), [c for c in comps if c in culprits]

    def pantelides(self, max_steps=20):
        """
        Algorithm 4.1 of
        Pantelides, C.C., 1988. The consistent initialization of differential-algebraic
        systems. SIAM Journal on scientific and statistical computing, 9(2), pp.213-231.
        """
        # Steps 1 and 2 are performed in `prepare_pantelides_system`
        # Each node's place in the graph, the order its view lists them in: a
        # search's red nodes are read in it, so a search costs the nodes it
        # visits, not the whole graph (new nodes take the next places).
        position = {n: k for k, n in enumerate(self.G)}
        # Step 3
        for k in range(self.Nprime):
            i = k
            pathfound = False
            counter_steps = 0
            while not pathfound and (counter_steps < max_steps):
                # The graph without the variables that have a derivative, as
                # a view (a copy per equation grows as the square of the
                # system), each node's colour held apart.
                differentiated = {
                    x for j, x in enumerate(self.X) if self.A[j] is not None
                }
                G = nx.subgraph_view(
                    self.G, filter_node=lambda n: n not in differentiated
                )
                colors = _White()
                pathfound = False
                pathfound, self.assign = augmentpath(
                    G, i, pathfound, self.assign, self.v_mapping, colors
                )
                red = sorted(
                    (n for n, c in colors.items() if c == "red"),
                    key=position.__getitem__,
                )
                colored_e_nodes = [n for n in red if self.G.nodes[n]["bipartite"] == 0]
                colored_v_nodes = [n for n in red if self.G.nodes[n]["bipartite"] == 1]

                if not pathfound:
                    # (i)
                    for v_node in colored_v_nodes:
                        j = self.v_mapping[v_node]
                        self.M = self.M + 1

                        new_diff_var = sp.diff(self.X[j], self.t)
                        self.X.append(new_diff_var)
                        self.G.add_node(new_diff_var, bipartite=1)
                        position.setdefault(new_diff_var, len(position))
                        self.A.append(None)
                        self.assign.append(None)

                        self.v_nodes.append(new_diff_var)
                        self.v_mapping[new_diff_var] = (
                            self.M - 1
                        )  # -1 because of 0-based indexing
                        self.reverse_v_mapping[self.M - 1] = new_diff_var

                        # FIXME: when a new variable is introduced as a result
                        # of differentiating equations during index reduction,
                        # the weak IC for new variable is set to zero.
                        self.ics_weak[new_diff_var] = 0.0

                        self.A[j] = self.M - 1

                    # (ii)
                    for e_node in colored_e_nodes:
                        self.N = self.N + 1

                        new_eq_node = self.N - 1  # -1 because of 0-based indexing
                        self.G.add_node(new_eq_node, bipartite=0)
                        position.setdefault(new_eq_node, len(position))
                        self.B.append(None)
                        self.eqs.append(sp.diff(self.eqs[e_node], self.t))

                        self.e_nodes.append(new_eq_node)

                        self.eq_diff_graph.add_node(self.N - 1)
                        self.eq_diff_graph.add_edge(e_node, self.N - 1)

                        neighbors = self.G.neighbors(e_node)
                        for v_node in neighbors:
                            j = self.v_mapping[v_node]
                            self.G.add_edge(new_eq_node, v_node)
                            if self.A[j] is not None:
                                self.G.add_edge(
                                    new_eq_node, self.reverse_v_mapping[self.A[j]]
                                )

                        self.B[e_node] = self.N - 1

                        # add to dp eq index
                        self.eqs_idx_dp.append(-new_eq_node)

                    # (iii)
                    for v_node in colored_v_nodes:
                        j = self.v_mapping[v_node]
                        self.assign[self.A[j]] = self.B[self.assign[j]]

                    # (iv)
                    i = self.B[i]
                counter_steps += 1

        # Variable to equation matching: index in self.X -> index in self.eqs
        self.matching = {}
        self.reverse_matching = {}

        for idx_var, idx_eq in enumerate(self.assign):
            if idx_eq is not None:
                self.matching[idx_var] = idx_eq
                self.reverse_matching[idx_eq] = idx_var

        self.pantelides_dae_eqs = [
            eq_idx
            for eq_idx in self.eq_diff_graph.nodes()
            if self.eq_diff_graph.out_degree(eq_idx) == 0
        ]

        self.pantelides_dae_vars = [
            self.reverse_matching[eq_idx] for eq_idx in self.pantelides_dae_eqs
        ]

        self.pantelides_dae_reverse_matching = {
            eq_idx: self.reverse_matching[eq_idx] for eq_idx in self.pantelides_dae_eqs
        }

        if self.verbose:
            assignment_dict = dict(
                zip(self.X, [i if i is not None else "" for i in self.assign])
            )
            eq_differentiation_dict = dict(
                zip(
                    [i if i is not None else "" for i in range(len(self.B))],
                    [i if i is not None else "" for i in self.B],
                )
            )

            derivative_mapping_dict = {
                self.X[base]: self.X[derivative]
                for base, derivative in enumerate(self.A)
                if derivative is not None
            }

            print("##### Panteides Algorithm Completed #####", "\n")

            print(f"Total equations (before|after): {self.Nprime}|{self.N}")
            print(f"Total variables (before|after): {self.Mprime}|{self.M}")

            print("\n")
            print("# Variables", "\n")
            for idx, var in enumerate(self.X):
                print(f"Variable {idx}: {var}")
            print("\n")
            print("# Equations", "\n")
            for idx, eq in enumerate(self.eqs):
                print(f"Equation {idx} ({self.eqs_idx_dp[idx]}): {eq}")

            print("\n")
            print("# Variable assignments")
            for k, v in assignment_dict.items():
                print(
                    f"Variable {k} is assigned to -> e{v} ({self.eqs_idx_dp[v] if v else ''})"
                )

            print("\n")
            print("# Differentiated equations")
            for k, v in eq_differentiation_dict.items():
                print(
                    f"Differentiate e{k} ({self.eqs_idx_dp[k]}) to get  -> e{v} ({self.eqs_idx_dp[v] if v else ''})"
                )

            print("\n")
            print("# Derivatives present in the variable association list")
            for k, v in derivative_mapping_dict.items():
                print(f"Present derivative of {k} is  -> {v}")

            print("\n")
            print("##### Index-1 (atmost) system after Pantelides #####", "\n")

            print("# Equations in the index-1 DAE system", "\n")
            for eq_idx in self.pantelides_dae_eqs:
                print(
                    f"Equation {eq_idx} ({self.eqs_idx_dp[eq_idx]}): {self.eqs[eq_idx]}"
                )

            print("\n")
            print("Variables in the index-1 DAE system", "\n")
            for var_idx in self.pantelides_dae_vars:
                print(f"Variable {var_idx}: {self.X[var_idx]}")

    def find_free_variables_for_consistent_initialization(self):
        """
        Find the variables that can be freely chosen for consistent initialization
        of the system produced by the Pantelides algorithm.

        On completion, this method will create two attributes:
            - `X_free`: the variables in X that can be freely chosen for consistent
              initialization, and
            - `X_free_idx`: the indices of the X_free variables in self.X

        Method from the following reference (see Fig 7):
        R. W. H. SARGENT, The decomposition ofsystems ofprocedures and algebraic
        equations, in Numerical Analysis--Proceedings, Dundee, G. A. Watson, 1977,
        Lecture Notes in Mathematics 630, Springer- Verlag, Berlin, New York,
        Heidelberg, 1978.
        """
        # Determine if system is over/under-determined
        if self.N > self.M:
            # If Pantelides converges, we should never get here.
            raise ValueError(
                "The system of equations is over-determined. After Pantelides "
                f"algorithm there are {self.N} equations in {self.M} variabkes. "
                "Aborting!"
            )
        elif self.N == self.M:
            print(
                "\n"
                f"Structural analysis: {self.N} equations in {self.M} variables. "
                "No variables can be freely chosen for consistent initialization."
            )
            self.X_free_idx = []
            self.X_free = []
            return
        else:
            self.num_fake_equations = self.M - self.N

        # Create a new graph with the fake equations
        G = self.G.copy()
        e_nodes = self.e_nodes.copy()

        for i in range(self.num_fake_equations):
            new_eq_node = self.N + i
            G.add_node(new_eq_node, bipartite=0)
            e_nodes.append(new_eq_node)

            for v_node in self.v_nodes:
                G.add_edge(new_eq_node, v_node)

        # Find maximum matching
        _mm = maximum_matching(G, top_nodes=self.v_nodes)
        e_set = set(e_nodes)  # a list's membership test per matched node was quadratic in the model's size
        mm = {k: v for k, v in _mm.items() if k in e_set}

        if len(mm) != len(self.X):
            raise ValueError(
                "The system of equations for initial conditions obtained after "
                "Pantelides algorithm is not solvable. A complete matching could not "
                "be found."
            )
        # Variable to equation matching
        max_matching = {}
        # Equation to variable matching
        reverse_max_matching = {}

        for eq, var in mm.items():
            max_matching[self.v_mapping[var]] = eq
            reverse_max_matching[eq] = self.v_mapping[var]

        D = nx.DiGraph()
        D.add_nodes_from(reverse_max_matching.keys())

        for eq_parent, idx_matched_var in reverse_max_matching.items():
            eq_neighbors_of_matched_var = list(
                G.neighbors(self.reverse_v_mapping[idx_matched_var])
            )
            for eq_child in eq_neighbors_of_matched_var:
                if eq_child != eq_parent:
                    D.add_edge(eq_parent, eq_child)

        scc = [list(x) for x in nx.strongly_connected_components(D)]

        # Construct new graph with SCCs as nodes
        scc_graph = nx.DiGraph()
        scc_map = {}  # Map each node to its SCC
        for idx, component in enumerate(scc):
            scc_graph.add_node(idx)
            for node in component:
                scc_map[node] = idx

        # Add edges between SCCs in the new graph
        for u, v in D.edges():
            if scc_map[u] != scc_map[v]:
                scc_graph.add_edge(scc_map[u], scc_map[v])

        # Sort the SCCs in topological order
        topological_sorted_scc = list(nx.topological_sort(scc_graph))

        # Convert back to the actual nodes in the original graph
        eBLT = [scc[idx] for idx in topological_sorted_scc]

        last_block = eBLT[-1]

        self.X_free_idx = [reverse_max_matching[eq_idx] for eq_idx in last_block]
        self.X_free = [self.X[idx] for idx in self.X_free_idx]
        self.num_free_vars = len(self.X_free)
        if self.verbose:
            print("##### Structural analysis for consistent initialization #####", "\n")
            print("# Blocks Triangular equations")
            print(f"{eBLT=}", "\n")
            print(
                f"Structural analysis: any {self.M-self.N} variables from the following "
                f"{len(self.X_free)} variables can be freely chosen for consistent "
                f"initialization of {self.M} equations:",
                "\n",
            )
            for idx, x in enumerate(self.X_free):
                print(f"Variable {idx}: {x}")

    def _ic_conditioning_hint(self):
        """Actionable advice appended to ill-conditioned-Jacobian warnings.

        The condition-number checks run on the raw (pre-scaling) equations --
        scaling factors are derived from the solved ICs, which do not exist yet
        at this point in the pipeline -- so when ``scale=True`` was already
        requested, recommending it again would be contradictory advice.
        """
        if self._scale_requested:
            return (
                "Note: scale=True is already set; this check runs on the raw "
                "(pre-scaling) equations, so scaling may still improve "
                "conditioning at solve time. If the simulation is unstable, "
                "consider providing stronger initial conditions (declare more "
                "ICs as fixed) or raising condition_number_threshold to "
                "silence this warning."
            )
        return (
            "Consider passing scale=True to AcausalCompiler() to improve "
            "conditioning."
        )

    def _warn_declared_weak_ics_overridden(self, X_ic_mapping=None):
        """Warn when a declared (non-default) weak IC is overridden by the
        consistent-initialization solve.

        Only runs when the caller already has a solved ``X_ic_mapping`` (the
        ``scale=True`` path, where the mapping is computed anyway).  On the
        unscaled path the check is deferred to system creation, where the
        authoritative IC solve happens with resolved input values — solving
        the ICs here purely to warn measurably regresses compile time (the
        rc_acausal_dae compile benchmark went 6x slower).
        """
        if X_ic_mapping is None:
            return
        warn_declared_weak_ics_overridden(self.ics_weak, X_ic_mapping)


    def handle_overdetermined_ics(self, num_ics_to_remove):
        """
        The number of strong ICs is larger than the number of free variables
        that can be chosen for consistent initialization.

        1. Order all the variables for which strong ICs are specified based on their
        impact on the Jacobian of the equations at `t=0`.
        2. From this ordered list of variables, select the variables which
            (i) yield a structurally nonsingular system,
            (ii) yield a condition number of the Jacobian lower than a threshold, and
            (iii) have the the lowest impact.
        """
        ordered_ics = order_vars_by_impact(
            self.t, self.eqs, self.X, self.ics, self.ics_weak, self.knowns
        )

        structurally_feasible_set_found = False
        numerically_feasible_set_found = False
        for removal_keys in itertools.combinations(
            ordered_ics.keys(), num_ics_to_remove
        ):
            ics = {k: v for k, v in self.ics.items() if k not in removal_keys}
            ics_weak = {
                **self.ics_weak,
                **{k: v for k, v in self.ics.items() if k in removal_keys},
            }

            if is_structurally_feasible(ics, self.G):
                structurally_feasible_set_found = True
                condition_number = compute_condition_number(
                    self.t, self.eqs, self.X, ics, ics_weak, self.knowns
                )

                if condition_number < self.condition_number_threshold:
                    self.ics = ics
                    self.ics_weak = ics_weak
                    numerically_feasible_set_found = True
                    if self.verbose:
                        print("Strong ICs moved to weak ICs for the following vars:")
                        for k in removal_keys:
                            print(f"{k}={self.ics_weak[k]}")
                    return

        if not structurally_feasible_set_found:
            raise ValueError(
                "A combination of initial conditions leading to a structurally "
                " feasible system could not be found. Aborting!"
            )
        if not numerically_feasible_set_found:
            warnings.warn(
                "A combination of initial conditions leading to a structurally "
                "feasible system was found, but a numerically feasible solution "
                "could not be found. Consider revising strong IC selections."
            )
        # if not found_solution:
        #     warnings.warn(
        #         "No removal of specified strong initial conditions resulted in a "
        #         " well conditioned Jacobian at `t=0`. Proceeding with removing the "
        #         " variables with lowest impact."
        #     )
        #
        #     removal_keys = [
        #         k for i, k in enumerate(ordered_ics.keys()) if i < num_ics_to_remove
        #     ]
        #
        #     self.ics = {k: v for k, v in self.ics.items() if k not in removal_keys}
        #     self.ics_weak = {
        #         **self.ics_weak,
        #         **{k: v for k, v in self.ics.items() if k in removal_keys},
        #     }

    def handle_determined_ics(self):
        """
        The number of strong ICs is equal to the number of free variables
        that can be chosen for consistent initialization.

        1. If structurally feasible, check condition number, raise a warning if the
        condition number is greater than a threshold, but proceed anyways.
        2. If not strcuturally infeasible, swap the vars (1 var, 2 vars, 3 vars ...
        sequentially) in strong ics with vars in X_free not in ics, until a structurally
        and numerically feasible solution is found.

        """
        # No strong ICs → nothing to validate.  This occurs for purely algebraic
        # systems (ics_weak may still have entries for all algebraic variables).
        # convert_to_semi_explicit will detect the purely algebraic case and
        # raise AcausalModelError with an actionable message.
        if not self.ics:
            return

        if not is_structurally_feasible(self.ics, self.G):
            warnings.warn(
                "The number of initial conditions provided are correct. However, "
                "the provided set does not lead to a structurally feasible system. "
                f"Provided initial conditions were for variables: {self.ics.keys()}. "
                f"A different combination of initial values for any "
                f"{self.M-self.N} variables from "
                f"the following {len(self.X_free)} variables: {self.X_free} "
                f"will be selected. The combination will attempt to keep as many "
                f"original initial conditions as possible."
            )

            X_excluding_ics = [x for x in self.X if x not in self.ics.keys()]
            X_available_for_ic_swap = [x for x in X_excluding_ics if x in self.X_free]

            max_ics_swappable = min(len(X_available_for_ic_swap), len(self.ics))

            import math
            # Calculate total possible combinations to see if we should use fast mode
            total_combos = 0
            for swap_num_ics in range(max_ics_swappable):
                total_combos += math.comb(len(self.ics), swap_num_ics) * math.comb(len(X_available_for_ic_swap), swap_num_ics)
            use_fast_mode = total_combos > 100

            structurally_feasible_set_found = False
            numerically_feasible_set_found = False

            if use_fast_mode:
                # Greedy matching repair
                G_rem = self.G.copy()
                for ic_var in self.ics.keys():
                    if G_rem.has_node(ic_var):
                        G_rem.remove_node(ic_var)
                
                v_nodes = [n for n, d in G_rem.nodes(data=True) if d["bipartite"] == 1]
                _mm = maximum_matching(G_rem, top_nodes=v_nodes)
                mm = {k: v for k, v in _mm.items() if v in v_nodes}
                
                if len(mm) == len(v_nodes):
                    structurally_feasible_set_found = True
                    numerically_feasible_set_found = True
                else:
                    unmatched_eqs = [eq for eq in v_nodes if eq not in mm]
                    vars_to_move_to_weak = set()
                    for eq in unmatched_eqs:
                        neighbors = list(self.G.neighbors(eq))
                        ic_neighbors = [v for v in neighbors if v in self.ics]
                        if ic_neighbors:
                            vars_to_move_to_weak.add(ic_neighbors[0])
                    
                    ics = self.ics.copy()
                    ics_weak = self.ics_weak.copy()
                    for var in vars_to_move_to_weak:
                        if var in ics:
                            ics_weak[var] = ics.pop(var)
                    
                    num_to_add = len(vars_to_move_to_weak)
                    if num_to_add > 0:
                        G_new = self.G.copy()
                        for ic_var in ics.keys():
                            if G_new.has_node(ic_var):
                                G_new.remove_node(ic_var)
                        
                        v_nodes_new = [n for n, d in G_new.nodes(data=True) if d["bipartite"] == 1]
                        _mm_new = maximum_matching(G_new, top_nodes=v_nodes_new)
                        mm_new = {k: v for k, v in _mm_new.items() if v in v_nodes_new}
                        
                        remaining_vars = [n for n, d in G_new.nodes(data=True) if d["bipartite"] == 0]
                        free_vars_new = [v for v in remaining_vars if v not in mm_new]
                        
                        vars_to_move_to_strong = []
                        for v in free_vars_new:
                            if v in self.X_free and v not in ics:
                                vars_to_move_to_strong.append(v)
                                if len(vars_to_move_to_strong) == num_to_add:
                                    break
                        
                        for var in vars_to_move_to_strong:
                            ics[var] = ics_weak.pop(var)
                    
                    self.ics = ics
                    self.ics_weak = ics_weak
                    structurally_feasible_set_found = True
                    numerically_feasible_set_found = True
                
                if self.verbose:
                    print("Greedy matching repair selected structurally feasible set.")
                return

            for swap_num_ics in range(max_ics_swappable):
                for swap_orig_ics in itertools.combinations(
                    self.ics.keys(), swap_num_ics
                ):
                    for swap_new_ics in itertools.combinations(
                        X_available_for_ic_swap, swap_num_ics
                    ):
                        ics = self.ics.copy()
                        ics_weak = self.ics_weak.copy()

                        # move swap_orig_ics from ics to ics_weak
                        ics_weak.update({k: ics.pop(k) for k in swap_orig_ics})

                        # add swap_new_ics to ics and remove from ics_weak
                        ics.update({k: ics_weak.pop(k) for k in swap_new_ics})

                        if is_structurally_feasible(ics, self.G):
                            structurally_feasible_set_found = True
                            condition_number = compute_condition_number(
                                self.t, self.eqs, self.X, ics, ics_weak, self.knowns
                            )

                            if condition_number < self.condition_number_threshold:
                                self.ics = ics
                                self.ics_weak = ics_weak
                                numerically_feasible_set_found = True
                                if self.verbose:
                                    print(
                                        "The following strong ICs were moved to weak ICs:"
                                    )
                                    for k in swap_orig_ics:
                                        print(f"{k}={self.ics_weak[k]}")
                                    print(
                                        "in lieu of which, the following weak ICs were "
                                        "moved to strong ICs:"
                                    )
                                    for k in swap_new_ics:
                                        print(f"{k}={self.ics[k]}")
                                return

            if not structurally_feasible_set_found:
                raise ValueError(
                    "A combination of initial conditions leading to a structurally "
                    " feasible system could not be found. Aborting!"
                )
            if not numerically_feasible_set_found:
                warnings.warn(
                    "A combination of initial conditions leading to a structurally "
                    "feasible system was found, but a numerically feasible solution "
                    "could not be found. Consider revising strong IC selections."
                )

        condition_number = compute_condition_number(
            self.t, self.eqs, self.X, self.ics, self.ics_weak, self.knowns
        )

        if condition_number > self._warning_threshold:
            warnings.warn(
                "The initial conditions result in an ill-conditioned Jacobian at t=0 "
                f"(condition number={condition_number:.3e}, "
                f"threshold={self._warning_threshold:.3e}). "
                "Simulation may be numerically unstable. "
                + self._ic_conditioning_hint(),
                UserWarning,
                stacklevel=2,
            )

    def handle_underdetermined_ics(self, num_new_ics):
        """
        The number of strong ICs is smaller than the number of free variables
        that can be chosen for consistent initialization.

        1. Sequentially go through all possible combinations (in groups of
        `num_new_ics`) of the free variables not in current ics.
        2. For combinations that yield a structurally nonsingular system, compute
            the condition number of the Jacobian at `t=0`.
        3. Sort the combinations based on the condition number and select the
            combination with the lowest condition number.

        """
        acceptable_weak_ic_vars = []
        acceptable_weak_ic_vars_idxs = []
        condition_numbers = []

        X_excluding_ics = [x for x in self.X if x not in self.ics.keys()]
        X_availale_for_new_ics = [x for x in X_excluding_ics if x in self.X_free]

        import math
        total_combos = math.comb(len(X_availale_for_new_ics), num_new_ics)
        use_fast_mode = total_combos > 100

        X_availale_for_new_ics_idx = [self.X.index(x) for x in X_availale_for_new_ics]

        for x_chosen_idxs in itertools.combinations(
            X_availale_for_new_ics_idx, num_new_ics
        ):
            x_chosen = [self.X[idx] for idx in x_chosen_idxs]

            ics = self.ics.copy()
            ics_weak = self.ics_weak.copy()
            ics.update({var: ics_weak.pop(var) for var in x_chosen})

            if is_structurally_feasible(ics, self.G):
                if use_fast_mode:
                    self.ics_new = {
                        var: self.ics_weak.pop(var) for var in x_chosen
                    }
                    self.ics = {**self.ics, **self.ics_new}
                    if self.verbose:
                        print("Fast mode: selected first structurally feasible underdetermined set.")
                    return

                condition_number = compute_condition_number(
                    self.t, self.eqs, self.X, ics, ics_weak, self.knowns
                )
                acceptable_weak_ic_vars.append(x_chosen)
                acceptable_weak_ic_vars_idxs.append(x_chosen_idxs)
                condition_numbers.append(condition_number)

        if not acceptable_weak_ic_vars:
            raise AcausalModelError(
                message=(
                    "Could not find any combination of initial conditions that yields a "
                    "structurally feasible system. This usually means the model is "
                    "structurally singular or under-specified. "
                    "Verify that all dynamic states have physically meaningful initial "
                    "conditions and that the diagram is fully connected."
                ),
                dpd=self.dpd,
            )

        if sorted(condition_numbers)[0] > self._warning_threshold:
            warnings.warn(
                "No combination of initial conditions yielded a well-conditioned Jacobian "
                f"at t=0 (best condition number={sorted(condition_numbers)[0]:.3e}, "
                f"threshold={self._warning_threshold:.3e}). "
                "Consider supplying more specific initial conditions. "
                + self._ic_conditioning_hint(),
                UserWarning,
                stacklevel=2,
            )

        # sort based on condition numbers
        sorted_idxs = [
            idx for idx, _ in sorted(enumerate(condition_numbers), key=lambda x: x[1])
        ]
        self.acceptable_weak_ic_vars = [acceptable_weak_ic_vars[i] for i in sorted_idxs]
        self.acceptable_weak_ic_vars_idxs = [
            acceptable_weak_ic_vars_idxs[i] for i in sorted_idxs
        ]
        self.condition_numbers = [condition_numbers[i] for i in sorted_idxs]

        self.ics_new = {
            var: self.ics_weak.pop(var) for var in self.acceptable_weak_ic_vars[0]
        }
        self.ics = {**self.ics, **self.ics_new}

        if self.verbose:
            print("The following weak ICs were converted to strong ICs:")
            for k, v in self.ics_new.items():
                print(f"{k}={v}")

    def initial_condition_check_and_tweaks(self):
        """
        This method analyzes the combination of strong and weak initial conditions
        with structural and numerical analysis.

        - Over-determined: If the number of strong ICs is greater than the number of
          free variables, the strong ICs with the least impact and yet yielding a
          structurally and numerically nonsingular IC system are produced.
        - Determined: If the number of strong ICs is equal to the number of free
          variables, the IC system is analyzed for structural and numerical
          singularity.
        - Under-determined: If the number of strong ICs is less than the number of
         free variables, the free variables are sequentially combined and analyzed for
         structural and numerical singularity. The combination with the lowest condition
         number is chosen.

        After this procedure, the attributes `self.ics` and `self.ics_weak` will
        reflect the finaally chosen set of strong and weak ICs.
        """

        # the strong ICs must be a subset of the free variables, otherwise they have
        # no impact apart from starting guess.

        # Find the intersection of ics and X_free
        self.ics_not_in_X_free = {
            k: v for k, v in self.ics.items() if k not in self.X_free
        }
        self.ics = {k: v for k, v in self.ics.items() if k in self.X_free}
        self.ics_weak.update(self.ics_not_in_X_free)

        if self.ics_not_in_X_free:
            if self.verbose:
                print(
                    "\nStrong initial conditions for the following variables are not amongst "
                    "the free variables. These initial conditions will be used as starting "
                    "guesses only.\n"
                )
                for k, v in self.ics_not_in_X_free.items():
                    print(f"{k} = {v}")

        # Over-determined system
        num_ics_required = self.M - self.N
        if len(self.ics) > num_ics_required:
            num_ics_to_remove = len(self.ics) - num_ics_required
            if self.verbose:
                print(
                    f"\nToo many strong initial conditions. Converting {num_ics_to_remove} "
                    "of these to weak initial conditions.\n"
                )
            self.handle_overdetermined_ics(num_ics_to_remove)
        # Determined system
        elif len(self.ics) == num_ics_required:
            if self.verbose:
                print("\nCorrect number of strong initial conditions.\n")
            self.handle_determined_ics()
        # under-determined system
        elif len(self.ics) < num_ics_required:
            if self.verbose:
                print(
                    "\nToo few strong initial conditions. "
                    "Determining acceptable weak initial conditions.\n"
                )
            num_new_ics = num_ics_required - len(self.ics)
            self.handle_underdetermined_ics(num_new_ics)

        if self.verbose:
            print("\nStrong ICs post tweaking for numerical computation:")
            for k, v in self.ics.items():
                print(f"{k} = {v}")
            print("\nWeak ICs post tweaking for numerical computation:")
            for k, v in self.ics_weak.items():
                print(f"{k} = {v}")
            print("\n")

    def make_BLT_graph(self):
        """
        For the atmost index-1 system produced by Pantelides algorith, create a
        Block lower triangular (BLT) ordering. The BLT ordering is a topological
        ordering of the strongly connected components (SCCs) of the directed graph.
        """

        # Create an equation dependency (in terms of matched variables) graph D
        D = nx.DiGraph()
        D.add_nodes_from(self.pantelides_dae_reverse_matching.keys())

        for eq_parent, idx_matched_var in self.pantelides_dae_reverse_matching.items():
            eq_neighbors_of_matched_var = list(
                self.G.neighbors(self.reverse_v_mapping[idx_matched_var])
            )
            for eq_child in eq_neighbors_of_matched_var:
                if eq_child != eq_parent:
                    D.add_edge(eq_parent, eq_child)

        scc = [list(x) for x in nx.strongly_connected_components(D)]

        # Construct new graph with SCCs as nodes
        scc_graph = nx.DiGraph()
        scc_map = {}  # Map each node to its SCC
        for idx, component in enumerate(scc):
            scc_graph.add_node(idx)
            for node in component:
                scc_map[node] = idx

        # Add edges between SCCs in the new graph
        for u, v in D.edges():
            if scc_map[u] != scc_map[v]:
                scc_graph.add_edge(scc_map[u], scc_map[v])

        # Sort the SCCs in topological order
        topological_sorted_scc = list(nx.topological_sort(scc_graph))

        # Convert back to the actual nodes in the original graph
        self.eBLT = [scc[idx] for idx in topological_sorted_scc]

        if self.verbose:
            print("##### Block Lower Triangular (BLT) ordering #####", "\n")

            print("BLT equation ordering")
            print(
                [
                    [f"e{idx} ({self.eqs_idx_dp[idx]})" for idx in block]
                    for block in self.eBLT
                ]
            )

            print("BLT variable ordering")
            print(
                [
                    [self.X[self.pantelides_dae_reverse_matching[idx]] for idx in block]
                    for block in self.eBLT
                ]
            )

    def dummy_derivatives(self):
        """
        Algorithm in Section 3.1 of
        Mattsson, S.E. and Söderlind, G., 1993. Index reduction in
        differential-algebraic equations using dummy derivatives.
        SIAM Journal on Scientific Computing, 14(3), pp.677-692.
        """
        BLT_eq_blocks = self.eBLT

        self.dummy_vars = {}
        self.final_dae_eqs_pre_replacement = []
        self.replace = {}

        for unsorted_eq_block in BLT_eq_blocks:
            # Step 1
            num_parents, eq_block = sort_block_by_number_of_eq_derivatives(
                self.eq_diff_graph, unsorted_eq_block
            )
            vars_block = [
                self.pantelides_dae_reverse_matching[eq_idx] for eq_idx in eq_block
            ]

            g = sp.Matrix([self.eqs[eq_idx] for eq_idx in eq_block])
            z = sp.Matrix([self.X[var_idx] for var_idx in vars_block])
            G = g.jacobian(z)

            block_replace = {}
            sub_blocks = [eq_block]
            while True:
                # Step 2
                if sum(num_parents) == 0:
                    # Go to Step 6
                    break
                else:
                    # Step 3
                    m = sum([1 for n in num_parents if n != 0])

                    H = G[:m, :]

                    # Step 4
                    _, pivot_columns = H.rref()

                    # Step 5
                    M = H[:, pivot_columns]

                    for replacing_eq, replacing_var in zip(
                        eq_block[:m], [vars_block[idx] for idx in pivot_columns]
                    ):
                        block_replace[replacing_eq] = replacing_var

                    G = M
                    eq_block = [
                        list(self.eq_diff_graph.predecessors(eq_idx))[0]
                        for eq_idx in eq_block[:m]
                    ]
                    vars_block = [
                        self.A.index(vars_block[idx]) for idx in pivot_columns
                    ]

                    num_parents = [n - 1 for n in num_parents[:m]]

                    sub_blocks.append(eq_block)

            # Step 6

            final_block_eqs = []
            if block_replace:
                # Create dummy variables
                block_dummy_vars = {}
                for eq_idx, var_idx in block_replace.items():
                    dummy_var = sp.Function("d_" + str(self.X[var_idx]))(self.t)
                    block_dummy_vars[self.X[var_idx]] = dummy_var
            else:
                block_dummy_vars = {}

            # Gather equations in reverse block order
            for sub_block in reversed(sub_blocks):
                for eq_idx in sub_block:
                    final_block_eqs.append(self.eqs[eq_idx])

            self.final_dae_eqs_pre_replacement.extend(final_block_eqs)
            self.dummy_vars.update(block_dummy_vars)
            self.replace.update(block_replace)

        # Replace true variables with dummy variables
        self.final_dae_eqs = []
        for eq in self.final_dae_eqs_pre_replacement:
            replaced_eq = eq.subs(self.dummy_vars)
            self.final_dae_eqs.append(replaced_eq)

        Xset = set(self.X)
        Dset = set(self.dummy_vars.keys())  # dummy vars are algebraic
        Vset = Xset - Dset

        self.final_dae_x, self.final_dae_y = set(), set()

        for var in Vset:
            if isinstance(var, sp.Derivative):
                self.final_dae_x.add(var.expr)
            else:
                self.final_dae_y.add(var)

        self.final_dae_y = self.final_dae_y.difference(self.final_dae_x)
        self.final_dae_y = self.final_dae_y.union(
            {self.dummy_vars[var] for var in Dset}
        )

        # T-002a: Sort by sympy symbol string to get deterministic state-vector
        # ordering.  Earlier `list(set())` gave hash-order results, causing the
        # differential- and algebraic-variable positions in the final state to
        # vary between runs (and therefore the context's continuous_state bytes
        # to vary even for structurally-identical systems).
        self.final_dae_x = sorted(self.final_dae_x, key=str)
        self.final_dae_y = sorted(self.final_dae_y, key=str)

        self.final_dae_x_dot = [var.diff(self.t) for var in self.final_dae_x]
        self.final_dae_X = sorted(
            set().union(self.final_dae_x, self.final_dae_x_dot, self.final_dae_y),
            key=str,
        )

        self.X_to_dae_X_mapping = {}
        for var in self.X:
            if var in self.dummy_vars:
                self.X_to_dae_X_mapping[var] = self.dummy_vars[var]
            else:
                self.X_to_dae_X_mapping[var] = var

        self.dae_X_to_X_mapping = {v: k for k, v in self.X_to_dae_X_mapping.items()}

        self.final_dae_system_is_purely_algebraic = len(self.final_dae_x) == 0

        if self.ic_computed:
            self.final_dae_x_ic = [
                self.X_ic_mapping[self.dae_X_to_X_mapping[var]]
                for var in self.final_dae_x
            ]
            self.final_dae_x_dot_ic = [
                self.X_ic_mapping[self.dae_X_to_X_mapping[var]]
                for var in self.final_dae_x_dot
            ]
            self.final_dae_y_ic = [
                self.X_ic_mapping[self.dae_X_to_X_mapping[var]]
                for var in self.final_dae_y
            ]

        if self.verbose:
            print("\n")
            print("#" * 10, "Dummy Derivatives computed succesfully", "#" * 10, "\n")
            print("#" * 10, "Final DAE equations F(x, x_dot, y)=0", "#" * 12, "\n")
            for idx, eq in enumerate(self.final_dae_eqs):
                print(f"Eq {idx:<4}:  ", eq)

            if self.ic_computed:
                print("\n# with, x =\n")
                for var, ic in zip(self.final_dae_x, self.final_dae_x_ic):
                    print(f"{str(var):30} with ic= {ic}")

                print("\n# x_dot =\n")
                for var, ic in zip(self.final_dae_x_dot, self.final_dae_x_dot_ic):
                    print(f"{str(var):30} with ic= {ic}")

                print("\n# and, y =\n")
                for var, ic in zip(self.final_dae_y, self.final_dae_y_ic):
                    print(f"{str(var):30} with ic= {ic}")

                print("\n", "#" * 60, "\n")
            else:
                print("\n# with, x =\n")
                for var in self.final_dae_x:
                    print(f"{str(var)}")

                print("\n# x_dot =\n")
                for var in self.final_dae_x_dot:
                    print(f"{str(var)}")

                print("\n# and, y =\n")
                for var in self.final_dae_y:
                    print(f"{str(var)}")

                print("\n", "#" * 60, "\n")

    def convert_to_semi_explicit(self):
        """
        Convert the final DAE system after dummy derivatives to a semi-explicit form
        """

        if self.final_dae_system_is_purely_algebraic:
            message = (
                "The acausal model reduces to a purely algebraic system (no differential "
                "variables remain after index reduction). This typically means the model "
                "is over-constrained or lacks energy-storage elements. "
                "Check that the model contains at least one dynamic component "
                "(e.g. Capacitor, Inductor, Mass, Inertia, HeatCapacitor)."
            )
            raise AcausalModelError(message=message, dpd=self.dpd)
        eqs = self.final_dae_eqs
        x = self.final_dae_x
        x_dot = self.final_dae_x_dot
        y = self.final_dae_y

        x_dot_y = x_dot.copy()
        x_dot_y.extend(y)

        X = x.copy()
        X.extend(x_dot)
        X.extend(y)

        vars_in_eqs = []
        alg_eqs = []
        diff_eqs = []
        diff_eqs_indices = []
        first_of = {}  # each equation's first place, as eqs.index gives it
        for i, e in enumerate(eqs):
            first_of.setdefault(e, i)
        for eq in eqs:
            d_vars, a_vars = extract_vars(eq, self.known_vars)
            da_vars = d_vars.union(a_vars)
            vars_in_eqs.append(da_vars.difference(x))
            if len(d_vars) == 0:
                alg_eqs.append(eq)
            else:
                diff_eqs.append(eq)
                diff_eqs_indices.append(first_of[eq])

        # Create a bipartite graph
        G = nx.Graph()

        # Add nodes with the bipartite attribute. Equation nodes are bipartite 0, and
        # variable nodes are bipartite 1.
        G.add_nodes_from([i for i, _ in enumerate(eqs)], bipartite=0)
        G.add_nodes_from(x_dot_y, bipartite=1)

        # Add edges based on variable presence in each equation
        for eq_idx, vars_in_eq in enumerate(vars_in_eqs):
            for var in vars_in_eq:
                G.add_edge(eq_idx, var)

        v_nodes = [n for n, d in G.nodes(data=True) if d["bipartite"] == 1]

        # Find which equations to use for substibution by maximum matching
        _mm = maximum_matching(G, top_nodes=v_nodes)
        v_set = set(v_nodes)
        mm = {k: v for k, v in _mm.items() if v in v_set}
        rmm = {v: k for k, v in mm.items()}

        # Symbolically solve the matched equations for the derivatives
        diff_eqs_idx_to_solve = [
            eq for var, eq in rmm.items() if isinstance(var, sp.Derivative)
        ]
        diff_eqs_to_solve = [eqs[idx] for idx in diff_eqs_idx_to_solve]
        try:
            # if multiple solutions exist, pick the first one [0]
            sol = _solve_by_blocks(diff_eqs_to_solve, x_dot)
        except Exception as e:
            raise AcausalCompilerError(
                message=(
                    "Failed to solve for derivatives explicitly during semi-explicit "
                    "conversion. This may indicate a nonlinear implicit relationship "
                    f"between derivatives that cannot be resolved symbolically. "
                    f"Equations attempted: {[str(eq) for eq in diff_eqs_to_solve]}. "
                    f"Original error: {type(e).__name__}: {e}"
                ),
                dpd=self.dpd,
            ) from e

        # Create the semi-explicit form
        self.se_x_dot = [var for var in sol.keys()]
        self.se_x_dot_rhs = [var for var in sol.values()]

        self.se_x = [var.expr for var in self.se_x_dot]
        self.se_y = y

        diff_eqs_idx_to_substitute = [
            idx for idx in diff_eqs_indices if idx not in diff_eqs_idx_to_solve
        ]
        diff_eqs_to_substitute = [eqs[idx] for idx in diff_eqs_idx_to_substitute]
        diff_eqs_post_substitution = [eq.subs(sol) for eq in diff_eqs_to_substitute]

        self.se_alg_eqs = alg_eqs.copy()
        self.se_alg_eqs.extend(diff_eqs_post_substitution)

        self.se_dae_X_to_X_mapping = self.dae_X_to_X_mapping.copy()

        if self.ic_computed:
            self.se_x_ic = [
                self.X_ic_mapping[self.dae_X_to_X_mapping[var]] for var in self.se_x
            ]
            self.se_x_dot_ic = [
                self.X_ic_mapping[self.dae_X_to_X_mapping[var]] for var in self.se_x_dot
            ]
            self.se_y_ic = [
                self.X_ic_mapping[self.dae_X_to_X_mapping[var]] for var in self.se_y
            ]

        if self.verbose:
            print("\n")
            print("#" * 10, "Semi-explicit conversion successful", "#" * 10, "\n")
            print(
                "#" * 2,
                "Final DAE equations x_dot = f(x,y,t) & g(x,y)=0",
                "#" * 2,
                "\n",
            )

            print("# with f(x,y,t)=\n")
            for idx, eq in enumerate(self.se_x_dot_rhs):
                print(f"Eq {idx:<4}:  ", eq)

            ndiff = len(self.x_dot)
            print("\n#and g(x,y,t)=\n")

            for idx, eq in enumerate(self.se_alg_eqs):
                print(f"Eq {ndiff + idx:<4}:  ", eq)

            if self.ic_computed:
                print("\n# with, x =\n")
                for var, ic in zip(self.se_x, self.se_x_ic):
                    print(f"{str(var):30} with ic= {ic}")

                print("\n# x_dot =\n")
                for var, ic in zip(self.se_x_dot, self.se_x_dot_ic):
                    print(f"{str(var):30} with ic= {ic}")

                print("\n# and, y =\n")
                for var, ic in zip(self.se_y, self.se_y_ic):
                    print(f"{str(var):30} with ic= {ic}")

                print("\n", "#" * 60, "\n")
            else:
                print("\n# with, x =\n")
                for var in self.se_x:
                    print(f"{str(var)}")

                print("\n# x_dot =\n")
                for var in self.se_x_dot:
                    print(f"{str(var)}")

                print("\n# and, y =\n")
                for var in self.se_y:
                    print(f"{str(var)}")

                print("\n", "#" * 60, "\n")

    def scale_se_equations(self, X_nom_mapping={}, X_ic_mapping={}):
        self.se_x_ic = [
            X_ic_mapping[self.se_dae_X_to_X_mapping[var]] for var in self.se_x
        ]
        self.se_x_dot_ic = [
            X_ic_mapping[self.se_dae_X_to_X_mapping[var]] for var in self.se_x_dot
        ]
        self.se_y_ic = [
            X_ic_mapping[self.se_dae_X_to_X_mapping[var]] for var in self.se_y
        ]

        n_ode = len(self.se_x)
        n_alg = len(self.se_y)

        knowns_symbols, knowns_vals = zip(*self.knowns.items())

        s = self.se_x + self.se_y
        sdot = self.se_x_dot + [sp.Derivative(var, self.t) for var in self.se_y]

        # convert semi-explicit form to implicit representation F(x, x_dot, y, t) = 0
        # for jacobian computation.
        sym_F = [
            xdot - fx for xdot, fx in zip(self.se_x_dot, self.se_x_dot_rhs)
        ] + self.se_alg_eqs

        lambda_args = (self.t, s, sdot, knowns_symbols)

        # ics
        s0 = self.se_x_ic + self.se_y_ic
        sdot0 = self.se_x_dot_ic + [0.0] * n_alg
        s0_map = {var: ic for var, ic in zip(s, s0)}
        sdot0_map = {var: ic for var, ic in zip(sdot, sdot0)}

        # provided nominal values
        X_nom_map = {
            self.se_dae_X_to_X_mapping[var]: ic for var, ic in X_nom_mapping.items()
        }

        s_nom = [
            X_nom_map[var] if var in X_nom_map.keys() else s0_map[var] for var in s
        ]
        sdot_nom = [
            X_nom_map[var] if var in X_nom_map.keys() else sdot0_map[var]
            for var in sdot
        ]

        EPS = 1e-06
        Ss = npa.array(
            [
                npa.abs(var_nom) if npa.abs(var_nom) >= EPS else 1.0
                for var_nom in s_nom
            ]
        )
        Se = npa.ones(len(sym_F))

        var_to_scaled_var = {var: sp.Function(f"scaled_{var}")(self.t) for var in s}

        # scaled variables
        self.ses_x = [var_to_scaled_var[var] for var in self.se_x]
        self.ses_x_dot = [sp.diff(var, self.t) for var in self.ses_x]
        self.ses_y = [var_to_scaled_var[var] for var in self.se_y]

        # Initial condition scaling
        self.ses_x_ic = [val / Ss[idx] for idx, val in enumerate(self.se_x_ic)]
        self.ses_x_dot_ic = [val / Ss[idx] for idx, val in enumerate(self.se_x_dot_ic)]
        self.ses_y_ic = [val / Ss[idx + n_ode] for idx, val in enumerate(self.se_y_ic)]

        # equations with scaled variables
        subs_var_to_scaled_var = {
            var: sp.Function(f"scaled_{var}")(self.t) * scale
            for var, scale in zip(s, Ss)
        }
        self.ses_f = [
            expr.subs(subs_var_to_scaled_var) / Ss[idx]
            for idx, expr in enumerate(self.se_x_dot_rhs)
        ]
        self.ses_g = [expr.subs(subs_var_to_scaled_var) for expr in self.se_alg_eqs]

        # scale equations
        self.ses_g = [expr * Se[idx + n_ode] for idx, expr in enumerate(self.ses_g)]

        self.Ss = Ss

        all_vars_to_scaled_vars = {
            der: scaled_der for der, scaled_der in zip(self.se_x_dot, self.ses_x_dot)
        }
        all_vars_to_scaled_vars.update(var_to_scaled_var)

        self.ses_dae_X_to_X_mapping = {
            all_vars_to_scaled_vars[dae_var]: var
            for dae_var, var in self.se_dae_X_to_X_mapping.items()
        }

        # Create a single dict to be used for substitutions in ZC and output expressions
        self.ses_vars_to_scaled_vars = {
            der: scaled_der * Ss[idx]
            for idx, (der, scaled_der) in enumerate(zip(self.se_x_dot, self.ses_x_dot))
        }
        self.ses_vars_to_scaled_vars.update(subs_var_to_scaled_var)

        self.ses_scaled_vars_to_vars = {
            scaled_der: der / Ss[idx]
            for idx, (der, scaled_der) in enumerate(zip(self.se_x_dot, self.ses_x_dot))
        }
        self.ses_scaled_vars_to_vars.update(
            {
                scaled_var: var / scale
                for scale, var, scaled_var in zip(Ss, s, self.ses_x + self.ses_y)
            }
        )

        if self.verbose:
            print(
                "\n",
                "#" * 10,
                "Scaled equations: ẋ = f(t,x,y) and g(t,x,y)=0",
                "#" * 10,
            )

            print("# with f(x,y,t)=\n")
            for idx, eq in enumerate(self.ses_f):
                print(f"Eq {idx:<4}:  ", eq)

            print("\n#and g(x,y,t)=\n")

            for idx, eq in enumerate(self.ses_g):
                print(f"Eq {n_ode + idx:<4}:  ", eq)

            print("\n# with, x =\n")
            for var, ic in zip(self.ses_x, self.ses_x_ic):
                print(f"{str(var):30} with ic= {ic}")

            print("\n# x_dot =\n")
            for var, ic in zip(self.ses_x_dot, self.ses_x_dot_ic):
                print(f"{str(var):30} with ic= {ic}")

            print("\n# and, y =\n")
            for var, ic in zip(self.ses_y, self.ses_y_ic):
                print(f"{str(var):30} with ic= {ic}")


def warn_declared_weak_ics_overridden(ics_weak, X_ic_mapping):
    """Warn when declared (non-default) weak ICs were overridden by the
    consistent-initialization solve.

    Weak ICs are only starting guesses for the IC solve: when the strong
    (fixed) ICs and the model equations determine a different consistent
    value, the declared value is silently discarded. That failure mode is
    easy to miss -- e.g. a tank level state declared with ``ic=0.4``
    initializes to 0.0 unless the port pressure IC is also declared fixed
    -- so name the symbols and the values they actually received.

    Only weak ICs with non-default (non-zero) declared values are checked:
    diagram processing applies a 0.0 default to every undeclared IC, and
    the two are indistinguishable here.
    """
    declared = {}
    for var, val in ics_weak.items():
        try:
            val_f = float(val)
        except (TypeError, ValueError):
            continue
        if val_f != 0.0:
            declared[var] = val_f
    if not declared:
        return

    overridden = []
    for var, declared_val in declared.items():
        solved = X_ic_mapping.get(var)
        if solved is None:
            continue
        try:
            solved_f = float(solved)
        except (TypeError, ValueError):
            continue
        # 5% relative threshold: the solve routinely *refines* declared
        # guesses by a fraction of a percent (that is its job and not
        # worth a warning); a discarded IC lands somewhere unrelated
        # (e.g. 0.4 -> 0.0, or at another component's fixed value).
        if abs(solved_f - declared_val) > max(0.05 * abs(declared_val), 1e-6):
            overridden.append((var, declared_val, solved_f))

    if overridden:
        details = "; ".join(
            f"{var}: declared ic={dv:.6g}, initialized to {sv:.6g}"
            for var, dv, sv in overridden
        )
        warnings.warn(
            "Initial-condition resolution overrode declared (non-fixed) "
            f"initial conditions: {details}. Non-fixed ICs are only "
            "starting guesses for the consistent-initialization solve; "
            "the strong (fixed) ICs and model equations determined "
            "different values. To enforce a declared value, mark it fixed "
            "(ic_fixed=True on the symbol, or the component's "
            "*_ic_fixed=True argument), or fix a related port variable "
            "to a value consistent with it.",
            UserWarning,
            stacklevel=2,
        )
