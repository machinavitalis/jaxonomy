# SPDX-License-Identifier: MIT

"""An acausal network's structure, read before any alias is eliminated.

Equation-based tools decide whether a model is well posed from its structure
alone: the bipartite graph of its equations against its unknowns. A model
whose graph has no matching that gives every unknown an equation of its own
is structurally singular, and the Dulmage-Mendelsohn decomposition of the
graph names its over-determined part (more equations than the unknowns they
hold) and its under-determined part (unknowns that no equation can fix).

Read on the network as declared, the decomposition depends neither on the
order the parts are connected in nor on what alias elimination later removes.

Two features of how the network is declared are read as an equation-based
language states them:

- A node equates each pin's potential to its own at every derivative level
  of the pin (a flange's position, velocity and acceleration). Past the
  lowest, those equations follow from the lowest and the derivative
  relations, as a connection in an equation-based language states only the
  potential. Here each pin is joined to its node at its lowest level, and the
  node's levels are linked as derivatives of one another.
- A variable and its derivative are one unknown, as in Pantelides'
  structural test.

Parts may declare an equation the rest of the network already implies (a
fixed flange pins its position, velocity and acceleration), so an
over-determined part alone is not an error: alias elimination removes such
an equation once it reduces to an identity. An under-determined part is: no
elimination can fix an unknown that no equation holds, so the network is
ill-posed whatever order it is connected in.
"""

from typing import TYPE_CHECKING

from jaxonomy.lazy_loader import LazyLoader

from .component_library.base import EqnKind, SymKind
from .component_library.fluid import FluidProperties
from .error import AcausalModelError

if TYPE_CHECKING:
    import sympy as sp
else:
    sp = LazyLoader("sp", globals(), "sympy")


# The kinds of symbol a network is given rather than solves for. An output is
# read from the network by an equation of its own, left out with it.
_GIVEN = ("param", "inp", "lut", "cond", "fluid_fun", "outp")
# The most equations a block lists, and the largest block whose consistency
# condition is solved for.
_LISTED = 10
_SOLVED = 60


def _name(expr, t):
    return str(expr).replace(f"({t})", "")


class _Row:
    """One equation of the structure: its unknowns, the part that declares
    it, the node it belongs to, its residual where it has one, and how it
    reads (``("eq", lhs, rhs)``, ``("pin", pin, node)`` for a pin joined to
    its node, or ``("der", lower, higher)`` for a node's level that is the
    derivative of the one below), written only for an error."""

    __slots__ = ("unknowns", "owner", "node_id", "residual", "reads")

    def __init__(self, unknowns, reads, owner=None, node_id=None, residual=None):
        self.unknowns = unknowns
        self.reads = reads
        self.owner = owner
        self.node_id = node_id
        self.residual = residual

    def text(self, t):
        kind, a, b = self.reads
        if kind == "der":
            return f"{_name(b, t)} is the derivative of {_name(a, t)}"
        return f"{_name(a, t)} = {_name(b, t)}"


def _maximum_matching(adjacency, n_right):
    """A maximum matching of a bipartite graph, by Hopcroft and Karp's
    shortest augmenting paths, walked without recursion: a network's graph
    has as many nodes as its equations and unknowns, and a recursive walk
    runs out of stack on a few hundred parts.

    ``adjacency[u]`` lists the right nodes (``0 .. n_right - 1``) of left node
    ``u``. Returns ``(left_to_right, right_to_left)``, -1 where unmatched.
    """
    n_left = len(adjacency)
    match_l, match_r = [-1] * n_left, [-1] * n_right
    for u, adj in enumerate(adjacency):  # a greedy start
        for w in adj:
            if match_r[w] == -1:
                match_l[u], match_r[w] = w, u
                break
    while True:
        free = [u for u in range(n_left) if match_l[u] == -1]
        dist = [-1] * n_left
        for u in free:
            dist[u] = 0
        queue, head, reachable = list(free), 0, False
        while head < len(queue):
            u = queue[head]
            head += 1
            for w in adjacency[u]:
                v = match_r[w]
                if v == -1:
                    reachable = True
                elif dist[v] == -1:
                    dist[v] = dist[u] + 1
                    queue.append(v)
        if not reachable:
            return match_l, match_r
        augmented = 0
        nxt = [0] * n_left
        for root in free:
            stack, via = [root], []
            while stack:
                u = stack[-1]
                adj, moved = adjacency[u], False
                while nxt[u] < len(adj):
                    w = adj[nxt[u]]
                    nxt[u] += 1
                    v = match_r[w]
                    if v == -1:  # a free right node: flip the path to it
                        via.append(w)
                        for x, y in zip(stack, via):
                            match_l[x], match_r[y] = y, x
                        augmented += 1
                        stack = []
                        moved = True
                        break
                    if dist[v] == dist[u] + 1:
                        via.append(w)
                        stack.append(v)
                        moved = True
                        break
                if not moved:
                    dist[u] = -1  # a dead end for the rest of this phase
                    stack.pop()
                    if via:
                        via.pop()
        if not augmented:
            return match_l, match_r


def _alternating_reach(starts, forward, back):
    """The nodes reachable from ``starts`` by alternating paths: from a start's
    side along every edge (``forward``), from the other side along its matched
    edge only (``back``, -1 where unmatched). Returns (near, far)."""
    near, far = set(starts), set()
    stack = list(starts)
    while stack:
        for w in forward[stack.pop()]:
            if w in far:
                continue
            far.add(w)
            m = back[w]
            if m != -1 and m not in near:
                near.add(m)
                stack.append(m)
    return near, far


class NetworkStructure:
    """The equations of a processed network, before alias elimination,
    against its unknowns.

    Args:
        dp: a ``DiagramProcessing`` whose equations are complete
            (``finalize_equations`` has run) and whose aliases are not yet
            eliminated.
    """

    def __init__(self, dp):
        self.dp = dp
        self.t = dp.eqn_env.t
        given = tuple(getattr(SymKind, k) for k in _GIVEN)
        syms_map = dp.syms_map
        sym_to_cmp = getattr(dp.diagram, "sym_to_cmp", {}) or {}
        t = self.t

        def unknowns(expr):
            found = set()
            for a in expr.atoms(sp.Symbol, sp.Function):
                if a == t:
                    continue
                s = syms_map.get(a)
                if s is not None and s.kind not in given:
                    found.add(a)
            return frozenset(found)

        self.part_of = lambda a: sym_to_cmp.get(syms_map.get(a))
        owner = {id(eq): cmp for cmp in dp.diagram.comps for eq in cmp.eqs}
        for s in syms_map.values():
            if s.der_relation is not None:
                owner.setdefault(id(s.der_relation), sym_to_cmp.get(s))

        rows = []
        bools = (sp.logic.boolalg.BooleanTrue, sp.logic.boolalg.BooleanFalse)
        for eq in dp.eqs.values():
            if eq.kind in (EqnKind.outp, EqnKind.pot) or isinstance(eq.e, bools):
                continue
            if not isinstance(eq.e, sp.Equality):
                continue
            lhs, rhs = eq.e.lhs, eq.e.rhs
            if isinstance(lhs, bools) or isinstance(rhs, bools):
                residual = None
            else:
                residual = lhs - rhs
            rows.append(
                _Row(
                    unknowns(eq.e),
                    ("eq", lhs, rhs),
                    owner.get(id(eq)),
                    getattr(eq, "node_id", None),
                    residual,
                )
            )

        # Each pin joined to its node at the pin's lowest derivative level, and
        # the node's levels linked as derivatives of one another.
        for node_id, port_set in dp.nodes.items():
            levels = dp.pot_alias_map.get(node_id) or {}
            for cmp, port_id in port_set:
                if isinstance(cmp, FluidProperties):
                    continue
                lowest, level = cmp.ports[port_id].pot, 0
                while lowest.int_sym is not None:
                    lowest, level = lowest.int_sym, level - 1
                node_pot = levels.get(level)
                if node_pot is None:
                    continue
                rows.append(
                    _Row(
                        frozenset({node_pot.s, lowest.s}),
                        ("pin", lowest.s, node_pot.s),
                        None,
                        node_id,
                        node_pot.s - lowest.s,
                    )
                )
            ordered = sorted(levels)
            for lo, hi in zip(ordered, ordered[1:]):
                a, b = levels[lo].s, levels[hi].s
                rows.append(
                    _Row(
                        frozenset({a, b}),
                        ("der", a, b),
                        None,
                        node_id,
                        None,
                    )
                )

        self.rows = rows
        index = {}
        self.unknowns = []
        self.eq_vars = []  # each row's unknowns, as indices
        for row in rows:
            ids = []
            for u in row.unknowns:
                k = index.get(u)
                if k is None:
                    k = index[u] = len(self.unknowns)
                    self.unknowns.append(u)
                ids.append(k)
            self.eq_vars.append(ids)
        self.var_eqs = [[] for _ in self.unknowns]  # each unknown's rows
        for i, ids in enumerate(self.eq_vars):
            for k in ids:
                self.var_eqs[k].append(i)

    def blocks(self):
        """The Dulmage-Mendelsohn split: ``((over_eqs, over_vars),
        (under_eqs, under_vars))``, equations as row indices and unknowns as
        symbols. Neither block depends on which maximum matching was found."""
        var_to_eq, eq_to_var = _maximum_matching(self.var_eqs, len(self.rows))
        free = [k for k in range(len(self.unknowns)) if var_to_eq[k] == -1]
        if not free:
            # Every unknown has an equation of its own: no under-determined
            # part, and the over-determined part is not needed.
            return (set(), set()), (set(), set())
        spare = [i for i in range(len(self.rows)) if eq_to_var[i] == -1]
        over_eqs, over_vars = _alternating_reach(spare, self.eq_vars, var_to_eq)
        under_vars, under_eqs = _alternating_reach(free, self.var_eqs, eq_to_var)
        name = self.unknowns.__getitem__
        return (
            (over_eqs, set(map(name, over_vars))),
            (under_eqs, set(map(name, under_vars))),
        )

    # ------------------------------------------------------------------ #
    # The diagnosis of an ill-posed network.
    # ------------------------------------------------------------------ #
    def check(self):
        """Raise ``AcausalModelError`` when the network has an
        under-determined part, naming both parts and the components in them."""
        (over_eqs, over_vars), (under_eqs, under_vars) = self.blocks()
        if not under_vars:
            return
        raise self._error(over_eqs, over_vars, under_eqs, under_vars)

    def _parts(self, eqs, unknowns, every_symbol=False):
        """The parts that declare ``eqs`` or own ``unknowns``; with
        ``every_symbol``, also those owning any symbol ``eqs`` hold."""
        parts = {self.rows[i].owner for i in eqs} - {None}
        parts |= {self.part_of(u) for u in unknowns} - {None}
        if every_symbol:
            for i in eqs:
                if self.rows[i].residual is not None:
                    for a in self.rows[i].residual.atoms(sp.Symbol, sp.Function):
                        if a != self.t and self.part_of(a) is not None:
                            parts.add(self.part_of(a))
        return parts

    def _describe(self, i):
        row = self.rows[i]
        if row.owner is not None:
            return f"{row.text(self.t)}  (from {row.owner.name})"
        nodes = self.dp.nodes
        if row.node_id is not None and row.node_id in nodes:
            pins = ", ".join(sorted(f"{c.name}.{p}" for c, p in nodes[row.node_id]))
            if row.reads[0] in ("pin", "der"):
                return f"{row.text(self.t)}  (the node joining {pins})"
            return f"{row.text(self.t)}  (balance at the node joining {pins})"
        return row.text(self.t)

    def _conditions(self, over_eqs, over_vars):
        """What the over-determined block holds only if, as equations between
        the network's given values, in one form whichever equations are taken
        as surplus; () where the block is not algebraic and linear."""
        if not over_eqs or len(over_eqs) > _SOLVED:
            return ()
        residuals = [self.rows[i].residual for i in sorted(over_eqs)]
        if any(r is None or r.has(sp.Derivative) for r in residuals):
            return ()
        unknowns = sorted(over_vars, key=str)
        try:
            if unknowns:
                # Every combination of the block's equations free of its
                # unknowns: the left null space of their coefficients.
                A, b = sp.linear_eq_to_matrix(residuals, unknowns)
                rest = [sp.expand((y.T * b)[0]) for y in A.T.nullspace()]
            else:
                rest = [sp.expand(r) for r in residuals]
            rest = [r for r in rest if r != 0]
            given = sorted(
                {
                    a
                    for r in rest
                    for a in r.atoms(sp.Symbol, sp.Function)
                    if a != self.t
                },
                key=str,
            )
            if not rest or not given:
                return ()
            # The conditions' reduced row echelon form, in the given values'
            # names' order, is one form whichever basis the null space took.
            A, b = sp.linear_eq_to_matrix(rest, given)
            M = A.row_join(b).rref()[0]
        except (ValueError, TypeError, NotImplementedError, sp.SympifyError):
            return ()
        conditions = []
        for k in range(M.rows):
            coeffs = list(M.row(k))[:-1]
            lead = next((j for j, c in enumerate(coeffs) if c != 0), None)
            if lead is None:
                continue
            rhs = M[k, -1] - sum(
                c * g for j, (c, g) in enumerate(zip(coeffs, given)) if j != lead
            )
            conditions.append((given[lead], sp.expand(rhs)))
        return tuple(conditions)

    def _sign_flips(self, conditions):
        """The conditions ``p = -q`` between two given values of two parts."""
        flips = []
        for p, rhs in conditions:
            if rhs.is_Mul and len(rhs.args) == 2 and rhs.args[0] == -1:
                q = rhs.args[1]
                part_p, part_q = self.part_of(p), self.part_of(q)
                if part_p is not None and part_q is not None and part_p is not part_q:
                    flips.append((p, q, part_p, part_q))
        return flips

    def _declaring(self, value, over_eqs):
        """The over-determined block's equation that holds ``value``."""
        for i in sorted(over_eqs, key=lambda i: self.rows[i].text(self.t)):
            r = self.rows[i].residual
            if r is not None and r.has(value):
                return self.rows[i].text(self.t)
        return None

    def _parallel_groups(self, parts):
        """``parts`` connected to the same nodes, grouped: two or more parts
        sharing both pins' nodes, or one-pin parts of a kind on one node."""
        part_nodes = {}
        for node_id, port_set in self.dp.nodes.items():
            for cmp, _ in port_set:
                if cmp in parts:
                    part_nodes.setdefault(cmp, set()).add(node_id)
        groups = {}
        for cmp, ns in part_nodes.items():
            if len(ns) >= 2:
                key = ("multi", frozenset(ns))
            else:
                key = ("single", next(iter(ns)), type(cmp).__name__)
            groups.setdefault(key, []).append(cmp)
        return sorted(
            (sorted(g, key=lambda c: c.name) for g in groups.values() if len(g) > 1),
            key=lambda g: g[0].name,
        )

    def _error(self, over_eqs, over_vars, under_eqs, under_vars):
        t = self.t
        conditions = self._conditions(over_eqs, over_vars)
        lines = []
        for p, q, part_p, part_q in self._sign_flips(conditions):
            p_name, q_name = _name(p, t), _name(q, t)
            lines += [
                f"Inconsistent alias declarations through canonical variable '{p_name}':",
                f"  - {part_p.name} constrains '{self._declaring(p, over_eqs)}'",
                f"  - {part_q.name} constrains '{self._declaring(q, over_eqs)}'",
                f"  and the connections between them hold only if '{p_name} = -{q_name}'.",
                "",
                "Both components are externally constrained (e.g. as voltage sources). "
                f"The system is over-determined: '{p_name}' is forced to be both +X and -X, "
                "which is consistent only at zero.",
                "",
                "Likely cause: the components' pin polarity disagrees (e.g. one ElecTwoPin "
                "variant sees `Vp - Vn` while the other sees `Vn - Vp` against the same node "
                "pair).  Either reverse the relevant `connect()` order, or align the "
                "components' pin polarity.",
                "",
            ]
        n_eqs, n_vars = len(self.rows), len(self.unknowns)
        lines.append(
            "The system of equations is structurally singular: some unknowns of the "
            "network have no equation to fix them. The network is ill-posed."
        )
        if n_eqs != n_vars:
            lines.append(
                f"Mismatch between the number of equations {n_eqs} and the number of "
                f"variables {n_vars}."
            )
        for label, eqs, unknowns in (
            ("Over-determined", over_eqs, over_vars),
            ("Under-determined", under_eqs, under_vars),
        ):
            if not eqs and not unknowns:
                continue
            names = sorted(_name(u, t) for u in unknowns)
            lines.append(
                f"{label} block: {len(eqs)} equation(s) for {len(unknowns)} "
                f"unknown(s){': ' + ', '.join(names) if names else ''}"
            )
            texts = sorted(self._describe(i) for i in eqs)
            lines += [f"  - {text}" for text in texts[:_LISTED]]
            if len(texts) > _LISTED:
                lines.append(f"  ... and {len(texts) - _LISTED} more equation(s)")
            if label == "Over-determined" and conditions:
                held = ", ".join(
                    f"{_name(p, t)} = {_name(rhs, t)}" for p, rhs in conditions
                )
                lines.append(f"  These equations hold together only if {held}.")
        # An over-determined equation is a constraint its parts declare; an
        # under-determined block's parts are those whose unknowns are free.
        parts = self._parts(over_eqs, over_vars, every_symbol=True)
        parts |= self._parts(under_eqs, under_vars)
        groups = self._parallel_groups(parts)
        if groups:
            lines.append(
                "Likely cause: components connected in parallel (sharing the same node "
                "set) that fix the same quantity:"
            )
            lines += [
                f"  - parallel group: [{', '.join(c.name for c in g)}]" for g in groups
            ]
            lines.append(
                "Remove one component from each parallel group, or put an element with its "
                "own equation (e.g. a resistance) between them."
            )
        else:
            lines.append(
                "Likely cause: two ideal sources that fix the same quantity (e.g. voltage "
                "sources in parallel, current sources in series), or a quantity fixed twice. "
                "Remove one, or put an element with its own equation (e.g. a resistance) "
                "between them."
            )
        comps = [c for c in self.dp.diagram.comps if c in parts]
        return AcausalModelError(
            message="\n".join(lines), components=comps or None, dpd=self.dp.dpd
        )
