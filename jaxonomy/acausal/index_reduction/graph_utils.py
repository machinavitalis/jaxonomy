# SPDX-License-Identifier: MIT

from typing import TYPE_CHECKING

from jaxonomy.lazy_loader import LazyLoader

if TYPE_CHECKING:
    import networkx as nx
    from networkx.algorithms import bipartite
else:
    nx = LazyLoader("nx", globals(), "networkx")
    bipartite = LazyLoader("bipartite", globals(), "networkx.algorithms.bipartite")


def draw_bipartite_graph(G):
    e_nodes = [n for n, d in G.nodes(data=True) if d["bipartite"] == 0]
    nx.draw(
        G,
        pos=nx.bipartite_layout(G, e_nodes, align="vertical"),
        with_labels=True,
        node_color="lightgray",
        font_size=8,
        font_color="black",
    )


def delete_var_nodes_with_zero_A(G, A, X):
    V_nodes_with_zero_A = [x for i, x in enumerate(X) if A[i] is not None]
    for node in V_nodes_with_zero_A:
        G.remove_node(node)


class _NodeColors:
    """The ``color`` attribute of a graph's nodes, as a mapping."""

    def __init__(self, G):
        self.G = G

    def __getitem__(self, node):
        return self.G.nodes[node]["color"]

    def __setitem__(self, node, color):
        nx.set_node_attributes(self.G, {node: {"color": color}})


def augmentpath(G, i, pathfound, assign, v_mapping, colors=None):
    """
    Algorithm 3.2 of
    Pantelides, C.C., 1988. The consistent initialization of differential-algebraic
    systems. SIAM Journal on scientific and statistical computing, 9(2), pp.213-231.

    ``colors``, when given, holds each node's colour in place of the nodes'
    ``color`` attribute, so the search can run on a view of a graph.
    """
    if colors is None:
        colors = _NodeColors(G)
    e_node = i
    # (1)
    colors[e_node] = "red"
    # (2)
    neighbors = list(G.neighbors(e_node))
    for v_node in neighbors:
        j = v_mapping[v_node]
        if assign[j] is None:
            pathfound = True
            assign[j] = i
            return pathfound, assign
    # (3)
    for v_node in neighbors:
        j = v_mapping[v_node]
        if colors[v_node] == "white":
            colors[v_node] = "red"
            k = assign[j]
            pathfound, assign = augmentpath(G, k, pathfound, assign, v_mapping, colors)
            if pathfound:
                assign[j] = i
                return pathfound, assign
    return pathfound, assign
    # (3)
    for v_node in neighbors:
        j = v_mapping[v_node]
        if G.nodes[v_node]["color"] == "white":
            nx.set_node_attributes(G, {v_node: {"color": "red"}})
            k = assign[j]
            pathfound, assign = augmentpath(G, k, pathfound, assign, v_mapping)
            if pathfound:
                assign[j] = i
                return pathfound, assign
    return pathfound, assign


def maximum_matching(G, top_nodes):
    """``bipartite.matching.maximum_matching(G, top_nodes)``, the same in every process.

    Hopcroft–Karp walks sets of the graph's nodes, and a set of SymPy symbols
    iterates in their names' hash order, which ``PYTHONHASHSEED`` changes; where
    several matchings are maximum, which one it returns followed the seed. Here
    each node is labelled by its place in ``G``'s own node order and the edges
    are given in their labels' order, so the search, and the matching, depend
    on the graph alone.
    """
    nodes = list(G)
    label = {n: k for k, n in enumerate(nodes)}
    H = nx.Graph()
    H.add_nodes_from(range(len(nodes)))
    H.add_edges_from(sorted(tuple(sorted((label[u], label[v]))) for u, v in G.edges()))
    matched = bipartite.matching.maximum_matching(H, top_nodes=[label[n] for n in top_nodes])
    return {nodes[a]: nodes[b] for a, b in matched.items()}


def is_structurally_feasible(ics, Graph):
    G = Graph.copy()

    for ic_var in ics.keys():
        G.remove_node(ic_var)

    v_nodes = [n for n, d in G.nodes(data=True) if d["bipartite"] == 1]

    _mm = maximum_matching(G, top_nodes=v_nodes)
    v_set = set(v_nodes)
    mm = {k: v for k, v in _mm.items() if v in v_set}

    return len(mm) == len(v_nodes)


def _alternating_reach(G, matching, starts):
    # From a start-side node follow every edge; from the other side follow
    # only the matched edge back.
    near, far = set(starts), set()
    stack = list(starts)
    while stack:
        for w in G.neighbors(stack.pop()):
            if w in far:
                continue
            far.add(w)
            m = matching.get(w)
            if m is not None and m not in near:
                near.add(m)
                stack.append(m)
    return near, far


def singular_blocks(G, matching, e_nodes, v_nodes):
    """Dulmage-Mendelsohn coarse blocks of a bipartite equation/variable graph.

    Given a maximum ``matching`` (both directions, as networkx returns it),
    returns ``((over_eqs, over_vars), (under_eqs, under_vars))``: the nodes
    reachable by alternating paths from an unmatched equation (more equations
    than unknowns) and from an unmatched variable (more unknowns than
    equations). Both are empty for a structurally nonsingular system, and
    neither depends on which maximum matching was found.
    """
    over_eqs, over_vars = _alternating_reach(
        G, matching, [e for e in e_nodes if e not in matching]
    )
    under_vars, under_eqs = _alternating_reach(
        G, matching, [v for v in v_nodes if v not in matching]
    )
    return (over_eqs, over_vars), (under_eqs, under_vars)


def sort_block_by_number_of_eq_derivatives(eq_diff_graph, eq_block):
    G = eq_diff_graph

    num_parents = []
    for eq_idx in eq_block:
        depth = 0
        current_node = eq_idx
        while G.in_degree(current_node) > 0:  # While the current node has a parent
            # Move to the parent node (only parent by design)
            current_node = list(G.predecessors(current_node))[0]
            depth += 1
        num_parents.append(depth)

    sorted_eqs = [
        eq_idx for _, eq_idx in sorted(zip(num_parents, eq_block), reverse=True)
    ]

    return sorted(num_parents, reverse=True), sorted_eqs


def tarjan_sort(G):
    """
    Perform Tarjan's algorithm to find and sort strongly connected components (SCCs)
    of a directed graph.

    Each SCC is returned as a list of nodes sorted by the reverse of their finishing
    times in the depth-first search.
    The list of SCCs is sorted in topological order, with the first SCC in the list
    being the last completed SCC in the depth-first search.

    Parameters:
    G (nx.DiGraph): A directed graph.

    Returns:
    List[List]: A list of SCCs, each represented by a list of nodes.
    """

    # Initialization
    index = 0
    indexes = {}
    lows = {}
    S = []  # Stack to maintain the order of visited nodes
    on_stack = set()  # Set to quickly check if a node is on the stack
    sorted_sccs = []  # List to hold the sorted strongly connected components

    def strongconnect(v):
        """
        Helper function to perform the depth-first search and identify SCCs.

        Parameters:
        v: The node to start the DFS from.
        """
        nonlocal index
        indexes[v] = index
        lows[v] = index
        index += 1
        S.append(v)
        on_stack.add(v)

        # Explore successors
        for w in G.successors(v):
            if w not in indexes:
                strongconnect(w)
                lows[v] = min(lows[v], lows[w])
            elif w in on_stack:
                lows[v] = min(lows[v], indexes[w])

        # If v is a root node, pop the stack and create an SCC
        if lows[v] == indexes[v]:
            scc = []
            while True:
                w = S.pop()
                on_stack.remove(w)
                scc.append(w)
                if w == v:
                    break
            # Reverse the SCC to maintain the order of finish times
            scc.reverse()
            sorted_sccs.append(scc)  # Append the SCC as a block

    # Process each node
    for v in G.nodes():
        if v not in indexes:
            strongconnect(v)

    # SCCs are completed in reverse topological order, so reverse the list
    sorted_sccs.reverse()
    return sorted_sccs
