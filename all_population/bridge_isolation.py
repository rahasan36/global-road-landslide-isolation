"""Global landslide hazard on roads and the isolation of settled population

Bridge search for single-closure isolation. Closing one edge of a road network
leaves a node without a route to every destination when the edge is a bridge
between the node and the destinations. One depth-first search from a virtual
node joined to all destinations finds every such edge. The population behind
each is the sum over the search tree below it, and the closures that isolate a
node are the bridges on its tree path to the destinations.

Usage: bridge_isolation.py test

Author: Rakibul Ahasan
"""
import heapq
import sys

import numpy as np
from numba import njit


@njit(cache=True)
def adjacency(n, a, b):
    """Neighbors and edge numbers of every node, as compressed rows."""
    indptr = np.zeros(n + 1, np.int64)
    for i in range(len(a)):
        indptr[a[i] + 1] += 1
        indptr[b[i] + 1] += 1
    for i in range(n):
        indptr[i + 1] += indptr[i]
    fill = indptr[:-1].copy()
    nbr = np.empty(2 * len(a), np.int32)
    eid = np.empty(2 * len(a), np.int32)
    for i in range(len(a)):
        k = fill[a[i]]
        nbr[k] = b[i]
        eid[k] = i
        fill[a[i]] = k + 1
        k = fill[b[i]]
        nbr[k] = a[i]
        eid[k] = i
        fill[b[i]] = k + 1
    return indptr, nbr, eid


@njit(cache=True)
def _search(n, indptr, nbr, eid, allowed, destinations):
    """Depth-first search from a virtual node n joined to the destinations by edges numbered from len(allowed)."""
    m = len(allowed)
    disc = np.full(n + 1, -1, np.int32)
    low = np.zeros(n + 1, np.int32)
    parent = np.full(n + 1, -1, np.int32)
    parent_edge = np.full(n + 1, -1, np.int32)
    pointer = indptr.copy()
    virtual = np.full(n + 1, -1, np.int32)
    for i in range(len(destinations)):
        virtual[destinations[i]] = i
    order = np.empty(n + 1, np.int32)
    stack = np.empty(n + 1, np.int32)
    root_pointer = 0
    top = 0
    stack[0] = n
    disc[n] = 0
    order[0] = n
    count = 1
    while top >= 0:
        v = stack[top]
        w = -1
        e = -1
        if v == n:
            if root_pointer < len(destinations):
                w = destinations[root_pointer]
                e = m + root_pointer
                root_pointer += 1
        elif virtual[v] >= 0:
            w = n
            e = m + virtual[v]
            virtual[v] = -1
        else:
            while pointer[v] < indptr[v + 1]:
                k = pointer[v]
                pointer[v] += 1
                if allowed[eid[k]]:
                    w = nbr[k]
                    e = eid[k]
                    break
        if w < 0:
            top -= 1
            if top >= 0:
                p = stack[top]
                if low[v] < low[p]:
                    low[p] = low[v]
            continue
        if e == parent_edge[v]:
            continue
        if disc[w] < 0:
            disc[w] = count
            low[w] = count
            order[count] = w
            count += 1
            parent[w] = v
            parent_edge[w] = e
            top += 1
            stack[top] = w
        elif disc[w] < low[v]:
            low[v] = disc[w]
    order = order[:count]
    bridge = np.zeros(n + 1, np.bool_)
    for i in range(1, count):
        v = order[i]
        if parent_edge[v] < m and low[v] > disc[parent[v]]:
            bridge[v] = True
    return disc, parent, parent_edge, order, bridge


@njit(cache=True)
def _below(order, parent, weights):
    total = weights.copy()
    for i in range(len(order) - 1, 0, -1):
        v = order[i]
        total[parent[v]] += total[v]
    return total


@njit(cache=True)
def _along(order, parent, parent_edge, bridge, values, group, groups, n):
    out = np.zeros((n + 1, groups), np.float64)
    for i in range(1, len(order)):
        v = order[i]
        out[v] = out[parent[v]]
        if bridge[v]:
            e = parent_edge[v]
            out[v, group[e]] += values[e]
    return out


class Search:
    """Bridges between every node and a set of destinations, on the edges marked as allowed."""

    def __init__(self, n, indptr, nbr, eid, allowed, destinations):
        self.n, self.m = n, len(allowed)
        destinations = np.unique(np.asarray(destinations, np.int32))
        self.disc, self.parent, self.parent_edge, self.order, self.bridge = _search(n, indptr, nbr, eid, allowed, destinations)
        self.served = self.disc[:n] >= 0
        self.children = np.flatnonzero(self.bridge)
        self.edges = self.parent_edge[self.children]

    def behind(self, weights):
        """Weight left without a route when each bridge closes, in the order of self.edges."""
        w = np.zeros((self.n + 1, weights.shape[1]), np.float64)
        w[:self.n] = weights
        return _below(self.order, self.parent, w)[self.children]

    def along(self, values, group=None, groups=1):
        """Sum, for every node, of the values of the edges whose closure isolates it, in one column per group of edges."""
        if group is None:
            group = np.zeros(self.m, np.int8)
        return _along(self.order, self.parent, self.parent_edge, self.bridge, values, group, groups, self.n)[:self.n]


@njit(cache=True)
def detour(indptr, nbr, eid, allowed, minutes, length, unpaved, rate, source, target, skip, limit, dist, stamp, mark, back_node, back_edge):
    """Fastest route from source to target without the edge skip: minutes, km, unpaved km and summed rate, or -1 beyond the limit."""
    heap = [(0.0, np.int64(source))]
    dist[source] = 0.0
    stamp[source] = mark
    found = False
    while len(heap) > 0:
        d, v = heapq.heappop(heap)
        if d > dist[v]:
            continue
        if v == target:
            found = True
            break
        if d > limit:
            break
        for k in range(indptr[v], indptr[v + 1]):
            e = eid[k]
            if e == skip or not allowed[e]:
                continue
            w = nbr[k]
            nd = d + minutes[e]
            if stamp[w] != mark or nd < dist[w]:
                dist[w] = nd
                stamp[w] = mark
                back_node[w] = v
                back_edge[w] = e
                heapq.heappush(heap, (nd, np.int64(w)))
    if not found:
        return -1.0, 0.0, 0.0, 0.0
    km = 0.0
    rough = 0.0
    hazard = 0.0
    v = target
    while v != source:
        e = back_edge[v]
        km += length[e]
        if unpaved[e]:
            rough += length[e]
        hazard += rate[e]
        v = back_node[v]
    return dist[target], km, rough, hazard


def isolation_by_edge(n, a, b, destinations, weights):
    """Weight behind each edge, shape (m, k), and the mask of nodes that reach a destination."""
    a = np.asarray(a, np.int32)
    b = np.asarray(b, np.int32)
    indptr, nbr, eid = adjacency(n, a, b)
    s = Search(n, indptr, nbr, eid, np.ones(len(a), np.bool_), destinations)
    behind = np.zeros((len(a), weights.shape[1]))
    behind[s.edges] = s.behind(np.where(s.served[:, None], weights, 0.0))
    return behind, s.served


def _direct(n, a, b, destinations, weights, values):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    def reached(keep):
        g = coo_matrix((np.ones(keep.sum()), (a[keep], b[keep])), shape=(n, n))
        _, label = connected_components(g, directed=False)
        return np.isin(label, np.unique(label[destinations]))

    base = reached(np.ones(len(a), bool))
    out = np.zeros((len(a), weights.shape[1]))
    along = np.zeros((n, values.shape[1]))
    for e in range(len(a)):
        keep = np.ones(len(a), bool)
        keep[e] = False
        cut = base & ~reached(keep)
        out[e] = weights[cut].sum(axis=0)
        along[cut] += values[e]
    return out, base, along


def self_test(cases=300, seed=7):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    rng = np.random.default_rng(seed)
    isolating, routes = 0, 0
    for _ in range(cases):
        n = int(rng.integers(2, 60))
        m = int(rng.integers(1, 2 * n))
        a = rng.integers(0, n, m)
        b = rng.integers(0, n, m)
        loop = a == b
        b[loop] = (a[loop] + 1) % n
        destinations = rng.choice(n, min(n, int(rng.integers(1, 4))), replace=False)
        weights = rng.integers(0, 100, (n, 2)).astype(float)
        values = rng.random((m, 2))
        got, served = isolation_by_edge(n, a, b, destinations, weights)
        indptr, nbr, eid = adjacency(n, a.astype(np.int32), b.astype(np.int32))
        s = Search(n, indptr, nbr, eid, np.ones(m, np.bool_), destinations)
        want, base, along = _direct(n, a, b, destinations, weights, values)
        assert np.array_equal(served, base)
        assert np.allclose(got, want), (n, m)
        group = rng.integers(0, 2, m).astype(np.int8)
        got_along = s.along(values[:, 0], group, 2)
        split = np.zeros((m, 2))
        split[np.arange(m), group] = values[:, 0]
        _, _, along = _direct(n, a, b, destinations, weights, split)
        assert np.allclose(np.where(base[:, None], got_along, 0.0), along)
        isolating += int((want.sum(axis=1) > 0).sum())
        half = rng.random(m) < 0.7
        part = Search(n, indptr, nbr, eid, half, destinations)
        if half.any():
            want_part, base_part, _ = _direct(n, a[half], b[half], destinations, weights, values[half])
            assert np.array_equal(part.served, base_part)
            behind = np.zeros((m, 2))
            behind[part.edges] = part.behind(np.where(part.served[:, None], weights, 0.0))
            assert np.allclose(behind[half], want_part)
        minutes = rng.random(m) + 0.1
        e = int(rng.integers(0, m))
        keep = np.ones(m, bool)
        keep[e] = False
        order = np.argsort(minutes[keep])
        aa, bb, mm = a[keep][order], b[keep][order], minutes[keep][order]
        lo, hi = np.minimum(aa, bb), np.maximum(aa, bb)
        _, first = np.unique(lo * n + hi, return_index=True)
        g = coo_matrix((np.r_[mm[first], mm[first]], (np.r_[lo[first], hi[first]], np.r_[hi[first], lo[first]])), shape=(n, n)).tocsr()
        want_time = dijkstra(g, directed=False, indices=int(a[e]))[int(b[e])]
        dist, stamp = np.zeros(n), np.zeros(n, np.int32)
        t, km, rough, hazard = detour(indptr, nbr, eid, np.ones(m, np.bool_), minutes, np.ones(m), np.zeros(m, np.bool_), np.zeros(m),
                                      int(a[e]), int(b[e]), e, 1e9, dist, stamp, 1, np.zeros(n, np.int32), np.zeros(n, np.int32))
        assert (t < 0 and not np.isfinite(want_time)) or abs(t - want_time) < 1e-9
        routes += int(t >= 0)
    print(f"{cases} random networks agree with direct edge removal: {isolating} isolating edges, {routes} detours")


if __name__ == "__main__":
    if sys.argv[1:] == ["test"]:
        self_test()
