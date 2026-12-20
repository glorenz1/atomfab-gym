"""Reachable substitutional targets on the periodic honeycomb site graph."""
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, shortest_path

from atomfab_gym.physics.geometry import create_graphene


@dataclass(frozen=True)
class TargetStructure:
    initial: tuple
    sites: tuple
    pattern: str
    editable: tuple
    sensitive: tuple = ()

    def occupancy(self, lattice):
        return np.isin(lattice.ids, self.sites)


class Lattice:
    def __init__(self, nx=4, ny=3, *, pbc=(True,True,False), bond=1.460601, vacuum=30.):
        self.nx, self.ny = nx, ny
        self.bond = bond
        self.pbc = tuple(pbc)
        if np.shape(pbc)!=(3,) or np.asarray(pbc).dtype!=bool:
            raise ValueError("Expected three boolean boundary flags")
        self.positions, _, self.box = create_graphene(nx, ny, bond_length=self.bond, vacuum=vacuum)
        self.ids = np.arange(len(self.positions))
        if all(self.pbc[:2]):
            # The reference sheet is planar. Query local pairs in its periodic xy box.
            tree = cKDTree(self.positions[:, :2] % self.box[:2], boxsize=self.box[:2])
            pairs = tree.query_pairs(self.bond * (1 + 1e-5) + 1e-8, output_type="ndarray")
            delta = self.delta(self.positions[pairs[:, 0]] - self.positions[pairs[:, 1]])
            pairs = pairs[np.isclose(np.linalg.norm(delta, axis=1), self.bond)]
            self.edges = pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]
        else:
            delta = self.delta(self.positions[None, :] - self.positions[:, None])
            adj = np.isclose(np.linalg.norm(delta, axis=-1), self.bond)
            self.edges = np.column_stack(np.where(np.triu(adj, 1)))
        i, j = self.edges.T
        self.topology = csr_matrix((np.ones(2*len(i), bool), (np.r_[i, j], np.r_[j, i])),
                                   shape=(len(self.ids), len(self.ids)))
        degrees = np.diff(self.topology.indptr)
        if all(self.pbc[:2]) and not np.all(degrees == 3):
            raise ValueError("Each graphene site must have three distinct neighbors")
        self.neighbors = (self.topology.indices.reshape(-1, 3) if np.all(degrees == 3)
                          else tuple(np.split(self.topology.indices, self.topology.indptr[1:-1])))
        self._distance_key = None

    @cached_property
    def adj(self):
        return self.topology.toarray()

    @cached_property
    def hops(self):
        return shortest_path(self.topology, directed=False, unweighted=True).astype(int)

    def _editable_graph(self, editable):
        allowed = np.zeros(len(self.ids), dtype=bool)
        allowed[list(editable)] = True
        if allowed.all():
            return self.topology
        graph = self.topology.multiply(allowed[:, None]).multiply(allowed).tocsr()
        graph.eliminate_zeros()
        return graph

    def target_distances(self, editable, sites):
        """N by K exact distances to this target, cached for the current drawing."""
        key = tuple(editable), tuple(sites)
        if key != self._distance_key:
            graph = self._editable_graph(editable)
            distances = shortest_path(graph, directed=False, unweighted=True, indices=list(sites)).T
            distances.flags.writeable = False
            self._distances, self._distance_key = distances, key
        return self._distances

    def delta(self, vector):
        return vector - np.rint(vector / self.box) * self.box * self.pbc

    def validate(self, target):
        initial, sites, region = map(tuple, (target.initial, target.sites, target.editable))
        for group in (region, initial, sites):
            if not group or len(set(group)) != len(group) or any(
                not isinstance(i, (int, np.integer)) or not 0 <= i < len(self.ids) for i in group
            ):
                raise ValueError("Supply distinct, in-range integer sites")
        if not 1 <= len(sites) == len(initial) or set(initial) == set(sites):
            raise ValueError("Use the same positive Si count and a distinct target")
        if not set(initial + sites) <= set(region):
            raise ValueError("Initial and target dopants must lie in the editable region")
        _, labels = connected_components(self.topology[list(region)][:, list(region)], directed=False)
        components = dict(zip(region, labels))
        if sorted(components[i] for i in initial) != sorted(components[i] for i in sites):
            raise ValueError("Target is unreachable within the editable region")
        if (len(set(target.sensitive)) != len(target.sensitive)
                or any(not isinstance(i, (int, np.integer)) or i not in region for i in target.sensitive)):
            raise ValueError("Sensitive sites must be distinct editable site IDs")


def assignment_cost(target_costs, occupied):
    """Minimum sum for a one-to-one assignment, including fractional costs."""
    costs = target_costs[np.asarray(occupied)]
    return costs[linear_sum_assignment(costs)].sum()


def matching_distance(target_costs, occupied):
    return int(assignment_cost(target_costs, occupied))
