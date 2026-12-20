"""Geometric diagnostics for direct exchange on recorded recoil paths.

Use the existing contact cutoffs for arrival and a separate geometric
assignment for competing products. Bond order, persistence, and event
probabilities need independent checks.
"""

from typing import NamedTuple

import numpy as np

from atomfab_gym.physics.geometry import bond_cutoff


def _forbidden_ring(graph):
    """Two short paths with the same endpoints give a square. Test odd cycles by coloring."""
    neighbors = [[] for _ in graph]
    for i, j in zip(*graph.nonzero()):
        neighbors[i].append(j)
    color = np.zeros(len(graph), int)
    for root in range(len(graph)):
        if color[root]:
            continue
        color[root] = 1
        queue = [root]
        for i in queue:
            seen = set()
            for j in neighbors[i]:
                if color[i] == color[j]:
                    return True
                if not color[j]:
                    color[j] = -color[i]
                    queue.append(j)
                for k in neighbors[j]:
                    if k != i:
                        if k in seen:
                            return True
                        seen.add(k)
    return False


def _obstruction(present, possible):
    # Above a slack t, edges with present > t are required and those with
    # possible < -t are excluded. Diagonal entries are always -infinity.
    fourth = np.partition(present, -4, axis=1)[:, -4].max()
    third = np.partition(possible, -3, axis=1)[:, -3].min()
    best = max(0., fourth, -third)
    if not _forbidden_ring(present > best):
        return best
    # Adding edges cannot destroy a forbidden ring. Find the largest
    # bottleneck over all such rings without enumerating them.
    levels = np.unique(present[present > best])
    lo, hi = 0, len(levels)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if _forbidden_ring(present >= levels[mid]):
            lo = mid
        else:
            hi = mid
    return levels[lo]


def honeycomb_obstruction(lattice, species, frames):
    """Distance margins in Å ruling out any intact substitutional assignment.

    Return (common, framewise) for one or more complete frames in persistent
    atom order. A positive common margin certifies a shared odd ring, square,
    excess coordination or deficit of possible neighbors. Framewise allows
    the witness to differ at every observation. Each guarantee holds for
    arbitrary changes in pair distances smaller than the reported margin.
    Zero is inconclusive. These are sufficient geometric tests only. They
    establish neither chemical bonding nor permanence between observations.
    """
    z, x = np.asarray(species), np.asarray(frames, float)
    n = len(lattice.ids)
    if z.shape != (n,) or not np.isin(z, [6, 14]).all():
        raise ValueError("Expected one C or Si atomic number per lattice site")
    if x.ndim != 3 or not len(x) or x.shape[1:] != (n, 3) or not np.isfinite(x).all():
        raise ValueError("Expected complete finite frames in persistent atom order")
    if np.any(lattice.adj.sum(1) != 3) or _forbidden_ring(lattice.adj):
        raise ValueError("Reference must be three-regular with no odd rings or squares")
    i, j = np.triu_indices(n, 1)
    cutoff = bond_cutoff(lattice.bond, z)[i, j]
    gap = np.full((n, n), -np.inf)
    weakest = np.full_like(gap, np.inf)
    strongest = gap.copy()
    framewise = np.inf
    for xyz in x:
        r = lattice.delta(xyz[i] - xyz[j])
        gap[i, j] = gap[j, i] = cutoff - np.linalg.norm(r, axis=1)
        framewise = min(framewise, _obstruction(gap, gap))
        if framewise == 0:
            return 0., 0.
        np.minimum(weakest, gap, out=weakest)
        np.maximum(strongest, gap, out=strongest)
    return _obstruction(weakest, strongest), framewise


def contact_blocks(lattice, species, frames, *, stride=None):
    """Split a pilot history at each sampled change of the full contact graph.

    Return positive step counts for split_recoil. Include any uniform nodes
    at multiples of stride as well as the final frame. Frame zero is the
    initial state. Freeze the schedule before the differential run. Contacts
    can change between samples or at different times on the corrected path.
    Detecting contact changes alone cannot ensure integration accuracy.
    """
    z, x = np.asarray(species), np.asarray(frames, float)
    n = len(z) if z.ndim == 1 else 0
    if not n or not np.isin(z, [6, 14]).all():
        raise ValueError("Expected a vector of C or Si atomic numbers")
    if x.ndim != 3 or len(x) < 2 or x.shape[1:] != (n, 3) or not np.isfinite(x).all():
        raise ValueError("Expected at least two finite frames in atom order")
    nodes = np.zeros(len(x), bool)
    nodes[[0, -1]] = True
    if stride is not None:
        if isinstance(stride, bool) or not isinstance(stride, (int, np.integer)) or stride < 1:
            raise ValueError("Expected a positive integer stride")
        nodes[::stride] = True
    # Process one row at a time to avoid a (time, atoms, atoms, 3) tensor.
    for i in range(n - 1):
        r = lattice.delta(x[:, i + 1:] - x[:, i, None])
        cut = bond_cutoff(lattice.bond, z, [i])[0, i + 1:]
        near = np.linalg.norm(r, axis=-1) < cut
        nodes[1:] |= np.any(near[1:] != near[:-1], axis=1)
    return np.diff(np.flatnonzero(nodes))


def radial_force_gap(lattice, frames, atom, cutoffs_A, forces, *, tolerance=1.e-6):
    """Test whether edge tensions could supply a force at one atom.

    Pass one support radius in Å per candidate neighbor (self excluded)
    and the required force or force correction on the selected atom at
    each frame, shape (time, 3). Return the rank of the unit edge directions
    and the part of the force orthogonal to their span. Tolerance is an
    absolute singular-value cutoff. Forces keep their input units.

    The gap is a lower bound on the error of any central-force correction
    on these edges, even with freely adjustable tensions at every frame.
    A zero gap gives no guarantee at neighboring atoms or later times.
    Angle-dependent forces have additional degrees of freedom.
    """
    x = np.asarray(frames, float)
    if (x.ndim != 3 or not len(x) or x.shape[2] != 3 or not np.isfinite(x).all()
            or not isinstance(atom, (int, np.integer)) or isinstance(atom, bool)
            or not 0 <= atom < x.shape[1]):
        raise ValueError("Expected finite frames and a valid atom index")
    cut, f = np.asarray(cutoffs_A, float), np.asarray(forces, float)
    if cut.shape != (x.shape[1],) or not np.isfinite(cut).all() or np.any(cut < 0):
        raise ValueError("Expected a finite nonnegative support radius per atom")
    if f.shape != (len(x), 3) or not np.isfinite(f).all():
        raise ValueError("Expected one finite force vector per frame")
    if not np.isscalar(tolerance) or not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Expected a finite nonnegative tolerance")
    r = lattice.delta(x - x[:, atom, None])
    d = np.linalg.norm(r, axis=-1)
    active = d < cut
    active[:, atom] = False
    if np.any(active & (d == 0)):
        raise ValueError("Undefined direction between coincident atoms")
    directions = np.divide(r, d[..., None], out=np.zeros_like(r), where=active[..., None])
    _, s, basis = np.linalg.svd(directions, full_matrices=False)
    keep = s > tolerance
    components = np.einsum("tij,tj->ti", basis, f)
    return keep.sum(axis=1), f - np.einsum("ti,tij->tj", components * keep, basis)


class ExchangeContacts(NamedTuple):
    """Best signed clearances in Å for one prospective silicon partner."""

    silicon: int
    silicon_pair: float
    carbon_single: float
    carbon_pair: float
    simultaneous: float

    @property
    def partial(self):
        """Positive if Si reached both destinations and C reached at least one, in either order."""
        return min(self.silicon_pair, self.carbon_single)

    def merge(self, other):
        """Combine chunks of the same trajectory, carbon and initial graph.

        Merge the four maxima before taking the partial margin. A simultaneous
        contact must have occurred within at least one of the two chunks.
        """
        if self.silicon != other.silicon:
            raise ValueError("Cannot combine different silicon partners")
        return ExchangeContacts(self.silicon, *(max(a, b) for a, b in zip(self[1:], other[1:])))


def _neighborhoods(lattice, species, initial_graph, carbon, frames):
    z = np.asarray(species)
    graph = np.asarray(initial_graph)
    x = np.asarray(frames, float)
    n = len(lattice.ids)
    if z.shape != (n,) or not np.isin(z, [6, 14]).all():
        raise ValueError("Expected one C or Si atomic number per site")
    if (graph.shape != (n, n) or graph.dtype != bool or graph.diagonal().any()
            or not np.array_equal(graph, graph.T)):
        raise ValueError("Expected a symmetric boolean graph without self edges")
    if (x.ndim != 3 or not len(x) or x.shape[1:] != (n, 3) or not np.isfinite(x).all()):
        raise ValueError("Expected finite nonempty frames in atom order")
    if (not isinstance(carbon, (int, np.integer)) or isinstance(carbon, bool)
            or not 0 <= carbon < n or z[carbon] != 6 or graph[carbon].sum() != 3):
        raise ValueError("Select a three-coordinate carbon atom")

    for j in np.flatnonzero(graph[carbon] & (z == 14)):
        if graph[j].sum() != 3 or (graph[carbon] & graph[j]).any():
            raise ValueError("Expected three-coordinate Si and four distinct outer neighbors")
        a = np.flatnonzero(graph[carbon] & (lattice.ids != j))
        b = np.flatnonzero(graph[j] & (lattice.ids != carbon))
        yield z, x, int(j), a, b


def _clearance(lattice, z, x, atom, neighbors):
    delta = lattice.delta(x[:, neighbors] - x[:, atom, None])
    cutoff = bond_cutoff(lattice.bond, z, [atom])[0, neighbors]
    return cutoff - np.linalg.norm(delta, axis=-1)


def exchange_contacts(lattice, species, initial_graph, carbon, frames):
    """Measure both sides of every neighboring C–Si swap in persistent atom order.

    Pass the pre-impact boolean adjacency and a nonempty (time, atoms, 3)
    position history in Å. The central atoms must each have three neighbors
    and four distinct outer neighbors between them. Other Si atoms are allowed.

    A positive pair margin means both destination contacts existed at one
    sampled time. Simultaneous requires all four at the same time. Neither
    tests loss of the old contacts, the central bond or the rest of the sheet.
    With every Cartesian position within e Å (Euclidean norm), each margin
    can change by at most 2e. This says nothing about unsampled times.
    """
    contacts = []
    for z, x, j, a, b in _neighborhoods(lattice, species, initial_graph, carbon, frames):
        si = _clearance(lattice, z, x, j, a).min(axis=1)
        c = _clearance(lattice, z, x, carbon, b)
        both = c.min(axis=1)
        contacts.append(ExchangeContacts(int(j), float(si.max()), float(c.max()),
                                         float(both.max()), float(np.minimum(si, both).max())))
    return tuple(contacts)


class ExchangeOpening(NamedTuple):
    """Pair kinematics at the first qualifying outward crossing."""

    silicon: int
    frame: int
    distance_A: float
    radial_A_fs: float
    transverse_A_fs: float
    normal_component_A_fs: float | None


def exchange_openings(lattice, species, initial_graph, carbon, frames, velocities, *, distance_A):
    """Find outward crossings after the four outer neighbors have changed.

    Supply positions as in exchange_contacts and matching full-step velocities
    in Å/fs. Return at most one record per neighboring Si. Require D[t-1] <
    distance_A <= D[t], four destination contacts and no original outer
    contacts at t. No interpolation or assumption about later frames.

    Resolve relative velocity along the instantaneous C–Si line (positive
    outward) and perpendicular to it. The last field is the magnitude of
    the transverse component projected onto the normal to carbon's two new
    bonds. It is undefined for collinear bonds. None of these measurements
    establishes a lasting exchange.
    """
    if not np.isscalar(distance_A) or not np.isfinite(distance_A) or distance_A <= 0:
        raise ValueError("Expected a positive finite crossing distance in Å")
    v = np.asarray(velocities, float)
    if v.shape != np.shape(frames) or not np.isfinite(v).all():
        raise ValueError("Expected finite velocities matching the position frames")
    records = []
    for z, x, j, a, b in _neighborhoods(lattice, species, initial_graph, carbon, frames):
        r = lattice.delta(x[:, carbon] - x[:, j])
        d = np.linalg.norm(r, axis=1)
        indices = 1 + np.flatnonzero((d[:-1] < distance_A) & (d[1:] >= distance_A))
        if not indices.size:
            continue
        candidates = x[indices]
        valid = np.ones(len(indices), dtype=bool)
        for atom, old, new in ((carbon, a, b), (j, b, a)):
            valid &= (_clearance(lattice, z, candidates, atom, new) > 0).all(axis=1)
            valid &= (_clearance(lattice, z, candidates, atom, old) < 0).all(axis=1)
        if not valid.any():
            continue
        t = int(indices[valid][0])
        axis = r[t] / d[t]
        w = v[t, carbon] - v[t, j]
        radial = w @ axis
        transverse = w - radial * axis
        arms = lattice.delta(x[t, b] - x[t, carbon])
        normal = np.cross(*arms)
        area = np.linalg.norm(normal)
        component = None if area <= 1e-12 else float(abs(transverse @ normal) / area)
        records.append(ExchangeOpening(j, t, float(d[t]), float(radial),
                                       float(np.linalg.norm(transverse)), component))
    return tuple(records)


class ArmPreference(NamedTuple):
    """Geometric assignment of four outer neighbors for a single C–Si pair."""

    silicon: int
    carbon_neighbors: np.ndarray
    gap_A2: np.ndarray
    first_contact: int | None


def arm_preferences(lattice, species, initial_graph, carbon, frames):
    """Rank candidate reconstructions for each Si adjacent to the struck carbon.

    Use the same inputs as exchange_contacts. Conditional on a central C–Si
    bond and two of the four outer atoms per center, minimize the sum of
    squared minimum-image distances to their assigned centers. This geometric
    cost is independent of bond energy. It makes an assignment even for a
    departing atom and must never be used to establish a product.

    Each row of carbon_neighbors contains the two preferred atom indices
    in increasing order. The gap to the next assignment is in Å². A gap of
    at most 1e-12 Å² gives [-1, -1]. first_contact is the first frame index
    where carbon reaches either of Si's original outer atoms, or None.
    """
    results = []
    for z, x, j, a, b in _neighborhoods(lattice, species, initial_graph, carbon, frames):
        arms = np.concatenate((a, b))
        dc = lattice.delta(x[:, arms] - x[:, carbon, None])
        ds = lattice.delta(x[:, arms] - x[:, j, None])
        # Assigning one arm to carbon instead of Si saves this squared distance.
        saving = np.sum(ds * ds, axis=2) - np.sum(dc * dc, axis=2)
        order = np.argsort(-saving, axis=1)
        ranked = np.take_along_axis(saving, order, axis=1)
        gap = ranked[:, 1] - ranked[:, 2]
        preferred = np.sort(arms[order[:, :2]], axis=1)
        preferred[gap <= 1.e-12] = -1
        cutoff = bond_cutoff(lattice.bond, z, [carbon])[0, b]
        contact = np.flatnonzero((np.linalg.norm(dc[:, 2:], axis=2) < cutoff).any(axis=1))
        results.append(ArmPreference(j, preferred, gap, int(contact[0]) if contact.size else None))
    return tuple(results)
