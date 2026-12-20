"""Coordinate-derived site and bond diagnostics. Indices always refer to persistent atoms."""

from dataclasses import dataclass
import numpy as np
from atomfab_gym.physics.geometry import bond_cutoff


@dataclass
class Structure:
    site: np.ndarray
    graph: np.ndarray
    coordination: np.ndarray
    height: np.ndarray
    intact: bool
    collision: bool
    vacant: tuple
    detached: tuple
    stretched: tuple


def sheet_translation(lattice, x, reference_xyz, species):
    """In-plane drift of the majority carbon scaffold, using persistent atom IDs.

    Center the minimum images around the unwrapped median so an edge crossing
    or one recoiling atom cannot drag the inferred site basins with it.
    """
    carbon = np.asarray(species) == 6
    if not carbon.any():
        raise ValueError("Carbon scaffold required for graphene registration")
    d = (np.asarray(x) - reference_xyz)[carbon]
    center = np.median(d, axis=0)
    # Use the circular mean only to choose a continuous image of the cluster;
    # the median estimates the shift. In particular a wrapped sheet translated
    # by half a period can have equal populations in two coordinate images.
    for axis in (0, 1):
        if lattice.pbc[axis]:
            length = lattice.box[axis]
            phase = np.mean(np.exp((2j * np.pi / length) * d[:, axis]))
            if abs(phase) > 1e-12:
                image = length * np.angle(phase) / (2 * np.pi)
                center[axis] = image + length * np.rint((center[axis] - image) / length)
    shift = center + np.median(lattice.delta(d - center), axis=0)
    shift[2] = 0.0
    return shift


def analyze(lattice, x, species, reference=None, *, site_shift=None, off_lattice=False):
    """Off-lattice specimens may have vacancies or adatoms but cannot score as intact."""
    expected_count = len(species) if off_lattice else len(lattice.ids)
    if x.shape != (expected_count, 3) or not np.isfinite(x).all():
        raise ValueError("Finite complete (N,3) atomic coordinates required")
    def separation(axis, targets):
        delta = x[:, axis, None] - targets[None, :, axis]
        if lattice.pbc[axis]:
            delta -= np.rint(delta / lattice.box[axis]) * lattice.box[axis]
        return delta

    dz = separation(2,x)
    sq = separation(0,x)**2 + separation(1,x)**2 + dz**2
    np.fill_diagonal(sq, np.inf)
    cutoff = bond_cutoff(lattice.bond, species)
    graph = sq < cutoff**2
    coord = graph.sum(axis=1)
    height = np.sum(dz * graph, axis=1) / np.maximum(1, coord)
    sites_xyz = lattice.positions if site_shift is None else lattice.positions + site_shift
    rsq = separation(0,sites_xyz)**2 + separation(1,sites_xyz)**2
    site = np.argmin(rsq, axis=1)
    relative_z = lattice.delta(x - lattice.positions[0])[:, 2]
    detached = (coord == 0) & (
        (np.abs(relative_z - np.median(relative_z)) > 2.5) | (rsq[np.arange(len(x)), site] > 0.75**2)
    )
    site[(rsq[np.arange(len(x)), site] > 0.75**2) | detached] = -1
    valid = site >= 0
    occ = np.bincount(site[valid], minlength=len(lattice.ids))
    site[valid & (occ[np.maximum(site, 0)] > 1)] = -1
    intact = bool(not off_lattice and np.all(site >= 0)
                  and np.array_equal(graph, lattice.adj[np.ix_(site, site)]))
    vacant = tuple(map(int, np.flatnonzero(occ == 0)))
    if reference is not None and np.all(site >= 0):
        reference = lattice.adj[np.ix_(site, site)]
    stretched = (
        ()
        if reference is None
        else tuple(map(tuple, np.argwhere(np.triu(reference & (sq > (1.20 * cutoff) ** 2), 1)).tolist()))
    )
    return Structure(
        site,
        graph,
        coord,
        height,
        intact,
        bool(np.min(sq) < 0.85**2),
        vacant,
        tuple(map(int, np.flatnonzero(detached))),
        stretched,
    )


def changes(before, after, species, origin, now, lattice):
    exchanges = []
    if before.intact and after.intact and not (before.collision or after.collision):
        changed = np.flatnonzero((species == 14) & (before.site != after.site))
        old = np.argsort(before.site)
        for a in changed:
            b = old[after.site[a]]
            if species[b] == 6 and after.site[b] == before.site[a]:
                exchanges.append([int(a), int(b)])
    lost = before.graph & ~after.graph
    added = after.graph & ~before.graph
    return dict(
        exchanges=exchanges,
        bonds_lost=np.argwhere(np.triu(lost, 1)).tolist(),
        bonds_formed=np.argwhere(np.triu(added, 1)).tolist(),
        coordination_changed=np.flatnonzero(before.coordination != after.coordination).tolist(),
        buckling_inversions=np.flatnonzero(
            (before.height * after.height < 0)
            & (np.abs(before.height) > 0.15)
            & (np.abs(after.height) > 0.15)
            & (species == 14)
        ).tolist(),
        max_displacement_A=float(np.max(np.linalg.norm(now - origin, axis=1))),
        empty_basins=list(after.vacant),
        detached_atoms=list(after.detached),
        # A migrating atom can briefly leave an empty basin without creating a vacancy.
        vacancy_candidates=[int(before.site[a]) for a in after.detached if before.site[a] in after.vacant],
        stretched_bonds=list(after.stretched),
    )


def defect_atoms(lattice, structure, initial_sites, last_intact_graph=None):
    """Separate changed connectivity from loss of registration to fixed lab-frame basins."""
    site = structure.site
    assigned = site >= 0
    index = np.where(assigned, site, initial_sites)
    expected = lattice.adj[np.ix_(index, index)]
    wrong = (structure.graph != expected) & assigned[:, None] & assigned[None, :]
    if not structure.intact:
        if last_intact_graph is None:
            last_intact_graph = lattice.adj[np.ix_(initial_sites, initial_sites)]
        changed = structure.graph != last_intact_graph
        wrong = changed & (wrong | ~assigned[:, None] | ~assigned[None, :])
    ids = np.flatnonzero(wrong.any(axis=1) | (structure.coordination != lattice.adj.sum(1)[index]))
    return set(ids.tolist()).union(structure.detached)
