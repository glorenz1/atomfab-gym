"""Identify competing recoil boundaries for offline sampling.

Agreement is conditional on the chosen features and classifier family. It
does not verify an atomic product. Use independent trajectories to challenge
the agreement regions as well as the disagreement region.
"""

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import HalfspaceIntersection, QhullError

from atomfab_gym.physics.geometry import bond_cutoff


def bond_switch_margins(lattice, species, initial_graph, positions_A):
    """Score all single bond switches in a three-coordinated neighborhood.

    Use persistent atom indices, a boolean contact graph and a nonempty
    window of shape (frames, atoms, 3) in Å. Each returned path (a,i,j,b)
    keeps i-j, removes a-i and j-b and adds a-j and i-b. Enumerate induced
    paths with i < j, including both orientations of a possible rotation.

    The corresponding signed margin in Å is the smallest clearance from
    the existing contact cutoffs across ALL pairs and frames. A positive
    value means the entire proposed graph persists. A negative value
    rules it out. Zero is a boundary. No lattice-site assignment is needed.
    This neither identifies ring sizes nor verifies a reaction product.
    """
    z, graph = np.asarray(species), np.asarray(initial_graph)
    x = np.asarray(positions_A, float)
    if (z.ndim != 1 or not z.size or not np.isin(z, [6, 14]).all()
            or graph.shape != (z.size, z.size) or graph.dtype.kind != "b"
            or graph.diagonal().any() or not np.array_equal(graph, graph.T)
            or x.ndim != 3 or not x.size or x.shape[1:] != (z.size, 3)
            or not np.isfinite(x).all()):
        raise ValueError("Expected C/Si atoms, an undirected simple graph and finite frames")
    three = graph.sum(axis=1) == 3
    neighbors = [np.flatnonzero(row & three) for row in graph]
    paths = [(a, i, j, b) for i in np.flatnonzero(three) for j in neighbors[i] if i < j
             for a in neighbors[i] if a != j and not graph[a, j]
             for b in neighbors[j] if b != i and not graph[b, i] and not graph[a, b]]
    paths = np.asarray(paths, dtype=int).reshape(-1, 4)
    if not len(paths):
        return paths, np.empty(0)

    u, v = np.triu_indices(z.size, 1)
    cutoff = bond_cutoff(lattice.bond, z)[u, v]
    worst = np.full(len(u), np.inf)
    reversed_worst = worst.copy()
    for frame in x:
        gap = np.linalg.norm(lattice.delta(frame[u] - frame[v]), axis=1) - cutoff
        signed = np.where(graph[u, v], -gap, gap)
        worst = np.minimum(worst, signed)
        reversed_worst = np.minimum(reversed_worst, -signed)

    # Only four pairs change. One of the five smallest original clearances
    # must be the limiting unchanged pair, even for tied distances.
    index = np.empty(graph.shape, int)
    index[u, v] = index[v, u] = np.arange(len(u))
    a, i, j, b = paths.T
    changes = np.stack([index[a, i], index[j, b], index[a, j], index[i, b]], axis=1)
    margin = reversed_worst[changes].min(axis=1)
    for k in np.argpartition(worst, 4)[:5]:
        keep = (changes != k).all(axis=1)
        margin[keep] = np.minimum(margin[keep], worst[k])
    return paths, margin

def passage_distance(height_A, projection_A, *, lower_A=1.42, upper_A=5.):
    """Return passage and signed distance to reversing it on a sampled path.

    The last axis is time. Supply normal rise of the struck C and the
    projection of C minus Si onto the initial in-plane C-to-Si direction,
    in Å. Start at the first rise >= lower_A. Include the first subsequent
    frame below lower_A or >= upper_A, then stop. Passage requires at least
    one nonnegative projection in this window.

    The magnitude is the infimum uniform perturbation of the supplied
    coordinates that changes the answer. Each coordinate at each frame can
    vary independently. Positive favors passage. At zero use the returned
    boolean for threshold ties. This tests a geometric diagnostic only.
    """
    h, p = np.asarray(height_A, float), np.asarray(projection_A, float)
    if (h.ndim < 1 or h.shape != p.shape or not h.size
            or not np.isfinite(h).all() or not np.isfinite(p).all()
            or np.ndim(lower_A) or np.ndim(upper_A)
            or not -np.inf < lower_A < upper_A < np.inf):
        raise ValueError("Require aligned finite paths and increasing finite bounds")

    # Keep the least error required to reach each state without a previous
    # passage. Simultaneous constraints cost their maximum, alternatives
    # their minimum. Open and closed faces have the same infimum.
    before = np.zeros(h.shape[:-1])
    live = ended = hit = np.inf
    low = lower_A - h
    high = h - upper_A
    for k in range(h.shape[-1]):
        a, b, q = low[..., k], high[..., k], p[..., k]
        enter = np.maximum(before, a)
        hit = np.minimum(hit, np.maximum(np.minimum(live, enter), -q))
        exit_cost = np.maximum(live, np.minimum(-a, -b))
        ended = np.minimum(ended, np.maximum(exit_cost, q))
        stay = np.maximum(live, np.maximum(a, b))
        live = np.maximum(np.minimum(enter, stay), q)
        before = np.maximum(before, -a)
    miss = np.minimum(before, np.minimum(live, ended))

    # Evaluate exact ties separately, including the exit frame itself.
    started = np.logical_or.accumulate(low <= 0, axis=-1)
    exits = started[..., :-1] & ((low[..., 1:] > 0) | (high[..., 1:] >= 0))
    window = started.copy()
    window[..., 2:] &= ~np.logical_or.accumulate(exits[..., :-1], axis=-1)
    return np.any(window & (p >= 0), axis=-1), miss - hit


def passage_fractions(height_A, projection_A, *, error_A=0., lower_A=1.42, upper_A=5.):
    """Bound the angular fraction of projected passage at one fixed transfer.

    Rows are equally spaced azimuths over one turn without a duplicate
    endpoint. Columns are common times. Interpolate both coordinates
    linearly in azimuth, including the seam. A row containing NaN marks
    both adjacent segments unknown. Return lower and upper fractions
    under a uniform coordinate error error_A relative to this interpolant.

    The caller must justify any error envelope, including interpolation
    error between nodes. Equality at a positive error budget is treated
    as uncertain. These are conditional geometric bounds, with no
    confidence level or structural outcome implied.
    """
    h, p = np.asarray(height_A, float), np.asarray(projection_A, float)
    if (h.ndim != 2 or h.shape != p.shape or len(h) < 3 or not h.size
            or np.isinf(h).any() or np.isinf(p).any()
            or np.ndim(error_A) or not 0 <= error_A < np.inf
            or np.ndim(lower_A) or np.ndim(upper_A)
            or not -np.inf < lower_A < upper_A < np.inf):
        raise ValueError("Expected aligned angular paths, ordered bounds and a finite error >= 0")
    valid = np.isfinite(h).all(axis=1) & np.isfinite(p).all(axis=1)
    i = np.flatnonzero(valid & np.roll(valid, -1))
    if not i.size:
        return 0., 1.

    # Every change in feasibility must cross one of the elementary
    # thresholds shifted by the error radius. Partition all arcs at once.
    j = (i+1) % len(h)
    values = np.concatenate((h - lower_A, h - upper_A, p), axis=1)
    cuts = [np.arange(len(i)+1)]
    for shift in {-error_A, error_A}:
        left, right = values[i] - shift, values[j] - shift
        row, col = np.nonzero(((left < 0) & (right > 0)) | ((left > 0) & (right < 0)))
        a, b = left[row, col], right[row, col]
        cuts.append(row + a / (a-b))
    edges = np.unique(np.concatenate(cuts))
    widths = np.diff(edges) / len(h)
    index = np.floor(edges[:-1]).astype(int)
    t = ((edges[:-1] - index) + np.diff(edges)/2)[:, None]

    # Keep memory bounded even when many frames cross both thresholds.
    lower, upper = 0., (len(h) - len(i)) / len(h)
    batch = max(1, 262144 // h.shape[1])
    for start in range(0, len(index), batch):
        part = slice(start, start + batch)
        k = index[part]

        def interpolate(x):
            first = x[i[k]]
            return first + t[part]*(x[j[k]] - first)

        passed, distance = passage_distance(interpolate(h), interpolate(p),
                                            lower_A=lower_A, upper_A=upper_A)
        lower += widths[part][distance > error_A if error_A else passed].sum()
        upper += widths[part][distance >= -error_A if error_A else passed].sum()
    return min(1., float(lower)), min(1., float(upper))


def zero_failure_limit(measures, counts, *, alpha=.05):
    """Upper limit on missed measure *if* a fixed audit finds zero failures.

    Specify the known measure of each disjoint region and a prespecified
    integer number of independent reference draws within each, sampled
    according to that measure. Returns the worst total failure measure
    consistent with seeing no failures with probability at least alpha.
    Unsampled regions contribute their full measure. Units follow measures.

    For a one-sided 1-alpha bound use this value only on zero failures and
    the full measure otherwise. Count any unresolved check as a failure.
    Freeze the test, partition, model and sample counts before collecting
    independent data. Invalid for optional stopping, shared random draws,
    fitted validation data or selecting the best of multiple models.
    """
    w, n = np.asarray(measures, float), np.asarray(counts)
    if (w.ndim != 1 or not w.size or n.shape != w.shape or n.dtype.kind not in "iu"
            or np.any(n < 0) or np.any(w < 0) or not np.isfinite(w.sum())
            or np.ndim(alpha) or not 0 < alpha < 1):
        raise ValueError("Expected finite region measures, integer counts and 0 < alpha < 1")
    unknown = w[n == 0].sum()
    keep = (n > 0) & (w > 0)
    if not keep.any():
        return float(unknown)

    # With t = -log(1-p), maximize sum w*(1-exp(-t)) subject to
    # sum n*t <= -log(alpha). Equalize the largest marginal gains
    # (w/n)*exp(-t) until the log-probability budget is spent.
    w, n = w[keep], n[keep].astype(float)
    gain = np.log(w) - np.log(n)
    order = np.argsort(gain)[::-1]
    gaps = -np.diff(gain[order])
    active = np.cumsum(n[order])
    cost = np.r_[0., np.cumsum(gaps * active[:-1])]
    budget = -np.log(alpha)
    j = np.searchsorted(cost, budget, side="right") - 1
    last = (budget - cost[j]) / active[j]
    t = np.cumsum(np.r_[last, gaps[:j][::-1]])[::-1]
    return float(unknown + w[order[:j+1]] @ (-np.expm1(-t)))


def threshold_vertices(features, passed):
    """Extreme weights and thresholds consistent with resolved binary trials.

    Each candidate predicts passage if features @ weights > threshold. Weights
    are nonnegative and sum to one. Orient each feature in the direction that
    should favor passage. Supply one row per resolved trajectory and boolean
    labels. Keep unresolved cases separate. Intended for a few features only.

    Return (weights, thresholds) with one row per vertex of the closure of the
    feasible set. The smallest and largest score over this set occur at these
    vertices. A zero margin is a boundary. Reject inconsistent observations
    rather than fitting a soft threshold.
    """
    x, y = np.asarray(features, float), np.asarray(passed)
    if (x.ndim != 2 or not x.shape[1] or not np.isfinite(x).all()
            or y.shape != (len(x),) or y.dtype.kind != 'b' or y.all() or not y.any()):
        raise ValueError("Supply finite feature rows and both boolean classes")
    d = x.shape[1]
    if d == 1:
        interval = np.array([x[~y].max(), x[y].min()])
        if interval[0] >= interval[1]:
            raise ValueError("No strict separator")
        return np.ones((2, 1)), interval

    # A positive rescaling preserves the family after weights are normalized.
    origin = x.mean(axis=0)
    scale = np.ptp(x, axis=0)
    scale[scale == 0] = 1.
    z = (x - origin) / scale

    # Eliminate w_last = 1 - sum(w_other). The free variables are the
    # first d-1 weights and the threshold. Rows encode A @ free + b <= 0.
    sign = np.where(y, 1., -1.)
    trials = np.column_stack((z[:, -1:] - z[:, :-1], np.ones(len(x))))
    a = np.vstack((sign[:, None] * trials, -np.eye(d)[:-1], np.r_[np.ones(d-1), 0.]))
    b = np.r_[-sign * z[:, -1], np.zeros(d-1), -1.]

    # Largest inscribed ball supplies a strictly interior point for Qhull.
    solution = linprog(-np.eye(d+1)[-1], np.column_stack((a, np.linalg.norm(a, axis=1))),
                       -b, bounds=(None, None), method="highs")
    if not solution.success or solution.x[-1] < 1e-9:
        raise ValueError("No numerically resolved strict separator")
    try:
        points = HalfspaceIntersection(np.column_stack((a, b)), solution.x[:-1]).intersections
    except QhullError as error:
        raise ArithmeticError("Unable to resolve boundary vertices") from error
    if not np.isfinite(points).all() or np.max(a @ points.T + b[:, None]) > 1e-9:
        raise ArithmeticError("Unstable boundary vertices")
    free = points[:, :-1]
    weights = np.column_stack((free, 1. - free.sum(axis=1)))
    weights[np.abs(weights) < 1e-12] = 0.
    weights = weights.clip(min=0.) / scale
    total = weights.sum(axis=1)
    return weights / total[:, None], (points[:, -1] + weights @ origin) / total


def boundary_regions(normals, thresholds):
    """Partition impulse space into disjoint cells up to zero-area boundaries.

    Each row tests normal @ delta_v > threshold. For affine features A @
    delta_v + b, use normals = weights @ A and thresholds = cuts - weights @ b.
    Yield (sign, cell_normals, cell_thresholds) for region_cross_section or
    sample_region_angles. The sign is +1 or -1 for unanimity, 0 for disagreement.
    A constant zero margin gives ambiguity everywhere. Cells may have zero mass.

    Use all cells when estimating rates. A selectively sampled disagreement
    region alone cannot detect systematic errors shared by all candidates.
    """
    n, h = np.asarray(normals, float), np.asarray(thresholds, float)
    if (h.ndim != 1 or not h.size or n.shape != (len(h), 3)
            or not np.isfinite(n).all() or not np.isfinite(h).all()):
        raise ValueError("Supply at least one finite 3-vector and threshold")
    fixed = np.all(n == 0., axis=1)
    positive = (h[fixed] <= 0.).any()
    negative = (h[fixed] >= 0.).any()
    if positive and negative:
        yield 0, n[:0], h[:0]
        return
    n, h = n[~fixed], h[~fixed]
    # For each possible initial sign, stop at the first dissenting plane.
    # If a constant test fixed this sign, even plane zero can dissent.
    signs = (1,) if positive else (-1,) if negative else (1, -1)
    start = 0 if fixed.any() else 1
    for sign in signs:
        for j in range(start, len(h)):
            direction = np.full(j+1, sign)
            direction[-1] *= -1
            yield 0, direction[:, None] * n[:j+1], direction * h[:j+1]
        yield sign, sign*n, sign*h
