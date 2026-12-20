"""Offline bounds and endpoint distributions for a specified STEM response.

These solvers consume a physical hypothesis and an explicitly supplied state.
They neither advance an episode nor provide predictions to a policy.
"""
from itertools import combinations

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import expm_multiply
from scipy.stats import poisson

from .stem import FIRST_SHELL_A, projected_offsets


def _finite_fluence_bound(edges, rates, goal, fluence, ceiling):
    """Bound success for one mobile Si by uniformizing the relaxed control problem."""
    dest, src = np.asarray(edges).T
    incoming, total = np.asarray(rates).T
    n = len(ceiling)
    clock = np.bincount(src, weights=total, minlength=n).max()
    mean = clock*fluence
    if not np.isfinite(mean):
        return ceiling
    # Give the controller the number of opportunities in advance. For
    # extremely large exposures, bound the uncomputed tail by the unlimited
    # solution. No truncation discards mass or favors a tighter certificate.
    last = int(min(2048, np.ceil(mean + 10*np.sqrt(mean) + 20)))
    weights = poisson.pmf(np.arange(last+1), mean)
    value = np.zeros(n)
    value[goal] = 1.
    bound = weights[0]*value
    for weight in weights[1:]:
        # Independent carbon intensities in [0,1]. Keep all profitable
        # edges at their peak simultaneously. Rivals at the same C remain.
        gain = np.maximum(incoming*value[dest] - total*value[src], 0.)
        value += np.bincount(src, weights=gain, minlength=n)/clock
        bound += weight*value
    return np.minimum(ceiling, bound + poisson.sf(last, mean)*ceiling)

def _escape_ratio(xy, leaving, arriving, profile):
    """Lower bound on target escape rate divided by one arrival rate.

    xy gives displacements from the incoming carbon to the outgoing carbons.
    A triangle surrounding the origin cancels the unknown focus in the
    weighted geometric mean of Gaussian flux ratios.
    """
    widths = np.array([p.fwhm_A for _, p in profile])
    center = np.array([w for w, _ in profile])/widths**2
    best = np.zeros_like(widths)
    for triple in combinations(np.flatnonzero(leaving > 0), 3):
        ids = list(triple)
        points = xy[ids]
        system = np.vstack([points.T, np.ones(3)])
        if abs(np.linalg.det(system)) < 1.e-9:
            continue
        weights = np.linalg.solve(system, [0., 0., 1.])
        if weights.min() <= 1.e-10:
            continue
        radius2 = weights @ np.sum(points**2, axis=1)
        log_area = weights @ np.log(leaving[ids]/(arriving*weights))
        ratio = np.exp(log_area - 4*np.log(2)*radius2/widths**2)
        best = np.maximum(best, ratio)
    # Each bound increases with width. Moving away from the arrival site
    # shifts relative intensity to wider components, so center is conservative.
    return float(best @ (center / center.sum()))


def preservation_bounds(model, goal, fixed, blocked, peak_fluence_e_A2):
    """Solve the reverse competing-risk graph and optional fluence constraint."""
    lat = model.lattice
    region = {i for i, row in enumerate(lat.neighbors)
              if len(row) == 3 and i not in fixed and i not in blocked}
    edges, costs, rates = [], [], []
    for i in sorted(region - {goal}):
        marks, areas, _ = model._channels(tuple(sorted((i,) + fixed)))
        for move, area in zip(marks, areas):
            if move.origin != i or move.site not in region or area <= 0:
                continue
            rivals = [(m, a) for m, a in zip(marks, areas)
                      if m.site == move.site and m != move]
            risk = np.array([sum(a for _, a in rivals),
                             sum(a for m, a in rivals if m.origin in fixed),
                             sum(a for m, a in rivals if m.kind == "knock-on")])
            # Reverse edges so one search covers every possible start.
            edges.append((move.site, i))
            costs.append(np.log1p(risk/area))
            rates.append((area, area + risk[0]))
    result = {i: dict(success_upper=0., next_site=None, departure_per_success=None,
                      knock_on_per_success=None) for i in sorted(region)}
    result[goal].update(success_upper=1., departure_per_success=0., knock_on_per_success=0.)
    if not edges:
        return result
    shape = (len(lat.ids),)*2
    # Keep explicit zero-cost edges, including moves without shared owners.
    graphs = [coo_matrix((w, tuple(zip(*edges))), shape=shape).tocsr() for w in np.array(costs).T]
    total, successor = dijkstra(graphs[0], indices=goal, return_predecessors=True)
    depart, knock = (dijkstra(g, indices=goal) for g in graphs[1:])
    ceiling = np.exp(-total)
    if peak_fluence_e_A2 is not None:
        ceiling = _finite_fluence_bound(edges, rates, goal, peak_fluence_e_A2, ceiling)
    for i in region - {goal}:
        if np.isfinite(total[i]):
            result[i].update(success_upper=float(ceiling[i]), next_site=int(successor[i]),
                             departure_per_success=float(np.expm1(depart[i])),
                             knock_on_per_success=float(np.expm1(knock[i])))
    return result


def occupancy_bound(model, target, live_s):
    """Bound arrival and escape over one-jump predecessors."""
    lat = model.lattice
    _, area, ids = model._channels(target)
    leaving = np.bincount(ids, weights=area, minlength=len(lat.ids))
    active = np.flatnonzero(leaving > 0)

    def columns(sites):
        pos = lat.positions[:, :2]
        if model.scenario.pbe_projection:
            pos = pos + projected_offsets(lat, sites)
        return pos

    out = columns(target)[active]
    peak, ratio = 0., np.inf
    # Every possible one-jump predecessor lacks exactly one target site.
    for c in target:
        for origin in lat.neighbors[c]:
            if origin in target or len(lat.neighbors[origin]) != 3:
                continue
            before = tuple(sorted((set(target)-{c}) | {int(origin)}))
            marks, areas, _ = model._channels(before)
            incoming = sum(a for mark, a in zip(marks, areas)
                           if mark.kind == "exchange" and mark.site == c and mark.origin == origin)
            if incoming > 0:
                peak = max(peak, incoming)
                xy = out - columns(before)[c]
                ratio = min(ratio, _escape_ratio(xy, leaving[active], incoming, model._profile))
    if not peak:
        return dict(probability=0., asymptote=0., max_inflow_per_s=0.)
    peak *= model.pulse_flux(lat.positions[:1], lat.positions[0, :2])[0]
    limit = 1./(1.+ratio)
    return dict(probability=float(-limit*np.expm1(-peak*live_s/limit)),
                asymptote=limit, max_inflow_per_s=float(peak))


def isolated_law(model, initial_site, focus_A, live_s, start_s, interior):
    """Propagate site and absorbing-state probabilities in clock order."""
    lat = model.lattice
    n = len(interior)
    # Each column is one possible Si site. A jump to a boundary carbon
    # enters the exit sink. The other sink receives all knock-on channels.
    origin, carbon = lat.topology.nonzero()
    inside = interior[origin]
    i, j = origin[inside], carbon[inside]
    rows = np.r_[np.where(interior[j], j, n), np.full(len(i), n+1), i]
    columns = np.tile(i, 3)
    end = np.zeros(n+2)
    end[initial_site] = 1.
    for left, right, mid, _ in model._intervals(start_s, live_s, model._profile[0][1].fwhm_A):
        xy = model.translate(mid)
        if model.scenario.pbe_projection:
            # With one Si each active C receives just the first-shell shift.
            carbon_xy = xy[j]+(xy[j]-xy[i])*(FIRST_SHELL_A/lat.bond)
            flux = model.pulse_flux(carbon_xy, focus_A)
        else:
            flux = model.pulse_flux(xy, focus_A)[j]
        jump, loss = model.sections[:, None]*flux
        generator = coo_matrix((np.r_[jump, loss, -jump-loss], (rows, columns)),
                               shape=(n+2, n+2)).tocsr()
        end = expm_multiply(generator*(right-left), end)
    return dict(sites=end[:n], edge=float(end[n]), knock_on=float(end[n+1]))


def projected_law(model, start, focus_A, live_s, preserve_si, tolerance, max_states):
    """Expand a finite state projection by the largest omitted probability flows."""
    constant = None
    if not model.scenario.pbe_projection:
        constant = model.pulse_flux(model.translate(0.), focus_A)

    def transitions(state):
        flux = constant
        if flux is None:
            flux = model.pulse_flux(model.translate(0., state), focus_A)
        marks, rates = model.rates(state, flux)
        for mark, rate in zip(marks, rates):
            if not rate:
                continue
            if mark.kind != "exchange":
                dest = mark.kind.replace("-", "_")
            elif mark.origin in preserve_si:
                dest = "departed"
            elif len(model.lattice.neighbors[mark.site]) != 3:
                dest = "edge"
            else:
                dest = tuple(sorted((set(state) - {mark.origin}) | {mark.site}))
            yield dest, rate

    # Finite state projection. Track every first crossing of the current
    # boundary in its own absorbing bin. Expand the largest flows and
    # solve again from the original start, allowing returns to the set.
    sinks = ("edge", "knock_on", "damage", "reconstruction", "unresolved", "departed")
    included = {}
    expand = [start]
    while True:
        for state in expand:
            included[state] = list(transitions(state))
        indices = {s: i for i, s in enumerate((*included, *sinks))}
        rows, cols, data = [], [], []
        for i, edges in enumerate(included.values()):
            for dest, rate in edges:
                rows.append(indices.setdefault(dest, len(indices)))
                cols.append(i)
                data.append(rate)
        n = len(indices)
        jump = coo_matrix((data, (rows, cols)), shape=(n, n)).tocsc()
        generator = jump - diags(np.asarray(jump.sum(axis=0)).ravel())
        initial = np.zeros(n)
        initial[0] = 1.
        prob = expm_multiply(generator*live_s, initial)
        frontier = [(float(prob[j]), s) for s, j in indices.items()
                    if j >= len(included) + len(sinks) and prob[j] > 0.]
        omitted = sum(p for p, _ in frontier)
        if omitted <= tolerance or len(included) >= max_states:
            return dict(intact={s: float(prob[indices[s]]) for s in included},
                        omitted=omitted, **{k: float(prob[indices[k]]) for k in sinks})
        expand = []
        remaining = omitted
        for mass, state in sorted(frontier, reverse=True):
            expand.append(state)
            remaining -= mass
            if remaining <= tolerance/2 or len(included)+len(expand) == max_states:
                break
