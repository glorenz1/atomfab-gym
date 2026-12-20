"""Reference policies for the public site-graph observation and legal-action mask."""
from collections import defaultdict
from functools import lru_cache
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from atomfab_gym.environments.actions import decode_action, silicon_sites
from atomfab_gym.environments.lattice import assignment_cost


@lru_cache(maxsize=4)
def _public_distances(neighbor_bytes, protected_bytes, targets, entry_bytes):
    """Static policy inputs only. Cache at most four N by K distance tables."""
    neighbors = np.frombuffer(neighbor_bytes, np.int32).reshape(-1, 3)
    protected = np.frombuffer(protected_bytes, bool)
    origins, directions = np.where(neighbors >= 0)
    destinations = neighbors[origins, directions]
    allowed = ~(protected[origins] | protected[destinations])
    origins, destinations = origins[allowed], destinations[allowed]
    weights = np.ones(len(origins)) if entry_bytes is None else np.frombuffer(entry_bytes, np.float64)[destinations]
    graph = csr_matrix((weights, (origins, destinations)), shape=(len(neighbors), len(neighbors)))
    if entry_bytes is None:
        return shortest_path(graph, directed=False, unweighted=True, indices=list(targets)).T
    # Preserve the forward accumulation order of the historical weighted planner
    # (including its deterministic tie breaks). Bound scratch space per batch.
    costs = np.empty((len(neighbors), len(targets)))
    for start in range(0, len(neighbors), 32):
        rows = np.arange(start, min(start + 32, len(neighbors)))
        costs[rows] = shortest_path(graph, directed=True, indices=rows)[:, targets]
    return costs


def exposure_cost(dose, damage, unintended):
    """Public planner tradeoff in synthetic exposure units."""
    return dose + .7 + 22 * damage + 2 * unintended


def _dose_score(gain, alternatives, dose, intended, slip, damage):
    expected = intended * gain + slip * (np.mean(alternatives) if alternatives else 0.)
    return expected / exposure_cost(dose, damage, slip)


def public_action(obs, rng, controller):
    """Benchmark baselines consume the same compact observation, public task law and mask."""
    legal = np.flatnonzero(obs["action_mask"])
    if not len(legal):
        raise ValueError("No applicable beam actions")
    if controller == "random":
        return int(rng.choice(legal))
    if controller not in ("greedy", "dose_aware", "planner"):
        raise ValueError("Unknown controller")
    sites = np.asarray(silicon_sites(obs), dtype=int)
    targets = np.flatnonzero(obs["target_si"][0])
    neighbors = obs["neighbors"]
    entry_bytes = None
    if controller == "planner":
        rates = obs["site_rates"]
        costs = exposure_cost(np.arange(1, 4), rates[:, :, 2], rates[:, :, 1])
        entry_cost = np.min(costs / np.maximum(rates[:, :, 0], 1e-6), axis=1)
        entry_bytes = entry_cost.astype(np.float64).tobytes()
    hops = _public_distances(neighbors.astype(np.int32, copy=False).tobytes(),
                             obs["protected"].astype(bool).tobytes(), tuple(targets), entry_bytes)

    distance_now = assignment_cost(hops, sites)
    gain = {}
    commands = {}
    for action in legal:
        si, direction, dose = decode_action(action)
        dest = neighbors[sites[si], direction]
        commands[action] = (si, dest, dose)
        if (si, dest) not in gain:
            moved = sites.copy()
            moved[si] = dest
            gain[si, dest] = distance_now - assignment_cost(hops, moved)

    neighbors_by_slot = defaultdict(list)
    for (si, dest), value in gain.items():
        neighbors_by_slot[si].append((dest, value))

    def score(action):
        si, dest, dose = commands[action]
        progress = gain[si, dest]
        if controller == "greedy":
            return progress, -dose, -action
        other = [v for d, v in neighbors_by_slot[si] if d != dest]
        level = dose - 1
        intended, slip, damage, _ = obs["site_rates"][dest, level]
        return _dose_score(progress, other, dose, intended, slip, damage), progress, -action

    return int(max(legal, key=score))
