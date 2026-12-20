from itertools import combinations

import numpy as np
import pytest

from atomfab_gym.environments.lattice import Lattice
from atomfab_gym.physics.geometry import bond_cutoff
from atomfab_gym.simulation.recoil_contacts import (
    _obstruction, arm_preferences, contact_blocks, exchange_contacts, exchange_openings,
    honeycomb_obstruction, radial_force_gap,
)


def sheet():
    lattice = Lattice(bond=1.42)
    z = np.full(len(lattice.ids), 6)
    z[lattice.neighbors[0, :2]] = 14
    return lattice, z, lattice.positions.copy()


def test_obstruction_is_label_free_and_requires_a_common_witness():
    lattice, z, x = sheet()
    test = lambda a: honeycomb_obstruction(lattice, z, a)
    assert test([x, x[::-1]]) == (0, 0)
    a, b = x.copy(), x.copy()
    a[10, 2] += 4
    b[36, 2] += 4
    common, each = test([a, b])
    assert common == 0 and each > 1
    assert test([a, x, b]) == (0, 0)
    common, each = test([a, a])
    assert common == each
    rng = np.random.default_rng(46)
    order = rng.permutation(len(x))
    shifted = a[order] + lattice.box * [1, -1, 0]
    shifted[20, 0] += lattice.box[0]
    result = honeycomb_obstruction(lattice, z[order], [shifted])
    np.testing.assert_allclose(result, [common, each])
    noise = rng.uniform(-.01, .01, a.shape)
    assert test([a, a + noise])[0] >= common - 2 * np.sqrt(3) * .01


@pytest.mark.parametrize("n", [4, 5, 6, 7])
def test_obstruction_cycle_bottleneck_even_with_no_forced_coordination_error(n):
    # Zero slack everywhere else permits other bonds without forcing any.
    a = np.zeros((n + 6, n + 6))
    np.fill_diagonal(a, -np.inf)
    i = np.arange(n)
    a[i, (i+1) % n] = a[(i+1) % n, i] = np.linspace(.05, .2, n)
    assert _obstruction(a, a) == (0 if n == 6 else .05)
    a[0, 1] = a[1, 0] = 0
    assert _obstruction(a, a) == 0
    a[0, -4:] = a[-4:, 0] = .12
    assert _obstruction(a, a) == .12


def test_obstruction_rejects_incomplete_observations_and_aliased_rings():
    lattice, z, x = sheet()
    for bad in [[], [x[1:]], [x * np.nan]]:
        with pytest.raises(ValueError, match="frames"):
            honeycomb_obstruction(lattice, z, bad)
    with pytest.raises(ValueError, match="atomic number"):
        honeycomb_obstruction(lattice, z[:-1], [x])
    for small in (Lattice(2, 3), Lattice(pbc=(False, True, False))):
        with pytest.raises(ValueError, match="three-regular"):
            honeycomb_obstruction(small, np.full(len(small.ids), 6), [small.positions])


def test_contact_blocks_track_simultaneous_changes_and_periodic_images():
    lattice, z, x = sheet()
    frames = np.repeat(x[None], 9, axis=0)
    frames[2:5, -1, 2] += 6
    frames[4:, 2, 0] += lattice.box[0]
    frames[8, 1, 2] += 8
    np.testing.assert_array_equal(contact_blocks(lattice, z, frames), [2, 3, 3])
    np.testing.assert_array_equal(contact_blocks(lattice, z, frames, stride=3), [2, 1, 2, 1, 2])
    np.testing.assert_array_equal(contact_blocks(lattice, z, frames[:2]), [1])
    for stride in (0, False, 1.5):
        with pytest.raises(ValueError, match="stride"):
            contact_blocks(lattice, z, frames, stride=stride)
    with pytest.raises(ValueError, match="frames"):
        contact_blocks(lattice, z, [x])


def test_force_gap_distinguishes_disconnection_from_loss_of_rank():
    lattice, _, _ = sheet()
    x = np.zeros((4, 5, 3))
    x[:, 1:] = [[1., 0, 0], [-1., 0, 0], [0, 1., 0], [0, 0, 1.]]
    x[0, 1:] *= 2
    x[1, 3:] *= 2
    x[2, 4] *= 2
    x[1:, 1, 0] += lattice.box[0]
    f = np.tile([1., 2., 3.], (4, 1))
    rank, missing = radial_force_gap(lattice, x, 0, [2.]*5, f)
    np.testing.assert_array_equal(rank, [0, 1, 2, 3])
    np.testing.assert_allclose(missing, [[1, 2, 3], [0, 2, 3], [0, 0, 3], [0, 0, 0]],
                               atol=1.e-13)
    with pytest.raises(ValueError, match="radius"):
        radial_force_gap(lattice, x, 0, [np.nan]*5, f)
    with pytest.raises(ValueError, match="force vector"):
        radial_force_gap(lattice, x, 0, [2.]*5, f[0])
    x[1, 2] = x[1, 0]
    with pytest.raises(ValueError, match="coincident"):
        radial_force_gap(lattice, x, 0, [2.]*5, f)


def test_competing_partners_and_periodic_atom_reordering():
    lattice, z, x = sheet()
    j, k = np.flatnonzero(z == 14)
    start = exchange_contacts(lattice, z, lattice.adj, 0, [x])
    assert all(m.partial < 0 for m in start)
    x[[0, k]] = x[[k, 0]]
    a, b = exchange_contacts(lattice, z, lattice.adj, 0, [x])
    assert (a.silicon, b.silicon) == (j, k)
    assert a.simultaneous < 0 < b.simultaneous
    x[0, :2] += [2, -3] * lattice.box[:2]
    order = np.roll(lattice.ids, 5)
    graph = lattice.adj[np.ix_(order, order)]
    moved = exchange_contacts(lattice, z[order], graph, 5, [x[order] + 7])
    assert order[moved[1].silicon] == k
    np.testing.assert_allclose(moved[1][1:], b[1:])


def test_partial_return_and_separate_visits_are_not_simultaneous():
    lattice, z, x = sheet()
    j = np.flatnonzero(z == 14)[0]
    x[[0, j]] = x[[j, 0]]
    first, second = x.copy(), x.copy()
    first[0, 2] += 5
    second[j, 2] -= 5
    m = exchange_contacts(lattice, z, lattice.adj, 0, [first, second])[0]
    assert m.simultaneous < 0 < min(m.silicon_pair, m.carbon_pair)
    left, other = exchange_contacts(lattice, z, lattice.adj, 0, [first])
    right = exchange_contacts(lattice, z, lattice.adj, 0, [second])[0]
    assert max(left.partial, right.partial) < 0 < m.partial
    assert left.merge(right) == right.merge(left) == m
    with pytest.raises(ValueError, match="partners"):
        left.merge(other)
    arm = next(a for a in lattice.neighbors[j] if a != 0)
    x[arm, 2] += 5
    m = exchange_contacts(lattice, z, lattice.adj, 0, [x])[0]
    assert m.carbon_pair < 0 < m.partial


def test_margins_match_direct_contacts_and_bound_coordinate_errors():
    lattice, z, x = sheet()
    rng = np.random.default_rng(6)
    path = x + rng.normal(size=(24, *x.shape)) * .45
    measured = exchange_contacts(lattice, z, lattice.adj, 0, path)
    cut = bond_cutoff(lattice.bond, z)
    for m in measured:
        j = m.silicon
        gaps = []
        for frame in path:
            gaps.append([cut[a, b] - np.linalg.norm(lattice.delta(frame[a] - frame[b]))
                         for a, other in [(j, 0), (0, j)]
                         for b in lattice.neighbors[other] if b != a])
        assert m.simultaneous == pytest.approx(np.min(gaps, axis=1).max())
        assert m.simultaneous <= m.partial
    noise = rng.normal(size=path.shape)
    noise *= .05 / np.linalg.norm(noise, axis=2, keepdims=True)
    shifted = exchange_contacts(lattice, z, lattice.adj, 0, path + noise)
    assert np.max(np.abs(np.subtract(measured, shifted))) <= .1


def test_invalid_inputs_and_no_candidate():
    lattice, z, x = sheet()
    assert not exchange_contacts(lattice, z * 0 + 6, lattice.adj, 0, [x])
    graph = lattice.adj.copy()
    graph[0, 1] = not graph[0, 1]
    with pytest.raises(ValueError, match="symmetric"):
        exchange_contacts(lattice, z, graph, 0, [x])
    for frames in ([], x, [x * np.nan]):
        with pytest.raises(ValueError, match="finite"):
            exchange_contacts(lattice, z, lattice.adj, 0, frames)
    for atom in (-1, False, np.flatnonzero(z == 14)[0]):
        with pytest.raises(ValueError, match="carbon"):
            exchange_contacts(lattice, z, lattice.adj, atom, [x])


def test_opening_requires_swapped_neighbors_at_the_crossing():
    lattice = Lattice(4, 4, bond=1.42)
    i = 0
    j, a, b = lattice.neighbors[i]
    c, d = sorted(set(lattice.neighbors[j]) - {i})
    z = np.full(len(lattice.ids), 6)
    z[j] = 14
    x = np.repeat(lattice.positions[None], 4, axis=0)
    x[:, j] = 0
    x[:, [a, b]] = [[-1, 1, 0], [-1, -1, 0]]
    x[:, i] = np.array([2., 2.6, 2.2, 2.5])[:, None] * [1, 0, 0]
    x[:, [c, d]] = x[:, i, None] + [[1, 1, 0], [1, -1, 0]]
    # A retained old contact disqualifies the first outward crossing.
    x[1, a] = [1.3, 0, 0]
    v = np.zeros_like(x)
    v[3, i] = [.02, .03, .04]

    def openings():
        return exchange_openings(lattice, z, lattice.adj, i, x, v, distance_A=2.5)

    record, = openings()
    assert record[:3] == (j, 3, 2.5)
    np.testing.assert_allclose(record[3:], [.02, .05, .04])
    x[:, d] += lattice.box * [2, -1, 0]
    v += [.2, -.3, .7]
    np.testing.assert_allclose(openings()[0], record)
    x[3, c] = x[3, i] + [-1, 1, 0]
    assert not openings()  # old Si contact again
    x[3, c] = x[3, i] + [0, 1, 0]
    x[3, d] = x[3, i] + [0, -1, 0]
    assert openings()[0].normal_component_A_fs is None
    x[3, d, 2] += 4
    assert not openings()


def test_opening_needs_matched_velocities_and_a_distance():
    lattice, z, x = sheet()
    args = (lattice, z, lattice.adj, 0, [x])
    for distance in [0, -1, np.inf, np.nan, [1]]:
        with pytest.raises(ValueError, match="distance"):
            exchange_openings(*args, [x], distance_A=distance)
    for v in [x, [x, x], [x * np.nan]]:
        with pytest.raises(ValueError, match="velocities"):
            exchange_openings(*args, v, distance_A=2.5)
    assert not exchange_openings(*args, [x], distance_A=2.5)


def test_arm_assignment_matches_all_six_costs_and_arrival():
    lattice, z, x = sheet()
    rng = np.random.default_rng(5591)
    frames = x + rng.normal(0, .85, size=(24, *x.shape))
    frames[:, 0, :2] += lattice.box[:2] * [3, -1]
    results = arm_preferences(lattice, z, lattice.adj, 0, frames)
    assert len(results) == 2
    for result in results:
        j = result.silicon
        a = set(lattice.neighbors[0]) - {j}
        b = set(lattice.neighbors[j]) - {0}
        arrivals = []
        for t, row in enumerate(frames):
            costs = []
            for carbon_set in combinations(sorted(a | b), 2):
                cost = sum(np.sum(lattice.delta(row[k] - row[0 if k in carbon_set else j])**2)
                           for k in a | b)
                costs.append((cost, carbon_set))
            best, second = sorted(costs)[:2]
            np.testing.assert_array_equal(result.carbon_neighbors[t], best[1])
            assert result.gap_A2[t] == pytest.approx(second[0] - best[0])
            if any(np.linalg.norm(lattice.delta(row[0] - row[k])) < bond_cutoff(lattice.bond, z)[0, k]
                   for k in b):
                arrivals.append(t)
        assert result.first_contact == (arrivals[0] if arrivals else None)


def test_arm_preference_ties_and_separation_from_contacts():
    lattice, z, x = sheet()
    j = np.flatnonzero(z == 14)[0]
    old = sorted(set(lattice.neighbors[0]) - {j})
    new = sorted(set(lattice.neighbors[j]) - {0})
    swapped = x.copy()
    swapped[[0, j]] = x[[j, 0]]
    high = swapped.copy()
    high[0, 2] += 6.
    tie = x.copy()
    tie[0] = x[j]
    frames = [x, high, tie, swapped]
    first = arm_preferences(lattice, z, lattice.adj, 0, frames[:2])[0]
    assert first.first_contact is None
    np.testing.assert_array_equal(first.carbon_neighbors, [old, new])
    result = arm_preferences(lattice, z, lattice.adj, 0, frames)[0]
    assert result.first_contact == 2
    assert result.gap_A2[2] == 0
    np.testing.assert_array_equal(result.carbon_neighbors[2:], [[-1, -1], new])
    assert not arm_preferences(lattice, z * 0 + 6, lattice.adj, 0, frames)
