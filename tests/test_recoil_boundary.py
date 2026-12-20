"""Independent optimization and integration checks of the offline split."""
import itertools

import numpy as np
import pytest
from scipy.optimize import linprog, minimize

from atomfab_gym.environments.lattice import Lattice
from atomfab_gym.physics.geometry import bond_cutoff
from atomfab_gym.physics.probe import ElasticCollisions
from atomfab_gym.simulation.recoil_boundary import (
    bond_switch_margins, boundary_regions, passage_distance, passage_fractions,
    threshold_vertices, zero_failure_limit,
)
from atomfab_gym.simulation.recoil_regions import (
    region_cross_section,
    sample_region_angles,
)


def test_switch_margins_against_every_pair_and_frame():
    lattice = Lattice(4, 3)
    rng = np.random.default_rng(316)
    graph = lattice.adj.astype(bool)
    z = np.where(lattice.ids % 5, 6, 14)
    x = lattice.positions + rng.normal(0, .32, (3, len(z), 3))
    x[1, 0, 0] += lattice.box[0]
    paths, scores = bond_switch_margins(lattice, z, graph, x)
    assert len(paths) == 6*len(z)
    u, v = np.triu_indices(len(z), 1)
    gap = np.linalg.norm(lattice.delta(x[:, u] - x[:, v]), axis=-1) - bond_cutoff(lattice.bond, z)[u, v]
    for (a, i, j, b), score in zip(paths, scores):
        assert i < j and graph[i, j] and graph[a, i] and graph[j, b]
        assert not (graph[a, j] or graph[b, i] or graph[a, b])
        candidate = graph.copy()
        candidate[a, i] = candidate[i, a] = candidate[j, b] = candidate[b, j] = False
        candidate[a, j] = candidate[j, a] = candidate[b, i] = candidate[i, b] = True
        assert score == pytest.approx(np.where(candidate[u, v], -gap, gap).min())


def test_switch_requires_the_same_complete_graph_throughout():
    lattice = Lattice(4, 3)
    z = np.full(len(lattice.ids), 6)
    graph = lattice.adj.astype(bool).copy()
    # Determine which reverse switch restores the ideal graphene contacts.
    for i, j in [(19, 32), (33, 34), (19, 33), (32, 34)]:
        graph[i, j] = graph[j, i] = not graph[i, j]
    x = np.stack([lattice.positions, lattice.positions])
    paths, scores = bond_switch_margins(lattice, z, graph, x)
    np.testing.assert_array_equal(paths[scores > 0], [[34, 32, 33, 19]])
    x[1, 0, 2] += 3.
    assert np.max(bond_switch_margins(lattice, z, graph, x)[1]) < 0
    assert not bond_switch_margins(lattice, z, np.zeros_like(graph), x)[1].size
    graph[0, 0] = True
    with pytest.raises(ValueError):
        bond_switch_margins(lattice, z, graph, x)


def test_passage_cost_against_exhaustive_window_and_sign_patterns():
    # Split each measurement into cells. The distance to a cell is the
    # largest coordinate correction needed to enter its closure.
    cells = np.array(list(itertools.product(range(6), repeat=4)))
    bins, signs = cells // 2, cells % 2
    lo = np.array([-np.inf, 1.42, 5.])[bins]
    hi = np.array([1.42, 5., np.inf])[bins]

    def hits(z, s):
        for start in range(len(z)):
            if z[start]:
                end = next((k for k in range(start+1, len(z)) if z[k] != 1), len(z)-1)
                return bool(s[start:end+1].any())
        return False

    mask = np.array([hits(z, s) for z, s in zip(bins, signs)])
    rng = np.random.default_rng(720)
    heights = rng.uniform(0., 6., (100, 4))
    projections = rng.normal(size=heights.shape)
    passed, distance = passage_distance(heights, projections)
    for h, p, ok, delta in zip(heights, projections, passed, distance):
        assert ok == hits(np.digitize(h, [1.42, 5.]), p >= 0)
        cost = np.maximum(np.maximum(lo-h, h-hi), np.where(signs, -p, p)).max(axis=1)
        assert abs(delta) == pytest.approx(cost[mask != ok].min())
        assert (delta > 0) == ok


def test_passage_thresholds_and_first_return():
    assert passage_distance([1.42], [0.]) == (True, 0.)
    assert passage_distance([0.], [5.]) == (False, -1.42)
    assert passage_distance([2., 5., 2.], [-1., -1., 1.]) == (False, 0.)
    assert passage_distance([2., 1., 2.], [-1., 1., -1.])[0]
    assert not passage_distance([2., 1., 2.], [-1., -1., 1.])[0]
    with pytest.raises(ValueError):
        passage_distance([0.], [np.nan])
    with pytest.raises(ValueError):
        passage_distance([0.], [1.], upper_A=1.)


def test_angular_coverage_with_coordinate_uncertainty_and_missing_sectors():
    # A triangular wave spanning [-1,1] is uniform in projection.
    h = np.full((4, 1), 3.)
    p = np.array([[1.], [0.], [-1.], [0.]])
    for eps in (0., .125, .5, 1.):
        assert passage_fractions(h, p, error_A=eps) == pytest.approx(((1-eps)/2, (1+eps)/2))
    assert passage_fractions(h, p*0) == (1., 1.)
    assert passage_fractions(h, p*0, error_A=.1) == (0., 1.)
    assert passage_fractions(np.full_like(h, 1.42), p*0) == (1., 1.)
    # Endpoints alone are insufficient. Both h and p cross within arcs.
    triangle = np.array([[1.], [-1.], [1.], [-1.]])
    crossing = 2. + triangle
    assert passage_fractions(crossing, -triangle, lower_A=1.5) == pytest.approx((.25, .25))
    assert passage_fractions(crossing, -triangle, lower_A=1.5, error_A=.1) == pytest.approx((.15, .35))
    p[0] = np.nan
    assert passage_fractions(h, p) == (0., .5)
    assert passage_fractions(h, np.full_like(h, np.nan)) == (0., 1.)
    with pytest.raises(ValueError):
        passage_fractions(h, p, error_A=-.1)


def test_angular_coverage_matches_dense_direct_window_search():
    rng = np.random.default_rng(4912)
    h = rng.uniform(.1, 5.5, (7, 9))
    p = rng.normal(size=h.shape)
    x = (np.arange(40001)+.5)*len(h)/40001
    j, t = x.astype(int), (x % 1)[:, None]
    height, progress = [(1-t)*v[j]+t*v[(j+1) % len(v)] for v in (h, p)]
    direct = passage_distance(height, progress)[0].mean()
    assert passage_fractions(h, p) == pytest.approx((direct, direct), abs=.0005)


def test_zero_failure_limit_and_unsampled_mass():
    assert zero_failure_limit([3., 5.], [0, 0]) == 8.
    assert zero_failure_limit([0.], [10]) == 0.
    # Proportional allocation reduces to a single binomial calculation.
    expected = 8.*(1. - .05**(1/40))
    assert zero_failure_limit([3., 5., 9.], [15, 25, 0]) == pytest.approx(9.+expected)
    assert zero_failure_limit([8.], [40]) == pytest.approx(expected)
    # Only the largest region is active under this design.
    assert zero_failure_limit([100., 1.], [10, 10]) == pytest.approx(100.*(1.-.05**.1))
    assert zero_failure_limit([1.], [10**15]) == pytest.approx(-np.log(.05)*1.e-15, abs=1.e-28)


def test_zero_failure_limit_against_direct_optimization():
    w, n = np.array([.4, 1., 2., 3.]), np.array([1, 2, 2, 4])
    for alpha in (.01, .1, .7):
        result = minimize(
            lambda p: -(w @ p), np.zeros(4), bounds=[(0., .999999)]*4,
            constraints={"type": "ineq", "fun": lambda p: n @ np.log1p(-p) - np.log(alpha)},
            method="SLSQP", options={"ftol": 1.e-12})
        assert result.success
        assert zero_failure_limit(w, n, alpha=alpha) == pytest.approx(-result.fun, abs=1.e-8)


def test_zero_failure_limit_rejects_invalid_audits():
    for w, n in (([], []), ([-1.], [2]), ([2.], [-1]), ([1.], [1.2]),
                 ([1., 2.], [1]), ([np.nan], [1]), ([3.], [True])):
        with pytest.raises(ValueError):
            zero_failure_limit(w, n)
    with pytest.raises(ValueError):
        zero_failure_limit([1.], [1], alpha=1.)


def test_vertices_against_independent_extrema():
    rng = np.random.default_rng(503)
    x = rng.normal(size=(23, 3)) * [1., .01, 2.] + [0., 2., -10.]
    y = (x @ [1., 100., .5]) > 195.
    w, cut = threshold_vertices(x, y)
    np.testing.assert_allclose(w.sum(axis=1), 1.)
    assert np.all(w >= 0)
    # Independent linear programs with the original units and full variables.
    inequalities = np.where(y[:, None], -1., 1.) * np.c_[x, -np.ones(len(y))]
    for query in x[:5] + [.2, .01, -.1]:
        for direction in (-1, 1):
            cost = direction * np.r_[query, -1.]
            res = linprog(cost, inequalities, np.zeros(len(x)), [[1., 1., 1., 0.]], [1.],
                          bounds=[(0., None)] * 3 + [(None, None)])
            assert res.success
            assert np.min(direction * (w @ query - cut)) == pytest.approx(res.fun, abs=1e-10)


def test_active_update_preserves_disagreement_and_rejects_contradiction():
    w, b = threshold_vertices([[.1], [.2]], [False, True])
    np.testing.assert_array_equal(w, [[1.], [1.]])
    np.testing.assert_array_equal(b, [.1, .2])
    _, smaller = threshold_vertices([[.1], [.2], [.15]], [False, True, True])
    np.testing.assert_array_equal(smaller, [.1, .15])
    with pytest.raises(ValueError, match="separator"):
        threshold_vertices([[.1], [.2], [.15], [.17]], [False, True, True, False])
    with pytest.raises(ValueError, match="separator"):
        threshold_vertices([[1, 2], [1, 2]], [True, False])


@pytest.mark.parametrize("x,y", [
    ([[1.], [2.]], [0, 1]), ([[1., 2.]], [True]), ([[0.], [np.nan]], [False, True]),
    ([1., 2.], [False, True]), ([[], []], [False, True]), ([[1.], [2.]], [True]),
])
def test_invalid_records(x, y):
    with pytest.raises(ValueError):
        threshold_vertices(x, y)


def test_partition_integrates_and_samples_a_narrow_belt():
    law = ElasticCollisions(80., [0, 0, 1], np.array([12.011]), np.array([6]), np.zeros((1, 3)))
    rng = np.random.default_rng(98)
    vmax = law.impulse(0, 1., 0.)[2]
    n = np.array([[0., 0., 1.]] * 3)
    b = vmax * np.array([.9001, .90, .90005])
    mass = dict.fromkeys([-1, 0, 1], 0.)
    for sign, normals, cuts in boundary_regions(n, b):
        area = region_cross_section(law, 0, normals, cuts, .37)
        if area <= 0.:
            continue
        mass[sign] += area
        x, phi = sample_region_angles(law, 0, normals, cuts, .37, rng)
        delta = law.impulse(0, x, phi)
        assert np.all(normals @ delta >= cuts)
        passed = n @ delta > b
        assert sign == int(passed.all()) - int((~passed).all())
    full, outer, inner = [law.cross_section(t)[0] for t in [.37, .90, .9001]]
    np.testing.assert_allclose([mass[-1], mass[0], mass[1]], [full-outer, outer-inner, inner],
                               rtol=1.e-9, atol=1.e-24)


def test_invariance_to_plane_order_and_constant_tests():
    rng = np.random.default_rng(123)
    v = rng.normal(size=(300, 3))
    for static in ([], [0.], [-1.], [1.], [1., -1.]):
        for count in (0, 1, 6):
            if count == 0 and not static:
                continue
            n = np.vstack((np.zeros((len(static), 3)), rng.normal(size=(count, 3))))
            b = np.r_[static, rng.normal(size=count)]
            ref = v @ n.T - b
            expected = np.all(ref > 0, axis=1).astype(int) - np.all(ref < 0, axis=1)
            order = rng.permutation(len(b))
            hits = np.zeros(len(v))
            for sign, normals, cuts in boundary_regions(n[order], b[order]):
                assert np.all(np.linalg.norm(normals, axis=1) > 0.)
                mask = np.all(v @ normals.T > cuts, axis=1)
                assert np.all(expected[mask] == sign)
                hits[mask] += 1
            assert np.all(hits == 1)
    with pytest.raises(ValueError):
        list(boundary_regions([], []))
