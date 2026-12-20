from itertools import product

import numpy as np
import pytest
from scipy.stats import binom

from atomfab_gym.simulation.decision_bounds import (
    channel_floors, first_event_regret, progress_ratio_limit, progress_under_damage_cap,
    shared_rate_bounds, witness_floor,
)
from atomfab_gym.simulation.first_events import competing


def scores(w, p):
    law = competing(w @ p[:, :3], 1.)
    return law[:, 1] - law[:, 2]


def test_shared_rates_exact_boundaries_and_missing_support():
    a = [[1, 0, 0], [0, -1, 0], [0, 0, 1], [0, 0, 0]]
    r = shared_rate_bounds(a, [5, 0, 0], [5, 5, 0], forecast=[0., 1., 0.])
    # An adversarial forecast leaves at least half the Jeffreys likelihood.
    x = np.exp(-r["budget"] / 5)
    np.testing.assert_allclose(r["lower"], [x, x - 1, 0., 0.], atol=1e-13)
    np.testing.assert_allclose(r["upper"], [1., 0., 1., 0.], atol=1e-13)
    assert r["budget"] == pytest.approx(
        shared_rate_bounds(a, [5, 0, 0], [5, 5, 0])["budget"] + np.log(2.))
    for k, n, f in (([3], [2], None), ([1.], [2], None), ([1], [2], [np.nan]),
                    ([1], [2], [-1]), ([0], [0], [1., 0.])):
        with pytest.raises(ValueError):
            shared_rate_bounds([[1]], k, n, forecast=f)


def test_shared_signed_projections_match_independent_profile():
    from scipy.optimize import brentq
    from scipy.special import rel_entr

    query = np.array([[1, -1], [-1, 1], [1, 1], [7, -7], [1, 0], [0, 1]])
    r = shared_rate_bounds(query, [11, 1], [12, 12], forecast=[.8, .2])
    # The two reflected counts coincide. The extremal rates for the
    # difference must be complementary by symmetry and convexity.
    def dev(p):
        return 2 * (rel_entr(11., 12*p) + rel_entr(1., 12*(1-p))) - r["budget"]
    lo, hi = brentq(dev, 1.e-12, 11/12), brentq(dev, 11/12, 1-1.e-12)
    assert r["lower"][0] == pytest.approx(2*lo-1)
    assert r["upper"][0] == pytest.approx(2*hi-1)
    assert r["lower"][0] > r["lower"][4] - r["upper"][5]
    assert r["lower"][3] == pytest.approx(7*r["lower"][0])
    assert r["upper"][1] == pytest.approx(-r["lower"][0])


def test_shared_rates_cover_joint_likelihood_region_with_arbitrary_queries():
    from scipy.special import rel_entr

    rng = np.random.default_rng(82)
    n = np.array([5, 8, 3, 0])
    k = np.array([5, 3, 0, 0])
    a = rng.normal(size=(40, 4))
    r = shared_rate_bounds(a, k, n)
    p = rng.random((2500, 4))
    dev = (rel_entr(k, n*p) + rel_entr(n-k, n*(1-p))).sum(1)
    y = p[dev <= r["budget"]] @ a.T
    assert len(y) > 20
    assert np.all((y >= r["lower"] - 1.e-12) & (y <= r["upper"] + 1.e-12))


def test_progress_ratio_limit_unobserved_and_all_damage():
    assert np.isinf(progress_ratio_limit(0, 4, 5, .8))
    assert np.isinf(progress_ratio_limit(2, 1, 5, 0.))
    for args in [(3, 3, 5, .8), (-1, 0, 5, .8), (1., 0, 2, .1),
                 (0, 0, 0, .4), (1, 0, 2, 1.1)]:
        with pytest.raises(ValueError):
            progress_ratio_limit(*args)
    # If all draws show damage and m < 1, only all damage ties the statistic.
    assert progress_ratio_limit(6, 0, 6, .7) == pytest.approx(1 / (.7 * .05**(1/6)) - 1)


def test_progress_ratio_limit_full_pool_coverage_and_partial_inspection():
    from scipy.stats import multinomial

    n = 5
    counts = [(d, r, n-d-r) for d in range(n+1) for r in range(n+1-d)]
    for m in (.37, .8, 1.):
        upper = {(d, r): progress_ratio_limit(d, r, n, m) for d, r, _ in counts}
        for d, r, _ in counts:
            if d:
                assert upper[d, r] <= upper[d-1, r] + 1.e-10
            if r:
                assert upper[d, r] <= upper[d, r-1] + 1.e-10
        # Enumerate every outcome, including hidden progress outside the stratum.
        for i in range(1, 21):
            for j in range(21-i):
                p, q = i/20, j/20
                truth = (1 - m * (p+q)) / (m*p)
                mass = multinomial.pmf(counts, n, [p, q, (20-i-j)/20])
                fail = [upper[d, r] < truth-1.e-10 for d, r, _ in counts]
                assert mass[fail].sum() <= .05 + 1.e-12


def test_witness_floor_survives_selective_verification_and_stopping():
    # Even an oracle selecting all true successes first cannot cross a false
    # threshold unless the complete fixed sample would also cross it.
    n = 12
    k = np.arange(n + 1)
    lower = witness_floor(k, n)
    assert lower[0] == 0 and np.all(np.diff(lower) > 0)
    assert lower[1] == pytest.approx(1 - .95**(1/n))
    for p in np.linspace(0, 1, 101):
        assert binom.pmf(k, n, p)[lower > p].sum() <= .05 + 1e-14
    for counts, size in ((-1, 2), (0, 0), (2, 1), (1., 12)):
        with pytest.raises(ValueError):
            witness_floor(counts, size)


def test_complete_decisions_match_clock_including_returns_and_blank():
    p = np.array([[.25, .125, .125, .5], [0., 0., 0., 1.], [0., .5, .5, 0.]])
    w = np.array([[4., 2., .01], [.2, 7., 1.], [0., 0., 0.]])
    v = scores(w, p)
    result = first_event_regret(w, p)
    for key in ("upper", "witness", "independent"):
        np.testing.assert_allclose(result[key], v - v[:, None], atol=1e-14)
    assert result["choice"] == v.argmax()


def test_common_uncertainty_cancels_even_if_no_reaction_is_known():
    result = first_event_regret([[1, .002], [1, .002], [1, .003]], np.zeros((2, 4)))
    assert result["independent"][0, 1] > 1.
    assert result["upper"][0, 1] == 0.
    assert result["upper"][0, 2] < .002
    assert result["linear"][0, 2] == pytest.approx(.001)


def test_shared_gap_covers_extremes_mixtures_and_rare_events():
    rng = np.random.default_rng(42)
    for scale in [1.e-8, .1, 1., 20., 1.e4]:
        for _ in range(5):
            w = rng.random((5, 3)) * scale
            w[0] = 0.
            p = rng.dirichlet(np.ones(4), 3) * rng.random((3, 1))
            r = first_event_regret(w, p)
            assert np.all(r["upper"] <= r["independent"] + 1.e-12)
            assert np.all(r["witness"] <= r["upper"] + 1.e-12)
            vertices = [np.eye(4)[list(j)] for j in product(range(4), repeat=3)]
            for allocation in vertices + list(rng.dirichlet(np.ones(4), (12, 3))):
                z = p + (1-p.sum(1, keepdims=True))*allocation
                v = scores(w, z)
                assert np.all(v - v[:, None] <= r["upper"] + 1.e-12)
                assert np.all(v >= r["limits"][:, 0] - 1.e-12)
                assert np.all(v <= r["limits"][:, 1] + 1.e-12)
            for a, b in product(range(len(w)), repeat=2):
                # Recover live fractions directly from the full terminal mass.
                x = w @ (1. - p[:, 3])
                f = np.divide(-np.expm1(-x), x, out=np.ones_like(x), where=x > 0)
                sign = (f[b]*w[b] < f[a]*w[a]).astype(int)
                z = p + (1-p.sum(1, keepdims=True))*np.eye(4)[sign]
                v = scores(w, z)
                assert r["witness"][a, b] == pytest.approx(v[b]-v[a], abs=1.e-12)


def test_channel_limits_leave_missing_evidence_unknown():
    k = np.array([[0, 0, 0, 0], [3, 0, 1, 0]])
    p = channel_floors(k, [0, 10])
    np.testing.assert_array_equal(p[0], 0)
    assert p[1, 0] > p[1, 2] > 0
    assert p[1].sum() < .4
    for n in range(1, 10):
        q = channel_floors([[n, 0, 0, 0]], [n])[0, 0]
        assert binom.pmf(n, n, q) == pytest.approx(.05 / (4*n*(n+1)))


def test_impossible_laws_rejected():
    with pytest.raises(ValueError):
        channel_floors([[1, 2, 0, 0]], [2])
    with pytest.raises(ValueError):
        channel_floors([[0, .3, 0, 0]], [1])
    with pytest.raises(ValueError):
        first_event_regret([[1.]], [[.5, .5, .5, .5]])
    with pytest.raises(ValueError):
        first_event_regret([[np.nan]], [[0]*4])


def test_opportunity_certificate_handles_unknown_clocks_and_nonoptimal_choices():
    from atomfab_gym.simulation.decision_bounds import opportunity_regret

    d = np.array([[1, 2], [0, 2], [2, 2]])
    p = np.tile([[.8, .2], [.2, .8]], (3, 1, 1))
    r = opportunity_regret(d, p, 2, 8, activity=np.ones((3, 2)) * 15)
    np.testing.assert_array_equal(r["choice"][:2], 1)
    np.testing.assert_allclose(r["bound"], 0., atol=1.e-14)
    z = opportunity_regret(d, p, 2, 8, choice=[0, 0, 0])
    np.testing.assert_allclose(z["gap"], [.6, .6, 0.])
    rng = np.random.default_rng(901)
    for scale in np.geomspace(.01, 10., 7):
        activity = rng.uniform(.99, 1.01, (3, 2))
        bounds = opportunity_regret(d, p, 2, 8, activity=activity, choice=[0, 0, 0])
        v = u = np.array([0., 0., 1.])
        m = np.exp(-activity * scale)

        def bellman(x):
            return m*x[:, None] + .9*(1-m)*np.einsum("saj,sj->sa", p, x[d])

        for _ in range(8):
            v, u = bellman(v).max(1), bellman(u)[:, 0]
            v[-1] = u[-1] = 1
            assert np.all(v-u <= bounds["bound"]+1.e-12)


def test_opportunity_horizon_conflict_is_detected():
    from atomfab_gym.simulation.decision_bounds import opportunity_regret

    d = [[1, 2, 3], [3, 3, 3], [2, 2, 2], [3, 3, 3]]
    p = [[[1., 0, 0], [0, .4, .6]]] + [[[1., 0, 0]]*2]*3
    r = opportunity_regret(d, p, 3, 2)
    assert r["gap"][0] == pytest.approx(.4)
    with pytest.raises(ValueError):
        opportunity_regret(d, p, 3, 2, activity=np.zeros((4, 2)))
    with pytest.raises(ValueError):
        opportunity_regret(d, np.array(p)*.9, 3, 2)


def test_variation_covers_any_shared_mark_law_and_can_be_tight():
    from atomfab_gym.simulation.decision_bounds import first_event_variation

    rng = np.random.default_rng(284)
    for scale in [0., .01, 1., 100.]:
        w = scale*rng.random((8, 5))
        f = rng.dirichlet(np.ones(7), 5)
        # The last mark is renewal. Keep the no-hit component too.
        law = competing(w @ f[:, :-1], 1.)
        tv = .5*np.abs(law[:, None] - law[None]).sum(2)
        bound = first_event_variation(w)
        assert np.all(tv <= bound + 1.e-14)
        np.testing.assert_array_equal(np.diag(bound), 0.)
        # Disjoint exposures with distinct products and no renewal.
        w = np.diag([scale, .7*scale])
        law = competing(w, 1.)
        np.testing.assert_allclose(first_event_variation(w)[0, 1], .5*abs(law[0]-law[1]).sum())
    with pytest.raises(ValueError):
        first_event_variation([[1., -1.]])


def test_capped_progress_shared_adversary_and_partial_verification():
    w = np.array([[1., .5], [.05, .6], [.03, .02]])
    p = np.array([[.03, .2, .08, .2], [.2, .01, .2, .1]])
    r = progress_under_damage_cap(w, p, .08)
    f = r["fraction"]
    assert 0 < f[0] < f[1] < f[2] == 1
    assert np.all(r["damage"] <= .08 + 1.e-15)
    assert r["choice"] == 1
    assert r["progress"][1] == pytest.approx(r["schedule_ceiling"])
    for labels in product(range(4), repeat=2):
        law = p + (1 - p.sum(1))[:, None] * np.eye(4)[list(labels)]
        pulse = competing(w @ law[:, :3], f)
        assert np.all(pulse[:, 1] >= r["progress"] - 1.e-15)
        assert np.all(pulse[:, 2] <= r["damage"] + 1.e-15)
        if labels == (1, 1):
            np.testing.assert_allclose(pulse[:, 1], r["progress"])
            np.testing.assert_allclose(pulse[:, 2], r["damage"])
    # Evidence distinguishing damage from ambiguity cannot affect this objective.
    p[:, 1] = 0
    less = progress_under_damage_cap(w, p, .08)
    for k in r:
        np.testing.assert_allclose(less[k], r[k])


def test_capped_progress_blank_dose_and_missing_evidence():
    w = [[0., 0.], [1., 0.], [0., 1.]]
    r = progress_under_damage_cap(w, np.zeros((2, 4)), .01)
    assert r["choice"] is None and r["schedule_ceiling"] == 0
    np.testing.assert_allclose(r["damage"], [0., .01, .01])
    p = [[.25, 0., 0., .75], [.5, .5, 0., 0.]]
    r = progress_under_damage_cap(w, p, 0)
    assert r["choice"] == 1
    np.testing.assert_equal(r["fraction"], [1., 1., 0.])
    assert r["progress"][1] == pytest.approx(-np.expm1(-.25))
    assert r["schedule_ceiling"] >= r["progress"][1]
    r = progress_under_damage_cap(w, p, 1)
    np.testing.assert_equal(r["fraction"], np.ones(3))
    for cap in (-.1, np.nan, 2, [.5]):
        with pytest.raises(ValueError):
            progress_under_damage_cap(w, p, cap)


def test_capped_progress_schedule_bound_holds_for_switches():
    rng = np.random.default_rng(201)
    for _ in range(50):
        p = rng.dirichlet(np.ones(5), 6)[:, :4]
        w = rng.exponential(size=(4, 6))
        cap = rng.uniform()
        r = progress_under_damage_cap(w, p, cap)
        assert r["progress"].max() <= r["schedule_ceiling"] + 1.e-15
        p[:, 1] += 1 - p.sum(1)
        order = rng.integers(4, size=15)
        pulse = competing(w[order] @ p[:, :3], rng.dirichlet(np.ones(15)))
        total = np.r_[1., np.cumprod(pulse[:-1, 0])] @ pulse
        if total[2] <= cap:
            assert total[1] <= r["schedule_ceiling"] + 1.e-15
