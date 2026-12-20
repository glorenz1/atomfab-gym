"""Small exhaustive tests, without evaluating electronic forces."""
from itertools import combinations, product

import numpy as np
import pytest
from scipy.stats import binom, hypergeom, poisson

from atomfab_gym.simulation.first_events import _finite_race
from atomfab_gym.simulation.recoil_sampling import (
    _minimum_total, allocate_audit, audit_indicators, audited_mark_law, condition_on_counts,
    exposure_allocation, paired_mark_contrast, paired_screen_variance, return_audit,
    stratified_indicators, stratified_mark_audit,
)


def test_joint_clean_audit_covers_every_placement_of_hidden_events():
    # Fixed finite populations. A wrong return can be any other mark.
    n = np.array([12, 15])
    r = np.array([10, 13])
    m = np.array([5, 4])
    w = np.array([.6, .4])
    samples = []
    for size, forecast, audit in zip(n, r, m):
        ix = np.r_[0:audit, forecast:size]
        y = np.eye(3)[np.where(ix < forecast, 1, 2)]
        samples.append((np.arange(size) < forecast, ix, y))
    a = stratified_mark_audit(w, samples, recovery=1)
    assert a["clean"] and 0 < a["hidden_mass"] < w @ ((r - m) / n)
    for errors in product(*(range(i+1) for i in r)):
        if w @ (errors / n) > a["hidden_mass"] + 1.e-14:
            assert np.prod(hypergeom.pmf(0, r, errors, m)) <= .025 + 1.e-14
    np.testing.assert_allclose(a["estimate"], [0, w @ (r/n), w @ (1-r/n)])
    assert np.all(a["interval"][:, 0] <= a["estimate"])
    assert np.all(a["interval"][:, 1] >= a["estimate"])
    samples[0][2][0] = [1, 0, 0]
    bad = stratified_mark_audit(w, samples, recovery=1)
    assert not bad["clean"]
    assert bad["hidden_mass"] == pytest.approx(w @ ((r-m)/n))
    assert bad["estimate"][0] == pytest.approx(w[0]*r[0]/(m[0]*n[0]))
    assert bad["audit_variance"][0] > 0


def test_stratified_audit_census_and_validation():
    sample = (np.zeros(3, bool), np.arange(3), np.eye(3))
    a = stratified_mark_audit([1], [sample], recovery=2)
    b = stratified_indicators([1], [3], [[1, 1, 1]], alpha=.025)
    for field in ("estimate", "variance", "interval"):
        np.testing.assert_allclose(a[field], b[field])
    assert a["hidden_mass"] == 0
    for w, index in [([0], 0), ([1, 1], 0), ([np.nan], 0), ([1], -1), ([1], 3)]:
        with pytest.raises(ValueError):
            stratified_mark_audit(w, [sample], recovery=index)


def test_exposure_allocation_bounds_both_risks_for_every_command():
    mu = np.array([[0, .002, .01, 1], [0, .001, .2, .1]])
    n = exposure_allocation(mu, 20, exhaustion=1e-10)
    assert n[0] == 0
    assert np.all(n >= 20 * mu)
    assert np.all(poisson.sf(n, mu).sum(1) <= 1e-10)
    peak = mu.max(0)
    assert np.all((n-1 < 20*peak) | (poisson.sf(n-1, peak) > 1e-10 / 4))
    for bad in [[], [1], [[-1.]], [[np.inf]]]:
        with pytest.raises(ValueError):
            exposure_allocation(bad, 10)


def test_exposure_precision_by_enumerating_independent_libraries():
    mu = np.array([.2, .35])
    n = exposure_allocation(mu[None], 10, exhaustion=.05)
    draws = np.array(list(product(*(range(i+1) for i in n))))
    estimates = np.array([_finite_race(mu/mu.sum(), np.stack([n-k, k], axis=1),
                                       mu.sum(), 128) for k in draws])
    for rates in product([0., .05, .6, 1.], repeat=2):
        prob = binom.pmf(draws, n, rates).prod(axis=1)
        mean = prob @ estimates
        variance = prob @ (estimates - mean)**2
        assert np.all(variance <= mean*(1-mean)/10 + 1.e-14)
        assert mean[-2] <= .05


def test_fixed_design_uses_physical_masses_and_keeps_unknowns():
    # Verified, unresolved, and their union. The rare band is oversampled.
    r = stratified_indicators([9, 1], [6, 4], [[0, 2, 2], [1, 1, 2]])
    np.testing.assert_allclose(r["estimate"], [.025, .325, .35])
    assert r["iid_floor"] == pytest.approx(6 / .9)
    assert r["variance"][0] == pytest.approx(.1**2 * .25 * .75 / 3)
    assert (r["interval"][:, 0] <= r["estimate"]).all()
    assert (r["interval"][:, 1] >= r["estimate"]).all()


def test_no_detection_limit_is_attainable():
    r = stratified_indicators([49, 49, 2], [16, 16, 8], [[0], [0], [0]])
    # All the undetected mass can reside outside the heavily sampled tail.
    upper = r["interval"][0, 1]
    assert (1 - upper / .98)**32 == pytest.approx(.025)
    assert upper < 1 - .025**(1 / r["iid_floor"])
    p = stratified_indicators([1, 2], [2, 4], [[2], [4]])
    np.testing.assert_allclose(p["interval"][0], [.025**(1/6), 1])


def test_stratified_intervals_and_variance_by_enumeration():
    # The strata can have unrelated outcomes, including undetected reactions
    # confined to the least sampled band.
    w = np.array([.62, .38])
    size = np.array([3, 5])
    counts = np.array(list(product(range(4), range(6))))
    summaries = [stratified_indicators(w, size, c[:, None], alpha=.2) for c in counts]
    estimates = np.array([s["estimate"][0] for s in summaries])
    variance = np.array([s["variance"][0] for s in summaries])
    lo, hi = np.array([s["interval"][0] for s in summaries]).T
    m = summaries[0]["iid_floor"]
    for rates in product(np.linspace(0, 1, 11), repeat=2):
        probabilities = binom.pmf(counts, size, rates).prod(axis=1)
        p = w @ rates
        assert probabilities @ estimates == pytest.approx(p)
        v = probabilities @ (estimates - p)**2
        assert probabilities @ variance == pytest.approx(v)
        assert v <= p * (1-p) / m + 1e-14
        assert probabilities[0] <= (1-p)**m + 1e-14
        assert probabilities[lo > p].sum() <= .1 + 1e-14
        assert probabilities[hi < p].sum() <= .1 + 1e-14


@pytest.mark.parametrize("mass, sizes, hits", [
    ([], [], []), ([0], [3], [[0]]), ([np.inf], [4], [[2]]),
    ([1], [1], [[0]]), ([1], [3.], [[2]]), ([1], [3], [[-1]]),
    ([1], [3], [[4]]), ([1], [3], [[.5]]), ([1, 1], [3], [[1]]),
])
def test_invalid_strata(mass, sizes, hits):
    with pytest.raises(ValueError):
        stratified_indicators(mass, sizes, hits)


def test_return_screen_keeps_support_and_charges_missed_products():
    screen = np.array([False, True, True, True, True, False])
    # One masked transformation and one masked unresolved outcome.
    marks = np.eye(3)[[1, 0, 0, 1, 2, 2]]
    sample = return_audit(screen, .25, np.random.default_rng(18))
    assert len(sample) == 4 and {0, 5} <= set(sample)
    np.testing.assert_array_equal(sample, return_audit(screen, .25, np.random.default_rng(18)))
    estimates, extra, variances = [], [], []
    for a, b in combinations(range(1, 5), 2):
        ix = [5, a, 0, b]
        r = audited_mark_law(screen, ix, marks[ix])
        estimates.append(r["estimate"])
        extra.append(r["audit_variance"])
        variances.append(r["variance"])
        for bounds in (r["pool"], r["population"]):
            assert np.all(bounds[:, 0] <= marks.mean(0))
            assert np.all(bounds[:, 1] >= marks.mean(0))
    np.testing.assert_allclose(np.mean(estimates, 0), marks.mean(0))
    np.testing.assert_allclose(np.mean(extra, 0), np.var(estimates, 0))
    np.testing.assert_allclose(np.mean(variances, 0),
                               marks.var(0, ddof=1) / len(marks) + np.var(estimates, 0))


def test_audited_law_variance_includes_random_number_of_returns():
    # Four iid impulses. Half the population are returns, a quarter are
    # missed damage and the remaining quarter are flagged and unresolved.
    marks = np.eye(3)[[0, 0, 1, 2]]
    means, second, reported = [], [], []
    for draws in product(range(4), repeat=4):
        y = marks[list(draws)]
        screen = y[:, 2] == 0
        group = np.flatnonzero(screen)
        outcomes = []
        for pair in combinations(group, min(2, len(group))):
            ix = np.array([*np.flatnonzero(~screen), *pair])
            r = audited_mark_law(screen, ix, y[ix])
            outcomes.append([r["estimate"], r["estimate"]**2, r["variance"]])
        a, b, c = np.mean(outcomes, 0)
        means.append(a)
        second.append(b)
        reported.append(c)
    np.testing.assert_allclose(np.mean(means, 0), marks.mean(0))
    np.testing.assert_allclose(np.mean(second, 0) - marks.mean(0)**2, np.mean(reported, 0))


@pytest.mark.parametrize("r", [0, 1, 2, 5])
def test_return_audit_preserves_uncertainty_even_for_five_identical_marks(r):
    mask = np.arange(5) < r
    ix = return_audit(mask, .2, np.random.default_rng(92))
    result = audited_mark_law(mask, ix, np.tile([1, 0], (len(ix), 1)))
    assert result["estimate"][0] == 1 and result["variance"][0] == 0
    assert result["population"][1, 1] > 0.
    assert (result["pool"][1, 1] > 0.) == (r > 2)


def test_return_audit_rejects_missing_and_invalid_observations():
    mask = np.array([False, True, True, True])
    rng = np.random.default_rng(1)
    for invalid, rate in [(mask, 0), (mask, 1.1), (mask.astype(int), 1), (mask[:1], .2)]:
        with pytest.raises(ValueError):
            return_audit(invalid, rate, rng)
    for ix in [[1, 2, 3], [0, 2], [0, 1, 1], [0, 1, -1], [0, 1, 4], [0, 1, .5]]:
        with pytest.raises(ValueError):
            audited_mark_law(mask, ix, np.tile([1, 0], (len(ix), 1)))
    with pytest.raises(ValueError):
        audited_mark_law(mask, [0, 1, 2], [[1, 0], [0, 0], [0, 1]])


def test_nested_screen_variance_matches_exhaustive_sampling():
    y = np.eye(3, dtype=np.uint8)[[0, 1, 2, 2]]
    x = np.eye(3, dtype=np.uint8)[[1, 1, 2, 0]]
    predictions, variance = [], []
    for i, j in product(range(4), repeat=2):
        paired = [i, j]
        r = paired_screen_variance(y[paired], x[paired])
        variance.append((r["direct"] / 2 + r["residual"] / 2) / 2)
        for k, m in product(range(4), repeat=2):
            predictions.append(y[paired].mean(0) - x[paired].mean(0) + x[[i, j, k, m]].mean(0))
    np.testing.assert_allclose(np.mean(predictions, 0), y.mean(0))
    assert np.var(predictions, 0).sum() == pytest.approx(np.mean(variance))


def test_perfect_audit_leaves_uncertainty_and_bad_forecasts_can_raise_variance():
    y = np.eye(2, dtype=bool)[[0, 0, 1, 1]]
    ok = paired_screen_variance(y, y)
    assert ok["residual"] == ok["mismatch"] == 0
    assert ok["residual_interval"][1] > 0
    bad = paired_screen_variance(y, ~y)
    assert bad["residual"] == pytest.approx(4 * bad["direct"])
    assert bad["mismatch_interval"][1] == 1
    for invalid in (y[:2], y[:, :1], y * 2, y & False, y[:1]):
        with pytest.raises(ValueError):
            paired_screen_variance(y, invalid)
    with pytest.raises(ValueError):
        paired_screen_variance(y[:1], y[:1])


def test_contrast_accounts_for_shared_impulses_and_both_kinds_of_correlation():
    y = np.array([[0, 1], [1, 0], [1, 0]])
    marks = np.stack([y, np.column_stack([y[:, 0], 1-y[:, 0]])], axis=2)
    marks[:, 1, 0] = marks[:, 0, 0]
    r = paired_mark_contrast([[1, -1]], [marks])
    assert r["variance"][0] == 0
    assert r["variance"][1] == pytest.approx(2 * r["unpaired_variance"][1])
    assert r["squared_effect"][1] < 0
    for w, data in (([[1]], [marks]), ([[1, -1]], [marks[:1]]),
                    ([[1, -1]], [2*marks]), ([[1, -1]], [])):
        with pytest.raises(ValueError):
            paired_mark_contrast(w, data)


def test_paired_interaction_exact_expectation():
    # Enumerate two independent strata, each with two draws from three
    # equally likely joint responses. Pairing within each draw is arbitrary.
    support = np.array([[0, 0, 0, 1], [0, 1, 0, 1], [1, 0, 0, 1]])
    w = np.outer([.25, .75], [1, -1, -1, 1])
    actual = w.sum(0) @ support.mean(0)
    rows = []
    for ids in product(range(3), repeat=4):
        r = paired_mark_contrast(w, support[list(ids)].reshape(2, 2, 4, 1))
        rows.append([r[k][0] for k in ("estimate", "variance", "squared_effect")])
    means, variances, corrected = np.array(rows).T
    assert means.mean() == pytest.approx(actual)
    assert means.var() == pytest.approx(variances.mean())
    assert corrected.mean() == pytest.approx(actual**2)
    assert (means**2).mean() > actual**2


def test_integer_allocation_matches_exhaustive_optimum():
    rng = np.random.default_rng(760)
    for _ in range(12):
        w = rng.uniform(.01, 1., 3)
        variance = rng.uniform(0., 1., 3)
        score = w**2 * variance
        cap = [5, 7, 6]
        floor = [1, 3, 2]
        plans = list(product(*(range(i, j + 1) for i, j in zip(floor, cap))))
        for budget in range(sum(floor), sum(cap) + 1):
            a = allocate_audit(w, variance, cap, budget, minimum=floor)
            assert sum(a) == budget and tuple(a) in plans
            assert (score / a).sum() == pytest.approx(
                min((score / p).sum() for p in plans if sum(p) == budget)
            )
    assert list(allocate_audit([1, 1], [0., 1.], [4, 3], 5)) == [2, 3]


def test_adaptive_pilot_changes_the_design_but_preserves_the_mean():
    # First pool has one exchange and two unknowns. Second pool has two exchanges.
    strata = [np.array([[1, 0], [0, 1], [0, 1], [0, 0]]),
              np.array([[1, 0], [1, 0], [0, 0], [0, 1]])]
    w = np.array([.4, .6])
    # Order of points doesn't matter. Pilot and follow-up must be disjoint.
    target = w @ np.stack([a.mean(0) for a in strata])
    for i, j in product(range(4), repeat=2):
        p = [a[k:k+1] for a, k in zip(strata, (i, j))]
        r = [np.delete(a, k, axis=0) for a, k in zip(strata, (i, j))]
        n = [2, 1] if p[0][0, 0] else [1, 2]
        estimates = []
        for x, y in product(*(combinations(range(3), k) for k in n)):
            fresh = [r[0][list(x)], r[1][list(y)]]
            result = audit_indicators(w, [4, 4], p, fresh)
            estimates.append(result["estimate"])
            lo, hi = result["pool"].T
            assert np.all(lo <= target) and np.all(hi >= target)
        np.testing.assert_allclose(np.mean(estimates, axis=0), target)


def test_hypergeometric_bound_has_conditional_coverage():
    for n in [1, 3, 9, 12]:
        x = np.arange(n+1)
        lower = np.array([_minimum_total(i, n, 12, .025) for i in x.tolist()])
        upper = 12 - lower[::-1]
        for total in range(13):
            good = (lower <= total) & (upper >= total)
            assert hypergeom.pmf(x[good], 12, total, n).sum() >= .95-1e-12


def test_census_eliminates_pool_error_but_not_sampling_error():
    result = audit_indicators([2.], [4], [np.empty((0, 2))], [np.tile([1, 0], (4, 1))])
    np.testing.assert_equal(result["estimate"], [2., 0.])
    np.testing.assert_equal(result["pool"], [[2., 2.], [0., 0.]])
    assert result["population"][0, 0] < 2.
    assert result["population"][1, 1] > 0.


@pytest.mark.parametrize("capacity,budget", [([2., 3.], 3), ([2, 3], 1), ([2, 3], 6), ([2, 3], 2.4)])
def test_impossible_allocation(capacity, budget):
    with pytest.raises(ValueError):
        allocate_audit([1, 2], [1, 2], capacity, budget)


def test_no_missing_fresh_labels_or_fractional_claims():
    for y in [np.empty((0, 1)), [[.5]], [[np.nan]], [[0], [1], [1]]]:
        with pytest.raises(ValueError):
            audit_indicators([1], [3], [[[0]]], [y])


def test_conditioning_preserves_mean_and_reduces_error_by_counting_compatible_pilots():
    def policy(p):
        return [1, 2] if p[0, 0] == p[1, 0] else [2, 1]

    w = np.array([.8, .2])
    y = np.eye(2, dtype=int)[[[0, 0, 0, 1], [0, 0, 1, 1]]]
    err = []
    for i, j in product(range(4), repeat=2):
        pilot = np.array([y[0, i], y[1, j]])
        n = np.array(policy(pilot))
        for a, b in product(*(combinations(sorted(set(range(4)) - {idx}), k)
                              for idx, k in zip((i, j), n))):
            raw = np.array([y[0, list(a)].sum(0), y[1, list(b)].sum(0)])
            original = w @ (pilot + 3*raw/n[:, None]) / 4
            result = condition_on_counts(w, [4, 4], pilot+raw, 1, policy)
            err.append([original[0], result[0]])
    # All paths have equal weight because comb(3,1) == comb(3,2).
    np.testing.assert_allclose(np.mean(err, axis=0), (w @ y.mean(1))[0])
    before, after = np.var(err, axis=0)
    assert after < before


def test_conditioning_matches_fixed_sampling_and_rejects_incompatible_allocations():
    c = np.array([[4, 1], [2, 2]])
    w = np.array([2., 3.])
    p = condition_on_counts(w, [12, 9], c, [2, 1], lambda _: [3, 3])
    np.testing.assert_allclose(p, w @ (c / c.sum(1)[:, None]))
    with pytest.raises(ValueError, match="incompatible"):
        condition_on_counts(w, [12, 9], c, 2, lambda _: [3, 3])
