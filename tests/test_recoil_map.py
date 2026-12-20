"""Angular integration and coverage checks, independent of reaction physics."""

import numpy as np
import pytest
from scipy.stats import multinomial

from atomfab_gym.physics.probe import ElasticCollisions
from atomfab_gym.simulation.recoil_map import RecoilMap


@pytest.fixture
def law():
    return ElasticCollisions(80., [0, 0, 1], np.array([12.011]), np.array([6]),
                             np.array([[.003, 0., -.004]]))


def test_mass_coordinate_and_periodic_interpolation(law):
    s = np.array([[1, -1, -1, 1], [-1]*4], float)
    mapping = RecoilMap(law, 0, [.97, 1], s)
    assert mapping.band_area_A2 == law.cross_section(.97, atom=0)
    # Four triangles have one positive vertex, one has two.
    assert mapping.positive_fraction == pytest.approx((4*.25 + .75)/8)
    angles = np.pi/2 * np.arange(4)
    np.testing.assert_allclose(mapping(np.array([[.97], [1]]), angles), s)
    s[:] = 0.
    assert mapping(.97, -np.pi/4) == pytest.approx(1.)
    assert mapping(.97, 2*np.pi + np.pi/4) == pytest.approx(0.)
    for x in (.971, .98, .999):
        u = 1 - law.cross_section(x, atom=0)/mapping.band_area_A2
        assert mapping(x, -.15) == pytest.approx(1 - 2*u)


def test_exact_band_and_zero_ties(law):
    x = [.87, .93, .959, 1]
    # One complete band at zero. Strictly positive only above .959.
    s = np.repeat([[-2.], [0.], [0.], [1.]], 5, axis=1)
    mapping = RecoilMap(law, 0, x, s)
    p = law.cross_section(.959, atom=0) / law.cross_section(.87, atom=0)
    assert mapping.positive_fraction == pytest.approx(p)
    opposite = RecoilMap(law, 0, x, -s)
    assert opposite.positive_fraction == pytest.approx(1-law.cross_section(.93, atom=0) /
                                                      law.cross_section(.87, atom=0))
    crossing = RecoilMap(law, 0, [.9, 1.], [[-1]*3, [3]*3])
    assert crossing.positive_fraction == pytest.approx(.75)


def test_audit_retains_misses_spurious_and_unknown(law):
    mapping = RecoilMap(law, 0, [.97, 1.], [[-1]*3, [1]*3])
    x = np.repeat([.97, 1.], 500)
    y = np.repeat([0., 1.], 500)
    clean = mapping.audit(x, 0., y)
    assert clean["interval"][0] < .5 < clean["interval"][1]
    assert np.ptp(clean["interval"]) < .01
    y[:2], y[-3:] = 1., 0.
    y[240:260] = np.nan
    dirty = mapping.audit(x, 0., y)
    assert (dirty["missed"], dirty["spurious"], dirty["unresolved"]) == (2, 3, 20)
    assert dirty["interval"][0] < .499 and dirty["interval"][1] > .519
    assert mapping.audit(x, 0., y*np.nan)["interval"] == (0., 1.)
    # A draw confined to a single stratum can conflict with the known mass.
    conflict = mapping.audit(.97, np.zeros(1000), np.ones(1000))
    assert conflict["inconsistent"] and conflict["interval"][1] == 1.


def test_fixed_size_audit_coverage_by_enumeration(law):
    mapping = RecoilMap(law, 0, [.97, 1.], [[-1]*3, [1]*3])
    n = 12
    counts, intervals = [], []
    for a in range(n+1):
        for b in range(n-a+1):
            for c in range(n-a-b+1):
                row = [a, b, c, n-a-b-c]
                x = np.repeat([.97, .97, 1., 1.], row)
                y = np.repeat([0, 1, 0, 1], row)
                counts.append(row)
                intervals.append(mapping.audit(x, 0., y, alpha=.1)["interval"])
    lo, hi = np.asarray(intervals).T
    for miss, spurious in ((0., 0.), (.5, .5), (.01, .04), (.39, .25), (.45, 0)):
        mass = [.5-miss, miss, spurious, .5-spurious]
        probability = .5 + miss - spurious
        outside = (lo > probability) | (hi < probability)
        assert multinomial.pmf(counts, n, mass)[outside].sum() <= .1


def test_invalid_grids_and_draws(law):
    s = [[0]*3, [1]*3]
    for x, table in (([0, 1], s), ([.4, .9], s), ([.9, .9, 1], [*s, s[1]]),
                     ([.4, 1], [[1, 2], [0, 0]]), ([.4, 1], [[np.nan]*3, s[1]]),
                     ([.4, 1], [s[0], [1, 0, 1]])):
        with pytest.raises(ValueError):
            RecoilMap(law, 0, x, table)
    mapping = RecoilMap(law, 0, [.4, 1], s)
    for x, phi in ((.399, 0), (1.1, 2), (.9, np.inf), (np.nan, 0)):
        with pytest.raises(ValueError):
            mapping(x, phi)
    for y in ([], [1], [0, -1], [1, np.inf]):
        with pytest.raises(ValueError):
            mapping.audit([.6, .7], 0., y)
