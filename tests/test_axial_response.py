"""Analytical checks of the outgoing work approximation, independent of atomistic data."""
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from atomfab_gym.physics.units import FS
from atomfab_gym.simulation.axial_response import (
    AxialResponse,
    exponential_excursion,
    passage_margin,
    section_margin,
)


def test_cartesian_margin_depends_on_transverse_force_difference():
    v = np.array([[.1, .02, .03], [.2, .3, -.1]])
    force = np.array([[1., 0., 3.], [1., 1., 2.]])
    gradient = np.zeros_like(v)
    gradient[0, 0] = 1.
    vp = v.copy()
    vp[0, 0] = 0.
    kwargs = dict(energy_cost=2., projected_velocity=vp, projected_force=-force)
    margin, rate = section_margin([12, 28], v, force, gradient, 0*v, **kwargs)
    assert margin == pytest.approx(.5 * 12 * FS**2 * .1**2 - 2.)
    assert rate == pytest.approx(-2 * np.sum(force * vp))
    with pytest.raises(ValueError, match="gradient"):
        section_margin([12, 28], v, force, 0*v, 0*v, **kwargs)
    for m in ([12], [0, 12], [np.nan, 12]):
        with pytest.raises(ValueError):
            section_margin(m, v, force, gradient, 0*v, **kwargs)


def test_curved_section_rate_against_two_body_dynamics():
    # Two atoms in independent harmonic wells. Project the relative
    # position onto a fixed radius, preserving their center of mass.
    masses = np.array([12., 28.])
    m = masses[:, None] * FS**2
    mu = 1 / np.sum(1/m)
    x = np.array([[2., .2, 0.], [1., -.1, .7]])
    v = np.array([[.01, .05, -.12], [.02, -.04, -.01]])
    weights = np.array([[mu/m[0, 0]], [-mu/m[1, 0]]])
    r, dv = x[0]-x[1], v[0]-v[1]
    unit = r / np.linalg.norm(r)
    du = (dv - unit * (unit @ dv)) / np.linalg.norm(r)
    radius = 2.
    xp = x + weights * (radius * unit - r)
    vp = v + weights * (radius * du - dv)
    cost = .5 * np.sum(xp*xp - x*x)

    def reference(t):
        w = 1/np.sqrt(m)
        y = x*np.cos(w*t) + v*np.sin(w*t)/w
        speed = v*np.cos(w*t) - w*x*np.sin(w*t)
        dr = y[0]-y[1]
        normal = dr / np.linalg.norm(dr)
        yp = y + weights * (radius * normal - dr)
        return .5*mu*((speed[0]-speed[1]) @ normal)**2 - .5*np.sum(yp*yp-y*y)

    dt = 1.e-4
    expected = (reference(dt)-reference(-dt))/(2*dt)
    # q = distance and q = half its square give the same decomposition.
    for n, dn in [(unit, du), (r, dv)]:
        margin, rate = section_margin(masses, v, -x, [n, -n], [dn, -dn],
                                      energy_cost=cost, projected_velocity=vp,
                                      projected_force=-xp)
        assert margin == pytest.approx(reference(0))
        assert rate == pytest.approx(expected, abs=1.e-9)


def test_constant_retarding_force_and_probe_censoring():
    # High minus low static energies have an arbitrary constant offset.
    r = AxialResponse(12., [0, .6, 5], [-2, -2, -2], [0, 5], [41, 46], [-1, -1])
    np.testing.assert_allclose(r.work([0, .4, 2., 5.]), [0., 1.2, 6., 15.])
    speed = np.sqrt(2*6/12)/FS
    assert r.required_speed(2.) == pytest.approx(speed)
    h, t, turn = r.excursion(speed)
    assert turn and h == pytest.approx(2.)
    assert t == pytest.approx(2*h/speed)
    h, t, turn = r.excursion(2*speed, panels=2048)
    assert not turn and h == 5.
    final = np.sqrt(2*(24-15)/12)/FS
    assert t == pytest.approx(2*h/(2*speed+final), rel=1e-7)


def test_intermediate_barrier_controls_exit():
    # W = 4h - h² has a maximum between the measured knots.
    r = AxialResponse(28., [0, 4], [-4, 4], [0, 1, 4], [8]*3, [0]*3)
    speed = np.sqrt(2*4/28)/FS
    np.testing.assert_allclose(r.required_speed([0, 1, 2, 3, 4]),
                               speed*np.sqrt([0, .75, 1., 1., 1.]))
    h, _, turn = r.excursion(speed*np.sqrt(.75))
    assert turn and h == pytest.approx(1.)
    assert r.excursion(1.01*speed)[2] is False
    with pytest.raises(ArithmeticError, match="stationary barrier"):
        r.excursion(r.required_speed(4.))


def test_piecewise_force_and_energy_scans():
    from scipy.interpolate import CubicHermiteSpline, CubicSpline

    rng = np.random.default_rng(384)
    h = np.r_[0., np.sort(rng.uniform(.1, 3.9, 9)), 4.]
    s = np.array([0., .3, 1.2, 1.7, 2.7, 4.])
    force = rng.normal(size=len(h))
    e, f = rng.normal(size=(2, len(s)))
    r = AxialResponse(12., h, force, s, e, f)
    target = np.linspace(0, 4, 20001)
    expected = (CubicSpline(h, -force).antiderivative()(target)
                + CubicHermiteSpline(s, e-e[0], -f)(target))
    np.testing.assert_allclose(r.work(target), expected, atol=1e-11)
    np.testing.assert_allclose(r.required_speed(target)**2 * 6 * FS**2,
                               np.maximum.accumulate(expected), atol=1e-6)


def test_refuse_out_of_range_inputs():
    with pytest.raises(ValueError):
        AxialResponse(12., [0, 1], [0, 0], [0, 2], [0, 0], [0, 0])
    r = AxialResponse(12., [0, 1], [0, 0], [0, 1], [0, 0], [0, 0])
    for h in [-.1, 1.1, np.nan]:
        with pytest.raises(ValueError):
            r.required_speed(h)
    with pytest.raises(ValueError):
        r.excursion(-.1)
    assert r.excursion(.1) == pytest.approx((1., 10., False))


@pytest.mark.parametrize("k", [-2., -.01, -1e-9, 0., 1e-9, .7, 1., 1.3, 2., 37.])
@pytest.mark.parametrize("limit", [2.2, 5.])
def test_two_point_flight_against_direct_integration(k, limit):
    mass, speed = 12.011, .05
    g = speed**2/2
    f = -mass*FS**2 * g * np.exp([.3*k, 0.])
    height, time, turned = exponential_excursion(mass, [1.7, 2.], f, speed, limit)

    def hit(t, y):
        return limit - y[0]

    def turn(t, y):
        return y[1]

    hit.terminal = turn.terminal = True
    ref = solve_ivp(lambda t, y: [y[1], -g*np.exp(-k*(y[0]-2.))], (0., 500.),
                    [2., speed], events=(hit, turn), rtol=1e-11, atol=1e-13)
    assert ref.status == 1
    assert turned == bool(len(ref.t_events[1]))
    np.testing.assert_allclose([height, time], [ref.y[0, -1], ref.t[-1]], rtol=2e-9)


def test_angular_momentum_and_torque_margins():
    # Constant axial acceleration returns carbon to the chosen plane at 2 fs.
    t, free, forced = passage_margin([-1, 1], [1, .1], [-.25, -.25], 1., 0., -.5)
    assert t == pytest.approx(2.)
    assert free == pytest.approx(1.1 - np.pi/4)
    assert forced == pytest.approx(free - .5)
    assert forced < 0 < free
    t, free, forced = passage_margin([-1, 1], [1, .1], [.25, -.25], 1., -.5, -1.)
    assert t == pytest.approx(1.)
    assert free == forced


def test_response_requires_physical_input_branch():
    with pytest.raises(ValueError):
        exponential_excursion(12., [1., 2.], [1., -1.], .1, 5.)
    with pytest.raises(ValueError):
        exponential_excursion(12., [2., 1.], [-1., -1.], .1, 5.)
    with pytest.raises(ValueError):
        passage_margin([1, 1], [1, 0], [0, 0], 1., 1., -1.)
    with pytest.raises(ValueError):
        passage_margin([-1, 1], [1, 0], [0, 0], 1., 1., 0.)
