"""Independent checks of the inverse kinematics, with no empirical event labels."""
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import brentq

from atomfab_gym.physics.probe import ElasticCollisions
from atomfab_gym.simulation.recoil_regions import (
    displacement_gradient,
    force_response,
    region_cross_section,
    sample_region_angles,
    work_patch_bounds,
)


def scattering():
    return ElasticCollisions(80., [0, 0, 1], np.array([12.011, 28.085]), np.array([6, 14]),
                             np.array([[0., 0., 0.], [.004, -.002, .009]]))


def test_axial_band_sector_and_tiny_cap():
    law = scattering()
    vz = law.impulse(0, 1., 0.)[2]
    for lo, hi in ((.8, .93), (.99999999, 1.)):
        expected = (law.cross_section(lo)[0] - law.cross_section(hi)[0])/4
        actual = region_cross_section(law, 0, [[1,0,0], [0,1,0], [0,0,1], [0,0,-1]],
                                      [0, 0, vz*lo, -vz*hi], .37)
        assert actual == pytest.approx(expected, rel=2e-7, abs=1e-24)


def test_duplicate_opposite_and_empty_planes():
    law = scattering()
    n = np.array([1., 2., -1.])
    def one(d):
        return region_cross_section(law, 1, [n], [d], .37)
    assert one(1.) == 0.
    assert one(-1.) == pytest.approx(law.cross_section(.37)[1], rel=1e-12, abs=1e-23)
    assert region_cross_section(law, 1, [n, n*2], [-.02, -.02], .37) == one(-.01)
    for d in [.01, .02]:
        assert region_cross_section(law, 1, [n, -n], [d, -.01], .37) == 0.
    with pytest.raises(ValueError):
        region_cross_section(law, 1, [[0.,0.,0.]], [1.], .37)


def test_moving_ion_against_independent_polar_integral():
    law = scattering()
    a = 1
    n = np.array([.41, -.28, .82])
    h = .024
    # Integrate the differential law in x, using angular coverage from direct
    # impulse calls at each latitude. No contour or boundary samples reused.
    def integrand(x):
        v = np.array([n @ law.impulse(a, x, phi) for phi in (0., np.pi/2, np.pi)])
        center = (v[0] + v[2])/2
        radius = np.hypot(v[0]-center, v[1]-center)
        fraction = np.arccos(np.clip((h-center)/radius, -1., 1.))/np.pi
        shape = 1-law.beta2[a]*x + law.a[a]*(np.sqrt(x)-x)
        return fraction * shape/(x+law.screen[a])**2
    reference = law.scale[a] * quad(integrand, .37, 1., epsabs=1e-11, epsrel=1e-11, limit=200)[0]
    actual = region_cross_section(law, a, [n], [h], .37)
    assert 0 < reference < law.cross_section(.37)[a]
    assert actual == pytest.approx(reference, rel=1e-9, abs=1e-23)


def test_rare_oblique_cap_against_rotated_solid_angle_integral():
    law = scattering()
    # Tilt the cap away from the incidence axis. In a coordinate frame
    # centered on this cap we can integrate the differential law directly
    # without subtracting two almost equal, macroscopic cross sections.
    vz = law.impulse(0, 1., 0.)[2]
    transverse = 2*np.linalg.norm(law.impulse(0, .5, 0.)[:2])
    cosine, sine = .6, .8
    width = 1e-7  # solid angle / (2 pi)
    n = [sine/transverse, 0., cosine/vz]
    threshold = (1-width+cosine)/2
    nodes, weights = np.polynomial.legendre.leggauss(12)
    t = 1 - width*(1+nodes[:, None])/2
    phi = np.arange(32)*np.pi/16
    x = (1+t*cosine+sine*np.sqrt(1-t*t)*np.cos(phi))/2
    shape = 1-law.beta2[0]*x + law.a[0]*(np.sqrt(x)-x)
    density = law.scale[0]*shape/(x+law.screen[0])**2
    reference = width/4 * (weights @ density.mean(axis=1))
    actual = region_cross_section(law, 0, [n], [threshold], .37)
    assert actual == pytest.approx(reference, rel=1e-8, abs=0)
    rng = np.random.default_rng(381)
    for _ in range(3):
        x, phi = sample_region_angles(law, 0, [n], [threshold], .37, rng)
        assert n @ law.impulse(0, x, phi) >= threshold


def test_partition_off_axis_intersections():
    law = scattering()
    x = np.array([.37,.75,.97])
    for atom in (0,1):
        np.testing.assert_array_equal(law.cross_section(x, atom=atom),
                                      [law.cross_section(t)[atom] for t in x])
        rng = np.random.default_rng(185)
        for _ in range(12):
            n = rng.normal(size=(4,3))
            h = n @ law.impulse(atom, .67, .5) - [.01,.02,.005,0.]
            base = region_cross_section(law, atom, n[:3], h[:3], .37)
            result = sum(region_cross_section(law, atom, n*s, h*s[:,0], .37)
                         for s in (np.ones((4,1)), np.array([[1],[1],[1],[-1]])))
            assert base > 0.
            np.testing.assert_allclose(result, base, rtol=1e-8, atol=1e-21)


def test_work_patch_brackets_independent_energy_integral():
    from atomfab_gym.physics.units import FS

    law = scattering()
    # In this quadrant vx+vy never reaches .12. Invert the nonlinear
    # energy threshold independently on each meridian of the CM sphere.
    triangle = np.array([[0., 0.], [.12, 0.], [0., .12]])
    work = np.array([14.2, 13.5, 13.])
    radius = 2*np.linalg.norm(law.impulse(0, .5, 0.)[:2])
    assert radius/np.sqrt(2) < .12
    energy = .5*12.011*(FS*law.impulse(0, 1., 0.)[2])**2

    def meridian(angle):
        slope = (work[1:] - work[0]) @ [np.cos(angle), np.sin(angle)] / .12
        cut = brentq(lambda x: energy*x*x - work[0] - slope*radius*np.sqrt(x*(1-x)), .37, 1.)
        return law.cross_section(cut)[0] / (2*np.pi)

    target = quad(meridian, 0., np.pi/2, epsabs=1e-17)[0]
    low, high, area = work_patch_bounds(law, 0, triangle, work, .37)
    assert low < target < high < area
    assert area == pytest.approx(law.cross_section(.37)[0]/4, rel=1e-10, abs=0)
    both = np.column_stack([triangle, work])
    mid = (both[1]+both[2])/2
    parts = [np.array([both[0], point, mid]) for point in both[1:]]
    a, b, total = np.sum([work_patch_bounds(law, 0, p[:, :2], p[:, 2], .37)
                          for p in parts], axis=0)
    assert low < a < target < b < high
    np.testing.assert_allclose(total, area, rtol=1e-10)


def test_work_patch_includes_initial_velocity_and_rejects_degenerate_input():
    from atomfab_gym.physics.units import FS

    law = scattering()
    triangle = [[0., 0.], [.15, 0.], [0., .15]]
    speed = .05
    work = .5 * 28.085 * (FS*speed)**2
    lo, hi, area = work_patch_bounds(law, 1, triangle, [work]*3, .37)
    expected = region_cross_section(law, 1, np.eye(3), [-.004, .002, speed-.009], .37)
    assert 0 < expected < area
    np.testing.assert_allclose([lo, hi], expected, rtol=1e-10)
    with pytest.raises(ValueError, match="triangle"):
        work_patch_bounds(law, 1, np.zeros((3, 2)), [0., 1., 2.], .37)


@pytest.mark.parametrize("steps", [1, 12, 40])
def test_discrete_adjoint_against_perturbed_trajectories(steps):
    from atomfab_gym.physics.units import FS

    # Nonlinear, translation-invariant spring. Different atomic masses expose
    # mistakes in the order of Jacobian transposition and mass weighting.
    dt = .7
    m = np.array([12.011, 28.085])
    rng = np.random.default_rng(291)
    x, v, w = rng.normal(size=(3, 2, 3))
    v *= .035
    def acceleration(y):
        r = y[1]-y[0]
        f = (3 + r@r)*r
        return np.array([f, -f]) / (m[:, None]*FS**2)

    def run(y, vel):
        path = [y]
        for _ in range(steps):
            half = vel + dt/2*acceleration(y)
            y = y + dt*half
            vel = half + dt/2*acceleration(y)
            path.append(y)
        return np.sum(w*(y-path[0])), path

    _, path = run(x, v)
    def product(j, d):
        r = path[j][1]-path[j][0]
        u = d[1]-d[0]
        df = (3 + r@r)*u + 2*(u@r)*r
        return np.array([df, -df])

    gx, gv = displacement_gradient(w, m, dt, steps, product)
    np.testing.assert_allclose(gx.sum(0), 0, atol=1e-12)
    np.testing.assert_allclose(gv.sum(0), steps*dt*w.sum(0), atol=1e-11)
    for _ in range(5):
        a, b = rng.normal(size=(2,2,3))
        h = 1e-6
        diff = (run(x+h*a, v+h*b)[0]-run(x-h*a, v-h*b)[0])/(2*h)
        np.testing.assert_allclose(np.sum(a*gx+b*gv), diff, rtol=1e-7, atol=1e-8)


def test_force_response_matches_independent_perturbed_integrations():
    from atomfab_gym.physics.units import FS

    dt = .625
    m = np.array([12.011, 28.085])
    perturb = np.random.default_rng(2718).normal(size=(33, 3))
    defect = np.stack([perturb, -perturb], axis=1)

    def integrate(epsilon):
        x = np.array([[0., 0., 0.], [1., .2, -.5]])
        v = np.array([[.02, .01, .04], [0., 0., 0.]])
        path = []
        for j, error in enumerate(defect):
            r = x[1] - x[0]
            g = r * (2. + r @ r)
            f = np.array([g, -g]) + epsilon * error
            a = f / (m[:, None] * FS**2)
            if j:
                v = v + .5 * dt * (a + previous)
            path.append((x, v, f))
            x = x + v*dt + .5*a*dt**2
            previous = a
        return np.array(path).swapaxes(0, 1)

    positions = integrate(0.)[0]

    def product(j, d):
        r = positions[j, 1] - positions[j, 0]
        u = d[1] - d[0]
        g = (2. + r @ r)*u + 2.*(r @ u)*r
        return np.array([g, -g])

    h = 1.e-5
    numerical = (integrate(h) - integrate(-h)) / (2*h)
    dx, dv, df = force_response(defect, m, dt, product)
    np.testing.assert_allclose([dx, dv, df], numerical, atol=1.e-8)
    np.testing.assert_allclose((dv*m[:, None]).sum(1), 0., atol=1.e-14)
    np.testing.assert_array_equal(df[0], defect[0])


def test_force_response_rejects_incompatible_inputs():
    f = np.zeros((2, 1, 3))
    for bad, mass, dt in [(f[:1], [1], 1), (f, [0], 1), (f, [1, 2], 1),
                          (f, [1], np.nan), (f*np.nan, [1], 1)]:
        with pytest.raises(ValueError):
            force_response(bad, mass, dt, lambda j, d: d)
    with pytest.raises(ValueError, match="frame 1"):
        force_response(f, [1], 1, lambda j, d: d[0])


def test_rare_direction_sampler_inverts_known_tail():
    law = scattering()
    rng = np.random.default_rng(16)
    expected = np.random.default_rng(16)
    vz = law.impulse(0, 1., 0.)[2]
    n = np.array([[0.,0.,1.], [1.,0.,0.], [0.,-1.,0.]])
    for boundary in (.9999999, .85):
        h = [boundary*vz, 0., 0.]
        for _ in range(5):
            x, phi = sample_region_angles(law, 0, n, h, .37, rng)
            assert (n @ law.impulse(0,x,phi) >= h).all()
            # The selected quadrant runs from phi=0 to pi/2 for this atom.
            np.testing.assert_allclose(law.cross_section(x)[0]/law.cross_section(boundary)[0],
                                       expected.random(), atol=1e-8)
            assert (phi % (2*np.pi)) == pytest.approx(expected.random()*np.pi/2)
    with pytest.raises(ValueError):
        sample_region_angles(law, 0, n, [2*vz, 0., 0.], .37, rng)


def test_azimuth_sampler_and_small_angle_partitions():
    law = scattering()
    rng = np.random.default_rng(82)
    n = np.array([[.1, -.3, .9], [-.8, .2, .1]])
    h = n @ law.impulse(1,.8,.45) - .004
    for _ in range(6):
        x, phi = sample_region_angles(law, 1, n, h, .37, rng)
        assert (n @ law.impulse(1, x, phi) >= h).all()
    for xmin in (.01, .00001):
        h = n[:1] @ law.impulse(1, 1.4*xmin, 1.)
        sections = [region_cross_section(law, 1, s*n[:1], s*h, xmin) for s in (1, -1)]
        np.testing.assert_allclose(sum(sections), law.cross_section(xmin)[1], rtol=1e-9)


def test_finite_velocity_response_with_non_linear_force():
    from atomfab_gym.physics.units import FS
    m = np.array([12., 28.])
    x = np.array([[.3, .7, 0.], [1.1, -.1, .2]])
    kick = np.array([[.05, .02, -.01], [-.01, .03, .001]])

    def force(q):
        d = q[1]-q[0]
        return 7 * (d @ d) * np.array([d, -d])

    def solve(v):
        q = x.copy()
        states = [(q, v)]
        for _ in range(50):
            half = v + .25 * force(q) / (FS**2 * m[:, None])
            q = q + .5 * half
            v = half + .25 * force(q) / (FS**2 * m[:, None])
            states.append((q, v))
        return np.array(states).transpose(1, 0, 2, 3)

    nominal, v = solve(np.zeros_like(x))
    target, u = solve(kick)

    def change(j, d):
        return force(nominal[j]+d) - force(nominal[j])

    dx, dv, _ = force_response(np.zeros_like(nominal), m, .5, change, velocity_shift=kick)
    np.testing.assert_allclose(nominal + dx, target, atol=1e-13)
    np.testing.assert_allclose(v + dv, u, atol=1e-13)
    with pytest.raises(ValueError, match="velocity"):
        force_response(np.zeros_like(nominal), m, .5, change, velocity_shift=kick[0])
