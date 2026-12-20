import numpy as np
import pytest

from atomfab_gym.physics.units import FS
from atomfab_gym.simulation.recoil_fit import (
    assignment_response, contact_motion, displacement_parameter_gradient, force_secant_correction,
    force_work_gram, impulse_modes, processed_recoil, sampled_recoil, split_recoil,
)


def test_sampled_recoil_exact_constant_acceleration_and_query_accounting():
    mass = np.array([12., 28.])
    force = np.array([[2., -3., 4.], [-2., 3., -4.]])
    a = force / (mass[:, None] * FS**2)
    t = .5 * np.arange(57)[:, None, None]
    path = 2. + .01*t + .5*t**2*a
    probes = []

    def query(q):
        probes.append(q.copy())
        return force

    x, acc, p = sampled_recoil(path[:19], np.broadcast_to(force, path[:19].shape),
                               mass, .5, 8, 5, np.zeros_like, query, curvature_steps=2)
    np.testing.assert_array_equal(p, probes)
    np.testing.assert_allclose(x, path[24::8], atol=1e-13)
    np.testing.assert_allclose(acc, np.broadcast_to(a, x.shape))


def test_sampled_recoil_harmonic_fine_grid_and_invalid_prefix():
    omega = .13
    h = .5
    # Exact sampled solution of the discrete fine Verlet recurrence.
    t = np.arange(161) * 2*np.arcsin(omega*h/2)
    x = np.cos(t[:, None, None]) * np.array([[1., 0., -1.]])
    force = lambda q: -(omega*FS)**2 * q
    prefix = x[:10]
    y, _, _ = sampled_recoil(prefix, force(prefix), [1.], h, 4, 38,
                              lambda q: force(q) + 1., force)
    np.testing.assert_allclose(y, x[12::4], atol=2e-5)
    for stride, samples, b in [(4, 0, 1), (4, 1, 4), (4, 1, 2), (4., 1, 1)]:
        with pytest.raises(ValueError):
            sampled_recoil(prefix, force(prefix), [1.], h, stride, samples,
                           force, force, curvature_steps=b)
    with pytest.raises(ValueError):
        sampled_recoil(prefix, force(prefix), [1.], h, 4, 1, force, lambda q: np.nan*q)


def test_split_recoil_reversibility_and_cadence():
    rng = np.random.default_rng(2228)
    x = rng.normal(size=(3, 3))
    v = .02*rng.normal(size=x.shape)
    m = np.array([12., 28., 12.])
    steps = [1, 4, 3, 2]
    calls = []

    def force(q):
        return -3*(q-q.mean(0))

    def ref(q):
        calls.append(q.copy())
        return 1.5*np.sum((q-q.mean(0))**2), force(q)

    def fast(q):
        return .75*force(q)

    X, V, E = split_recoil(x, v, m, .5, steps, fast, ref)
    idx = np.cumsum([0, *steps])
    assert X.shape == (11, 3, 3) and V.shape == (5, 3, 3) and E.shape == (5,)
    np.testing.assert_array_equal(calls, X[idx])
    np.testing.assert_allclose(np.einsum('i,tij->tj', m, V), np.tile(m @ v, (5, 1)))
    Y, W, G = split_recoil(X[-1], -V[-1], m, .5, steps[::-1], fast, ref)
    np.testing.assert_allclose(Y[::-1], X, atol=1.e-13)
    np.testing.assert_allclose(-W[::-1], V, atol=1.e-13)
    np.testing.assert_allclose(G[::-1], E, atol=1.e-13)

    # Any fast force cancels with unit blocks. If the fast force is
    # exact, the same discrete path is recovered at arbitrary cadence.
    X, V, E = split_recoil(x, v, m, .5, [1]*10, fast, ref)
    Y, W, G = split_recoil(x, v, m, .5, steps, force, ref)
    np.testing.assert_allclose(Y, X, atol=1.e-13)
    np.testing.assert_allclose(W, V[idx], atol=1.e-13)
    np.testing.assert_allclose(G, E[idx])
    np.testing.assert_allclose(X[1:]-X[:-1], .5*V[:-1]+.125*np.array(
        [force(q) for q in X[:-1]])/(m[:, None]*FS**2), atol=1.e-13)
    for invalid in ([], [0, 1], [1.5], [True], [[1]]):
        with pytest.raises(ValueError, match="block"):
            split_recoil(x, v, m, .5, invalid, fast, ref)
    with pytest.raises(ValueError, match="forces"):
        split_recoil(x, v, m, .5, steps, fast, lambda q: (1., np.nan))
    with pytest.raises(ValueError, match="energy"):
        split_recoil(x, v, m, .5, steps, fast, lambda q: (np.inf, q))


def test_force_secant_minimum_norm_and_symmetry():
    rng = np.random.default_rng(914)
    s, y, u, v = rng.normal(size=(4, 5, 3))
    masses = np.array([12., 28., 12., 12., 28.])
    change = force_secant_correction(s, y, masses)
    np.testing.assert_allclose(change(s), y, atol=1e-13)
    assert np.sum(v * change(u)) == pytest.approx(np.sum(u * change(v)))

    # Independently solve the symmetric minimum-norm system in an
    # orthonormal basis of symmetric matrices in mass-weighted coordinates.
    root = np.repeat(np.sqrt(masses), 3)
    i, j = np.triu_indices(len(root))
    basis = np.zeros((len(i), len(root), len(root)))
    basis[np.arange(len(i)), i, j] = 1.
    basis += basis.transpose(0, 2, 1).copy()
    basis /= np.linalg.norm(basis, axis=(1, 2))[:, None, None]
    system = (basis @ (root * s.ravel())).T
    coeff, *_ = np.linalg.lstsq(system, y.ravel() / root, rcond=None)
    matrix = np.einsum("n,nij->ij", coeff, basis)
    expected = root * (matrix @ (root * u.ravel()))
    np.testing.assert_allclose(change(u).ravel(), expected, atol=1e-13)
    scaled = force_secant_correction(-.1*s, -.1*y, masses)
    s.fill(0.)
    y.fill(0.)
    np.testing.assert_allclose(change(u), scaled(u), atol=1e-13)


def test_force_secant_relative_mode():
    # A change in a two-atom spring constant with a fixed center of mass.
    s = np.array([[.07, 0., 0.], [-.03, 0., 0.]])
    change = force_secant_correction(s, [[-.2, 0., 0.], [.2, 0., 0.]], [12., 28.])
    np.testing.assert_allclose(change(np.ones_like(s)), 0., atol=1e-14)
    np.testing.assert_allclose(change([[1., 2., 3.], [0., 0., 0.]]),
                               [[-2., 0., 0.], [2., 0., 0.]], atol=1e-14)


def test_force_secant_rejects_bad_probes():
    s = np.ones((2, 3))
    m = [12., 28.]
    for args in [(0*s, s, m), (s, s, [12., 0.]), (s, s, [12., np.inf]),
                 (s[0], s, m), (s, s[0], m), (s, np.nan*s, m), (np.inf*s, s, m)]:
        with pytest.raises(ValueError):
            force_secant_correction(*args)
    change = force_secant_correction(s, s, m)
    for bad in (s.T, s[0], s * np.nan):
        with pytest.raises(ValueError):
            change(bad)


@pytest.mark.parametrize("steps", [1, 37])
def test_displacement_parameter_gradient(steps):
    # Nonlinear coupled oscillators. Unequal masses and a non-symmetric
    # derivative make reversing the Jacobian product observable.
    masses = np.array([12.011, 28.085])
    weights = np.array([[1., .5, 0.], [-.6, 0., .3]])
    p = np.array([7., 3.])
    dt = .8

    def integrate(coefficients):
        x = np.array([[.4, -.3, .1], [-.5, .4, .2]])
        v = np.full_like(x, .01)
        basis, jacobians = [], []
        for j in range(steps):
            basis.append(np.stack((-x, x[::-1]**2), axis=-1))
            jacobians.append(2*coefficients[1]*x)
            v += (.5 if j == 0 else 1.)*dt*(basis[-1] @ coefficients)/(masses[:, None]*FS**2)
            x = x + dt*v
        return np.sum(weights*x), basis, jacobians

    _, features, derivative = integrate(p)
    actual = displacement_parameter_gradient(
        weights, masses, dt, features, lambda j, y: derivative[j]*y[::-1] - p[0]*y)
    for i, direction in enumerate(np.eye(len(p))):
        delta = 1.e-5*direction
        numeric = (integrate(p+delta)[0] - integrate(p-delta)[0])/2.e-5
        assert actual[i] == pytest.approx(numeric, abs=1.e-9)
    with pytest.raises(ValueError):
        displacement_parameter_gradient(weights, masses, dt, features[0], None)


def test_force_includes_changing_assignments():
    # Two distinct preferred geometries. Both the energy and the assignment
    # depend on the position, so averaging just the forces is insufficient.
    targets = np.array([[[-1., 0., .2]], [[.5, 1., -.3]]])
    x = np.array([[.15, .2, .25]])

    def response(point):
        dx = point - targets
        cost = (dx**2).sum(axis=(1, 2)) / 2
        return assignment_response(2*cost + [1., -2.], -2*dx, cost, -dx, sharpness=2.)

    _, f, weights = response(x)
    assert weights.sum() == pytest.approx(1.)
    assert not np.allclose(f, np.sum(weights[:, None, None] * 2*(targets-x), axis=0))
    for dr in np.eye(3):
        step = 1.e-6 * dr
        expected = (response(x-step)[0] - response(x+step)[0]) / 2.e-6
        assert f[0] @ dr == pytest.approx(expected, abs=1.e-8)


def test_assignment_batching_permutation_and_common_offsets():
    rng = np.random.default_rng(36)
    e, f = rng.normal(size=(3, 5)), rng.normal(size=(3, 4, 3, 5))
    q, g = rng.normal(size=3), rng.normal(size=(3, 4, 3))
    p = rng.normal(size=5)
    E, F, w = assignment_response(e, f, q, g, sharpness=1.5)
    order = [2, 0, 1]
    scalar, force, weights = assignment_response(
        e[order] @ p + 7., f[order] @ p, q[order] + 1200., g[order], sharpness=1.5)
    assert scalar == pytest.approx(E @ p + 7.)
    np.testing.assert_allclose(force, F @ p)
    np.testing.assert_allclose(weights, w[order])
    _, average, _ = assignment_response(e, f, q, g, sharpness=0.)
    np.testing.assert_allclose(average, f.mean(axis=0))


def test_work_objective_and_incremental_fit():
    rng = np.random.default_rng(52)
    p = rng.normal(size=4)
    w = np.array([2., 1.])
    gram = np.zeros((5, 5))
    for frames in (8, 13):
        x = rng.normal(size=(frames, 2, 3))
        basis = rng.normal(size=x.shape + (4,))
        f = basis @ p
        h = force_work_gram(x, basis, f, atom_weights=w, work_weight_A2_inv=.25)
        trial = rng.normal(size=4)
        residual = basis @ trial - f
        work = np.zeros((2, 3))
        loss = 0.
        for j in range(frames):
            if j:
                work += (residual[j-1]+residual[j]) * (x[j]-x[j-1]) / 2
            loss += ((residual[j]**2 + .25*work**2) * w[:, None]**2).sum()
        augmented = np.r_[trial, -1.]
        assert augmented @ h @ augmented == pytest.approx(loss)
        gram += h
    np.testing.assert_allclose(np.linalg.solve(gram[:-1, :-1], gram[:-1, -1]), p)
    a = np.column_stack([basis.reshape(-1, 4), f.ravel()])
    np.testing.assert_allclose(force_work_gram(x, basis, f, work_weight_A2_inv=0.), a.T @ a)


@pytest.mark.parametrize("lo, hi", [(0., 0.), (.2, .2), (.03, .32)])
def test_impulse_modes_against_independent_oscillators(lo, hi):
    t = np.array([0., 1., 5., 5.25, 16., 27.])
    impulses = np.random.default_rng(127).normal(size=(len(t), 5))
    modes = impulse_modes(t, lo, hi)
    # Integrate the actual kicked oscillator energies by Gauss quadrature.
    nodes, weights = np.polynomial.legendre.leggauss(24)
    total = 0.
    for node, weight in zip(nodes, weights):
        omega = lo + .5*(node+1)*(hi-lo)
        velocity = impulses[0]
        scaled_position = np.zeros_like(velocity)
        for dt, kick in zip(np.diff(t), impulses[1:]):
            c, s = np.cos(omega*dt), np.sin(omega*dt)
            scaled_position, velocity = (c*scaled_position + s*velocity,
                                         c*velocity - s*scaled_position + kick)
        total += .5*weight*np.sum(scaled_position**2 + velocity**2)
    assert np.sum((modes @ impulses)**2) == pytest.approx(total, rel=1.e-11)
    shifted = impulse_modes(t-7., lo, hi)
    np.testing.assert_allclose(modes.T @ modes, shifted.T @ shifted, atol=1.e-12)
    if hi == 0:
        assert modes.shape == (1, len(t))
        assert total == pytest.approx(np.sum(impulses.sum(axis=0)**2))


def test_impulse_modes_reject_invalid_grids_and_bands():
    for times in ([], [[0., 1.]], [1., 1.], [0., -1.], [0., np.nan]):
        with pytest.raises(ValueError):
            impulse_modes(times, 0., .1)
    for lo, hi in ((-.1, 1.), (1., 0.), (0., np.inf), (np.nan, 1.)):
        with pytest.raises(ValueError):
            impulse_modes([0., 1.], lo, hi)
    with pytest.raises(ValueError):
        impulse_modes([0., 1.e308], 5., 6.)


def test_unsupported_inputs():
    f = np.ones((2, 1, 3))
    for e, g, scale in (([0], f, 1), ([0, 1], f[:, 0], 1), ([0, 1], f, -1),
                        ([0, np.nan], f, 1)):
        with pytest.raises(ValueError):
            assignment_response(e, f, [0, 1], g, sharpness=scale)
    for x, w, scale in ((f[:1], [1], 1), (f, [0], 1), (f, [1, 1], 1), (f, [1], -1),
                        (f*np.nan, [1], 1)):
        with pytest.raises(ValueError):
            force_work_gram(x, f[..., None], f, atom_weights=w, work_weight_A2_inv=scale)


def test_contact_kinetics_two_body_impulse_and_rotation():
    from atomfab_gym.environments.lattice import Lattice

    lat = Lattice()
    x = np.zeros((3, 2, 3))
    x[:, 1] = [[1., 0., 0.], [1., 0., 0.], [0., 1., 0.]]
    x[:, 1, 0] += lat.box[0]
    v = np.zeros_like(x)
    v[1:, 1, 0] = .04
    p, k, impulse, axes = contact_motion(lat, x, v, [12., 28.], [[0, 1], [1, 0]])
    energy = .5 * FS**2 * (12 * 28 / 40) * .04**2
    np.testing.assert_allclose(k, [0., energy, 0.], atol=1.e-13)
    np.testing.assert_allclose(impulse, [energy, 0.], atol=1.e-13)
    np.testing.assert_allclose(axes, [0., -energy], atol=1.e-13)
    np.testing.assert_allclose(p[1, :, 0], [-.028, .012])


def test_contact_motion_shared_atoms_and_velocity_reversal():
    from atomfab_gym.environments.lattice import Lattice

    lat = Lattice()
    rng = np.random.default_rng(712)
    x = rng.normal(size=(8, 4, 3))
    v = rng.normal(size=x.shape)*.02
    m = np.array([12., 28., 12., 12.])
    pairs = [(1, 0), (1, 2), (2, 0)]
    p, k, impulse, axes = contact_motion(lat, x, v, m, pairs)
    np.testing.assert_allclose(p[:, 3], 0.)
    np.testing.assert_allclose(np.einsum("i,tij->tj", m, p), 0., atol=1.e-13)
    np.testing.assert_allclose(.5*FS**2*np.sum(p*p*m[:, None], axis=(1, 2)), k)
    np.testing.assert_allclose(np.diff(k), impulse+axes)
    for i, j in pairs:
        r = lat.delta(x[:, i]-x[:, j])
        np.testing.assert_allclose(np.sum(r*((v-p)[:, i]-(v-p)[:, j]), axis=1),
                                   0., atol=1.e-13)
    q, e, w, a = contact_motion(lat, x[::-1], -v[::-1]+.08, m, pairs[::-1])
    np.testing.assert_allclose(q, -p[::-1], atol=1.e-13)
    np.testing.assert_allclose(e, k[::-1])
    np.testing.assert_allclose(w, -impulse[::-1])
    np.testing.assert_allclose(a, -axes[::-1])


@pytest.mark.parametrize("pairs", [[], [(0, 0)], [(-1, 0)], [(0, 2)], [(0., 1.)]])
def test_invalid_contact_motion(pairs):
    from atomfab_gym.environments.lattice import Lattice

    a = np.zeros((2, 2, 3))
    with pytest.raises(ValueError):
        contact_motion(Lattice(), a, a, [12., 12.], pairs)


def test_processed_split_constant_acceleration_and_cost():
    x = np.array([[0., 0., 0.]])
    v = np.array([[.025, 0., .1]])
    force = np.array([[0., 0., -.8]])
    calls = []

    def reference(q):
        calls.append(q.copy())
        return -np.sum(force*q), force

    for stride in (1, 4, 5):
        calls.clear()
        args = (x, v, [12.], .5, [stride]*4, np.zeros_like, reference)
        path, vel, energy = processed_recoil(*args, audit_nodes=[4, 0, 2])
        assert len(calls) == (5 if stride == 1 else 8 + 3*3)
        t = .5*np.arange(len(path))[:, None, None]
        a = force/(12*FS**2)
        np.testing.assert_allclose(path, x + v*t + .5*a*t*t, atol=1.e-13)
        np.testing.assert_allclose(vel, v + a*t[[4*stride, 0, 2*stride]])
        np.testing.assert_allclose(energy, np.full(3, .5*12*FS**2*np.sum(v**2)))
        calls.clear()
        same, w, e = processed_recoil(*args)
        assert len(calls) == (5 if stride == 1 else 8)
        np.testing.assert_array_equal(path, same)
        assert w.shape == (0, 1, 3) and e.shape == (0,)


def test_processed_split_small_oscillatory_residual():
    def force(x):
        return -12.*x

    def ref(x):
        return 6.25*np.sum(x*x), -12.5*x

    args = (np.array([[1., 0., 0.]]), np.array([[.02, 0., 0.]]), [12.], .5)
    dense = split_recoil(*args, [1]*128, force, ref)
    raw = split_recoil(*args, [8]*16, force, ref)
    corrected = processed_recoil(*args, [8]*16, force, ref, audit_nodes=range(17))
    for i, truth in enumerate([dense[0], dense[1][::8], dense[2][::8]]):
        assert np.max(abs(corrected[i]-truth)) < np.max(abs(raw[i]-truth))


def test_processed_split_requires_fixed_grid_and_valid_probes():
    args = (np.zeros((1, 3)), np.ones((1, 3)), [12.], .5)
    for blocks, options in [([1, 2], {}), ([2], dict(audit_nodes=[-1])),
                            ([2], dict(audit_nodes=[2])), ([2], dict(audit_nodes=[.5])),
                            ([2], dict(derivative_fs=0.))]:
        with pytest.raises(ValueError):
            processed_recoil(*args, blocks, None, None, **options)
