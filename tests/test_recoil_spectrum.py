"""Check the inverse measure against forward collisions, including thermal motion."""
import numpy as np
import pytest
from scipy.special import roots_legendre

from atomfab_gym.physics.probe import ElasticCollisions
from atomfab_gym.simulation.recoil_spectrum import conditional_velocity, inverse_launch


def test_moving_angular_and_velocity_jacobians():
    v = np.array([.014, -.007, .011])
    axis = [.1, .2, 1.]
    law = ElasticCollisions(55., axis, np.array([12.011]), np.array([6]), v[None])
    x, phi, f = .77, 1.15, .02

    def direction(x, phi):
        delta = law.impulse(0, x, phi)
        return delta / np.linalg.norm(delta)

    s = direction(x, phi)
    post = v + (1 - f) * law.impulse(0, x, phi)

    def reverse(p):
        return inverse_launch(55., 12.011, 6, p, s, fraction=f, axis=axis)

    result = reverse(post)
    np.testing.assert_allclose(result.velocity[0], v, atol=1.e-14)
    np.testing.assert_allclose(result.x, x, atol=1.e-14)
    h = 1.e-5
    tx = (direction(x+h, phi) - direction(x-h, phi)) / (2*h)
    tp = (direction(x, phi+h) - direction(x, phi-h)) / (2*h)
    area = np.linalg.norm(np.cross(tx, tp))
    derivative = (law.cross_section(x-h) - law.cross_section(x+h)) / (2*h)
    np.testing.assert_allclose(result.density * area * 2*np.pi, derivative, rtol=1.e-8)
    perturb = h * np.eye(3)
    det = np.linalg.det((reverse(post+perturb).velocity - reverse(post-perturb).velocity) / (2*h))
    np.testing.assert_allclose(det * result.jacobian, 1., rtol=1.e-9)


@pytest.mark.parametrize('mass,number', [(12.011, 6), (28.085, 14)])
def test_fixed_target_integrated_lab_density(mass, number):
    law = ElasticCollisions(80., [0, 0, 1], np.array([mass]), np.array([number]), np.zeros((1, 3)))
    xmin = .37
    pole = law.impulse(0, xmin, 0.)
    lo = pole[2] / np.linalg.norm(pole)
    z, weights = roots_legendre(32)
    mu = (lo + 1 + (1-lo)*z) / 2
    directions = np.stack([np.zeros_like(z), np.sqrt(1-mu**2), mu], axis=1)
    # Stationary target scattering is axially symmetric. Obtain the forward
    # impulse from the CM polar cosine implied by the lab recoil cosine.
    b = law.electron_p / (law.electron_E + law.mass_eV[0])
    x = mu**2 * (1 - b*b) / (1 - (mu*b)**2)
    post = np.array([law.impulse(0, u, np.pi) for u in x])
    result = inverse_launch(80., mass, number, post, directions)
    np.testing.assert_allclose(result.velocity, 0., atol=1.e-13)
    np.testing.assert_allclose(np.pi*(1-lo)*(weights @ result.density),
                               law.cross_section(xmin)[0], rtol=1.e-12)


def test_projected_modes_and_conditional_shift():
    rng = np.random.default_rng(155)
    h = rng.normal(size=(9, 6))
    z = rng.normal(size=6)
    basis = rng.normal(size=(6, 3))
    mean, cov = conditional_velocity(h, h @ z, h @ basis)
    delta = rng.normal(size=3)
    log_ratio = -.5 * (np.linalg.norm(z + basis @ delta)**2 - np.linalg.norm(z)**2)
    assert log_ratio == pytest.approx((mean - .5*delta) @ np.linalg.solve(cov, delta))
    with pytest.raises(ValueError, match="support"):
        conditional_velocity(h, h @ z, np.eye(9, 3))
    with pytest.raises(ValueError, match="Dependent"):
        conditional_velocity(h, h @ z, np.zeros((9, 1)))


def test_reject_unsupported_launch():
    for s in ([0, 0, -1], [0, 0, 0], [0, 2, 1]):
        with pytest.raises(ValueError):
            inverse_launch(60., 12., 6, [.01, 0, .1], s)
    with pytest.raises(ValueError):
        inverse_launch(60., 12., 6, [0, 0, 31.], [0, 0, 1])


def test_conditional_phase_reflection_and_variance():
    from atomfab_gym.simulation.recoil_spectrum import phase_response

    rng = np.random.default_rng(84)
    x = rng.normal(size=(5, 3, 11))
    v = rng.normal(size=(5, 3, 8))
    # Deliberately redundant constraints and different mode counts.
    x[2, 2] = x[0, 1]
    v[2, 1] = 0
    g, h = rng.normal(size=(2, 5, 3))
    a, b = phase_response(g, h, x, v, fixed_atoms=[0, 2])
    direction = np.r_[a, b]
    z = rng.normal(size=len(direction))
    flipped = z - 2 * direction * ((direction @ z) / (direction @ direction))
    assert flipped @ flipped == pytest.approx(z @ z)
    assert flipped @ direction == pytest.approx(-z @ direction)
    dx, dv = x @ (flipped-z)[:11], v @ (flipped-z)[11:]
    np.testing.assert_allclose([dx[[0, 2]], dv[[0, 2]]], 0, atol=2e-13)
    assert np.sum(dx*g + dv*h) == pytest.approx((flipped-z) @ direction)
    for factor, gradient, projected in [(x, g, a), (v, h, b)]:
        flat = factor.reshape(15, -1)
        cov = flat @ flat.T
        ids = [0, 1, 2, 6, 7, 8]
        conditional = cov - cov[:, ids] @ np.linalg.pinv(cov[np.ix_(ids, ids)]) @ cov[ids]
        assert projected @ projected == pytest.approx(gradient.ravel() @ conditional @ gradient.ravel())


def test_phase_response_special_cases():
    from atomfab_gym.simulation.recoil_spectrum import phase_response

    g = np.arange(12.).reshape(4, 3)
    basis = np.eye(12).reshape(4, 3, 12)
    a, b = phase_response(g, -g, basis, basis)
    np.testing.assert_array_equal(a, g.ravel())
    np.testing.assert_array_equal(b, -g.ravel())
    np.testing.assert_allclose(phase_response(g, g, basis, basis, fixed_atoms=range(4)), 0)
    for bad in [[4], [-1], [True], [1.5], [[0]]]:
        with pytest.raises(ValueError, match="indices"):
            phase_response(g, g, basis, basis, fixed_atoms=bad)
    with pytest.raises(ValueError, match="gradients"):
        phase_response(g, g[:-1], basis, basis)
    with pytest.raises(ValueError, match="factor"):
        phase_response(g, g, basis*np.nan, basis)
