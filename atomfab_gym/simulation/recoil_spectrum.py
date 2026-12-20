"""Inverse launch coordinates for offline, single-collision sensitivity studies.

These are kinematics and measures, never a classifier or a transition table.
Use a continuous preparation density, not a finite collection of fixed phases.
"""
from typing import NamedTuple

import numpy as np

from atomfab_gym.physics.beam_model import ELECTRON_REST_EV, LIGHT_SPEED_A_FS, U_REST_EV
from atomfab_gym.physics.probe import ElasticCollisions, unit_axis


class InverseLaunch(NamedTuple):
    velocity: np.ndarray  # pre-impact velocity of struck atom, Å/fs
    kick: np.ndarray  # lab Δv magnitude in Å/fs, along the supplied direction
    x: np.ndarray  # sin²(θ_CM/2)
    jacobian: np.ndarray  # volume change of the velocity map at fixed lab direction
    density: np.ndarray  # effective differential cross section per lab recoil sr, Å²/sr


def inverse_launch(beam_keV, mass_u, number, post, direction, *, fraction=0., axis=(0, 0, 1)):
    """Pull post-impact velocities back to a moving target for one beam energy.

    Pass batches of (N, 3) struck-atom velocities in Å/fs and unit lab recoil
    directions. Rows may broadcast. For free COM use absolute velocities and
    fraction=0. For a zero-total-momentum preparation use post velocities
    relative to the new COM and fraction = struck mass / system mass. The
    latter is meaningful only for boost-invariant dynamics and observables.

    Backward or tangent directions with no positive kick are rejected.
    Apply CM angle cuts to *x* afterwards. Divide density by jacobian and
    multiply by the appropriate joint preparation density to integrate in
    post-impact coordinates. Includes relative flux and angular Jacobian.
    """
    post, direction = map(lambda a: np.atleast_2d(np.asarray(a, float)), (post, direction))
    if (post.ndim != 2 or direction.ndim != 2 or post.shape[1] != 3 or direction.shape[1] != 3
            or not post.size or not direction.size or not np.isfinite(post).all()
            or not np.allclose(np.linalg.norm(direction, axis=1), 1., atol=1e-12, rtol=0)):
        raise ValueError("Expected finite velocity triples and unit recoil directions")
    post, direction = np.broadcast_arrays(post, direction)
    if (not np.isfinite([beam_keV, mass_u, number, fraction]).all() or beam_keV <= 0
            or mass_u <= 0 or number <= 0 or number != int(number) or not 0 <= fraction < 1):
        raise ValueError("Invalid beam, target or mass fraction")
    c = LIGHT_SPEED_A_FS
    mass = mass_u * U_REST_EV
    energy = ELECTRON_REST_EV + 1000 * beam_keV
    momentum = np.sqrt(1000 * beam_keV * (energy + ELECTRON_REST_EV))
    # At fixed lab direction s, the CM recoil is parallel to B^{-1}s
    # for spatial boost B. Its squared norm factor is D = 1 - (b.s)^2.
    # Only the incoming velocity component z parallel to s needs solving.
    axis = unit_axis(axis)
    p = momentum * (direction @ axis)
    y = np.sum(post * direction, axis=1)
    transverse = post - y[:, None] * direction
    beta2 = np.sum((transverse / c)**2, axis=1)
    z = y.copy()
    for _ in range(8):
        speed2 = beta2 + (z / c)**2
        if np.any(speed2 >= 1e-4):
            raise ValueError("Outside nonrelativistic MD velocity range (<0.01 c)")
        gamma = 1 / np.sqrt(1 - speed2)
        r = mass * gamma / (energy + mass * gamma)
        b = (p + mass * gamma * z / c) / (energy + mass * gamma)
        db = r * (1 / c + (z / c - b) * gamma**2 * z / c**2)
        D = 1 - b*b
        kick = 2 * c / mass * (p - energy*b) / D
        slope = db * (2*b*kick - 2*c*energy/mass) / D
        jac = 1 + (1 - fraction) * slope
        if not np.all(jac > 0):
            raise ValueError("Singular launch map")
        residual = z + (1 - fraction) * kick - y
        if np.all(abs(residual) < 1e-14):
            break
        z -= residual / jac
    else:
        raise ValueError("Launch inversion did not converge")
    if not np.all(kick > 0):
        raise ValueError("No positive recoil in requested direction")
    velocity = transverse + z[:, None] * direction
    law = ElasticCollisions(beam_keV, axis, np.full(len(z), mass_u), np.full(len(z), number), velocity)
    boost = (momentum * axis + (mass * gamma)[:, None] * law.atom_beta) / (energy + mass * gamma)[:, None]
    cos = (p - energy*b) / (law.cm_p * np.sqrt(D))
    if not np.all((cos > 0) & (cos <= 1 + 1e-12)):
        raise ValueError("Degenerate CM scattering angle")
    cos = np.minimum(cos, 1.)
    x = cos**2
    solid = cos * np.sqrt(1 - np.sum(boost**2, axis=1)) / (np.pi * D**1.5)
    density = solid * law.scale * (1 - law.beta2*x + law.a*cos*(1 - cos)) / (x + law.screen)**2
    return InverseLaunch(velocity, kick, x, jac, density)


def conditional_velocity(factor, velocity, shift):
    """Mean and covariance of velocity along a specified linear subspace.

    The zero-mean Gaussian velocity is factor @ N(0,I) in flattened units.
    Given the complementary coordinates, write v = velocity + shift @ u.
    Returns the conditional mean and covariance of u. Columns of shift
    must be independent and in the support of the preparation. This works
    with projected harmonic modes, including a zero total momentum constraint.
    """
    H = np.asarray(factor, float)
    v = np.asarray(velocity, float)
    L = np.asarray(shift, float)
    if (v.ndim != 1 or H.ndim != 2 or L.ndim != 2 or len(v) != len(H) or len(v) != len(L)
            or not H.size or not L.size or not all(np.isfinite(a).all() for a in (H, v, L))):
        raise ValueError("Expected finite mode matrix, flat velocity and shift columns")
    values = np.column_stack((v, L))
    coords = np.linalg.lstsq(H, values, rcond=None)[0]
    if not np.allclose(H @ coords, values, atol=1e-12, rtol=1e-10):
        raise ValueError("Velocity or shift outside Gaussian support")
    h = coords[:, 1:]
    if np.linalg.matrix_rank(h) != h.shape[1]:
        raise ValueError("Dependent shifts")
    cov = np.linalg.inv(h.T @ h)
    return -cov @ (h.T @ coords[:, 0]), cov


def phase_response(position_gradient, velocity_gradient, position_factor, velocity_factor,
                   *, fixed_atoms=()):
    """Pull an observable back to harmonic preparation coordinates.

    The gradients of a scalar with respect to initial position and velocity
    have shape (atoms, 3). Each factor (atoms, 3, modes) maps an independent
    standard Gaussian vector to positions in Å or velocities in Å/fs.
    Include thermal amplitudes in the factors. Translation modes may be absent.

    Return two vectors in standard Gaussian coordinates. Project out changes
    to the listed atoms' initial positions AND velocities. The sum of squared
    norms is the conditional variance of the linearized observable. For a
    nonzero response, reflecting the concatenated Gaussian coordinates along
    this direction preserves their law and the specified Cartesian data.
    This does not preserve each realization's energy. Hold the struck atom
    fixed to reuse a velocity-dependent impulse with the same random angles.

    This is a local sensitivity calculation. Neither the magnitude nor the
    sign of a finite change of the nonlinear observable is guaranteed.
    """
    gx, gv = np.asarray(position_gradient, float), np.asarray(velocity_gradient, float)
    if (gx.ndim != 2 or gx.shape[1] != 3 or not len(gx) or gv.shape != gx.shape
            or not np.isfinite(gx).all() or not np.isfinite(gv).all()):
        raise ValueError("Expected finite matching (atoms, 3) gradients")
    fixed = np.asarray(fixed_atoms)
    if (fixed.ndim != 1 or (fixed.size and fixed.dtype.kind not in "iu")
            or np.any(fixed < 0) or np.any(fixed >= len(gx))):
        raise ValueError("Expected a sequence of fixed atom indices")

    def project(g, factor):
        factor = np.asarray(factor, float)
        if (factor.ndim != 3 or factor.shape[:2] != g.shape or not factor.shape[2]
                or not np.isfinite(factor).all()):
            raise ValueError("Expected a finite (atoms, 3, modes) factor")
        response = g.ravel() @ factor.reshape(g.size, -1)
        if fixed.size:
            # Work in the Gaussian metric. Projecting Cartesian vectors would
            # generally change the conditional law of the surrounding sheet.
            basis = factor[fixed].reshape(-1, factor.shape[2]).T
            response -= basis @ np.linalg.lstsq(basis, response, rcond=None)[0]
        return response

    return project(gx, position_factor), project(gv, velocity_factor)
