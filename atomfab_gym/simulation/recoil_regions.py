"""Integrate a hypothesized recoil region without sampling collision directions.

The input describes a *kinematic* region, not a verified reaction. No event
probabilities, energy thresholds or force models are supplied by this module.
"""
import itertools
from functools import lru_cache

import numpy as np
from scipy.optimize import brentq
from scipy.special import roots_legendre

from atomfab_gym.physics.beam_model import LIGHT_SPEED_A_FS, U_REST_EV
from atomfab_gym.physics.units import FS


@lru_cache(maxsize=8)
def _rule(order):
    return roots_legendre(order)


def _circles(law, atom, normals, thresholds, xmin):
    # y = (2 sqrt(x(1-x)) cos(phi), 2 sqrt(x(1-x)) sin(phi), 2x-1).
    # The boost in ElasticCollisions.impulse is linear in CM momentum, hence
    # delta_v = (M y + pole)/2, including for a moving target nucleus.
    pole = law.impulse(atom, 1., 0.)
    mat = np.column_stack([2 * law.impulse(atom, .5, phi) - pole
                           for phi in (0., np.pi/2)] + [pole])
    rows = normals @ mat
    length = np.linalg.norm(rows, axis=1)
    if not (length > 0).all():
        raise ValueError("Each recoil plane needs a nonzero normal")
    cuts = (2 * thresholds - rows[:, 2]) / length
    # Keep just the strongest of coincident parallel caps. Opposite normals
    # are distinct constraints, e.g. a finite reaction window.
    caps = [(np.array([0., 0., 1.]), 2*xmin - 1)]
    for n, cut in zip(rows / length[:, None], cuts):
        if cut >= 1:
            return []
        if cut <= -1:
            continue
        for i, (other, limit) in enumerate(caps):
            if np.linalg.norm(n - other) < 1e-14:
                if cut > limit:
                    caps[i] = (n, cut)
                break
        else:
            caps.append((n, cut))
    return caps


def _arcs(n, h, others, xmin):
    """Intervals on n.y = h inside all the other caps, oriented with interior left."""
    u = np.cross(n, np.eye(3)[np.argmin(abs(n))])
    u *= np.sqrt((1-h)*(1+h)) / np.linalg.norm(u)
    v = np.cross(n, u)
    center = n*h
    ends = [0., 2*np.pi]
    # At small scattering angles the screened tail changes rapidly near
    # the south pole. Split geometrically about the circle's closest point.
    if xmin < .25 and (u[2] or v[2]):
        closest = np.arctan2(-v[2], -u[2])
        width = 2*np.sqrt(xmin)
        ends.append(closest % (2*np.pi))
        while width < np.pi:
            ends.extend(((closest-width) % (2*np.pi), (closest+width) % (2*np.pi)))
            width *= 2
    for other, limit in others:
        if np.linalg.norm(n + other) < 1e-14:
            if h >= -limit:
                return
            continue
        a, b = u @ other, v @ other
        amplitude = np.hypot(a, b)
        offset = limit - center @ other
        if offset >= amplitude:
            return
        if offset > -amplitude:
            phase = np.arctan2(b, a)
            angle = np.arccos(offset / amplitude)
            ends.extend(((phase-angle) % (2*np.pi), (phase+angle) % (2*np.pi)))
    ends.sort()
    for lo, hi in itertools.pairwise(ends):
        mid = (lo+hi)/2
        y = center + u*np.cos(mid) + v*np.sin(mid)
        if hi > lo and all(y @ other >= limit for other, limit in others):
            yield lo, hi, u[2], v[2]


def region_cross_section(law, atom, normals, thresholds, xmin, *, order=32):
    """Effective Å² per atom for all inequalities normals @ delta_v >= thresholds.

    Pass an ElasticCollisions instance, atom index, (m, 3) lab-frame normals,
    (m,) thresholds and the law's x = sin²(theta_CM/2) lower cutoff. The
    impulse delta_v is in Å/fs. For post-impact velocity constraints, subtract
    the projection of the initial velocity from each threshold. Use disjoint
    regions when summing contributions. Cutoff-excluded events remain unknown.

    Circle intersections are analytic. Gauss-Legendre quadrature integrates
    each retained arc. Check convergence by increasing order, particularly at
    small cutoffs or for nearly cancelling boundaries. This is not a measure
    of uncertainty in the physical reaction boundary.
    """
    normals, thresholds = np.asarray(normals, float), np.asarray(thresholds, float)
    if (thresholds.ndim != 1 or normals.shape != (thresholds.size, 3)
            or not np.isfinite(normals).all() or not np.isfinite(thresholds).all()):
        raise ValueError("Expected finite (m, 3) normals and (m,) thresholds")
    if not 0 < xmin <= 1 or not isinstance(order, (int, np.integer)) or order < 2:
        raise ValueError("Require 0 < xmin <= 1 and quadrature order >= 2")
    if not isinstance(atom, (int, np.integer)) or not 0 <= atom < len(law.mass_eV):
        raise ValueError("Invalid atom index")
    caps = _circles(law, atom, normals, thresholds, xmin)
    if not caps or xmin == 1:
        return 0.
    nodes, weights = _rule(order)
    # Stokes' theorem: S(x) dphi / (2 pi) integrates to the screened cross
    # section inside the contour, where S(x) is the existing tail integral.
    # On a circle, dy/dt = n cross y and dphi/dt = (n_z - h y_z)/(1-y_z²).
    total = 0.
    for i, (n, h) in enumerate(caps):
        for lo, hi, uz, vz in _arcs(n, h, caps[:i] + caps[i+1:], xmin):
            if uz == vz == 0.:
                total += (hi-lo) * n[2] * law.cross_section((1+n[2]*h)/2, atom=atom)
                continue
            t = (lo+hi)/2 + nodes*((hi-lo)/2)
            z = n[2]*h + uz*np.cos(t) + vz*np.sin(t)
            x = np.clip((1+z)/2, xmin, np.nextafter(1., 0.))
            tail = law.cross_section(x, atom=atom)
            total += (hi-lo)/2 * (weights @ (tail * (n[2]-h*z) / (4*x*(1-x))))
    return float(total / (2*np.pi))


def work_patch_bounds(law, atom, velocity_xy, work_eV, xmin, *, order=32):
    """Lower, upper and total cross sections (Å²) on one velocity triangle.

    At three post-impact (vx, vy) vertices in Å/fs, specify nonnegative
    thresholds on axial kinetic energy. Interpolate the energy affinely
    inside the triangle. Count positive vz above the resulting threshold.
    The total includes the entire triangle, even below threshold.

    The bounds concern only this interpolation, up to numerical quadrature.
    Use disjoint triangles, track uncovered mass, and refine each triangle
    by adding edge midpoints with the interpolated energies. Physical model
    uncertainty is separate. No reaction or endpoint semantics are implied.
    """
    xy, w = np.asarray(velocity_xy, float), np.asarray(work_eV, float)
    if (xy.shape != (3, 2) or w.shape != (3,) or not np.isfinite(xy).all()
            or not np.isfinite(w).all() or (w < 0).any()):
        raise ValueError("Require three finite transverse velocities and nonnegative energies")
    if not isinstance(atom, (int, np.integer)) or not 0 <= atom < len(law.mass_eV):
        raise ValueError("Invalid atom index")
    try:
        # [vx, vy, 1] @ basis gives the three nonnegative barycentric weights.
        basis = np.linalg.inv(np.column_stack((xy, np.ones(3))))
    except np.linalg.LinAlgError as exc:
        raise ValueError("The three velocities must span a triangle") from exc
    normals = basis.T.copy()
    normals[:, 2] = 0.
    initial = law.atom_beta[atom] * LIGHT_SPEED_A_FS
    cuts = -basis[2] - normals @ initial
    area = region_cross_section(law, atom, normals, cuts, xmin, order=order)
    if area == 0:
        return 0., 0., 0.

    def above(speeds):
        a, b, c = basis @ speeds
        plane = np.array([-a, -b, 1.])
        return region_cross_section(law, atom, np.vstack([normals, plane]),
                                    np.r_[cuts, c - plane @ initial], xmin, order=order)

    # Concavity of sqrt: the chord underestimates the speed threshold,
    # while the tangent at the midpoint speed overestimates it.
    speed = np.sqrt(2*w / (law.mass_eV[atom] / U_REST_EV)) / FS
    middle = (speed.max() + speed.min()) / 2
    tangent = (speed**2 + middle**2) / (2*middle) if middle else speed
    return above(tangent), above(speed), area


def sample_region_angles(law, atom, normals, thresholds, xmin, rng, *, order=32):
    """Draw (x, phi) from the screened law conditional on a recoil region.

    Intended for offline quantum validation, including tiny angular patches.
    The conditional tail in x is the region integral with a raised cutoff.
    At fixed x the azimuth is uniform in the surviving arcs. Inverse sampling
    inherits the quadrature tolerance. Include the complement in any audit
    that should detect a missed mechanism, and retain each stratum's mass.
    """
    def tail(x):
        return region_cross_section(law, atom, normals, thresholds, x, order=order)

    area = tail(xmin)
    if area <= 0:
        raise ValueError("No positive scattering mass in the requested region")
    target = area * rng.random()
    if not 0 < target < area:
        raise ArithmeticError("Cannot invert an endpoint of the angular distribution")
    x = brentq(lambda t: tail(t) - target, xmin, 1., xtol=1e-15)
    caps = _circles(law, atom, np.asarray(normals, float), np.asarray(thresholds, float), xmin)
    # With the north pole as axis, _arcs uses +y as its zero of azimuth.
    intervals = [(lo, hi) for lo, hi, *_ in _arcs(np.array([0., 0., 1.]), 2*x-1, caps, xmin)]
    total = sum(hi-lo for lo, hi in intervals)
    draw = total * rng.random()
    for lo, hi in intervals:
        if draw < hi-lo:
            return x, (np.pi/2 + lo + draw) % (2*np.pi)
        draw -= hi-lo
    raise ArithmeticError("No surviving azimuth at the inverted latitude. Check quadrature order.")


def force_response(defect, masses_u, dt_fs, force_product, *, velocity_shift=None):
    """Propagate a force discrepancy or velocity change along a Verlet path.

    Supply the alternative minus reference forces at the *same* positions,
    including both endpoints, in eV/Å with shape (frames, atoms, 3).
    force_product(j, d) applies the reference force Jacobian at frame j to
    d in Å. It can use directional differences without storing a Hessian.

    With a Jacobian, return first-order changes in position (Å), velocity
    (Å/fs) and force (eV/Å) at all frames. Initial positions are identical.
    Optionally supply an initial velocity change (atoms, 3) in Å/fs.

    To study a finite change of velocity about a nominal path q, use zero
    defect and force_product(j, d) = F(q[j]+d) - F(q[j]). This gives the
    exact discrete difference if q follows Verlet with that same force
    and timestep. A different or subsampled center makes it an estimate.
    Use fixed steps with position-dependent forces only. This sensitivity
    diagnostic does not bound nonlinear or interpolation errors.
    """
    residual = np.asarray(defect, float)
    m = np.asarray(masses_u, float)
    if (residual.ndim != 3 or residual.shape[0] < 2 or residual.shape[1:] != (m.size, 3)
            or not np.isfinite(residual).all()):
        raise ValueError("Need finite force differences at two or more frames")
    if (m.ndim != 1 or not m.size or not np.isfinite(m).all() or not (m > 0).all()
            or np.ndim(dt_fs) or not np.isfinite(dt_fs) or dt_fs <= 0):
        raise ValueError("Require positive finite masses and timestep")
    dx = np.zeros_like(residual)
    dv = np.zeros_like(residual)
    if velocity_shift is not None:
        shift = np.asarray(velocity_shift, float)
        if shift.shape != dv[0].shape or not np.isfinite(shift).all():
            raise ValueError("Expected a finite velocity change per atom")
        dv[0] = shift
    df = residual.copy()
    kick = .5 * dt_fs / (m[:, None] * FS**2)
    for j in range(1, len(df)):
        half = dv[j-1] + kick * df[j-1]
        dx[j] = dx[j-1] + dt_fs * half
        change = np.asarray(force_product(j, dx[j]), float)
        if change.shape != dx[j].shape or not np.isfinite(change).all():
            raise ValueError(f"Invalid force derivative at frame {j}")
        df[j] += change
        dv[j] = half + kick * df[j]
    return dx, dv, df


def displacement_gradient(weights, masses_u, dt_fs, steps, force_product):
    """Pull a displacement observable back to the start of velocity Verlet.

    Return derivatives of sum(weights * (x[steps] - x[0])) with respect to
    x[0] and v[0]. Each (atoms, 3) array uses Å and fs. force_product(j, d)
    returns the transposed force Jacobian at frame j applied to d. For
    conservative forces use a directional derivative of the forces (eV/Å)
    along d, without building a Hessian. This requires one product per frame.

    Use an uninterrupted, fixed-step Hamiltonian segment in unwrapped
    coordinates. The gradient is local. A plane at a trajectory far from a
    reaction boundary need not approximate that boundary.
    """
    w = np.asarray(weights, float)
    m = np.asarray(masses_u, float)
    if (w.shape != (m.size, 3) or m.ndim != 1 or m.size == 0 or not (m > 0).all()
            or not np.isfinite(w).all() or not np.isfinite(m).all()):
        raise ValueError("Require finite weights (atoms, 3) and positive masses (atoms,)")
    if (not isinstance(steps, (int, np.integer)) or steps < 1
            or not np.isfinite(dt_fs) or dt_fs <= 0):
        raise ValueError("Require positive timestep and integer number of steps")
    factor = (dt_fs/FS)**2 / m[:, None]
    following, current = np.zeros_like(w), w
    for j in range(steps-1, -1, -1):
        correction = np.asarray(force_product(j, factor*current), float)
        if correction.shape != w.shape or not np.isfinite(correction).all():
            raise ValueError(f"Invalid force derivative at frame {j}")
        if j:
            following, current = current, 2*current - following + correction
        else:
            # Only half a kick precedes the first drift. Subtract w because
            # the measured displacement also depends directly on x[0].
            return current - following + .5*correction - w, dt_fs*current
