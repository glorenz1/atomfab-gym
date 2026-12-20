"""Experimental inverse response for the first outward flight of a recoil.

No atomistic model, exchange rule or fitted probability is included. In
particular, reaching the end of a probe does not establish ejection.
"""
import numpy as np
from scipy.interpolate import CubicHermiteSpline, CubicSpline, PPoly
from scipy.optimize import brentq

from atomfab_gym.physics.units import FS


def section_margin(masses_u, velocity, force, gradient, gradient_rate, *,
                   energy_cost, projected_force, projected_velocity):
    """Return a reaction coordinate's kinetic margin (eV) and drift (eV/fs).

    For configuration X, let q(X) be a smooth scalar coordinate and P(X)
    a differentiable map onto the chosen section, e.g. q = 0. Supply the
    gradient of q and its time derivative along the actual velocity, both
    at X. For a Cartesian coordinate the gradient rate is zero. Supply
    U(P(X)) - U(X) in eV as energy_cost, using the same potential for
    both force evaluations. projected_velocity must be dP(X)/dt. It is
    generally different from removing the current motion along q.

    Use (atoms, 3) arrays, Å, fs, eV/Å and one mass in u per atom.
    The margin is the kinetic energy along the mass-weighted gradient
    minus energy_cost. Its drift assumes conservative Newtonian motion.
    Neither the sign nor its derivative determines passage or a product.
    """
    masses = np.asarray(masses_u, float)
    arrays = np.asarray([velocity, force, gradient, gradient_rate,
                         projected_force, projected_velocity], float)
    if (masses.ndim != 1 or not masses.size or arrays.shape != (6, masses.size, 3)
            or not np.isfinite(arrays).all() or not np.isfinite(masses).all()
            or np.any(masses <= 0) or np.ndim(energy_cost) or not np.isfinite(energy_cost)):
        raise ValueError("Expected positive masses, matching Cartesian arrays and finite energy")
    v, f, n, dn, fp, vp = arrays
    normal = n / (masses[:, None] * FS**2)
    inverse_mass = np.sum(n * normal)
    if not np.isfinite(inverse_mass) or inverse_mass <= 0:
        raise ValueError("Require a nonzero mass-weighted gradient")
    speed = np.sum(n * v)
    momentum = speed / inverse_mass
    tangent = v - momentum * normal
    # dK/dt includes rotation of the normal in mass-weighted coordinates.
    drift = np.sum(fp * vp + (momentum * dn - f) * tangent)
    return float(.5 * momentum * speed - energy_cost), float(drift)


class AxialResponse:
    """Approximate axial kinetic work from one curved probe and static corrections.

    All scans move the same atom along the same positive axis. Supply its
    projected force in eV/Å along the cheap curved path. At matched frozen
    geometries supply high minus low energies (eV) and high minus low axial
    forces (eV/Å). Energy zeros can differ between methods. Heights are
    increases in the axial coordinate in Å, starting at zero.

    The approximation transfers the difference between frozen and moving
    surroundings across electronic methods and uses the same work at every
    incident speed. Test both assumptions on separate trajectories. It omits
    angle and phase dependence, return dynamics and product verification.
    """

    def __init__(self, mass_u, ray_A, ray_force, static_A, energy_difference, force_difference):
        h, s = np.asarray(ray_A, float), np.asarray(static_A, float)
        e, f = np.asarray(energy_difference, float), np.asarray(force_difference, float)
        if (h.ndim != 1 or s.ndim != 1 or min(len(h), len(s)) < 2 or
                h[0] != 0 or s[0] != 0 or h[-1] != s[-1] or
                np.shape(ray_force) != h.shape or e.shape != s.shape or f.shape != s.shape):
            raise ValueError("Expected two scalar scans from zero to a common height")
        if not np.isfinite(mass_u) or mass_u <= 0:
            raise ValueError("Require a positive mass in u")
        self._kinetic = .5 * mass_u * FS**2
        base = CubicSpline(h, -np.asarray(ray_force, float), extrapolate=False).antiderivative()
        delta = CubicHermiteSpline(s, e-e[0], -f, extrapolate=False)
        # W = -integral(F_ray dh) + delta_U_static. Combine the polynomials
        # on the union of their knots so all intermediate extrema are available.
        knots = np.union1d(h, s)
        x = knots[:-1]
        c = [(base(x, i) + delta(x, i))/factorial
             for i, factorial in enumerate((1., 1., 2., 6., 24.))]
        self._work = PPoly(c[::-1], knots, extrapolate=False)
        roots = self._work.derivative().roots(extrapolate=False)
        roots = roots[np.isfinite(roots)]
        self._grid = np.union1d(knots, roots)
        self._peak = np.maximum.accumulate(self._work(self._grid))
        # Converting the exact barrier to velocity and back can round in
        # either direction. Do not turn that ambiguity into a finite flight.
        stationary = self._work(roots)
        self._barriers = stationary[stationary == self._peak[np.searchsorted(self._grid, roots)]]

    def work(self, height_A):
        """Axial energy loss (eV) on the outward branch only."""
        h = np.asarray(height_A, float)
        if not np.isfinite(h).all() or np.any(h < 0) or np.any(h > self._grid[-1]):
            raise ValueError("Height outside the probed interval")
        return self._work(h)

    def required_speed(self, height_A):
        """Threshold post-impact axial velocity (Å/fs) to reach each height.

        The highest intermediate barrier controls passage. Use velocities
        strictly above the threshold. This test imposes no time limit.
        """
        end = self.work(height_A)
        index = np.searchsorted(self._grid, height_A, side="right") - 1
        return np.sqrt(np.maximum(end, self._peak[index]) / self._kinetic)

    def excursion(self, speed_A_fs, *, panels=256):
        """Return rise (Å), elapsed time (fs) and whether a turn was reached.

        Stop at the first root or the final probe height. Compare panel
        counts near barriers. Exact stationary turns require separate study.
        """
        if (not np.isfinite(speed_A_fs) or speed_A_fs <= 0 or
                not isinstance(panels, (int, np.integer)) or panels < 1):
            raise ValueError("Require a positive axial speed and integer panel count")
        energy = self._kinetic * speed_A_fs**2
        if np.any(abs(energy - self._barriers) <= 16*np.spacing(energy)):
            raise ArithmeticError("Unresolved speed at a stationary barrier")
        i = np.searchsorted(self._peak, energy)
        turn = bool(i < len(self._grid))
        if turn:
            top = brentq(lambda h: self._work(h)-energy, self._grid[i-1], self._grid[i])
            if self._work(top, 1) <= 0:
                raise ArithmeticError("Degenerate root at a barrier")
        else:
            top = self._grid[-1]
        # h = top*(1-u²) regularizes the simple turning-point singularity.
        u = (np.arange(panels)+.5)/panels
        remaining = energy - self._work(top*(1-u*u))
        if not (remaining > 0).all():
            raise ArithmeticError("Unresolved turn in outgoing profile")
        time = np.mean(2*top*u*np.sqrt(self._kinetic/remaining))
        return float(top), float(time), turn


def exponential_excursion(mass_u, heights_A, forces_eV_A, speed_A_fs, limit_A):
    """Project the rest of an outgoing flight from two decelerating samples.

    Supply two increasing heights (Å) along the same outward branch, the two
    negative axial forces on the struck atom, its current axial speed and a
    higher observation limit. Return (height, remaining time in fs, turned).
    This extrapolates the last logarithmic slope of force against height.
    Compare different sample windows. Neighbor motion can invalidate the
    approximation, especially near a change in flight regime.
    """
    h, f = np.asarray(heights_A, float), np.asarray(forces_eV_A, float)
    if (h.shape != (2,) or f.shape != (2,) or not np.isfinite(h).all()
            or not np.isfinite(f).all() or not np.isfinite([mass_u, speed_A_fs, limit_A]).all()
            or mass_u <= 0 or speed_A_fs <= 0 or not h[0] < h[1] < limit_A or max(f) >= 0):
        raise ValueError("Need an outward, decelerating segment below the requested limit")
    # a(s) = -g exp(-k s) with s measured from the second observation.
    k = (np.log(-f[0]) - np.log(-f[1])) / (h[1] - h[0])
    g = -f[1] / (mass_u * FS**2)
    v = speed_A_fs
    coast = v*v / (2*g)
    turn = np.inf
    if k * coast < 1:
        turn = -np.log1p(-k*coast) / k if k else coast
    distance = limit_A - h[1]
    turned = bool(turn <= distance)
    if turned:
        height, dv = h[1] + turn, v
    else:
        height = limit_A
        work = -g * np.expm1(-k*distance) / k if k else g * distance
        dv = 2*work / (v + np.sqrt(max(0., v*v - 2*work)))

    # Energy eliminates s: du/dt = -(c + b u²). For b*c < 0 use
    # sinh(rate*t) = rate*dv / sqrt(g_start*g_end). A difference of atanh
    # values loses precision when the opposing force decays rapidly.
    b = k / 2
    c = g - b*v*v
    rate = np.sqrt(abs(b*c))
    if b*c > 0:
        time = np.arctan2(rate*dv, c + b*v*(v-dv)) / rate
    elif b*c < 0:
        log_sinh = np.log(rate*dv/g) + b*(height - h[1])
        time = (log_sinh + np.log(2.) if log_sinh > 20 else np.arcsinh(np.exp(log_sinh))) / rate
    else:
        time = np.expm1(b*distance) / (b*v) if b else dv/g
    if not np.isfinite([height, time]).all() or time <= 0:
        raise ArithmeticError("Nonfinite or degenerate excursion")
    return float(height), float(time), turned


def passage_margin(relative_xz, velocity_xz, acceleration_xz, height, speed, acceleration):
    """Estimate projected C–Si order reversal during one elevated excursion.

    In the xz plane use +z along the beam and +x from the initial C toward
    the initial Si, perpendicular to z. Supply current C minus Si coordinates,
    velocities and accelerations, plus the carbon's height above a chosen
    return plane and its signed axial velocity and acceleration. Use Å and fs.
    The carbon must still be on the incoming side in x.

    Return (time to plane in fs, constant angular momentum margin in radians,
    constant torque margin in radians). Positive margins suggest passage.
    Both approximations freeze the projected inertia and carbon deceleration.
    Neither tests lateral capture, recrossings, rebonding or structural fate.
    """
    state = np.asarray([relative_xz, velocity_xz, acceleration_xz], float)
    if (state.shape != (3, 2) or not np.isfinite(state).all()
            or not np.isfinite([height, speed, acceleration]).all()
            or state[0, 0] >= 0 or height <= 0 or acceleration >= 0):
        raise ValueError("Require a separated pair above the plane and negative axial acceleration")
    (x, z), (vx, vz), (ax, az) = state
    root = np.sqrt(speed*speed - 2*acceleration*height)
    time = (speed + root) / -acceleration if speed >= 0 else 2*height / (root - speed)
    inertia = x*x + z*z
    momentum = z*vx - x*vz
    torque = z*ax - x*az
    margin = momentum*time / inertia - np.arctan2(-x, z)
    return time, margin, margin + .5 * torque * time**2 / inertia
