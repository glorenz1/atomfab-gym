"""Offline fitting tools for competing bond assignments along recoil paths.

These functions supply neither a force field nor reaction probabilities.
They can also be used to test a proposed reduced model against stored paths.
"""
import numpy as np

from atomfab_gym.physics.units import FS
from .recoil_regions import displacement_gradient


def contact_motion(lattice, positions, velocities, masses_u, contacts):
    """Resolve motion along a set of candidate pair distances on a stored path.

    Supply (frames, atoms, 3) positions in Å, velocities in Å/fs, masses
    in u, and pairs of atom indices. Use the same minimum images as the
    lattice. Check for image switches when interpreting long separations.

    Return projected velocities, their kinetic energy (eV) at each frame,
    and two contributions to its change (eV per interval). The first is
    from momentum change at fixed axes, the second from reorientation at
    fixed momentum. Average the two possible orders for an exact symmetric
    split. The latter term can be nonzero even during free flight.

    The mass-weighted projection accounts for shared atoms and redundant
    distances. It excludes rigid translation. Candidate pairs need not be
    bonded. This diagnostic establishes neither bonding nor dissipation.
    """
    x, v = np.asarray(positions, float), np.asarray(velocities, float)
    m, edges = np.asarray(masses_u, float), np.asarray(contacts)
    if (m.ndim != 1 or x.ndim != 3 or not len(x) or x.shape[1:] != (len(m), 3)
            or v.shape != x.shape or not all(np.isfinite(a).all() for a in (m, x, v))
            or np.any(m <= 0)):
        raise ValueError("Expected finite Cartesian paths and positive masses")
    if (edges.ndim != 2 or edges.shape[1] != 2 or not len(edges)
            or edges.dtype.kind not in "iu" or np.any(edges < 0)
            or np.any(edges >= len(m))):
        raise ValueError("Expected pairs of atom indices")
    atoms, ids = np.unique(edges, return_inverse=True)
    i, j = ids.reshape(-1, 2).T
    vectors = lattice.delta(x[:, edges[:, 0]] - x[:, edges[:, 1]])
    lengths = np.linalg.norm(vectors, axis=-1, keepdims=True)
    if np.any(lengths == 0) or not np.isfinite(lengths).all():
        raise ValueError("Each contact must have a well-defined direction")
    scale = FS * np.sqrt(m[atoms, None])
    incidence = np.zeros((len(edges), len(atoms)))
    incidence[np.arange(len(edges)), i] = 1.
    incidence[np.arange(len(edges)), j] = -1.
    normals = incidence[..., None] * (vectors / lengths)[:, :, None, :] / scale
    # Only build the narrow basis on participating atoms.
    g = normals.reshape(len(x), len(edges), -1)
    _, s, basis = np.linalg.svd(g, full_matrices=False)
    tol = np.finfo(float).eps * max(g.shape[1:]) * s[:, :1]
    basis[s <= tol] = 0.
    u = (v[:, atoms] * scale).reshape(len(x), -1)

    def coordinates(b, w):
        return np.einsum("tij,tj->ti", b, w)

    c = coordinates(basis, u)
    projected = np.zeros_like(v)
    projected[:, atoms] = (coordinates(basis.transpose(0, 2, 1), c)
                           .reshape(len(x), len(atoms), 3) / scale)
    kinetic = .5 * np.sum(c**2, axis=1)
    forward = .5 * np.sum(coordinates(basis[:-1], u[1:])**2, axis=1)
    backward = .5 * np.sum(coordinates(basis[1:], u[:-1])**2, axis=1)
    impulse = .5 * (np.diff(kinetic) + forward - backward)
    return projected, kinetic, impulse, np.diff(kinetic) - impulse


def _recoil_inputs(positions, velocity, masses_u, dt_fs, blocks):
    x, v = np.array(positions, float), np.array(velocity, float)
    m = np.asarray(masses_u, float)
    counts = np.asarray(blocks)
    if (m.ndim != 1 or not m.size or x.shape != (m.size, 3) or v.shape != x.shape
            or not all(np.isfinite(a).all() for a in (m, x, v)) or np.any(m <= 0)
            or np.ndim(dt_fs) or not np.isfinite(dt_fs) or dt_fs <= 0):
        raise ValueError("Expected finite Cartesian states, positive masses and timestep")
    if (counts.ndim != 1 or not counts.size or counts.dtype.kind not in "iu"
            or np.any(counts < 1)):
        raise ValueError("Specify a sequence of positive integer block lengths")
    m = m[:, None] * FS**2

    def checked(force):
        f = np.asarray(force, float)
        if f.shape != x.shape or not np.isfinite(f).all():
            raise ValueError("Require finite Cartesian forces at each evaluation")
        return f

    return x, v, m, counts, checked


def split_recoil(positions, velocity, masses_u, dt_fs, blocks, fast_force, reference):
    """Test a force split on an offline, unwrapped NVE recoil trajectory.

    Use (atoms, 3) positions in Å, velocities in Å/fs and masses in u.
    blocks lists the positive integer counts of inner Verlet steps in
    successive outer intervals. fast_force(x) returns forces in eV/Å.
    reference(x) returns (potential energy in eV, forces in eV/Å).
    Both providers must use the same atom order and boundary conditions.

    Return positions on the inner grid, velocities and total reference
    energies on the outer grid, all including the initial state. Only
    1 + len(blocks) reference calls are made. With all blocks of length
    one the scheme reduces to reference velocity Verlet.

    Check convergence against dense reference paths. Even a small sampled
    energy excursion cannot guarantee agreement between probes or verify a
    structural product. These arrays cannot replace a RecoilStudy trace.
    """
    x, v, m, counts, checked = _recoil_inputs(positions, velocity, masses_u, dt_fs, blocks)
    path, velocities, energies = [x], [], []
    fast = checked(fast_force(x))
    previous = 0.
    for index in range(len(counts) + 1):
        energy, force = reference(x)
        residual = checked(force) - fast
        v = v + .5 * previous * residual / m
        if np.ndim(energy) or not np.isfinite(energy) or not np.isfinite(v).all():
            raise ValueError("Require finite reference energy and velocity")
        velocities.append(v)
        energies.append(energy + .5 * np.sum(m * v**2))
        if index == len(counts):
            break
        # Each endpoint supplies half a kick to both neighboring blocks.
        steps = int(counts[index])
        previous = steps * dt_fs
        v = v + .5 * previous * residual / m
        for _ in range(steps):
            half = v + .5 * dt_fs * fast / m
            x = x + dt_fs * half
            fast = checked(fast_force(x))
            v = half + .5 * dt_fs * fast / m
            path.append(x)
    return np.array(path), np.array(velocities), np.array(energies)


def processed_recoil(positions, velocity, masses_u, dt_fs, blocks, fast_force, reference,
                     *, audit_nodes=(), derivative_fs=.05):
    """Test leading-order processing of a *constant* force split offline.

    Use the inputs and units of split_recoil with equal block lengths and
    deterministic calculators. Return reconstructed positions at every
    inner step, plus velocities and total reference energies only at the
    requested outer node indices (0 through len(blocks), in caller order).

    For block lengths above one this costs len(blocks)+4 reference calls
    for positions and three more per audited node. The directional probes
    displace atoms by ±derivative_fs times velocity. Audit all nodes when
    checking energy convergence. Neither these checks nor the reconstructed
    path suffice for verification. Processing can worsen unstable paths.
    """
    x, v, m, counts, checked = _recoil_inputs(positions, velocity, masses_u, dt_fs, blocks)
    stride = int(counts[0])
    if not np.all(counts == stride):
        raise ValueError("Processing requires equal block lengths")
    if np.ndim(derivative_fs) or not np.isfinite(derivative_fs) or derivative_fs <= 0:
        raise ValueError("Expected a positive finite directional probe time")
    nodes = np.asarray(audit_nodes)
    if (nodes.ndim != 1 or (nodes.size and nodes.dtype.kind not in "iu")
            or np.any(nodes < 0) or np.any(nodes > len(counts))):
        raise ValueError("Expected outer node indices from zero through len(blocks)")
    nodes = nodes.astype(int)
    if stride == 1:
        path, vel, energy = split_recoil(x, v, masses_u, dt_fs, counts, fast_force, reference)
        return path, vel[nodes], energy[nodes]

    def residual(q):
        energy, force = reference(q)
        f = checked(force)
        if np.ndim(energy) or not np.isfinite(energy):
            raise ValueError("Expected finite scalar reference energy")
        return energy, f, (f - checked(fast_force(q))) / m

    def rate(q, u):
        dx = derivative_fs * u
        return (residual(q + dx)[2] - residual(q - dx)[2]) / (2 * derivative_fs)

    outer = stride * dt_fs
    c = (outer**2 - dt_fs**2) / 12
    # Inverse coordinate change to leading order. Move both position
    # and momentum before the first residual kick.
    v0 = v + c * rate(x, v)
    x0 = x - c * residual(x)[2]
    acceleration = []

    def record(q):
        e, f, a = residual(q)
        acceleration.append(a)
        return e, f

    raw, vel, _ = split_recoil(x0, v0, masses_u, dt_fs, counts, fast_force, record)
    a = np.array(acceleration)
    step = np.arange(len(raw))
    i, offset = np.divmod(step, stride)
    t = (offset * dt_fs)[:, None, None]
    local = (1 - t/outer)*a[i] + (t/outer)*a[np.minimum(i + 1, len(counts))]
    # Undo the boundary displacement and the drift caused by applying
    # the half kick in advance of the distributed residual acceleration.
    path = raw + (c - .5*t*(outer - t))*local
    physical, energy = vel[nodes], np.empty(len(nodes))
    for j, node in enumerate(nodes):
        k = node * stride
        physical[j] -= c * rate(raw[k], vel[node])
        energy[j] = residual(path[k])[0] + .5 * np.sum(m * physical[j]**2)
    if not np.isfinite(path).all() or not np.isfinite(energy).all():
        raise ValueError("Nonfinite processed trajectory")
    return path, physical, energy


def sampled_recoil(prefix_A, forces, masses_u, dt_fs, stride, samples, fast_force,
                   reference_force, *, curvature_steps=1):
    """Forecast sparse positions after a short, dense electronic startup.

    Supply unwrapped positions (frames, atoms, 3) in Å and matching reference
    forces in eV/Å. Use exactly 2*stride + curvature_steps + 1 consecutive
    frames starting at the impulse. The extra frames estimate curvature at
    the second coarse node. Both callbacks take positions and return forces
    in the same units, fixed cell and atom order. Use deterministic callbacks.

    Return predicted positions, predicted accelerations (Å/fs²) and actual
    reference query positions at coarse nodes 3 through 2+samples inclusive.
    There is one reference force call per sample. The fast force supplies
    changes around that measurement, including a centered curvature probe.
    With 0.5 fs fine steps the study used stride=8 and curvature_steps=2.

    This is an offline predictor. The finite iterations need not converge.
    Compare against independent trajectories. Neither the sampled forces
    nor a reconstruction between nodes can verify an electronic event.
    """
    x, f = np.asarray(prefix_A, float), np.asarray(forces, float)
    if (any(not isinstance(n, (int, np.integer)) or isinstance(n, (bool, np.bool_))
            for n in (stride, samples, curvature_steps))
            or not 0 < curvature_steps < stride or samples < 1):
        raise ValueError("Require positive integer sample count and 0 < curvature_steps < stride")
    k, b = int(stride), int(curvature_steps)
    if (x.ndim != 3 or len(x) != 2*k + b + 1 or f.shape != x.shape
            or not np.isfinite(x).all() or not np.isfinite(f).all()):
        raise ValueError("Expected matching finite position and force prefixes of the specified length")
    _, _, mass, _, checked = _recoil_inputs(x[0], np.zeros_like(x[0]), masses_u, dt_fs, [k])
    h = float(dt_fs)
    step, delta = k*h, b*h
    c = (step**2 - h**2) / 12
    d = (step**4 - h**4) / 240
    a = f / mass

    def initial(j):
        return x[j] - c*a[j] + d*(a[j-b] - 2*a[j] + a[j+b]) / delta**2

    def fast(q):
        return checked(fast_force(q)) / mass

    def recover(q, bias, y, previous):
        # Solve for the physical coordinate at a fixed shifted coordinate.
        # Refresh the more expensive second difference on alternate iterations.
        for j in range(6):
            base = fast(q)
            acc = base + bias
            if j % 2 == 0:
                v = (y - previous)/step + .5*step*acc
                center = q + .5*delta**2*acc
                curvature = (fast(center - delta*v) + fast(center + delta*v) - 2*base) / delta**2
            q = y + c*acc - d*curvature
        return q

    previous, current = initial(k), initial(2*k)
    acc = a[2*k]
    bias = acc - fast(x[2*k])
    path, accelerations, probes = [], [], []
    for _ in range(samples):
        y = 2*current - previous + step**2*acc
        probe = recover(y, bias, y, current)
        bias = checked(reference_force(probe))/mass - fast(probe)
        q = recover(probe, bias, y, current)
        acc = fast(q) + bias
        if not np.isfinite(q).all() or not np.isfinite(acc).all():
            raise ValueError("Nonfinite reconstruction")
        path.append(q)
        accelerations.append(acc)
        probes.append(probe)
        previous, current = current, y
    return np.array(path), np.array(accelerations), np.array(probes)


def force_secant_correction(displacement, force_change_error, masses_u):
    """Correct a force Jacobian from one measured directional response.

    For a displacement s in Å, supply the reference force change minus
    the approximate one, in eV/Å. Both arrays have shape (atoms, 3).
    For a centered probe at x ± s, use HALF the difference of forces at
    the two points for each change. Supply one positive mass in u per atom.

    Returns a function mapping any displacement d to an extra force K d.
    K is symmetric, satisfies K s = force_change_error, and minimizes the
    Frobenius norm of M^(-1/2) K M^(-1/2). This is a Powell symmetric
    Broyden correction in mass-weighted coordinates. Add it to a local
    Jacobian product in force_response. It is a local approximation and
    need not preserve stability or be accurate away from the probe.
    """
    s = np.asarray(displacement, float)
    y = np.asarray(force_change_error, float)
    m = np.asarray(masses_u, float)
    if (m.ndim != 1 or not m.size or s.shape != (m.size, 3) or y.shape != s.shape
            or not np.isfinite(m).all() or not (m > 0).all()
            or not np.isfinite(s).all() or not np.isfinite(y).all()):
        raise ValueError("Expected finite Cartesian arrays and positive masses")
    ms = m[:, None] * s
    norm2 = np.sum(s * ms)
    if not np.isfinite(norm2) or norm2 <= 0:
        raise ValueError("Need a finite, nonzero mass-weighted displacement")
    # Store just two vectors. w·s = 1 and K = w rᵀ + r wᵀ.
    w = ms / norm2
    r = y - .5 * np.sum(s * y) * w

    def correction(displacement):
        d = np.asarray(displacement, float)
        if d.shape != w.shape or not np.isfinite(d).all():
            raise ValueError("Expected a matching finite Cartesian displacement")
        return w * np.sum(r * d) + r * np.sum(w * d)

    return correction


def displacement_parameter_gradient(weights, masses_u, dt_fs, force_features, force_product):
    """Differentiate a final displacement with respect to force coefficients.

    Use a fixed initial state and the same scalar observable and transposed
    Jacobian product as `displacement_gradient`. Supply force derivatives
    with respect to the parameters at the *start* of each Verlet step, shape
    (steps, atoms, 3, parameters). The final kick changes velocity only.

    Returns one derivative per parameter. This first-order sensitivity is
    local to one path. It cannot differentiate a discrete product label or
    a change in the step where a threshold is first reached.
    """
    basis = np.asarray(force_features, float)
    if (basis.ndim != 4 or basis.shape[1:3] != np.shape(weights)
            or not basis.shape[-1] or not np.isfinite(basis).all()):
        raise ValueError("Expected finite force derivatives at the start of each step")
    gradient = np.zeros(basis.shape[-1])

    def accumulate(j, adjoint):
        # Interior forces enter both neighboring half kicks.
        gradient[:] += (0.5 if j == 0 else 1.) * np.einsum("ij,ijk->k", adjoint, basis[j])
        return force_product(j, adjoint)

    displacement_gradient(weights, masses_u, dt_fs, basis.shape[0], accumulate)
    return gradient


def assignment_response(energies, forces, costs, cost_forces, *, sharpness):
    """Blend alternative descriptions of one geometry, including the force of mixing.

    Each of G graphs supplies energy (eV) and force (eV/Å) at the same
    coordinates, with the same energy convention and atom order. Supply a
    dimensionless cost per graph and its NEGATIVE gradient (G, N, 3) in 1/Å.
    The coefficient of graph g is proportional to exp(-sharpness * cost[g]).
    These are interpolation weights. They do not represent product populations.

    Pass (G,) and (G, N, 3) arrays for a single energy and force, or append a
    shared column dimension P for linear energy features and their forces.
    Return the combined energy, its negative gradient and the G weights.
    Costs must be independent of the fitted coefficients in the linear case.
    """
    e, f, q, g = (np.asarray(a, float) for a in (energies, forces, costs, cost_forces))
    if (q.ndim != 1 or not q.size or g.ndim != 3 or g.shape[0] != q.size
            or not g.shape[1] or g.shape[2] != 3 or e.ndim not in (1, 2)
            or not e.size or e.shape[0] != q.size or f.shape != g.shape + e.shape[1:]):
        raise ValueError("Expected aligned graph costs, energies and Cartesian force arrays")
    if (np.ndim(sharpness) or not np.isfinite(sharpness) or sharpness < 0
            or not all(np.isfinite(a).all() for a in (e, f, q, g))):
        raise ValueError("Require finite inputs and nonnegative sharpness")
    weights = np.exp(-sharpness * (q - q.min()))
    weights /= weights.sum()
    energy = weights @ e
    # -grad(sum w E) = sum w [F - sharpness (E - mean E) (-grad cost)].
    force = np.tensordot(weights, f, axes=1)
    correction = np.tensordot(weights[:, None, None] * g, e - energy, axes=(0, 0))
    return energy, force - sharpness * correction, weights


def force_work_gram(positions, force_features, reference, *, work_weight_A2_inv,
                    atom_weights=None):
    """Compress force and accumulated work residuals for one trajectory.

    Use unwrapped positions (T, N, 3) in Å and reference forces in eV/Å.
    The (T, N, 3, P) features contract with P linear coefficients to give
    predicted forces. Append the reference as the last column. Per atom and
    Cartesian component, integrate every column against displacement with
    the trapezoid rule. The returned matrix sums squared force residuals
    and work_weight_A2_inv times squared cumulative work residuals over all
    sampled frames, in augmented normal-equation form.

    Atom weights multiply residuals before squaring. Work is coordinate
    dependent, so use consistent physical axes and comparable frame spacing.
    Add matrices from *separate* paths with the same basis, units and force
    protocol. For the sum H, H[:-1, :-1] and H[:-1, -1] give the least-squares
    system before regularization. Retain the paths for independent checks.
    """
    x, basis, f = (np.asarray(a, float) for a in (positions, force_features, reference))
    if (x.ndim != 3 or x.shape[0] < 2 or not x.shape[1] or x.shape[2] != 3
            or f.shape != x.shape or basis.shape[:-1] != x.shape or not basis.shape[-1]):
        raise ValueError("Expected matching Cartesian paths and at least one force feature")
    w = np.ones(x.shape[1]) if atom_weights is None else np.asarray(atom_weights, float)
    if (w.shape != (x.shape[1],) or (w < 0).any() or not w.any()
            or np.ndim(work_weight_A2_inv) or not np.isfinite(work_weight_A2_inv)
            or work_weight_A2_inv < 0 or not all(np.isfinite(a).all() for a in (x, basis, f, w))):
        raise ValueError("Require finite paths and valid nonnegative force and work weights")
    columns = np.concatenate((basis, f[..., None]), axis=-1)
    columns *= w[None, :, None, None]
    rows = columns.reshape(-1, columns.shape[-1])
    gram = rows.T @ rows
    if work_weight_A2_inv:
        increments = .5 * (columns[1:] + columns[:-1]) * np.diff(x, axis=0)[..., None]
        np.cumsum(increments, axis=0, out=increments)
        work = increments.reshape(-1, columns.shape[-1])
        gram += work_weight_A2_inv * (work.T @ work)
    return gram


def impulse_modes(times_fs, omega_min, omega_max):
    """Factor the mean squared response to impulses over a frequency band.

    Supply the ordered times of the kicks in fs and nonnegative angular
    frequencies in radians/fs. For one mass-scaled impulse per row of P,
    sum((modes @ P)**2) gives twice the mean final energy of independent
    harmonic oscillators initially at rest. Average uniformly in frequency.
    Use equal bounds to select one frequency, including zero for free motion.

    Apply this to impulse errors along a *single* reference path. Include
    quadrature weights, time steps and inverse square root masses in P where
    appropriate. The oscillator model measures coherent errors. It neither
    determines the physical mode spectrum nor predicts a product.

    The returned real matrix has one column per kick. For short trajectories
    only, since the factorization takes cubic time in the number of kicks.
    Near-null eigenvalues are discarded at numerical precision.
    """
    t = np.asarray(times_fs, float)
    if (t.ndim != 1 or not t.size or not np.isfinite(t).all()
            or np.any(t[1:] <= t[:-1])):
        raise ValueError("Expected strictly increasing finite impulse times")
    band = np.asarray([omega_min, omega_max], float)
    if (band.shape != (2,) or not np.isfinite(band).all()
            or not 0 <= band[0] <= band[1]):
        raise ValueError("Expected nonnegative ordered angular frequencies")

    # Average cos(omega * lag) analytically, including the zero-width limit.
    with np.errstate(over="ignore", invalid="ignore"):
        lag = t[:, None] - t[None, :]
        center = .5*band[0] + .5*band[1]
        kernel = np.cos(center * lag) * np.sinc((band[1]-band[0]) * lag / (2*np.pi))
    if not np.isfinite(kernel).all():
        raise ValueError("Impulse phases exceed numerical range")
    values, vectors = np.linalg.eigh(kernel)
    keep = values > 2.e-14 * len(t)
    return np.sqrt(values[keep])[:, None] * vectors[:, keep].T
