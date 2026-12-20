"""Identity-preserving slab MD. Public units are eV, Å, amu and fs."""

from dataclasses import dataclass
from functools import lru_cache, partial
import json

import jax
import jax.numpy as jnp
from jax_md import simulate
import numpy as np
from scipy.optimize import minimize

from atomfab_gym.physics.geometry import masses
from atomfab_gym.physics.potentials import POTENTIALS
from atomfab_gym.physics.units import FS, KB

PBC = (True, True, False)


@dataclass(frozen=True)
class MotionConfig:
    dt_fs: float = 0.5
    temperature_K: float = 0.
    potential: str = "tersoff"
    minimizer: str = "reference"

    def __post_init__(self):
        if self.minimizer not in ("reference", "compact_v1") or (self.minimizer == "compact_v1" and self.potential != "tersoff"):
            raise ValueError("Choose a supported minimization kernel for this potential")
        if self.potential not in POTENTIALS and self.potential != "gfn1-xtb":
            raise ValueError("Unknown recoil potential")
        if not np.isfinite(self.dt_fs) or self.dt_fs <= 0:
            raise ValueError("Timestep must be finite and positive")
        if not np.isfinite(self.temperature_K) or self.temperature_K < 0:
            raise ValueError("Temperature must be finite and nonnegative")


def _integration(model):
    def shift(position, displacement):
        return position + displacement  # carry the continuous image; force uses minimum image

    def integrate(state, neighbors, noise, decay, dt):
        def tick(carry, thermal):
            s, nbr = carry
            s = simulate.momentum_step(s, dt / 2)
            s = simulate.position_step(s, shift, dt / 2)
            before_bath = s.momentum
            s = s.set(momentum=decay * s.momentum + thermal)
            heat = jnp.sum((s.momentum - before_bath) * (s.momentum + before_bath) / (2 * s.mass))
            s = simulate.position_step(s, shift, dt / 2)
            nbr = model.update(s.position, nbr)
            energy, grad = model.evaluate(s.position, nbr)
            s = simulate.momentum_step(s.set(force=-grad), dt / 2)
            return (s, nbr), (s.position, s.momentum, -grad, energy, nbr.overflow, heat)

        return jax.lax.scan(tick, (state, neighbors), noise)

    return integrate


@lru_cache(maxsize=12)
def _kernel(species, box, pbc=PBC, potential="tersoff", capacity=12):
    if potential == "gfn1-xtb":
        from .tight_binding import TightBinding
        model = TightBinding(species, box, pbc=pbc)
    else:
        model = POTENTIALS[potential](species, box, capacity=capacity, pbc=pbc)
    return model, jax.jit(_integration(model))


@lru_cache(maxsize=16)
def _shared_operations(count, box, pbc, capacity):
    # Atom order and silicon identities are input arrays. Compiled functions
    # can therefore be reused for different substitution patterns of this size.
    from copy import copy
    from atomfab_gym.physics.potentials import Tersoff
    template = Tersoff((6,)*count,box,capacity=capacity,pbc=pbc)

    def typed(types):
        model = copy(template)
        model.types = types
        model.allocate = partial(Tersoff.allocate.__wrapped__,model)
        model.evaluate = jax.value_and_grad(model.energy)
        return model

    @jax.jit
    def allocate(types,x):
        return typed(types).allocate(x)

    @jax.jit
    def evaluate(types,x,neighbors):
        return typed(types).evaluate(x,neighbors)

    @jax.jit
    def integrate(types,*args):
        return _integration(typed(types))(*args)
    return template, allocate, evaluate, integrate


@lru_cache(maxsize=32)
def _compact_kernel(species,box,pbc,potential,capacity):
    from copy import copy
    if potential != "tersoff":
        raise ValueError("Shared recoil kernels require Tersoff89")
    template,allocate,evaluate,integrate = _shared_operations(len(species),box,pbc,capacity)
    model = copy(template)
    model.types = jnp.asarray(np.asarray(species)==14,dtype=jnp.int32)
    model.allocate = partial(allocate,model.types)
    model.evaluate = partial(evaluate,model.types)
    return model,partial(integrate,model.types)


@lru_cache(maxsize=256)
def _minimum(species, box, coordinates, model_options, minimizer="reference"):
    kernel = _compact_kernel if minimizer == "compact_v1" else _kernel
    model, _ = kernel(species, box, *model_options)

    evaluate = model.checked
    if minimizer == "compact_v1":
        from atomfab_gym.physics.compact_tersoff import checked
        evaluate = partial(checked, model)

    def objective(flat):
        energy, force = evaluate(flat.reshape(-1, 3))
        return energy, -force.ravel()

    result = minimize(
        objective,
        coordinates,
        jac=True,
        method="L-BFGS-B",
        options=dict(ftol=1e-15, gtol=0.008, maxiter=600, maxls=40),
    )
    if not result.success or np.linalg.norm(result.jac.reshape(-1, 3), axis=1).max() > 0.03:
        raise ValueError(f"Preparation did not relax: {result.message}")
    return result.x.reshape(-1, 3)


class AtomicMotion:
    def __init__(self, positions, species, box, config=None, seed=0, *, relax=False, velocities=None):
        self.config = config or MotionConfig()
        self.species = np.array(species, int)
        self.box = np.array(box, float)
        self.mass_u = masses(self.species)
        self.mass_u.flags.writeable = self.species.flags.writeable = False
        self.rng = np.random.default_rng(seed)
        z, cell = tuple(self.species), tuple(self.box)
        model_options = (PBC, self.config.potential, 12)
        kernel = _compact_kernel if self.config.minimizer == "compact_v1" else _kernel
        self.model, self._run = kernel(z, cell, *model_options)
        x = np.array(positions, float)
        if x.shape != (len(z), 3) or not np.isfinite(x).all():
            raise ValueError("Invalid atomic coordinates")
        if relax:
            x = _minimum(z, cell, tuple(x.ravel()), model_options, self.config.minimizer).copy()
        self.neighbors = self.model.allocate(jnp.asarray(x))
        self.energy, self.physical_force = self.model.checked(x)
        mass = self.mass_u[:, None]
        if velocities is None:
            p = self.rng.normal(size=x.shape) * np.sqrt(mass * KB * self.config.temperature_K)
            p -= mass * p.sum(axis=0) / mass.sum()
        else:
            if np.shape(velocities) != x.shape or not np.isfinite(velocities).all():
                raise ValueError("Invalid atomic velocities")
            with np.errstate(over="ignore"):
                p = np.asarray(velocities) * mass * FS
        with np.errstate(over="ignore", invalid="ignore"):
            if not np.isfinite(np.sum(p * p / mass)):
                raise ValueError("Initial momenta or kinetic energy exceed the numerical range")
        self.state = simulate.NVEState(*map(jnp.asarray, (x, p, self.physical_force, mass)))
        self.time_fs = 0.

    def snapshot(self):
        return self._frame(
            np.asarray(self.state.position),
            np.asarray(self.state.momentum),
            self.physical_force,
            self.energy,
            self.time_fs,
        )

    def _frame(self, x, p, f, u, t):
        wrapped = np.where(PBC, x % self.box, x)
        return dict(
            positions=wrapped,
            unwrapped=x.copy(),
            velocities=p / (self.mass_u[:, None] * FS),
            forces=f.copy(),
            potential_eV=float(u),
            kinetic_eV=float(np.sum(p * p / self.mass_u[:, None]) * 0.5),
            time_fs=float(t),
        )

    def kick(self, atom, delta_v):
        dv = np.asarray(delta_v, float)
        if (
            not isinstance(atom, (int, np.integer))
            or isinstance(atom, (bool, np.bool_))
            or not 0 <= atom < len(self.species)
            or dv.shape != (3,)
            or not np.isfinite(dv).all()
        ):
            raise ValueError("A kick needs an atom ID and finite velocity increment")
        momentum = np.asarray(self.state.momentum)
        old = momentum[atom]
        with np.errstate(over="ignore", invalid="ignore"):
            dp = dv * self.mass_u[atom] * FS
            work = float((old + 0.5 * dp) @ dp / self.mass_u[atom])
            updated = momentum.copy()
            updated[atom] += dp
            if not np.isfinite(work) or not np.isfinite(np.sum(updated**2 / self.mass_u[:, None])):
                raise ValueError("Recoil exceeds the numerical range of the MD state")
        self.state = self.state.set(momentum=self.state.momentum.at[atom].add(dp))
        return work

    def advance(self, steps, *, temperature=None, damping_fs=None, record=True):
        """Thermalize with a Langevin bath or propagate an unforced NVE trajectory."""
        cfg = self.config
        if not isinstance(steps, (int, np.integer)) or isinstance(steps, (bool, np.bool_)) or steps < 1:
            raise ValueError("Positive integer integration length required")
        if damping_fs is not None and (not np.isfinite(damping_fs) or damping_fs <= 0):
            raise ValueError("Positive bath damping time required")
        temp = cfg.temperature_K if temperature is None else temperature
        if not np.isfinite(temp) or temp < 0:
            raise ValueError("Bath temperature must be nonnegative")
        decay = 1.0 if damping_fs is None else np.exp(-cfg.dt_fs / damping_fs)
        noise = np.zeros((steps, len(self.species), 3))
        if decay < 1 and temp > 0:
            noise = self.rng.normal(size=noise.shape) * np.sqrt(
                KB * temp * (1 - decay**2) * self.mass_u[:, None]
            )
        (end, nbr), output = self._run(self.state, self.neighbors, noise, decay, cfg.dt_fs / FS)
        x, p, f, u, overflow, heat = map(np.asarray, output)
        with np.errstate(over="ignore", invalid="ignore"):
            finite_kinetic = np.isfinite(np.sum(p * p / self.mass_u[None, :, None], axis=(1, 2)))
        good = (
            ~overflow
            & finite_kinetic
            & np.isfinite(u)
            & np.isfinite(heat)
            & np.logical_and.reduce([np.isfinite(a).all(axis=(1, 2)) for a in (x, p, f)])
        )
        bad = np.flatnonzero(~good)
        n = int(bad[0]) if len(bad) else steps
        indices = range(n) if record else ()
        frames = [self._frame(x[i], p[i], f[i], u[i], self.time_fs + (i + 1) * cfg.dt_fs)
                  for i in indices]
        if n:
            if n < steps:
                end = self.state.set(position=jnp.asarray(x[n - 1]), momentum=jnp.asarray(p[n - 1]),
                                     force=jnp.asarray(f[n - 1]))
                nbr = self.model.allocate(end.position)
            self.state, self.neighbors = end, nbr
            self.energy, self.physical_force = float(u[n - 1]), f[n - 1]
            self.time_fs += n * cfg.dt_fs
        if n < steps:
            raise FloatingPointError(
                f"Nonfinite state or neighbor overflow at {self.time_fs + cfg.dt_fs:g} fs"
            )
        return frames

    def checkpoint_arrays(self):
        """Native momentum and cached neighbors are required for bitwise continuation."""
        leaves = jax.tree.leaves(self.neighbors)
        return dict(
            native_momentum=np.asarray(self.state.momentum),
            native_force=np.asarray(self.state.force),
            neighbor_leaves=len(leaves),
            **{f"neighbor_{i}": np.asarray(v) for i, v in enumerate(leaves)},
        )

    def restore_checkpoint(self, arrays, frame):
        leaves, structure = jax.tree.flatten(self.neighbors)
        if int(arrays["neighbor_leaves"]) != len(leaves):
            raise ValueError("Incompatible neighbor state in checkpoint")
        restored = []
        for i, template in enumerate(leaves):
            value = arrays[f"neighbor_{i}"]
            if value.shape != template.shape or value.dtype != template.dtype:
                raise ValueError("Incompatible neighbor array in checkpoint")
            restored.append(jnp.asarray(value))
        p, f = arrays["native_momentum"], arrays["native_force"]
        if p.shape != self.state.position.shape or f.shape != p.shape:
            raise ValueError("Incompatible native MD state in checkpoint")
        if not np.allclose(p / (self.mass_u[:, None] * FS), frame["velocities"], atol=1e-14, rtol=1e-14):
            raise ValueError("Momentum and velocity disagree in checkpoint")
        neighbors = jax.tree.unflatten(structure, restored)
        if bool(neighbors.overflow):
            raise ValueError("Cannot resume with an overflowed neighbor list")
        if self.config.potential == "tersoff":
            expected = self.model.allocate(neighbors.reference)
            if not np.array_equal(expected.index, neighbors.index) or bool(expected.overflow):
                raise ValueError("Neighbor indices disagree with their reference geometry")
        if not np.allclose(self.physical_force, frame["forces"], rtol=1e-10, atol=1e-9) or not np.isclose(
            self.energy, frame["potential_eV"], rtol=1e-12, atol=1e-9
        ):
            raise ValueError("Checkpoint energies or forces disagree with the current potential")
        self.neighbors = neighbors
        self.state = self.state.set(
            position=jnp.asarray(frame["unwrapped"]), momentum=jnp.asarray(p), force=jnp.asarray(f)
        )
        self.energy = float(frame["potential_eV"])
        self.physical_force = frame["forces"].copy()
        self.time_fs = float(frame["time_fs"])

    def save(self, path):
        from dataclasses import asdict

        f = self.snapshot()
        np.savez_compressed(
            path,
            **f,
            **self.checkpoint_arrays(),
            species=self.species,
            mass_u=self.mass_u,
            box=self.box,
            config=json.dumps(asdict(self.config)),
            rng=json.dumps(self.rng.bit_generator.state),
        )

    @classmethod
    def load(cls, path):
        """Resume an unbiased segment at an action boundary, including the bath RNG."""
        with np.load(path) as s:
            engine = cls(
                s["unwrapped"],
                s["species"],
                s["box"],
                MotionConfig(**json.loads(str(s["config"]))),
                velocities=s["velocities"],
            )
            engine.restore_checkpoint(s, s)
            engine.rng.bit_generator.state = json.loads(str(s["rng"]))
            return engine
