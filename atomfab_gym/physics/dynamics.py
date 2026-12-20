"""Hybrid fabrication integration. Public positions are Å, velocities Å/fs."""
import jax
import jax.numpy as jnp
from jax_md import simulate
import numpy as np

from .geometry import masses
from .potentials import Tersoff
from .units import FS, KB


class Simulation:
    """Four-step NVE checks after a prescribed exchange, using native JAX MD."""

    timestep_fs = 0.25

    def __init__(self, species, box):
        self.species = np.array(species, copy=True)
        self.model = Tersoff(species, box, pbc=(True, True, False))

        def shift(position, displacement, **kwargs):
            return self.model.wrap(position + displacement)

        def force(position, neighbor):
            current = self.model.update(position, neighbor)
            _, grad = self.model.evaluate(position, current)
            return -grad

        dt = self.timestep_fs / FS
        self._initialize, self._step = simulate.nve(force, shift, dt)
        self._run = jax.jit(self._block, static_argnums=2)

    def restart(self, seed, positions):
        """Start another trajectory with the same atom types, box and integrator."""
        x = self.model.wrap(jnp.asarray(positions, dtype=float))
        if x.shape != (len(self.species), 3):
            raise ValueError("Position count differs from the prepared model")
        self.model.checked(x)
        self.neighbors = self.model.allocate(x)
        mass = jnp.asarray(masses(self.species))[:, None]
        key = jax.random.split(jax.random.PRNGKey(seed))[0]
        # JAX MD requires kT even with explicit zero momenta. The NVE block has no bath.
        self.state = self._initialize(key, x, kT=KB*300., mass=mass, momenta=jnp.zeros_like(x), neighbor=self.neighbors)
        self.elapsed_steps = 0
        return self.get_observation()

    def _block(self, state, neighbors, count):
        def one_step(carry, _):
            state, nbr = carry
            state = self._step(state, neighbor=nbr)
            nbr = self.model.update(state.position, nbr)
            finite = (jnp.isfinite(state.position).all() & jnp.isfinite(state.momentum).all()
                      & jnp.isfinite(state.force).all())
            total = self.model.energy(state.position, nbr) + jnp.sum(state.momentum**2/state.mass)/2
            finite &= jnp.isfinite(total)
            return (state, nbr), (nbr.overflow, finite, total)
        return jax.lax.scan(one_step, (state, neighbors), None, length=count)

    def advance_md(self, num_steps):
        if not isinstance(num_steps, (int, np.integer)) or num_steps < 0:
            raise ValueError("num_steps must be a nonnegative integer")
        if num_steps:
            (state, nbr), (overflow, finite, total) = self._run(self.state, self.neighbors, num_steps)
            if np.any(overflow):
                raise OverflowError("Neighbor list overflow during MD")
            if not np.all(finite):
                raise FloatingPointError("Nonfinite MD state")
            self.last_energies = np.asarray(total)
            self.state, self.neighbors = state, nbr
            self.elapsed_steps += num_steps
        return self.get_observation()

    def get_observation(self):
        s = self.state
        return dict(positions=np.array(s.position), velocities=np.asarray(s.momentum/s.mass/FS),
                    forces=np.array(s.force), time_fs=self.elapsed_steps*self.timestep_fs,
                    potential_eV=float(self.model.evaluate(s.position, self.neighbors)[0]))
