"""Synthetic site exchanges with optional JAX MD verification."""
from dataclasses import dataclass

import numpy as np

from atomfab_gym.physics.geometry import bond_cutoff

LABELS = {"fast": "idealized Si–C exchange on fixed sites",
          "hybrid": "idealized Si–C exchange followed by short JAX MD"}


@dataclass(frozen=True)
class ExchangeRates:
    """Mutually exclusive per-exposure outcomes. Inputs are training assumptions."""
    exchange: tuple = (1., 1., 1.)
    damage: tuple = (0., 0., 0.)
    unintended: tuple = (0., 0., 0.)

    def __post_init__(self):
        rates = np.array([self.exchange, self.damage, self.unintended])
        if rates.shape != (3,3) or not np.isfinite(rates).all() or np.any(rates < 0) or np.any(rates.sum(0) > 1):
            raise ValueError("Each exposure needs exchange and damage probabilities summing to at most one")

    def draw(self, rng, level):
        u = rng.random()
        if u < self.damage[level]:
            return "damage"
        boundary = self.damage[level] + self.exchange[level]
        if u < boundary:
            return "exchange"
        return "unintended" if u < boundary + self.unintended[level] else "miss"


STOCHASTIC = ExchangeRates((.55, .70, .80), (.01, .025, .06))


# Synthetic benchmark assumptions for exposures of one, two and three units.
FABRICATION_RATES = ExchangeRates((.38,.80,.92), (.008,.016,.035), (.17,.085,.035))
SENSITIVE_RATES = ExchangeRates((.22,.47,.52), (.23,.32,.42), (.19,.12,.05))


class PreparationError(ValueError):
    """The starting specimen failed molecular-dynamics or geometric validation."""


def identify(lattice, positions, species=None):
    """Unique 3D site basins and the intact first-neighbor graph, in atom-ID order."""
    if positions.shape != lattice.positions.shape or not np.isfinite(positions).all():
        raise ValueError("Nonfinite or incomplete atomic coordinates")
    sites = np.empty(len(positions), dtype=int)
    blocks = range(0, len(sites), 64)
    for start in blocks:
        rows = lattice.ids[start:start+64]
        diff = lattice.delta(positions[rows, None] - lattice.positions[None, :])
        squared = np.sum(diff[:, :, :2]**2, axis=2)
        sites[rows] = np.argmin(squared, axis=1)
        if np.any(squared[np.arange(len(rows)), sites[rows]] > .75**2):
            raise ValueError("Ambiguous or escaped atom outside its substitutional basin")
    height = positions[:, 2] - np.median(positions[:, 2])
    if len(np.unique(sites)) != len(sites) or np.max(np.abs(height)) > 2.5:
        raise ValueError("Ambiguous or escaped atom outside its substitutional basin")
    owners = np.argsort(sites)
    for start in blocks:
        rows = lattice.ids[start:start+64]
        delta = lattice.delta(positions[rows, None] - positions[None, :])
        lengths = np.einsum("ijk,ijk->ij", delta, delta)
        lengths[np.arange(len(rows)), rows] = np.inf
        cutoff = bond_cutoff(lattice.bond, species, rows)
        expected = np.zeros(lengths.shape, dtype=bool)
        for row, site in enumerate(sites[rows]):
            expected[row, owners[lattice.neighbors[site]]] = True
        if np.any(lengths < .85**2) or not np.array_equal(lengths < cutoff**2, expected):
            raise ValueError("Clash or changed graphene bond topology")
    return sites


class Transitions:
    def __init__(self, lattice, mode):
        if mode not in LABELS:
            raise ValueError("Choose fast or hybrid site fabrication")
        self.lattice, self.mode = lattice, mode
        self.simulations = {}

    def reset(self, target, rng):
        self.target = target
        self.count = len(target.initial)
        self.site_of_atom = np.array([*target.initial, *(i for i in self.lattice.ids if i not in target.initial)])
        self.species = np.where(self.lattice.ids < self.count, 14, 6)
        self.positions = self.lattice.positions[self.site_of_atom].copy()
        self.last_relaxation_fs = 0.
        if self.mode == "fast":
            return
        seed = int(rng.integers(2**31))
        self.positions[:self.count, 2] += .15
        from atomfab_gym.physics.dynamics import Simulation
        if self.count not in self.simulations:
            self.simulations[self.count] = Simulation(self.species, self.lattice.box)
        self.sim = self.simulations[self.count]
        md = self.sim.restart(seed, self.positions)
        self.positions, self.forces = md["positions"].copy(), md["forces"].copy()
        self.velocities = md["velocities"].copy()
        identify(self.lattice, self.positions, self.species)

    def _accept_md(self, md, expected):
        if not np.isfinite(md["potential_eV"]) or not np.isfinite(md["forces"]).all() or not np.isfinite(md["velocities"]).all():
            raise ValueError("Nonfinite MD forces or velocities")
        sites = identify(self.lattice, md["positions"], self.species)
        if not np.array_equal(sites, expected):
            raise ValueError("Relaxation left the intended site basins")
        self.positions, self.forces = md["positions"].copy(), md["forces"].copy()
        self.velocities = md["velocities"].copy()
        self.site_of_atom = sites

    def apply(self, atom, site, exposure, rng, rates):
        """On instability keep the last accepted snapshot and end the episode."""
        self.last_relaxation_fs = 0.
        self.exchange_site = None
        original = self.site_of_atom.copy()
        carbon = int(np.flatnonzero(original == site)[0])
        if site not in self.target.editable or not 0 <= atom < self.count or carbon < self.count or site not in self.lattice.neighbors[original[atom]]:
            raise ValueError("Exchange requires an adjacent carbon")
        outcome = rates.draw(rng, exposure)
        if outcome == "unintended":
            alternatives = [int(j) for j in self.lattice.neighbors[original[atom]]
                            if j != site and j in self.target.editable and j not in original[:self.count]]
            if not alternatives:
                return "miss"
            site = int(rng.choice(alternatives))
            carbon = int(np.flatnonzero(original == site)[0])
        elif outcome != "exchange":
            return outcome
        expected = original.copy()
        expected[[atom, carbon]] = expected[[carbon, atom]]
        swapped = self.positions.copy()
        swapped[[atom, carbon]] = swapped[[carbon, atom]]
        if self.mode == "hybrid":
            # Atom IDs keep their species and mass. Quench velocities and recompute
            # the neighbor list and all forces before the short NVE check.
            previous = (self.sim.state, self.sim.neighbors, self.sim.elapsed_steps,
                        getattr(self.sim, "last_energies", None))
            try:
                self.sim.restart(0, swapped)
                md = self.sim.advance_md(4)
                self._accept_md(md, expected)
            except (ValueError, FloatingPointError, OverflowError):
                # Keep the integrator and public atom-ID snapshot at the same accepted state.
                self.sim.state, self.sim.neighbors, self.sim.elapsed_steps, self.sim.last_energies = previous
                raise
            self.last_relaxation_fs = float(md["time_fs"])
        else:
            self.positions, self.site_of_atom = swapped, expected
        self.exchange_site = site
        return outcome

    def verify(self):
        sites = identify(self.lattice, self.positions, self.species)
        return set(sites[:self.count]) == set(self.target.sites)
