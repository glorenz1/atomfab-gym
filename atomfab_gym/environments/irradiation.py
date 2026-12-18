"""Feedback-blanked normal irradiation of substitutional silicon in graphene."""
from functools import lru_cache

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from atomfab_gym.physics.beam_model import incident_electrons
from atomfab_gym.physics.literature_rates import EFFECTIVE_FWHM_A, site_hazards
from atomfab_gym.physics.probe import ScanningProbe
from atomfab_gym.simulation.collision_response import next_hit
from atomfab_gym.simulation.experimental_transition_model import competing
from .actions import decode_action
from .design import RunSettings, episode_target
from .lattice import Lattice, matching_distance


class IrradiationEnv(gym.Env):
    """One fixed focus per action. Stop at the first basin change or dwell limit.

    Without a RecoilModel use only the isolated 300 K carbon-12 rate model.
    Pass recoil=RecoilModel(...) for explicit, uncalibrated impact dynamics.
    A compiled EventLibrary requires its exact registered preparation and
    censors unknown marks and continuation beyond the measured basin.
    Actions pack Si slot, neighbor slot and 1–3 dwell units. Reward is one
    on intact completion and zero otherwise. Report physical costs separately.
    """
    metadata = {"render_modes": []}

    def __init__(self, design, settings=RunSettings(), *, manual=False, beam_keV=60.,
                 probe=None, recoil=None, bond_A=None, max_hits=100):
        super().__init__()
        self.design, self.settings, self.manual = design, settings, manual
        self.beam_keV, self.recoil = beam_keV, recoil
        if design.sensitive or settings.scenario != "fabrication":
            raise ValueError("Synthetic site risks and alternate scenarios have no irradiation calibration")
        if not np.isfinite(beam_keV) or beam_keV <= 0 or type(max_hits) is not int or max_hits <= 0:
            raise ValueError("Require positive beam energy and a positive integer collision limit")
        self.max_hits = max_hits
        n_si = design.dopant_count
        if recoil is None:
            if n_si != 1 or not 55 <= beam_keV <= 60 or bond_A not in (None, 1.42):
                raise ValueError("Isolated rates require one Si, 55–60 keV and an ideal 1.42 Å sheet")
            self.model = "isolated_c12_v1"
            self.probe = probe or ScanningProbe(fwhm_A=EFFECTIVE_FWHM_A, dwell_s_per_unit=1.)
            bond_A = 1.42
        else:
            self.model = getattr(recoil, "model_id", "screened_recoil_v1")
            self.probe = probe or ScanningProbe()
            if bond_A is None:
                bond_A = getattr(recoil, "bond_A", None)
            if bond_A is None:
                if recoil.potential != "tersoff":
                    raise ValueError("Supply the reference sheet bond_A for this force provider")
                bond_A = 1.460601
        if any(self.probe.drift_A_s):
            raise ValueError("Use a stationary probe with fixed +z incidence")
        if not np.isfinite(bond_A) or bond_A <= 0:
            raise ValueError("Require a finite positive bond length in Å")
        self.lattice = Lattice(design.nx, design.ny, bond=bond_A,
                               vacuum=getattr(recoil, "vacuum_A", 30.))
        n = len(self.lattice.ids)
        self.species = np.where(self.lattice.ids < n_si, 14, 6)
        self.protected = np.isin(self.lattice.ids, design.protected)
        self.target = np.isin(self.lattice.ids, design.target)
        self.action_space = spaces.Discrete(9 * n_si)
        self.observation_space = spaces.Dict(dict(
            si_at_site=spaces.MultiBinary(n), target_si=spaces.MultiBinary((1, n)),
            protected=spaces.MultiBinary(n), atom_at_site=spaces.Box(0, n-1, (n,), np.int32),
            neighbors=spaces.Box(0, n-1, (n, 3), np.int32),
            positions_A=spaces.Box(-np.inf, np.inf, (n, 3), np.float64),
            budget=spaces.Box(0, max(settings.actions, settings.exposure), (2,), np.int32),
            action_mask=spaces.MultiBinary(int(self.action_space.n)),
        ))
        self._done = True

    @lru_cache(maxsize=16)
    def _prepare(self, coordinates, keV, cutoff):
        x = np.frombuffer(coordinates, dtype=np.float64).reshape(-1, 3)
        return self.recoil.prepare(self.lattice, self.species, x, keV, cutoff)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._done = True
        options = options or {}
        if options.keys() - {"positions_A"} or (options and (self.recoil is None or not self.manual)):
            raise ValueError("Custom persistent-ID positions require a manual recoil start")
        start = episode_target(self.design, self.settings, self.np_random, manual=self.manual, lattice=self.lattice)
        self.sites = np.r_[start.initial, np.flatnonzero(~np.isin(self.lattice.ids, start.initial))]
        self.costs = self.lattice.target_distances(self.lattice.ids, start.sites)
        self.positions = self.lattice.positions[self.sites].copy()
        if self.recoil is not None:
            self.positions[self.species == 14, 2] += .15  # symmetry-breaking relaxation seed
            x = np.array(options.get("positions_A", self.positions), dtype=float)
            if x.shape != self.positions.shape or not np.isfinite(x).all():
                raise ValueError("Supply finite (N,3) initial positions in Å")
            self.prepared = self._prepare(x.tobytes(), self.beam_keV, self.probe.min_angle_deg)
            st = self.prepared.structure
            if not st.intact or not np.array_equal(st.site, self.sites):
                raise ValueError("Relaxed start outside substitutional domain. Inspect RecoilModel.prepare().structure")
            self.positions = self.prepared.positions
        self.steps = self.exposure = 0
        self.beam_on_s = 0.
        self._done = False
        return self._observe(), self._info()

    def action_masks(self):
        si = self.sites[:self.design.dopant_count]
        dest = self.lattice.neighbors[si]
        legal = ~np.isin(dest, si) & ~self.protected[dest]
        available = np.arange(1, 4) <= self.settings.exposure - self.exposure
        return (legal[..., None] & available & (not self._done)).ravel()

    def _observe(self):
        atoms = np.argsort(self.sites).astype(np.int32)
        return dict(si_at_site=(self.species[atoms] == 14).astype(np.int8),
                    target_si=self.target[None].astype(np.int8), protected=self.protected.astype(np.int8),
                    atom_at_site=atoms, neighbors=self.lattice.neighbors.astype(np.int32),
                    positions_A=self.positions.copy(), action_mask=self.action_masks().astype(np.int8),
                    budget=np.array([self.settings.actions-self.steps, self.settings.exposure-self.exposure], np.int32))

    def _info(self):
        si = self.sites[:self.design.dopant_count]
        info = dict(model=self.model, beam_keV=self.beam_keV, beam_on_s=self.beam_on_s,
                    current_pA=self.probe.current_pA, fwhm_A=self.probe.fwhm_A,
                    temperature_K=300. if self.recoil is None else self.recoil.temperature_K,
                    bank_size=None if self.recoil is None else self.recoil.bank_size,
                    potential=None if self.recoil is None else self.recoil.potential,
                    distance=matching_distance(self.costs, si), occupied=int(self.target[si].sum()),
                    steps=self.steps, exposure=self.exposure)
        if self.model == "quantum_events_v1":
            info.update(library_sha256=self.recoil.digest, calibrated=False)
        return info

    @lru_cache(maxsize=512)
    def _channels(self, origin, dest, probe, keV):
        # Keep all three channels, including beam tails on protected carbons.
        lat = self.lattice
        return site_hazards(probe, lat.positions[lat.neighbors[origin]], lat.positions[dest], lat.box, lat.pbc, keV)

    def probabilities(self, action):
        """First-event probabilities in the isolated model or a finite event library."""
        if self.model == "screened_recoil_v1":
            raise ValueError("Estimate MD responses by independent exposure trials")
        if self._done or not self.action_space.contains(action) or not self.action_masks()[int(action)]:
            raise ValueError("Require an active episode and legal action")
        slot, direction, units = decode_action(int(action))
        dest = self.lattice.neighbors[self.sites[slot], direction]
        if self.recoil is not None:
            carbon = int(np.flatnonzero(self.sites == dest)[0])
            return self.prepared.probabilities(self.probe, self.positions[carbon],
                                               units*self.probe.dwell_s_per_unit, pair=(slot, carbon))
        rates = self._channels(self.sites[0], dest, self.probe, self.beam_keV)
        primary = rates[direction, 0]
        other = np.delete(rates[:, 0], direction).sum()
        p = competing([primary, other, rates[:, 1].sum()], units * self.probe.dwell_s_per_unit)
        return dict(zip(("miss", "exchange", "unintended exchange", "knock-on"), p.tolist()))

    def _isolated(self, dest, dwell):
        rates = self._channels(self.sites[0], dest, self.probe, self.beam_keV)
        wait, hit = next_hit(rates.ravel(), dwell, self.np_random)
        if hit is None:
            return wait, []
        site = self.lattice.neighbors[self.sites[0], hit // 2]
        atom = int(np.flatnonzero(self.sites == site)[0])
        damage = bool(hit % 2)
        return wait, [dict(atom=atom, time_s=wait, outcome="knock-on" if damage else "exchange",
                           exchanges=() if damage else ((0, atom),), damage=damage)]

    def step(self, action):
        if self._done:
            raise gym.error.ResetNeeded("Reset before irradiation")
        self.steps += 1
        event, delivered, requested, hits = "invalid", 0., 0., []
        pair = focus = None
        if self.action_space.contains(action) and self.action_masks()[int(action)]:
            slot, direction, units = decode_action(int(action))
            dest = self.lattice.neighbors[self.sites[slot], direction]
            carbon = int(np.flatnonzero(self.sites == dest)[0])
            pair = (slot, carbon)
            focus = self.positions[carbon].copy()
            self.exposure += units
            requested = self.probe.dwell_s_per_unit * units
            if self.recoil is None:
                delivered, hits = self._isolated(dest, requested)
            else:
                delivered, hits = self.prepared.expose(self.probe, focus, requested, self.np_random,
                                                       max_hits=self.max_hits)
            self.beam_on_s += delivered
            event = hits[-1]["outcome"] if hits else "miss"

        last = hits[-1] if hits else {}
        pairs = last.get("exchanges", ())
        no_successor = last.get("continuation_supported") is False
        violation = False
        if pairs or event == "buckling inversion":
            proposed = self.sites.copy()
            for a, b in pairs:
                proposed[[a, b]] = proposed[[b, a]]
            if self.recoil is None:
                self.positions = self.lattice.positions[proposed]
            elif no_successor:
                # The catalogue already contains the verified relaxed product.
                self.positions = last["positions_A"].copy()
            else:
                try:
                    product = self._prepare(last["positions_A"].tobytes(), self.beam_keV, self.probe.min_angle_deg)
                    if not product.structure.intact or not np.array_equal(product.structure.site, proposed):
                        raise ValueError("Product left its verified basin")
                    self.prepared, self.positions = product, product.positions
                except (ValueError, RuntimeError, FloatingPointError, OverflowError) as exc:
                    last.update(outcome="unresolved", reason=str(exc), damage=None)
                    event = "unresolved"
            if event != "unresolved":
                violation = bool(self.protected[proposed[proposed != self.sites]].any())
                self.sites = proposed
                if pairs:
                    event = "exchange" if pairs == (pair,) else "unintended exchange"
        elif event == "no change":
            event = "miss"
        info = self._info()
        damage = last.get("damage", False)
        success = not violation and damage is False and info["distance"] == 0
        terminated = bool(success or damage or violation)
        truncated = not terminated and (event == "unresolved" or no_successor or self.steps >= self.settings.actions
                                        or self.exposure >= self.settings.exposure)
        if no_successor:
            info["continuation_supported"] = False
        self._done = terminated or truncated
        info.update(event=event, intended_pair=pair, focus_A=focus, hits=hits, success=success,
                    damage_source=("modeled carbon knock-on" if self.recoil is None else "held MD response")
                                  if damage else None,
                    damage=damage, protected_violation=violation, requested_s=requested, delivered_s=delivered,
                    incident_electrons=incident_electrons(self.probe.current_pA, delivered),
                    observation_scope="last intact" if damage or damage is None else "current")
        return self._observe(), float(success), terminated, truncated, info
