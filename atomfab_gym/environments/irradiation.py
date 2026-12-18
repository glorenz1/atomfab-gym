"""Feedback-blanked normal irradiation of substitutional silicon in graphene."""

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from atomfab_gym.physics.beam_model import incident_electrons
from atomfab_gym.physics.literature_rates import EFFECTIVE_FWHM_A, site_hazards
from atomfab_gym.physics.probe import ScanningProbe
from atomfab_gym.simulation.collision_response import local_cache, next_hit
from atomfab_gym.simulation.first_events import MeasuredRates, probabilities
from .actions import decode_action, fabrication_spaces, site_observation
from .design import RunSettings, episode_target
from .lattice import Lattice, matching_distance


class IrradiationEnv(gym.Env):
    """One fixed focus per action. Stop at the first basin change or dwell limit.

    The default is the isolated 300 K carbon-12 rate model.
    Pass measurements=MeasuredRates(...) for a single measured command.
    Pass recoil=RecoilModel(...) for explicit, uncalibrated impact dynamics.
    A compiled EventLibrary requires its exact registered preparation and
    censors unknown marks and continuation beyond the measured basin.
    Actions pack Si slot, neighbor slot and 1–3 dwell units. Reward is one
    on intact completion and zero otherwise. Report physical costs separately.
    """
    metadata = {"render_modes": ["ansi", "rgb_array"], "render_fps": 3}

    def __init__(self, design, settings=RunSettings(), *, manual=False, beam_keV=60.,
                 probe=None, recoil=None, bond_A=None, max_hits=100, measurements=None, render_mode=None):
        super().__init__()
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError("Choose ansi or rgb_array rendering")
        self.render_mode = render_mode
        self.design, self.settings, self.manual = design, settings, manual
        self.beam_keV, self.recoil = beam_keV, recoil
        if design.sensitive or settings.scenario != "fabrication":
            raise ValueError("Synthetic site risks and alternate scenarios have no irradiation calibration")
        if not np.isfinite(beam_keV) or beam_keV <= 0 or type(max_hits) is not int or max_hits <= 0:
            raise ValueError("Require positive beam energy and a positive integer collision limit")
        self.max_hits = max_hits
        n_si = design.dopant_count
        self.measurements = measurements
        if measurements is not None:
            if (not isinstance(measurements, MeasuredRates) or recoil is not None or not manual
                    or design.initial is None or probe is None or bond_A not in (None, 1.42)):
                raise ValueError("MeasuredRates requires an explicit probe and manual site start without recoil")
            self.model, self.probe, bond_A = measurements.model_id, probe, 1.42
        elif recoil is None:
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
        self.action_space, self.observation_space = fabrication_spaces(
            n, n_si, settings, positions_A=spaces.Box(-np.inf, np.inf, (n, 3), np.float64),
        )
        self._coverage = None
        if measurements is not None:
            measurements.check(self.lattice, design.initial, beam_keV, probe)
            dest = self.lattice.neighbors[list(design.initial)]
            dwell = np.arange(1, 4)*probe.dwell_s_per_unit
            self._coverage = measurements.coverage(dest, dwell).ravel()
            if not np.any(self._coverage & (~self.protected[dest]).repeat(3)):
                raise ValueError("No measured command within the allowed focus and dwell range")
        self._done = True
        self._init_cache()

    def _init_cache(self):
        # A decorator on the class would retain every recent environment as a key.
        self._prepare = local_cache(self._prepare, 16)
        self._channels = local_cache(self._channels, 512)

    def __getstate__(self):
        return {k: v for k, v in vars(self).items() if k not in ("_prepare", "_channels")}

    def __setstate__(self, state):
        vars(self).update(state)
        self._init_cache()
        if "costs" in state and "initial_distance" not in state:
            # Older in-progress snapshots cached paths through protected sites.
            editable = self.lattice.ids[~self.protected]
            self.costs = self.lattice.target_distances(editable, self.design.target)
            self.initial_distance = (matching_distance(self.costs, self.design.initial) if self.manual
                                     else self.settings.displacement)

    def close(self):
        self._prepare.cache_clear()
        self._channels.cache_clear()
        self.prepared = None
        self._done = True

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
        self.costs = self.lattice.target_distances(start.editable, start.sites)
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
        self.initial_distance = matching_distance(self.costs, self.sites[:self.design.dopant_count])
        self._done = False
        obs = self._observe()
        return obs, self._info(obs)

    def action_masks(self):
        return self._legal.copy() if self._coverage is None else self._legal & self._coverage

    def render(self):
        """Show the last accepted site map, including after a censored hit."""
        if self.render_mode is None:
            return None
        if not hasattr(self, "_atoms"):
            raise gym.error.ResetNeeded("Reset before rendering")
        current = self.species[self._atoms] == 14
        if self.render_mode == "ansi":
            return (f"{self.design.name} | last intact Si {np.flatnonzero(current).tolist()} "
                    f"| target {list(self.design.target)} | actions {self.steps}/{self.settings.actions} "
                    f"| exposure {self.exposure}/{self.settings.exposure} | beam on {self.beam_on_s:g} s")
        from atomfab_gym.visualization.report_html import lattice_rgb
        return lattice_rgb(self.lattice, current, self.target, ~self.protected, np.zeros_like(self.target))

    def _observe(self):
        # Refresh once per transition. Queries can reuse the inverse site map and mask.
        self._atoms = np.empty_like(self.sites, dtype=np.int32)
        self._atoms[self.sites] = self.lattice.ids
        silicon = self.species[self._atoms] == 14
        dest = self.lattice.neighbors[self.sites[:self.design.dopant_count]]
        editable = ~(silicon[dest] | self.protected[dest])
        available = np.arange(1, 4) <= self.settings.exposure - self.exposure
        self._legal = (editable[..., None] & available & (not self._done)).ravel()
        return site_observation(self.lattice, silicon, self.target, self.protected, self._atoms,
                                positions_A=self.positions.copy(), action_mask=self.action_masks().astype(np.int8),
                                budget=np.array([self.settings.actions - self.steps,
                                                 self.settings.exposure - self.exposure], np.int32))

    def _info(self, obs):
        si = self.sites[:self.design.dopant_count]
        # Off-target spill can leave the editable graph. Keep the actual
        # landing, but no legal matching distance exists from that product.
        defined = not self.protected[si].any()
        # A vector batch can mix protected and unprotected designs. Gymnasium
        # chooses the array dtype from the first result, so allow NaN in either case.
        distance = float(matching_distance(self.costs, si)) if defined else None
        info = dict(backend="irradiation", calibrated=False, physical_fabrication_s=None,
                    model_applicability_mask=obs["action_mask"].copy(),
                    structural_action_mask=self._legal.astype(np.int8),
                    model=self.model, beam_keV=self.beam_keV, beam_on_s=self.beam_on_s,
                    current_pA=self.probe.current_pA, fwhm_A=self.probe.fwhm_A,
                    temperature_K=300. if self.recoil is None else self.recoil.temperature_K,
                    bank_size=None if self.recoil is None else self.recoil.bank_size,
                    potential=None if self.recoil is None else self.recoil.potential,
                    initial_distance=self.initial_distance, distance=distance, distance_defined=defined,
                    occupied=int(self.target[si].sum()),
                    steps=self.steps, exposure=self.exposure)
        if self.model == "quantum_events_v1":
            info.update(library_sha256=self.recoil.digest, applicability="conditional collision library")
        elif self.measurements is not None:
            m = self.measurements
            info.update(source=m.source, preparation=m.preparation, temperature_K=m.temperature_K,
                        library_sha256=m.digest, applicability="observed first changes at a fixed focus")
        else:
            info["applicability"] = ("isolated Si, fitted thresholds" if self.recoil is None
                                     else "explicit uncalibrated recoil dynamics")
        return info

    def _channels(self, origin, dest, probe, keV):
        # Keep all three channels, including beam tails on protected carbons.
        lat = self.lattice
        return site_hazards(probe, lat.positions[lat.neighbors[origin]], lat.positions[dest], lat.box, lat.pbc, keV)

    def _command(self, action):
        if (self._done or not self.action_space.contains(action) or isinstance(action, (bool, np.bool_))
                or not self._legal[int(action)]):
            return None
        slot, direction, units = decode_action(int(action))
        dest = self.lattice.neighbors[self.sites[slot], direction]
        carbon = int(self._atoms[dest])
        return slot, direction, units, dest, carbon

    def _rates(self, action, alpha=None):
        if self.model == "screened_recoil_v1":
            raise ValueError("Estimate MD responses by independent exposure trials")
        command = self._command(action)
        if command is None:
            raise ValueError("Require an active episode and legal action")
        if self._coverage is not None and not self._coverage[int(action)]:
            raise ValueError("Unmeasured focus or dwell for this preparation")
        slot, direction, units, dest, carbon = command
        dwell = units*self.probe.dwell_s_per_unit
        bounds = None
        if self.recoil is not None:
            focus, pair = self.positions[carbon], (slot, carbon)
            rates = self.prepared.rates(self.probe, focus, pair=pair)
            if alpha is not None:
                bounds = self.prepared.first_event_bounds(self.probe, focus, dwell, pair, alpha)
        elif self.measurements is not None:
            origin = self.sites[slot]
            rates = self.measurements.rates(origin, dest)
            if alpha is not None:
                bounds = self.measurements.bounds(origin, dest, dwell, alpha)
        else:
            channels = self._channels(self.sites[0], dest, self.probe, self.beam_keV)
            rates = {"exchange": float(channels[direction, 0]),
                     "unintended exchange": float(np.delete(channels[:, 0], direction).sum()),
                     "knock-on": float(channels[:, 1].sum())}
        return rates, dwell, bounds

    def probabilities(self, action):
        """First-mark probabilities including censoring. No draws or state changes."""
        rates, dwell, _ = self._rates(action)
        return probabilities(rates, dwell)

    def rate_report(self, action, *, alpha=.05):
        """Per-second rates and simultaneous limits for one prespecified command.

        Limits are unavailable for the isolated threshold fit. They never cover
        systematic error in the physical or observation model.
        """
        if not 0 < alpha < 1:
            raise ValueError("Require 0 < alpha < 1")
        rates, dwell, bounds = self._rates(action, alpha)
        return dict(model=self.model, dwell_s=dwell, rates_s=rates,
                    probabilities=probabilities(rates, dwell), uncertainty=bounds)

    def _isolated(self, dest, dwell):
        rates = self._channels(self.sites[0], dest, self.probe, self.beam_keV)
        wait, hit = next_hit(rates.ravel(), dwell, self.np_random)
        if hit is None:
            return wait, []
        site = self.lattice.neighbors[self.sites[0], hit // 2]
        atom = int(self._atoms[site])
        damage = bool(hit % 2)
        return wait, [dict(atom=atom, time_s=wait, outcome="knock-on" if damage else "exchange",
                           exchanges=() if damage else ((0, atom),), damage=damage)]

    def step(self, action):
        if self._done:
            raise gym.error.ResetNeeded("Reset before irradiation")
        command = self._command(action)
        self.steps += 1
        event, delivered, requested, hits = "invalid", 0., 0., []
        pair = focus = None
        if command is not None and self._coverage is not None and not self._coverage[int(action)]:
            event = "unsupported"
        elif command is not None:
            slot, _, units, dest, carbon = command
            pair = (slot, carbon)
            focus = self.positions[carbon].copy()
            self.exposure += units
            requested = self.probe.dwell_s_per_unit * units
            if self.measurements is not None:
                delivered, hits = self.measurements.expose(dest, self._atoms, requested, self.np_random)
            elif self.recoil is None:
                delivered, hits = self._isolated(dest, requested)
            else:
                delivered, hits = self.prepared.expose(self.probe, focus, requested, self.np_random,
                                                       max_hits=self.max_hits)
            self.beam_on_s += delivered
            event = hits[-1]["outcome"] if hits else "miss"

        last = hits[-1] if hits else {}
        pairs = last.get("exchanges", ())
        measured = self.measurements is not None and command is not None
        no_successor = measured or last.get("continuation_supported") is False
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
        status = event if event in ("unsupported", "unresolved", "invalid") else "classified"
        damage = last.get("damage", False) if status == "classified" else None
        success = not violation and damage is False and bool(self.target[self.sites[:self.design.dopant_count]].all())
        terminated = bool(success or damage or violation)
        truncated = not terminated and (event == "unresolved" or no_successor or self.steps >= self.settings.actions
                                        or self.exposure >= self.settings.exposure)
        self._done = bool(terminated or truncated)
        obs = self._observe()
        info = self._info(obs)
        if no_successor:
            info["continuation_supported"] = False
        if event == "unsupported":
            info["reason"] = "Unmeasured focus or dwell for this preparation"
        # Vector environments can coerce None to False when stacking booleans.
        info.update(event=event, outcome_status=status, damage_known=damage is not None,
                    intended_pair=pair, focus_A=focus, hits=hits, success=success,
                    damage_source=("measured first-change counts" if measured else
                                   "modeled carbon knock-on" if self.recoil is None else "held MD response")
                                  if damage else None,
                    damage=damage, protected_violation=violation, requested_s=requested, delivered_s=delivered,
                    incident_electrons=incident_electrons(self.probe.current_pA, delivered),
                    observation_scope="last intact" if damage or damage is None else "current")
        return obs, float(success), terminated, truncated, info
