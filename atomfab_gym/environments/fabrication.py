"""Gymnasium entry point for user-designed synthetic fabrication episodes."""
import gymnasium as gym
import numpy as np
from gymnasium import spaces

from atomfab_gym.evaluation.structure_rewards import StructureRewards, custom_terms
from atomfab_gym.simulation.training_transitions import (
    FABRICATION_RATES, LABELS, SENSITIVE_RATES, STOCHASTIC, PreparationError, Transitions,
)
from .actions import decode_action, fabrication_spaces, site_action_mask, site_observation
from .design import RunSettings, StructureDesign, episode_target
from .lattice import Lattice, matching_distance


def validate_backend(design, backend):
    if backend not in ("fast", "hybrid"):
        raise ValueError("Choose fast or hybrid for site fabrication")
    # The default graphene repeat lengths must exceed twice the Tersoff cutoff.
    if backend == "hybrid" and (design.nx < 3 or design.ny < 2):
        raise ValueError("JAX MD requires at least 3 × 2 cells (nx >= 3, ny >= 2) for the Tersoff cutoff")


class FabricationEnv(gym.Env):
    """A fixed-size policy interface with freely chosen targets at episode boundaries.

    A training sampler takes a NumPy generator and returns a StructureDesign.
    A list of designs is sampled uniformly. Reserve si_slots for the largest design.
    A single fixed design needs neither a sampler nor explicit slots.

    Set manual=True to use each design's explicit initial sites. Otherwise starts
    are sampled at the configured displacement. Supply either reward_weights
    (StructureRewards) or reward_fn(RewardTransition) returning a finite scalar
    or named, signed components. Neither changes the transition law.

    With backend="hybrid", each proposed swap undergoes four JAX MD steps
    before acceptance. Coordinates, velocities and forces use persistent atom
    order. The fast default uses fixed sites and requires no physics extra.
    """

    metadata = {"render_modes": ["ansi", "rgb_array"], "render_fps": 3}

    def __init__(self, design: StructureDesign, settings: RunSettings = RunSettings(), *,
                 targets=None, si_slots=None, manual=False, reward_weights: StructureRewards | None = None,
                 reward_fn=None, render_mode=None, backend="fast"):
        super().__init__()
        validate_backend(design, backend)
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError("Choose ansi or rgb_array rendering")
        if reward_weights is not None and not isinstance(reward_weights, StructureRewards):
            raise TypeError("reward_weights must be StructureRewards")
        if reward_fn is not None and (not callable(reward_fn) or reward_weights is not None):
            raise ValueError("Supply either a callable reward_fn or reward_weights")
        self.render_mode = render_mode
        self.reward_fn = reward_fn
        self.design, self.settings, self.manual = design, settings, manual
        self.targets = targets if callable(targets) or targets is None else tuple(targets)
        if isinstance(self.targets, tuple) and not self.targets:
            raise ValueError("A training target list must contain a design")
        self.lattice = Lattice(design.nx, design.ny)
        sizes = [design.dopant_count]
        if isinstance(self.targets, tuple):
            sizes.extend(d.dopant_count for d in self.targets)
        self.si_slots = max(sizes) if si_slots is None else si_slots
        if type(self.si_slots) is not int or not max(sizes) <= self.si_slots <= len(self.lattice.ids):
            raise ValueError("Reserve enough silicon slots for the selected targets")
        if isinstance(self.targets, tuple):
            for d in self.targets:
                self._check_design(d)
        self.rates = FABRICATION_RATES if settings.scenario == "fabrication" else STOCHASTIC
        self.backend = backend
        self.transitions = Transitions(self.lattice, backend)
        self.weights = reward_weights or StructureRewards()
        self._done = True
        xyz = self.lattice.positions
        self._offsets = self.lattice.delta(xyz[self.lattice.neighbors] - xyz[:, None])
        n = len(self.lattice.ids)
        self.action_space, self.observation_space = fabrication_spaces(
            n, self.si_slots, settings,
            site_rates=spaces.Box(0., 1., (n, 3, 4), np.float32),
        )
        if backend == "hybrid":
            for key in ("positions", "velocities", "forces"):
                self.observation_space[key] = spaces.Box(-np.inf, np.inf, (n, 3), np.float64)

    def _check_design(self, design):
        if not isinstance(design, StructureDesign) or (design.nx, design.ny) != (
                self.design.nx, self.design.ny) or design.dopant_count > self.si_slots:
            raise ValueError("Training targets must fit the configured lattice and silicon slots")

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if options:
            raise ValueError("Declare targets and episode settings when constructing the environment")
        start_seed, scenario_seed = map(int, self.np_random.integers(2**63, size=2, dtype=np.uint64))
        rng = np.random.default_rng(start_seed)
        design = self.design
        if callable(self.targets):
            design = self.targets(rng)
        elif self.targets:
            design = self.targets[rng.integers(len(self.targets))]
        self._check_design(design)
        target = episode_target(design, self.settings, rng, manual=self.manual, lattice=self.lattice)
        if not self.manual:  # Manual starts are checked while constructing the route.
            self.lattice.validate(target)
        self.target = target
        self.target_mask = target.occupancy(self.lattice)
        self.editable = np.isin(self.lattice.ids, target.editable)
        self.sensitive = np.isin(self.lattice.ids, target.sensitive)
        self.target_costs = self.lattice.target_distances(target.editable, target.sites)
        self._scenario_seed = scenario_seed
        self.steps = self.exposure = self.damage = self.invalid_count = self._exchanges = 0
        self.success = False
        self._done = True
        try:
            self.transitions.reset(target, np.random.default_rng(scenario_seed))
        except (ValueError, FloatingPointError, OverflowError, RuntimeError) as err:
            raise PreparationError(f"{self.backend} starting specimen rejected: {err}") from err
        self._refresh()
        self.initial_distance = self.distance
        self._done = False
        self._rates = np.empty((len(self.lattice.ids), 3, 4), dtype=np.float32)
        for mask, law in ((~self.sensitive, self.rates),
                          (self.sensitive, SENSITIVE_RATES)):
            rates = np.column_stack((law.exchange, law.unintended, law.damage))
            self._rates[mask] = np.column_stack((rates, 1 - rates.sum(axis=1)))
        obs = self._observe()
        return obs, self._info("initial", obs)

    def _refresh(self):
        si = self.transitions.site_of_atom[:self.transitions.count]
        self.current = np.zeros(len(self.lattice.ids), dtype=bool)
        self.current[si] = True
        self.atom_at_site = np.empty(len(self.current), dtype=np.int32)
        self.atom_at_site[self.transitions.site_of_atom] = self.lattice.ids
        self.occupied = int(self.target_mask[si].sum())
        self.distance = matching_distance(self.target_costs, si)
        neighbors = self.lattice.neighbors[si]
        self.legal = self.editable[neighbors] & ~self.current[neighbors]

    def _info(self, event, obs):
        hybrid = self.backend == "hybrid"
        info = dict(mode=self.backend, transition_model=LABELS[self.backend], event=event,
                    success=self.success, initial_distance=self.initial_distance, distance=self.distance,
                    occupied=self.occupied, exposure=self.exposure, damage=self.damage,
                    invalid_count=self.invalid_count, remaining_dose=self.settings.exposure - self.exposure,
                    dose_limit=self.settings.exposure, exchange_law="synthetic", steps=self.steps)
        info.update(backend=self.backend, scenario=self.settings.scenario, synthetic_exchanges=self._exchanges,
                    damage_source="synthetic draw" if info["damage"] else None, persistent_structural_damage=None,
                    applicability=("synthetic swaps with short NVE propagation and site checks" if hybrid
                                   else "synthetic substitutional exchanges on fixed lattice sites"),
                    model_applicability_mask=obs["action_mask"].copy(),
                    remaining_actions=int(obs["budget"][0]), physical_fabrication_s=None)
        return info

    def action_masks(self):
        return site_action_mask(self.legal, self.si_slots, self.settings.exposure - self.exposure, self._done)

    def _observe(self):
        obs = site_observation(self.lattice, self.current, self.target_mask, ~self.editable,
                               self.atom_at_site,
                               budget=np.array([self.settings.actions - self.steps, self.settings.exposure - self.exposure], np.int32),
                               site_rates=self._rates.copy(), action_mask=self.action_masks().astype(np.int8))
        if self.backend == "hybrid":
            obs.update(positions=self.transitions.positions.copy(), velocities=self.transitions.velocities.copy(),
                       forces=self.transitions.forces.copy())
        return obs

    def step(self, action):
        if self._done:
            raise gym.error.ResetNeeded("Reset before taking another action")
        previous = self._observe() if self.reward_fn is not None else None
        distance, occupied, exposure = self.distance, self.occupied, self.exposure
        slot = direction = requested = site = focus = None
        protected_attempt = False
        if self.action_space.contains(action) and not isinstance(action, (bool, np.bool_)):
            slot, direction, requested = decode_action(int(action))
            if slot < self.transitions.count:
                site = int(self.transitions.site_of_atom[slot])
                focus = int(self.lattice.neighbors[site, direction])
                protected_attempt = not self.editable[focus]
        valid = focus is not None and self.legal[slot, direction] and requested <= self.settings.exposure - exposure
        dose = requested if valid else 0
        failure = actual = None
        event = "invalid"
        if valid:
            # Keep later draws paired even when an unintended landing consumes an extra draw.
            rng = np.random.default_rng(np.random.SeedSequence(self._scenario_seed, spawn_key=(self.steps,)))
            law = SENSITIVE_RATES if self.sensitive[focus] else self.rates
            try:
                event = self.transitions.apply(slot, focus, dose - 1, rng, law)
                actual = self.transitions.exchange_site
                if actual is not None:
                    self._refresh()
                    self._exchanges += 1
                    self.success = self.distance == 0 and self.transitions.verify()
            except (FloatingPointError, ValueError, OverflowError) as err:
                event, failure = "unstable", str(err)
                self.success = False
                self._refresh()

        self.steps += 1
        self.exposure += dose
        self.damage = int(event == "damage")
        self.invalid_count += int(not valid)
        terminated = bool(self.success or self.damage or failure is not None)
        truncated = not terminated and (self.steps >= self.settings.actions or self.exposure >= self.settings.exposure)
        self._done = terminated or truncated
        terms = self.weights.terms(distance, self.distance, occupied, self.occupied, self.success,
                                   dose, self.damage, not valid or failure is not None)
        reward = sum(terms.values())

        obs = self._observe()
        info = self._info(event, obs)
        info.update(reward_terms=terms, failure=failure, selected_site=focus if valid else None,
                    actual_site=actual, relaxation_fs=self.transitions.last_relaxation_fs if valid else 0.)
        intended, realized = self._displacements(site, direction, focus, actual) if valid else (None, None)
        info.update(silicon_slot=slot, neighbor_slot=direction, origin_site=site,
                    requested_site=focus, requested_exposure=requested, protected_attempt=protected_attempt,
                    action_legal=bool(valid),
                    beam_position_A=None if intended is None else tuple(self.lattice.positions[focus].tolist()),
                    step_exposure=dose,
                    intended_displacement_A=intended, realized_displacement_A=realized,
                    distance_before=distance, distance_delta=self.distance - distance,
                    occupied_before=occupied, occupancy_delta=self.occupied - occupied)

        if self.reward_fn is not None:
            integer = isinstance(action, (int, np.integer)) and not isinstance(action, (bool, np.bool_))
            encoded = int(action) if slot is not None or integer else None
            info["default_reward_terms"] = info.pop("reward_terms")
            info["reward_terms"] = custom_terms(self.reward_fn, previous, encoded, obs,
                                                 terminated, truncated, info)
            reward = sum(info["reward_terms"].values())
        return obs, reward, terminated, truncated, info

    def _displacements(self, origin, direction, focus, landing):
        intended = tuple(self._offsets[origin, direction].tolist())
        if landing is None:
            return intended, (0., 0., 0.)
        if landing == focus:
            return intended, intended
        other = self.lattice.neighbors[origin].tolist().index(landing)
        return intended, tuple(self._offsets[origin, other].tolist())

    def render(self):

        if self.render_mode is None:
            return None
        if not hasattr(self, "target"):
            raise gym.error.ResetNeeded("Reset before rendering")
        if self.render_mode == "ansi":
            return (f"{self.target.pattern} | Si {np.flatnonzero(self.current).tolist()} "
                    f"| target {list(self.target.sites)} | distance {self.distance} "
                    f"| actions {self.steps}/{self.settings.actions} | exposure {self.exposure}/{self.settings.exposure}")
        from atomfab_gym.visualization.report_html import lattice_rgb
        return lattice_rgb(self.lattice, self.current, self.target_mask,
                           self.editable, self.sensitive)

    def close(self):
        self._done = True
