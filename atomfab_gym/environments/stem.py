"""Observation-limited, dose-accounted simulated STEM operation."""

from copy import deepcopy
from dataclasses import asdict, replace

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from atomfab_gym.physics.beam_model import incident_electrons
from atomfab_gym.physics.microscope import ADFCamera, PulseMonitor
from atomfab_gym.simulation.stem import OPEN, PulseTrace, STEMResponse, STEMScenario
from .design import RunSettings, episode_target
from .lattice import Lattice


class STEMEnv(gym.Env):
    """Command a simulated instrument in nominal xy Å, with fixed +z incidence.

    A scan costs electrons and can induce changes. A pulse has no automatic
    stopping signal at a hop. An optional PulseMonitor can request blanking
    from noisy ADF counts. The last detector image is stale until the next
    scan. A stale image cannot authorize another pulse. Finish declares an
    endpoint and abort withdraws without a claim. Only the terminal score and offline
    audit use the hidden structure. Optional frozen loss images test the next
    decision. Further irradiation dynamics of a vacancy are unsupported.
    preserve_si specifies initial Si sites that must stay occupied at
    every exchange. Only their required locations are public. Movement
    is fully enabled and does not trigger a privileged stop or alert.
    With scan_order="raster", raster_bin=k integrates the probe over
    each native pixel and sums k by k blocks before Poisson sampling.
    The camera still specifies the physical scan and its full dose.
    None retains the original image projection.
    With scan_passes > 1 a scan splits its dwell across successive rasters.
    Observe the individual count frames and their sum after the last pass.
    This simulator cannot operate hardware.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 2}
    FINISH, SCAN, PULSE, ABORT = range(4)

    def __init__(self, design, *, manual=False, displacement=1, scenarios=(STEMScenario(),),
                 beam_keV=60., current_pA=35., camera=ADFCamera(pixel_dwell_s=20e-6), max_steps=32,
                 max_dwell_s=5., electron_budget=1e10, scan_order="interleaved", render_mode=None,
                 monitor=None, preserve_si=(), raster_bin=None, scan_passes=1):
        if render_mode not in (None, "rgb_array"):
            raise ValueError("Use rgb_array")
        if design.sensitive:
            raise ValueError("Synthetic sensitive-site probabilities have no STEM interpretation")
        if design.dopant_count > 3:
            raise ValueError("Interaction scenarios cover at most three substitutional Si")
        self.scenarios = tuple(scenarios)
        if not self.scenarios or any(not isinstance(s, STEMScenario) for s in self.scenarios):
            raise ValueError("Provide one or more STEMScenario instances")
        if design.dopant_count > 1 and any(s.interaction is None for s in self.scenarios):
            raise ValueError("Multi-Si requires explicit uncalibrated interaction scenarios")
        if type(max_steps) is not int or max_steps < 1 or type(displacement) is not int or displacement < 1:
            raise ValueError("Use positive integer step and displacement limits")
        if not np.isfinite([max_dwell_s, electron_budget]).all() or min(max_dwell_s, electron_budget) <= 0:
            raise ValueError("Specify a positive maximum dwell in s and electron budget")
        self.camera = camera
        if (type(scan_passes) is not int or scan_passes < 1
                or (scan_passes > 1 and scan_order != "raster")):
            raise ValueError("Multiple scan passes require raster order and a positive integer count")
        self.scan_passes = scan_passes
        self.scan_cost = camera.electron_rate * camera.duration_s
        if camera.current_pA <= 0 or self.scan_cost > electron_budget:
            raise ValueError("Need a positive camera current and budget for a scan")
        self.max_steps, self.electron_budget = max_steps, float(electron_budget)
        self.beam_keV, self.current_pA = beam_keV, current_pA
        self.max_dwell_s, self.manual, self.render_mode = max_dwell_s, manual, render_mode
        self.lattice = lat = Lattice(design.nx, design.ny, pbc=OPEN, bond=1.42)
        # The field boundary is not a physical graphene edge. Limit start/goal
        # generation to complete neighborhoods, and censor exits during exposure.
        edge = {i for i, row in enumerate(lat.neighbors) if len(row) < 3}
        if edge.intersection(design.target + ((design.initial or ()) if manual else ())):
            raise ValueError("Use interior start and target sites with three visible neighbors")
        self.design = design
        keep = tuple(preserve_si)
        if (any(isinstance(i, bool) or not isinstance(i, (int, np.integer))
                or i not in design.target for i in keep)
                or len(keep) != len(set(keep)) or len(keep) >= design.dopant_count):
            raise ValueError("preserve_si needs distinct target Si sites and at least one mobile Si")
        self.preserve_si = tuple(sorted(map(int, keep)))
        initial = design.initial if manual else None
        if manual and not set(keep).issubset(initial or ()):
            raise ValueError("Manual starts must contain every Si to preserve")
        # Only the preparation graph excludes the occupied spectator sites.
        # Exposure always uses the original lattice and the full set of Si.
        self._field = replace(design, target=tuple(i for i in design.target if i not in keep),
                              initial=None if initial is None else tuple(i for i in initial if i not in keep),
                              protected=tuple(edge.union(design.protected, keep)))
        # Reuse only the reverse graph generator. Multiple changes can occur in
        # one pulse, so its route budget is independent of the instrument budget.
        capacity = len(lat.ids) * design.dopant_count
        self._start = RunSettings(displacement, capacity, capacity)
        self._responses = [STEMResponse(lat, s, beam_keV, current_pA, scan_order=scan_order,
                                        raster_bin=raster_bin)
                           for s in self.scenarios]
        shape = self._responses[0].image_shape(camera)
        self._detector = camera.cross_sections(beam_keV, np.array([12., 28.085]), np.array([6, 14]))
        self._delay_limit = max(s.blank_delay_s for s in self.scenarios)
        max_age = max(max_dwell_s + s.blank_delay_s + s.settle_s for s in self.scenarios)
        self.action_space = spaces.Dict(
            operation=spaces.Discrete(4),
            xy_A=spaces.Box(np.zeros(2), lat.box[:2], dtype=np.float64),
            dwell_s=spaces.Box(0., float(max_dwell_s), shape=(), dtype=np.float64))
        self.observation_space = spaces.Dict(
            image=spaces.Box(0, np.iinfo(np.int32).max, shape, np.int32),
            image_valid=spaces.Discrete(2),
            image_age_s=spaces.Box(0., float(max_age), shape=(), dtype=np.float64),
            max_pulse_s=spaces.Box(0., float(max_dwell_s), shape=(), dtype=np.float64),
            budget=spaces.Box(np.zeros(2), np.array([max_steps, electron_budget]), dtype=np.float64),
            operation_mask=spaces.MultiBinary(4),
            target_si=spaces.MultiBinary(len(lat.ids)),
            protected=spaces.MultiBinary(len(lat.ids)))
        if scan_passes > 1:
            self.observation_space["scan_frames"] = spaces.Box(
                0, np.iinfo(np.int32).max, (scan_passes, *shape), np.int32)
        if self.preserve_si:
            self.observation_space["preserve_si"] = spaces.MultiBinary(len(lat.ids))
        self.monitor = monitor
        if monitor is not None:
            if not isinstance(monitor, PulseMonitor):
                raise ValueError("Expected a PulseMonitor or None")
            n = len(monitor.sample_times(max_dwell_s))
            if n < 1 or (monitor.relative_rise is not None and n < 2):
                raise ValueError("Maximum dwell is too short for the configured detector readout")
            self.observation_space["pulse_counts"] = spaces.Box(0, 2**53-1, (n,), np.int64)
            self.observation_space["pulse_samples"] = spaces.Discrete(n+1)
            self.observation_space["pulse_trigger"] = spaces.Discrete(2)
        self._done = True

    @staticmethod
    def command(operation, xy_A=(0., 0.), dwell_s=0.):
        """Construct a Gym action. Only PULSE uses xy_A and dwell_s."""
        return dict(operation=operation, xy_A=np.asarray(xy_A, float), dwell_s=np.asarray(dwell_s, float))

    def preservation_limits(self):
        """Offline success ceilings for one mobile Si, in scenario panel order.

        Includes scans, blanking delay, command count and charge limits.
        Evaluates every possible starting address without reading a reset,
        the selected scenario or a hidden state. Conditional on each model.
        """
        moving = set(self.design.target) - set(self.preserve_si)
        if len(moving) != 1:
            raise ValueError("Preservation limits require one mobile Si")
        goal, = moving
        limits = []
        for model in self._responses:
            center = self.lattice.positions[:1]
            peak = model.pulse_flux(center, center[0, :2])[0]/incident_electrons(self.current_pA, 1.)
            imaging = (1/np.prod(model.box[:2]) if model.scan_order == "interleaved"
                       else 4*np.log(2)/(np.pi*self.camera.fwhm_A**2))
            pulse = incident_electrons(self.current_pA, self.max_dwell_s + model.scenario.blank_delay_s)
            fluence = 0.
            # Each pulse needs a preceding image and success requires a
            # fresh final image and one declaration. Relax other restrictions.
            for scans in range(1, self.max_steps):
                cost = scans*self.scan_cost
                if cost > self.electron_budget:
                    break
                pulses = min(scans-1, self.max_steps-scans-1)
                charge = min(pulses*pulse, self.electron_budget-cost)
                fluence = max(fluence, imaging*cost + peak*charge)
            table = model.preservation_limits(goal, preserve_si=self.preserve_si,
                                              protected=self.design.protected,
                                              peak_fluence_e_A2=fluence)
            limits.append(dict(peak_fluence_e_A2=float(fluence), by_start=table))
        return tuple(limits)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if options:
            raise ValueError("Select the design, preparation and scenario panel in the constructor")
        self._done = True
        # Use independent random streams for specimen, episode parameters, detector,
        # pointing and each action. No future randomness is available to a policy.
        self._seed = int(self.np_random.integers(2**63, dtype=np.uint64))
        target = episode_target(self._field, self._start, self._rng(0),
                                manual=self.manual, lattice=self.lattice)
        self._sites = self._initial = tuple(sorted(target.initial + self.preserve_si))
        self._response = self._responses[self._rng(1).integers(len(self._responses))]
        self._records = []
        self._steps = 0
        self._spent = self._time = self._live = self._scan_electrons = 0.
        self._fluence = np.zeros(len(self.lattice.ids))
        self._violation = False
        self._departed = False
        self._vacancy = None
        self._stop = None
        self._age = None
        self._frame = np.zeros(self.observation_space["image"].shape, np.int32)
        if self.scan_passes > 1:
            self._frames = np.zeros(self.observation_space["scan_frames"].shape, np.int32)
        self._trace = None
        self._done = False
        return self._observe(), self._receipt()

    def _rng(self, *key):
        return np.random.default_rng(np.random.SeedSequence(self._seed, spawn_key=key))

    def _observe(self):
        lat = self.lattice
        remaining = max(0., self.electron_budget - self._spent)
        limit = remaining / incident_electrons(self.current_pA, 1.) - self._delay_limit
        limit = min(self.max_dwell_s, max(0., limit))
        if incident_electrons(self.current_pA, limit + self._delay_limit) > remaining:
            limit = max(0., np.nextafter(limit, 0.))
        if self._age != 0 or self._done:
            limit = 0.
        mask = np.array([True, remaining >= self.scan_cost, limit > 0, True], np.int8)
        if self._done:
            mask[:] = 0
        obs = dict(image=self._frame.copy(), image_valid=int(self._age is not None),
                   image_age_s=np.asarray(self._age or 0.),
                   max_pulse_s=np.asarray(limit, float),
                   budget=np.array([self.max_steps-self._steps, remaining]), operation_mask=mask,
                   target_si=np.isin(lat.ids, self.design.target).astype(np.int8),
                   protected=np.isin(lat.ids, self.design.protected).astype(np.int8))
        if self.scan_passes > 1:
            obs["scan_frames"] = self._frames.copy()
        if self.preserve_si:
            obs["preserve_si"] = np.isin(lat.ids, self.preserve_si).astype(np.int8)
        if self.monitor is not None:
            counts = np.zeros(self.observation_space["pulse_counts"].shape, np.int64)
            n = 0
            if self._trace is not None:
                n = len(self._trace.counts)
                counts[:n] = self._trace.counts
            obs.update(pulse_counts=counts, pulse_samples=n, pulse_trigger=int(
                self._trace is not None and self._trace.trigger_s is not None))
        return obs

    def _receipt(self, *, delivered=0., cost=0., status="ready"):
        return dict(model="stem_sensitivity_v1", calibrated=False, status=status,
                    delivered_s=delivered, incident_electrons=cost, elapsed_s=self._time,
                    beam_on_s=self._live,
                    total_electrons=self._spent, imaging_electrons=self._scan_electrons)

    def step(self, action):
        if self._done:
            raise gym.error.ResetNeeded("Reset before giving another command")
        if not isinstance(action, dict) or set(action) != set(self.action_space.spaces):
            raise ValueError("Supply operation, xy_A and dwell_s")
        cmd = self.command(**action)
        if not self.action_space.contains(cmd) or isinstance(cmd["operation"], (bool, np.bool_)):
            raise ValueError("Invalid STEM command or units")
        op = int(cmd["operation"])
        request = float(cmd["dwell_s"]) if op == self.PULSE else 0.
        if op == self.PULSE and request <= 0:
            raise ValueError("A pulse requires positive dwell_s")
        self._steps += 1
        response = self._response
        reason, delivered, cost = None, 0., 0.
        events, focus = [], None
        trace = None
        status = "delivered"
        if op == self.FINISH:
            reason, status = "declared", "declared"
        elif op == self.ABORT:
            reason, status = "aborted", "aborted"
        elif op == self.PULSE and self._age != 0:
            status = "scan required"
        else:
            scan = op == self.SCAN
            # Reserve worst-case blanking overrun without revealing which scenario
            # was drawn. Never silently clip the requested dwell.
            reserve = self.scan_cost if scan else incident_electrons(
                self.current_pA, request + self._delay_limit)
            if reserve > self.electron_budget - self._spent:
                status = "over budget"
            elif not scan and self._vacancy is not None:
                # Score the decision, before extrapolating into a second pulse.
                # The controller received the same command mask as on intact Si.
                reason, status = "pulse after loss", "outside response model"
            else:
                if scan:
                    delivered, cost = self.camera.duration_s, self.scan_cost
                    self._scan_electrons += cost
                else:
                    delivered = request + response.scenario.blank_delay_s
                    cost = incident_electrons(self.current_pA, delivered)
                    self._time += response.scenario.settle_s
                    focus = response.scenario.field_scale*cmd["xy_A"] + self._rng(3*self._steps).normal(
                        0., response.scenario.pointing_std_A, 2)
                    if self.monitor is not None:
                        trace = PulseTrace(self.monitor, request, response.scenario.blank_delay_s,
                                           self._detector, self._rng(3*self._steps+2, 1))
                rng = self._rng(3*self._steps+1)
                if scan and self.scan_passes > 1:
                    batch = response.sample_raster(
                        self._sites, self.camera, rng, start=self._time, passes=self.scan_passes,
                        fluence=self._fluence, vacancy=self._vacancy)
                    self._sites, events = batch["last_intact"], batch["events"]
                    expected, reason = batch["expected"], batch["reason"]
                else:
                    self._sites, events, expected, reason = response.expose(
                        self._sites, self._time, delivered, rng, focus=focus,
                        camera=self.camera if scan else None, detector_areas=self._detector,
                        fluence=self._fluence, trace=trace, vacancy=self._vacancy)
                if events and events[-1][1].kind == "knock-on" and reason is None:
                    self._vacancy = events[-1][1].site
                if not scan:
                    if trace is not None:
                        # On censoring without a prior trigger reserve full live time.
                        # The unavailable tail cannot produce an observable trace.
                        delivered = trace.deadline
                        cost = incident_electrons(self.current_pA, delivered)
                        self._trace = trace if reason is None else None
                    self._age = delivered + response.scenario.settle_s
                self._violation |= any(m.kind == "exchange" and m.site in self.design.protected
                                       for _, m in events)
                self._departed |= any(m.origin in self.preserve_si for _, m in events)
                self._time += delivered
                self._live += delivered
                self._spent += cost
                if scan and reason is None:
                    counts = self._rng(3*self._steps+2).poisson(expected)
                    if self.scan_passes > 1:
                        self._frames = counts.clip(0, np.iinfo(np.int32).max).astype(np.int32)
                        counts = self._frames.sum(axis=0)
                    self._frame = counts.clip(0, np.iinfo(np.int32).max).astype(np.int32)
                    self._age = 0.
                if reason is not None:
                    status = "outside intact model"
                    self._frame.fill(0)
                    if self.scan_passes > 1:
                        self._frames.fill(0)
                    self._age = None
        terminal = reason in ("declared", "aborted", "damage", "knock-on", "reconstruction",
                              "pulse after loss")
        if reason is None and self._steps >= self.max_steps:
            reason = "step limit"
        self._done, self._stop = reason is not None, reason
        truncated = self._done and not terminal
        endpoint = (reason == "declared" and self._vacancy is None and self._sites == self.design.target
                    and not self._violation and self._age == 0.)
        success = endpoint and not self._departed
        self._endpoint = endpoint
        receipt = self._receipt(delivered=delivered, cost=cost, status=status)
        self._records.append(dict(operation=op, request_s=request, success=success,
                                  requested_xy_A=cmd["xy_A"].tolist() if op == self.PULSE else None,
                                  actual_xy_A=None if focus is None else focus.tolist(),
                                  events=[dict(time_s=t, **asdict(mark)) for t, mark in events],
                                  sites=self._sites if self._vacancy is None else None, **receipt))
        if trace is not None:
            could_stop = (self.monitor.relative_rise is not None and trace.trigger_s is None
                          and len(trace.ends) >= max(2, len(trace.counts)+1))
            self._records[-1].update(pulse_counts=list(trace.counts), trigger_s=trace.trigger_s,
                                     censored_delivery=could_stop and reason not in (None, "step limit"))
        return self._observe(), float(success), terminal, truncated, receipt

    def audit(self):
        """Evaluation truth for a finished episode only. Excludes seeds and future draws."""
        if not self._done or not getattr(self, "_stop", None):
            raise RuntimeError("Finish the episode before requesting the audit")
        known = self._vacancy is None and self._stop in ("declared", "aborted", "step limit")
        damage = True if self._vacancy is not None or self._stop in ("damage", "knock-on") else (
            False if known else None)
        result = dict(initial=self._initial, target=self.design.target, last_intact=self._sites,
                    success=self._records[-1]["success"], beam_keV=self.beam_keV,
                    current_pA=self.current_pA, camera=asdict(self.camera),
                    scan_order=self._response.scan_order,
                    supported_fluence_e_A2=self._fluence.tolist(),
                    full_fluence=known or self._vacancy is not None,
                    final=self._sites if known else None, reason=self._stop, damage=damage,
                    protected_violation=self._violation, scenario=asdict(self._response.scenario),
                    records=deepcopy(self._records))
        if self._response.raster_bin is not None:
            result["raster_bin"] = self._response.raster_bin
        if self.scan_passes > 1:
            result["scan_passes"] = self.scan_passes
        if self.monitor is not None:
            result["monitor"] = asdict(self.monitor)
        if self._vacancy is not None:
            result["missing_carbon"] = self._vacancy
        if self.preserve_si:
            result.update(preserve_si=self.preserve_si, spectator_departed=self._departed,
                          endpoint_success=self._endpoint)
        return result

    def render(self):
        """View only the last ADF counts, with monotone square-root contrast."""
        if self.render_mode == "rgb_array":
            image = np.sqrt(self._frame.astype(float))
            pixels = (255*image/max(image.max(), 1.)).astype(np.uint8)
            return np.repeat(pixels[..., None], 3, axis=2)


class STEMBoxActions(gym.ActionWrapper, gym.utils.RecordConstructorArgs):
    """Optional fixed Box interface for learners without mixed action spaces.

    Four values in [-1, 1] encode operation, x, y and requested dwell.
    Equal consecutive bins encode FINISH, SCAN, PULSE and ABORT. The
    requested minimum dwell is a training choice. Budget and legality checks
    remain with the instrument, with no automatic masking or retargeting.
    """

    def __init__(self, env, *, min_dwell_s):
        gym.utils.RecordConstructorArgs.__init__(self, min_dwell_s=min_dwell_s)
        gym.ActionWrapper.__init__(self, env)
        if not isinstance(env.unwrapped, STEMEnv) or not 0 < min_dwell_s <= env.unwrapped.max_dwell_s:
            raise ValueError("Use a STEM environment and positive minimum dwell within the pulse limit")
        self.min_dwell_s = float(min_dwell_s)
        self.action_space = spaces.Box(-1., 1., shape=(4,), dtype=np.float32)

    def action(self, action):
        x = np.asarray(action, dtype=float)
        if x.shape != (4,) or not np.all(abs(x) <= 1):
            raise ValueError("Expected four finite action components in [-1, 1]")
        u = (x+1)/2
        op = min(int(4*u[0]), 3)
        if op != STEMEnv.PULSE:
            return STEMEnv.command(op)
        field = self.env.action_space["xy_A"].high
        dwell = (1-u[3])*self.min_dwell_s + u[3]*self.env.unwrapped.max_dwell_s
        return STEMEnv.command(op, u[1:3]*field, dwell)
