"""Offline stratified recoil experiments and a force-free, first-change clock.

Each library is conditional on one registered preparation and one electronic
method. A recorded impulse or a hand-picked trajectory is not a random trial.
"""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import betaincinv

from atomfab_gym.environments.lattice import Lattice
from atomfab_gym.evaluation.structural_analysis import analyze
from atomfab_gym.physics.literature_rates import normal_flux
from atomfab_gym.physics.probe import ElasticCollisions
from atomfab_gym.physics.units import FS
from .collision_response import (
    AXIS, can_verify_product, classify, endpoint, local_cache, next_hit, verify_product,
)
from .first_events import _finite_race, probabilities, uncertainty


def _outcome(row, pair):
    if pair is not None and row["outcome"] == "exchange" and row["exchanges"] != [list(pair)]:
        return "unintended exchange"
    return row["outcome"]


def _encoded(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _array(x):
    a = np.array(x, dtype=float, copy=True)
    if not np.isfinite(a).all():
        raise ValueError("Nonfinite atomic data")
    a.flags.writeable = False
    return a


class RecoilStudy:
    """Fixed thermal quadrature and angular grid for independent offline calculations.

    Positions and velocities use persistent atom order, Å and fs. Supply equally
    weighted (positions, velocities) pairs for thermal phases. At zero temperature
    the default is one stationary phase. Use distinct seeds for independent fits.
    """

    def __init__(self, *, nx, ny, bond_A, vacuum_A, species, positions_A, potential,
                 beam_keV, seed, temperature_K=0., phases=None, min_angle_deg=75.,
                 x_splits=(.75, .90, .97), sectors=2, dt_fs=.5, response_fs=160., hold_fs=16.):
        if any(type(i) is not int or i < 1 for i in (nx, ny, sectors)) or type(seed) is not int or seed < 0:
            raise ValueError("Require positive dimensions, sectors and a nonnegative integer seed")
        values = [bond_A, vacuum_A, beam_keV, min_angle_deg, dt_fs, response_fs, hold_fs]
        if (not isinstance(potential, str) or not potential.strip() or not np.isfinite([*values, temperature_K]).all()
                or min(values) <= 0 or min_angle_deg >= 180 or temperature_K < 0):
            raise ValueError("Specify the force protocol, beam, positive lengths and times and valid temperature")
        ticks = np.array([response_fs, hold_fs]) / dt_fs
        if not np.allclose(ticks, ticks.round(), atol=1e-9, rtol=0) or not 2 <= ticks[1] <= ticks[0]:
            raise ValueError("Use whole integration steps and at least two hold samples")
        self.steps, self.tail = map(round, ticks)
        self.lattice = lat = Lattice(nx, ny, bond=bond_A, vacuum=vacuum_A)
        self.species = z = np.array(species, copy=True)
        if z.shape != lat.ids.shape or z.dtype.kind not in 'iu' or set(z) != {6, 14}:
            raise ValueError("Require a complete C/Si sheet")
        z.flags.writeable = False
        self.positions = _array(positions_A)
        self.structure = st = analyze(lat, self.positions, z)
        if not st.intact or st.collision:
            raise ValueError("Require a registered substitutional basin")
        self.offsets = lat.delta(self.positions[np.argsort(st.site)] - lat.positions)
        if phases is None:
            if temperature_K:
                raise ValueError("Supply explicit phases at nonzero temperature")
            phases = [(self.positions, np.zeros_like(self.positions))]
        self.phases = tuple((_array(x), _array(v)) for x, v in phases)
        if not self.phases:
            raise ValueError("Empty phase ensemble")
        edges = np.array([np.sin(np.deg2rad(min_angle_deg)/2)**2, *x_splits, 1.])
        if not np.isfinite(edges).all() or (np.diff(edges) <= 0).any():
            raise ValueError("Use strictly increasing sin²(θ/2) splits inside the retained range")
        self.seed, self.sectors, self.edges = seed, sectors, edges
        self.masses = np.where(z == 6, 12.011, 28.085)
        self.laws = []
        for x, v in self.phases:
            s = analyze(lat, x, z, site_shift=self.offsets)
            if (v.shape != x.shape or not s.intact or s.collision or not np.array_equal(s.site, st.site)
                    or np.any((s.height * st.height < 0) & (z == 14))):
                raise ValueError("Every phase must preserve the prepared basin and atom order")
            self.laws.append(ElasticCollisions(beam_keV, AXIS, self.masses, z, v))
        integrals = np.array([[law.cross_section(t) for t in edges] for law in self.laws])
        weights = -np.diff(integrals, axis=1).transpose(0, 2, 1)
        if not np.isfinite(weights).all() or np.any(weights <= 0):
            raise ValueError("Degenerate scattering cells")
        self.sections = np.repeat(weights, sectors, axis=2) / (sectors * len(self.phases))
        self.sections.flags.writeable = False
        self.protocol = dict(nx=nx, ny=ny, bond_A=bond_A, vacuum_A=vacuum_A, species=z.tolist(),
                             positions_A=self.positions.tolist(), potential=potential, seed=seed,
                             beam_keV=beam_keV, temperature_K=temperature_K, min_angle_deg=min_angle_deg,
                             phases=[[x.tolist(), v.tolist()] for x, v in self.phases],
                             x_splits=list(x_splits), sectors=sectors, dt_fs=dt_fs,
                             response_fs=response_fs, hold_fs=hold_fs)
        self.digest = sha256(_encoded(self.protocol)).hexdigest()

    def draw(self, key):
        """Return (x, φ, Δv) for (phase, atom, angular cell, independent replicate)."""
        phase, atom, cell, repeat = key
        if (any(type(i) is not int or i < 0 for i in key)
                or any(i >= n for i, n in zip(key, self.sections.shape))):
            raise ValueError("Invalid trial key")
        site = int(self.structure.site[atom])
        rng = np.random.default_rng(np.random.SeedSequence(self.seed, spawn_key=(phase, site, cell, repeat)))
        band, sector = divmod(cell, self.sectors)
        lo, hi = self.edges[band:band+2]
        law = self.laws[phase]
        target = rng.uniform(law.cross_section(hi)[atom], law.cross_section(lo)[atom])
        x = brentq(lambda u: law.cross_section(u)[atom] - target, lo, hi)
        phi = (sector + rng.random()) * (2*np.pi/self.sectors)
        return x, phi, law.impulse(atom, x, phi)

    def failure(self, key, reason):
        """Keep an attempted but unresolved calculation in its original stratum."""
        x, phi, _ = self.draw(key)
        return dict(key=list(key), study=self.digest, cm_x=x, cm_phi_rad=phi,
                    outcome="unresolved", reason=str(reason))

    def verify(self, key, trace, relax, *, outcomes_only=False):
        """Audit an NVE trajectory. relax(x) must return coordinates and forces
        from a minimum of x with the same force provider. Use failure() for SCF
        failures. Every trajectory starts immediately after the impulse.

        With outcomes_only=True, stop after the first complete window if
        every continuation must remain unresolved under this verifier.
        The observation still counts. A shortened trace cannot diagnose
        late reactions, and its reason, duration and digest can differ.
        Controls and all potentially resolvable events keep their checks.
        """
        row = self.failure(key, "missing second window")
        p, a = key[:2]
        x, v = self.phases[p]
        kicked = v.copy()
        kicked[a] += self.draw(key)[2]
        return self._audit(x, kicked, row, trace, relax, outcomes_only=outcomes_only)

    def verify_control(self, phase, trace, relax):
        """Test unforced persistence through both windows and final relaxation."""
        if type(phase) is not int or not 0 <= phase < len(self.phases):
            raise ValueError("Unknown phase")
        row = dict(control_phase=phase, study=self.digest, outcome="unresolved",
                   reason="missing second window")
        x, v = self.phases[phase]
        return self._audit(x, v, row, trace, relax)

    def _audit(self, x, kicked, row, trace, relax, *, outcomes_only=False):
        xyz, vel, f, energy, t = (np.asarray(trace[k]) for k in
                                  ("unwrapped", "velocities", "forces", "energy", "time_fs"))
        lat, z = self.lattice, self.species
        if (not np.array_equal(trace["species"], z) or not np.array_equal(trace["pbc"], lat.pbc)
                or not np.allclose(trace["box"], lat.box, rtol=0, atol=1e-10)
                or len(t) not in (self.steps+1, 2*self.steps+1)
                or t.ndim != 1 or xyz.shape != (len(t), *x.shape) or vel.shape != xyz.shape
                or f.shape != xyz.shape or energy.shape != (len(t), 2)
                or not np.allclose(t, np.arange(len(t))*self.protocol["dt_fs"], atol=1e-9, rtol=0)
                or not np.allclose(xyz[0], x, atol=1e-10, rtol=0)
                or not np.allclose(vel[0], kicked, atol=1e-10, rtol=0)):
            raise ValueError("Trajectory does not match the requested preparation, impulse or time grid")
        if not all(np.isfinite(arr).all() for arr in (xyz, vel, f, energy)):
            return dict(row, reason="nonfinite trajectory")
        dt = self.protocol["dt_fs"]
        m = self.masses[:, None]*FS**2
        # A new electronic solve at the same nuclear state can give a slightly
        # different gradient. Keep both forces at the restart, without smoothing.
        outgoing = f[:-1]
        potential = energy.sum(1)
        if "restart" in trace:
            j = self.steps
            grad, e = trace["restart"]
            grad = _array(grad)
            if len(t) != 2*j+1 or grad.shape != x.shape or not np.isfinite(e):
                raise ValueError("Expected a second-window restart force and potential energy")
            delta = float(np.max(np.linalg.norm(grad-f[j], axis=1)))
            row["restart_force_delta_eV_A"] = delta
            if delta > .02:
                return dict(row, reason="restart force discrepancy exceeds relaxation tolerance")
            outgoing = outgoing.copy()
            outgoing[j] = grad
            potential = np.append(potential, e + energy[j, 1])
        if (not np.allclose(energy[:, 1], .5*(m*vel**2).sum((1, 2)), rtol=1e-7, atol=1e-8)
                or not np.allclose(np.diff(xyz, axis=0), dt*vel[:-1]+.5*dt**2*outgoing/m, atol=1e-8, rtol=0)
                or not np.allclose(np.diff(vel, axis=0), .5*dt*(outgoing+f[1:])/m, atol=1e-8, rtol=0)):
            raise ValueError("Inconsistent masses, kinetic energy or Verlet trajectory")
        digest = sha256()
        for arr in (xyz, vel, f, energy, t, *trace.get("restart", ())):
            digest.update(np.ascontiguousarray(arr, dtype="<f8"))
        row["nve_sha256"] = digest.hexdigest()
        error = float(np.max(np.abs(potential-potential[0])))
        row.update(nve_excursion_eV=error, md_fs=float(t[-1]))
        # The nuclei have open z boundaries but electronic providers can repeat
        # the slab. Beyond this bisector a periodic image is closer than the sheet.
        height = xyz[:, :, 2] - np.median(xyz[:, :, 2], axis=1, keepdims=True)
        row["max_height_A"] = float(np.max(np.abs(height)))
        if row["max_height_A"] >= lat.box[2]/2:
            return dict(row, reason="possible periodic image interaction")
        if error > .1:
            return dict(row, reason="NVE energy tolerance exceeded")
        start = {"unwrapped": x}, analyze(lat, x, z, site_shift=self.offsets)
        hold = []
        for end in range(self.steps, len(t), self.steps):
            for i in range(end-self.tail+1, end+1):
                frame = dict(unwrapped=xyz[i], velocities=vel[i])
                hold.append(endpoint(lat, z, start, frame, self.positions, basin_offsets=self.offsets))
            label = classify(hold, complete=True, initial_sites=start[1].site)
            if end == self.steps:
                row["first_window"] = label
                if (label != "no change" or "control_phase" in row) and len(t) == end+1:
                    # A later change of label fails the agreement check below.
                    # Keeping this label would fail verify_product instead.
                    if outcomes_only and not can_verify_product(label):
                        return dict(row, reason="no verifiable product in first window")
                    return row
            elif label != row["first_window"]:
                return dict(row, reason="inconsistent verification windows")
            elif "control_phase" in row:
                last = classify(hold[-self.tail:], complete=True, initial_sites=start[1].site)
                row["second_window"] = last
                if last != "no change":
                    return dict(row, reason="unforced change in the second window")

        def minimum(final):
            product, forces = map(_array, relax(final))
            if forces.shape != x.shape:
                raise ValueError("Expected one force vector per nucleus")
            fmax = float(np.linalg.norm(forces, axis=1).max())
            return product, analyze(lat, product, z), fmax

        row.pop("reason")
        row["positions_A"] = xyz[-1]
        result = verify_product(lat, z, self.positions, self.structure, hold, label, row, minimum)
        product = result.pop("positions_A")
        if result.get("max_force_eV_A", 0.) > .02:
            result.update(outcome="unresolved", reason="unconverged relaxation")
            result.pop("exchanges", None)
            result.pop("damage", None)
        if result["outcome"] in ("exchange", "buckling inversion"):
            result["positions_A"] = product.tolist()
        return result


class EventLibrary:
    """A frozen empirical collision measure. Build a new instance after adding trials.

    No interpolation across methods, geometries or energies. Missing cells have
    their full collision hazard and produce an unresolved, censored observation.
    """

    model_id = "quantum_events_v1"

    def __init__(self, study, records, *, controls=()):
        self.study = study
        params = study.protocol
        self.potential = params["potential"]
        self.temperature_K = params["temperature_K"]
        self.bond_A, self.vacuum_A = params["bond_A"], params["vacuum_A"]
        self.positions, self.structure = study.positions, study.structure
        if sha256(_encoded(params)).hexdigest() != study.digest:
            raise ValueError("Study protocol changed")
        controls = sorted(controls, key=lambda r: r["control_phase"])
        phases = [r["control_phase"] for r in controls]
        if (len(set(phases)) != len(phases) or any(r["study"] != study.digest for r in controls)
                or any(i not in range(len(study.phases)) for i in phases)):
            raise ValueError("Mismatched or duplicate zero-impulse control")
        self.controls_passed = len(controls) == len(study.phases) and all(
            c["outcome"] == "no change" and c.get("first_window") == c.get("second_window") == "no change"
            and np.isclose(c["md_fs"], 2*params["response_fs"], rtol=0, atol=1e-9)
            and c["nve_excursion_eV"] <= .1
            and c["max_force_eV_A"] <= .02 and "nve_sha256" in c for c in controls
        )
        grouped = defaultdict(list)
        for row in sorted(records, key=lambda r: tuple(r["key"])):
            key = tuple(row["key"])
            x, phi, _ = study.draw(key)
            if (row["study"] != study.digest or abs(x-row["cm_x"]) > 1e-12
                    or abs(phi-row["cm_phi_rad"]) > 1e-12 or key[-1] != len(grouped[key[:3]])):
                raise ValueError("Mismatched, missing or duplicate trial")
            if row["outcome"] not in ("exchange", "damage", "no change", "buckling inversion", "unresolved"):
                raise ValueError("Unknown event classification")
            if row["outcome"] != "unresolved" and ("nve_sha256" not in row or row["nve_excursion_eV"] > .1):
                raise ValueError("Missing or failed dynamics audit")
            self._check_product(row)
            grouped[key[:3]].append(json.loads(_encoded(row)))
        self._groups = dict(grouped)
        self.bank_size = sum(map(len, grouped.values()))
        self._snapshot = _encoded(dict(model=self.model_id, protocol=params, controls=controls,
                                       records=[r for g in grouped.values() for r in g]))
        self.digest = sha256(self._snapshot).hexdigest()
        self._clock = local_cache(self._clock, 128)

    def __getstate__(self):
        return {k: v for k, v in vars(self).items() if k != "_clock"}

    def __setstate__(self, state):
        vars(self).update(state)
        self._clock = local_cache(self._clock, 128)

    def _check_product(self, row):
        changed = row["outcome"] in ("exchange", "buckling inversion")
        pairs = row.get("exchanges", ())
        if changed != ("positions_A" in row) or bool(pairs) != (row["outcome"] == "exchange"):
            raise ValueError("Inconsistent event and product")
        if changed:
            s = self.study
            product = analyze(s.lattice, np.asarray(row["positions_A"]), s.species)
            expected = s.structure.site.copy()
            for a, b in pairs:
                if min(a, b) < 0 or s.species[a] != 14 or s.species[b] != 6:
                    raise ValueError("Require a Si–C pair")
                expected[[a, b]] = expected[[b, a]]
            if (not product.intact or product.collision or not np.array_equal(expected, product.site)
                    or row["max_force_eV_A"] > .02):
                raise ValueError("Invalid stored product")

    def save(self, path):
        """Write a portable, versioned JSON archive of verified records."""
        Path(path).write_bytes(self._snapshot)

    @classmethod
    def load(cls, path):
        """Load a trusted archive. Validation of electronic provenance remains external."""
        data = json.loads(Path(path).read_bytes())
        if data["model"] != cls.model_id:
            raise ValueError("Unknown event library version")
        return cls(RecoilStudy(**data["protocol"]), data["records"], controls=data.get("controls", ()))

    def extend(self, rows):
        """Update with additional independent trials without stale clock caches."""
        data = json.loads(self._snapshot)
        return EventLibrary(self.study, data["records"] + list(rows), controls=data["controls"])

    def _require_controls(self):
        if not self.controls_passed:
            raise ValueError("Missing or failed zero-impulse control. Only conditional diagnostics are available.")

    def prepare(self, lattice, species, positions, beam_keV, min_angle_deg):
        self._require_controls()
        s = self.study
        if (beam_keV != s.protocol["beam_keV"] or min_angle_deg != s.protocol["min_angle_deg"]
                or lattice.pbc != s.lattice.pbc or not np.array_equal(lattice.box, s.lattice.box)
                or not np.array_equal(lattice.positions, s.lattice.positions)
                or not np.array_equal(species, s.species) or not np.array_equal(positions, s.positions)):
            raise ValueError("Unmeasured preparation, energy or cutoff. Use the archived positions_A and atom IDs.")
        return self

    def hazards(self, probe, focus):
        """Per-phase, nucleus and cell collision rates in s⁻¹ before thinning."""
        s = self.study
        if probe.min_angle_deg != s.protocol["min_angle_deg"] or any(probe.drift_A_s):
            raise ValueError("Keep the archived cutoff and a stationary probe")
        if np.shape(focus) != (3,) or not np.isfinite(focus).all():
            raise ValueError("Supply a finite laboratory focus in Å")
        flux = [normal_flux(probe, x, focus, s.lattice.box, s.lattice.pbc) for x, _ in s.phases]
        return s.sections * np.array(flux)[:, :, None]

    def priorities(self, probe, focus):
        """Next trial keys, ranked by rate and empirical disagreement. Acquisition only."""
        scores = []
        hazards = self.hazards(probe, focus)
        for key in np.ndindex(hazards.shape):
            rows = self._groups.get(key, ())
            n = len(rows)
            labels = {r["outcome"] for r in rows}
            mixed = len(labels) > 1 or "unresolved" in labels
            score = hazards[key] / (n+1) * (2 if mixed else 1)
            if score:
                scores.append((float(score), (*key, n)))
        return sorted(scores, reverse=True)

    def paired_estimate(self, screen, weights, *, coefficient=.5, alpha=.05):
        """Fixed-design audit with a cheaper library on the same random draws.

        For each cell, the first n of N screen trials must also have been run
        at the target fidelity. Freeze n, N and the coefficient independently
        of these outcomes. Keep every failure in sequence. For optional
        stopping use bounds() instead. Weights give the physical measure,
        e.g. study.sections * 1e8 for barns, with other nuclei masked out.

        The signed correction is a diagnostic, never a clock input. Intervals
        use the direct target sample only. They cover all marks jointly for
        this fixed measure, conditional on the stated model and preparation.
        """
        def inputs(bank):
            p = bank.study.protocol
            if sha256(_encoded(p)).hexdigest() != bank.study.digest:
                raise ValueError("Study protocol changed")
            return {k: v for k, v in p.items() if k not in ("potential", "dt_fs")}

        if inputs(self) != inputs(screen):
            raise ValueError("Paired studies require identical preparations, seeds and scattering design")
        w = np.asarray(weights, dtype=float)
        if (w.shape != self.study.sections.shape or not np.isfinite(w).all()
                or (w < 0).any() or not np.isfinite(w.sum()) or not np.any(w)
                or not 0 < alpha < 1 or not 0 <= coefficient <= 1):
            raise ValueError("Invalid weights, confidence level or fixed correction coefficient")
        marks = ("exchange", "damage", "no change", "buckling inversion", "unresolved")

        def indicators(rows):
            return np.equal.outer([r["outcome"] for r in rows], marks).astype(float)

        direct, cheap, paired, variance, raw_variance = np.zeros((5, len(marks)))
        lo, hi, possible = np.zeros((3, len(marks)))
        target_n = screen_n = 0
        missing = 0.
        # Two tails per mark and one more upper tail for each possible
        # outcome (mark or unresolved). A union bound needs no independence.
        tail = alpha / (np.count_nonzero(w) * (3*len(marks)-1))

        def lower(count, size):
            return betaincinv(np.maximum(count, 1), size-count+1, tail) * (count > 0)

        for cell in zip(*np.nonzero(w)):
            mass = w[cell]
            target = self._groups.get(cell, ())
            low = screen._groups.get(cell, ())
            n, total = len(target), len(low)
            if not n:
                missing += mass
                continue
            if total < n:
                raise ValueError("Screen needs the full prefix of paired target trials")
            target_n += n
            screen_n += total
            y, x = indicators(target), indicators(low)
            direct += mass * y.mean(0)
            cheap += mass * x.mean(0)
            paired += mass * x[:n].mean(0)
            if n > 1:
                # The estimator is mean(Y-bX) on the paired prefix plus
                # b*mean(X) on its independent complement.
                b = coefficient * (1-n/total)
                raw_variance += mass**2 * y.var(0, ddof=1)/n
                variance += mass**2 * (y-b*x[:n]).var(0, ddof=1)/n
                if total > n:
                    variance += (mass*b)**2 * x.var(0, ddof=1)/(total-n)
            else:
                raw_variance[:] = variance[:] = np.nan
            k = y.sum(0)
            known_other = n-k
            known_other[:-1] -= k[-1]
            lo += mass * lower(k, n)
            hi += mass * (1-lower(n-k, n))
            possible += mass * (1-lower(known_other, n))

        corrected = direct + coefficient * (cheap-paired)

        def error(v):
            return float(np.sqrt(v)) if np.isfinite(v) else None

        channels = {
            mark: dict(direct=float(direct[i]), screen=float(cheap[i]), paired_screen=float(paired[i]),
                       corrected=float(corrected[i]), direct_se=error(raw_variance[i]),
                       corrected_se=error(variance[i]), sampling=(float(lo[i]), float(hi[i])),
                       including_unknown=(float(lo[i]), float(possible[i]+missing)))
            for i, mark in enumerate(marks)
        }
        return dict(target_trials=target_n, screen_trials=screen_n, unmeasured=float(missing),
                    target_controls=self.controls_passed, screen_controls=screen.controls_passed,
                    channels=channels)

    def site_contrast(self, reference, site, outcome, *, alpha=.05):
        """Target minus reference cross section in barns for one lattice site.

        Use equal, fixed trial counts per matched cell. Geometries may differ,
        but the struck species, velocity and random impulses must match.
        The interval covers sampling and arbitrary assignments of unresolved
        outcomes, conditional on the specified force and preparation models.
        No contrast is applied to the clock.
        """
        if (type(site) is not int or not 0 <= site < len(self.study.species)
                or outcome not in ("exchange", "damage", "no change", "buckling inversion")
                or not 0 < alpha < 1):
            raise ValueError("Check site, outcome and confidence level")

        def design(bank):
            bank._require_controls()
            s = bank.study
            if sha256(_encoded(s.protocol)).hexdigest() != s.digest:
                raise ValueError("Study protocol changed")
            return {k: v for k, v in s.protocol.items() if k not in ("positions_A", "phases", "species")}

        if design(self) != design(reference):
            raise ValueError("Contrasts require the same force, beam, cell and sampling protocol")
        a, b = self.study, reference.study
        i = int(np.flatnonzero(a.structure.site == site)[0])
        j = int(np.flatnonzero(b.structure.site == site)[0])
        if (a.species[i] != b.species[j] or len(a.phases) != len(b.phases)
                or any(not np.array_equal(v[i], u[j]) for (_, v), (_, u) in zip(a.phases, b.phases))):
            raise ValueError("Struck species and velocities must match")

        weights = a.sections[:, i, :] * 1e8
        tail = alpha / (4 * weights.size)
        trials = unknown = 0
        missing = contrast = variance = 0.
        empirical = np.zeros(2)
        interval = np.zeros(2)
        for (p, cell), mass in np.ndenumerate(weights):
            x = [r["outcome"] for r in self._groups.get((p, i, cell), ())]
            y = [r["outcome"] for r in reference._groups.get((p, j, cell), ())]
            n = len(x)
            if len(y) != n:
                raise ValueError("Each cell needs equal paired trial counts")
            if not n:
                missing += mass
                continue
            trials += n
            x, y = np.asarray(x), np.asarray(y)
            unknown += int(np.count_nonzero((x == "unresolved") | (y == "unresolved")))
            d = (x == outcome).astype(float) - (y == outcome)
            contrast += mass * d.mean()
            variance += mass**2 * d.var(ddof=1)/n if n > 1 else np.nan
            # Worst-case differences are in {-1, 0, 1}. Bound each
            # discordant sign separately with one-sided binomial tails.
            low = d - (y == "unresolved")
            high = d + (x == "unresolved")
            empirical += mass * np.array([low.mean(), high.mean()])
            for side, values in enumerate((low, -high)):
                k = np.count_nonzero(values > 0)
                m = np.count_nonzero(values < 0)
                gain = betaincinv(k, n-k+1, tail) if k else 0.
                loss = 1-betaincinv(n-m, m+1, tail) if m < n else 1.
                interval[side] += mass * (gain-loss) * (1 if side == 0 else -1)
        uncertainty = np.array([-missing, missing])
        return dict(pairs=trials, unresolved_pairs=unknown, unmeasured=float(missing),
                    verified_difference=float(contrast),
                    paired_se=float(np.sqrt(variance)) if trials and np.isfinite(variance) else None,
                    identification=(empirical+uncertainty).tolist(),
                    interval=(interval+uncertainty).tolist())

    def bounds(self, weights, outcome, *, alpha=.05, pair=None):
        """Estimate resolved mass and bound total mass including unknown labels.

        Pass study.sections for Å² or hazards() for rates. Set unwanted weights
        to zero for a single nucleus. Simultaneous cell bounds spend alpha over
        all sample sizes for one prespecified outcome, including adaptive refits.
        A pair of atom IDs separates intended from unintended exchanges.
        """
        w = np.asarray(weights)
        if (not 0 < alpha < 1 or w.shape != self.study.sections.shape
                or not np.isfinite(w).all() or np.any(w < 0)
                or (outcome not in ("exchange", "damage", "no change", "buckling inversion")
                    and not (pair is not None and outcome == "unintended exchange"))):
            raise ValueError("Check weights, outcome and confidence level")
        lower = resolved = ambiguous = 0.
        missing = float(w.sum())
        upper = 0.
        totals = Counter()
        for key, group in self._groups.items():
            mass = w[key]
            if not mass:
                continue
            missing -= mass
            counts = Counter(_outcome(r, pair) for r in group)
            n, k, u = len(group), counts[outcome], counts["unresolved"]
            totals.update(counts)
            resolved += mass * k/n
            ambiguous += mass * u/n
            # One-sided Clopper-Pearson bounds on definite and possible successes.
            # Sum_{n>=1} 1/(n(n+1)) = 1. No independence required between cells.
            tail = alpha / (2*w.size*n*(n+1))
            lower += mass * (betaincinv(k, n-k+1, tail) if k else 0.)
            upper += mass * (1-betaincinv(n-k-u, k+u+1, tail) if k+u < n else 1.)
        missing = max(0., missing)
        return dict(trials=sum(totals.values()), counts=dict(totals),
                    resolved=float(resolved), unresolved=float(ambiguous),
                    unmeasured=float(missing), interval=(float(lower), float(upper+missing)))

    def _clock(self, probe, focus):
        self._require_controls()
        weights = self.hazards(probe, focus)
        rates, marks = [], []
        for key, rows in self._groups.items():
            rate = weights[key] / len(rows)
            weights[key] = 0.
            for row in rows:
                if row["outcome"] != "no change":
                    rates.append(rate)
                    marks.append(row)
        # Race all unmeasured channels together. Sample their conditional
        # location only if this mark wins. Never discard weak beam tails.
        unknown = np.cumsum(weights.ravel())
        rates.append(unknown[-1])
        return np.array(rates), marks, unknown

    def rates(self, probe, focus, *, pair=None):
        """Empirical first-mark rates per second, with all unknown mass retained."""
        rates, marks, _ = self._clock(probe, tuple(focus))
        result = dict.fromkeys(("exchange", "unintended exchange", "buckling inversion", "damage"), 0.)
        result["unresolved"] = float(rates[-1])
        for row, rate in zip(marks, rates):
            result[_outcome(row, pair)] += float(rate)
        return result

    def first_event_bounds(self, probe, focus, dwell, pair, alpha):
        """Simultaneous conditional limits. Unknown collisions may also be returns."""
        self._require_controls()
        weights = self.hazards(probe, focus)
        causes = ("exchange", "unintended exchange", "buckling inversion", "damage")
        budget = alpha/(len(causes)+1)
        intervals = {k: self.bounds(weights, k, alpha=budget, pair=pair)["interval"] for k in causes}
        returns = self.bounds(weights, "no change", alpha=budget, pair=pair)
        low, high = returns["interval"]
        rate = float(weights.sum())
        total = max(0., rate-high), max(0., rate-low)
        return dict(uncertainty(intervals, total, dwell, alpha), counts=returns["counts"],
                    unmeasured_s=returns["unmeasured"], unresolved_sampled_s=returns["unresolved"],
                    scope="conditional on phase ensemble, retained scattering law and force provider")

    def probabilities(self, probe, focus, dwell, *, pair=None):
        """First-mark law of the finite archive, including unresolved mass.

        Zeros describe the empirical clock only. Use bounds() to quantify
        sampling error and incomplete coverage before interpreting these values.
        """
        return probabilities(self.rates(probe, focus, pair=pair), dwell)

    def finite_probabilities(self, probe, focus, dwell, *, pair=None, max_hits=128):
        """First-mark probabilities using each record at most once per exposure.

        Average random orders of the independent records in each cell. Stop
        at a non-return, an unmeasured cell, a request beyond its sample
        size (exhausted) or a request beyond max_hits (limit). A miss means
        blanking before any stop. Unresolved refers only to sampled failures.

        Use fixed sample sizes chosen before seeing the labels. Averaging
        over fresh libraries then gives the law of fresh verified collisions
        with these same stopping rules and the same renewal assumption.
        This is an estimate, not a confidence interval. Repeated queries
        using one library are dependent. The empirical clock is unchanged.
        """
        self._require_controls()
        if np.ndim(dwell) or not np.isfinite(dwell) or dwell < 0:
            raise ValueError("One finite nonnegative dwell in seconds required")
        weights = self.hazards(probe, focus)
        marks = ("no change", "exchange", "unintended exchange", "buckling inversion",
                 "damage", "unresolved")
        rates, counts = [], []
        for key, rows in self._groups.items():
            rates.append(weights[key])
            weights[key] = 0.
            c = Counter(_outcome(r, pair) for r in rows)
            counts.append([c[name] for name in marks])
        rates.append(weights.sum())
        counts.append([0] * len(marks))
        total = float(sum(rates))
        shares = np.asarray(rates) / (total or 1.)
        p = _finite_race(shares, np.asarray(counts), total * dwell, max_hits)
        return dict(zip(("miss", *marks[1:], "unmeasured", "exhausted", "limit"), p.tolist()))

    def expose(self, probe, focus, dwell, rng, *, max_hits=100):
        """First non-renewal mark. Poisson thinning skips verified returns to the basin."""
        if type(max_hits) is not int or max_hits < 1:
            raise ValueError("Expected a positive hit limit")
        rates, marks, unknown = self._clock(probe, tuple(focus))
        wait, i = next_hit(rates, dwell, rng)
        if i is None:
            return wait, []
        if i == len(marks):
            flat = np.searchsorted(unknown, rng.random()*unknown[-1], side="right")
            p, a, c = map(int, np.unravel_index(flat, self.study.sections.shape))
            return wait, [dict(phase=p, atom=a, cell=c, time_s=wait, outcome="unresolved",
                               reason="unmeasured cell", damage=None, exchanges=())]
        row = marks[i]
        phase, atom, cell, index = row["key"]
        event = row["outcome"]
        hit = dict(phase=phase, atom=atom, cell=cell, trial=index, time_s=wait,
                   outcome=event, damage=None if event == "unresolved" else event == "damage",
                   exchanges=tuple(map(tuple, row.get("exchanges", ()))))
        for field in ("classification", "reason", "cm_x", "cm_phi_rad", "md_fs"):
            if field in row:
                hit[field] = row[field]
        if "positions_A" in row:
            hit.update(positions_A=np.array(row["positions_A"]), continuation_supported=False)
        return wait, [hit]
