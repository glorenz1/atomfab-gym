"""State-specific, screened elastic collision responses. No target or reward input."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from atomfab_gym.evaluation.structural_analysis import analyze, sheet_translation
from atomfab_gym.physics.atomic_motion import AtomicMotion, MotionConfig
from atomfab_gym.physics.impact_motion import apply_recorded_impulse
from atomfab_gym.physics.literature_rates import normal_flux
from atomfab_gym.physics.probe import ElasticCollisions
from .collision_response import AXIS, classify, endpoint, hold_evidence, next_hit


@dataclass(frozen=True)
class RecoilModel:
    """Finite thermal quadrature, with live scattering or a seeded empirical bank.

    bank_size is the number of independent angles per nucleus per thermal
    realization. Zero draws new angles on every collision. Times are in fs.
    """
    potential: str
    dt_fs: float = 0.5
    temperature_K: float = 300.
    thermal_fs: float = 100.
    damping_fs: float = 25.
    response_fs: float = 160.
    hold_fs: float = 16.
    thermal_samples: int = 8
    bank_size: int = 0
    seed: int = 0
    max_energy_error_eV: float = 0.1

    def __post_init__(self):
        if any(type(k) is not int or k < 0 for k in (self.seed, self.bank_size, self.thermal_samples)) or not self.thermal_samples:
            raise ValueError("Supply a nonnegative seed and bank size and positive thermal sample count")
        times = np.array([self.thermal_fs, self.response_fs, self.hold_fs])
        values = [*times, self.dt_fs, self.damping_fs, self.max_energy_error_eV]
        if min(values) <= 0 or not np.isfinite([*values, self.temperature_K]).all() or self.temperature_K < 0:
            raise ValueError("Check temperature, integration times and numerical tolerance")
        ticks = times / self.dt_fs
        if not np.allclose(ticks, np.rint(ticks), rtol=0, atol=1e-8) or not 2 <= ticks[2] <= ticks[1]:
            raise ValueError("Require whole steps and at least two hold samples within the response")

    def prepare(self, lattice, species, positions, beam_keV, min_angle_deg):
        return PreparedRecoil(self, lattice, species, positions, beam_keV, min_angle_deg)


class PreparedRecoil:
    """One relaxed basin. A new geometry, force field or beam energy needs a new bank."""

    def __init__(self, model, lattice, species, positions, beam_keV, min_angle_deg):
        if not 0 < min_angle_deg < 180 or lattice.pbc != (True, True, False):
            raise ValueError("Require a periodic slab and a scattering cutoff strictly between 0 and 180 degrees")
        if model.potential == "gfn1-xtb":
            from atomfab_gym.physics.tight_binding import enable_tight_binding
            enable_tight_binding()
        self.model, self.lattice = model, lattice
        self.config = MotionConfig(potential=model.potential, beam_keV=beam_keV, dt_fs=model.dt_fs,
                                   temperature_K=model.temperature_K, stride=1,
                                   minimizer="compact_v1" if model.potential == "tersoff" else "reference")
        self.species = np.array(species, copy=True)
        if self.species.ndim != 1 or self.species.dtype.kind not in "iu" or not np.isin(self.species, [6, 14]).all() or 6 not in self.species:
            raise ValueError("Require C/Si atomic numbers with a carbon scaffold")
        self.species.flags.writeable = False
        self.xmin = np.sin(np.deg2rad(min_angle_deg) / 2)**2
        self.min_angle_deg = min_angle_deg
        self.positions, self.structure, self.fmax = self._minimum(positions)
        # Fix the reference before drawing any impacts. The lattice retains
        # its site IDs, while each basin follows static elastic deformation.
        self.basin_offsets = None
        if self.structure.intact:
            by_site = self.positions[np.argsort(self.structure.site)]
            self.basin_offsets = lattice.delta(by_site - lattice.positions)
        self.phases = [self._thermal(i) for i in range(model.thermal_samples)]
        self.sections = np.array([s.cross_section(self.xmin) for _, s in self.phases])
        # Bounded, local cache. Eviction regenerates exactly the same trajectory.
        self._init_cache()

    def _init_cache(self):
        self._cached = lru_cache(maxsize=512)(self._bank_entry)
        self._cached_rates = lru_cache(maxsize=32)(self._rates)

    def __getstate__(self):
        return {k: v for k, v in vars(self).items() if k not in ("_cached", "_cached_rates")}

    def __setstate__(self, state):
        vars(self).update(state)
        self._init_cache()

    def _engine(self, x, **kwargs):
        return AtomicMotion(x, self.species, self.lattice.box, self.config, **kwargs)

    def _minimum(self, x):
        engine = self._engine(x, relax=True, velocities=np.zeros_like(x))
        frame = engine.snapshot()
        positions = frame["unwrapped"]
        positions.flags.writeable = False
        st = self._analyze(positions)
        if st.collision:
            raise ValueError("Collision in relaxed specimen")
        return positions, st, float(np.linalg.norm(frame["forces"], axis=1).max())

    def _analyze(self, positions):
        return analyze(self.lattice, positions, self.species, off_lattice=len(positions) != len(self.lattice.ids))

    def _thermal(self, index):
        seed = np.random.SeedSequence(self.model.seed, spawn_key=(0, index))
        engine = self._engine(self.positions, seed=seed)
        if self.model.temperature_K:
            engine.advance(round(self.model.thermal_fs / self.config.dt_fs),
                           damping_fs=self.model.damping_fs, record=False)
        frame = engine.snapshot()
        x, v = frame["unwrapped"], frame["velocities"]
        x -= sheet_translation(self.lattice, x, self.positions, self.species)
        v -= np.average(v, axis=0, weights=engine.mass_u)
        return (x, v), ElasticCollisions(self.config.beam_keV, AXIS, engine.mass_u, self.species, v)

    def hazards(self, probe, focus):
        """Rows are thermal phases, columns are persistent nuclei. Units s⁻¹."""
        if probe.min_angle_deg != self.min_angle_deg or any(probe.drift_A_s):
            raise ValueError("Keep the prepared angle cutoff and a stationary probe")
        if np.shape(focus) != (3,) or not np.isfinite(focus).all():
            raise ValueError("Require a finite laboratory focus in Å")
        return self._cached_rates(probe, tuple(focus)).copy()

    def _rates(self, probe, focus):
        flux = [normal_flux(probe, x, focus, self.lattice.box, self.lattice.pbc)
                for (x, _), _ in self.phases]
        return flux * self.sections / len(self.phases)

    def expose(self, probe, focus, dwell, rng, *, max_hits=100):
        """Irradiate at fixed +z until the first change, unresolved response or timeout."""
        if type(max_hits) is not int or max_hits < 1 or not np.isfinite(dwell) or dwell < 0:
            raise ValueError("Use nonnegative dwell seconds and a positive collision limit")
        rates = self.hazards(probe, focus)
        elapsed, hits = 0., []
        while elapsed < dwell:
            wait, mark = next_hit(rates.ravel(), dwell - elapsed, rng)
            if mark is None:
                return dwell, hits
            elapsed += wait
            phase, atom = divmod(mark, len(self.species))
            response = self.respond(phase, atom, rng)
            response["time_s"] = elapsed
            hits.append(response)
            if response["outcome"] != "no change":
                break
            response.pop("positions_A")
            if len(hits) >= max_hits and elapsed < dwell:
                hits.append(dict(outcome="unresolved", reason="collision limit", damage=None, exchanges=()))
                break
        return elapsed, hits

    def _bank_entry(self, phase, atom, index):
        seed = np.random.SeedSequence(self.model.seed, spawn_key=(1, phase, atom, index))
        return self._simulate(phase, atom, np.random.default_rng(seed))

    def respond(self, phase, atom, rng, *, control=False):
        """Conditional on a sampled nucleus and phase. Control omits the impulse."""
        phase, atom = int(phase), int(atom)
        if not 0 <= phase < len(self.phases) or not 0 <= atom < len(self.species):
            raise ValueError("Invalid thermal phase or atom")
        if control:
            return self.prescribed(phase, atom, np.zeros(3))
        if self.model.bank_size:
            index = int(rng.integers(self.model.bank_size))
            result = self._cached(phase, atom, index)
            return dict(result, bank_index=index, positions_A=result["positions_A"].copy())
        return self._simulate(phase, atom, rng)

    def prescribed(self, phase, atom, delta_v_A_fs):
        """Diagnostic impulse or zero control, without beam dose or a probability claim."""
        dv = np.asarray(delta_v_A_fs, float)
        if dv.shape != (3,) or not np.isfinite(dv).all():
            raise ValueError("Supply a finite recoil increment in Å/fs")
        if not 0 <= phase < len(self.phases) or not 0 <= atom < len(self.species):
            raise ValueError("Invalid thermal phase or atom")
        return self._simulate(phase, atom, None, dv=dv)

    def _reconstructed(self, start, frames, record):
        """Compare persistent contacts to both the prepared and pre-impact graphs."""
        states = [self._analyze(f["unwrapped"]) for f in frames]
        if any(st.collision for st in states):
            return dict(record, reason="collision during verification")
        product, st, fmax = self._minimum(frames[-1]["unwrapped"])
        graphs = [s.graph for s in states] + [st.graph]
        lost = self.structure.graph & start.graph & ~np.logical_or.reduce(graphs)
        formed = ~(self.structure.graph | start.graph) & np.logical_and.reduce(graphs)
        def edges(mask):
            return tuple(map(tuple, np.argwhere(np.triu(mask, 1)).tolist()))
        return dict(record, outcome="reconstructed specimen", positions_A=product,
                    max_force_eV_A=fmax, broken_bonds=edges(lost), formed_bonds=edges(formed))

    def _simulate(self, phase, atom, rng, *, dv=None):
        model, lat, z = self.model, self.lattice, self.species
        (x, v), scattering = self.phases[phase]
        start = (self._analyze(x) if self.basin_offsets is None else
                 analyze(lat, x, z, site_shift=self.basin_offsets))
        record = dict(phase=phase, atom=atom, prescribed=dv is not None, outcome="unresolved",
                      positions_A=x.copy(), damage=None, exchanges=())
        if start.collision or (self.structure.intact and not np.array_equal(start.site, self.structure.site)):
            return dict(record, reason="thermal preparation left the registered basin")
        try:
            engine = self._engine(x, velocities=v)
            initial = engine.snapshot(), start
            if dv is None:
                u, phi = scattering.sample_angles(rng, atom, self.xmin)
                dv = scattering.impulse(atom, u, phi)
                record.update(cm_x=float(u), cm_phi_rad=float(phi))
            law = "controlled recoil" if record["prescribed"] else "screened elastic scattering"
            hit = apply_recorded_impulse(engine, atom, dv, AXIS, law)
            record.update(dv_A_fs=tuple(map(float, dv)), impulse_eV=hit["impulse_only_energy_eV"],
                          energy_change_eV=hit["energy_eV"])
            post = engine.snapshot()
            energy = post["potential_eV"] + post["kinetic_eV"]
            hold = []
            # Check apparent changes in a second time window. An atom that
            # rebounds late can look like permanent bond loss in the first.
            for window in range(2):
                frames = engine.advance(round(model.response_fs / model.dt_fs))
                error = max(abs(f["potential_eV"] + f["kinetic_eV"] - energy) for f in frames)
                record.update(nve_excursion_eV=max(error, record.get("nve_excursion_eV", 0.)),
                              positions_A=frames[-1]["unwrapped"], md_fs=engine.time_fs)
                if error > model.max_energy_error_eV:
                    return dict(record, reason="NVE energy tolerance exceeded")
                tail = frames[-round(model.hold_fs / model.dt_fs):]
                if not self.structure.intact:
                    return self._reconstructed(start, tail, record)
                if not start.intact:
                    return dict(record, reason="pre-impact thermal topology ambiguous")
                hold.extend(endpoint(lat, z, initial, f, self.positions,
                                     basin_offsets=self.basin_offsets) for f in tail)
                label = classify(hold, complete=True, initial_sites=start.site)
                if window == 0:
                    record["first_window"] = label
                    if label == "no change":
                        break
                elif label != record["first_window"]:
                    return dict(record, reason="inconsistent verification windows")
            return self._verify(hold, label, record)
        except (ValueError, FloatingPointError, OverflowError, RuntimeError) as exc:
            return dict(record, reason=str(exc))

    def _verify(self, hold, label, record):
        lat, z = self.lattice, self.species
        evidence = hold_evidence(hold)
        record.update(classification=label, ejected_ids=tuple(evidence["ejecting_ids"]),
                      broken_bonds=tuple(map(tuple, evidence["persistent_unexpected_lost_bonds"])),
                      defect_ids=tuple(evidence["coordination_defect_ids"]))
        if label == "atom ejection":
            return dict(record, outcome="damage", damage=True)
        if label not in ("verified Si–C exchange", "no change", "buckling inversion", "bond damage"):
            return dict(record, reason=label)

        # Relax the actual post-impact coordinates. Never exchange or delete atoms here.
        final = record["positions_A"]
        final = final - sheet_translation(lat, final, self.positions, z)
        product, st, fmax = self._minimum(final)
        record.update(positions_A=product, max_force_eV_A=fmax)
        if label == "bond damage":
            if any(not st.graph[a, b] and (st.coordination[a] < 3 or st.coordination[b] < 3)
                   for a, b in record["broken_bonds"]):
                return dict(record, outcome="damage", damage=True)
            return dict(record, reason="bond loss did not survive relaxation")
        if not st.intact or any(not np.array_equal(r["site_ids"], st.site) for r in hold):
            return dict(record, reason="hold and relaxed product disagree")
        pairs = tuple(map(tuple, hold[-1]["exchanges"]))
        inverted = (self.structure.height * st.height < 0) & (z == 14)
        if pairs:
            return dict(record, outcome="exchange", exchanges=pairs, damage=False)
        if inverted.any() or label == "buckling inversion":
            held = set.intersection(*(set(f["buckling_inversions"]) for f in hold))
            if not held or held != set(np.flatnonzero(inverted)):
                return dict(record, reason="unverified buckling change")
            return dict(record, outcome="buckling inversion", damage=False)
        return dict(record, outcome="no change", damage=False)
