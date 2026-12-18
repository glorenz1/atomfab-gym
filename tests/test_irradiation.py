"""Physical checks use only predetermined beam commands and held-out references."""
from dataclasses import replace
from importlib.resources import files
import pickle

import gymnasium as gym
from gymnasium.utils.env_checker import check_env
import numpy as np
import pytest
from scipy.integrate import quad

from atomfab_gym import IrradiationEnv, RunSettings, StructureDesign, silicon_sites
from atomfab_gym.environments.lattice import Lattice
from atomfab_gym.physics import literature_rates as lr
from atomfab_gym.physics.background_damage import THRESHOLD_EV, VARIANCE_M2_S2, pristine_section
from atomfab_gym.physics.beam_model import incident_electrons
from atomfab_gym.physics.probe import ScanningProbe
from atomfab_gym.physics.units import FS
from atomfab_gym.simulation.recoil import RecoilModel

ONE = StructureDesign("one", 4, 3, (31,), initial=(32,))


@pytest.mark.parametrize("energy", [55, 60, 85, 100])
def test_thermal_tail_against_adaptive_quadrature(energy):
    def density(z):
        energy_max = lr.maximum_energy(energy, 12., z*np.sqrt(VARIANCE_M2_S2))
        return lr.angular_integral(energy, energy_max, THRESHOLD_EV)*np.exp(-.5*z*z)/np.sqrt(2*np.pi)
    expected = quad(density, -12., 20., epsabs=0., epsrel=1e-10)[0]
    assert pristine_section(energy) == pytest.approx(expected, rel=1e-8, abs=0.)
    assert expected > 0.


def test_isolated_first_event_clock_and_gym():
    with gym.make("atomfab_gym/Irradiation-v0", design=ONE, manual=True) as wrapper:
        env = wrapper.unwrapped
        check_env(env, skip_render_check=True)
        obs, _ = env.reset(seed=17)
        assert silicon_sites(obs) == (32,)
        p = env.probabilities(2)
        assert sum(p.values()) == pytest.approx(1)
        assert p["miss"] == pytest.approx(.71753159)
        assert p["knock-on"] == pytest.approx(.00648977)
        assert p["exchange"] > p["unintended exchange"] > 0
        assert pickle.loads(pickle.dumps(env)).probabilities(2) == p
        # At fixed current * dwell the marked Poisson process is invariant.
        other = IrradiationEnv(ONE, manual=True, probe=replace(env.probe, current_pA=70., dwell_s_per_unit=.5))
        seen = set()
        for seed in range(100):
            env.reset(seed=seed)
            other.reset(seed=seed)
            a, reward, done, truncated, info = env.step(2)
            b, *_, second = other.step(2)
            seen.add(info["event"])
            np.testing.assert_equal(a, b)
            assert info["event"] == second["event"]
            assert info["incident_electrons"] == pytest.approx(second["incident_electrons"])
            assert info["incident_electrons"] == incident_electrons(35, info["delivered_s"])
            assert 0 < info["delivered_s"] <= info["requested_s"] == 3
            assert done == (info["damage"] or info["success"]) and not truncated
            assert reward == float(info["success"])
        assert seen >= {"exchange", "miss", "unintended exchange"}


def test_no_transfer_of_hits_away_from_protected_carbons():
    protected = replace(ONE, protected=(19, 33))
    a = IrradiationEnv(ONE, manual=True)
    b = IrradiationEnv(protected, manual=True)
    for seed in range(200):
        a.reset(seed=seed)
        obs, _ = b.reset(seed=seed)
        assert np.flatnonzero(obs["action_mask"]).tolist() == [3, 4, 5]
        assert a.probabilities(5) == b.probabilities(5)
        *_, plain = a.step(5)
        end, reward, done, _, info = b.step(5)
        assert plain["hits"] == info["hits"]
        if info["event"] == "unintended exchange":
            assert done and info["protected_violation"] and not info["damage"] and reward == 0
            assert silicon_sites(end)[0] in protected.protected
            assert info["distance"] is None and not info["distance_defined"]
            return
    pytest.fail("Expected off-target spill at the published effective probe width")


def test_mixed_batch_keeps_protected_landing_undefined():
    protected = replace(ONE, protected=(19, 33))
    vector = gym.vector.SyncVectorEnv([lambda: IrradiationEnv(ONE, manual=True),
                                       lambda: IrradiationEnv(protected, manual=True)])
    try:
        vector.reset(seed=[24, 25])
        *_, info = vector.step([5, 5])
        assert info["distance_defined"].tolist() == [True, False]
        assert info["distance"][0] == 1 and np.isnan(info["distance"][1])
        assert info["protected_violation"].tolist() == [False, True]
    finally:
        vector.close()


def test_limits_and_domain():
    with pytest.raises(ValueError, match="one Si"):
        IrradiationEnv(StructureDesign("two", 4, 3, (1, 2)))
    with pytest.raises(ValueError, match="55"):
        IrradiationEnv(ONE, beam_keV=65)
    with pytest.raises(ValueError, match="Synthetic"):
        IrradiationEnv(replace(ONE, sensitive=(31,)))
    env = IrradiationEnv(ONE, RunSettings(1, 2, 1), manual=True, probe=ScanningProbe(current_pA=0))
    obs, _ = env.reset(seed=1)
    assert not obs["action_mask"][1]
    _, _, _, _, info = env.step(1)
    assert info["event"] == "invalid" and info["delivered_s"] == 0
    _, _, done, truncated, info = env.step(0)
    assert truncated and not done and info["event"] == "miss" and info["incident_electrons"] == 0
    with pytest.raises(gym.error.ResetNeeded):
        env.step(0)


def specimen(sites, *, bond=1.460601):
    lat = Lattice(4, 3, bond=bond)
    z = np.full(48, 6)
    z[list(sites)] = 14
    x = lat.positions.copy()
    x[z == 14, 2] += .15
    return lat, z, x


@pytest.mark.parametrize("potential,filename", [("tersoff", "SiC.tersoff"), ("erhart-albe", "SiC_Erhart-Albe.tersoff")])
def test_force_provider_against_independent_ase(potential, filename):
    from ase import Atoms
    from ase.calculators.tersoff import Tersoff
    from atomfab_gym.physics.potentials import POTENTIALS
    lat, z, x = specimen((30, 31, 32))
    x += np.random.default_rng(21).normal(scale=.03, size=x.shape)
    a = Atoms(numbers=z, positions=x, cell=lat.box, pbc=lat.pbc)
    a.calc = Tersoff.from_lammps(files("atomfab_gym.data").joinpath(filename))
    energy, forces = POTENTIALS[potential](z, lat.box, pbc=lat.pbc).checked(x)
    np.testing.assert_allclose(forces, a.get_forces(), rtol=1e-8, atol=1e-8)
    assert abs(energy-a.get_potential_energy()) < 1e-8


def test_shared_carbon_sampled_once_and_response_replay():
    model = RecoilModel("tersoff", thermal_samples=1, temperature_K=0., bank_size=3)
    lat, z, x = specimen((30, 32))
    cell = model.prepare(lat, z, x, 60., 75.)
    assert cell.structure.intact and cell.fmax <= .03
    assert cell.structure.graph[31, z == 14].sum() == 2
    probe = ScanningProbe()
    rates = cell.hazards(probe, cell.positions[31])
    assert rates.shape == (1, 48) and np.all(rates > 0)
    assert rates[0, 31] == pytest.approx(cell.sections[0, 31]*incident_electrons(35., 1.)*4*np.log(2)/(np.pi*1.1**2))
    rates.fill(0)
    assert cell.hazards(probe, cell.positions[31]).sum() > 0
    a = cell.respond(0, 31, np.random.default_rng(13))
    assert a["nve_excursion_eV"] < .1 and a["atom"] == 31 and not a["prescribed"]
    a["positions_A"][:] = np.nan
    b = cell.respond(0, 31, np.random.default_rng(13))
    assert np.isfinite(b["positions_A"]).all()
    np.testing.assert_equal(a["dv_A_fs"], b["dv_A_fs"])
    assert cell.respond(0, 31, None, control=True)["outcome"] == "no change"
    with pytest.raises(ValueError, match="cutoff"):
        cell.hazards(replace(probe, min_angle_deg=90), cell.positions[31])


def test_late_rebound_is_not_persistent_damage():
    model = RecoilModel("erhart-albe", thermal_samples=1, temperature_K=0.)
    cell = model.prepare(*specimen((31,), bond=1.42), 60., 75.)
    result = cell.prescribed(0, 32, [0., 0., np.sqrt(2*16.875/12.011)/FS])
    assert result["first_window"] == "bond damage"
    assert result["md_fs"] == 320 and result["damage"] is None
    assert result["outcome"] == "unresolved"
    ejected = cell.prescribed(0, 32, [0., 0., np.sqrt(2*19.75/12.011)/FS])
    assert ejected["damage"] and ejected["ejected_ids"] == (32,)


def test_dense_reconstruction_is_not_beam_damage():
    model = RecoilModel("tersoff", thermal_samples=1, temperature_K=0.)
    cell = model.prepare(*specimen(range(12)), 60., 75.)
    assert not cell.structure.intact
    result = cell.respond(0, 47, None, control=True)
    assert result["outcome"] == "reconstructed specimen" and result["damage"] is None
    assert not result["broken_bonds"] and not result["exchanges"]


def test_multisi_gym_reproducible_thermal_irradiation():
    model = RecoilModel("tersoff", thermal_samples=2, bank_size=1, seed=14)
    design = StructureDesign("adjacent", 4, 3, (30, 32), initial=(31, 32))
    with IrradiationEnv(design, manual=True, recoil=model) as env:
        env.reset(seed=3)
        action = int(np.flatnonzero(env.action_masks())[2])
        original = env.step(action)
        assert env.observation_space.contains(original[0]) and original[-1]["hits"]
        with pytest.raises(ValueError, match="independent"):
            env.probabilities(action)
        env.reset(seed=3)
        replay = env.step(action)
        np.testing.assert_equal(original, replay)


def test_thermal_registration_uses_prepared_basin_without_moving_sites_after_impact():
    from atomfab_gym.evaluation.structural_analysis import analyze
    model = RecoilModel("tersoff", thermal_samples=3, seed=971)
    lat, z, x = specimen((30, 31, 32))
    cell = model.prepare(lat, z, x, 60., 75.)
    (hot, _), _ = cell.phases[2]
    ideal = analyze(lat, hot, z)
    np.testing.assert_array_equal(ideal.graph, cell.structure.graph)
    assert not ideal.intact
    registered = analyze(lat, hot, z, site_shift=cell.basin_offsets)
    assert registered.intact
    np.testing.assert_array_equal(registered.site, cell.structure.site)
    control = cell.prescribed(2, 29, np.zeros(3))
    assert control["md_fs"] >= model.response_fs
    assert not control["exchanges"] and not control["damage"]


@pytest.mark.parametrize("manual", [True, False])
def test_protected_detour_across_backends(manual):
    design = StructureDesign("Detour", 4, 3, (0,), protected=(1,), initial=(2,))
    settings = RunSettings(displacement=4)
    for backend in ("fast", "hybrid", "irradiation"):
        with gym.make("atomfab_gym/Fabrication-v0", design=design, settings=settings,
                      manual=manual, backend=backend) as env:
            obs, info = env.reset(seed=13)
            # Historical policies may flatten observations in insertion order.
            keys = ("si_at_site", "target_si", "protected", "atom_at_site", "neighbors")
            keys += (("positions_A", "action_mask", "budget") if backend == "irradiation"
                     else ("budget", "site_rates", "action_mask"))
            if backend == "hybrid":
                keys += ("positions", "velocities", "forces")
            assert tuple(obs) == keys
            assert info["distance"] == info["initial_distance"] == 4
            if manual:
                assert silicon_sites(obs) == (2,)  # 2 → 1 → 0 would take just two hops.


def test_resume_pre_cleanup_irradiation_state():
    design = StructureDesign("Detour", 4, 3, (0,), protected=(1,), initial=(2,))
    with IrradiationEnv(design, manual=True) as env:
        env.reset(seed=18)
        # Simulate the old pickle with full-graph costs and no reset-distance field.
        env.costs = env.lattice.target_distances(env.lattice.ids, design.target)
        del env.initial_distance
        with pickle.loads(pickle.dumps(env)) as restored:
            assert restored.step(0)[-1]["initial_distance"] == 4
            assert restored.costs[2, 0] == 4


def test_caches_do_not_keep_environments_and_libraries_alive():
    import gc
    import weakref
    from atomfab_gym.simulation.quantum_events import EventLibrary

    refs = []
    design = StructureDesign("One", 4, 3, initial=(31,), target=(32,))
    for seed in range(3):
        library = EventLibrary.load(files("atomfab_gym.data").joinpath("recoil_80keV_xtb_single.json"))
        with IrradiationEnv(design, manual=True, beam_keV=80, recoil=library) as env:
            for _ in range(2):
                obs, _ = env.reset(seed=seed, options={"positions_A": library.positions})
                action = int(np.flatnonzero(obs["action_mask"])[0])
                env.probabilities(action)
                env.step(action)
            refs.extend((weakref.ref(env), weakref.ref(library)))
        del env, library
    gc.collect()
    assert all(ref() is None for ref in refs)


def test_c_si_cutoffs_match_ase():
    from ase.data import covalent_radii
    from atomfab_gym.physics.geometry import bond_cutoff

    z = np.array([6, 14, 6])
    radii = covalent_radii[z]
    expected = np.maximum(1.42 * (1 + np.sqrt(3)) / 2, 1.10 * (radii[:, None] + radii))
    np.testing.assert_array_equal(bond_cutoff(1.42, z), expected)
    np.testing.assert_array_equal(bond_cutoff(1.42, z, slice(1, 3)), expected[1:])
