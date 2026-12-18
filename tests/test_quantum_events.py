"""Quadrature, provenance and censoring tests. No force library is imported."""
from importlib.resources import files

import numpy as np
import pytest

from atomfab_gym import IrradiationEnv, StructureDesign, encode_action
from atomfab_gym.environments.lattice import Lattice
from atomfab_gym.physics.probe import ScanningProbe
from atomfab_gym.simulation.quantum_events import EventLibrary, RecoilStudy


def study(**kwargs):
    lat = Lattice(4, 3)
    z = np.full(48, 6)
    z[0] = 14
    return RecoilStudy(nx=4, ny=3, bond_A=lat.bond, vacuum_A=30., species=z,
                       positions_A=lat.positions, potential="test", beam_keV=60.,
                       seed=13, **kwargs)


def test_conditional_scattering_measure():
    s = study()
    assert np.allclose(s.sections.sum(axis=2)[0], s.laws[0].cross_section(s.edges[0]), atol=1e-20)
    for i in range(8):
        key = (0, 1, i, 0)
        x, phi, dv = s.draw(key)
        assert s.edges[i//2] <= x <= s.edges[i//2+1]
        assert i%2 <= phi/np.pi < 1+i%2
        np.testing.assert_array_equal(s.draw(key)[2], dv)
        assert not np.array_equal(s.draw((0, 1, i, 1))[2], dv)
        assert dv[2] > 0.
    for key in ((-1, 0, 0, 0), (0, 48, 0, 0), (0, 2, 8, 0)):
        with pytest.raises(ValueError):
            s.draw(key)
    with pytest.raises(ValueError):
        study(min_angle_deg=130)
    with pytest.raises(ValueError):
        study(temperature_K=300)
    v = np.zeros_like(s.positions)
    v[1, 2] = .005
    phases = [(s.positions, v), (s.positions, -v)]
    hot = study(temperature_K=300., phases=phases)
    assert hot.digest != s.digest
    assert hot.sections[0, 1, 0] != hot.sections[1, 1, 0]
    for i in range(2):
        expected = hot.laws[i].cross_section(s.edges[0])/2
        np.testing.assert_allclose(hot.sections[i].sum(1), expected, atol=1e-20)


def test_missing_mass_and_refinement(tmp_path):
    s = study()
    probe = ScanningProbe()
    bank = EventLibrary(s, [])
    focus = s.positions[1]
    w = bank.hazards(probe, focus)
    bound = bank.bounds(w, "exchange")
    assert bound["interval"] == (0., w.sum())
    assert bound["unmeasured"] == w.sum()
    key = bank.priorities(probe, focus)[0][1]
    assert key[1] == 1 and key[-1] == 0
    failed = s.failure(key, "SCF")
    new = bank.extend([failed])
    b = new.bounds(w, "damage")
    assert b["resolved"] == 0 and b["unresolved"] == w[key[:3]]
    assert b["unmeasured"] + b["unresolved"] == pytest.approx(w.sum())
    assert bank.bank_size == 0 and new.bank_size == 1
    with pytest.raises(ValueError):
        bank.extend([s.failure((*key[:3], 1), "gap")])
    with pytest.raises(ValueError):
        new.extend([failed])
    with pytest.raises(ValueError):
        EventLibrary(study(sectors=3), [failed])
    with pytest.raises(ValueError):
        bank.hazards(ScanningProbe(min_angle_deg=50), focus)
    path = tmp_path / "bank.json"
    new.save(path)
    assert new.digest == EventLibrary.load(path).digest
    with pytest.raises(ValueError, match="zero-impulse"):
        bank.expose(probe, focus, 1., np.random.default_rng(42))


def test_reject_wrong_impulse_and_discontinuous_restart():
    s = study()
    key = (0, 1, 0, 0)
    n = s.steps + 1
    pos = np.tile(s.positions, (n, 1, 1))
    vel = np.zeros_like(pos)
    trace = dict(unwrapped=pos, velocities=vel, forces=np.zeros_like(pos), energy=np.zeros((n, 2)),
                 time_fs=np.arange(n)*.5, species=s.species, box=s.lattice.box, pbc=s.lattice.pbc)
    with pytest.raises(ValueError, match="impulse"):
        s.verify(key, trace, None)
    vel[0, 1] = s.draw(key)[2]
    with pytest.raises(ValueError, match="Verlet"):
        s.verify(key, trace, None)
    pos[-1, 0, 0] = np.nan
    assert s.verify(key, trace, None)["outcome"] == "unresolved"


@pytest.mark.parametrize("method", ["xtb", "dftb"])
@pytest.mark.parametrize("geometry", ["single", "pair"])
def test_real_quantum_archives(method, geometry):
    bank = EventLibrary.load(files("atomfab_gym.data").joinpath(f"recoil_80keV_{method}_{geometry}.json"))
    s = bank.study
    sites = (31,) if geometry == "single" else (31, 33)
    target = (32, *sites[1:])
    atom = int(np.flatnonzero(s.structure.site == 32)[0])
    probe = ScanningProbe(dwell_s_per_unit=.1)
    w = bank.hazards(probe, s.positions[atom])
    assert bank.bank_size == 16
    assert s.sections[0, atom].sum()*1e8 == pytest.approx(154.6207721)
    b = bank.bounds(w, "exchange")
    assert 0 < b["unmeasured"] < w.sum()
    assert 0 <= b["interval"][0] <= b["resolved"] <= b["interval"][1] <= w.sum()+1e-10
    assert bank.controls_passed == ((method, geometry) != ("dftb", "single"))
    if not bank.controls_passed:
        with pytest.raises(ValueError, match="zero-impulse"):
            bank.expose(probe, s.positions[atom], 1., np.random.default_rng(42))
        with pytest.raises(ValueError, match="zero-impulse"):
            bank.prepare(s.lattice, s.species, s.positions, 80., 75.)
        return
    for keV, xyz in [(60., s.positions), (80., s.positions + .0001)]:
        with pytest.raises(ValueError):
            bank.prepare(s.lattice, s.species, xyz, keV, 75.)
    design = StructureDesign("sample", 4, 3, initial=sites, target=target)
    with IrradiationEnv(design, probe=probe, manual=True, recoil=bank, beam_keV=80.) as env:
        with pytest.raises(ValueError):
            env.reset(seed=0)
        def run(seed):
            obs, info = env.reset(seed=seed, options={"positions_A": s.positions})
            assert info["library_sha256"] == bank.digest and not info["calibrated"]
            slot = int(np.flatnonzero(obs["neighbors"][31] == 32)[0])
            obs, reward, done, trunc, info = env.step(encode_action(0, slot, 1))
            assert env.observation_space.contains(obs)
            if info["event"] == "unresolved":
                assert trunc and not done and info["damage"] is None and not reward
            if info["event"] == "exchange":
                assert not info["continuation_supported"] and obs["si_at_site"][32]
                assert done and reward == 1
            return info["event"], info["delivered_s"], obs["positions_A"].tobytes()
        assert [run(i) for i in range(30)] == [run(i) for i in range(30)]


def test_exchange_uses_measured_product_and_censors_unknown_successor():
    path = files("atomfab_gym.data").joinpath("recoil_80keV_xtb_single.json")
    bank = EventLibrary.load(path)
    # Fixed aim. A different goal must leave the empirical race unchanged.
    results = []
    for target in (32, 30):
        design = StructureDesign("test", 4, 3, initial=(31,), target=(target,))
        with IrradiationEnv(design, manual=True, beam_keV=80., recoil=bank,
                            probe=ScanningProbe(dwell_s_per_unit=1.)) as env:
            obs, _ = env.reset(seed=1, options={"positions_A": bank.positions})
            slot = obs["neighbors"][31].tolist().index(32)
            action = encode_action(0, slot, 1)
            p = env.probabilities(action)
            assert sum(p.values()) == pytest.approx(1.)
            assert p["unresolved"] > p["exchange"] > 0
            assert p["unintended exchange"] == 0
            obs, reward, done, truncated, info = env.step(action)
            assert info["event"] == "exchange" and info["damage"] is False
            assert done == (target == 32) and truncated == (target != 32)
            assert reward == float(done)
            assert not obs["action_mask"].any()
            assert obs["atom_at_site"][32] == 0 and obs["atom_at_site"][31] == 32
            np.testing.assert_array_equal(obs["positions_A"], info["hits"][0]["positions_A"])
            results.append((info["delivered_s"], obs["positions_A"].tobytes()))
    assert results[0] == results[1]


def test_weighted_empirical_clock_and_disjoint_mass():
    bank = EventLibrary.load(files("atomfab_gym.data").joinpath("recoil_80keV_xtb_single.json"))
    probe, focus = ScanningProbe(), bank.positions[32]
    w = bank.hazards(probe, focus)
    np.testing.assert_allclose(bank.hazards(ScanningProbe(current_pA=70), focus), 2*w)
    b = bank.bounds(w, "exchange")
    assert b["counts"] == {"exchange": 4, "unresolved": 9, "buckling inversion": 1, "no change": 2}
    # All confirmed exchanges are in the top band. Its integral is far smaller
    # than the fraction of trajectories allocated to it.
    assert b["resolved"] == pytest.approx(w[0, 32, -2:].sum())
    r = bank.bounds(w, "no change")["resolved"]
    inv = bank.bounds(w, "buckling inversion")["resolved"]
    assert b["resolved"]+b["unresolved"]+b["unmeasured"]+inv+r == pytest.approx(w.sum())
    rate = w.sum()-r
    rng = np.random.default_rng(287)
    hits = [bank.expose(probe, focus, .01, rng)[1] for _ in range(5000)]
    assert np.mean([not h for h in hits]) == pytest.approx(np.exp(-rate*.01), abs=.025)
    expected = b["resolved"]*(-np.expm1(-rate*.01))/rate
    assert bank.probabilities(probe, focus, .01)["exchange"] == pytest.approx(expected)
    assert bank.probabilities(probe, focus, 0.)["miss"] == 1.
    assert bank.expose(ScanningProbe(current_pA=0), focus, 2., rng) == (2., [])
    assert np.mean([bool(h) and h[0]["outcome"] == "exchange" for h in hits]) == pytest.approx(expected, abs=.01)


def test_vacuum_control_requires_a_separate_study():
    data = files("atomfab_gym.data")
    short = EventLibrary.load(data.joinpath("recoil_80keV_xtb_pair.json"))
    wide = EventLibrary.load(data.joinpath("recoil_80keV_xtb_pair_wide.json"))
    assert short.controls_passed and wide.controls_passed
    a, b = short.study, wide.study
    assert short.vacuum_A == 14 and wide.vacuum_A == 48
    np.testing.assert_array_equal(a.draw((0, 33, 6, 0))[2], b.draw((0, 33, 6, 0))[2])
    with pytest.raises(ValueError):
        wide.prepare(a.lattice, a.species, a.positions, 80, 75)
    for lib, label in [(short, "unresolved"), (wide, "damage")]:
        weights = np.zeros_like(lib.study.sections)
        weights[0, 33, 6:] = lib.study.sections[0, 33, 6:]
        assert lib.bounds(weights, "damage")["counts"] == {label: 4}


def test_unforced_audit_controls_renewal_without_contributing_hazard(tmp_path):
    # Stationary kinematic fixture for bookkeeping only. No recoil label is supplied.
    s = study(dt_fs=.5, response_fs=2., hold_fs=1.)
    positions = np.tile(s.positions, (9, 1, 1))
    trace = dict(unwrapped=positions, velocities=np.zeros_like(positions), forces=np.zeros_like(positions),
                 energy=np.zeros((9, 2)), time_fs=np.arange(9)*.5, species=s.species,
                 box=s.lattice.box, pbc=s.lattice.pbc)

    def stationary(x):
        return x, np.zeros_like(x)

    row = s.verify_control(0, trace, stationary)
    bank = EventLibrary(s, [], controls=[row])
    assert bank.controls_passed and bank.bank_size == 0
    probe = ScanningProbe()
    t, hits = bank.expose(probe, s.positions[1], 1., np.random.default_rng(42))
    assert t < 1 and hits[0]["damage"] is None and hits[0]["reason"] == "unmeasured cell"
    assert bank.bounds(s.sections, "no change")["resolved"] == 0
    with pytest.raises(ValueError):
        EventLibrary(s, [], controls=[row, row])
    path = tmp_path / "control.json"
    bank.extend([s.failure((0, 1, 2, 0), "SCF")]).save(path)
    assert EventLibrary.load(path).controls_passed
    trace["restart"] = (np.zeros_like(s.positions), .2)
    assert s.verify_control(0, trace, stationary)["reason"] == "NVE energy tolerance exceeded"
    trace["restart"] = (np.ones_like(s.positions), 0.)
    bad = s.verify_control(0, trace, stationary)
    assert not EventLibrary(s, [], controls=[bad]).controls_passed
