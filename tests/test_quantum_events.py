"""Quadrature, provenance and censoring tests. No force library is imported."""
from importlib.resources import files

import numpy as np
import pytest

from atomfab_gym import IrradiationEnv, StructureDesign, encode_action
from atomfab_gym.environments.lattice import Lattice
from atomfab_gym.physics.probe import ScanningProbe
from atomfab_gym.physics.units import FS
from atomfab_gym.simulation.first_events import _finite_race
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


@pytest.mark.parametrize("label,stop", [
    ("invalid or unstable structure", True), ("coordination defect", True),
    ("other rearrangement", True), ("verified Si–C exchange", False),
    ("buckling inversion", False), ("bond damage", False), ("atom ejection", False),
])
def test_outcomes_only_skips_only_irrevocably_unresolved_windows(monkeypatch, label, stop):
    from atomfab_gym.simulation import quantum_events
    from atomfab_gym.simulation.collision_response import can_verify_intact

    s = study(response_fs=1., hold_fs=1.)
    key = (0, 1, 0, 0)
    t = np.arange(2*s.steps+1)*.5
    v = np.zeros((len(t), *s.positions.shape))
    v[:, 1] = s.draw(key)[2]
    energy = np.zeros((len(t), 2))
    energy[:, 1] = .5*np.sum(s.masses[:, None]*(FS*v)**2, axis=(1, 2))
    trace = dict(unwrapped=s.positions+t[:, None, None]*v, velocities=v,
                 forces=np.zeros_like(v), energy=energy, time_fs=t)
    prefix = {k: a[:s.steps+1] for k, a in trace.items()}
    for data in (prefix, trace):
        data.update(box=s.lattice.box, pbc=s.lattice.pbc, species=s.species)
    # Isolate the stopping decision from the geometric classifier.
    monkeypatch.setattr(quantum_events, "classify", lambda *args, **kwargs: label)
    full = s.verify(key, prefix, None)
    assert full["reason"] == "missing second window"
    assert can_verify_intact(full["first_window"]) == (label in (
        "verified Si–C exchange", "buckling inversion"))
    assert can_verify_intact("no change")
    quick = s.verify(key, prefix, None, outcomes_only=True)
    if stop:
        assert quick["reason"] == "no verifiable product in first window"
        assert quick["outcome"] == s.verify(key, trace, None)["outcome"] == "unresolved"
        assert EventLibrary(s, [quick]).bank_size == 1
        monkeypatch.setattr(quantum_events, "classify",
                            lambda hold, **kwargs: label if len(hold) == s.tail else "bond damage")
        assert s.verify(key, trace, None)["reason"] == "inconsistent verification windows"
    else:
        assert quick == full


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
                assert info["outcome_status"] == "unresolved" and not info["damage_known"]
                assert info["hits"][-1]["time_s"] == info["delivered_s"]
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


def test_finite_race_agrees_with_explicit_permutations_and_poisson_tail():
    from itertools import product
    from scipy.stats import poisson

    # Two measured cells. One has a single return, one has a return
    # and a transformation. The third is unmeasured.
    shares = np.array([.3, .5, .2])
    counts = np.array([[1, 0], [1, 1], [0, 0]])
    for limit in (1, 2, 3, 128):
        expected = np.zeros(5)
        # At most two returns, so three collisions settle every ordering.
        for length in range(4):
            prob = poisson.pmf(length, 2.) if length < 3 else poisson.sf(2, 2.)
            for order in product(range(3), repeat=length):
                for pair in ([0, 1], [1, 0]):
                    cells = [[0], list(pair), []]
                    label = 0
                    for k, j in enumerate(order):
                        if k == limit:
                            label = 4
                        elif not cells[j]:
                            label = 2 if j == 2 else 3
                        else:
                            label = cells[j].pop()
                        if label:
                            break
                    expected[label] += prob * np.prod(shares[list(order)]) / 2
        np.testing.assert_allclose(_finite_race(shares, counts, 2., limit), expected)


def test_finite_race_is_unbiased_for_fresh_draws_until_exhaustion():
    from scipy.stats import binom, poisson

    p, mu, n = .3, 2.1, 5
    average = np.zeros(5)
    plugin = 0.
    for k in range(n+1):
        weight = binom.pmf(k, n, p)
        average += weight * _finite_race([1.], np.array([[n-k, k]]), mu, 128)
        plugin += weight * (1 - np.exp(-mu * k / n))
    expected = sum((1-p)**k * p * poisson.sf(k, mu) for k in range(n))
    assert average[1] == pytest.approx(expected)
    assert average[3] == pytest.approx((1-p)**n * poisson.sf(n, mu))
    assert plugin < expected < 1 - np.exp(-p*mu) <= expected + average[3]
    assert average.sum() == pytest.approx(1.)


def test_finite_probabilities_distinguish_unmeasured_from_exhausted():
    bank = EventLibrary.load(files("atomfab_gym.data").joinpath("recoil_80keV_xtb_single.json"))
    probe, focus = ScanningProbe(), bank.positions[32]
    assert bank.finite_probabilities(probe, focus, 0.)["miss"] == 1.
    w = bank.hazards(probe, focus)
    p = bank.finite_probabilities(probe, focus, .001, pair=(0, 32))
    assert sum(p.values()) == pytest.approx(1.)
    assert p["unmeasured"] > 0 and p["exhausted"] == 0 and p["unresolved"] > 0
    assert p["exchange"] > 0 and p["unintended exchange"] == p["limit"] == 0.
    # The limit censors a second request. Zero hits or exactly one
    # verified return before blanking both leave the sheet unchanged.
    short = bank.finite_probabilities(probe, focus, .001, max_hits=1)
    returns = bank.bounds(w, "no change")["resolved"]
    assert short["miss"] == pytest.approx(np.exp(-.001*w.sum()) * (1 + .001*returns))
    assert short["limit"] > 0 and short["exhausted"] == 0.
    assert sum(short.values()) == pytest.approx(1.)
    for args in [dict(dwell=-1.), dict(dwell=.1, max_hits=0), dict(dwell=.1, max_hits=129)]:
        with pytest.raises(ValueError):
            bank.finite_probabilities(probe, focus, **args)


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
    assert hits[0]["time_s"] == t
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


def test_paired_screen_is_signed_and_cannot_replace_controls():
    import json
    root = files("atomfab_gym.data")
    full = EventLibrary.load(root.joinpath('recoil_80keV_dftb_single.json'))
    screen = EventLibrary.load(root.joinpath('recoil_80keV_xtb_single.json'))
    # Use the first draw of one real cell, then compare both cheap draws.
    raw = json.loads(root.joinpath('recoil_80keV_xtb_single.json').read_bytes())
    first = next(r for r in raw["records"] if r["key"][2:] == [5, 0])
    high = EventLibrary(screen.study, [first])
    w = np.zeros_like(high.study.sections)
    w[0, 32, 5] = 2.
    w[0, 32, 2] = 3.  # no target draws
    estimate = high.paired_estimate(full, w, coefficient=1.)
    assert not estimate['screen_controls'] and not estimate['target_controls']
    assert estimate['unmeasured'] == 3.
    assert estimate['target_trials'] == 1 and estimate['screen_trials'] == 2
    channels = estimate['channels']
    assert sum(x['corrected'] for x in channels.values()) == pytest.approx(2.)
    assert channels['exchange']['direct'] == 0.
    assert channels['exchange']['corrected'] == 1.
    assert channels['unresolved']['corrected'] < channels['unresolved']['direct']
    assert channels['exchange']['corrected_se'] is None
    assert channels['exchange']['including_unknown'] == (0., 5.)
    assert channels['exchange']['sampling'][1] < 2.
    # A false positive on the paired draw can produce a negative correction.
    one = EventLibrary(screen.study, [raw["records"][0]])
    w[0, 32, 0] = 2.
    other = one.paired_estimate(full, w, coefficient=1.)
    assert other['channels']['no change']['corrected'] == -1.
    with pytest.raises(ValueError, match="prefix"):
        screen.paired_estimate(one, w)
    study_bank = EventLibrary(study(), [])
    with pytest.raises(ValueError, match="preparations"):
        screen.paired_estimate(study_bank, w)
    with pytest.raises(ValueError):
        study_bank.paired_estimate(study_bank, np.zeros_like(w))


def test_paired_full_audit_and_design_variance():
    root = files('atomfab_gym.data')
    target = EventLibrary.load(root.joinpath('recoil_80keV_xtb_single.json'))
    screen = EventLibrary.load(root.joinpath('recoil_80keV_dftb_single.json'))
    w = np.zeros_like(target.study.sections)
    w[0, 32, :] = target.study.sections[0, 32, :] * 1e8
    result = target.paired_estimate(screen, w)
    assert result['target_controls'] and not result['screen_controls']
    assert result['target_trials'] == result['screen_trials'] == 16
    assert sum(x['direct'] for x in result['channels'].values()) == pytest.approx(w.sum())
    for mark, x in result['channels'].items():
        assert x['corrected'] == x['direct']
        assert x['direct_se'] == x['corrected_se']
        assert x['sampling'][0] <= x['direct'] <= x['sampling'][1]
        assert x['including_unknown'][1] >= x['sampling'][1]
        if mark != 'unresolved':
            assert target.bounds(w, mark)['resolved'] == pytest.approx(x['direct'])


def test_paired_variance_includes_independent_screen_draws():
    root = files("atomfab_gym.data")
    bank = EventLibrary.load(root.joinpath("recoil_80keV_xtb_single.json"))
    # Two real outcomes, followed by a censored screen calculation.
    screen = bank.extend([bank.study.failure((0, 32, 1, 2), "interrupted")])
    weights = np.zeros_like(bank.study.sections)
    weights[0, 32, 1] = 6.
    report = bank.paired_estimate(screen, weights, coefficient=1.)
    recovery = report["channels"]["no change"]
    assert recovery["direct"] == 3.
    assert recovery["corrected"] == pytest.approx(2.)
    assert recovery["direct_se"] == pytest.approx(3.)
    # Identical paired indicators and unit correction reduce to the
    # screen mean. The plug-in variance estimates use both sample sizes.
    assert recovery["corrected_se"]**2 == pytest.approx(4 + 4/3)
    assert report["channels"]["unresolved"]["corrected"] == pytest.approx(4.)
    for bad in (-.5, 1.1, np.nan):
        with pytest.raises(ValueError):
            bank.paired_estimate(screen, weights, coefficient=bad)
    different = RecoilStudy(**dict(bank.study.protocol, seed=125))
    with pytest.raises(ValueError, match="preparations"):
        bank.paired_estimate(EventLibrary(different, []), weights)


def test_scattering_selected_pbe_exchange_stays_outside_random_audit():
    import json
    audit = json.loads(files("atomfab_gym.data").joinpath("paired_recoil_audit.json").read_bytes())

    def library(data):
        return EventLibrary(RecoilStudy(**data["protocol"]), data["records"], controls=data["controls"])

    target, screen = map(library, (audit["target"], audit["screen"]))
    w = np.where(target.structure.site[None, :, None] == audit["site"], target.study.sections*1e8, 0.)
    result = target.paired_estimate(screen, w, coefficient=audit["coefficient"])
    assert result["target_controls"] and result["screen_controls"]
    assert (result["target_trials"], result["screen_trials"]) == (3, 36)
    exchange = result["channels"]["exchange"]
    assert exchange["direct"] == 0.
    assert exchange["corrected"] == pytest.approx(.20418128)
    assert exchange["including_unknown"][1] > 154.

    selected = audit["selected"]
    record = selected["record"]
    # Replicate zero is already in the independent target prefix.
    pool = [r for r in audit["screen"]["records"] if r["key"][2] == selected["band"] and r["key"][3]]
    hits = np.array([r["outcome"] == selected["tilt_mark"] for r in pool])
    f = selected["uniform_fraction"]
    q = f/len(pool) + (1-f)*hits/hits.sum()
    assert np.all(q > 0)
    np.testing.assert_allclose(q, selected["proposal"])
    i = np.random.default_rng(selected["seed"]).choice(len(pool), p=q)
    assert pool[i]["key"] == record["key"] == [0, 32, 2, 8]
    assert record["study"] == target.study.digest
    x, phi, dv = target.study.draw(record["key"])
    assert x == pytest.approx(record["cm_x"]) and phi == pytest.approx(record["cm_phi_rad"])
    assert np.linalg.norm(dv[:2]) > 0
    assert record["exchanges"] == [[0, 32]]
    assert record["outcome"] == "exchange" and record["md_fs"] == 320.
    with pytest.raises(ValueError, match="missing"):
        target.extend([record])


def test_site_contrast_matches_lattice_site_across_atom_orders():
    root = files("atomfab_gym.data")
    pair, single = [EventLibrary.load(root.joinpath(f"recoil_80keV_xtb_{c}.json"))
                    for c in ("pair", "single")]
    # Carbon site 32 has different persistent atom IDs after adding the second Si.
    assert pair.structure.site[33] == single.structure.site[32] == 32
    result = pair.site_contrast(single, 32, "damage")
    assert result["pairs"] == 16 and result["unresolved_pairs"] == 14
    assert result["unmeasured"] == 0
    assert result["verified_difference"] == pytest.approx(42.89873991)
    assert result["paired_se"] == pytest.approx(32.09122471)
    assert result["identification"] == pytest.approx([-71.22920765, 91.12304824])
    lo, hi = result["identification"]
    assert result["interval"][0] < lo < 0 < hi < result["interval"][1]
    reverse = single.site_contrast(pair, 32, "damage")
    for bound in ("identification", "interval"):
        np.testing.assert_allclose(result[bound], -np.array(reverse[bound])[::-1])
    # Identical observed differences are no guarantee of population agreement.
    ex = pair.site_contrast(single, 32, "exchange")
    assert ex["paired_se"] == 0 and ex["interval"][0] < 0 < ex["interval"][1]


def test_site_contrast_preserves_unobserved_and_failed_mass():
    import json
    item = files("atomfab_gym.data").joinpath("recoil_80keV_xtb_single.json")
    raw = json.loads(item.read_bytes())
    s = RecoilStudy(**raw["protocol"])
    empty = EventLibrary(s, [], controls=raw["controls"])
    mass = s.sections[0, 32].sum() * 1e8
    for site in (32, 1):
        r = empty.site_contrast(empty, site, "exchange")
        assert r["pairs"] == 0 and r["paired_se"] is None
        assert r["unmeasured"] == pytest.approx(mass)
        assert r["identification"] == r["interval"] == pytest.approx([-mass, mass])
    failed = empty.extend([s.failure((0, 32, 0, 0), "nonconvergence")])
    partial = failed.site_contrast(empty.extend(raw["records"][:1]), 32, "no change")
    assert partial["pairs"] == partial["unresolved_pairs"] == 1
    assert partial["paired_se"] is None
    assert partial["unmeasured"] == pytest.approx(mass - s.sections[0, 32, 0]*1e8)
    assert partial["identification"][0] <= 0 <= partial["identification"][1]
    with pytest.raises(ValueError, match="equal paired"):
        failed.site_contrast(empty, 32, "damage")


def test_site_contrast_rejects_inapplicable_studies():
    root = files("atomfab_gym.data")
    pair, wide, single, failed = [EventLibrary.load(root.joinpath(f"recoil_80keV_{c}.json"))
                                  for c in ("xtb_pair", "xtb_pair_wide", "xtb_single", "dftb_single")]
    with pytest.raises(ValueError, match="protocol"):
        pair.site_contrast(wide, 32, "damage")
    with pytest.raises(ValueError, match="zero-impulse"):
        pair.site_contrast(failed, 32, "damage")
    with pytest.raises(ValueError, match="species"):
        pair.site_contrast(single, 33, "damage")
    for site, outcome, alpha in [(48, "damage", .05), (32, "unknown", .05), (32, "damage", 1.)]:
        with pytest.raises(ValueError):
            pair.site_contrast(single, site, outcome, alpha=alpha)
    pair.study.protocol["seed"] += 1
    with pytest.raises(ValueError, match="changed"):
        pair.site_contrast(single, 32, "damage")
