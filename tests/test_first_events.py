"""The counts below are artificial unit-test inputs, never a calibration."""
from contextlib import closing
from dataclasses import replace
from importlib.resources import files
import json

import gymnasium as gym
import numpy as np
import pytest
from scipy.stats import chi2

from atomfab_gym import IrradiationEnv, StructureDesign, encode_action, legal_actions, silicon_sites
from atomfab_gym.physics.probe import ScanningProbe
from atomfab_gym.simulation.first_events import MeasuredRates
from atomfab_gym.simulation.quantum_events import EventLibrary

PAIR = StructureDesign("shared", 4, 3, (32, 33), initial=(31, 33))
PROBE = ScanningProbe(dwell_s_per_unit=1.)
A, B = encode_action(0, 1, 1), encode_action(1, 1, 1)


def document():
    return dict(protocol="measured_first_event_v1", source="test fixture", preparation="test",
                nx=4, ny=3, initial=[31, 33], temperature_K=290, beam_keV=60,
                current_pA=35, fwhm_A=1.1, convergence_mrad=30, max_dwell_s=2,
                records=[dict(focus_site=32, live_s=10., damage=1, unresolved=2,
                              exchanges=[[31, 32, 3], [33, 32, 6], [31, 30, 0], [31, 44, 0],
                                         [33, 22, 0], [33, 34, 0]])])


def measured(doc, design=PAIR, probe=PROBE):
    return IrradiationEnv(design, manual=True, probe=probe, measurements=MeasuredRates(**doc))


def test_registered_and_seeded_irradiation():
    d = StructureDesign("one", 4, 3, (32,), initial=(31,))
    with gym.make("atomfab_gym/Irradiation-v0", design=d, manual=True) as env:
        obs, info = env.reset(seed=971)
        assert info["model"] == "isolated_c12_v1" and not info["calibrated"]
        assert "site_rates" not in obs and info["physical_fabrication_s"] is None
        report = env.unwrapped.rate_report(A)
        assert report["uncertainty"] is None
        assert report["probabilities"] == env.unwrapped.probabilities(A)
        assert report["probabilities"]["miss"] == pytest.approx(np.exp(-sum(report["rates_s"].values())))
        direct = IrradiationEnv(d, manual=True)
        direct.reset(seed=971)
        np.testing.assert_equal(env.step(A), direct.step(A))


@pytest.mark.parametrize("mode", ["ansi", "rgb_array"])
def test_irradiation_render_keeps_last_intact_map_on_censoring(mode):
    with gym.make("atomfab_gym/Irradiation-v0", design=PAIR, manual=True,
                  render_mode=mode, probe=PROBE, measurements=MeasuredRates(**document())) as env:
        env.reset(seed=1)
        initial = env.render()
        _, _, terminated, truncated, info = env.step(A)
        assert not terminated and truncated and info["outcome_status"] == "unresolved"
        if mode == "ansi":
            assert "last intact Si [31, 33]" in env.render() and "beam on 0 s" in initial
            assert env.render() != initial
        else:
            assert initial.dtype == np.uint8 and initial.shape[-1] == 3 and np.ptp(initial) > 0
            np.testing.assert_array_equal(env.render(), initial)


def test_command_bounds_and_real_library():
    bank = EventLibrary.load(files("atomfab_gym.data").joinpath("recoil_80keV_xtb_single.json"))
    d = StructureDesign("one", 4, 3, (32,), initial=(31,))
    with gym.make("atomfab_gym/Irradiation-v0", design=d, manual=True,
                  beam_keV=80, recoil=bank, probe=PROBE) as wrapped:
        env = wrapped.unwrapped
        env.reset(seed=1, options={"positions_A": bank.positions})
        for action in (A, 0):
            result = env.rate_report(action)
            p, r, u = result["probabilities"], result["rates_s"], result["uncertainty"]
            assert p == env.probabilities(action)
            assert sum(p.values()) == pytest.approx(1.)
            assert u["unmeasured_s"]+u["unresolved_sampled_s"] == pytest.approx(r["unresolved"])
            assert u["unmeasured_s"] > 0
            assert (r["exchange"] > 0) == (action == A)
            assert (r["unintended exchange"] > 0) == (action != A)
            for cause, (l, h) in u["probability_intervals"].items():
                assert 0 <= l <= p[cause]+1e-12 <= h+1e-12 <= 1+1e-12
            # In particular an unobserved damage mark has a nonzero upper limit.
            assert not p["damage"] and u["probability_intervals"]["damage"][1] > 0
        assert env.step(A)[-1]["event"] == "exchange"


def test_shared_carbon_one_clock_two_different_branches():
    m = MeasuredRates(**json.loads(json.dumps(document())))
    with gym.make("atomfab_gym/Irradiation-v0", design=PAIR,
                  manual=True, measurements=m, probe=PROBE) as wrapped:
        obs, info = wrapped.reset(seed=2)
        assert info["temperature_K"] == 290 and info["library_sha256"] == m.digest
        assert info["structural_action_mask"].sum() == 18
        assert legal_actions(obs).tolist() == [A, A+1, B, B+1]
        env = wrapped.unwrapped
        a, b = env.rate_report(A), env.rate_report(B)
        assert a["rates_s"] == {"exchange": .3, "unintended exchange": .6, "damage": .1, "unresolved": .2}
        assert b["rates_s"]["exchange"] == .6
        assert b["probabilities"]["miss"] == pytest.approx(np.exp(-1.2))
        assert a["probabilities"]["damage"] == pytest.approx(-np.expm1(-1.2)/12)
        u = a["uncertainty"]
        assert u["rate_intervals_s"]["damage"] == pytest.approx(
            [chi2.ppf(.05/8, 2)/20, chi2.isf(.05/8, 8)/20])
        seen = set()
        for seed in range(100):
            def draw(action):
                wrapped.reset(seed=seed)
                end, reward, done, truncated, info = wrapped.step(action)
                assert done != truncated and not end["action_mask"].any()
                assert not info["continuation_supported"]
                assert bool(reward) == (silicon_sites(end) == (32, 33))
                if info["event"] == "unresolved":
                    assert info["damage"] is None and truncated
                    assert not info["damage_known"] and info["outcome_status"] == "unresolved"
                seen.add(info["event"])
                return silicon_sites(end), info["delivered_s"], info["damage"]
            assert draw(A) == draw(B)
        assert seen == {"exchange", "unintended exchange", "damage", "unresolved", "miss"}


def test_vector_damage_mask_distinguishes_unknown_from_false():
    with closing(gym.vector.SyncVectorEnv([lambda: measured(document())] * 2)) as env:
        env.reset(seed=0)
        *_, info = env.step([A, 0])
        assert info["outcome_status"].tolist() == ["classified", "unsupported"]
        assert info["damage_known"].tolist() == [True, False]
        assert not info["damage"][0]


def test_missing_focus_and_censoring_are_not_misses():
    env = measured(document())
    for action in (0, A+2):
        obs, _ = env.reset(seed=3)
        with pytest.raises(ValueError, match="Unmeasured"):
            env.rate_report(action)
        end, r, done, truncated, info = env.step(action)
        assert not done and not r and truncated and info["damage"] is None
        assert info["event"] == "unsupported" and not info["delivered_s"] and not info["exposure"]
        np.testing.assert_equal(end["si_at_site"], obs["si_at_site"])
    d = document()
    row = d["records"][0]
    row["damage"] = row["unresolved"] = 0
    for branch in row["exchanges"]:
        branch[2] = 0
    env = measured(d)
    env.reset(seed=5)
    assert env.probabilities(A)["miss"] == 1
    u = env.rate_report(A)["uncertainty"]
    assert u["probability_intervals"]["damage"][1] > 0
    assert u["probability_intervals"]["miss"] == pytest.approx((np.exp(np.log(.05/8)/10), 1.))
    with pytest.raises(ValueError):
        env.rate_report(A, alpha=0)


def test_no_measurement_transfer_or_implicit_zero():
    with pytest.raises(ValueError, match="Unmeasured"):
        measured(document(), probe=replace(PROBE, current_pA=36))
    with pytest.raises(ValueError, match="Unmeasured"):
        measured(document(), design=replace(PAIR, initial=(31, 34)))
    with pytest.raises(ValueError):
        measured(document(), design=replace(PAIR, protected=(30, 44)), probe=replace(PROBE, dwell_s_per_unit=3))
    for changes in (dict(damage=-1), dict(live_s=0), dict(live_s=True), dict(unresolved=False), dict(focus_site=31),
                    dict(exchanges=[[31, 32, 1]]), dict(exchanges=[[31, 32, 1], [31, 32, 2]])):
        d = document()
        d["records"][0].update(changes)
        with pytest.raises(ValueError):
            measured(d)


def test_external_arrays_cannot_change_coverage_or_carbon_identity():
    data = document()
    data["max_dwell_s"] = .3
    env = measured(data, probe=replace(PROBE, dwell_s_per_unit=.1))
    obs, info = env.reset(seed=13)
    assert legal_actions(obs).tolist() == [A, A+1, A+2, B, B+1, B+2]
    carbon = obs["atom_at_site"][32]
    obs["atom_at_site"].fill(0)
    env.action_masks().fill(False)
    obs["action_mask"].fill(0)
    info["structural_action_mask"].fill(0)
    assert env.rate_report(A+2)["dwell_s"] == pytest.approx(.3)
    assert env.step(A)[-1]["intended_pair"] == (0, carbon)


def test_probability_summary_keeps_unresolved_trials():
    from atomfab_gym.evaluation.beam_experiment import probability_summary

    assert probability_summary([None])["probability"] is None
    result = probability_summary([False, None, True])
    assert (result["classified"], result["unknown"], result["probability"]) == (2, 1, .5)
    assert result["sample_bounds"] == [1/3, 2/3]
    assert result["wilson95"][0] < .5 < result["wilson95"][1]
