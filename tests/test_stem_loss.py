"""Frozen detector hypotheses and post-loss observation boundaries."""
from dataclasses import replace

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from atomfab_gym import PulseMonitor, STEMEnv, STEMScenario, StructureDesign
from atomfab_gym.agents.stem import image_controller
from atomfab_gym.perception import column_evidence
from atomfab_gym.simulation import stem


ONE = StructureDesign("one", 6, 4, (39,), initial=(40,))
SCAN = STEMEnv.command(STEMEnv.SCAN)


def prepared(mode, **kwargs):
    env = STEMEnv(ONE, manual=True, scenarios=(STEMScenario(loss_image=mode),), **kwargs)
    env.reset(seed=1234)
    return env


def sequence(monkeypatch, *hits):
    jumps = iter(hits)

    def next_hit(rates, remaining, rng):
        jump = next(jumps, None)
        return (remaining, None) if jump is None else jump

    monkeypatch.setattr(stem, "next_hit", next_hit)


@pytest.mark.parametrize("mode", ["vacancy", "contracted"])
def test_no_privileged_loss_signal_or_free_second_pulse(monkeypatch, mode):
    env = prepared(mode)
    pulse = env.command(env.PULSE, env.lattice.positions[39, :2], 1.)
    sequence(monkeypatch, None, (.3, 2))
    before, *_ = env.step(SCAN)
    after, reward, terminal, truncated, info = env.step(pulse)
    assert info["status"] == "delivered" and info["delivered_s"] == 1.
    assert not (reward or terminal or truncated)
    np.testing.assert_array_equal(before["image"], after["image"])
    with pytest.raises(RuntimeError):
        env.audit()
    assert env.step(pulse)[4]["status"] == "scan required"
    frame, reward, terminal, truncated, receipt = env.step(SCAN)
    assert not (reward or terminal or truncated)
    assert frame["operation_mask"][env.PULSE] and frame["image_valid"]
    assert receipt["imaging_electrons"] == 2*env.scan_cost
    assert not {"missing_carbon", "events", "damage"} & set(receipt)
    _, reward, terminal, truncated, stop = env.step(pulse)
    assert terminal and not (reward or truncated)
    assert stop["delivered_s"] == 0 and stop["total_electrons"] == receipt["total_electrons"]
    audit = env.audit()
    assert audit["reason"] == "pulse after loss" and audit["missing_carbon"] == 39
    assert audit["damage"] and audit["full_fluence"]
    assert audit["final"] is None and audit["last_intact"] == (40,)
    assert all(r["sites"] is None for r in audit["records"][1:])
    env.reset(seed=1234)
    env.step(SCAN)
    clean, *_, charge = env.step(pulse)
    np.testing.assert_equal(clean, after)
    assert charge == info
    env.step(env.command(env.ABORT))
    assert "missing_carbon" not in env.audit()


def test_declaring_matching_addresses_after_loss_fails(monkeypatch):
    env = prepared("contracted", monitor=PulseMonitor(relative_rise=None))
    sequence(monkeypatch, None, (.1, 3), (.1, 2))
    env.step(SCAN)
    obs, _, _, _, info = env.step(env.command(env.PULSE, env.lattice.positions[39, :2], 1.))
    assert info["delivered_s"] == 1. and obs["pulse_samples"] > 2
    env.step(SCAN)
    _, reward, term, trunc, _ = env.step(env.command(env.FINISH))
    assert term and not (reward or trunc)
    a = env.audit()
    assert a["damage"] and a["last_intact"] == a["target"] and a["missing_carbon"] == 40


def test_loss_during_raster_does_not_rewrite_earlier_rows(monkeypatch):
    env = prepared("contracted", scan_order="raster")
    camera, model = env.camera, env._response
    dose = np.zeros(len(env.lattice.ids))

    def read(**kwargs):
        return model.expose((40,), 0., camera.duration_s, None,
                            camera=camera, detector_areas=env._detector, **kwargs)

    monkeypatch.setattr(stem._Raster, "hit", lambda *args: (camera.duration_s, None))
    before = read()[2]
    after = read(vacancy=39, fluence=dose)[2]
    assert dose[39] == 0 and dose[40] > 0
    monkeypatch.setattr(stem._Raster, "hit", lambda *args: (camera.duration_s/2, 2))
    _, events, mixed, reason = read()
    assert reason is None and len(events) == 1 and events[0][1].site == 39
    top = camera.pixels[0]//2
    assert not np.allclose(before, after)
    np.testing.assert_allclose(mixed[:top], before[:top])
    np.testing.assert_allclose(mixed[top:], after[top:])


@pytest.mark.parametrize("sites", [(40,), (40, 56), (38, 40, 56)])
def test_projection_and_evidence(sites):
    env = prepared(None)
    lat = env.lattice
    case = STEMScenario(loss_image="contracted", rotation_deg=13., interaction="nominal",
                        pbe_projection=True)
    model = stem.STEMResponse(lat, case, 60., 35.)
    original = model.translate(0.)[:, :2]
    shifted = model.translate(0., sites, vacancy=39)[:, :2]
    owners = list(sites)
    np.testing.assert_allclose(shifted[owners], original[owners] +
                               (original[39] - original[owners])/(1+len(owners)))
    scores = column_evidence(None, lat, original, shifted[owners], model.box)
    # A single Si at a bond midpoint can be assigned to either endpoint.
    key = next(i for i in (39, 40) if i in scores) if len(sites) == 1 else 39
    assert scores[key] == (pytest.approx(1.), None)
    weights = np.ones(len(original))
    weights[owners] = 4.
    for missing in (False, True):
        weights[39] = float(not missing)
        image = env.camera.project(original, weights, model.box, np.array(stem.OPEN))
        scores = column_evidence(image, lat, original, original[owners], model.box,
                                 fwhm_A=env.camera.fwhm_A)
        assert scores[39] == (0., pytest.approx(weights[39], abs=1e-8))


def test_review_requires_new_scan_and_resets(monkeypatch):
    env = prepared("vacancy")
    guide = image_controller(replace(ONE, initial=None), register="lattice", review="contrast")
    assert guide(env.reset(seed=1234)[0])["operation"] == env.SCAN
    sequence(monkeypatch, (.0001, 2))
    obs = env.step(SCAN)[0]
    assert guide(obs)["operation"] == guide(obs)["operation"] == env.SCAN
    assert guide(env.step(SCAN)[0])["operation"] == env.ABORT
    assert guide(env.reset(seed=1234)[0])["operation"] == env.SCAN
    assert guide(obs)["operation"] == env.SCAN


def test_scope(monkeypatch):
    check_env(prepared("contracted"))
    with pytest.raises(ValueError):
        STEMScenario(loss_image="recovered")
    with pytest.raises(ValueError):
        image_controller(ONE, review="contrast")
    with pytest.raises(ValueError):
        image_controller(ONE, register="lattice", review="contrast", fwhm_A=-1.)
    env = prepared(None)
    sequence(monkeypatch, (.001, 2))
    assert env.step(SCAN)[2]
    a = env.audit()
    assert a["reason"] == "knock-on" and not a["full_fluence"]
    assert "missing_carbon" not in a
    with pytest.raises(ValueError):
        env._response.translate(0., (40,), vacancy=39)
    with pytest.raises(ValueError):
        env._response.expose((40,), 0., 1., None, focus=(0., 0.), vacancy=39)


def test_bond_review_survives_a_midpoint_assignment_flip(monkeypatch):
    from types import SimpleNamespace
    from atomfab_gym import perception

    env = prepared("contracted")
    frame = SimpleNamespace(field_scale=1., sites=lambda image, field, xy, **kwargs: xy)
    monkeypatch.setattr(perception, "graphene_frame", lambda *args: frame)
    sequence(monkeypatch, (.0001, 2))
    a, b = env.step(SCAN)[0], env.step(SCAN)[0]
    # At identical physical support, shift just the localized center across
    # the midpoint. Only the assigned direction of this bond changes.
    x, y = env.lattice.positions[[39, 40], :2]
    for mode, op in (("contrast", env.SCAN), ("bond", env.ABORT)):
        peaks = iter([[(x+y)/2 + sign*.01*(x-y)] for sign in (-1, 1)])
        monkeypatch.setattr(perception, "locate_peaks", lambda *args: np.asarray(next(peaks)))
        agent = image_controller(ONE, register="lattice", review=mode)
        assert agent(a)["operation"] == env.SCAN
        assert agent(b)["operation"] == op


def test_non_ejection_reaction_stays_outside_image_model(monkeypatch):
    sc = STEMScenario(interaction="nominal", shared="damage", loss_image="vacancy")
    pair = StructureDesign("pair", 6, 4, (39, 56), initial=(40, 56))
    env = STEMEnv(pair, manual=True, scenarios=(sc,))
    env.reset(seed=1234)
    marks, _, _ = env._response._channels(pair.initial)
    i = next(i for i, mark in enumerate(marks) if mark.kind == "damage")
    sequence(monkeypatch, (.0001, i))
    _, reward, terminal, truncated, receipt = env.step(SCAN)
    assert not (reward or truncated) and terminal
    assert receipt["status"] == "outside intact model"
    a = env.audit()
    assert a["reason"] == "damage" and "missing_carbon" not in a
