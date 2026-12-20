"""Check offline sampling against ordinary scans and known competing hazards."""
from dataclasses import replace

import numpy as np
import pytest

from atomfab_gym import STEMEnv, STEMScenario, StructureDesign
from atomfab_gym.physics.microscope import ADFCamera
from atomfab_gym.simulation.stem import STEMResponse


LATTICE = STEMEnv(StructureDesign("one", 6, 4, (39,))).lattice
SCENE = STEMScenario(pbe_projection=True, surround=True, loss_image="contracted",
                     scan_halo=(.5, 4.26), scan_background_Hz=320000.,
                     drift_A_s=(.12, -.1), interaction="nominal")
CAMERA = ADFCamera(pixels=(48, 64), pixel_dwell_s=.0015, current_pA=85.)


def raster(scene=SCENE, energy=60.):
    return STEMResponse(LATTICE, scene, energy, 35., scan_order="raster", raster_bin=4)


@pytest.mark.parametrize("passes", [1, 2, 4])
def test_sequential_scans_share_physics_dose_and_history(passes):
    model = raster(energy=55.)
    camera = replace(CAMERA, pixel_dwell_s=CAMERA.pixel_dwell_s/passes)
    det = camera.cross_sections(55., np.array([12., 28.085]), np.array([6, 14]))
    for seed in range(6):
        state = (40, 56)
        offline = model.sample_raster(state, CAMERA, np.random.default_rng(seed),
                                      start=.5, passes=passes)
        rng = np.random.default_rng(seed)
        events, frames, vacancy = [], [], None
        for k in range(passes):
            state, changes, image, stop = model.expose(
                state, .5+k*camera.duration_s, camera.duration_s, rng, camera=camera,
                detector_areas=det, vacancy=vacancy)
            events.extend(changes)
            if stop:
                break
            if changes and changes[-1][1].kind == "knock-on":
                vacancy = changes[-1][1].site
            frames.append(image)
        assert offline["last_intact"] == state
        assert offline["events"] == tuple(events)
        assert offline["reason"] == stop
        assert offline["weight"] == 1.
        if stop is None:
            np.testing.assert_array_equal(offline["expected"], frames)
        else:
            assert offline["expected"] is None


@pytest.mark.parametrize("kind", ["knock-on", "exchange"])
@pytest.mark.parametrize("passes", [1, 3])
def test_stratified_first_hit_keeps_exact_competing_survival(kind, passes):
    model = raster()
    quiet = model.sample_raster((40,), CAMERA, None, first="none", passes=passes)
    assert not quiet["events"] and quiet["expected"].shape == (passes, 12, 16)
    total = -np.log(quiet["weight"])
    # For isolated Si both hazards follow the same local illumination.
    # The survival weight can be checked for each draw, without time binning.
    f = model.sections[int(kind == "knock-on")]/model.sections.sum()
    p = -np.expm1(-total*f)
    for seed in [4, 9, 12, 17, 325]:
        u = np.random.default_rng(seed).random()
        sample = model.sample_raster((40,), CAMERA, np.random.default_rng(seed),
                                     first=kind, passes=passes)
        t, mark = sample["events"][0]
        assert mark.kind == kind and 0 <= t < CAMERA.duration_s
        assert sample["weight"] == pytest.approx(p*(1-u*p)**((1-f)/f), rel=1e-10)
        if kind == "knock-on":
            assert len(sample["events"]) == 1
            before = int(t*passes/CAMERA.duration_s)
            np.testing.assert_array_equal(sample["expected"][:before], quiet["expected"][:before])
            assert np.any(sample["expected"][before:] != quiet["expected"][before:])


def test_unmodeled_and_impossible_first_marks():
    rng = np.random.default_rng(10)
    model = raster(STEMScenario())
    loss = model.sample_raster((40,), CAMERA, rng, first="knock-on", passes=3)
    assert loss["reason"] == "knock-on" and loss["expected"] is None and loss["weight"] > 0
    shared = raster(replace(SCENE, shared="unresolved"))
    stop = shared.sample_raster((40, 56), CAMERA, rng, first="unresolved")
    assert stop["expected"] is None and stop["reason"] == "unresolved"
    for kwargs in [dict(first="damage"), dict(first="no"), dict(passes=True),
                   dict(passes=0), dict(start=-1)]:
        with pytest.raises(ValueError):
            model.sample_raster((40,), CAMERA, rng, **kwargs)
    with pytest.raises(ValueError):
        model.sample_raster((40,), replace(CAMERA, current_pA=0.), rng, first="exchange")
    with pytest.raises(ValueError):
        STEMResponse(LATTICE, SCENE, 60., 35.).sample_raster((40,), CAMERA, rng)


def test_scan_stack_keeps_public_dose_and_hidden_event_history():
    from gymnasium.utils.env_checker import check_env
    from examples.stem_raster import instrument

    template, _ = instrument("pair", "bin8")
    design = template.design
    sc = replace(template.scenarios[0], loss_image="contracted")
    with STEMEnv(design, manual=True, scenarios=(sc,), camera=template.camera,
                 scan_order="raster", raster_bin=8, scan_passes=4) as env:
        check_env(env, skip_render_check=True)
        initial, _ = env.reset(seed=370)
        assert initial["scan_frames"].shape == (4, 64, 64)
        assert not np.any(initial["scan_frames"])
        dose = np.zeros(len(env.lattice.ids))
        reference = env._response.sample_raster(design.initial, env.camera, env._rng(4),
                                                passes=4, fluence=dose)
        counts = env._rng(5).poisson(reference["expected"])
        obs, _, done, trunc, receipt = env.step(env.command(env.SCAN))
        assert not (done or trunc)
        assert env.observation_space.contains(obs)
        assert receipt["imaging_electrons"] == template.scan_cost
        assert receipt["elapsed_s"] == env.camera.duration_s
        assert initial["budget"][0] == obs["budget"][0]+1
        assert "weight" not in obs and "events" not in receipt
        np.testing.assert_array_equal(obs["scan_frames"], counts)
        np.testing.assert_array_equal(obs["image"], counts.sum(0))
        obs["scan_frames"][:] = 0
        stale, *_ = env.step(env.command(env.PULSE, (4., 4.), .01))
        assert stale["image_age_s"] > 0 and not stale["operation_mask"][env.PULSE]
        np.testing.assert_array_equal(stale["scan_frames"], counts)
        env.step(env.command(env.ABORT))
        assert env.audit()["scan_passes"] == 4
        assert np.all(np.asarray(env.audit()["supported_fluence_e_A2"]) >= dose)
    with pytest.raises(ValueError):
        STEMEnv(design, scenarios=(sc,), scan_passes=2)


def test_no_extra_clock_after_loss_and_no_partial_images_on_censoring(monkeypatch):
    from atomfab_gym.simulation.stem import _Raster

    calls = []
    def first_loss(self, areas, sites, start, end, rng):
        calls.append(1)
        return (end-start)/2, 0  # First mark in the isolated clock is a knock-on.
    monkeypatch.setattr(_Raster, "hit", first_loss)
    design = StructureDesign("one", 6, 4, (39,), initial=(40,))
    for mode in ("vacancy", None):
        sc = STEMScenario(loss_image=mode)
        with STEMEnv(design, manual=True, scenarios=(sc,), scan_order="raster",
                     camera=CAMERA, scan_passes=3) as env:
            env.reset(seed=543)
            calls.clear()
            obs, _, done, _, receipt = env.step(env.command(env.SCAN))
            assert len(calls) == 1
            assert receipt["imaging_electrons"] == env.scan_cost
            if mode:
                assert obs["image_valid"] and not done
                env.step(env.command(env.SCAN))
                assert len(calls) == 1
                _, _, done, _, info = env.step(env.command(env.PULSE, (1., 2.), .01))
                assert done and info["incident_electrons"] == 0
                assert env.audit()["reason"] == "pulse after loss"
            else:
                assert done and not obs["image_valid"]
                assert not obs["scan_frames"].any() and not obs["image"].any()


def test_raster_score_parity_and_gain_invariance():
    from atomfab_gym.perception import raster_scores, intact_deficit
    from examples.stem_raster import instrument

    env, _ = instrument("pair", "bin8")
    model = env._responses[0]
    sites, lat = env.design.initial, env.lattice
    sample = model.sample_raster(sites, env.camera, np.random.default_rng(43),
                                 first="none", passes=3)
    images = np.random.default_rng(45).poisson(sample["expected"])
    xy, field = model.translate(2.)[:, :2], model.box[:2]
    ref = raster_scores(images, lat, xy, sites, field)
    assert ref["deficit"] == intact_deficit(images.sum(axis=0), lat, xy, sites, field)
    assert min(ref["forward"], ref["reverse"]) >= ref["static"]
    assert raster_scores(images*2.5, lat, xy, sites, field) == pytest.approx(ref)
    mirrored = raster_scores(images[::-1, ::-1], lat, xy*[1., -1.]+[0., field[1]], sites, field)
    assert mirrored["reverse"] == pytest.approx(ref["forward"])
    assert mirrored["forward"] == pytest.approx(ref["reverse"])
    assert raster_scores(images[:1], lat, xy, sites, field) == raster_scores(images[0], lat, xy, sites, field)
    assert raster_scores(images*0, lat, xy, sites, field) is None
    for bad in [-images, images[:0], images.ravel()]:
        with pytest.raises(ValueError):
            raster_scores(bad, lat, xy, sites, field)


def test_raster_warning_requires_separate_scans(monkeypatch):
    from atomfab_gym import perception
    from atomfab_gym.agents.stem import image_controller
    from examples.stem_raster import instrument

    env, _ = instrument("pair", "bin8")
    design = replace(env.design, initial=None)
    with pytest.raises(ValueError):
        image_controller(design, register="lattice", review="raster")
    with pytest.raises(ValueError):
        image_controller(design, register="sites", review="raster", raster_limit=0)
    policy = image_controller(design, register="sites", review="raster", fwhm_A=1.42)
    monkeypatch.setattr(perception, "raster_scores", lambda *a, **kw: {"forward": 4.1})
    obs, _ = env.reset(seed=2833)
    obs, *_ = env.step(policy(obs))
    assert policy(obs)["operation"] == env.SCAN
    assert policy(obs)["operation"] == env.SCAN
    obs, *_ = env.step(policy(obs))
    assert policy(obs)["operation"] == env.ABORT
