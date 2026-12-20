"""Blind checks on simulated image contrast, translation and carbon-site review."""
from dataclasses import replace

import numpy as np
import pytest

from atomfab_gym import STEMEnv, STEMScenario, StructureDesign
from atomfab_gym.physics.microscope import ADFCamera
from atomfab_gym.simulation.stem import STEMResponse


DESIGN = StructureDesign("test", 6, 4, (39,), initial=(40,))


@pytest.mark.parametrize("order,size", [("interleaved", None), ("raster", None),
                                        ("raster", 1), ("raster", 4)])
def test_blend_integrates_live_time_without_changing_exposure(order, size):
    cam = ADFCamera(pixels=(32, 40), pixel_dwell_s=.003)
    sc = STEMScenario(pbe_projection=True, loss_image="contracted", scan_fraction=.32)
    base = STEMEnv(DESIGN, camera=cam)
    lat = base.lattice
    # The same native scan and random stream drive all three projections.
    def expose(scene):
        model = STEMResponse(lat, scene, 60., 35., scan_order=order, raster_bin=size)
        fluence = np.zeros(len(lat.ids))
        sites, events, means, why = model.expose((40,), 0., cam.duration_s,
                np.random.default_rng(737), camera=cam, detector_areas=base._detector, fluence=fluence)
        assert why is None
        return sites, events, means, fluence

    narrow = replace(sc, scan_blur_A=.9)
    core = expose(narrow)
    broad = expose(replace(sc, scan_blur_A=np.sqrt(4.26**2-cam.fwhm_A**2)))
    blend = expose(replace(narrow, scan_halo=(.35, 4.26), scan_background_Hz=2000.))
    assert blend[:2] == broad[:2] == core[:2]
    np.testing.assert_array_equal(core[3], blend[3])
    np.testing.assert_allclose(blend[2], .65*core[2]+.35*broad[2]+2000*cam.duration_s/blend[2].size)


def test_camera_settings_do_not_change_parked_detector():
    plain = STEMScenario(surround=True)
    alternative = replace(plain, scan_halo=[.5, 4.26], scan_background_Hz=3.2e5)
    from atomfab_gym import PulseMonitor
    def run(sc):
        with STEMEnv(DESIGN, scenarios=(sc,), monitor=PulseMonitor(), manual=True) as env:
            env.reset(seed=84329)
            image, *_ = env.step(env.command(env.SCAN))
            obs, _, done, truncated, receipt = env.step(env.command(env.PULSE, env.lattice.positions[39, :2], 3.))
            if not done and not truncated:
                env.step(env.command(env.ABORT))
            return image["image"], obs["pulse_counts"], receipt, env.audit()["records"]
    x, y = run(plain), run(alternative)
    assert not np.array_equal(x[0], y[0])
    np.testing.assert_array_equal(x[1], y[1])
    assert x[2:] == y[2:]


@pytest.mark.parametrize("settings", [dict(scan_halo=(0., 4.26)), dict(scan_halo=(.5, 1.)),
                                      dict(scan_halo=(.5, np.inf)), dict(scan_halo=(.5,)),
                                      dict(scan_background_Hz=-1.), dict(scan_background_Hz=np.nan)])
def test_invalid_detector_settings(settings):
    with pytest.raises(ValueError):
        STEMEnv(DESIGN, scenarios=(STEMScenario(**settings),))


def pair_scan():
    from examples.stem_raster import instrument
    template, _ = instrument("pair", "bin8")
    case = replace(template.scenarios[0], rotation_deg=0., scan_halo=(.5, 4.26),
                   offset_A=(np.sqrt(3)*1.42, 0.), scan_background_Hz=320000., scan_fraction=1.,
                   loss_image="contracted")
    return STEMEnv(template.design, manual=True, camera=template.camera, scan_order="raster",
                   raster_bin=8, scenarios=(case,), electron_budget=16e9)


def observed(env, sites, vacancy=None):
    camera = env.camera
    _, events, means, why = env._response.expose(
        sites, 0., camera.duration_s, np.random.default_rng(7), camera=camera,
        detector_areas=env._detector, vacancy=vacancy)
    assert not events and not why
    return np.random.default_rng(84002).poisson(means).astype(np.int32)


def test_reference_resolves_alias_without_tracking_the_moving_atom():
    from atomfab_gym.agents.stem import image_controller
    with pair_scan() as env:
        obs, _ = env.reset(seed=83181)
        drawing = replace(env.design, initial=None)
        anchored = image_controller(drawing, register="sites", reference_si=(181, 179))
        estimates = []
        def record(sites, xy, obs):
            estimates.append(sites)
            return xy[180]
        blind = image_controller(drawing, register="sites", aim_fn=record)
        assert anchored(obs)["operation"] == env.SCAN
        obs, *_ = env.step(env.command(env.SCAN))
        obs.update(image=observed(env, (179, 181)))
        expected = env._response.translate(0.)[180, :2]/env.scenarios[0].field_scale
        cmd = anchored(obs)
        assert cmd["operation"] == env.PULSE
        assert np.linalg.norm(cmd["xy_A"]-expected) < .15
        # An incorrect lattice address can still yield a useful first pulse.
        blind(obs)
        assert len(estimates) == 1 and estimates[0] != (179, 181)
        # Measure the changed pair in the same frame, independently of the target.
        after = dict(obs, image=observed(env, (179, 180)))
        assert anchored(after)["operation"] == env.FINISH
        assert blind(after)["operation"] != env.FINISH
        # At the start of a different episode this incompatible pattern is rejected.
        anchored(env.reset(seed=126)[0])
        assert anchored(after)["operation"] == env.ABORT


def test_deficit_separates_two_frozen_limits_and_rejects_unscorable_images():
    from atomfab_gym.perception import intact_deficit
    with pair_scan() as env:
        env.reset(seed=77)
        lat, model = env.lattice, env._response
        ids = (179, 181)
        def read(image):
            return intact_deficit(image, lat, model.translate(0.)[:, :2], ids, model.box[:2])
        img = observed(env, ids)
        assert read(img) < .5
        assert read(3.*img+45.) == pytest.approx(read(img))
        assert read(np.zeros_like(img)) is None
        assert read(observed(env, ids, vacancy=180)) > .5
        with pytest.raises(ValueError):
            intact_deficit(img, lat, model.translate(0.)[:, :2], (181, 181), model.box[:2])


def test_suspect_frame_requires_another_paid_observation(monkeypatch):
    from atomfab_gym import perception
    from atomfab_gym.agents.stem import image_controller
    with pair_scan() as env:
        obs, _ = env.reset(seed=789)
        policy = image_controller(replace(env.design, initial=None), register="sites",
                                       reference_si=(179, 181), review="intact", fwhm_A=1.42)
        obs, *_ = env.step(policy(obs))
        obs.update(image=observed(env, (179, 181)))
        monkeypatch.setattr(perception, "intact_deficit", lambda *args, **kw: .65)
        assert policy(obs)["operation"] == env.SCAN
        assert policy(obs)["operation"] == env.SCAN
        newer, *_, info = env.step(env.command(env.SCAN))
        assert info["total_electrons"] == 2*env.scan_cost
        assert policy(dict(newer, image=obs["image"]))["operation"] == env.ABORT


@pytest.mark.parametrize("settings", [dict(register="lattice", reference_si=(40,)),
                                      dict(register="sites", reference_si=(40, 40)),
                                      dict(register="sites", reference_si=(40.,)),
                                      dict(register="sites", reference_si=(-1,)),
                                      dict(register="sites", review="intact", fwhm_A=0.),
                                      dict(register="lattice", review="intact")])
def test_review_inputs(settings):
    from atomfab_gym.agents.stem import image_controller
    with pytest.raises(ValueError):
        image_controller(DESIGN, **settings)
