"""Native scan accounting under detector binning and contrast uncertainty."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.special import ndtr

from atomfab_gym import STEMEnv, STEMScenario, StructureDesign
from atomfab_gym.physics.microscope import ADFCamera
from atomfab_gym.simulation.stem import STEMResponse, _Raster


DESIGN = StructureDesign("scan", 6, 4, (39,), initial=(40,))


@pytest.mark.parametrize("size", [1, 2, 4])
def test_integrated_counts_against_native_pixel_sum(size):
    cam = ADFCamera(pixels=(8, 12), pixel_dwell_s=.002)
    box = np.array([7., 5.])
    xy = np.array([[-.1, 3.], [6.4, 4.], [2., 1.], [4., 2.8]])
    weights = np.array([.01, .02, .012, .045])
    model = _Raster(cam, xy, box)
    step = box / cam.pixels[::-1]
    sigma = cam.fwhm_A/np.sqrt(8*np.log(2))
    native = np.zeros(cam.pixels)
    for i, j in np.ndindex(cam.pixels):
        low = step*[j, i] - xy
        mass = np.prod(ndtr((low+step)/sigma) - ndtr(low/sigma), axis=1)
        native[i, j] = (mass @ weights)*cam.electron_rate*cam.pixel_dwell_s/step.prod()
    for a, b in [(0, 96), (2.5, 2.6), (7.3, 9.9), (11.4, 12.1), (18., 84.), (6.8, 87.2)]:
        image = np.zeros(tuple(n//size for n in cam.pixels))
        start, end = a*cam.pixel_dwell_s, b*cam.pixel_dwell_s
        model.accumulate(image, xy, weights, start, end)
        p = np.arange(native.size).reshape(cam.pixels)
        fraction = np.maximum(0., np.minimum(b, p+1)-np.maximum(a, p))
        reference = (native*fraction).reshape(8//size, size, 12//size, size).sum((1, 3))
        np.testing.assert_allclose(image, reference, atol=1e-8)
        assert image.sum() == pytest.approx(weights @ (model.fluence(end)-model.fluence(start)))
        assert np.min(image) >= 0.


def test_exchange_during_pixel_and_frozen_loss(monkeypatch):
    env = STEMEnv(DESIGN)
    cam = ADFCamera(pixels=(32, 48))
    sc = STEMScenario(surround=True, pbe_projection=True, loss_image="contracted",
                      scan_blur_A=.85, scan_fraction=.25)

    def read(size):
        model = STEMResponse(env.lattice, sc, 60., 35., scan_order="raster", raster_bin=size)
        # Replay a controlled sequence for detector integration only.
        hits = iter([(711.3*cam.pixel_dwell_s, 3), (47.6*cam.pixel_dwell_s, 2)])
        monkeypatch.setattr(_Raster, "hit", lambda *args: next(hits))
        return model.expose((40,), 0., cam.duration_s, None, camera=cam,
                            detector_areas=np.array([.001, .005]))

    sites, events, native, reason = read(1)
    assert reason is None and [e.kind for _, e in events] == ["exchange", "knock-on"]
    for k in [2, 4, 8, 16]:
        final, history, image, stop = read(k)
        assert (final, history, stop) == (sites, events, reason)
        np.testing.assert_allclose(image, native.reshape(32//k, k, 48//k, k).sum((1, 3)),
                                   atol=1e-10)


def test_readout_keeps_scan_dynamics_and_charge():
    cam = ADFCamera(pixels=(32, 48), current_pA=85., pixel_dwell_s=.003)
    base = STEMScenario(surround=True, drift_A_s=(.04, -.015), pbe_projection=True)
    stress = replace(base, scan_blur_A=.9, scan_fraction=.1)
    events = 0
    for seed in range(12):
        runs = []
        for size, sc in [(None, base), (1, base), (4, base), (4, stress)]:
            env = STEMEnv(DESIGN, manual=True, camera=cam, scenarios=(sc,), scan_order="raster",
                          raster_bin=size, render_mode="rgb_array", max_steps=3)
            obs, _ = env.reset(seed=seed)
            assert env.observation_space.contains(obs)
            shape = tuple(n//(size or 1) for n in cam.pixels)
            for op in [env.SCAN, env.command(env.PULSE, (6., 7.), .15), env.SCAN]:
                cmd = op if isinstance(op, dict) else env.command(op)
                obs, _, term, trunc, info = env.step(cmd)
                assert env.observation_space.contains(obs)
                assert env.render().shape == (*shape, 3)
                if term or trunc:
                    break
            audit = env.audit()
            assert audit.pop("raster_bin", None) == size
            audit.pop("scenario")
            assert info["imaging_electrons"] >= cam.duration_s * cam.electron_rate
            runs.append(audit)
        assert all(a == runs[0] for a in runs[1:])
        events += sum(len(r["events"]) for r in runs[0]["records"] if r["operation"] == env.SCAN)
    assert events > 0


def test_readout_changes_only_signal():
    env = STEMEnv(DESIGN)
    cam = ADFCamera(pixels=(24, 32))

    def signal(sc, cam):
        model = STEMResponse(env.lattice, sc, 60., 35., scan_order="raster", raster_bin=2)
        return model.expose((40,), 0., cam.duration_s, np.random.default_rng(0), camera=cam,
                            detector_areas=env._detector)[2]
    broad = replace(cam, fwhm_A=np.hypot(cam.fwhm_A, .9))
    actual = signal(STEMScenario(scan_fraction=.1, scan_blur_A=.9), cam)
    np.testing.assert_allclose(actual, .1*signal(STEMScenario(), broad))
    assert not np.allclose(actual, .1*signal(STEMScenario(), cam))


def test_invalid_readout():
    for k in [True, -1, 0, 5, 4.]:
        with pytest.raises(ValueError, match="raster_bin"):
            STEMEnv(DESIGN, scan_order="raster", raster_bin=k)
    with pytest.raises(ValueError, match="raster_bin"):
        STEMEnv(DESIGN, raster_bin=2)
    for kw in [dict(scan_blur_A=-1), dict(scan_fraction=0.), dict(scan_fraction=1.01)]:
        with pytest.raises(ValueError, match="scan fraction"):
            STEMScenario(**kw)


def test_apparent_travel_of_a_uniformly_moving_lattice():
    from atomfab_gym.physics.registration import GrapheneFrame
    from examples.stem_raster import apparent_travel

    angle = .42 + np.arange(3)*2*np.pi/3
    scale = 1.17
    height = 30.
    for dx, dy in [(.56, -.7), (-.1, .9), (0., 0.)]:
        x, y = scale*np.array([np.cos(angle), np.sin(angle)])/2.13
        projected = y - (x*dx + y*dy)/(height*scale)
        frame = GrapheneFrame(scale, 0., 1., 0., tuple(zip(x, projected)))
        travel, inferred = apparent_travel(frame, height)
        np.testing.assert_allclose(travel, [dx, dy], atol=1e-12)
        assert inferred == pytest.approx(scale)
