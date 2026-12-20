"""Motion relative to a lattice, time across commands, and blind prediction."""
from dataclasses import replace

import numpy as np
import pytest

from atomfab_gym import PulseMonitor, STEMEnv, STEMScenario, StructureDesign
from atomfab_gym.agents.stem import image_controller
from atomfab_gym.physics.microscope import ADFCamera
from atomfab_gym.physics.registration import align_rasters, raster_motion
from atomfab_gym.simulation.stem import PulseTrace, STEMResponse


DESIGN = StructureDesign("one", 12, 7, (180,), initial=(181,))
CAMERA = ADFCamera(pixels=(512, 512), pixel_dwell_s=16.e-6, current_pA=85., fwhm_A=1.1)
SCENE = STEMScenario(surround=True, field_scale=1.15, rotation_deg=20., drift_A_s=(.12, -.08),
                     scan_blur_A=.9, scan_fraction=.5)
LAT = STEMEnv(DESIGN, manual=True).lattice


@pytest.mark.parametrize("bad", [None, (1, 0, 0), [(1, 2)], [(0, 0, 0)], [(1, np.inf, 0)],
                                 [(1, 1, 0), (1, 2, 0)], [(2, 1, 0), (1, 2, 0)]])
def test_invalid_change(bad):
    with pytest.raises(ValueError):
        STEMScenario(drift_changes=bad)


def test_translation_clock_across_turns_and_static_guard():
    changes = [[1., 1., 2.], [2., -1., 0.], [3., 0., 0.]]
    sc = STEMScenario(drift_changes=changes)
    model = STEMResponse(LAT, sc, 60., 35.)
    changes[0][1] = 9.
    assert sc.drift_changes[0] == (1., 1., 2.)
    for t, xy in [(1, [0, 0]), (1.5, [.5, 1]), (2., [1, 2]), (2.9, [.1, 2]), (20., [0, 2])]:
        np.testing.assert_allclose(model.translate(t)[180, :2]-LAT.positions[180, :2], xy, atol=1e-12)
    with pytest.raises(ValueError, match="static"):
        model.isolated_endpoint(181, [12., 12.], 2.)


def test_curved_path_count_integral_and_settling_gap():
    # One complete integration straddles two velocity changes. Independently
    # integrate the moving columns against the parked probe at a finer step.
    sc = STEMScenario(drift_changes=((.5, 2., 0.), (.54, 0., -2.), (.602, 0., 0.)))
    model = STEMResponse(LAT, sc, 60., .01)
    focus = LAT.positions[181, :2]+[.51, .2]
    sections = np.array([1e-5, 5e-5])
    trace = PulseTrace(PulseMonitor(relative_rise=None), .15, 0., sections, np.random.default_rng(2))
    _, events, _, reason = model.expose((181,), .48, .15, np.random.default_rng(7),
                                        focus=focus, trace=trace)
    assert not events and reason is None
    weights = np.full(len(LAT.ids), sections[0])
    weights[181] = sections[1]
    integral = 0.
    for t in (np.arange(750)+.5)*.0002+.48:
        xy = LAT.positions.copy()
        xy[:, 0] += 2.*np.clip(t-.50, 0., .04)
        xy[:, 1] -= 2.*np.clip(t-.54, 0., .062)
        integral += .0002*(weights @ model.pulse_flux(xy, focus))
    assert trace.means[0] == pytest.approx(integral, rel=1.e-6)


def test_piecewise_first_event_and_fluence_are_consistent():
    sc = replace(SCENE, drift_changes=((.4, 0., 0.), (2., -.11, .06), (4., 0., 0.)))
    model = STEMResponse(LAT, sc, 60., 35., scan_order="raster", raster_bin=8)
    dose = np.zeros(len(LAT.ids))
    quiet = model.sample_raster((181,), CAMERA, None, start=.25, passes=4, first="none", fluence=dose)
    integral = dose[LAT.neighbors[181]].sum()*model.sections.sum()
    assert quiet["weight"] == pytest.approx(np.exp(-integral), rel=1e-11)
    frac = model.sections[1]/model.sections.sum()
    p = -np.expm1(-integral*frac)
    u = np.random.default_rng(5).random()
    loss = model.sample_raster((181,), CAMERA, np.random.default_rng(5),
                               start=.25, passes=4, first="knock-on")
    assert loss["weight"] == pytest.approx(p*(1-u*p)**((1-frac)/frac), rel=1e-10)
    assert loss["expected"] is None and loss["reason"] == "knock-on"


def test_interpolation_and_phase_estimate_with_static_shear():
    field = np.array([30., 29.])
    y, x = (np.indices((96, 96))+.5)/96
    angle = np.pi/2+np.arange(3)*2*np.pi/3
    v = np.array([np.cos(angle), np.sin(angle)]).T/2.13
    v[:, 1] += .02*v[:, 0]
    d = np.array([.52, -.39])
    def render(t):
        xy = np.stack([x, y], axis=2)*field - t*d
        return 5.+np.cos(2*np.pi*(xy @ v.T)).sum(axis=-1)
    fixed = render(0.)
    frames = np.stack([render(((k+y)/4-.5)[..., None]) for k in range(4)])
    assert np.linalg.norm(raster_motion(np.stack([fixed]*4), field)) < 1.e-10
    estimate = raster_motion(frames, field)
    np.testing.assert_allclose(estimate, d, atol=.01)
    corrected = align_rasters(frames, field, estimate)
    assert np.std((corrected-fixed)[:, 5:-5, 5:-5]) < .03
    assert raster_motion(frames[[0, 3, 1, 2]], field) is None
    np.testing.assert_allclose(raster_motion(3*frames+25, field), estimate, atol=1e-10)


def test_no_information_and_invalid_tracking():
    blank = np.ones((4, 64, 64))
    assert raster_motion(blank, [30., 30.]) is None
    with pytest.raises(ValueError, match="three"):
        raster_motion(blank[:2], [30., 30.])
    with pytest.raises(ValueError):
        align_rasters(blank, [30., 30.], [0., 130.])
    with pytest.raises(ValueError):
        image_controller(DESIGN, scan_duration_s=1.)
    with pytest.raises(ValueError):
        image_controller(DESIGN, register="sites", scan_duration_s=1., lead_fraction=2.)
    controller = image_controller(DESIGN, register="sites", scan_duration_s=1.)
    obs = dict(image=blank[0], scan_frames=blank, image_age_s=0., image_valid=1,
               operation_mask=np.ones(4), budget=[5, 1.e10])
    assert controller(obs)["operation"] == STEMEnv.ABORT


def test_blind_tracking_consumes_stale_age_and_does_not_change_obs():
    model = STEMResponse(LAT, SCENE, 60., 35., scan_order="raster", raster_bin=8)
    duration = CAMERA.duration_s
    ctrl = image_controller(replace(DESIGN, initial=None), register="sites",
                            scan_duration_s=duration, dwell_s=6., lead_fraction=.5)
    obs = dict(image_valid=0, image_age_s=0., operation_mask=np.ones(4),
               max_pulse_s=10., budget=[16, 1.e10])
    for _ in range(2):
        obs.update(image_valid=0, image_age_s=0.)
        assert ctrl(obs)["operation"] == STEMEnv.SCAN
        for i in range(3):
            start = i*(duration+9.)
            frames = model.sample_raster((181,), CAMERA, None, start=start,
                                         passes=4, first="none")["expected"]
            before = frames.copy()
            obs.update(image=frames.sum(0), scan_frames=frames, image_age_s=0.,
                       image_valid=1, budget=[15-i*2, 1.e10])
            cmd = ctrl(obs)
            assert cmd["operation"] == STEMEnv.PULSE
            np.testing.assert_array_equal(ctrl(obs)["xy_A"], cmd["xy_A"])
            np.testing.assert_array_equal(frames, before)
            # Cross multiple lattice repeats. The estimate uses only the public gap.
            actual = model.translate(start+duration+3.)[180, :2]
            assert np.linalg.norm(cmd["xy_A"]*SCENE.field_scale-actual) < .18
            obs.update(image_age_s=9., budget=[14-i*2, 1.e10])
            assert ctrl(obs)["operation"] == STEMEnv.SCAN


def test_moving_endpoint_matches_a_chronological_product_of_static_kernels():
    # Force a pair of short, differently moving intervals, one midpoint
    # each. Compose *independent static* transition columns in time order.
    lat = STEMEnv(StructureDesign("small", 4, 3, (20,))).lattice
    sc = STEMScenario(pbe_projection=True, drift_A_s=(.02, 0.), drift_changes=((2., 0., .02),))
    model = STEMResponse(lat, sc, 60., 90.)
    focus = lat.positions[21, :2]
    y = model.isolated_endpoint(20, focus, 3., start_s=1.)
    assert sum(y["sites"])+y["edge"]+y["knock_on"] == pytest.approx(1.)
    def fixed(offset):
        scene = STEMScenario(pbe_projection=True, offset_A=offset)
        return STEMResponse(lat, scene, 60., 90.)
    a, b = fixed((.03, 0.)), fixed((.04, .02))
    p = a.isolated_endpoint(20, focus, 1.)
    state = np.zeros(len(lat.ids)+2)
    state[-2:] = p["edge"], p["knock_on"]
    for i in np.flatnonzero(p["sites"]):
        q = b.isolated_endpoint(i, focus, 2.)
        state += p["sites"][i]*np.r_[q["sites"], q["edge"], q["knock_on"]]
    np.testing.assert_allclose(np.r_[y["sites"], y["edge"], y["knock_on"]], state, atol=1.e-12)
    with pytest.raises(ValueError):
        model.isolated_endpoint(20, focus, 3., start_s=-1.)
    unknown = STEMResponse(lat, replace(sc, pointing_std_A=.03), 60., 90.)
    with pytest.raises(ValueError, match="known focus"):
        unknown.isolated_endpoint(20, focus, 3., start_s=0.)


def test_tracking_uses_both_measured_speeds_across_a_gap():
    duration = CAMERA.duration_s
    gap = 10.
    # The specimen stops halfway through the blind gap, exceeding a full
    # angstrom of prediction error if the old velocity is carried forward
    # under a faster motion. Give only observations to the controller.
    sc = replace(SCENE, drift_A_s=(.19, .12), drift_changes=((duration+gap/2, 0., 0.),))
    model = STEMResponse(LAT, sc, 60., 35., scan_order="raster", raster_bin=8)
    control = image_controller(replace(DESIGN, initial=None), register="sites", scan_duration_s=duration)
    obs = dict(image_valid=0, image_age_s=0., operation_mask=np.ones(4), max_pulse_s=10., budget=[16, 1.e10])
    for i, t in enumerate([0., duration+gap]):
        assert control(obs)["operation"] == STEMEnv.SCAN
        frames = model.sample_raster((181,), CAMERA, None, start=t, passes=4, first="none")["expected"]
        obs.update(image=frames.sum(0), scan_frames=frames, image_age_s=0., image_valid=1, budget=[15-2*i, 1.e10])
        cmd = control(obs)
        assert cmd["operation"] == STEMEnv.PULSE
        error = np.linalg.norm(cmd["xy_A"]*sc.field_scale - model.translate(t+duration)[180, :2])
        assert error < .18
        obs.update(image_age_s=gap, budget=[14-2*i, 1.e10])


@pytest.mark.parametrize("count", [1, 2, 3])
def test_full_repeat_alias_after_competing_exchanges(count):
    """Even ideal detection cannot always recover absolute addresses post-gap."""
    # Each Si can exchange to the left or the right. The two final patterns
    # differ by one graphene repeat, hidden by the opposite specimen slip.
    before = (124, 152, 180)[:count]
    left = tuple(i-29 for i in before)
    right = tuple(i-1 for i in before)
    assert left != right
    for after in (left, right):
        assert all(j in LAT.neighbors[i] for i, j in zip(before, after))
    shift = np.sqrt(3)*LAT.bond
    a = STEMScenario(surround=True, interaction="nominal")
    b = replace(a, drift_changes=((.5, -shift, 0.), (1.5, 0., 0.)))
    images = []
    for case, sites in ((a, left), (b, right)):
        model = STEMResponse(LAT, case, 60., 35., scan_order="raster", raster_bin=8)
        draw = model.sample_raster(sites, CAMERA, None, start=2., passes=4, first="none")
        images.append(draw["expected"])
    np.testing.assert_allclose(*images, rtol=1e-10, atol=1e-8)
