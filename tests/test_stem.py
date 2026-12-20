"""Finite-field imaging, full dwells, competing outcomes and observation boundaries."""
import gymnasium as gym
from gymnasium.utils.env_checker import check_env
import numpy as np
import pytest

from atomfab_gym import STEMEnv, STEMScenario, StructureDesign
from atomfab_gym.agents.stem import image_controller
from atomfab_gym.perception import locate_peaks
from atomfab_gym.physics.beam_model import incident_electrons
from atomfab_gym.physics.literature_rates import event_sections, site_hazards
from atomfab_gym.physics.microscope import ADFCamera
from atomfab_gym.simulation import stem
from atomfab_gym.simulation.stem import STEMResponse


ONE = StructureDesign("one", 6, 4, (39,), initial=(40,))
TWO = StructureDesign("two", 6, 4, (39, 56), initial=(40, 56))
SCAN = STEMEnv.command(STEMEnv.SCAN)
ABORT = STEMEnv.command(STEMEnv.ABORT)
FINISH = STEMEnv.command(STEMEnv.FINISH)


def test_gym_api_and_imaging_only_render():
    with gym.make("atomfab_gym/STEM-v0", design=ONE, render_mode="rgb_array") as env:
        check_env(env.unwrapped)
        obs, _ = env.reset(seed=308)
        assert not obs["image_valid"] and not env.render().any()
        obs, _, _, _, _ = env.step(SCAN)
        assert env.render().shape == (*obs["image"].shape, 3)
        np.testing.assert_array_equal(env.render()[:, :, 0] > 0, obs["image"] > 0)


def test_no_oracle_and_independent_random_streams():
    cases = STEMScenario(offset_A=(.5, 0)), STEMScenario(thresholds="dft")
    env = STEMEnv(ONE, scenarios=cases)
    initial, info = env.reset(seed=10)
    assert set(initial) == {"image", "budget", "image_valid", "image_age_s", "max_pulse_s",
                            "operation_mask", "target_si", "protected"}
    assert set(info) == {"model", "calibrated", "status", "delivered_s", "incident_electrons",
                         "elapsed_s", "beam_on_s", "total_electrons", "imaging_electrons"}
    starts, scenarios = set(), set()
    for seed in range(12):
        obs, receipt = env.reset(seed=seed)
        np.testing.assert_equal(obs, initial)
        assert receipt == info
        with pytest.raises(RuntimeError):
            env.audit()
        env.step(ABORT)
        row = env.audit()
        starts.add(row["initial"])
        scenarios.add(row["scenario"]["thresholds"])
        assert row["reason"] == "aborted" and row["damage"] is False
        with pytest.raises(gym.error.ResetNeeded):
            env.step(SCAN)
    assert len(starts) > 1 and len(scenarios) == 2


def test_hidden_state_is_not_mutated_by_image_controller():
    case = STEMScenario(interaction="nominal", pointing_std_A=.1, drift_A_s=(.02, 0.))
    env = STEMEnv(TWO, scenarios=(case,), manual=True)
    policy = image_controller(TWO)
    runs = []
    for _ in range(2):
        obs, _ = env.reset(seed=167)
        while True:
            action = policy(obs)
            assert env.action_space.contains(action)
            obs["image"][:] = 0
            obs, reward, terminated, truncated, info = env.step(action)
            assert env.observation_space.contains(obs)
            assert info["total_electrons"] <= env.electron_budget
            if terminated or truncated:
                break
        result = env.audit()
        assert float(result["success"]) == reward
        result["records"].clear()
        runs.append(env.audit())
    assert runs[0] == runs[1] and len(runs[0]["records"]) > 1


def test_budget_reserves_worst_case_overrun_without_leaking_scenario():
    cases = STEMScenario(), STEMScenario(blank_delay_s=.25)
    camera = ADFCamera()
    budget = camera.duration_s*camera.electron_rate + incident_electrons(20., .75)
    env = STEMEnv(ONE, manual=True, scenarios=cases, camera=camera, current_pA=20.,
                  electron_budget=budget)
    obs, _ = env.reset(seed=33)
    assert obs["max_pulse_s"] == 0 and not obs["operation_mask"][env.PULSE]
    pulse = env.command(env.PULSE, (6., 7.), .51)
    _, _, _, _, denied = env.step(pulse)
    assert denied["status"] == "scan required" and denied["total_electrons"] == 0
    obs, _, _, _, scan = env.step(SCAN)
    assert scan["imaging_electrons"] == env.scan_cost
    assert obs["max_pulse_s"] == pytest.approx(.5)
    _, _, _, _, denied = env.step(pulse)
    assert denied["status"] == "over budget" and denied["total_electrons"] == env.scan_cost
    obs, _, _, _, receipt = env.step(env.command(env.PULSE, (0., 0.), float(obs["max_pulse_s"])))
    assert receipt["status"] == "delivered" and receipt["total_electrons"] <= budget
    assert obs["image_age_s"] == pytest.approx(receipt["delivered_s"])
    env.step(ABORT)
    assert receipt["delivered_s"] == pytest.approx(.5 + env.audit()["scenario"]["blank_delay_s"])


@pytest.mark.parametrize("action", [
    STEMEnv.command(STEMEnv.PULSE), STEMEnv.command(STEMEnv.PULSE, (0, 0), 5.01),
    STEMEnv.command(STEMEnv.PULSE, (-.1, 0), 1.), STEMEnv.command(True),
    STEMEnv.command(STEMEnv.SCAN, (np.nan, 0)), {"operation": 1},
])
def test_bad_commands_do_not_expose_specimen(action):
    env = STEMEnv(ONE, max_steps=1)
    env.reset(seed=0)
    with pytest.raises(ValueError):
        env.step(action)
    obs, _, term, trunc, _ = env.step(SCAN)
    assert trunc and not term and not obs["operation_mask"].any()
    assert len(env.audit()["records"]) == 1


@pytest.mark.parametrize("kwargs", [
    dict(design=TWO), dict(design=ONE, beam_keV=80.), dict(design=ONE, electron_budget=1),
    dict(design=StructureDesign("edge", 6, 4, (0,))),
    dict(design=StructureDesign("sensitive", 6, 4, (39,), sensitive=(38,))),
    dict(design=StructureDesign("many", 6, 4, (38, 39, 40, 41))),
])
def test_unsupported_domains_raise(kwargs):
    with pytest.raises(ValueError):
        STEMEnv(**kwargs)


def test_isolated_rates_match_existing_literature_channels():
    lat = STEMEnv(ONE).lattice
    model = STEMResponse(lat, STEMScenario(), 60., 35.)
    focus = lat.positions[39]
    reference = site_hazards(model.probe, lat.positions, focus, lat.box, lat.pbc, 60.)
    flux = stem.normal_flux(model.probe, lat.positions, focus, lat.box, lat.pbc)
    marks, rates = model.rates((40,), flux)
    assert len(marks) == 6 and set(m.site for m in marks) == set(lat.neighbors[40])
    for m, rate in zip(marks, rates):
        assert rate == pytest.approx(reference[m.site, int(m.kind == "knock-on")], rel=1e-12)


@pytest.mark.parametrize("branch", ["exchange", "return", "reconstruction", "damage", "unresolved"])
def test_shared_carbon_counted_once_regardless_of_outcome(branch):
    lat = STEMEnv(ONE).lattice
    case = STEMScenario(interaction="nominal", shared=branch)
    model = STEMResponse(lat, case, 60., 35.)
    marks, values = model.rates((56, 40), np.ones(len(lat.ids)))
    at_c = [(m, v) for m, v in zip(marks, values) if m.site == 39]
    assert sum(m.kind == "knock-on" for m, _ in at_c) == 1
    expected = event_sections(60.)
    if branch == "return":
        assert len(at_c) == 1 and at_c[0][1] == expected[1]
    else:
        assert sum(v for _, v in at_c) == pytest.approx(expected.sum(), rel=1e-12, abs=0.)
        if branch == "exchange":
            assert {m.origin for m, _ in at_c} == {40, 56, None}
            assert at_c[1][1] == at_c[2][1]
        else:
            assert [m.kind for m, _ in at_c] == ["knock-on", branch]


def scripted_hits(monkeypatch, hits):
    # Jump clocks and choice of channel are the only test doubles.
    script = iter(hits)
    def race(rates, remaining, rng):
        fraction, index = next(script)
        if index is not None:
            assert rates[index] > 0
        return fraction*remaining, index
    monkeypatch.setattr(stem, "next_hit", race)


def test_reversal_hidden_until_audit_and_protection_retains_history(monkeypatch):
    design = StructureDesign("protected", 6, 4, (41,), initial=(40,), protected=(39,))
    env = STEMEnv(design, manual=True)
    env.reset(seed=2)
    # Sorted C channels at 40 are 23, 39, 41. At 39 they are 38, 40, 56.
    scripted_hits(monkeypatch, [(1., None), (.25, 3), (.5, 3), (.5, 5), (1., None), (1., None)])
    before, *_ = env.step(SCAN)
    stale, score, term, trunc, info = env.step(env.command(env.PULSE, (6., 8.), 4.))
    assert not (score or term or trunc) and info["delivered_s"] == 4.
    np.testing.assert_equal(stale["image"], before["image"])
    assert stale["image_age_s"] == 4. and "events" not in info
    env.step(SCAN)
    assert env.step(FINISH)[1] == 0.
    audit = env.audit()
    assert audit["final"] == (41,) and audit["protected_violation"]
    assert [m["site"] for m in audit["records"][1]["events"]] == [39, 40, 41]


def test_changes_during_interleaved_scan_mix_intensities(monkeypatch):
    env = STEMEnv(ONE)
    model = STEMResponse(env.lattice, STEMScenario(), 60., 35.)
    cam = env.camera
    scripted_hits(monkeypatch, [(1., None), (1., None), (.25, 3), (1., None)])
    def expose(site):
        return model.expose((site,), 0., cam.duration_s, None, camera=cam,
                            detector_areas=np.array([.001, .005]))
    a, b = expose(40)[2], expose(39)[2]
    final, events, image, reason = expose(40)
    assert final == (39,) and len(events) == 1 and reason is None
    assert not np.allclose(a, b)
    np.testing.assert_allclose(image, .25*a + .75*b)


@pytest.mark.parametrize("mark,terminal,damaged", [
    ("unresolved", False, None), ("reconstruction", True, None), ("damage", True, True)])
def test_competing_products_do_not_forge_intact_endpoint(monkeypatch, mark, terminal, damaged):
    case = STEMScenario(interaction="nominal", shared=mark)
    env = STEMEnv(TWO, scenarios=(case,), manual=True)
    env.reset(seed=2)
    scripted_hits(monkeypatch, [(1., None), (.1, 3)])
    env.step(SCAN)
    obs, reward, term, trunc, receipt = env.step(env.command(env.PULSE, (6., 8.), 5.))
    assert term == terminal and term != trunc and reward == 0.
    assert receipt["delivered_s"] == 5. and not obs["image_valid"]
    result = env.audit()
    assert result["final"] is None and result["damage"] is damaged and result["reason"] == mark


def test_no_free_finish_at_first_passage(monkeypatch):
    env = STEMEnv(ONE, manual=True)
    for rescan in (False, True):
        env.reset(seed=3)
        scripted_hits(monkeypatch, [(1., None), (.4, 3), (1., None), (1., None)])
        env.step(SCAN)
        assert env.step(env.command(env.PULSE, (6., 8.), 3.))[1:4] == (0., False, False)
        if rescan:
            env.step(SCAN)
        assert env.step(FINISH)[1] == float(rescan)


def test_image_xy_scale_and_abstention():
    obs = np.zeros((160, 100))
    obs[74, 69] = 100
    np.testing.assert_allclose(locate_peaks(obs, (20, 16), 1), [[13.9, 7.45]], atol=1e-5)
    assert locate_peaks(obs*0, (20, 16), 2).shape == (0, 2)
    with pytest.raises(ValueError):
        locate_peaks(obs*np.nan, (20, 16), 1)


def test_latency_exposure_and_stale_frame_interlock(monkeypatch):
    case = STEMScenario(settle_s=.35, blank_delay_s=.05)
    env = STEMEnv(ONE, manual=True, scenarios=(case,))
    env.reset(seed=145)
    scripted_hits(monkeypatch, [(1., None), (1., None)])
    env.step(SCAN)
    lat = env.lattice
    pulse = env.command(env.PULSE, lat.positions[39, :2], 2.)
    obs, _, _, _, info = env.step(pulse)
    assert info["elapsed_s"] == pytest.approx(env.camera.duration_s + 2.40)
    assert info["beam_on_s"] == pytest.approx(env.camera.duration_s + 2.05)
    assert obs["image_age_s"] == pytest.approx(2.40)
    assert not obs["operation_mask"][env.PULSE] and obs["max_pulse_s"] == 0
    *_, rejected = env.step(pulse)
    assert rejected["status"] == "scan required"
    assert rejected["total_electrons"] == info["total_electrons"]
    env.step(ABORT)
    a = env.audit()
    assert a["full_fluence"]
    raster = env.camera.raster_flux(lat.positions, lat.box, lat.pbc)*env.camera.duration_s
    expected = info["incident_electrons"] * 4*np.log(2)/(np.pi*case.fwhm_A**2)
    assert a["supported_fluence_e_A2"][39] == pytest.approx(expected + raster[39])


@pytest.mark.parametrize("n", [3, 4])
def test_blind_projected_symmetry_after_rotation(n):
    from atomfab_gym.perception import projected_shell
    y, x = (np.indices((160, 160))+.5)*.05 - 4.
    image = 6*np.exp(-(x**2+y**2)/.1)
    angles = .325 + np.arange(n)*2*np.pi/n
    exact = np.column_stack((np.cos(angles), np.sin(angles)))
    for a, b in 1.6*exact:
        image += np.exp(-((x-a)**2+(y-b)**2)/.2)
    estimated = projected_shell(image, (8., 8.), (4., 4.))
    assert len(estimated) == n
    np.testing.assert_allclose((estimated @ exact.T).max(axis=1), 1., atol=1e-4)
    assert not len(projected_shell(image, (8., 8.), (.5, .5)))
    assert not len(projected_shell(np.zeros_like(image), (8., 8.), (4., 4.)))


def test_raster_inversion_against_explicit_pixel_clock():
    from scipy.special import ndtr

    cam = ADFCamera(pixels=(5, 8), pixel_dwell_s=.011)
    points = np.array([[1.5, 1.2], [4.3, 3.1]])
    box = np.array([6., 4.])
    model = stem._Raster(cam, points, box)
    areas = np.array([1.e-8, 2.e-8])
    sigma = cam.fwhm_A/np.sqrt(8*np.log(2))
    pixels = []
    height, width = box[::-1] / cam.pixels
    for i, j in np.ndindex(cam.pixels):
        lower = [j*width, i*height] - points
        probability = ndtr((lower+[width, height])/sigma) - ndtr(lower/sigma)
        pixels.append(cam.electron_rate*cam.pixel_dwell_s*probability.prod(axis=1)/(width*height))
    pixels = np.array(pixels)
    np.testing.assert_allclose(model.fluence(cam.duration_s), pixels.sum(axis=0), rtol=1.e-12)
    start, end = .35*cam.pixel_dwell_s, cam.duration_s-.2*cam.pixel_dwell_s
    for index in (0, 7, 8, 19, 39):
        # Demand a hit at exactly 65% of this pixel, starting inside the first one.
        partial = pixels[:index].sum(0) + .65*pixels[index] - .35*pixels[0]
        class Clock:
            def exponential(self):
                return partial @ areas

            def choice(self, n, p):
                expected = pixels[index]*areas
                np.testing.assert_allclose(p, expected/expected.sum(), atol=1.e-10)
                return 0
        wait, mark = model.hit(areas, np.arange(2), start, end, Clock())
        assert mark == 0 and start+wait == pytest.approx((index+.65)*cam.pixel_dwell_s)


def test_raster_does_not_rewrite_already_observed_rows(monkeypatch):
    env = STEMEnv(ONE, scan_order="raster")
    model = STEMResponse(env.lattice, STEMScenario(), 60., 35., scan_order="raster")
    cam = env.camera
    def expose(site):
        return model.expose((site,), 0., cam.duration_s, None, camera=cam,
                            detector_areas=np.array([.001, .005]))
    hits = iter([(1., None), (1., None), (.5, 3), (1., None)])
    def hit(self, areas, sites, start, end, rng):
        f, index = next(hits)
        return f*(end-start), index
    monkeypatch.setattr(stem._Raster, "hit", hit)
    pre, post, mixed = expose(40)[2], expose(39)[2], expose(40)[2]
    assert not np.allclose(pre, post)
    np.testing.assert_allclose(mixed[:24], pre[:24])
    np.testing.assert_allclose(mixed[24:], post[24:])


def test_scans_share_full_fluence_and_identical_static_detector():
    outputs = []
    for mode in ("interleaved", "raster"):
        env = STEMEnv(ONE, scan_order=mode, manual=True)
        env.reset(seed=61)
        frame, _, term, trunc, info = env.step(SCAN)
        assert not (term or trunc) and info["beam_on_s"] == env.camera.duration_s
        env.step(ABORT)
        a = env.audit()
        assert not a["records"][0]["events"]
        outputs.append((frame["image"], a["supported_fluence_e_A2"]))
    np.testing.assert_array_equal(outputs[0][0], outputs[1][0])
    np.testing.assert_allclose(outputs[0][1], outputs[1][1])
