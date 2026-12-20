"""Regression checks for microscope coordinates, lattice ambiguity and endpoint diagnostics."""
from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import trapezoid

from atomfab_gym import STEMEnv, STEMScenario, StructureDesign
from atomfab_gym.agents.stem import image_controller
from atomfab_gym.environments.lattice import Lattice
from atomfab_gym.physics.beam_model import incident_electrons
from atomfab_gym.physics.microscope import ADFCamera
from atomfab_gym.physics.registration import graphene_frame, shell_phase, sublattice_change
from atomfab_gym.simulation.stem import OPEN, STEMResponse


DESIGN = StructureDesign("one", 6, 4, (26,), initial=(25,))
REPEAT = np.sqrt(3)*1.42


def detector_image(model, camera, site):
    columns = model._surround(model.translate(0.), camera)
    weights = np.ones(len(columns))
    weights[site] = 4.5
    return camera.project(columns, weights, model.box, np.asarray(OPEN))


@pytest.mark.parametrize("angle,scale", [(0., 1.), (17., 1.15), (-22., 1.18), (71., 1.1)])
def test_lattice_frame_recovers_unknown_pose(angle, scale):
    env = STEMEnv(DESIGN)
    lat = env.lattice
    scenario = STEMScenario(surround=True, field_scale=scale, rotation_deg=angle, offset_A=(.25, -.2))
    model = STEMResponse(lat, scenario, 60., 35.)
    image = detector_image(model, ADFCamera(pixels=(96, 128)), 25)
    field = lat.box[:2]
    frame = graphene_frame(image, field, prior_deg=60 if angle > 30 else 0)
    assert abs(frame.angle_deg-angle) < .5
    assert abs(frame.field_scale-scale) < .01
    assert frame.order > .8 and frame.distortion < .02
    sites = frame.sites(image, field, lat.positions[:, :2])
    truth = model.translate(0.)[:, :2]/scale
    assert np.linalg.norm(sites-truth, axis=1).max() < .1


def test_sublattice_invariance_flip_and_abstention():
    env = STEMEnv(DESIGN)
    lat = env.lattice
    model = STEMResponse(lat, STEMScenario(surround=True, rotation_deg=13., field_scale=1.15),
                         60., 35.)
    pos = model.translate(0.)[:, :2]
    phases = []
    for site in (40, 39, 38):
        center = pos[site]/1.15
        image = detector_image(model, ADFCamera(pixels=(128, 128)), site)
        frame = graphene_frame(image, lat.box[:2])
        phase = frame.sublattice(image, lat.box[:2], center)
        local = shell_phase(pos[lat.neighbors[site]] - pos[site])
        assert sublattice_change(phase, local) is False
        phases.append(phase)
    assert sublattice_change(phases[0], phases[1]) is True
    assert sublattice_change(phases[0], phases[2]) is False
    assert sublattice_change(None, phases[2]) is None
    assert sublattice_change(1., 1j) is None
    assert shell_phase(np.ones((4, 2))) is None
    assert graphene_frame(np.zeros((64, 64)), [15., 15.]) is None
    assert graphene_frame(np.ones((64, 64)), [80., 80.]) is None


def test_a_whole_lattice_repeat_is_unidentifiable_from_a_single_frame():
    env = STEMEnv(DESIGN)
    lat = env.lattice
    camera = ADFCamera(pixels=(96, 96))
    aligned = STEMResponse(lat, STEMScenario(surround=True), 60., 35.)
    shifted = STEMResponse(lat, STEMScenario(surround=True, offset_A=(REPEAT, 0.)), 60., 35.)
    image = detector_image(shifted, camera, 25)
    np.testing.assert_allclose(image, detector_image(aligned, camera, 41), atol=1.e-10)
    frame = graphene_frame(image, lat.box[:2])
    a = frame.sites(image, lat.box[:2], lat.positions[:, :2])
    b = frame.sites(image, lat.box[:2], lat.positions[:, :2], offset_hint_A=(REPEAT, 0.))
    np.testing.assert_allclose(a[41], b[25], atol=.03)
    assert np.linalg.norm(a[25]-b[25]) > 2.


def test_anchor_tracks_the_drawing_and_resets_between_fields():
    drawing = replace(DESIGN, initial=None)
    lat = STEMEnv(drawing).lattice
    policy = image_controller(drawing, register="lattice", anchor_A=lat.positions[25, :2])
    for shift in (REPEAT, -REPEAT, 0.):
        sc = STEMScenario(field_scale=1.15, rotation_deg=17., surround=True, offset_A=(shift, 0.))
        env = STEMEnv(DESIGN, manual=True, scenarios=(sc,))
        obs, _ = env.reset(seed=741)
        assert policy(obs)["operation"] == env.SCAN
        obs, *_ = env.step(env.command(env.SCAN))
        action = policy(obs)
        assert action["operation"] == env.PULSE
        target = env._response.translate(0.)[26, :2]
        assert np.linalg.norm(1.15*action["xy_A"]-target) < .2
        _, _, t, u, _ = env.step(action)
        if not (t or u):
            env.step(env.command(env.ABORT))
        record = env.audit()["records"][1]
        np.testing.assert_allclose(record["actual_xy_A"], 1.15*action["xy_A"])


def test_scale_changes_spatial_density_without_changing_total_scan_electrons():
    camera = ADFCamera()
    doses = []
    for gain in (1., 1.15):
        env = STEMEnv(DESIGN, scenarios=(STEMScenario(field_scale=gain, surround=True),), camera=camera)
        env.reset(seed=741)
        _, _, t, u, info = env.step(env.command(env.SCAN))
        assert not (t or u)
        assert info["total_electrons"] == camera.duration_s*camera.electron_rate
        env.step(env.command(env.ABORT))
        doses.append(env.audit()["supported_fluence_e_A2"][39])
    assert doses[0]/doses[1] == pytest.approx(1.15**2)


def test_anchored_profile_conserves_flux_and_center_density():
    lat = STEMEnv(DESIGN).lattice
    base = STEMResponse(lat, STEMScenario(), 60., 35.)
    tail = STEMResponse(lat, STEMScenario(core_halo_A=(1.1, 9.)), 60., 35.)
    radii = np.linspace(0., 40., 12001)
    positions = np.column_stack([radii, np.zeros_like(radii), np.full_like(radii, lat.box[2]/2)])
    a, b = [model.pulse_flux(positions, (0., 0.)) for model in (base, tail)]
    assert a[0] == pytest.approx(b[0], rel=1.e-13)
    for flux in (a, b):
        assert trapezoid(2*np.pi*radii*flux, radii) == pytest.approx(incident_electrons(35., 1.),
                                                                  rel=1.e-6)
    assert b[300] < a[300] and b[3000] > a[3000]


def test_exact_endpoint_mass_balance_and_known_solution():
    lat = STEMEnv(DESIGN).lattice
    model = STEMResponse(lat, STEMScenario(), 60., 35.)
    xy = lat.positions[39, :2]
    for dwell in (0., 1., 5., 20.):
        result = model.isolated_endpoint(40, xy, dwell)
        p = result["sites"]
        assert p.min() >= 0 and result["knock_on"] >= 0 and result["edge"] >= 0
        assert p.sum()+result["knock_on"]+result["edge"] == pytest.approx(1., abs=1.e-12)
        if dwell == 0:
            assert p[40] == 1.
        if dwell == 5.:
            # Independent dense matrix exponential from examples/stem_benchmark.py
            assert p[39] == pytest.approx(.23572, abs=.00001)
            assert result["knock_on"] == pytest.approx(.01271, abs=.00001)
    with pytest.raises(ValueError):
        model.isolated_endpoint(0, xy, 1.)
    moving = STEMResponse(lat, STEMScenario(drift_A_s=(0., .02)), 60., 35.)
    with pytest.raises(ValueError):
        moving.isolated_endpoint(40, xy, 1.)


@pytest.mark.parametrize("invalid", [
    {"field_scale": 0}, {"field_scale": np.nan}, {"rotation_deg": np.inf},
    {"surround": 1}, {"core_halo_A": (1., 2.)}, {"core_halo_A": (3., 4.)},
])
def test_invalid_pose_and_profile_settings(invalid):
    with pytest.raises(ValueError):
        STEMScenario(**invalid)


def test_shell_coefficients_follow_only_the_isolated_preparation():
    from importlib.resources import files
    from atomfab_gym.simulation.stem import FIRST_SHELL_A, SECOND_SHELL_A, projected_offsets

    lat = Lattice(4, 3, bond=1.42)
    with np.load(files("atomfab_gym.data").joinpath("stem_preparations.npz")) as data:
        def displacement(name):
            observed = data[name+"_xy"]-lat.positions[:, :2]
            observed -= np.rint(observed/lat.box[:2])*lat.box[:2]
            return observed-np.median(observed, axis=0)

        v = lat.delta(lat.positions-lat.positions[31])[:, :2]
        r = np.linalg.norm(v, axis=1)
        for shell, coefficient in [(1.42, FIRST_SHELL_A), (np.sqrt(3)*1.42, SECOND_SHELL_A)]:
            select = np.isclose(r, shell)
            radius = np.mean((v[select]*displacement("iso")[select]).sum(1)/shell)
            assert radius == pytest.approx(coefficient, abs=5.e-9)
        for name in ("ring", "shared", "tri"):
            si = data[name+"_sites"]
            near = lat.adj[si].any(0)
            near[si] = False
            obs = displacement(name)[near]
            corrected = obs-projected_offsets(lat, si)[near]
            assert np.linalg.norm(corrected, axis=1).mean() < np.linalg.norm(obs, axis=1).mean()
            # This test cannot establish a reaction probability or certify an individual site.


def test_projected_carbon_repositions_after_each_mark(monkeypatch):
    from atomfab_gym.simulation import stem
    lat = STEMEnv(DESIGN).lattice
    sc = STEMScenario(pbe_projection=True, rotation_deg=15., core_halo_A=(1.1, 8.))
    model = STEMResponse(lat, sc, 60., 35.)
    xy = model.translate(0.)[39, :2]
    captured = []
    def race(rates, remaining, rng):
        captured.append(rates.copy())
        return (remaining/2, 3) if len(captured) == 1 else (remaining, None)
    monkeypatch.setattr(stem, "next_hit", race)
    dose = np.zeros(len(lat.ids))
    final, _, _, reason = model.expose((40,), 0., 2., None, focus=xy, fluence=dose)
    assert final == (39,) and reason is None
    total = np.zeros_like(dose)
    for occurrence, site in enumerate((40, 39)):
        positions = model.translate(0., (site,))
        flux = model.pulse_flux(positions, xy)
        total += flux
        np.testing.assert_allclose(captured[occurrence], model.rates((site,), flux)[1])
        # A tiny dwell checks the derivative of the independent propagator.
        h = 1.e-8
        end = model.isolated_endpoint(site, xy, h)
        assert end["knock_on"]/h == pytest.approx(sum(captured[occurrence][::2]), rel=1.e-6)
        assert end["sites"][lat.neighbors[site][1]]/h == pytest.approx(
            captured[occurrence][3], rel=1.e-6)
    np.testing.assert_allclose(dose, total)
