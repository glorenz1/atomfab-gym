"""Preservation is a path constraint, including temporary departures."""
from dataclasses import replace

from gymnasium.utils.env_checker import check_env
import numpy as np
import pytest

from atomfab_gym import STEMEnv, STEMScenario, StructureDesign
from atomfab_gym.agents.stem import image_controller
from atomfab_gym.simulation import stem


PAIR = StructureDesign("assemble", 6, 4, (39, 56), initial=(40, 56))
CASE = STEMScenario(interaction="nominal")
SCAN = STEMEnv.command(STEMEnv.SCAN)


def make(fixed=(56,), **kwargs):
    return STEMEnv(PAIR, scenarios=(CASE,), preserve_si=fixed, **kwargs)


def test_public_preservation_task_and_random_starts():
    env = make(displacement=2)
    check_env(env)
    starts = set()
    editable = tuple(i for i, row in enumerate(env.lattice.neighbors) if i != 56 and len(row) == 3)
    costs = env.lattice.target_distances(editable, (39,))[:, 0]
    for seed in range(12):
        obs, _ = env.reset(seed=seed)
        assert env.observation_space.contains(obs)
        assert np.flatnonzero(obs["preserve_si"]).tolist() == [56]
        assert not obs["protected"][56]
        assert "spectator_departed" not in obs
        env.step(env.command(env.ABORT))
        start = env.audit()["initial"]
        assert 56 in start and costs[next(iter(set(start) - {56}))] == 2
        starts.add(start)
    assert len(starts) > 1
    assert "preserve_si" not in make(()).observation_space.spaces


@pytest.mark.parametrize("fixed", [(56, 56), (55,), (39, 56), (39,), (True,), (56.,)])
def test_invalid_manual_spectators(fixed):
    with pytest.raises(ValueError):
        make(fixed, manual=True)


def test_departure_and_return_is_invisible_but_disqualifies(monkeypatch):
    def run(fixed):
        env = make(fixed, manual=True)
        env.reset(seed=2)
        # Script a temporary departure of the spectator followed by a
        # successful hop of the mobile Si, all within one issued pulse.
        positions = {40, 56}
        hits = [None]
        for i, j in [(56, 55), (55, 56), (40, 39)]:
            marks, _ = env._response.rates(tuple(sorted(positions)), np.ones(len(env.lattice.ids)))
            hits.append(marks.index(stem.Mark(j, "exchange", i)))
            positions = positions - {i} | {j}
        hits = iter(hits)

        def hit(rates, remaining, rng):
            k = next(hits, None)
            return (remaining, None) if k is None else (.05, k)

        monkeypatch.setattr(stem, "next_hit", hit)
        env.step(SCAN)
        _, r, done, trunc, receipt = env.step(env.command(env.PULSE, (7., 8.), 1.))
        assert not (r or done or trunc)
        assert "spectator_departed" not in receipt
        obs, *_ = env.step(SCAN)
        with pytest.raises(RuntimeError):
            env.audit()
        _, reward, done, trunc, _ = env.step(env.command(env.FINISH))
        assert done and not trunc
        a = env.audit()
        env.reset(seed=2)
        env.step(env.command(env.ABORT))
        assert not env.audit().get("spectator_departed")
        return obs, reward, a

    clean, reward, checked = run((56,))
    ordinary, old_reward, original = run(())
    clean.pop("preserve_si")
    np.testing.assert_equal(clean, ordinary)
    assert checked["records"][:-1] == original["records"][:-1]
    assert checked["spectator_departed"] and checked["endpoint_success"]
    assert checked["final"] == original["final"] == PAIR.target
    assert reward == 0. and old_reward == 1.


def test_departure_during_scan_is_counted(monkeypatch):
    env = make(manual=True)
    env.reset(seed=25)
    marks, _ = env._response.rates(PAIR.initial, np.ones(len(env.lattice.ids)))
    hits = iter([(.001, marks.index(stem.Mark(55, "exchange", 56)))])
    monkeypatch.setattr(stem, "next_hit", lambda rates, time, rng: next(hits, (time, None)))
    obs, r, done, trunc, _ = env.step(SCAN)
    assert obs["image_valid"] and not (r or done or trunc)
    env.step(env.command(env.ABORT))
    assert env.audit()["spectator_departed"]


@pytest.mark.parametrize("fixed", [(), (56,), (38, 56)])
def test_one_hop_bound_does_not_depend_on_detector_or_pulse_profile(fixed):
    for sc in [CASE, replace(CASE, core_halo_A=(1., 6.), pbe_projection=True, drift_A_s=(.1, -.2))]:
        model = stem.STEMResponse(make().lattice, sc, 60., 35.)
        move, knock = model.sections
        n = len(fixed)+1
        result = model.preservation_limits(39, preserve_si=fixed)[40]
        assert result["success_upper"] == pytest.approx(move/(move+knock)/n)
        assert result["departure_per_success"] == pytest.approx(n-1)
        assert result["knock_on_per_success"] == pytest.approx(n*knock/move)
        assert result["next_site"] == 39


@pytest.mark.parametrize("branch", ["damage", "return", "reconstruction", "unresolved"])
def test_shared_target_not_reachable_in_redirected_branch(branch):
    model = stem.STEMResponse(make().lattice, replace(CASE, shared=branch), 60., 35.)
    result = model.preservation_limits(39, preserve_si=(56,))
    assert result[39]["success_upper"] == 1.
    assert result[40]["success_upper"] == 0. and result[40]["next_site"] is None
    assert result[40]["departure_per_success"] is None


def test_detour_avoids_shared_risk_and_respects_protected_carbon():
    model = stem.STEMResponse(make().lattice, CASE, 60., 35.)
    move, knock = model.sections
    survival = move/(move+knock)
    free = model.preservation_limits(38, preserve_si=(56,))
    assert free[40]["next_site"] == 23 and free[40]["departure_per_success"] == 0
    assert free[40]["success_upper"] == pytest.approx(survival**4)
    # This cut forces the two-hop path via 39.
    direct = model.preservation_limits(38, preserve_si=(56,), protected=(23, 41))[40]
    assert direct["next_site"] == 39
    assert direct["success_upper"] == pytest.approx(survival**2/2)
    assert direct["departure_per_success"] == pytest.approx(1.)
    assert direct["knock_on_per_success"] == pytest.approx((1+2*knock/move)/survival-1)
    with pytest.raises(ValueError):
        model.preservation_limits(39, preserve_si=(39,))


def test_image_aim_callback_only_receives_estimates_and_can_withdraw(monkeypatch):
    env = make(manual=True)
    env.reset(seed=562)
    monkeypatch.setattr(stem, "next_hit", lambda rates, time, rng: (time, None))
    obs, *_ = env.step(SCAN)
    drawing = replace(PAIR, initial=None)

    def aim(sites, xy, public):
        assert sites == PAIR.initial and env.observation_space.contains(public)
        return (xy[39]+xy[40])/2

    policy = image_controller(drawing, register="lattice", aim_fn=aim)
    cmd = policy(obs)
    assert cmd["operation"] == env.PULSE
    np.testing.assert_allclose(cmd["xy_A"], env.lattice.positions[[39, 40], :2].mean(0), atol=.15)
    assert image_controller(drawing, aim_fn=lambda *args: None)(obs)["operation"] == env.ABORT
    with pytest.raises(ValueError):
        image_controller(drawing, aim_fn=lambda *args: (np.nan, 0))(obs)


def test_finite_limit_exact_two_step_corridor():
    model = stem.STEMResponse(make().lattice, CASE, 60., 35.)
    # Only 40 -> 39 -> 38. In the relaxation, neither backwards activation
    # nor illuminating a protected atom can improve the value. Two identical
    # event clocks give an Erlang CDF. C39 carries two competing Si owners.
    move, loss = model.sections
    protected = tuple(i for i in model.lattice.ids if i not in (40, 39, 38, 56))
    for exposure in (0., 1.e7, 5.e8, 1.e10):
        x = (move+loss)*exposure
        expected = .5*(move/(move+loss))**2*(1-np.exp(-x)*(1+x))
        out = model.preservation_limits(38, preserve_si=(56,), protected=protected,
                                        peak_fluence_e_A2=exposure)
        assert out[40]["success_upper"] == pytest.approx(expected, abs=1e-13)
    with pytest.raises(ValueError):
        model.preservation_limits(39, peak_fluence_e_A2=-1.)


def test_exposure_bound_uses_dose_scans_and_blanking_without_hidden_state():
    from atomfab_gym.physics.beam_model import incident_electrons

    alt = replace(CASE, blank_delay_s=.1)
    env = STEMEnv(PAIR, manual=True, scenarios=(CASE, alt), preserve_si=(56,),
                  max_steps=4, max_dwell_s=1., scan_order="raster")
    before = env.preservation_limits()
    env.reset(seed=123)
    env.step(SCAN)
    assert env.preservation_limits() == before
    # At most two scans, one pulse and one declaration in the better
    # of the two feasible allocations. Three scans alone would cost less.
    for sc, entry in zip((CASE, alt), before):
        peak = 4*np.log(2)/np.pi
        bound = peak*(2*env.scan_cost/env.camera.fwhm_A**2 +
                      incident_electrons(35., 1+sc.blank_delay_s)/sc.fwhm_A**2)
        assert entry["peak_fluence_e_A2"] == pytest.approx(bound)
    assert 0 < before[0]["by_start"][40]["success_upper"] < before[1]["by_start"][40]["success_upper"]
    only_images = make(max_steps=3, electron_budget=env.scan_cost)
    assert only_images.preservation_limits()[0]["peak_fluence_e_A2"] == pytest.approx(
        env.scan_cost/np.prod(env.lattice.box[:2]))
    with pytest.raises(ValueError):
        make(()).preservation_limits()


def test_no_feasible_pulse_also_bounds_fixed_focus_endpoint_after_scanning():
    from atomfab_gym.physics.microscope import ADFCamera

    env = STEMEnv(StructureDesign("one", 6, 4, (39,), initial=(40,)), manual=True,
                  max_steps=2, camera=ADFCamera(pixel_dwell_s=1.e-3))
    # Only a uniformly interleaved scan and a declaration fit. Directly
    # propagate the independent finite-state generator for the scan.
    from scipy.linalg import expm

    lat, model = env.lattice, env._responses[0]
    generator = np.zeros((len(lat.ids), len(lat.ids)))
    flux = env.camera.raster_flux(lat.positions, model.box, stem.OPEN)
    for i, near in enumerate(lat.neighbors):
        if len(near) == 3:
            generator[i, near] = flux[near]*model.sections[0]
            generator[i, i] = -flux[near].sum()*model.sections.sum()
    prob = expm(generator*env.camera.duration_s)[40, 39]
    cap = env.preservation_limits()[0]["by_start"][40]["success_upper"]
    assert 0 < prob < cap < .1
