"""Observation, timing, exposure and causal checks for parked ADF readout."""
from dataclasses import replace

import gymnasium as gym
from gymnasium.utils.env_checker import check_env
import numpy as np
import pytest

from atomfab_gym import PulseMonitor, STEMEnv, STEMScenario, StructureDesign
from atomfab_gym.physics.beam_model import incident_electrons
from atomfab_gym.simulation import stem


ONE = StructureDesign("one", 6, 4, (39,), initial=(40,))
SCAN = STEMEnv.command(STEMEnv.SCAN)
ABORT = STEMEnv.command(STEMEnv.ABORT)


def test_optional_readout_and_runtime_contract():
    with gym.make("atomfab_gym/STEM-v0", design=ONE, manual=True, monitor=PulseMonitor()) as env:
        check_env(env.unwrapped)
        state, _ = env.reset(seed=678)
        assert env.observation_space.contains(state)
        assert state["pulse_samples"] == state["pulse_trigger"] == 0
        env.step(SCAN)
        pulse = STEMEnv.command(STEMEnv.PULSE, (5., 5.), .12)
        state, _, _, _, _ = env.step(pulse)
        assert not state["pulse_samples"] and not state["pulse_counts"].any()
        assert state["operation_mask"][STEMEnv.PULSE] == 0
    assert "pulse_counts" not in STEMEnv(ONE).observation_space.spaces


@pytest.mark.parametrize("kwargs", [
    dict(integration_s=.3), dict(period_s=0.), dict(integration_s=-1.), dict(period_s=np.nan),
    dict(relative_rise=0.), dict(relative_rise=np.inf), dict(background_Hz=-1.),
])
def test_monitor_rejects_invalid_settings(kwargs):
    with pytest.raises(ValueError):
        PulseMonitor(**kwargs)


def test_complete_gates_only_and_strict_trigger():
    monitor = PulseMonitor(integration_s=.1, period_s=.1)
    np.testing.assert_allclose(monitor.sample_times(.3), [.1, .2, .3])
    assert monitor.trigger_index([100, 110]) is None
    assert monitor.trigger_index([100, 110, 116, 900]) == 2
    assert monitor.trigger_index([0, 10]) is None
    assert replace(monitor, relative_rise=None).trigger_index([100, 300]) is None
    with pytest.raises(ValueError):
        STEMEnv(ONE, monitor=monitor, max_dwell_s=.19)


def test_gate_overlap_does_not_count_gaps_or_discard_partial_states():
    monitor = PulseMonitor(integration_s=.15, period_s=.22, relative_rise=None, background_Hz=10.)
    trace = stem.PulseTrace(monitor, .6, .1, None, np.random.default_rng(3))
    trace.integrate(0., .05, 100.)
    trace.integrate(.05, .16, 200.)
    trace.integrate(.16, .20, 1.e8)  # readout gap
    trace.integrate(.20, .31, 300.)
    trace.integrate(.31, .70, 400.)
    expected = np.array([5+20, 27+24, 60]) + 1.5
    np.testing.assert_allclose(trace.means, expected)
    np.testing.assert_equal(trace.counts, np.random.default_rng(3).poisson(expected))
    assert trace.trigger_s is None and trace.deadline == .7


def test_drift_readout_resolves_variation_inside_one_clock_slice(monkeypatch):
    # The specimen translates less than 0.1 FWHM, so all jump hazards share
    # one pose. Independent quadrature should still see a changing detector rate.
    case = STEMScenario(drift_A_s=(.022, -.012), pbe_projection=True)
    env = STEMEnv(ONE, manual=True, scenarios=(case,))
    model = env._responses[0]
    monitor = PulseMonitor(relative_rise=None)
    trace = stem.PulseTrace(monitor, 10., 0., env._detector, np.random.default_rng(42))
    focus = env.lattice.positions[39, :2]
    race(monkeypatch)
    model.expose((40,), 2., 10., None, focus=focus, trace=trace)
    nodes, weights = np.polynomial.legendre.leggauss(8)
    areas = np.full(len(env.lattice.ids), env._detector[0])
    areas[40] = env._detector[1]
    for k in (0, 12, -1):
        half = monitor.integration_s / 2
        times = 2. + trace.ends[k] + (nodes-1)*half
        rates = [model.pulse_flux(model.translate(t, (40,)), focus) @ areas for t in times]
        assert trace.means[k] == pytest.approx(half*(weights @ rates), rel=1.e-10)
    assert trace.means[-1] > trace.means[0]*1.03


def race(monkeypatch, *jumps):
    """Script the waiting times only. Counts still come from the ADF model."""
    stream = iter(jumps)

    def hit(rates, remaining, rng):
        entry = next(stream, None)
        if entry is None:
            return remaining, None
        t, k = entry
        assert 0 <= t < remaining and rates[k] > 0
        return t, k
    monkeypatch.setattr(stem, "next_hit", hit)


@pytest.mark.parametrize("reversal_time,reversed_before_blank", [(.43, True), (.49, False)])
def test_trigger_does_not_halt_changes_during_blanking(monkeypatch, reversal_time,
                                                       reversed_before_blank):
    # The first hop occurs between gates. An earlier trigger cannot foresee a reversal.
    sc = STEMScenario(blank_delay_s=.1, settle_s=.02)
    env = STEMEnv(ONE, manual=True, monitor=PulseMonitor(), scenarios=(sc,))
    env.reset(seed=1928)
    race(monkeypatch, None, (.18, 3), (reversal_time-.18, 3))
    old, *_ = env.step(SCAN)
    focus = env.lattice.positions[39, :2]
    obs, reward, term, trunc, info = env.step(env.command(env.PULSE, focus, 1.))
    assert not (term or trunc or reward)
    assert info["delivered_s"] == pytest.approx(.47)
    assert info["elapsed_s"] == pytest.approx(env.camera.duration_s+.49)
    assert info["incident_electrons"] == pytest.approx(incident_electrons(35., .47))
    assert obs["image_age_s"] == pytest.approx(.49)
    np.testing.assert_equal(obs["image"], old["image"])
    assert obs["pulse_samples"] == 2 and obs["pulse_trigger"] == 1
    assert not obs["pulse_counts"][2:].any()
    assert not {"events", "sites", "origin", "trigger_s"} & set(info)
    assert not obs["operation_mask"][STEMEnv.PULSE]
    stored = obs["pulse_counts"].copy()
    obs["pulse_counts"][:] = 0
    later, *_ = env.step(SCAN)
    np.testing.assert_equal(later["pulse_counts"], stored)
    env.step(ABORT)
    audit = env.audit()
    record = audit["records"][1]
    assert record["pulse_counts"] == stored[:2].tolist()
    assert record["trigger_s"] == pytest.approx(.37)
    assert audit["final"] == ((40,) if reversed_before_blank else (39,))
    assert len(record["events"]) == 1+int(reversed_before_blank)
    model = env._responses[0]
    pos = model.translate(0.)
    scan = env.camera.raster_flux(pos, model.box, stem.OPEN)*env.camera.duration_s
    np.testing.assert_allclose(audit["supported_fluence_e_A2"],
                               2*scan + model.pulse_flux(pos, focus)*.47)
    assert env.reset(seed=1928)[0]["pulse_samples"] == 0


def test_jump_before_baseline_is_not_a_sensor_oracle(monkeypatch):
    env = STEMEnv(ONE, manual=True, monitor=PulseMonitor())
    env.reset(seed=25)
    race(monkeypatch, None, (.001, 3))
    env.step(SCAN)
    obs, _, _, _, info = env.step(env.command(env.PULSE, env.lattice.positions[39, :2], 1.))
    assert not obs["pulse_trigger"] and info["delivered_s"] == 1.
    assert env.step(env.command(env.FINISH))[1] == 0.
    assert env.audit()["final"] == (39,)


def test_do_not_extend_detector_trace_through_unknown_chemistry(monkeypatch):
    case = STEMScenario(interaction="nominal", shared="unresolved")
    design = StructureDesign("shared", 6, 4, (39, 56), initial=(40, 56))
    env = STEMEnv(design, manual=True, scenarios=(case,), monitor=PulseMonitor())
    env.reset(seed=41)
    race(monkeypatch, None, (.2, 3))
    env.step(SCAN)
    obs, _, _, truncated, info = env.step(env.command(env.PULSE, (5., 5.), 1.))
    assert truncated and info["delivered_s"] == 1.
    assert not obs["pulse_samples"] and not obs["pulse_trigger"]
    audit = env.audit()
    assert audit["final"] is None and not audit["full_fluence"]
    pulse = audit["records"][-1]
    assert len(pulse["pulse_counts"]) == 1 and pulse["censored_delivery"]


def test_passive_detector_preserves_every_mark_scan_and_fluence():
    case = STEMScenario(drift_A_s=(.04, .02), pbe_projection=True, surround=True,
                        core_halo_A=(1.1, 6.), blank_delay_s=.1)
    envs = [STEMEnv(ONE, manual=True, monitor=m, scenarios=(case,), scan_order="raster")
            for m in (None, PulseMonitor(relative_rise=None))]
    pulse = envs[0].command(STEMEnv.PULSE, envs[0].lattice.positions[39, :2], 5.)
    events = 0
    for seed in range(12):
        for env in envs:
            env.reset(seed=seed)
        for action in (SCAN, pulse, SCAN, ABORT):
            (old, *a), (new, *b) = [env.step(action) for env in envs]
            np.testing.assert_equal(old, {k:new[k] for k in old})
            assert a == b
            if a[1] or a[2]:
                break
        first, second = (env.audit() for env in envs)
        del second["monitor"]
        for record in second["records"]:
            events += len(record["events"])
            for key in ("pulse_counts", "trigger_s", "censored_delivery"):
                record.pop(key, None)
        assert first == second
    assert events > 0


def test_open_loop_bound_recovers_single_gaussian_solution():
    model = STEMEnv(ONE)._responses[0]
    lat = model.lattice
    focus = lat.positions[39, :2]
    flux = model.pulse_flux(lat.positions, focus)
    arrival = model.sections[0]*flux[39]
    escape = model.sections.sum()*flux[lat.neighbors[39]].sum()
    limit = arrival/(arrival+escape)
    bound = model.open_loop_bound((39,), 10.05)
    assert bound["asymptote"] == pytest.approx(limit)
    assert bound["max_inflow_per_s"] == pytest.approx(arrival)
    assert bound["probability"] == pytest.approx(limit*(-np.expm1(-10.05*(arrival+escape))))
    assert model.open_loop_bound((39,), 0.)["probability"] == 0
    with pytest.raises(ValueError):
        model.open_loop_bound((39,), -1.)
    with pytest.raises(ValueError):
        model.open_loop_bound((39, 56), 1.)


@pytest.mark.parametrize("projection,halo", [(False, False), (True, False), (True, True)])
def test_spill_bound_limits_actual_target_generator_and_endpoint(projection, halo):
    case = STEMScenario(interaction="nominal", rotation_deg=12., field_scale=1.15,
                        pbe_projection=projection, core_halo_A=(1.1, 6.) if halo else None)
    model = STEMEnv(ONE, scenarios=(case,))._responses[0]
    lat = model.lattice
    rng = np.random.default_rng(378)
    for target in [(39,), (39, 56), (38, 39, 56)]:
        bound = model.open_loop_bound(target, 8.)
        ratio = 1/bound["asymptote"] - 1
        assert ratio > 0
        for _ in range(10):
            focus = model.translate(0.)[39, :2] + rng.normal(0., 2., size=2)
            if len(target) == 1:
                exact = model.isolated_endpoint(40, focus, 8.)
                assert exact["sites"][39] <= bound["probability"] + 1.e-12
            flux = model.pulse_flux(model.translate(0., target), focus)
            escape = model.rates(target, flux)[1].sum()
            for to in target:
                for origin in lat.neighbors[to]:
                    if origin in target:
                        continue
                    before = sorted((set(target)-{to}) | {origin})
                    flux = model.pulse_flux(model.translate(0., before), focus)
                    marks, rates = model.rates(before, flux)
                    arrival = sum(r for m, r in zip(marks, rates)
                                  if m.kind == "exchange" and m.site == to and m.origin == origin)
                    assert arrival <= bound["max_inflow_per_s"] + 1.e-13
                    assert escape + 1.e-13 >= ratio*arrival
