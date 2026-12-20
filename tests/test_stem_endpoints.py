"""Full dwell predictions, numerical leakage and evidence-dependent sensitivity."""
from dataclasses import replace
from itertools import combinations

import numpy as np
import pytest
from scipy.linalg import expm

from atomfab_gym import STEMEnv, STEMScenario, StructureDesign
from atomfab_gym.environments.lattice import Lattice
from atomfab_gym.physics.literature_rates import EXCHANGE_60_BARN, event_sections
from atomfab_gym.simulation.stem import OPEN, STEMResponse
from examples.stem_endpoints import measure_step
from atomfab_gym.physics.registration import shell_phase


LAT = Lattice(6, 4, pbc=OPEN, bond=1.42)
FOCUS = LAT.positions[39, :2]
SINKS = ("edge", "knock_on", "damage", "reconstruction", "unresolved", "departed")


def check_mass(result):
    p = [*result["intact"].values(), result["omitted"], *(result[k] for k in SINKS)]
    assert min(p) >= -1e-14
    assert sum(p) == pytest.approx(1., abs=1e-12)


@pytest.mark.parametrize("reference", [None, *EXCHANGE_60_BARN])
def test_single_exact_and_leakage_bound(reference):
    sc = STEMScenario(pbe_projection=True, rotation_deg=16., offset_A=(.3, -.1),
                      core_halo_A=(1.1, 9.), exchange_reference=reference)
    model = STEMResponse(LAT, sc, 60., 90.)
    fit = event_sections(60.)
    assert model.sections[1] == fit[1]
    assert model.sections[0] == (fit[0] if reference is None else EXCHANGE_60_BARN[reference]*1e-8)
    assert 0 < model.sections[0] <= fit[0]
    exact = model.isolated_endpoint(40, FOCUS, 5.)
    for cap in (1, 6, 96):
        p = model.pulse_distribution((40,), FOCUS, 5., max_states=cap, tolerance=1e-9)
        check_mass(p)
        assert len(p["intact"]) <= cap
        bound = p["omitted"] + 1e-13
        for k, v in enumerate(exact["sites"]):
            assert -1e-13 <= v - p["intact"].get((k,), 0.) <= bound
        for k in ("edge", "knock_on"):
            assert -1e-13 <= exact[k]-p[k] <= bound
        if cap == 1:
            assert p["omitted"] > .01
    assert p["omitted"] <= 1e-9


def enumerate_pair(model, start, focus, seconds, keep):
    """Dense forward equation for every interior pair, including unreachable pairs."""
    lat = model.lattice
    states = list(combinations([i for i, n in enumerate(lat.neighbors) if len(n) == 3], 2))
    lookup = {s: i for i, s in enumerate(states + list(SINKS))}
    generator = np.zeros((len(lookup), len(lookup)))
    for i, state in enumerate(states):
        pos = model.translate(0., state)
        marks, rates = model.rates(state, model.pulse_flux(pos, focus))
        for m, rate in zip(marks, rates):
            if m.kind == "exchange":
                destination = tuple(sorted(m.site if i == m.origin else i for i in state))
                if m.origin in keep:
                    destination = "departed"
                elif destination not in lookup:
                    destination = "edge"
            else:
                destination = m.kind.replace("-", "_")
            generator[i, lookup[destination]] += rate
        generator[i, i] = -generator[i].sum()
    return dict(zip(lookup, expm(generator*seconds)[lookup[start]]))


@pytest.mark.parametrize("branch", ["exchange", "damage", "reconstruction", "unresolved", "return"])
def test_competing_channels_against_all_pairs(branch):
    lat = Lattice(3, 2, pbc=OPEN, bond=1.42)
    interior = {i for i, row in enumerate(lat.neighbors) if len(row) == 3}
    c = next(i for i in sorted(interior) if len(interior.intersection(lat.neighbors[i])) >= 2)
    start = tuple(sorted(interior.intersection(lat.neighbors[c])))[:2]
    focus = lat.positions[c, :2]
    sc = STEMScenario(interaction="conservative", pbe_projection=True, shared=branch,
                      exchange_reference="scan_capped")
    model = STEMResponse(lat, sc, 60., 90.)
    for keep in ((), start[:1]):
        exact = enumerate_pair(model, start, focus, 5., keep)
        for cap in (3, 256):
            law = model.pulse_distribution(start, focus, 5., preserve_si=keep, max_states=cap,
                                           tolerance=1e-11)
            check_mass(law)
            for s, p in exact.items():
                observed = law[s] if s in SINKS else law["intact"].get(s, 0.)
                assert -1e-13 <= p-observed <= law["omitted"]+1e-12
        assert law["omitted"] <= 1e-11
        if branch == "exchange" and keep:
            assert law["departed"] > 0
        if branch in ("damage", "reconstruction", "unresolved"):
            assert law[branch] > 0


def test_no_time_no_illumination_and_unknown_support():
    model = STEMResponse(LAT, STEMScenario(), 60., 90.)
    for xy, t in [([1e5, 1e5], 5.), (FOCUS, 0.)]:
        dist = model.pulse_distribution((40,), xy, t)
        check_mass(dist)
        assert dist["intact"][(40,)] == pytest.approx(1.)
    for kw in [dict(preserve_si=(39,)), dict(max_states=0), dict(tolerance=0.),
               dict(tolerance=1.), dict(preserve_si=(40, 40))]:
        with pytest.raises(ValueError):
            model.pulse_distribution((40,), FOCUS, 1., **kw)
    for sites in ((), (0,), (39, 40), (40.,), (40, 40), (True,)):
        with pytest.raises(ValueError):
            model.pulse_distribution(sites, FOCUS, 1.)
    for sc in (STEMScenario(drift_A_s=(1., 0.)), STEMScenario(pointing_std_A=.1)):
        with pytest.raises(ValueError, match="static"):
            STEMResponse(LAT, sc, 60., 90.).pulse_distribution((40,), FOCUS, 3.)


def test_sensitivity_provenance_and_scope():
    sc = STEMScenario(exchange_reference="scan_raw")
    for energy in (55., 59.999):
        with pytest.raises(ValueError, match="60 keV"):
            STEMResponse(LAT, sc, energy, 90.)
    with pytest.raises(ValueError):
        replace(sc, thresholds="dft")
    with pytest.raises(ValueError):
        replace(sc, exchange_reference="other")
    env = STEMEnv(StructureDesign("pulse", 6, 4, (39,), initial=(40,)), manual=True,
                  scenarios=(sc,), max_steps=1)
    _, info = env.reset(seed=9401)
    assert not info["calibrated"] and "exchange_reference" not in info
    env.step(env.command(env.SCAN))
    assert env.audit()["scenario"]["exchange_reference"] == "scan_raw"


def test_registration_rejects_disagreement_and_shift():
    neighbors = LAT.neighbors[40]
    delta = LAT.positions[:, :2]-LAT.positions[40, :2]
    phase = shell_phase(delta[neighbors])
    first = dict(lattice=phase, scale=1., center=LAT.positions[40, :2], shift=[0, 0],
                 group="test", index=0, split="test")
    last = dict(lattice=-phase, center=FOCUS, shift=[0, 0], drift=[0, 0])
    args = delta[neighbors], delta @ [1., 1j], LAT.hops[40] % 2 == 1, "lattice", .71
    row = measure_step(first, last, FOCUS, *args)
    assert row["aim"] == row["endpoint"] == 39
    other = next(i for i in neighbors if i != 39)
    mismatch = measure_step(first, last, LAT.positions[other, :2], *args)
    assert mismatch["aim"] == other and mismatch["endpoint"] == 39
    for change in [dict(shift=[1, 0]), dict(shift=None), dict(drift=None),
                   dict(drift=[25, 0]), dict(lattice=phase)]:
        assert measure_step(first, {**last, **change}, FOCUS, *args)["endpoint"] is None


def test_registered_contrast_has_no_target_and_rejects_missing_support():
    from atomfab_gym.agents.stem import registered_sites

    field = LAT.box[:2]
    y, x = np.indices((64, 64))
    pixels = np.stack((x+.5, y+.5), axis=-1)*field/64
    xy = LAT.positions[:, :2]
    # The two neighboring columns produce only one local maximum.
    image = sum(np.exp(-np.sum((pixels-xy[i])**2, axis=-1)/(2*.8**2)) for i in (39, 40))
    np.testing.assert_array_equal(registered_sites(image, field, xy, 2), [39, 40])
    assert registered_sites(np.zeros_like(image), field, xy, 2) is None
    assert registered_sites(image, field, xy+100, 2) is None
    with pytest.raises(ValueError):
        registered_sites(image, field, np.zeros((5, 3)), 1)


def test_merged_pair_controller_uses_only_public_frame():
    from atomfab_gym.agents.stem import image_controller
    from examples.stem_raster import instrument

    template, _ = instrument("pair", "bin8")
    design = replace(template.design, initial=None)
    controller = image_controller(design, register="sites")
    with pytest.raises(ValueError):
        image_controller(design, register="sites", review="bond")
    with pytest.raises(ValueError):
        image_controller(design, register="sites", anchor_A=(1., 1.))
    with STEMEnv(template.design, manual=True, scan_order="raster", raster_bin=8,
                 scenarios=(replace(template.scenarios[0], pbe_projection=False),),
                 camera=template.camera) as env:
        obs, _ = env.reset(seed=9401)
        cmd = controller(obs)
        assert cmd["operation"] == env.SCAN
        obs, *_ = env.step(cmd)
        assert controller(obs)["operation"] == env.PULSE
        # A second drawing of exactly the inferred state can declare now.
        initial = replace(design, target=template.design.initial)
        confirm = image_controller(initial, register="sites")
        assert confirm(obs)["operation"] == env.FINISH
        stale = dict(obs, image_age_s=np.array(.01))
        assert confirm(stale)["operation"] == env.SCAN
        assert confirm(dict(obs, image=np.zeros_like(obs["image"])))["operation"] == env.SCAN
