"""Release gates for the observation-only STEM protocol. CPU base package only."""
from contextlib import closing
from dataclasses import replace
import json
import subprocess
import sys

import gymnasium as gym
from gymnasium.utils.env_checker import check_env
import numpy as np
import pytest

from atomfab_gym import STEMBoxActions, STEMEnv, StructureDesign, stem_config
from atomfab_gym.environments.stem_tasks import STEM_SPLITS, STEM_TASKS
from atomfab_gym.evaluation.stem import evaluate_stem


def test_dynamics_do_not_load_perception_or_controllers():
    subprocess.run([sys.executable, "-c", """
import sys
from atomfab_gym import FabricationEnv, StructureDesign, STEMEnv, stem_config
with FabricationEnv(StructureDesign('example', 3, 3, (1, 3))) as env:
    obs, _ = env.reset(seed=1)
    env.step(env.action_space.sample(mask=obs["action_mask"]))
with STEMEnv(**stem_config('pair')) as env:
    env.reset(seed=1)
    env.step(env.command(env.SCAN))
    env.step(env.command(env.PULSE, xy_A=(2., 1.), dwell_s=.1))
assert not {'atomfab_gym.agents.stem', 'atomfab_gym.physics.registration',
            'atomfab_gym.perception', 'atomfab_gym.agents', 'atomfab_gym.simulation.stem_analysis',
            'atomfab_gym.simulation.quantum_events', 'atomfab_gym.evaluation.structural_analysis',
            'atomfab_gym.physics.atomic_motion', 'atomfab_gym.simulation.recoil',
            'atomfab_gym.simulation.first_events',
            'atomfab_gym.visualization', 'ase', 'jax', 'torch', 'tblite'}.intersection(sys.modules)
"""], check=True)


def test_policy_cannot_change_a_drawing_or_cached_readout():
    with STEMEnv(**stem_config("preserve")) as env:
        before, _ = env.reset(seed=51)
        expected = {key: before[key].copy() for key in ("target_si", "preserve_si", "protected")}
        for key in expected:
            before[key][:] = 1
        after, *_ = env.step(STEMEnv.command(STEMEnv.SCAN))
        for key, mask in expected.items():
            np.testing.assert_array_equal(after[key], mask)
        image = after["image"].copy()
        after["image"].fill(0)
        after["scan_frames"].fill(0)
        stale, *_ = env.step(STEMEnv.command(STEMEnv.PULSE, (0., 0.), .1))
        np.testing.assert_array_equal(stale["image"], image)
        np.testing.assert_array_equal(stale["scan_frames"].sum(axis=0), image)


@pytest.mark.parametrize("task", STEM_TASKS)
def test_release_panels_targets_and_one_hop_starts_are_separate(task):
    seen_targets, seen_cases, seen_starts = set(), set(), set()
    for split in STEM_SPLITS:
        cfg = stem_config(task, split=split)
        design = cfg["design"]
        assert design.target not in seen_targets
        seen_targets.add(design.target)
        assert len(set(cfg["scenarios"])) == 4
        assert not seen_cases.intersection(cfg["scenarios"])
        seen_cases.update(cfg["scenarios"])
        if split == "stress":
            continue  # stress can revisit familiar neighborhoods
        with STEMEnv(**cfg) as env:
            starts = set()
            for i in set(design.target)-set(cfg["preserve_si"]):
                for j in env.lattice.neighbors[i]:
                    if j not in design.target:
                        starts.add(tuple(sorted((set(design.target)-{i}) | {int(j)})))
            assert starts and not starts.intersection(seen_starts)
            seen_starts.update(starts)
            observed = set()
            for seed in range(32):
                obs, _ = env.reset(seed=seed)
                assert env.observation_space.contains(obs)
                env.step(env.command(env.ABORT))
                result = env.audit()
                assert result["initial"] in starts
                observed.add(str(result["scenario"]))
            assert len(observed) == 4


@pytest.mark.parametrize("preview", [True, False])
def test_registration_and_native_vector_actions(preview):
    def make():
        return gym.make("atomfab_gym/STEM-v0", **stem_config("triple", preview=preview))
    with make() as registered:
        check_env(registered.unwrapped, skip_render_check=True)
    with closing(gym.vector.SyncVectorEnv([make, make])) as env:
        obs, _ = env.reset(seed=[24, 24])
        assert env.observation_space.contains(obs)
        for operation in (STEMEnv.SCAN, STEMEnv.PULSE, STEMEnv.ABORT):
            cmd = dict(operation=np.full(2, operation), xy_A=np.full((2, 2), 13.),
                       dwell_s=np.full(2, .3))
            assert env.action_space.contains(cmd)
            obs, r, te, tr, info = env.step(cmd)
            assert env.observation_space.contains(obs)
            assert (r[0], te[0], tr[0]) == (r[1], te[1], tr[1])
            for v in obs.values():
                np.testing.assert_array_equal(v[0], v[1])
        assert te.all() and not tr.any()


@pytest.mark.parametrize("task", STEM_TASKS)
def test_acquisition_modes_have_matched_preparation_and_charge(task):
    outputs = []
    for preview in (False, True):
        with STEMEnv(**stem_config(task, split="test", preview=preview)) as env:
            o, _ = env.reset(seed=12)
            assert ("scan_frames" in o) != preview
            o, _, done, stop, info = env.step(env.command(env.SCAN))
            if not done and not stop:
                env.step(env.command(env.ABORT))
            audit = env.audit()
            outputs.append((audit["initial"], audit["scenario"], info["incident_electrons"],
                            info["elapsed_s"], o["image"].shape))
    assert outputs[0] == outputs[1]


def test_custom_design_and_invalid_protocol():
    d = StructureDesign("editable", 12, 7, (179, 180), initial=(179, 181))
    cfg = stem_config(d)
    with STEMEnv(**cfg) as env:
        env.reset(seed=65)
        env.step(env.command(env.ABORT))
        assert env.audit()["initial"] == d.initial
    with pytest.raises(ValueError):
        stem_config("trimer")
    with pytest.raises(ValueError):
        stem_config(split="unknown")
    with pytest.raises(ValueError):
        stem_config(preview="yes")


def test_box_adapter_does_not_choose_legal_operations_or_move_focus():
    with gym.make("atomfab_gym/STEM-v0", **stem_config()) as env:
        wrapper = STEMBoxActions(env, min_dwell_s=.1)
        check_env(env.unwrapped, skip_render_check=True)
        wrapper.reset(seed=12)
        for x, expected in [(-1., 0), (-.5, 1), (0., 2), (.5, 3), (1., 3)]:
            cmd = wrapper.action([x, -1., 1., -1.])
            assert cmd["operation"] == expected and env.action_space.contains(cmd)
        cmd = wrapper.action([.25, -1., 1., 1.])
        assert cmd["dwell_s"] == env.unwrapped.max_dwell_s
        np.testing.assert_array_equal(cmd["xy_A"], [0., env.action_space["xy_A"].high[1]])
        o, _, _, _, info = wrapper.step(np.array([0., 0., 0., 1.], np.float32))
        assert info["status"] == "scan required" and info["incident_electrons"] == 0
        assert o["budget"][0] == env.unwrapped.max_steps-1
        with pytest.raises(ValueError):
            wrapper.action([np.nan, 0., 0., 1.])
        with pytest.raises(ValueError):
            STEMBoxActions(env, min_dwell_s=0.)


def test_paired_benchmark_has_no_side_channel_and_retains_unknowns():
    expected = {"image", "image_valid", "image_age_s", "max_pulse_s", "budget",
                "operation_mask", "target_si", "protected", "scan_frames",
                "pulse_counts", "pulse_samples", "pulse_trigger"}

    def make(drawing):
        assert drawing.initial is None and drawing.name == "pair"
        def policy(o):
            assert set(o) == expected
            return STEMEnv.command(STEMEnv.ABORT if o["image_valid"] else STEMEnv.SCAN)
        return policy

    a, b = (evaluate_stem(make, "pair", repetitions=2) for _ in range(2))
    for report in (a, b):
        report.pop("timings")
        json.dumps(report, allow_nan=False)
    assert a == b
    assert a["summary"]["attempts"] == 8 and a["summary"]["completions"] == 0
    assert a["summary"]["totals"]["scans"] == 8
    assert len({x["seed"] for x in a["episodes"]}) == 2
    for k in range(2):
        assert len({tuple(x["initial"]) for x in a["episodes"][k::2]}) == 1
        assert len({x["trajectory_sha256"] for x in a["episodes"][k::2]}) == 4
    with pytest.raises(ValueError):
        evaluate_stem(lambda _: lambda obs: {}, repetitions=1)


def test_unknown_damage_contributes_to_interval():
    from atomfab_gym.evaluation.stem import _summarize
    result = evaluate_stem(lambda _: lambda o: STEMEnv.command(STEMEnv.ABORT), repetitions=1)
    rows = result["episodes"]
    rows[0].update(damage=None, reason="unresolved")
    rows[1].update(damage=True, reason="knock-on")
    assert _summarize(rows)["damage_bounds"] == [.25, .5]


def test_no_privileged_fields_in_scan_receipt():
    cfg = stem_config("triple")
    cfg["scenarios"] = tuple(replace(c, loss_image="contracted") for c in cfg["scenarios"])
    with STEMEnv(**cfg) as env:
        env.reset(seed=39)
        _, _, _, _, info = env.step(env.command(env.SCAN))
        assert info["calibrated"] is False
        assert set(info) == {"model", "calibrated", "status", "delivered_s", "incident_electrons",
                             "elapsed_s", "beam_on_s", "total_electrons", "imaging_electrons"}
        with pytest.raises(RuntimeError):
            env.audit()


def test_flat_vector_training_at_full_dwell():
    def make():
        cfg = stem_config(preview=True)
        cfg["monitor"] = None
        base = gym.make("atomfab_gym/STEM-v0", **cfg)
        return gym.wrappers.FlattenObservation(STEMBoxActions(base, min_dwell_s=.01))

    with closing(gym.vector.SyncVectorEnv([make, make])) as env:
        obs, _ = env.reset(seed=[24, 24])
        assert obs.ndim == 2 and env.observation_space.contains(obs)
        for op in (-.25, .25):
            obs, _, te, tr, _ = env.step(np.array([[op, -1., -1., 1.]]*2, dtype=np.float32))
            assert env.observation_space.contains(obs)
            np.testing.assert_array_equal(obs[0], obs[1])
            assert not (te | tr).any()
