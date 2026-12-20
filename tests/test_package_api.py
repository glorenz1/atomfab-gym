"""Public API, registered environment IDs, and optional dependency boundaries."""
import subprocess
import sys

import gymnasium as gym
import numpy as np

from atomfab_gym import FabricationEnv, RunSettings, StructureDesign


def test_registered_env_reproduces_direct_api_trajectory():
    design = StructureDesign("Three sites", 4, 4, (4, 5, 6))
    settings = RunSettings()
    with (
        gym.make("atomfab_gym/Fabrication-v0", design=design, settings=settings) as registered,
        FabricationEnv(design, settings) as direct,
    ):
        assert type(registered.unwrapped) is FabricationEnv
        observation, _ = registered.reset(seed=37)
        expected, _ = direct.reset(seed=37)
        np.testing.assert_equal(observation, expected)
        while True:
            action = int(np.flatnonzero(observation["action_mask"])[0])
            observation, reward, done, truncated, _ = registered.step(action)
            expected, expected_reward, expected_done, expected_truncated, _ = direct.step(action)
            np.testing.assert_equal(observation, expected)
            assert (reward, done, truncated) == (expected_reward, expected_done, expected_truncated)
            if done or truncated:
                break


def test_site_graph_api_does_not_load_learning_or_atomistic_stacks():
    subprocess.run([sys.executable, "-c", """
import sys
from atomfab_gym import FabricationEnv, StructureDesign
from atomfab_gym.agents.reference import baseline
from atomfab_gym.evaluation.policy import EvaluationPlan
with FabricationEnv(StructureDesign('custom', 3, 3, (1, 3))) as env:
    obs, _ = env.reset(seed=10)
    env.step(baseline('greedy')(obs))
assert not {'ase', 'jax', 'jax_md', 'torch', 'sb3_contrib', 'tblite'}.intersection(sys.modules)
"""], check=True)


def test_canonical_checkpoint_and_physical_data_paths():
    import pickle
    from hashlib import sha256
    from importlib.resources import files

    from atomfab_gym.agents.reference import ExposureAgent
    from atomfab_gym.physics.geometry import Configuration

    for cls in (ExposureAgent, Configuration):
        assert cls.__module__.startswith("atomfab_gym.")
        assert pickle.loads(pickle.dumps(cls)) is cls
    potential = files("atomfab_gym.data").joinpath("SiC.tersoff").read_bytes()
    assert sha256(potential).hexdigest() == "157a155a3fc263d43b30dbdf4ccc28f0d633ce7112c68de42fc09b5ad070ce64"


def test_gym_registrations_use_the_public_namespace():
    registered = {
        spec.id for spec in gym.registry.values()
        if isinstance(spec.entry_point, str) and spec.entry_point.startswith("atomfab_gym.")
    }
    assert registered == {
        "atomfab_gym/Fabrication-v0",
        "atomfab_gym/Irradiation-v0",
        "atomfab_gym/STEM-v0",
        "atomfab_gym/AtomicFabrication-v0",
        "atomfab_gym/ContinuousControl-v0",
    }


def test_base_irradiation_and_report(tmp_path):
    from importlib.resources import files
    from atomfab_gym import RunSettings, StructureRewards, encode_action
    from atomfab_gym.agents.reference import baseline
    from atomfab_gym.evaluation.policy import EvaluationPlan, evaluate, export_report
    from atomfab_gym.simulation.quantum_events import EventLibrary

    design = StructureDesign("one hop", 4, 3, initial=(31,), target=(32,))
    declaration = EvaluationPlan(design, RunSettings(), manual=True, episodes=2)
    report = evaluate(declaration, baseline("greedy"), seed=17)
    assert report["summaries"]["policy"]["valid_episodes"] == 2
    _, viewer = export_report(report, tmp_path)
    assert "one hop" in viewer.read_text() and "{{DATA}}" not in viewer.read_text()
    bank = EventLibrary.load(files("atomfab_gym.data").joinpath("recoil_80keV_xtb_single.json"))
    with gym.make("atomfab_gym/Irradiation-v0", design=design, manual=True, beam_keV=80., recoil=bank) as env:
        obs, _ = env.reset(seed=971, options={"positions_A": bank.positions})
        action = encode_action(0, obs["neighbors"][31].tolist().index(32), 1)
        assert env.unwrapped.rate_report(action)["rates_s"]["unresolved"] > 0
        assert env.observation_space.contains(env.step(action)[0])
    with FabricationEnv(design, manual=True, reward_weights=StructureRewards()) as env:
        env.reset(seed=17)
        assert env.observation_space.contains(env.step(action)[0])


if __name__ == "__main__":
    import re
    from importlib.metadata import metadata
    from importlib.util import find_spec
    from importlib.resources import files
    from pathlib import Path
    from tempfile import TemporaryDirectory
    import atomfab_gym

    assert Path(atomfab_gym.__file__).is_relative_to(sys.prefix)
    assert all(find_spec(name) is None for name in ("ase", "jax", "jax_md", "torch", "sb3_contrib", "tblite"))
    for resource in (Path(__file__).parents[1] / "atomfab_gym/data").iterdir():
        if resource.is_file() and resource.suffix in (".json", ".tersoff", ".html"):
            assert files("atomfab_gym.data").joinpath(resource.name).read_bytes() == resource.read_bytes()
    test_gym_registrations_use_the_public_namespace()
    test_registered_env_reproduces_direct_api_trajectory()
    test_site_graph_api_does_not_load_learning_or_atomistic_stacks()
    test_canonical_checkpoint_and_physical_data_paths()
    with TemporaryDirectory() as directory:
        test_base_irradiation_and_report(Path(directory))
    # Run the published quick start, training and evaluation in document order.
    snippets = re.findall(r"```python\n(.*?)```", metadata("atomfab-gym").get_payload(), re.S)
    assert snippets
    namespace = {}
    for code in snippets:
        exec(code, namespace)
