"""Check the three source notebooks and the frozen fabrication presets."""
import json
from pathlib import Path

import pytest

from atomfab_gym import STEMEnv, stem_config
from atomfab_gym.evaluation.policy import EvaluationPlan


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"


def notebook(name):
    return json.loads((NOTEBOOKS / f"{name}.ipynb").read_text())


def test_one_notebook_per_environment():
    assert {p.name for p in NOTEBOOKS.glob("*.ipynb")} == {"stem.ipynb", "fabrication.ipynb", "irradiation.ipynb"}
    assert not list((ROOT / "examples").glob("*.ipynb"))


def test_stem_controller_runs_on_public_inputs_alone():
    cell, = [c for c in notebook("stem")["cells"] if c["id"] == "controller"]
    namespace = {}
    exec("".join(cell["source"]), namespace)
    cfg = stem_config("single", split="train")
    assert cfg["design"].initial is None
    agent = namespace["make_agent"](cfg["design"], 4., cfg["camera"].duration_s, 1.42)
    with STEMEnv(**cfg) as env:
        obs, _ = env.reset(seed=24)
        cmd = agent(obs)
        assert cmd["operation"] == STEMEnv.SCAN
        obs, _, _, _, _ = env.step(cmd)
        cmd = agent(obs)
        assert env.action_space.contains(cmd)
        assert obs["operation_mask"][cmd["operation"]]


@pytest.mark.parametrize("name,digest,evaluation_seed,steps,controllers", [
    ("trimer", "e279826e724e317e11aeae36b1d7a904f3145180d475a33c6e4e52a55582da5d",
     845319, 1024, ("random", "greedy")),
    ("hexagon", "09334722873958539e05c0eab3e59de4c7fdaa6e043271e76cc2ce1855b9ce6a",
     7303, 256, ("random", "greedy", "dose_aware", "planner")),
    ("islands", "1b228f227fe652fd3ba34c39a2c5848ca702ef666c8b876f5c09440da6d6c8b0",
     7302, 256, ("random", "greedy", "dose_aware", "planner")),
    ("utk", "28f265f19a650e8c5faf21d74c3b400c0e6c1052d53c760815768fccd9609de3",
     8675309, 2048, ("greedy", "planner")),
], ids=["trimer", "hexagon", "islands", "utk"])
def test_notebook_declares_published_experiment(name, digest, evaluation_seed, steps, controllers,
                                               tmp_path, monkeypatch):
    cells = {c["id"]: "".join(c["source"]) for c in notebook("fabrication")["cells"]}
    monkeypatch.chdir(tmp_path)
    namespace = {}
    exec(cells["configuration"].replace('preset = "hexagon"', f'preset = "{name}"'), namespace)
    output = namespace["out"]
    with namespace["workspace"]:
        assert not output.is_relative_to(tmp_path)
        exec(cells["designer"], namespace)
        exec(cells["plan"], namespace)
        saved = EvaluationPlan.load(output / "evaluation-plan.json")
    assert not output.exists()
    assert not list(tmp_path.iterdir())
    assert saved.digest == digest
    assert namespace["evaluation_seed"] == evaluation_seed
    assert namespace["references"] == controllers
    assert namespace["training_steps"] == steps
    assert namespace["training_seed"] == 17


@pytest.mark.parametrize("name", ["stem", "fabrication", "irradiation"])
def test_notebook_sources_are_clean_and_compile(name):
    book = notebook(name)
    assert "widgets" not in book["metadata"]
    code = [cell for cell in book["cells"] if cell["cell_type"] == "code"]
    assert [cell for cell in code if "configuration" in cell["metadata"].get("tags", [])] == [code[0]]
    for cell in code:
        assert cell["execution_count"] is None and not cell["outputs"]
        assert "execution" not in cell["metadata"]
        compile("".join(cell["source"]), cell["id"], "exec")
