"""Keep each editable example's default experiment aligned with its published declaration and training protocol."""
import json
from pathlib import Path

import pytest

from atomfab_gym.evaluation.policy import EvaluationPlan


ROOT = Path(__file__).resolve().parents[1]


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
    notebook = json.loads((ROOT / "examples" / f"{name}.ipynb").read_text())
    configuration, = [
        cell for cell in notebook["cells"] if "configuration" in cell["metadata"].get("tags", [])
    ]
    monkeypatch.chdir(tmp_path)
    namespace = {}
    exec("".join(configuration["source"]), namespace)
    output = namespace["out"]
    with namespace["workspace"]:
        assert not output.is_relative_to(tmp_path)
        saved = EvaluationPlan.load(output / "declaration.json")
    assert not output.exists()
    assert not list(tmp_path.iterdir())
    assert saved.digest == digest
    assert namespace["evaluation_seed"] == evaluation_seed
    assert namespace["references"] == controllers
    assert namespace["training_steps"] == steps
    assert namespace["training_seed"] == 17


@pytest.mark.parametrize("path", sorted(ROOT.glob("examples/*.ipynb")) + sorted(ROOT.glob("notebooks/*.ipynb")),
                         ids=lambda path: path.stem)
def test_notebook_sources_are_clean_and_compile(path):
    notebook = json.loads(path.read_text())
    assert "widgets" not in notebook["metadata"]
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            assert cell["execution_count"] is None and not cell["outputs"]
            assert "execution" not in cell["metadata"]
            compile("".join(cell["source"]), cell["id"], "exec")
