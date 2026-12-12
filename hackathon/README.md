# AtomFab hackathon

Train an autonomous agent to build a silicon structure of your own design in graphene. Aim for reliable, accurate fabrication while minimizing beam exposure, unnecessary actions and structural damage. Choose your target, reward function and learning algorithm.

Use [starter.ipynb](starter.ipynb) for the entire challenge. **Run All Cells** trains the agents on a small target, compares them on the same trials, displays an interactive replay and creates your submission archive.

## Installation

Use a fresh Python 3.11 environment. Run these commands in a terminal.

```sh
git clone https://github.com/glorenz1/atomfab-gym.git
cd atomfab-gym
python -m pip install -e ".[notebook]"
python -m jupyter lab hackathon/starter.ipynb
```

If you already have the repository, run the last two commands from its root. The notebook extra includes pandas, JupyterLab, plotting libraries and widgets. Both starter agents run on a CPU without JAX, JAX MD, PyTorch or tblite.

## Getting started

Run the defaults once, then change one of the three **EDIT** cells. Use **Run Selected Cell and All Below** from your change. Expand folded code with the ellipsis if you want to inspect it.

1. **Target, section 3.** Choose a preset or draw your own. Hover for site IDs. **Generate start** fixes a training layout and **Clear start** restores randomized starts. Set your budgets, click **Validate**, then run from the cell *below* the editor. Rerunning the editor resets your drawing. To work entirely in code, set `USE_DESIGNER = False`.
2. **Reward, section 5.** Change the weights or replace `shaped`. Compare it with the sparse completion reward using the same training and evaluation seeds.
3. **Agent, section 6.** Change `train_agent` or `policy`. The starter learns the silicon atom, neighboring carbon and exposure together. The `exposure` comparison learns only the dose and uses greedy positioning.

Section 2 controls training steps, trial count and seeds. Expand its folded cell for Q-learning parameters, `TRAIN_SEEDS`, the graph planner and `EVAL_MANUAL`. Manual evaluation requires a fixed initial layout. Evaluation otherwise samples starts independently of your training layout.

In sections 7–8, inspect a failure and compare the same episode under a different controller. Download **fabrication.zip** in section 9 before closing the kernel. Static previews may omit widgets and downloads.

## Example run

The default bent trimer uses 1,536 interactions per fit, training seed 17 and evaluation seed 845319. The 16 paired trials included 10 distinct starts. In the first trial, the shaped Q learner moved one silicon atom twice while the other two stayed at sites 2 and 12.

```text
Occupied sites    [2, 11, 12]  →  [2, 4, 12]  →  [2, 3, 12]
Exposure used          0               2              4
                     Start          Exchange        Target
```

| Controller | Exact builds | Mean accuracy | Trials with damage | Mean exposure | Mean actions |
|---|---:|---:|---:|---:|---:|
| Shaped Q learner | 9/16 | 77.1% | 6/16 | 7.75 | 4.25 |
| Sparse Q learner | 3/16 | 52.1% | 3/16 | 13.81 | 13.56 |
| Learned exposure | 12/16 | 89.6% | 4/16 | 5.94 | 2.06 |
| Random | 2/16 | 56.3% | 11/16 | 11.06 | 5.56 |
| Greedy | 14/16 | 93.8% | 2/16 | 5.75 | 5.75 |
| Dose-aware | 13/16 | 91.7% | 3/16 | 5.88 | 2.94 |

Greedy completed the most builds in this small sample. The shaped learner finished more often than the sparse learner but caused damage in twice as many trials. These figures describe one synthetic task and seed pair. Compare policies on the same target, difficulty, rates and budgets.

## Expected submission

Submit your **fabrication.zip** and a short explanation of your target, starting difficulty, reward, policy and findings. Include the number of training steps, seeds, evaluation episodes and distinct starts. Report completion, accuracy, damage, exposure and action counts alongside the baselines. Explain a failure or limitation. Use fresh evaluation scenarios after tuning.

The archive contains your structure, training configuration, evaluation plan and results, reward and policy source, checkpoints and offline replay. If you replace the starter learner, include the dependencies and loading code for your model. Verify your own submission by extracting the archive, opening `report.html` and running `python fabrication_policy.py` in the extracted folder with the same environment. This checks that the reloaded policies reproduce the recorded trajectories.

## Optional extensions

Install any additional dependencies in the same environment from the repository root, then restart the kernel.

```sh
python -m pip install -e ".[notebook,ppo]"       # Masked PPO
python -m pip install -e ".[notebook,physics]"   # Section 10 beam physics and MD
python -m pip install tblite==0.8.0               # GFN1-xTB reference only
```

Expand section 10 and enable `RUN_IMPACT` for the isolated-silicon investigations. Add `RUN_SWEEPS` for parameter scans or `RUN_REFERENCE` for prescribed impulses and zero-impulse controls. These investigations are optional. Synthetic exposure has no physical time conversion, and graph reachability alone cannot establish experimental stability. See [simulation models and limitations](../docs/scientific-backends.md).
