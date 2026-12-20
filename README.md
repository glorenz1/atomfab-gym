# AtomFab Gym

AtomFab Gym is an open-source Gymnasium environment for reinforcement learning and autonomous atomic fabrication using simulated electron-beam manipulation. It enables researchers to construct user-defined atomic structures, investigate beam-action policies and develop reward functions for efficient atomic manipulation.

![Synthetic graphene simulation showing four beam actions moving silicon onto the six sites of a hexagon](docs/fabrication.gif)

*In this [seeded synthetic episode](docs/history/validation.md#readme-replay), a controller with greedy positioning and learned exposure completes a silicon ring in four actions. The animation interpolates between recorded site exchanges.*

On a periodic graphene sheet, an agent selects a silicon dopant, a neighboring carbon and an exposure. It observes the resulting configuration and decides where to aim next. The same [Gymnasium interface](docs/transition_rates.md) supports fast synthetic benchmarks, a fitted isolated-Si model and [quantum event libraries](docs/history/quantum_events.md) that replay specific irradiation studies without evaluating forces at each step.

For sim-to-real research, [STEM-v0](docs/stem-release.md) makes the agent decide when to image, where to irradiate, how long to wait and when to stop. It receives detector counts. Scans cost dose and can change the specimen. The [instrument model](docs/stem.md) includes specimen motion, uncertain optics, competing reactions and detector feedback. Multi-Si scenarios are uncalibrated. There is no hardware access.

The [lattice calibration study](docs/stem-calibration.md) compares registration with archived images. Further experiments test [scan dose and image distortion](docs/stem-raster.md), [detector feedback](docs/stem-feedback.md), [recognition of carbon loss](docs/stem-loss.md) and [placing one Si without disturbing its neighbors](docs/stem-preservation.md).
The [endpoint study](docs/stem-endpoints.md) examines where a dopant lands after a finite pulse and whether a controller can distinguish adjacent silicon atoms. The [image review study](docs/stem-readout.md) tests how often controllers miss carbon loss during a scan.
The [scan timing study](docs/stem-timing.md) compares repeated rasters at equal incident dose and measures the cost of checking for changes during imaging.
The [specimen motion study](docs/stem-motion.md) tests lattice tracking on unfamiliar three-Si arrangements, including cases where extrapolating drift makes placement worse.

## Installation

AtomFab Gym **0.8.0** requires Python 3.11 or newer. From a checkout, run

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install .
```

The base installation needs only Gymnasium, NumPy and SciPy. Atomistic simulation and trajectory viewing install ASE through the physics or viewer extras. The notebook extra includes pandas, JupyterLab and the interactive editor. Choose the extras needed for your experiment.

```sh
python -m pip install ".[notebook]"          # Synthetic training and visualization
python -m pip install ".[notebook,ppo]"      # Optional masked PPO with PyTorch
python -m pip install ".[notebook,physics]"  # Hackathon and JAX MD research
python -m pip install ".[notebook,reactive]" # Physics plus tblite for GFN1-xTB
```

## Quick start

### Control from STEM images

The base install includes the [training and held-out panels](docs/stem-release.md). A reset gives a drawing and an empty detector. Acquire the first image explicitly.

```python
import gymnasium as gym
from atomfab_gym import STEMEnv, stem_config

with gym.make("atomfab_gym/STEM-v0", **stem_config("pair")) as instrument:
    obs, _ = instrument.reset(seed=24)
    obs, reward, terminated, truncated, receipt = instrument.step(STEMEnv.command(STEMEnv.SCAN))
    print(obs["image"].shape, obs["operation_mask"], receipt["incident_electrons"])
```

For a reproducible CPU check from the source tree, run
`python examples/stem_release.py --task pair --split validation --repetitions 2 --output /tmp/pair.json`.
Image interpretation and reference controllers are optional and run outside the simulator.

### Control from site configurations

```python
import gymnasium as gym
import atomfab_gym
from atomfab_gym import FabricationEnv, RunSettings, StructureDesign, decode_action

design = StructureDesign("Bent trimer", nx=2, ny=2, target=(2, 3, 12),
                         protected=(6,), sensitive=(3, 4))
settings = RunSettings(displacement=2, actions=18, exposure=32)

with gym.make("atomfab_gym/Fabrication-v0", design=design, settings=settings,
              render_mode="ansi") as env:
    env.action_space.seed(42)
    obs, info = env.reset(seed=17)
    while True:
        action = env.action_space.sample(mask=obs["action_mask"])
        obs, reward, terminated, truncated, info = env.step(action)
        print(decode_action(action), info["event"], reward)
        if terminated or truncated:
            break
    print(env.render())
```

`FabricationEnv(design, settings)` provides the same environment directly. Seed the policy or action space separately from the environment. Reset after either stopping flag. Use `render_mode="rgb_array"` for images.

## Creating custom atomic structures

A sheet has `4 * nx * ny` zero-based sites. The target determines the conserved silicon count. Draw connected clusters, separate islands, rings or lettering in the [interactive notebook](notebooks/interactive_fabrication.ipynb), or supply sites directly.

```python
from atomfab_gym import FabricationEnv, RunSettings, StructureDesign

pair = StructureDesign("Pair", 3, 3, target=(4, 5), initial=(3, 5))
islands = StructureDesign("Two islands", 3, 3, target=(4, 5, 24, 25),
                          protected=(8, 9), sensitive=(20, 21))
with FabricationEnv(pair, manual=True) as env:
    obs, info = env.reset(seed=3)  # Use the explicit initial sites.
with FabricationEnv(pair, RunSettings(displacement=3), targets=[pair, islands]) as env:
    obs, info = env.reset(seed=3)  # Sample a target and a start three hops away.
```

Randomized starts use legal reverse exchanges. Manual starts must admit a path within both budgets. Protected carbon stays fixed and sensitive sites use different rates. Graph reachability alone establishes neither experimental stability nor the probability of success.

## Actions and observations

For `K` reserved silicon slots the space is `Discrete(9 * K)`. Select a persistent Si slot, one of its three ordered neighbors and 1–3 synthetic exposure units. Import `encode_action(slot, neighbor, exposure)`, `decode_action(action)`, `legal_actions(obs)` and `silicon_sites(obs)` from `atomfab_gym`. The latter returns the current site of each Si in slot order. The mask allows detours that increase target distance.

All three site backends expose occupancy, targets, protected sites, atom IDs, connectivity, budgets and an action mask. The synthetic backends also provide proposal probabilities. For irradiation, use `rate_report` where available. Explicit recoil dynamics require repeated trials. See the [public interface](docs/custom-agents.md) for shapes, units and stopping rules.

## Custom reward functions

Pass `reward_weights=StructureRewards(exposure=0.2, action=0.05)` to tune the original objective. Alternatively supply a callback returning a number or named signed components. The environment sums the components and records them in `info["reward_terms"]`.

```python
from atomfab_gym import FabricationEnv, RewardTransition, StructureRewards

def objective(t: RewardTransition):
    return {"success": 10.0 * t.info["success"],
            "exposure": -0.1 * t.info["step_exposure"],
            "damage": -4.0 * (t.info["event"] == "damage")}

with FabricationEnv(design, settings, reward_fn=objective) as env:
    obs, _ = env.reset(seed=17)
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample(mask=obs["action_mask"]))
```

Callbacks receive read-only snapshots after the simulator has resolved the action. [Reward examples](docs/custom-agents.md#reward-functions) include sparse feedback, geometry and a Gymnasium wrapper.

## Training autonomous agents

The environment supports tabular learning, masked neural policies, graph models, planning and custom controllers. This example learns all three beam decisions through the public API.

```python
from atomfab_gym.agents.tabular_agent import Agent
from atomfab_gym.agents.reference import ExposureAgent

with FabricationEnv(design, settings) as env:
    policy = Agent.train(env, steps=1024, seed=17)
    hybrid = ExposureAgent.train(env, steps=1024, seed=17)
```

The Q table learns complete commands for a fixed target. Its key contains Si sites in slot order and omits remaining budgets. Unseen configurations use the first legal command. Coverage can drop sharply as the number of dopants grows. The hybrid uses greedy spatial control and learns immediate rewards for exposure levels on ordinary and sensitive sites. Both support `save(path)` and class-level `load(path)` for JSON checkpoints. For variable targets, condition the policy on target occupancy and reserve enough silicon slots for the largest drawing.

## Evaluation metrics

```python
from atomfab_gym.evaluation.policy import EvaluationPlan, evaluate

plan = EvaluationPlan(design, settings, episodes=12)
report = evaluate(plan, policy, seed=845319, comparators={"exposure": hybrid},
                  baselines=("random", "greedy", "dose_aware"))
print(report["summaries"]["policy"])
```

The evaluator pairs starts, budgets, transition laws and stochastic streams. It measures target accuracy, exact completion, matching distance, damage, exposure, action count, efficiency, computational time and reliability independently of training reward. Use `comparators={"another policy": other_policy}` to compare your own agents. [Metric definitions and replay](docs/evaluation.md)

**Evaluation change in 0.7.1.** Every attempt counts toward cost and runtime. Failed attempts receive zero credit in all-attempt efficiency. Savings compare only paired successes. Reports give damage bounds when a trial ends without a known outcome. See [which attempts count](docs/evaluation.md#which-attempts-count) before comparing earlier reports.

## Example notebooks

Run `python -m jupyter lab examples/trimer.ipynb` after installing the notebook extra. Examples train from scratch, display the structure, evaluate paired trials and show an interactive replay. They store generated artifacts in temporary directories outside the checkout.

| Notebook | Experiment |
|---|---|
| [Bent trimer](examples/trimer.ipynb) | Compare distance-shaped and completion-only Q-learning with the same task, seed and interaction count. |
| [Hexagon](examples/hexagon.ipynb) | Compare full beam-action learning with an exposure learner using greedy spatial decisions. |
| [Islands](examples/islands.ipynb) | Trace coordinated decisions across disconnected pairs and compare planners. |
| [UTK lettering](examples/utk.ipynb) | Compare masked PPO, learned exposure, greedy control and planning for 50 Si atoms. Install `".[notebook,ppo]"`. |

## Hackathon

The [AtomFab hackathon](hackathon/) uses `FabricationEnv(..., backend="hybrid")` for training, evaluation and submission replay. Install `.[notebook,physics]` and open the [starter notebook](hackathon/starter.ipynb) to design a structure, train an agent and compare it against reference controllers. JAX MD propagates a proposed swap for 1 fs, then the simulator checks the sites and bonds. Exchange proposals and damage use synthetic probabilities.

## Simulation backends and scientific limitations

Choose the clock with `gym.make("atomfab_gym/Fabrication-v0", backend=...)`. The three choices share site observations, action encoding and the Gymnasium step interface.

| Backend | Source of transitions | Exposure |
|---|---|---|
| `"fast"` (default) | Synthetic benchmark | Abstract units |
| `"hybrid"` | Same proposals with a short JAX MD check | Abstract units |
| `"irradiation"` | Isolated-Si fit, an explicit recoil model, a quantum event library or a measured first-event table | Requested dwell units and actual beam-on seconds |

For a fixed normal probe, inspect the rates before stepping.

```python
import gymnasium as gym
from atomfab_gym import StructureDesign, encode_action

design = StructureDesign("one Si", 4, 3, target=(31,), initial=(32,))
with gym.make("atomfab_gym/Fabrication-v0", backend="irradiation",
              design=design, manual=True, beam_keV=60.) as env:
    obs, _ = env.reset(seed=971)
    command = encode_action(0, 1, 3)
    print(env.unwrapped.rate_report(command))
    obs, reward, terminated, truncated, info = env.step(command)
    print(info["outcome_status"], info["event"], info["delivered_s"])
```

The original `Irradiation-v0` ID still works. This example uses fitted thresholds for the three carbons around **one** substitutional Si. The fit has no validated joint confidence interval. See [rate limits, sensitivity and new measurements](docs/transition_rates.md) and the [recoil validation](docs/history/irradiation.md). Quantitative rates for interacting Si remain unestablished.

**An unresolved irradiation is a censored observation.** Keep its delivered dose and report it separately from misses. The [quantum libraries](docs/history/quantum_events.md) replay calculations for specific preparations. The [measurement interface](docs/transition_rates.md) accepts counts from a matching experiment. No general experimentally calibrated transition table ships with the package. Synthetic exposure has no validated conversion to fabrication time.

The [beam physics notebook](notebooks/beam_physics.ipynb) explores electron-impact MD under fixed normal incidence. The [atomistic guide](notebooks/graphene_environment_guide.ipynb) traces rate sampling and product verification. Other backends include distance priors, literature rates, guided MD, hybrid atomistic models and experimental model interfaces. Each has its own applicability checks. Isolated-dopant evidence does not establish transfer to interacting silicon structures. [Scientific models and limitations](docs/scientific-backends.md)

## Documentation and license

- [Public API and training](docs/custom-agents.md) · [Independent evaluation](docs/evaluation.md)
- [Migration from fabrication_gym](docs/package-migration.md) · [Regression results](docs/validation.md) · [Large structures](docs/history/large-structure-validation.md)

Original code is distributed under the [MIT License](LICENSE). The two LAMMPS parameter tables and adapted Putting Dune rate formulas retain their upstream terms. See the [third-party notices](licenses/NOTICES.txt).
