# AtomFab Gym

Train agents to manipulate silicon in graphene with a simulated electron beam. AtomFab Gym 1.0.0 provides three Gymnasium environments for control and irradiation research.

| Gymnasium environment | What the agent sees | What it controls |
|---|---|---|
| **[STEM-v0](docs/stem-release.md)** · sim-to-real research | Target drawing, detector counts and instrument feedback | When to scan, where to irradiate, pulse duration and when to stop |
| **[Fabrication-v0](docs/custom-agents.md)** · fast prototyping | Exact site occupancy, connectivity, targets, budgets and legal actions | Silicon slot, neighboring carbon and exposure level |
| **[Irradiation-v0](docs/transition_rates.md)** · irradiation research | Registered sites, positions, beam exposure and event diagnostics | Neighbor focus and one to three dwell units at fixed normal incidence |

## Install

From the repository root with Python 3.11 or newer, run

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install .
```

All three defaults run on CPU with Gymnasium, NumPy and SciPy. Install extras only for the workflows you use.

```sh
python -m pip install ".[notebook]"          # Interactive examples and structure editor
python -m pip install ".[notebook,ppo]"      # Masked PPO with PyTorch
python -m pip install ".[physics]"           # Hybrid fabrication and Tersoff recoil dynamics
python -m pip install ".[reactive]"          # Optional GFN1-xTB recoil dynamics
```

## Control a simulated STEM

A reset provides the target and an empty detector. Each scan takes time, costs dose and can change the specimen. This example acquires an image and issues a fixed pulse at the center of the field. A policy would use the observations to choose its own aim.

```python
import gymnasium as gym
from atomfab_gym import STEMEnv, stem_config

with gym.make("atomfab_gym/STEM-v0", **stem_config("pair", split="train")) as env:
    obs, _ = env.reset(seed=24)
    obs, reward, done, truncated, info = env.step(STEMEnv.command(STEMEnv.SCAN))
    print(obs["image"].shape, info["incident_electrons"])
    if not (done or truncated) and obs["operation_mask"][STEMEnv.PULSE]:
        xy = env.action_space["xy_A"].high / 2
        dwell = min(0.8, float(obs["max_pulse_s"]))
        cmd = STEMEnv.command(STEMEnv.PULSE, xy_A=xy, dwell_s=dwell)
        obs, reward, done, truncated, info = env.step(cmd)
        print(obs["budget"], info["elapsed_s"])
```

Commands use instrument coordinates in Å and dwell in seconds with fixed normal incidence. Drift, optics, detector noise and competing reactions make the specimen only partially observable. Keep registration and policy memory in the agent. Reserve the simulator audit for retrospective evaluation.

The [training protocol](docs/stem-release.md) covers rewards, normalized actions, vector environments and held-out tasks. Reproduce a small validation panel from the checkout with

```sh
python examples/stem_release.py --task pair --split validation --repetitions 2 --output pair.json
```

**Transfer to hardware is unverified.** The [instrument model](docs/stem.md) uses isolated-Si evidence and uncalibrated scenarios for interacting Si and instrument uncertainty. Scenario frequencies do not estimate experimental prevalence. The package has no microscope interface.

## Prototype on a lattice

![A synthetic fabrication episode moving silicon onto a six-site ring](docs/fabrication.gif)

*In this seeded synthetic replay, greedy positioning and learned exposure complete a ring in four commands. Motion between recorded sites is interpolated.*

Supply sites on a periodic sheet of `4 * nx * ny` sites or use the [structure editor](notebooks/fabrication.ipynb). The target fixes the number of Si atoms. Random starts use legal reverse moves. For a fixed start, supply `initial` and set `manual=True`. Graph reachability alone cannot establish physical stability.

```python
from atomfab_gym import FabricationEnv, RunSettings, StructureDesign, decode_action
from atomfab_gym.agents.tabular_agent import Agent
from atomfab_gym.evaluation.policy import EvaluationPlan, evaluate

design = StructureDesign("Trimer", nx=2, ny=2, target=(2, 3, 12),
                         protected=(6,), sensitive=(3, 4))
settings = RunSettings(displacement=2, actions=18, exposure=32)
with FabricationEnv(design, settings) as env:
    policy = Agent.train(env, steps=1024, seed=17)
    obs, _ = env.reset(seed=42)
    action = policy(obs)
    assert obs["action_mask"][action]
    obs, reward, done, truncated, info = env.step(action)
    print(decode_action(action), info["event"], reward)

plan = EvaluationPlan(design, settings, episodes=12)
report = evaluate(plan, policy, seed=845319, baselines=("random", "greedy", "dose_aware"))
print(report["summaries"]["policy"])
```

The default `fast` model samples synthetic exchanges, misses and damage. Exposure levels 1–3 have no calibrated conversion to seconds. The [site API](docs/custom-agents.md) covers action encoding, masks and custom rewards via `reward_weights` or a read-only `RewardTransition` callback. [Paired evaluation](docs/evaluation.md) measures completion, accuracy, damage and costs independently of training reward.

## Study an irradiation event

Use the isolated-Si model to inspect the first event under a stationary beam. The default dwell unit is one second. Compare the predicted distribution with a seeded sample.

```python
import gymnasium as gym
from atomfab_gym import StructureDesign, encode_action

hop = StructureDesign("One hop", 4, 3, target=(32,), initial=(31,))
with gym.make("atomfab_gym/Irradiation-v0", design=hop, manual=True, beam_keV=60.) as env:
    obs, _ = env.reset(seed=971)
    action = encode_action(0, obs["neighbors"][31].tolist().index(32), 1)
    print(env.unwrapped.rate_report(action)["probabilities"])
    obs, reward, terminated, truncated, info = env.step(action)
    print(info["delivered_s"])
```

The default rate law applies to one substitutional Si at 55–60 keV. For a specific preparation, use [measured rates or quantum events](docs/transition_rates.md) or [simulate individual recoils](docs/quantum_events.md). A sampled collision alone cannot establish a stable exchange. Keep unresolved outcomes separate from misses.

## Notebooks

Open [the notebooks](notebooks/) from a checkout or extracted source distribution. All three run with the `notebook` extra on CPU. Start at the configuration cell and run the remaining cells in order.

```sh
python -m pip install -e ".[notebook]"
python -m jupyter lab notebooks/
```

| Notebook | Experiment |
|---|---|
| [STEM](notebooks/stem.ipynb) | Read detector counts, command a continuous beam, learn a dwell setting and evaluate on held-out conditions with imaging costs and damage bounds. |
| [Fabrication](notebooks/fabrication.ipynb) | Paint a target or choose trimer, hexagon, islands or UTK. Compare training rewards and controllers, then replay the paired trials. |
| [Irradiation](notebooks/irradiation.ipynb) | Compare scattering thresholds, sample competing events and inspect a GFN1-xTB recoil library with uncertainty bounds. |

For optional runs install `.[notebook,physics]` for hybrid JAX MD and live Tersoff recoil or `.[notebook,ppo]` for masked PPO. The [standalone Python scripts](examples/) reproduce benchmarks and calibration checks.

## Scientific references

[STEM model and evidence](docs/stem.md) · [Irradiation rates](docs/transition_rates.md) · [Recoil dynamics and event libraries](docs/quantum_events.md) · [Validation](docs/validation.md)

Original code is distributed under the [MIT License](LICENSE). The LAMMPS parameter tables retain their [upstream terms](licenses/NOTICES.txt).
