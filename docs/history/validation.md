# Archived CPU validation and reproducibility

These measurements describe earlier revisions through `b84c76c`. See [current checks](../validation.md) for the present environment and packaging.

**Historical metrics through 0.7.0.** Completion counts all attempts. Resource and damage means used valid trials, efficiency used completed builds, and savings could include unfinished pairs. The tables retain those original definitions. See [the 0.7.1 comparison rules](../evaluation.md#which-attempts-count) before combining results across versions.

## AtomFab Gym 0.7.0

The full CPU suite passed **303 tests in 223.03 seconds** on Python 3.11.5 with no skips or failures. Gymnasium issued 76 warnings about space bounds, normalization and checking wrapped environments.

### Interface and reproducibility

* **Gymnasium.** The fast, hybrid and irradiation site backends passed `check_env` and rendered ANSI and RGB frames. Seeded reset and step checks covered all 13 `AtomicFabrication-v0` modes, four `ContinuousControl-v0` tasks and the explicit Tersoff recoil path. The distance prior used `distance_formula_v1`. The experimental interface and collision surrogate correctly abstained on unsupported inputs.
* **Trajectory parity.** The six seeded comparisons below matched the archived [0.7.0.dev0 revision](https://github.com/glorenz1/atomfab-gym/tree/f996effb3582955638eaa59fdd6f22e113ee4b56) across all 688 steps. The comparison covers observations, rewards, stopping flags, events and costs. New status and timestamp fields are additional diagnostics.
* **Censoring.** Regression cases distinguish unmeasured foci, unknown collisions, rejected products and numerical failures from verified no-change outcomes. A vectorized measurement test checks the damage validity mask. The interval checks below use artificial measurement counts and existing calculations. They test accounting and numerical consistency. They cannot establish physical calibration.
* **Installation.** All six README Python examples ran in a fresh base installation without JAX, PyTorch or tblite. The [starter instructions](../../hackathon/README.md#installation) were tested separately with only the notebook and physics extras. JupyterLab served the 52-cell notebook.
* **Starter.** Two CPU executions including archive extraction and replay took 84.5 and 122.6 seconds on a shared host. All 96 evaluation episodes had identical action frames. Each exported submission reproduced all 48 learned trajectories. A separate kernel check exercised selection, start generation, validation, saving, loading and a hybrid action on all five presets. Optional beam sweeps and reference calculations stayed off.

## Unified fabrication and first-event rates

The [rate and measurement guide](../transition_rates.md) describes the supported preparations and the sensitivity experiment. The reference for this comparison is [467fc11](https://github.com/glorenz1/atomfab-gym/tree/467fc11fd1b2597d650346d841e53b97d401c2f9). No new force calculations enter the event libraries.

The 0.7.0.dev0 CPU suite passed **300 tests in 202.45 seconds** on Python 3.11.5, including the edited-policy starter notebook and checkpoint replay. The 76 warnings concerned Gymnasium space bounds, normalization and wrapper checks. Use `python -m pytest -q` with the test, notebook and PPO extras.

Using the same 4 × 3 one-hop target, compare seeded resets and identical legal commands until termination or truncation. The two versions agreed across **688 steps** on observation bytes, rewards, end flags, event labels, matching distance, exposure and delivered time. The check covered 208 fast, 40 hybrid, 290 isolated, 50 GFN1 single, 50 GFN1 pair and 50 DFTB pair steps. The hybrid case used ten seeds and the others used fifty each.

The new regression checks cover both Gymnasium entry points, a real archived exchange, the two possible owners of a shared carbon, unsupported commands, missing branch records, ambiguous changes, zero counts and public mask isolation. The measurement fixtures are artificial software tests. Additional numerical checks covered 15,219 assignments of ambiguous counts and 48 foci × four widths × four dwells in each of four controlled libraries. The fifth library, isolated DFTB, still fails its unforced control.

On a shared CPU host, two runs of seven 250-call batches gave median process times of 629–637 µs for a reset and one cached GFN1 single command. A probability query took 53–54 µs. Adding conditional bounds brought the query to 565–576 µs. The bounds are computed only on request. These checks use a small repeated preparation and do not include the offline cost of building a library.

## Irradiation study

The [model audit and validation](irradiation.md) includes fixed-command kinetics, comparisons with measurements and published DFT mechanisms, two classical potentials, the archived tight-binding collision, controls, integration and thermal convergence, and 48- and 192-atom specimens. The reference at `28e3492` passed 262 CPU tests in 223.32 seconds. The 0.7.0.dev0 working tree passed **276 tests in 252.16 seconds** with 76 warnings. The wheel passed dependency checks and the documented irradiation examples in separate Python 3.11 base and physics installations outside the repository. The base workflow loaded no JAX, JAX MD, PyTorch or tblite.

The site benchmark retains its synthetic outcomes. Physical evidence and limitations are reported separately for `isolated_c12_v1` and `screened_recoil_v1`.

## Hybrid hackathon starter

Two CPU runs of the [starter](../../hackathon/starter.ipynb) with the default 3 × 2 trimer, training seed 17 and evaluation seed 845319 produced identical action frames for all 96 evaluation trajectories. The three fits ran 1,536 commands each. JAX MD verified 1,129 swaps for the shaped learner, 931 for the sparse learner and 1,164 for the exposure learner. The evaluation panel included 377 accepted swaps. Each accepted swap recorded 1 fs of integration.

The extracted archive reproduced all 48 learned trajectories in a separate Python process. The edited-policy regression independently replayed both Q learners, the exposure learner and three baselines. These checks cover simulator use and reproducibility. The synthetic proposal rates and short MD window do not establish experimental feasibility.

## AtomFab Gym 0.6.3

Local checks used the 0.6.3 checkout at `f809ded` with the policy fix applied, on Linux with Python 3.11.5, NumPy 2.4.6, SciPy 1.17.1, ASE 3.30.0 and Gymnasium 1.4.0. The regression environment included JAX 0.8.3, JAX MD 0.2.29, CPU PyTorch 2.15.0 and sb3-contrib 2.9.2.

The full CPU suite passed **260 tests in 147.10 seconds** with no failures or skips, including the modified-policy regression and the optional masked PPO round trip. Gymnasium issued 74 warnings about space bounds, normalization and checking wrapped environments. The [workflow](../../.github/workflows/ci.yml) passed actionlint 1.7.9 locally.

### Historical fast starter notebook

These results predate the hybrid JAX MD requirement. The [current hackathon example](../../hackathon/README.md#example-run) uses the hybrid backend and a larger trimer sheet.

The [starter](../../hackathon/starter.ipynb) ran in a separate, fresh environment with only `.[notebook]` installed. It had pandas 3.1.2, nbclient 0.11.0 and JupyterLab 4.6.7. JAX, JAX MD, PyTorch, sb3-contrib and tblite were absent. All three optional physics switches stayed off.

Each preset ran all 26 code cells with a fresh kernel, the interactive designer enabled, 1,536 commands per fit, training seed 17 and evaluation seed 845319. Times include kernel startup, training, paired evaluation, plots, export, in-notebook reload and kernel shutdown. They exclude installation and a separate check of the downloaded ZIP. Each time is one local measurement.

| Preset | Time | Distinct starts | Shaped Q | Sparse Q | Learned exposure | Random | Greedy | Dose-aware |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `trimer` | 8.66 s | 10 | 9 | 3 | 12 | 2 | 14 | 13 |
| `hexagon` | 8.83 s | 16 | 0 | 0 | 9 | 0 | 14 | 12 |
| `islands` | 8.52 s | 15 | 0 | 0 | 10 | 0 | 15 | 15 |
| `double_ring` | 10.89 s | 16 | 0 | 0 | 13 | 0 | 15 | 13 |
| `periodic_trimer` | 8.10 s | 8 | 14 | 6 | 12 | 1 | 15 | 13 |

Controller columns count exact completions out of **16 paired trials** per preset. All trials were valid. The two Q learners had no exact completions on three presets. On `double_ring`, every shaped Q decision encountered a silicon layout absent from training. The starter falls back to its first legal command on unseen layouts. These single-seed results depend on target geometry, displacement, budgets and rate table.

### Reproducibility checks

- Changing `policy()` to choose the next legal command exposed the original bug on the first sparse action. The old export verified its own incorrect behavior. The regression now independently reconstructs the edit from each Q checkpoint and checks both trajectories alongside unmodified exposure and reference controllers.
- With the default policy, the pre-fix and updated trimer runs produced identical checkpoint contents, target, evaluation plan, 96 trajectories and non-timing episode metrics.
- Each of the five downloaded ZIPs contained the design, training configuration, evaluation plan, reports, policy source and three checkpoints. Running `fabrication_policy.py` in each extracted directory reproduced 48 learned trajectories per preset, 240 total. A separate replay including the three baselines matched all 480 recorded action sequences, frames and non-timing episode metrics.

### README replay

The [animation](../fabrication.gif) shows episode 10 of the `hexagon` preset under `exposure`, which combines greedy positioning with learned dose. To inspect it, run that preset with the settings above and select the controller and episode in the replay. In `report.json` the entry is `runs["exposure"][9]` with episode seed `5420559675557419481`.

The recorded commands 14, 32, 38 and 47 moved silicon from sites 24 to 23, 41 to 40, 53 to 38 and 56 to 39. Replaying the checkpoint in `FabricationEnv` verified these exchanges and the total of 12 synthetic exposure units. The GIF uses a cropped lattice projection and interpolates between discrete states for clarity. The intermediate motion and playback speed have no physical time or trajectory interpretation.

## Historical validation for the 0.6.0 migration

The reference tree was the clean local commit `a5ac89b8121d1bc3d6c57df010a6fc13a10ca85e`. The baseline ran before the package move. The comparison used Linux on CPU, Python 3.11.5, NumPy 2.4.6, SciPy 1.17.1, ASE 3.30.0 and Gymnasium 1.4.0. The extended environment used JAX 0.8.3, JAX MD 0.2.29, CPU PyTorch 2.15.0 and sb3-contrib 2.9.2.

| Check | Result |
|---|---|
| Original suite | 249 passed, 74 warnings |
| AtomFab Gym 0.6.0 | 252 passed, 74 warnings. The 243 retained cases passed after namespace, API and notebook renames, alongside nine new regressions. |
| External application | 7 passed. Six scoring cases moved intact. The vacancy-product test runs in both projects so the Gym checks structure and replay and the application also verifies the score. |
| Gymnasium | Registered and direct trajectories matched. The environment checker exercised seeded resets, space membership, stepping, close and both rendering modes. |
| Base wheel | Installed outside the repository in a fresh Python 3.11 environment. Trained on fixed and varying targets, rendered, evaluated and wrote offline reports with JAX, JAX MD, PyTorch and sb3-contrib absent. |
| Installation data | Verified both potential files byte for byte. Compared all JSON inputs to the reference after updating the compact catalog version and two source paths. |
| Notebooks | Executed all four examples, the interactive fabrication editor, the atomistic guide and beam physics in separate working directories. The three smaller examples and editor ran without the optional physics and PPO stacks. |
| Independent report audit | Reconstructed graph distances, occupancy, action and exposure ledgers, event counts, efficiencies, reliability, timing bounds and paired starts for 216 episode records in six reports. All six offline HTML replays passed controller selection, episode selection, playback and scrubbing in Chromium. |

### Historical replay

The trimer Q-table refit reproduced SHA-256 `142687b1db0a535da8e2d796a9fe950c40d3675b85231ec040df37be2081f4e0`. All 168 original example episode records matched the archived frames and non-timing metrics. The new trimer and ring comparisons added 18 records, and the interactive notebook produced 30.

Separately, reloading the reference checkpoints reproduced all 414 controller episode records from 12 frozen reports, including the four larger PPO policies. This count overlaps the example checks. Comparisons normalized renamed JSON fields and excluded wall times.

Eight before-and-after fingerprints matched. They cover greedy trimer and 50-Si UTK episodes at seeds 7, 31 and 1729, plus fast research and impact-MD steps at seed 42. A two-Si archived full-observation benchmark checkpoint from the original tree resumed with the same next observation, reward and stopping flags. Its action receipt differed only in the renamed reward profile. The hashes include observation array bytes, commands, rewards, event labels and stopping flags, with atomistic trajectory coordinates for the research cases. The CPU impact scan again produced 0 verified exchanges in 87 classifiable dwells, 61 unknown exchange outcomes and 54 persistent damage events in 148 simulated exposures. These counts describe the model and its finite verification window.

### Training objective comparison

The [trimer notebook](../../examples/trimer.ipynb) trained each tabular agent with seed 17 for 1,024 interactions. The common evaluation seed was 845319. Each of the 12 trials began two matching hops away and allowed 18 actions and 32 exposure units.

| Objective | Exact builds | Mean accuracy | Mean final hops | Damage events | Mean actions | Mean exposure |
|---|---:|---:|---:|---:|---:|---:|
| Default shaped | 10/12 | 88.9% | 0.92 | 0 | 6.42 | 7.58 |
| Completion only | 1/12 | 50.0% | 2.08 | 4 | 11.92 | 13.08 |

This is a single fit per objective on one small task. Across 25 separate seeds, replaying identical commands under the default reward, different weights and a custom callback gave identical observations, events, budgets, displacements and stopping flags. Training can change an agent's actions. Evaluation uses the same [metrics](../evaluation.md) for all agents.

### Performance

The original and migrated fast environments ran in alternating order on the same pinned CPU with single-threaded numerical libraries. After warming up, each design used 100 paired reset seeds and up to 18 first-legal commands per episode. The table reports median reset and median per-episode median step times in microseconds. Timings include the new default diagnostics. The table excludes policy selection and user callbacks.

| Design | Reset before | Reset after | Step before | Step after |
|---|---:|---:|---:|---:|
| Trimer, 16 sites | 814.8 | 817.6 | 177.2 | 183.1 |
| UTK, 624 sites | 4765.7 | 4760.0 | 247.6 | 252.2 |

On this run reset times changed by less than 1%. Steps took approximately 3.3% longer on the trimer and 1.9% longer on UTK. These are local measurements. Custom callbacks incur additional snapshot copies and user computation.


## Matched irradiation scan and selected recoil (0.6.2)

The [beam physics notebook](../../notebooks/beam_physics.ipynb) retains the matched preparation, extended sweeps and prescribed-recoil controls. Set `RUN_IMPACT` and `RUN_SWEEPS` to reproduce the small panel. The higher-count panel uses `FOCUSED_REPEATS = 32`. For the conditional force comparison enable `RUN_REFERENCE`.

In the **archived physics validation run** (Gym 0.6.2, 45 distinct settings × 4 draws), 122 dwells were classifiable for exchange, 58 lost intact topology, and 56 met the independent persistent-damage test. No frame in that run registered the selected reciprocal swap. These counts describe different settings sharing trial seeds. Use pointwise intervals for each setting.

1. **Sampling.** Of 415 retained collisions, 156 were on the selected C, spread across only 55 dwells. Just 21 dwells contained a single hit on that C and no other hit. At 60 keV the largest kinetic change on the first hit to this C was 11.60 eV. The archived selected recoil had a different initial velocity and 14.56 eV of work. That value is one observation, **not a threshold**.
2. **Timing.** The simulator samples a schedule from the initial slab and compresses all retained collisions into the impact window. Later impulses can act on already moving nuclei. Large cumulative damage or high single-step work under repeated hits may reflect this approximation. The 48 fs impact period and 16 fs hold can also end before topology recovers.
3. **Coverage.** The higher-count check varied position, energy, current, dwell and width at 15 settings with 32 draws per point. No verified exchange was seen in the classifiable subset. At the centered baseline this was 0/18 (95% Wilson interval 0–17.6%, 14 unknown). At 16 ms all 32 pair outcomes were unresolved. Persistent damage differed, for example 1/32 at 1 ms (0.6–15.7%, 0 unknown) and 29/32 at 8 ms (75.8–96.8%, 0 unknown). These studies diagnose sampling and model sensitivity. They cannot rank exchange efficacy.

**Selected-collision reference.** This separate test replays one previously recorded impulse on C 32 adjacent to Si 31 in a different prepared 48-atom sheet. The original electron was sampled along +z. Only the initial microstate and nuclear momentum transfer enter the replay. Controls omit the impulse. Product sites are determined by integration and structural checks. In the archived GFN1-xTB trajectory the sites first appeared swapped at 58 fs, but intact topology held continuously in recorded frames only from 110 fs to 160 fs. A 64 fs observation would have been inconclusive.

The reference uses identical inputs, a 1 fs step and a 144 fs response plus 16 fs hold. GFN1-xTB can take minutes. The selected event is a conditional mechanism check. Never add it to the stochastic counts or present it as experimental evidence.

With these fixed inputs, GFN1-xTB reproduced the verified exchange. Tersoff and Erhart–Albe both returned the pair to its initial sites. This is evidence of sensitivity to the force provider on one preparation. It does not identify a single cause for the null scan or validate the rate of any provider.
