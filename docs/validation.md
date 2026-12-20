# Validation and reproducibility

## 0.8.0 · STEM training release

The [release guide](stem-release.md) defines the interface, split membership,
uncertainty assumptions, reference measurements and reproduction commands.
These are local CPU results for the 0.8.0 source snapshot. The previous
published checkout does not contain the complete STEM work.

* The full suite passed **693 tests in 201.54 s** under Python 3.11.5.
  The 86 Gymnasium warnings concerned space bounds, action normalization,
  wrappers and alternative render modes. There were no skipped tests.
  This includes the edited-policy notebook regression. The historical
  unedited notebook measurements below are separate.
* An isolated base installation from the wheel passed the dependency check,
  packaged-data, registration, README, CLI and STEM benchmark checks without
  JAX, ASE, PyTorch or tblite. The reference stack used Gymnasium 1.4.0,
  NumPy 2.4.6 and SciPy 1.17.1. The full suite used the optional test stack.
* The source and installed package agreed on **1,536/1,536** episodes across
  24 task, split and acquisition combinations. JSON reports matched after
  removing only the two wall times, including every observation and event
  digest. The installed simulator averaged 30.9 raster and 54.9 preview
  commands/s for this mix. The two acquisition modes are distinct experiments.
* The wheel reproduced **6,752** rows from earlier local STEM studies
  byte for byte. These checks preserve the original response, parked
  feedback, post-loss and spectator-preservation results. They establish
  software continuity. No experimental calibration follows from replay.

Run these commands from source to regenerate the historical subsets for
comparison with the release archive. Use one numerical thread as below.

```sh
out=$(mktemp -d)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python examples/stem_benchmark.py --episodes 256 --seed 724900 --output "$out/installed-original.csv"
python examples/stem_feedback.py --case single --case shared --case triple --episodes 256 --seed 308700 --output "$out/installed-feedback.csv"
python examples/stem_loss.py --case single --episodes 24 --seed 637410 --output "$out/installed-loss.csv"
python examples/stem_preservation.py --case detour --episodes 32 --output "$out/installed-preserve.csv"
```

## 0.7.1 · historical results

AtomFab Gym 0.7.1 corrects [evaluation denominators](evaluation.md#which-attempts-count), protected-site distances and cache retention. ASE moved to the optional physics and viewer installations. Guides and notebooks ship in the source distribution and remain available in the checkout. The wheel retains runtime data and license notices.

Local CPU checks used Python 3.11.5 and the 0.7.0 reference at `b84c76c`. The [historical record](history/validation.md) preserves earlier versions, benchmark timings, the README replay and the selected-recoil study.

## Reproduce the checks

From the checkout in a fresh Python 3.11 environment, run the full suite and the unedited [starter](../hackathon/starter.ipynb).

```sh
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[test,notebook,ppo]"
python -m pip check
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q
python tests/test_starter.py
```

The [CI workflow](../.github/workflows/ci.yml) also builds the wheel and installs it outside the checkout in a separate environment. It verifies the installed module path, resources, registrations, README examples and command-line entry points. The starter job uses only `.[notebook,physics]`. To repeat the isolated wheel check locally, run the wheel job's commands in a shell with `GITHUB_WORKSPACE="$PWD"` and `RUNNER_TEMP=$(mktemp -d)` set to the checkout and an empty directory.

## What was verified

The full suite passed **312 tests in 314.48 seconds** with no skips or failures. Gymnasium issued 76 warnings about observation bounds, action normalization and checking wrapped environments.

* **Gymnasium.** Fast, hybrid and irradiation passed `check_env` and ANSI and RGB rendering. Seeded reset and step checks covered all 13 atomistic modes, four continuous tasks and explicit Tersoff recoil. An unsupported outcome is a valid response outside a model's domain.
* **Seeded replay.** All 688 steps matched the reference across fast (208), hybrid (40), isolated irradiation (290) and three archived quantum libraries (50 each). The comparison included observations, rewards, event labels, matching distances, exposure, delivered seconds and stop flags. Irradiation now returns defined distances as floats for mixed vector batches. The comparison verified exact integer hop values before hashing. Those fixtures have no protected sites. A four-hop test checks a detour around a protected site on all three backends. A terminal spill test verifies an undefined distance in scalar and mixed vector environments. A snapshot saved before cleanup resumed with the corrected detour.
* **Wheel.** All six README examples ran in a fresh base installation without ASE, JAX, PyTorch or tblite. Measurement interval checks enumerated 15,219 possible assignments. All four archived quantum libraries passed bounds checks across the 48 foci and four dwell and width values. In a separate wheel installation with the viewer and multislice extras, an abTEM smoke test returned finite, nonnegative flux at all 48 sites.
* **Lifetime.** With two resets per environment followed by close and garbage collection, weak references found zero retained environments in both panels (300 isolated, 20 quantum) and zero retained quantum libraries. The previous revision retained 300, 16 and 20 respectively.
* **Evaluation.** Tests cover controller errors, unstable structures and incomplete builds. Independently recomputing cost, damage bounds, all-attempt efficiency and paired savings from the archived [trimer run](../hackathon/README.md#example-run) matched the new summaries. The shaped learner shared 3 completed trials with the sparse learner and 0 with random. Savings against random are undefined. See [which attempts count](evaluation.md#which-attempts-count) before comparing reports across revisions.
* **Notebooks.** All four examples and three research notebooks ran from clean kernels. The default hybrid starter took 143 seconds on a shared CPU host, including export verification. It reproduced all 96 historical trials including every action frame and non-timing episode metric. The download reloaded the three checkpoints and replayed 48 learned trajectories. All five presets passed an editor, save/load and legal-step check. Headless Chromium exercised all 679 frames, controller and episode changes and play/pause for both current and historical report data.
* **Physical limits.** The [matched scan](../notebooks/beam_physics.ipynb) with 45 commands and four paired draws reproduced zero verified exchanges among 122 classifiable dwells, 58 unknown exchange outcomes and 56 independently classified persistent damage events. The panel mixes commands and does not establish a common exchange probability. See [rate applicability and measurements](transition_rates.md).
* **Prescribed recoil.** Replaying the selected C32 impulse with GFN1-xTB reproduced the verified Si31–C32 swap. The zero-impulse control and both Tersoff and Erhart–Albe runs returned the original site assignments. This comparison tests one microstate and does not contribute to the stochastic counts. See the [matched study](history/validation.md#matched-irradiation-scan-and-selected-recoil-062).
