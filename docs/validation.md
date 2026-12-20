# AtomFab Gym 1.0.0 validation

## What changed

The release has three registrations. Use the `atomfab_gym/` namespace with the IDs below.

- **STEM-v0** retains detector observations, time-dependent drift, dose, imaging, feedback and hidden reaction dynamics. Perception and reference controllers run separately. The unused aim-grid setting is gone.
- **Fabrication-v0** uses `fast` or `hybrid`. The environment now handles the episode directly. Both backends use the same graph, actions, masks, budgets and reward interface. Hybrid retains native JAX MD with the Tersoff check and rollback.
- **Irradiation-v0** is the research interface for competing rates, quantum event libraries and explicit recoil dynamics. Electron scattering, GFN1-xTB, both parameter tables and structural verification remain available. See [model applicability](transition_rates.md) and [quantum evidence](quantum_events.md).

This is a breaking release. Removed paths include the general atomistic and continuous-control environments, single-dopant task stack, external simulator bridge, surrogate and endpoint adapters, guided and direct-force actuation, and independent and interacting hybrid research modes. The release drops their configuration, task files, studies, viewers and tests. It also removes the old benchmark CLI and offline fitting prototypes. Use `atomfab-evaluate` for fabrication. Regenerate [plans and reports](evaluation.md) with the explicit backend and manual-start fields. Obsolete `level` and `observed_exchanges` diagnostics are gone.

## Regression evidence

The comparison used the local 0.8.0 working tree immediately before the release cleanup, including its earlier removal of the external simulator runtime. Both builds ran on Linux with CPython 3.11.5 and CPU numerical libraries. Checks used one BLAS and OpenMP thread. Extras were installed from cached packages with versions constrained to the tested stack.

- **Tests.** The baseline passed 694 tests. Both the source and a clean wheel installation passed 316 tests covering Gymnasium compliance, masking, reward behavior, verification, controller input boundaries, notebook sources and checkpoint replay on both fabrication backends. Suite counts differ because entire APIs and their tests were retired.
- **Packaging.** All three public examples also ran with the declared minimum base versions of NumPy 1.26.0, SciPy 1.12.0 and Gymnasium 1.0.0, without optional stacks. Clean installs also exercised the notebook, notebook plus physics, notebook plus PPO, test plus PPO and reactive extras. The reactive check evaluated a GFN1-xTB single point. The executable documentation examples ran against the installed package.
- **STEM.** All 24 [release panels](stem-release.md#reference-measurements) matched the earlier archive and both builds after excluding timing. The 1,536 episodes contained 10,568 commands, 546 completions, 92 known damage cases and 20 unknown damage statuses. Four historical CSV subsets reproduced 6,752 rows byte for byte. An additional 96 episodes matched on public observations, receipts, rewards and stop flags across 639 commands.
- **Fabrication.** The fast comparison matched over 2,352 commands including observations, actions, rewards, stop flags and retained diagnostics. Two learned checkpoints trained for 1,024 interactions each with seed 17 were byte-identical. Both agents and four reference controllers reproduced paired results over 100 starts each with evaluation seed 845319, excluding timing and release metadata. Hybrid matched over 26 episodes and 186 commands including MD state.
- **Irradiation.** Matched records included 64 isolated starts, 32 quantum-library starts and eight thermal adjacent-Si starts. All five packaged libraries were inspected. An unsuccessful unforced control still disables quantitative use of the affected library.
- **Mechanism checks.** For a 4 × 3 sheet with Si31 and prescribed C32 recoil, Tersoff and Erhart–Albe agreed with their respective baseline results at 0, 14.5, 15, 16.875 and 19.75 eV. Both classified damage at 19.75 eV. The GFN1-xTB comparison retained no change at zero impulse and an unresolved 15 eV result when verification windows disagreed. These are conditional model comparisons. They establish neither experimental rates nor microscope transfer.

The isolated-Si benchmark reproduced these first-event counts with 20,000 trials per energy and seeds 971 through 20970.

| Energy | Miss | Intended exchange | Unintended exchange | Knock-on |
|---|---:|---:|---:|---:|
| 55 keV | 19,536 | 354 | 106 | 4 |
| 60 keV | 14,324 | 4,225 | 1,296 | 155 |

## CPU cost

Rates are commands divided by elapsed reset and step time. They exclude controller inference, compilation and file output. The STEM rows use the complete panels. The fast rows use medians of six runs. Hybrid and isolated irradiation use medians of three warm runs. Compare within rows. Small differences on shared CPUs can be timing noise.

| Workload | Commands per run | 0.8.0 commands/s | 1.0.0 commands/s |
|---|---:|---:|---:|
| STEM raster | 5,084 | 41.01 | 40.94 |
| STEM preview | 5,484 | 75.87 | 75.47 |
| Fast trimer | 1,016 | 2,748 | 3,472 |
| Fast six Si | 1,336 | 1,260 | 1,370 |
| Hybrid trimer | 272 | 248 | 272 |
| Isolated irradiation | 422 | 8,707 | 8,776 |

Fast runs used greedy, dose-aware, planner and random controllers with seed 23, each on seeds 31000–31049. The trimer used a 2 × 2 sheet, target (2, 3, 12), protected site 6 and sensitive sites 3 and 4. The six-Si target used sites 101–106 on an 8 × 6 sheet. Both used displacement 2, 18 actions and 32 exposure units. Hybrid used the same trimer settings on a 3 × 2 sheet with greedy control. Irradiation used a 4 × 3 sheet, Si31 targeting site 32, and the last legal action. Both warm benchmarks used seeds 0–34.

## Notebook checks

The three [notebooks](../notebooks/) use `.[notebook]` for their defaults. Each starts with a configuration cell.

- [STEM](../notebooks/stem.ipynb) uses raster observations for training and freezes the learned dwell before evaluation on the test split.
- [Fabrication](../notebooks/fabrication.ipynb) includes the editor and four presets. Set `preset` to `trimer`, `hexagon`, `islands` or `utk`. For the optional branches use `backend = "hybrid"` on the hexagon with `.[notebook,physics]` or `run_ppo = True` on UTK with `.[notebook,ppo]`.
- [Irradiation](../notebooks/irradiation.ipynb) uses the isolated fit and the packaged 80 keV GFN1-xTB library. Set `run_live = True` with `.[notebook,physics]` to sample a live Tersoff exposure.

## Reproduce

From a clean checkout or extracted source distribution, use a Python 3.11 virtual environment. For a CPU-only installation, install CPU PyTorch first.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[test,ppo]"
python -m pytest -q
python examples/irradiation_validation.py --isolated 20000 --sensitivity
python examples/quantum_events.py
```

To execute the three default notebooks in fresh kernels, use a clean environment and write outputs outside the checkout.

```sh
python -m pip install -e ".[notebook]"
python -m jupyter nbconvert --execute --to notebook --output-dir "$(mktemp -d)" notebooks/*.ipynb
```

Follow the [full STEM panel commands](stem-release.md#reproduce-from-the-source-distribution) and [recoil instructions](quantum_events.md#reproduction) for the longer checks. The historical CSV subsets use the following commands.

```sh
out=$(mktemp -d)
python examples/stem_benchmark.py --episodes 256 --seed 724900 --output "$out/installed-original.csv"
python examples/stem_feedback.py --case single --case shared --case triple --episodes 256 --seed 308700 --output "$out/installed-feedback.csv"
python examples/stem_loss.py --case single --episodes 24 --seed 637410 --output "$out/installed-loss.csv"
python examples/stem_preservation.py --case detour --episodes 32 --output "$out/installed-preserve.csv"
```

Exact replay comparisons apply to the measured numerical stack. Different compilers, random number implementations or devices may change floating-point results.
