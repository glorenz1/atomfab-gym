# Irradiation models and validation

Start with [transition rates and applicability](../transition_rates.md) for the shared Gymnasium interface, sensitivity tests and measurement protocol. For offline quantum calculations, collision-rate integration and the limits of event reuse, see the [quantum event study](quantum_events.md).

## Reference and audit

The reference is AtomFab Gym 0.6.3 at [28e3492](https://github.com/glorenz1/atomfab-gym/tree/28e3492c5cb6b50b943d418387cbcced1f6af98b). Reconstruct it with `git archive 28e3492c5cb6b50b943d418387cbcced1f6af98b | tar -x -C /path/to/empty/directory`. Keep the model ID with each trajectory. The v0 site and research interfaces still reproduce legacy studies.

| Pipeline | What limits the interpretation |
|---|---|
| Site training, fast and hybrid | Exposure-indexed categorical draws depend on scenario and sensitive labels. The remaining legal neighbors share the unintended mass, or it becomes a miss. A synthetic damage draw spends budget without a damaged geometry. Hybrid starts from a prescribed swap with quenched velocities. Four 0.25 fs NVE steps test short-term consistency. They cannot dissipate energy or establish relaxation. |
| Guided, distance and empirical models | A steering force or distance prior specifies motion. Experimental and collision-model interfaces can abstain. These paths do not provide a joint multi-Si response dataset. |
| Impact and 3D paths | A cutoff selects elastic collisions. A schedule drawn at the start can cluster kicks within a short MD block even though the laboratory dwell is much longer. The separate annealed exposure tool refreshes velocities at fixed coordinates and requires one Si. |
| Literature and hybrid rate models | The isolated fit is useful within its domain. Prescribed exchange or removal followed by minimization tests a proposed endpoint. The compact scenario factors, total-rate cap and equal owner weights on shared carbons are sensitivity assumptions. Protected sites can reject a drawn product. |
| Readout | Bond changes accompany a legitimate exchange. A site registration failure, short-lived stretched bond, modeled knock-on, finite-time ejection and integrator failure have different meanings. A four-frame hold depends on the timestep. |

## Evidence and design review

* [Susi et al. (2014)](https://arxiv.org/abs/1407.4274) observed Si motion and calculated curved carbon return trajectories. Their normal impulses also produced adatoms and ejections. Subtracting the higher-threshold cross section avoids counting one recoil twice in a two-window approximation. [Tripathi et al. (2018)](https://arxiv.org/abs/1712.08755) report 55 and 60 keV measurements, a local 300 K phonon variance and fitted thresholds of 13.04 and 14.44 eV. Their DFT comparison gives 14.8 and 16.9 eV. These are different inputs to a highly tail-sensitive integral.
* The [McKinley–Feshbach approximation](https://doi.org/10.1103/PhysRev.74.1759), [isotope measurements](https://doi.org/10.1038/ncomms13040), [temperature-dependent thresholds](https://pmc.ncbi.nlm.nih.gov/articles/PMC6736860/) and [3D knock-on calculations](https://doi.org/10.1103/PhysRevB.105.235419) motivate separate treatments of nuclear velocities, scattering angle and final structure. A classical bath omits quantum zero-point motion. A scalar threshold cannot resolve the directional pathways seen in [Su et al.](https://doi.org/10.1126/sciadv.aav2252).
* [Cluster assembly](https://arxiv.org/abs/1710.09416) and [tilted STEM reconstructions](https://arxiv.org/abs/1809.08946) show buckling, fourfold coordination and carbon loss. An adjacent substitutional pattern can reconstruct. Graph distance alone provides neither a stability test nor a measured cross section. [Single-impurity learned dynamics](https://doi.org/10.1002/admi.202400998) cannot identify these branches without additional data.

| Candidate | Critical assessment and decision |
|---|---|
| Fit a local graph or neural surrogate | Cheap inference, but the available data lack joint labels for strained, shared and reconstructed sites. Reject nearest-class substitution and arbitrary probability redistribution. |
| Transfer isolated rates everywhere and relax products | Fast. Relaxing a hand-selected product cannot validate the branching probability. Retain a restricted isolated model with an explicit domain. |
| Integrate every electron with first-principles forces | Resolves chemical detail within the electronic model. Even 1 pA corresponds to over six million incident electrons per second. Direct simulation across the dwell is impractical. Neither [Erhart–Albe](https://doi.org/10.1103/PhysRevB.71.035211) nor semiempirical tight binding guarantees DFT-quality recoil paths. |
| Sample a marked collision process and resolve retained impacts by MD | Use [exponential racing](https://doi.org/10.1021/j100540a008) and separated timescales. Reuse expensive responses only at identical prepared states, in the spirit of [adaptive kinetic Monte Carlo](https://www.henkelmanlab.org/eon/akmc.html). A finite response set saves time but introduces sampling error. Preserve live sampling for convergence tests. |

The two selected models are explicit alternatives. Combining a fitted exchange hazard with the same carbon's simulated recoil would double count events. Switching laws at an invented Si separation would introduce a discontinuity. Neither is used.

## Running the models

### Fast isolated impurity

Install the base package and run this fixed command. No learning or MD dependency is required.

```python
from atomfab_gym import IrradiationEnv, StructureDesign, encode_action

one = StructureDesign("isolated", 4, 3, target=(31,), initial=(32,))
with IrradiationEnv(one, manual=True, beam_keV=60.) as env:
    obs, info = env.reset(seed=971)
    action = encode_action(0, 1, 3)
    print(env.probabilities(action))
    obs, reward, terminated, truncated, info = env.step(action)
    print(info["event"], info["delivered_s"], info["hits"])
```

`gym.make("atomfab_gym/Irradiation-v0", ...)` exposes the same environment. Select a Si slot, neighbor and one to three dwell units. Use `obs["neighbors"]`, `obs["atom_at_site"]`, `obs["positions_A"]` in persistent atom order and `obs["action_mask"]`. The first Si slots correspond to sorted initial Si sites. Use `RunSettings` for displacement, action count and reserved dwell units. Manual and randomized starts share graph reachability checks. Synthetic risk labels are rejected.

The idealized feedback protocol blanks the beam at the first resolved change or when evidence runs out. A command reserves its entire budget, even when blanked early. `delivered_s` is the irradiation time on this step, `beam_on_s` accumulates it, and incident electrons are an expectation. `md_fs` on an impact is a separate integration clock. A masked command uses an action and zero beam time. The sparse reward is one on intact completion. Completion, damage and movement through a protected site terminate. Resource exhaustion or an unresolved response truncates. Terminal damage keeps the last intact site observation. Inspect the hit record for the affected atom and any available product coordinates. A protected site restricts targeting, but cannot shield a nucleus from probe tails.

In `isolated_c12_v1`, for each of three C neighbors, the hazards in s⁻¹ are

```text
exchange = local flux × [σ(E ≥ 13.04 eV) − σ(E ≥ 14.44 eV)]
knock-on = local flux × σ(E ≥ 14.44 eV)
P(no event during t) = exp(−t Σ hazards)
P(first event i) = hazard_i × [1 − P(no event)] / Σ hazards
```

At zero flux the first probability is one. Each event retains its origin. The two-window approximation assumes all transfers in the lower window exchange and all higher ones knock out the carbon. Knock-on is a modeled terminal loss without a reconstructed vacancy product. There is no background damage, refilling, substrate or electronic excitation in this approximation.

The beam points along +z. The default 35 pA Gaussian uses an **effective** 2.982 Å FWHM to match the reported 26% target-area average at the centered nucleus. This differs from the paper's approximate spot diameter. Lateral tails are assumptions. The rate model uses a planar 1.42 Å lattice, periodic images, one Si, 55–60 keV, ¹²C and a 300 K out-of-plane variance of 320,000 m²/s². Intermediate energies interpolate the model. The isolated default dwell unit is 1 s. Select a stationary `ScanningProbe` to change it. Scattering angle cutoffs and dwell slices play no part in this integrated rate law.

### Interacting dopants

Install `.[physics]`. Choose a force provider explicitly. For GFN1-xTB install `.[reactive]`. Supply the desired cell via `bond_A` for potentials other than Tersoff89.

```python
from atomfab_gym import IrradiationEnv, StructureDesign, legal_actions
from atomfab_gym.simulation.recoil import RecoilModel

pair = StructureDesign("pair", 4, 3, target=(30, 32), initial=(31, 32))
model = RecoilModel("tersoff", thermal_samples=4, seed=971)
with IrradiationEnv(pair, manual=True, recoil=model) as env:
    obs, info = env.reset(seed=3)
    obs, reward, terminated, truncated, info = env.step(int(legal_actions(obs)[2]))
    print(info["event"], info["hits"])
```

The recoil default uses 35 pA, 1.1 Å FWHM, 1 ms per unit and a 75° center-of-momentum scattering cutoff. These are simulation settings. The probe is fixed through the dwell. The `screened_recoil_v1` process is as follows.

1. Prepare a force-converged minimum with L-BFGS. The 0.15 Å Si offset breaks planar symmetry. For a chosen starting geometry pass `options={"positions_A": xyz}` on a manual reset. Initialization can land in different local minima. Empty or duplicate site assignments and changed coordination can put a starting structure outside the site task.
2. Generate independent finite-temperature samples with natural elemental masses, classical velocities and Langevin evolution. Defaults use 100 fs of thermal preparation, 25 fs damping and 300 K. Remove net drift. Fix the site basins at the pre-impact relaxed positions before any draw. The same basin radius and full graph checks apply throughout the hold. The minimized endpoint must also register on the design lattice. These finite samples approximate intrabasin motion. A short thermostat run does not guarantee equilibrium.
3. Multiply the periodic probe flux at each actual nucleus by its moving-target screened elastic cross section, divided by the number of thermal samples. Race all atom and phase channels with one exponential clock. There is one channel per nucleus per phase, including Si and shared carbons. Probe attenuation by prior scattering is neglected in the single-layer approximation. Sample angle and azimuth from the same scattering model. The applied momentum and the kinetic energy change include the initial velocity cross term through the MD kick. The impulse-only energy is reported separately.
4. Evolve unbiased NVE for 160 fs by default. Inspect every step in the final 16 fs. Recheck apparent changes in a second response window. The default 0.1 eV total-energy excursion limit is a numerical rejection tolerance. Reduce the timestep and vary this bound when testing convergence. Relax **the resulting coordinates**. A reciprocal exchange requires persistent atom identities, intact topology and agreement with the relaxed product. Bond damage requires persistent unexpected missing bonds and residual undercoordination after relaxation. Ejection requires detached, outward-moving atoms throughout the verification samples. These are finite-time classifications.
5. For no change, assume decorrelation and return to the same prepared basin before the next collision. A changed intact product starts a new preparation. Ambiguous evidence, numerical errors and the collision count limit are censored explicitly. Never infer zero risk from unclassified outcomes.

`bank_size=0` samples live angles. A positive integer sets the number of equally likely independent angle draws **per thermal sample and atom**. Responses are computed on demand, with bounded caching and deterministic regeneration. The cache belongs to an exact preparation and never generalizes by neighbor class. The model seed fixes thermal phases and bank entries. The reset seed controls starts and event draws. Resampling a bank cannot create additional independent MD evidence. Check independent bank seeds, increase quadrature and bank sizes and compare against live responses. Prefer live angles for inference.

### Reconstructed specimens and continuous focus

The site task requires a reciprocal substitution graph. Work directly with the same physics for arbitrary C/Si coordinates, vacancies, adatoms or an already reconstructed sheet. Use a consistent periodic xy cell, open z and a carbon scaffold. This example irradiates a densely substituted sheet without assigning a site-task reward.

```python
import numpy as np
from atomfab_gym.environments.lattice import Lattice
from atomfab_gym.physics.probe import ScanningProbe
from atomfab_gym.simulation.recoil import RecoilModel

lat = Lattice(4, 3)
z = np.full(48, 6)
z[:12] = 14
x = lat.positions.copy()
x[:12, 2] += .15
probe = ScanningProbe()
sample = RecoilModel("tersoff", thermal_samples=4, seed=971).prepare(lat, z, x, 60., probe.min_angle_deg)
focus = sample.positions[47] + [0.1, -0.1, 0.]  # Å
print(sample.structure.intact, sample.fmax, sample.hazards(probe, focus).sum())
seconds, hits = sample.expose(probe, focus, .001, np.random.default_rng(971))
print(seconds, hits)
```

A reconstructed specimen stops for inspection after a retained hit. Compare persistent contacts against **both** the relaxed and instantaneous pre-impact graphs. These bond changes depend on the geometric cutoff. No lattice-swap or damage label is inferred for that case. Inspect `positions_A` and the lists of broken and formed contacts. Use `sample.respond(phase, atom, rng, control=True)` for zero impulse and `sample.prescribed(phase, atom, delta_v_A_fs)` for a selected velocity increment. These diagnostics have no incident electron dose.

## Local validation of 0.7.0.dev0

Linux CPU, Python 3.11.5, NumPy 2.4.6, SciPy 1.17.1, ASE 3.30.0, Gymnasium 1.4.0, JAX 0.8.3, JAX MD 0.2.29 and optional tblite 0.8.0. Timing on a shared host includes contention and varies with JIT compilation. Commands from the repository root after installation follow.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 JAX_PLATFORMS=cpu
python examples/irradiation_validation.py --isolated 20000 --impacts 64
python examples/irradiation_validation.py --isolated 0 --impulses tersoff
python examples/irradiation_validation.py --isolated 0 --impulses erhart-albe
python examples/irradiation_validation.py --isolated 0 --impulses gfn1-xtb
python -m pytest -q tests/test_irradiation.py
```

### Cross sections and sampling

The table gives exclusive model cross sections in barns per nearest-neighbor carbon. One barn equals 10⁻⁸ Å².

| Beam | Stationary maximum transfer (eV) | Fitted exchange | Fitted knock-on | DFT-threshold exchange | DFT-threshold knock-on |
|---|---:|---:|---:|---:|---:|
| 55 keV | 10.599 | 0.02592 | 0.0001731 | 3.86 × 10⁻⁵ | 1.26 × 10⁻⁹ |
| 60 keV | 11.616 | 0.38254 | 0.008996 | 0.002774 | 5.93 × 10⁻⁷ |

The stationary maximum lies below both fitted windows. Changing the thresholds or velocity distribution changes the rare tail by orders of magnitude. The general integrator previously cut off at eight standard deviations, losing the entire pristine-carbon tail at these energies. Locating the onset before quadrature recovers 6.45 × 10⁻³⁰ and 1.23 × 10⁻²⁵ Å² for pristine ¹²C at 55 and 60 keV. The old separate adaptive calculation and independent integration agree. These tiny predictions depend on extrapolation far beyond well-sampled velocities.

[Susi et al.](https://arxiv.org/abs/1407.4274) reported 0.389 barn (95% CI 0.244–0.629) across all 60 keV data and 0.613 (0.423–0.893) after excluding three outliers. Our 0.383 lies inside the first interval and below the second. The published jump-dose denominator and a simulation racing all three per-carbon hazards differ. See the [independent dose check](quantum_validation.md#independent-dose-check) before interpreting this comparison. At the centered carbon the fitted model gives 0.337 and 4.98 exchanges/min at 55 and 60 keV. [Tripathi et al.](https://arxiv.org/abs/1712.08755) reported 0.73 ± 0.16 and about 4 jumps/min under different acquisition protocols. The 55 keV discrepancy is substantial. The same paper supplied the fitted thresholds, so this is a consistency check. Instrument calibration, registration and finite feedback delays remain sources of uncertainty.

We used seeds 971–20970, site 32 on a 4 × 3 cell, action 2 (first neighbor, 3 s) and a fresh reset for each dwell. Each entry gives count, pointwise 95% Wilson interval in percent and analytic percent in parentheses. All 20,000 samples per energy were classified.

| Beam | Miss | Intended | Unintended | Knock-on |
|---|---|---|---|---|
| 55 keV | 19536, 97.46–97.88 (97.81) | 354, 1.60–1.96 (1.67) | 106, 0.44–0.64 (0.51) | 4, 0.0078–0.0514 (0.0145) |
| 60 keV | 14324, 70.99–72.24 (71.75) | 4225, 20.56–21.70 (21.18) | 1296, 6.15–6.83 (6.42) | 155, 0.663–0.906 (0.649) |

The 60 keV knock-on result lies outside its pointwise interval. A follow-up with 200,000 direct `next_hit` draws using the same six hazards, three seconds and one generator seeded 100000 produced 1279 knock-ons (0.606–0.675%). No parameters were adjusted. The Gym runs took about 1,450–1,490 reset/step pairs per second.

### Atomistic checks

The JAX and ASE implementations of the same Tersoff files agreed to within 3 × 10⁻¹¹ eV/Å on relaxed isolated sheets at the tested cell lengths. This agreement checks the implementation. Chemical accuracy needs separate evidence. Pristine in-plane energy minimization with ASE on a 4 × 3 sheet gave C–C lengths of 1.46060 Å (Tersoff89) and 1.47522 Å (Erhart–Albe). With one substitution at site 31, those cells relaxed to Si–C distances around 1.76 and 1.77 Å, respectively. [Three-dimensional STEM](https://arxiv.org/abs/1809.08946) reported 1.68 ± 0.07 Å and a theoretical 1.74 Å. The simulated bonds are long. Imposing 1.42 Å also strains these empirical sheets.

**Archived impulse.** The identical 48-atom microstate from `selected_recoil_48.json` was evolved for 160 fs including a final 16 fs hold, with the recorded velocity increment on C32 (11.2211 eV impulse-only, 14.5602 eV work on the moving nucleus) and with zero increment. Tersoff89 and Erhart–Albe returned no exchange at 1, 0.5 and 0.25 fs. GFN1-xTB retained the reciprocal Si31/C32 exchange at 1 and 0.5 fs. All zero controls returned no change. Maximum NVE excursions in eV for the kicked 1 → 0.5 fs runs were 0.0971 → 0.0291, 0.0672 → 0.0168 and 0.0290 → 0.00724, respectively. The GFN1-xTB kicked runs alone took about 98 and 184 seconds. This microstate was selected for its known outcome. It cannot estimate a stochastic success rate.

**Prescribed normal impulses.** The separate 0 K test uses a relaxed sheet with 1.42 Å C–C reference length and +z recoil on C32. The 15 eV case is motivated by [Susi et al., Fig. 2](https://arxiv.org/abs/1407.4274). Both classical potentials returned no exchange at 14.5 and 15 eV at 0.5 and 0.25 fs, missing the published 15 eV exchange mechanism. Both gave persistent ejection at 19.75 eV. At 16.875 eV Erhart–Albe showed apparent bond damage in the first window but recovered by 320 fs at both timesteps. The new verification reports this conflict as unresolved. Tersoff89 gave no change. In a separate GFN1-xTB run at 1 fs before the relaxed-basin refinement, the zero control was unchanged and 15 eV was unresolved. A coordination defect in the first window failed to persist at 320 fs. Its NVE excursion was 0.041 eV. These are mechanism comparisons with different force approximations and finite cells. None of the impulses represents a measured event probability.

### Unbiased impact trials

Each row uses 64 paired 1 ms dwells, seeds 971–1034, +z 60 keV, default scanning probe, a 4 × 3 Tersoff89 sheet and four thermal phases seeded 971. Live angles were drawn independently per hit. Each dwell started in the same prepared basin. No verified exchange or persistent damage was observed on the registered sheets. The upper endpoint is the pointwise two-sided 95% Wilson interval for exchange **among classified dwells**. It excludes uncertainty from unresolved trials, force choice and finite phase sampling.

| Initial Si sites | Focus C | No retained hit | Resolved unchanged after hits | Unresolved | Exchange upper endpoint |
|---|---:|---:|---:|---:|---:|
| 31 | 30 | 36 | 28 | 0 | 5.66% |
| 31,32 | 30 | 36 | 28 | 0 | 5.66% |
| 30,32 | 29 | 36 | 28 | 0 | 5.66% |
| 30,32 | 31 (shared) | 36 | 25 | 3 | 5.92% |
| 30,31,32 | 29 | 36 | 28 | 0 | 5.66% |
| 4,5,6,31,32,33 | 3 | 36 | 9 | 19 | 7.87% |

Registration changed the trimer readout. Against the undeformed lattice, 12 trials were unresolved, including six in which atoms 31 and 44 lost site labels before impact despite unchanged connectivity. Using the pre-impact relaxed positions as fixed basin centers restored the labels. The repeat resolved those cases as unchanged. The zero-impulse test checks the previously ambiguous phase. There is no relaxation of the graph or final reciprocal-site requirements.

For the last row, even the finite sample admits 0–19 exchanges if the unresolved cases are left unconstrained. A dense 12-Si strip on sites 0–11 left the graph domain during preparation. Focusing C47 produced 23 dwells without retained hits, 39 reconstructed-specimen readouts and two unresolved cases. There is no valid target-graph exchange denominator for this strip.

For the adjacent pair focused on C30, the total retained hit rates with 4, 8, 16 and 32 independent thermal phases were 469, 469, 470 and 470 s⁻¹ at 75°. At 90° they were 269, 268, 270 and 269 s⁻¹. Phase standard errors at 32 were 1.10 and 0.63 s⁻¹. Stable total hazard does not establish convergence of rare products. Soft scattering, electronic excitation, open-system heat transport and healing by external atoms remain outside the model.

The adjacent pair took 12.4 s for 64 live dwells after preparation. With four cached angles per phase and nucleus, the first 64 averaged 9.0 dwells/s and a repeat over 1,000 seeds starting at the same seed averaged 98/s including new cache entries. These measurements apply to repeated exposure of one geometry. Novel structures incur relaxation and response costs. No multi-Si predictive accuracy or useful exchange frequency for training has been established.

### Larger cells

We also tested the Gym API on 8 × 6 cells (192 atoms) at the default recoil probe settings, with two thermal phases, two angles per atom and phase, model seed 971 and manual starts. We moved the first target Si to its first free neighboring site to define a graph task and always issued the first legal one-unit command. Each timed pass reset seeds 971–1970 and checked the observation space. After a 16-command warmup, the first 1,000 and their exact repeat gave the following results.

| Initial sites | First pass /s | Repeat /s | Misses | Unresolved |
|---|---:|---:|---:|---:|
| 31, 32, 45, 137, 156, 168 | 40 | 624 | 1000 | 0 |
| 0, 12, …, 180 in increments of 12 | 67 | 527 | 624 | 376 |

The repeated outcomes matched. These small banks illustrate computational reuse and potentially severe undersampling. Neither sheet yielded a verified exchange. A predictive model for interacting structures still needs independent dose-resolved data by local environment, forces tested on distorted transition geometries and better sampling of the high-energy angular and thermal tails.
