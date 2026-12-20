# Recoil dynamics and quantum event libraries

Start with the [first-event API](transition_rates.md). Use a prepared collision library to replay a documented specimen on CPU. Choose live dynamics when studying the response to individual sampled collisions or prescribed impulses. Always report the force model, slab, temperature, incidence energy, angle cutoff and verification window.

## Explicit recoil dynamics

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

## Reproduction

Run the checks from the repository root. The isolated check uses the base dependencies. Impact and Tersoff impulse checks require `.[physics]`. For GFN1-xTB install `.[reactive]`. The pytest command also requires `.[test]`. The live runs may take minutes.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 JAX_PLATFORMS=cpu
python examples/irradiation_validation.py --isolated 20000 --impacts 64
python examples/irradiation_validation.py --isolated 0 --impulses tersoff
python examples/irradiation_validation.py --isolated 0 --impulses erhart-albe
python examples/irradiation_validation.py --isolated 0 --impulses gfn1-xtb
python -m pytest -q tests/test_irradiation.py
```

## What the clock integrates

The optional `quantum_events_v1` library conditions on a complete periodic specimen, an electronic method, a beam energy, a scattering cutoff, a distribution of pre-impact phases and fixed numerical settings. It uses the same moving-nucleus, screened McKinley–Feshbach collision law and periodic Gaussian flux as the live [recoil model](transition_rates.md). It introduces no empirical multiplier. The thermal ensemble is explicit. A temperature label alone does not generate a phonon distribution.

Write $S_{pi}(x)$ for the cross section in Å² above $x=\sin^2(\theta_{CM}/2)$ for nucleus $i$ in phase $p$. For a cell $[a,b]$ in one of $K$ equal azimuth sectors and $M$ equally weighted phases, the rate in s⁻¹ is

$$
w_{pic} = F_{pi}(\mathbf r_{beam})\,[S_{pi}(a)-S_{pi}(b)]/(MK).
$$

Here $F$ is local fluence per second in electrons/(Å² s). The implementation samples uniformly between the **integrated** cross sections, inverts with a scalar root solve, draws azimuth within the sector and boosts momentum into the laboratory frame. Each independent trial represents $w_{pic}/n_{pic}$. Position and current only change flux. A change to energy, incidence, isotope, cutoff or microstate requires fresh scattering calculations. The present masses are 12.011 and 28.085 u. Scattering below the cutoff is **excluded**. The contribution of such collisions to permanent changes has no experimental bound here.

Every unsampled cell retains its entire rate as an unknown competing mark. Failed or ambiguous trials keep their share. For a fixed design the contribution assigned to an outcome is the weighted sum of its empirical cell fractions. The unresolved share and unmeasured share are reported separately. The event clock samples this empirical measure, including censoring. It does not draw a probability from a prior. Under independent renewal, thinning away verified returns leaves an exponential wait with the sum of all other rates. A retained mark stops exposure at that time. No retained mark before the requested dwell means the preparation was unchanged under that assumption. The hit list omits thinned collisions. There is at most one reported mark per command.

`bounds(weights, outcome)` accepts differential cross sections or flux-weighted rates. For each of B cells and every n ≥ 1 the one-sided exact binomial tails each receive α/(2 B n(n+1)). The lower limit uses definite successes and the upper uses successes plus unresolved trials. The confidence budget sums to α over both tails, all cells and all n. This remains conservative under data-dependent allocation within a fixed grid for independent draws in each cell. It covers a prespecified outcome, conditional on the specified phases and force law. Use a smaller α for simultaneous statements across outcomes or separately chosen studies. It does not cover preparation bias, methodological errors or the adequacy of the scattering law. Empirical fractions after adaptive stopping can be biased. Use an independent fixed allocation for a final estimate.

## Reproduce and extend

Run `python examples/quantum_events.py` with a base installation. Select `--geometry pair`, `--geometry pair_wide` (xTB only) or `--method dftb` to inspect another archive. These are deliberately small **diagnostic** samples. The following example first checks missing coverage and then performs a single conditional exposure.

```python
from importlib.resources import files
from atomfab_gym import IrradiationEnv, StructureDesign, encode_action
from atomfab_gym.physics.probe import ScanningProbe
from atomfab_gym.simulation.quantum_events import EventLibrary

bank = EventLibrary.load(files("atomfab_gym.data").joinpath("recoil_80keV_xtb_single.json"))
probe = ScanningProbe()
focus = bank.positions[32]
rates = bank.hazards(probe, focus)
print(bank.bounds(rates, "exchange"))
print(bank.priorities(probe, focus)[:2])
design = StructureDesign("isolated", 4, 3, initial=(31,), target=(32,))
with IrradiationEnv(design, manual=True, beam_keV=80., probe=probe, recoil=bank) as env:
    obs, info = env.reset(seed=971, options={"positions_A": bank.positions})
    slot = obs["neighbors"][31].tolist().index(32)
    action = encode_action(0, slot, 1)
    print(env.rate_report(action))  # empirical clock, unresolved mass and simultaneous limits
    obs, reward, terminated, truncated, info = env.step(action)
    print(info["event"], info["damage"], info["delivered_s"], info["hits"])
```

An unresolved hit truncates with unknown damage and the last intact observation. A verified product keeps the relaxed coordinates, persistent IDs and any completion or protection result. Further commands from that new state require a separately characterized successor. The legal-action mask describes targeting and budgets only. Sampling a large number of dwells reduces Monte Carlo clock noise without producing any new evidence about branching. See [command-level limits and the measurement plan](transition_rates.md).

For **offline** acquisition install `.[reactive]` from the repository root and run

```sh
out=$(mktemp -d)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python examples/quantum_events.py --refine 1 --output "$out/new-events.json"
python examples/quantum_events.py --input "$out/new-events.json"
```

A worker uses the complete preparation from the archive and the next independent draw. Each calculation can take minutes. A new archive gets a new hash and a fresh clock cache. The query heuristic ranks collision rate divided by one plus the trial count and doubles priority for mixed or ambiguous cells. This scheduling preference never enters a transition weight. Reconsider the electronic method or numerical tolerances when repeated trials remain unresolved. The application must record failed calculations, including interrupted jobs, with `study.failure(key, reason)` instead of selectively omitting them.

For a new specimen construct `RecoilStudy` with coordinates in persistent ID order (Si first for Gym), record the exact force protocol in `potential`, and provide explicit thermal phases when appropriate. Use a different seed for independent replications. `study.draw((phase, atom, cell, replicate))` returns x, φ in radians and Δv in Å/fs. The RNG is keyed by the starting **site** to enable paired comparisons across atom orderings. Pass complete states from immediately after the impulse to `study.verify`. The trace contains species, cell lengths, periodic flags, unwrapped Å positions, Å/fs velocities, forces in eV/Å, potential and kinetic energies in eV and time in fs. Verification checks the requested impulse, time grid, Verlet consistency, energy, persistent identities and held geometry. A fresh electronic solve between windows can have a slightly different gradient. Include `trace["restart"] = (forces, potential_eV)` at that boundary. Both gradients enter the continuity check and a difference above 0.02 eV/Å censors the trial. The relaxation callback must use the same electronic method. For each phase, run the unforced preparation for both windows. Pass each result through `study.verify_control(phase, trace, relax)` and build `EventLibrary(study, rows, controls=controls)` from all trials starting at replicate zero per cell. A missing or unstable control blocks the event clock and Gym reset. Diagnostic conditional weights remain accessible. Passing a control is necessary for reuse here and does not establish thermal equilibration. Load only trusted data. Hashing cannot authenticate the electronic method or detect unreported trials.

## Physical limits

The fitted exchange and knock-on thresholds describe competing channels on an ideal sheet. The measurement protocol, effective beam area and selected data affect inferred rates. [Transition rates](transition_rates.md) compares estimates under different assumptions.

**Passage, capture and verification differ.** In two selected trajectories, carbon passed silicon without achieving simultaneous capture by 160 fs. Both developed the complete swapped graph later. This observation does not resolve the original short-window labels. A return to the sheet may still reconstruct the wrong bonds. A model that missed the energy cost of moving the departing carbon by just 0.035 eV predicted the wrong sign for the energy change of the remaining lattice on one tested exchange. Validate the entire product, include control trajectories and preserve unresolved mass.

The tables below summarize earlier experiments and calculations. The [release checks](validation.md) cover replay and selected mechanism comparisons. The event files contain conditional simulation records. Raw microscope sessions and independent electronic-structure calculations are external.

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

### Five-second experimental check

We checked all seven source SHA-256 hashes in the local [Roccapriore data](https://doi.org/10.5281/zenodo.10626248) manifest, including [the second record](https://doi.org/10.5281/zenodo.15110658). We used the pre-existing screen and recording splits. Of 798 dwells in 54 recordings, 609 had uncertain or non-threefold geometry, 143 ambiguous registration and 12 ambiguous or longer-range endpoints. Only 34 labels from 21 recordings remained. No record crossed splits. The retained observations are selected on image quality and outcome. Loss and healing cannot be inferred from the excluded frames.

To avoid confusing a final image with a first transition, propagate the isolated-site continuous-time generator for 5 s with the focus fixed in the laboratory. Each site has three exchange hazards from its actual neighbors in the ideal lattice and a sink for their summed knock-on hazards. Use the logged canonical aim, 60 keV, nominal 90 pA and condition the final distribution on the initial site or its three neighbors. Doubling the periodic sheet from 4 × 4 to 8 × 8 changed the reference test mean negative log likelihood by less than 10⁻⁶ nats.

| Effective Gaussian FWHM | Training, 26 | Validation, 5 | Test, 3 |
|---|---:|---:|---:|
| 2.982 Å, existing target-area convention | 0.991 | 0.816 | 1.415 |
| 1.1 Å, narrow sensitivity case | 3.085 | 1.405 | 6.159 |
| 5.328 Å, width fitted only on training recordings over 0.5–6 Å | 0.982 | 0.993 | 1.470 |

Lower is better. The learned width gave worse held-out likelihood. The three test labels were unchanged, nearest-aim and other-neighbor once each, all from Exp007 and Exp012. The reference assigns 21.8% probability outside the four endpoints before conditioning, including 3.22% in the sink. Those are model predictions. A retained image pair cannot validate that sink, separate a return from no jump, measure the probe profile or identify individual recoil events. No width or rate was changed in Gym.

## Matched quantum calculations

**Protocol.** We compared GPAW 26.7.0 PBE/PAW LCAO DZP (nominal 0.20 Å grid, Γ), DFTB+ 23.1 SCC ([matsci 57016b4](https://github.com/dftbparams/matsci/tree/57016b4363fd6180f6edff662e5fbaa95276b4bd/skfiles), C p, Si d, Γ), and GFN1-xTB (tblite 0.8.0). All use 300 K electronic occupations, the same starting nuclear coordinates, velocities, masses and kick within each comparison, and ASE velocity Verlet without an ionic thermostat. The reference timestep is 1 fs over 160 fs. We repeated the key tight-binding cases at 0.5 fs and inspected later holds. The nuclear cell is periodic in x and y. The principal comparison uses the archived 48-atom cell, 10.11934 × 13.145409 × 14 Å, with Si31 and the specified struck carbon in **site** order. The 1.460601 Å reference bond sets a strained cell relative to 1.42 Å. These are matched mechanism checks, not a replication of all parameters in the original paper.

The selected C32 and C30 trials came from archived moving-nucleus preparations with kinetic work of 14.5602 and 14.5800 eV respectively. The recovery trial has 5.4920 eV work on C32. Controls remove the impulse at identical coordinates and velocities. The cold series uses initially stationary GFN1-xTB minima at fixed cell with C32 kicked along +z, either isolated Si31, a second Si at site 1, or a second Si at site 33 sharing C32. The initial single/pair maximum forces were 0.017/0.015 eV/Å under xTB, 1.66/2.69 under DFTB and 0.78/2.28 under PBE. This controlled comparison is sensitive to the preparation. It does not establish provider-specific equilibrium thresholds.

**Numerics.** At frozen starting and 30 fs PBE geometries for the single, pair and archived C32 runs, changing the nominal grid from 0.20 to 0.16 Å changed force components by 0.0126–0.0156 eV/Å RMS. Changing Γ to 2 × 2 × 1 at 0.20 Å changed them by 0.189–0.259 eV/Å RMS. The largest corresponding shift of the 30 fs relative energy was 0.0159 and 0.145 eV respectively. A Γ-only threshold is insufficiently converged. Keep the force uncertainty even when the integrator conserves energy. For DFTB we recomputed the force-related Mermin free energy from saved coordinates, checking gradients against the actual trajectory. The ASE reader's total electronic energy includes a temperature-dependent entropy contribution relative to that potential.

**Readout.** A mechanical exchange requires reciprocal persistent Si/C identities, restored topology and valid site assignment throughout the final 16 fs. Hold labels are diagnostics until a repeated hold and minimization confirm a product. The library uses the same structural checks as live recoil, with a maximum 0.1 eV NVE excursion, 160 fs first window and another 160 fs for apparent changes. The second check includes both holds. Minimize the actual product to 0.02 eV/Å maximum force. Ejection requires persistent separation and outward motion. We also censor library paths when a nucleus reaches half the electronic slab repeat relative to the sheet. That conservative check cannot rule out more subtle finite-cell effects inside the boundary.

The first GPAW shared-carbon run hit the open grid boundary after the last saved 50 fs frame. It is excluded. In the 14 Å tight-binding cell, an escaping carbon can approach the next electronic image despite the open nuclear z coordinate. For example, in the 15 eV xTB pair path its height reached 13.15 Å by 320 fs. Extending the vacuum is a necessary control.

**History.** In the single-Si xTB study one apparently recovered trajectory relaxed from positive to negative buckling (Si height +0.132 Å before relaxation and −0.533 Å afterward). It stays unresolved. Mirroring the initial buckling and keeping the beam along +z produced no site change under the same 15 eV normal impulse. For a different verified-return trajectory, an immediate 15 eV impulse at 160 fs did 13.29 eV work on a moving carbon and left a defective site. Repeating from its cooled geometry did 15 eV work with a reciprocal pair visible in the later hold. The deliberately immediate second kick is a memory stress test. The collision clock makes such overlaps extremely rare. Neither linked test supplies a room-temperature relaxation time.

We also verified the hashes of 51 archived GFN1 response trajectories and reclassified two further pairs of directional kicks on identical thermal preparations with matched 14.5 eV work. All four showed reciprocal exchange at 260 and 420 fs. One was ambiguous at 160 fs. Both zero controls retained the original sites. A half-step repeat of one arm agreed. These selected thermal-tail cases are diagnostic, with zero statistical weight in the libraries.

### Interpreting the mechanism checks

* The isolated 15 eV normal kick gave reciprocal assignments at both 160 and 320 fs in PBE and SCC-DFTB. The minimized PBE product had Si31 at site 32, C32 at site 31, intact bonds and a maximum force of 0.01989 eV/Å. The maximum PBE energy excursion over the 320 fs trajectory was 0.0573 eV. In GFN1-xTB the reciprocal pair was visible at 160 fs but the hold failed. At 320 fs the xTB hold and subsequent minimum were intact. This remains an inconsistent-window result under the library rule.
* Moving the second Si from site 1 to site 33 changes which neighbors share the struck C32. In the distant case all three methods gave a reciprocal exchange in the 160 fs hold. With a shared carbon, PBE in the 26 Å cell showed a detached C32 at 11.41 Å above the sheet moving outward at 0.056 Å/fs after 160 fs. Both tight-binding methods also showed outward ejection there. Compare these as finite-time mechanisms. The results do not establish a safe radius for transferring a rate.
* The selected 14.5602 eV work case passed both PBE holds and both tight-binding holds. Both tight-binding minima confirmed the exchange. Reducing the timestep from 1 to 0.5 fs reduced maximum energy excursion from 0.0289 to 0.0070 eV in xTB and from 0.0276 to 0.0071 eV in SCC-DFTB. For the 15 eV shared-site DFTB case the 0.5 fs maximum deviation in the first segment was 0.1074 eV using total electronic energy versus 0.0100 eV using force-related free energy. Recomputed DFTB gradients across 33,073 frames matched the saved forces within 3 × 10⁻¹⁴ eV/Å. No atomic motion was adjusted in this check.
* The 14.5800 eV work case looked like persistent bond damage in xTB and reciprocal exchange in DFTB at both integration steps. The xTB product remained defective after minimization and the DFTB product was intact. This disagreement survives numerical refinement. PBE gave an ambiguous 160 fs hold and a reciprocal exchange at 320 fs. The inconsistent windows leave this PBE trajectory unresolved.
* The DFTB isolated zero-kick trajectory changed its signed Si height from +0.535 to −0.375 Å by 320 fs at 0.5 fs steps. It relaxed to −0.294 Å. The 1 fs repeat reproduced the inversion. A model that discards the sign would identify two distinct states. The unforced check disables the isolated DFTB event clock. The data remain useful for direct comparisons of impulse responses.

## Weighted pilot

Each fixed design uses a stationary starting phase, seed 971, 80 keV, site C32 and 0.5 fs NVE steps. Two independent draws in each of eight cells give 16 trajectories per study. The x boundaries are the 75° cutoff, 0.75, 0.90, 0.97 and 1. Each band is split into two azimuth halves. The four band cross sections for this stationary carbon are 126.995, 18.700, 6.475 and 2.450 barns. The same site-keyed draws pair electronic methods and specimens. Only the struck carbon is sampled. Every other atom contributes unknown competing intensity when illuminated.

As an integration-only check, the analytic 80 keV cross section above x = 0.995 is 0.39618 barn. At 256 draws per cell the stratified estimate was 0.44505 barn. The analytic standard errors at equal allocated budgets are 0.03987 barn with this stratification and 0.17273 barn for direct unstratified sampling. This test uses an angular indicator, independent of all outcome labels. It demonstrates a variance reduction for a known tail. It does not locate a physical reaction boundary.

For the isolated xTB library all four confirmed exchanges came from the band above x = 0.97. Its measured contribution is 2.450 barns out of 154.621 barns retained, despite accounting for a quarter of the trials. Both draws gave classifiable outcomes in only two cells, together covering 1.58% of the retained angular measure. The nominal 95% exchange bounds span 0.0081–154.6204 barns. This is insufficient for a quantitative exchange law. In the wider pair study, five cells had two classifiable outcomes. One of five jointly classifiable comparisons across opposite azimuth halves disagreed. Those comparisons used independent within-cell draws, so they cannot isolate a pure azimuth effect. The sample does not justify folding those halves together. A local graph, nearest-neighbor interpolation and an angle-independent threshold would all hide uncertainties.

The 48 Å xTB repeat resolved four previously image-limited outcomes as carbon ejections. The eight cases classifiable at both slab sizes agreed. The wide test used uninterrupted electronic propagation, while the smaller-cell response restarted the electronic solve at the second window. In a separate single-Si test, rerunning a sampled high-angle exchange in Si-first order with uninterrupted propagation preserved the classification and changed the relaxed coordinates by at most 1.3 × 10⁻⁷ Å. The corresponding low-angle repeat remained unresolved. These checks leave possible restart and finite-size effects in other cells.

For an acquisition test we preserved the entire fixed design and appended two sequentially selected xTB calculations. The first, cell 1 replicate 2, gave an unverified change of buckling. The next, cell 0 replicate 2, gave verified recovery. All 16 original records were unchanged. These additional trials are excluded from the fixed-design table. An adaptive calculation can increase the unknown fraction. No automatic promotion to calibrated status occurs.

### Fixed designs and uncertainty

Each row has 16 attempted C32 impacts. Counts are unweighted. Columns headed σ give the resolved contribution in barns followed by the conservative nominal 95% bounds on the full retained C32 outcome cross section. The final column is the retained mass with ambiguous labels, in barns. The intervals include sampling and unresolved-label uncertainty conditional on each finite study. No row is a measured or calibrated rate.

| Preparation | Exchange | Recovery | Inversion | Damage | Unresolved | σ exchange | σ damage | Unknown σ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| One Si, xTB, 14 Å | 4 | 2 | 1 | 0 | 9 | 2.450 [0.008, 154.620] | 0 [0, 154.612] | 114.128 |
| One Si, DFTB, 14 Å, failed control | 6 | 4 | 1 | 0 | 5 | 8.744 [0.008, 154.411] | 0 [0, 154.372] | 44.336 |
| Shared C, xTB, 14 Å | 0 | 2 | 0 | 6 | 8 | 0 [0, 154.390] | 42.899 [0.022, 154.412] | 48.224 |
| Shared C, DFTB, 14 Å | 0 | 2 | 0 | 4 | 10 | 0 [0, 154.401] | 9.531 [0.011, 154.412] | 81.592 |
| Shared C, xTB, 48 Å | 0 | 2 | 0 | 10 | 4 | 0 [0, 154.382] | 45.349 [0.030, 154.412] | 45.774 |

The methods disagreed on one of seven jointly resolved isolated trials. They agreed on five jointly resolved pair trials at 14 Å. Comparing just those five would hide the other eleven. The 16.875 eV prescribed single-Si test also gave different mechanisms in the first window. Both tight-binding methods showed exchange, while PBE showed bond damage and a returning carbon. By 320 fs the PBE hold showed a reciprocal exchange. The inconsistent windows leave this event unresolved. This preparation did not reproduce a clean isolated ejection at the literature threshold.
