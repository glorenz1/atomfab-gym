# Can a collision library replace online dynamics?

**Decision.** Move force evaluations out of the repeated-exposure loop for characterized preparations. Keep the library experimental. Independent calculations reproduce Si–C exchange and competing damage, but the sampled angular coverage, agreement between force providers and experimental evidence do not support general quantitative fabrication rates. No learned potential was needed to test this architecture.

[Reference calibration and configuration contrasts](differential_calibration.md) · [Multifidelity validation](quantum_validation.md) · [Try the library](#reproduce-and-extend) · [Matched quantum calculations](#matched-quantum-calculations) · [Counts and uncertainty](#fixed-designs-and-uncertainty)

## Design review

Freeze the reference at [0e1da04](https://github.com/glorenz1/atomfab-gym/tree/0e1da041dd3b8c4bfe805dce278f65082558bac0) (0.7.0.dev0). The [original irradiation models](irradiation.md) remain available. The following work concerns fixed normal incidence (+z), a stationary focus and elastic scattering in a periodic C/Si slab. No fabrication policy is involved.

[Si manipulation](https://arxiv.org/abs/1407.4274) involves return of a struck carbon, alternate bonding and sometimes loss. [Direction-dependent branching](https://doi.org/10.1126/sciadv.aav2252) and [thermal motion](https://doi.org/10.1103/PhysRevB.105.235419) make a single cutoff in deposited energy unsafe. [Single-impurity rates](https://arxiv.org/abs/1712.08755) and [cluster observations](https://arxiv.org/abs/1710.09416) constrain different systems. A five-second [STEM endpoint](https://arxiv.org/abs/2311.17894) can contain more than one event.

| Candidate | Decision before building the library |
|---|---|
| Recompute quantum forces at each electron or every hard collision | Keep matched trajectories for validation. A microscopic response lasts hundreds of fs while the hard-collision clock runs on laboratory time. Repeated calculation in identical states wastes work. |
| [First-principles kinetic Monte Carlo](https://doi.org/10.1103/PhysRevB.73.045433) with thermally activated saddle rates | Reuse the competing clock. The driving rate for a prompt recoil is fluence times a scattering cross section. A thermal Arrhenius barrier alone misses the incoming momentum. |
| [Topology-based adaptive catalogue](https://arxiv.org/abs/1107.2417) or learned event boundaries | A local graph can suggest queries. Buckling sign, strain, thermal phase, partner Si, azimuth and distant distortions can distinguish identical graphs. Even in-plane point symmetries must preserve the full cell, phase, atom identities and beam. Reflection through the sheet reverses incidence. Defer symmetry pooling and interpolation until held-out tests support them. |
| Fit an interatomic potential | Expensive labels throughout configuration space. The immediate observable is a small set of final basins. First test whether lower-cost quantum methods agree with each other and independent DFT on those outcomes. |
| Stratify the scattering integral at a specific preparation | Chosen for a diagnostic prototype. Draw independently inside cells with known scattering mass. Retain ambiguous outcomes, unmeasured mass and competing channels. Use [stratified allocation](https://proceedings.mlr.press/v28/carpentier13.html) and [boundary exploration](https://ijcai.org/proceedings/2013/202) to choose new calculations. Keep prescribed kicks and post-selected examples outside rate estimates. |

An event clock requires separation of impacts **and** renewal of the prepared distribution after recovery. The time ratio alone cannot establish renewal. Preserve a changed product, stop at unknown successors and test history before attempting a multi-step physical model. Keep the existing fitted isolated-carbon hazard separate to avoid double counting the same collisions.

## What the clock integrates

The optional `quantum_events_v1` library conditions on a complete periodic specimen, an electronic method, a beam energy, a scattering cutoff, a distribution of pre-impact phases and fixed numerical settings. It uses the same moving-nucleus, screened McKinley–Feshbach collision law and periodic Gaussian flux as the live [recoil model](irradiation.md). It introduces no empirical multiplier. The thermal ensemble is explicit. A temperature label alone does not generate a phonon distribution.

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

An unresolved hit truncates with unknown damage and the last intact observation. A verified product keeps the relaxed coordinates, persistent IDs and any completion or protection result. Further commands from that new state require a separately characterized successor. The legal-action mask describes targeting and budgets only. Sampling a large number of dwells reduces Monte Carlo clock noise without producing any new evidence about branching. See [command-level limits and the measurement plan](../transition_rates.md).

For **offline** acquisition install `.[reactive]` from the repository root and run

```sh
out=$(mktemp -d)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python examples/quantum_events.py --refine 1 --output "$out/new-events.json"
python examples/quantum_events.py --input "$out/new-events.json"
```

A worker uses the complete preparation from the archive and the next independent draw. Each calculation can take minutes. A new archive gets a new hash and a fresh clock cache. The query heuristic ranks collision rate divided by one plus the trial count and doubles priority for mixed or ambiguous cells. This scheduling preference never enters a transition weight. Reconsider the electronic method or numerical tolerances when repeated trials remain unresolved. The application must record failed calculations, including interrupted jobs, with `study.failure(key, reason)` instead of selectively omitting them.

For a new specimen construct `RecoilStudy` with coordinates in persistent ID order (Si first for Gym), record the exact force protocol in `potential`, and provide explicit thermal phases when appropriate. Use a different seed for independent replications. `study.draw((phase, atom, cell, replicate))` returns x, φ in radians and Δv in Å/fs. The RNG is keyed by the starting **site** to enable paired comparisons across atom orderings. Pass complete states from immediately after the impulse to `study.verify`. The trace contains species, cell lengths, periodic flags, unwrapped Å positions, Å/fs velocities, forces in eV/Å, potential and kinetic energies in eV and time in fs. Verification checks the requested impulse, time grid, Verlet consistency, energy, persistent identities and held geometry. A fresh electronic solve between windows can have a slightly different gradient. Include `trace["restart"] = (forces, potential_eV)` at that boundary. Both gradients enter the continuity check and a difference above 0.02 eV/Å censors the trial. The relaxation callback must use the same electronic method. For each phase, run the unforced preparation for both windows. Pass each result through `study.verify_control(phase, trace, relax)` and build `EventLibrary(study, rows, controls=controls)` from all trials starting at replicate zero per cell. A missing or unstable control blocks the event clock and Gym reset. Diagnostic conditional weights remain accessible. Passing a control is necessary for reuse here and does not establish thermal equilibration. Load only trusted data. Hashing cannot authenticate the electronic method or detect unreported trials.

## Independent evidence and sensitivity

**Absolute rates.** The [existing isolated-impurity validation](irradiation.md) gives 0.383 barn for the 60 keV exchange channel. This falls inside the [2014 all-event interval](https://arxiv.org/abs/1407.4274) of 0.244–0.629 barn and below the trimmed interval of 0.423–0.893 barn. The [three-neighbor exposure analysis](quantum_validation.md#independent-dose-check) shows why this numerical agreement alone cannot validate a per-carbon hazard. At 55 keV the fitted model predicts 0.337 exchanges/min versus the 0.73 ± 0.16 reported by [Tripathi et al.](https://arxiv.org/abs/1712.08755) under their acquisition conditions. That study supplied the fitted thresholds. The 80 keV conditional samples below cannot replace this calibration. The [Si dimer experiment](https://arxiv.org/abs/1710.09416) observed Si loss and reconstruction after scanning a pair opposite across a ring. The shared-carbon geometry tested here has a different separation. The observed missing Si does not establish a C-ejection probability.

**Thermal tail.** In the archived 48-atom exchange the impulse-only energy is 11.2211 eV and the change in kinetic energy of the moving C is 14.5602 eV. The missing term is the initial velocity dotted with the impulse. As a sensitivity test, integrate just the condition that work reaches 14.5602 eV in the screened law with a longitudinal Gaussian carbon-12 velocity, zero transverse velocity and a 75° cutoff. At 60 keV the result is 0.000131 barn for the classical 300 K variance and 0.002932 barn for the published 320000 m²/s² variance. At 55 keV it is 0.0000000671 and 0.0000186 barn respectively. Solving for the angular onset at each velocity and doubling Gauss–Legendre nodes from 32 to 64 changed these values by less than 10⁻⁸ relative. This is a kinematic diagnostic only. A work threshold cannot classify a trajectory. The scaled maximum-energy convention in the isolated fit is a separate integral.

**Clock separation.** For the archived stationary single-Si preparation at 80 keV, 35 pA, 1.1 Å FWHM, 30 mrad convergence and focus on C32, the retained rate over all nuclei is 252.904/s, giving a mean wait of 3.95 ms. The probability of another retained hit within 320 fs at that rate is 8.09 × 10⁻¹¹. Changing the angular cutoff from 75° to 30° or 120° gives 2312.32/s or 45.18/s. The collision frequency is cutoff dependent. These results alone cannot bound the formation rate of defects or the lifetime of trapped adatoms.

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

### Speed, reproducibility and limits

With one fixed focus, 1 ms dwell and seed 971, the four control-passing libraries took 10–14 ms each to load and executed 64,000–69,000 cached clock draws/s on one CPU process. In 100,000 draws per library the largest deviation from the exact empirical first-mark probability was 1.21 binomial standard deviations. For example, 338 isolated xTB draws yielded exchange versus 354 expected. Resetting Gym and issuing one command per seed gave 1,267–1,404 episodes/s. Repeating the 2,000 seeds 971–2970 reproduced the hash of final coordinates, reward, termination, truncation, event and delivered time for each library. These are warm, repeated 48-atom preparations. New geometries still need offline work. A single 160 fs PBE trajectory for the 15 eV isolated kick took 989 s on 16 MPI ranks.

At the isolated focus the unsampled atoms alone contribute 6.54 retained hits/s. The measured and unresolved cells on C32 cover a further 246.36/s. A large replay count cannot overcome missing coverage. There is no demonstrated multi-step physical model for arbitrary patterns. The next discriminating calculations are provider-specific equilibration and controls, k-point and supercell convergence, matched kicks spanning each thermal and angular boundary, independently sampled held-out cells, and dose-resolved experimental data for known buckling and neighbors. Test the cost of those labels before fitting a potential. Prompt events alone cannot identify slow defect evolution, electronic excitation or healing by external atoms.
