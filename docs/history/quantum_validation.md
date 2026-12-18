# How much can a cheap recoil model save?

This is a validation study of the [experimental event library](quantum_events.md). Its target is a **cross section per specified nucleus**, in barns. A complete beam rate requires the local electron flux times the cross section at **every** illuminated nucleus. One barn equals 10⁻⁸ Å². A stationary 80 keV experiment on one cold preparation cannot supply a 60 keV, room-temperature rate.

See the [reference calibration study](differential_calibration.md) for cross-energy tests, excluded microscopy endpoints and paired configuration bounds.

## Choice of estimator

| Method | Advantage | Failure mode and decision |
|---|---|---|
| Direct elastic draws | Simple, includes every retained channel | Most expensive trajectories go to low-energy deflections. Use as a reference. |
| [Multifidelity importance sampling](https://doi.org/10.1016/j.cma.2015.12.002) | A cheap prediction can direct DFT toward rare outcomes | A hard screening threshold loses false negatives. Keep positive support, log the proposal and divide by it. |
| [Active inference](https://proceedings.mlr.press/v235/zrnic24a.html) | Correct a cheap census with a randomized sample of residuals | An inaccurate classifier can increase variance. Use a fixed, independent audit prefix within each angular band. |
| [Sequential contour or quadrature refinement](https://arxiv.org/abs/1009.5177) | Effective on a smooth, low-dimensional boundary | Rebonding, inversion, ejection and recovery need not be ordered in energy. Use adaptive quadrature for smooth kinematic diagnostics only. |
| [Nuclear-data evaluation](https://arxiv.org/abs/2110.10322) | Fold several competing channels through a common incident spectrum and retain shared systematic errors | Screening and DFT can share a model defect. Keep method, beam, preparation and classification sensitivity separate from sampling intervals. |

For a phase, nucleus and angular cell let $w$ be its integrated screened elastic cross section including phase and azimuth weights. The draw is uniform in integrated cross section within the cell. A common seed and site couple cheap and expensive methods to the same random impulse. For each mark, let $Y$ be the reference indicator and $X$ the screen indicator. Draw $N$ cheap trials and run the first $n$ of those inputs at the reference fidelity. Freeze counts and coefficient $b$ independently of the trials. Sum over cells using

$$
\widehat\sigma=\sum_c w_c [\bar Y_n + b(\bar X_N-\bar X_n)]_c .
$$

The two screen averages have the same expectation even with a biased screen. With $d=b(1-n/N)$ the per-cell variance divided by $w^2$ is $\mathrm{Var}(Y-dX)/n+d^2\mathrm{Var}(X)/(N-n)$, dropping the second term if $N=n$. This includes uncertainty in the cheap integral. We estimate the first variance from pairs and the second from all cheap draws. One pair cannot identify variance. A sample variance of zero after identical outcomes still allows rare events. A signed estimate may fall outside physical bounds. Clipping biases the estimate. No corrected value enters the event clock.

Use `target.paired_estimate(screen, weights, coefficient=.5)` on two `EventLibrary` instances. Only the force protocol and integration step may differ. A failed screen control allows study of prediction error. A failed target control precludes interpretation as a beam-induced rate. In both cases the actual clock still requires all its own controls. Keep all attempted draws including SCF failures. Unobserved cells contribute their entire weight to the uncertainty envelope.

The returned `sampling` interval concerns each **verified** mark on the measured cells. The direct target audit supplies fixed-design Clopper–Pearson bounds, independent of the screen's quality. `including_unknown` allows every unresolved label to be that event and adds missing mass. The union bound spends α over 14 one-sided tails in each positively weighted cell, two for each of five marks plus four possible-event upper tails. The intervals cover the target quantities jointly for that one measure. They do not quantify force-model bias or extend to a different specimen. For optional stopping use `bounds()` with its original spending rule. [Time-uniform inference](https://arxiv.org/abs/2006.04347) on a finite pool still leaves uncertainty in how well that pool represents continuous recoil space.

## An audit where the answer is known

Use the two 14 Å, 80 keV GFN1 libraries as finite populations. Treat SCC-DFTB as an imperfect screen. These are the original strained preparations. One of the two matched draws in each of eight cells is audited. Enumerate all 256 possible selections, including all screen errors. For sampling probability $q_i$ within a cell, use $b\bar X+(Y_i-bX_i)/(2q_i)$. The tilted rule gives weight 2 to a screen hit or unresolved result and 1 otherwise. All designs recover the census in expectation. The values below are **conditional root mean square errors in barns** for verified labels, excluding uncertainty in the census itself.

| Population and mark | Direct | Tilt only | Fixed half correction | Tilt + half correction |
|---|---:|---:|---:|---:|
| Single, exchange | 0 | 0 | 2.474 | 1.840 |
| Single, return | 31.790 | 31.831 | 35.542 | 35.579 |
| Single, inversion | 4.675 | 3.306 | 2.338 | 1.653 |
| Shared C, damage | 32.091 | 32.091 | 32.186 | 32.186 |

Both GFN1 draws in each cell agreed on the exchange indicator. The DFTB screen introduced variance there. Its isolated control also failed in the original study. This comparison checks the estimator only. A favorable result on inversion provides no justification for correcting every channel.

## Independent dose check

[Table I of Susi et al.](https://arxiv.org/pdf/1407.4274#page=20) gives 38 jumps, dose and three neighboring-carbon exposure fractions. The original analysis uses the dose received by the carbon that jumped. A reciprocal mean of those rounded doses gives 0.391 barn, close to the paper's 0.389. AtomFab races all three hazards. In an idealized equal per-neighbor rate model with complete first-jump observation, the likelihood uses the **sum** of all three fluences before each jump. The direction of the jump contributes its share of total fluence. For integrated doses $D_j$ in units of 10⁸ electrons/Å² the common per-carbon maximum likelihood estimate in barns is $38/\sum_j D_j$.

| Dose convention | Total | Common rate | Conditional 95% interval |
|---|---:|---:|---:|
| Cap each fraction at 1 as for the jumping carbon | 289.44 | 0.1313 | 0.0929–0.1762 |
| Use all fractions as tabulated | 327.17 | 0.1161 | 0.0822–0.1559 |

These are alternative interpretations of the same observations. The intervals invert the gamma law for 38 independent exponential waiting doses. With capping, the first and last 19 jumps give 0.2392 and 0.0905 barn. An exploratory equal-rate check using the beta distribution of the first half's exposure share gives two-sided $p=0.0035$. Frame rounding, competing channels, missed reversals, drift, isotope mixtures and collection boundaries can violate this likelihood. The data do not establish a common stationary rate. No outliers were dropped. No new coefficient was fitted to the simulator.

### Cross-source prediction

Use the [Roccapriore five-second recordings](https://doi.org/10.5281/zenodo.10626248) and [second deposit](https://doi.org/10.5281/zenodo.15110658) with the [existing endpoint calculation](quantum_events.md#five-second-experimental-check). Keep the original recording splits and condition on the four retained endpoints. Dose-based exchange alternatives hold the existing fitted loss hazard fixed. The DFT-threshold row uses both thresholds from the comparison in [Tripathi et al.](https://arxiv.org/abs/1712.08755). No parameter is chosen from these scores.

| Single-carbon rate source | Validation mean negative log likelihood | Test mean negative log likelihood |
|---|---:|---:|
| Reported DFT thresholds in the literature integral | 2.004 | 3.880 |
| Literature fit | 0.816 | 1.415 |
| All three, capped | 0.826 | 1.668 |
| All three, raw | 0.840 | 1.714 |
| Jumping carbon only | 0.818 | 1.413 |

Scores are in nats, lower is better. Both registration screens (34 and 35 accepted pairs out of 798) retain just three test endpoints in two recordings. They agree on each test score to within 0.00001 nat and are dependent. Only five validation labels survive each screen. The nominal literature fit omits 21.8% of predicted test mass under four-endpoint conditioning, compared to 7.8% for the capped rate. Neither a precise ranking nor an independent damage calibration follows. Dose data for known multi-Si geometries are still needed. [Published cluster movies](https://arxiv.org/abs/1710.09416) provide mechanism checks without a matched per-site fluence denominator.

## Prospective paired calculations

The prior GFN1 sample put its verified isolated exchanges in the highest angular band. We retained every deflection above the existing 75° cutoff and set two internal splits at $x=0.75$ and $0.97$, where $x=\sin^2(\theta_{CM}/2)$. We fixed the design and seed 20261218 before seeing the new trajectories. At 80 keV with stationary C32 the three cell masses are 126.9954, 25.1751 and 2.4502 barns. The independent first draws give 7.978, 14.522 and 15.424 eV with the associated vector impulses from the moving-target law. The highest band receives a third of the DFT budget despite containing only 1.58% of the retained mass. The design improves coverage of rare backscattering but can sacrifice precision elsewhere.

The first draw per cell is the paired PBE audit. Twelve GFN1 draws per cell include that same first input. Use common random numbers across specimens, zero-impulse controls, the original 160 and 320 fs holds and endpoint minimization. The reference uses GPAW 26.7.0 LCAO DZP PBE at Γ on a nominal 0.20 Å grid and a 1 fs time step. The screen uses tblite 0.8.0 GFN1 at 0.5 fs. This is a **falsification design**. The 0.5 coefficient is a prespecified shrinkage diagnostic. One audit per band cannot estimate its variance. Even if no event were seen, a pointwise one-sided 95% binomial bound below 0.05 barn on the lowest band alone would require 7,608 independent reference draws with no censoring. An unverified cheap negative cannot replace such a bound.

All four 48-site PBE relaxations preserved site identities and the intended threefold graph in a 4 × 3 sheet, 1.42 Å ideal C–C distance and 20 Å vacuum. These are separate preparations from the strained pilot. C32 has one neighboring Si in each of the first two cases, two in the third and three in the fourth. The triangle was held out of proposal design.

| Silicon sites | Relaxed Si height above local neighbors (Å) | Force RMS difference, 0.16 Å grid (eV/Å) | Force RMS difference, 2 × 2 × 1 k mesh (eV/Å) |
|---|---|---:|---:|
| 31 | 0.761 | 0.01065 | 0.25834 |
| 31, 34 opposite in a ring | 0.611, 0.611 | 0.01379 | 0.27441 |
| 31, 33 sharing C32 | 0.516, 0.574 | 0.01104 | 0.24668 |
| 19, 31, 33 around C32 | 0.269, 0.269, 0.343 | 0.01147 | 0.23186 |

Differences are component RMS values at frozen starting coordinates, changing one electronic setting at a time. The denser k mesh produces a 0.33–0.45 eV/Å change in the C32 y force alone. Γ trajectories cannot serve as converged numerical truth.

## Thermal and kinematic checks

The [three-dimensional displacement literature](https://doi.org/10.1103/PhysRevB.105.235419) motivates checking lateral nuclear velocities. At separate GFN1 equilibria, central finite differences of forces at ±0.01 Å give the harmonic Hessian. Symmetrize, remove the three translations, mass-weight and sample each remaining positive mode with mean oscillator energy $\hbar\omega\coth(\hbar\omega/(2k_BT))/2$ at 300 K. The C32 out-of-plane velocity variances are 307,969, 307,940 and 297,377 m²/s² for the isolated, ring and shared cases. Halving the displacement changes the isolated estimate to 307,983. The [published isolated value](https://arxiv.org/abs/1712.08755) is about 320,000. These are finite-cell GFN1 estimates. The three-Si GFN1 minimum lost its starting topology, excluding it from this thermal model.

For a cheap kinematic check, take a stationary-target impulse $\Delta v$, a zero-mean Gaussian velocity with the local mode covariance $C$, and threshold $T$. The probability of work above $T$ at fixed angle is a normal tail with mean $m|\Delta v|^2/2$ and variance $m^2\Delta v^T C\Delta v$. Integrate against the screened angular density with adaptive quadrature and a periodic azimuth rule. Doubling 16 azimuth nodes changed every listed isolated value by less than 10⁻¹² barn. This approximation freezes the impulse and scattering density while varying the initial velocity.

| keV | Work ≥ 13.04 eV | Work ≥ 14.44 eV | Work ≥ 14.8 eV | Work ≥ 16.9 eV |
|---:|---:|---:|---:|---:|
| 55 | 0.01537 | 0.0000340 | 0.00000502 | 4.14 × 10⁻¹² |
| 60 | 0.3444 | 0.00464 | 0.00114 | 2.51 × 10⁻⁸ |
| 80 | 17.591 | 8.071 | 6.152 | 0.448 |

These **overlapping kinematic tail integrals** are in barns. No event labels are assigned. At 60 keV the 14.8 eV tail falls to 0.000843 barn with longitudinal velocity alone. Changing the threshold from 14.8 to 13.04 eV increases the full three-dimensional integral by about 300 times. The thresholds illustrate sensitivity to energy scale. The published maximum-energy prescription, kinetic work on a moving target and the outcome of a verified trajectory are distinct observables.

For an independent moving-target check we evaluated the actual boosted impulse and the differential cross section from the instantaneous nuclear velocity. Sixteen independent scrambled Sobol replicates of 4,096 draws each used $x=1-(1-x_{min})u^3$ with its Jacobian. A five-component Gaussian mixture puts one fifth of the draws at the original velocity law and the rest near the four longitudinal work thresholds. The weight divides by the **whole mixture** density. Azimuth is uniform. This check estimates the same work exceedances with the boost and moving scattering density restored. It does not call an interatomic potential.

| keV | ≥ 13.04 eV (barn) | ≥ 14.8 eV (barn) | ≥ 16.9 eV (barn) |
|---:|---:|---:|---:|
| 55 | 0.01509 ± 0.00039 | (5.36 ± 0.25) × 10⁻⁶ | (4.30 ± 0.32) × 10⁻¹² |
| 60 | 0.3484 ± 0.0038 | 0.001172 ± 0.000024 | (2.50 ± 0.15) × 10⁻⁸ |
| 80 | 17.62 ± 0.07 | 6.139 ± 0.030 | 0.444 ± 0.005 |

Errors are one standard error across scrambles. At every energy the angular normalization agreed with the independently evaluated integrated cross section within one standard error. Efficient tail integration is feasible. Neither that check nor a narrow statistical error determines which atoms actually exchange.

## What the matched calculations showed

All four primary PBE controls and all four corresponding GFN1 controls held their starting basins through 320 fs and relaxation. The trimer GFN1 control began at the **PBE minimum**. The independent GFN1 minimization starting from the ideal lattice had instead reconstructed. This dependence on preparation rules out pooling by graph alone.

### Reference outcomes at 80 keV

| Geometry | 7.978 eV | 14.522 eV | 15.424 eV |
|---|---|---|---|
| Isolated | Return | Unresolved after relaxation | Unresolved across holds |
| Opposite in ring | Return | Return | Persistent bond damage |
| Shared carbon | Return | Open-grid limit | Open-grid limit |
| Trimer | Return | Open-grid limit | Open-grid limit |

For isolated Si, the middle draw showed a broken bond in both windows. That specific loss failed the relaxed-product test even though the minimized product remained defective. In the upper draw the C and Si identities appeared swapped at 160 fs, with four neighbors on Si. Only the final one of twenty consecutive 16 fs windows met the reciprocal threefold condition. Its relaxed Si was at site 32 and C32 at 31, maximum force 0.01939 eV/Å. This is evidence for delayed rebonding. The primary mark remains unresolved. For the opposite pair the upper draw met the broken-bond test in both windows and after relaxation (0.01763 eV/Å).

Halving the PBE step over the first 10 fs reduced maximum energy excursions from 0.09444 to 0.01918 eV for the isolated low draw and 0.02387 to 0.00562 eV for the upper draw. The largest deviations at common times were 0.00266 and 0.00107 Å. This short test checks integration around peak forces. It cannot establish convergence of the final channel. For the upper draw at 90 fs, relative energies on 2 × 2 × 1 and 3 × 3 × 1 meshes shifted by +0.207 and +0.157 eV from Γ in the isolated case and +0.305 and +0.230 eV for the opposite pair. These systematic differences are separate from all sampling intervals.

### Return and preparation history

All five verified returns in the primary PBE sample retained 3.51–7.18 eV of excess internal kinetic energy relative to their unforced controls, averaged over 145–160 fs after removing center-of-mass motion. The RMS position difference from the control at 160 fs was 0.130–0.338 Å after translation alignment. Minimizing both endpoints reduced it to 0.004–0.032 Å. The graph can recover while the sheet remains excited. An isolated NVE cell cannot predict heat escape to a support. The [first-change clock](quantum_events.md#what-the-clock-integrates) assumes a renewed preparation after a return. Verifying that assumption requires a cooling and re-equilibration test at the relevant inter-impact delay.

### Cross sections at C32

Each entry is in barns and lists **exchange / return / damage / inversion / unresolved**. The direct column integrates the three reference draws. The screen integrates all 36 cheap draws. The final column is the signed statistical correction. Each vector sums to 154.621 barns up to rounding. A zero denotes no resolved mass in that sample.

| Preparation | GFN1 screen | PBE direct | Corrected diagnostic |
|---|---|---|---|
| Isolated | 0.41 / 122.71 / 0 / 2.10 / 29.41 | 0 / 127.00 / 0 / 0 / 27.63 | 0.20 / 124.85 / 0 / 1.05 / 28.52 |
| Opposite | 0.20 / 114.22 / 30.17 / 0 / 10.03 | 0 / 152.17 / 2.45 / 0 / 0 | 0.10 / 145.78 / 16.31 / 0 / −7.58 |
| Shared | 0 / 21.17 / 27.46 / 0 / 106.00 | 0 / 127.00 / 0 / 0 / 27.63 | 0 / 137.58 / −49.77 / 0 / 66.81 |
| Trimer | 0 / 0 / 35.94 / 0 / 118.68 | 0 / 127.00 / 0 / 0 / 27.63 | 0 / 127.00 / 17.97 / 0 / 9.65 |

The direct audit's simultaneous 95% sampling interval for verified exchange is [0, 154.437] barns per geometry. Allowing unresolved marks raises the upper end to 154.470 except for the opposite pair. The corresponding damage interval for that pair is [0.003, 154.440]. At 35 pA and 1.1 Å FWHM centered on C32, the opposite-pair direct damage contribution is 3.904/s with an interval spanning approximately 0.005–246/s. Other illuminated nuclei add **uncharacterized collisions** at 9.57–11.88/s across the four specimens. These are conditional model contributions at the specified cutoff, unsuitable as calibrated rates. The negative entries show that the screen correction is too noisy here.

For isolated versus opposite GFN1, 4 of the 36 matched pairs have different resolved marks and 21 have at least one unknown. The difference in verified damage contributions is +30.17 barns with a paired sampling standard error of 14.72 barns. Reassigning unknowns adversarially on these same draws gives a finite-sample difference range of +0.76 to +40.20 barns, **before** sampling error. For shared versus trimer, 35 pairs have at least one unknown. A nearest-neighbor count misses variation in the first comparison. The second is too censored for a transfer test.

### Was the grid censoring real damage?

Rerun the four failed PBE draws from time zero with a wider open slab and the **same impulse**, including a new unforced control for each geometry. Shift the prepared geometry by 16 Å in the 52 Å cell or 22 Å in the 64 Å cell. Both unforced controls survived 320 fs and relaxation. The maximum initial force on the translated shared-carbon sheet was 0.020003 eV/Å. Its relaxed control reached 0.01298 eV/Å. The trimer control reached 0.01492 eV/Å.

| Geometry | Work (eV) | Last common time (fs) | Largest position difference over overlap (Å) | Peak height in wider slab (Å) | NVE excursion (eV) |
|---|---:|---:|---:|---:|---:|
| Shared, 52 Å | 14.522 | 110 | 0.0022 | 17.28 | 0.0192 |
| Shared, 52 Å | 15.424 | 90 | 0.0117 | 22.85 | 0.0379 |
| Trimer, 64 Å | 14.522 | 80 | 0.0061 | 23.47 | 0.0298 |
| Trimer, 64 Å | 15.424 | 60 | 0.00084 | 28.59 | 0.0397 |

**All four wider runs verified outward ejection of C32** (persistent atom index 33 in both structures) at both holds. Initial forces differed by at most 0.00461 eV/Å between slabs, but near the small grid edge the difference reached 0.502 eV/Å. Keep the four original failures in the primary audit. These repeats were selected because the original runs failed. They identify a damage mechanism without measuring a new population rate.

Repeat all 36 GFN1 inputs plus the control per geometry. In the larger cells every previous image-boundary failure (15 shared, 16 trimer) became a verified ejection. Both controls passed. Each geometry had 16 ejections and four persistent bond-damage outcomes. The shared pair also had two returns. **Equal damage counts gave different weighted contributions** of 36.20 and 44.69 barns, with 97.25 and 109.93 barns unresolved respectively. The difference of 8.49 barns had a paired standard error of 24.79 barns. Allowing all assignments of unresolved marks on these same draws gives −88.77 to +118.42 barns before sampling error. Composition and vacuum both changed across geometries. The data do not identify a transferable correction for cluster size.

### Reproduce the correction without a force engine

Use two trusted libraries with the same preparation and audit design. The following small example uses the distributed strained pilot to check the estimator. The two original libraries contain equal sample counts, so the full audit reproduces the direct estimate exactly. The failed DFTB control stays visible in the result.

```python
from importlib.resources import files
import numpy as np
from atomfab_gym.simulation.quantum_events import EventLibrary

root = files("atomfab_gym.data")
target = EventLibrary.load(root.joinpath("recoil_80keV_xtb_single.json"))
screen = EventLibrary.load(root.joinpath("recoil_80keV_dftb_single.json"))
weights = np.where(target.structure.site[None, :, None] == 32,
                   target.study.sections * 1e8, 0.)
audit = target.paired_estimate(screen, weights)
print(audit["target_controls"], audit["screen_controls"])
print(audit["channels"]["exchange"])
```

## A targeted first-principles check

After the cheap isolated study, reserve the already selected first draw in the highest angular band and select **one** of its eleven remaining inputs. Assign one quarter of the proposal to a uniform draw over all eleven and three quarters to a uniform draw over the two GFN1 exchanges. This protects against screen false negatives. Seed 20261219 selected replicate 8 with probability 0.397727. Only the proposal depends on the screen. PBE receives exactly the original scattering impulse.

The selected 80 keV draw delivered 15.51685 eV at a polar recoil angle of 7.10° to +z. The beam stayed normal. The trajectory held the reciprocal Si31–C32 swap over both verification windows, with eleven consecutive threefold exchange blocks of 16 fs at the end. The relaxed product retained the exchange. Maximum residual force was 0.01966 eV/Å, and the NVE excursion was 0.03847 eV. This establishes a mechanism for the specified preparation and numerical settings. It does not establish the frequency of such events.

Let $J$ denote that selected replicate, with probability $q_J$. The signed estimate of the **highest band's** contribution only is

$$
\frac{w}{12}\left[b\sum_{i=0}^{11}X_i+(Y_0-bX_0)+\frac{Y_J-bX_J}{q_J}\right].
$$

Its expectation over the selection is the equally weighted PBE census of the twelve fixed inputs, regardless of prediction errors. The exchange diagnostic is 0.461 barn. Even before uncertainty from drawing this pool, ten reference labels are missing. The finite-pool verified contribution can be anywhere from 0.204 to 2.246 barns. One selection cannot estimate its own variance. Do not add this number to the primary estimate, normalize the signed vector, or insert the record into a clock as an ordinary draw.

The installed [audit archive](../../atomfab_gym/data/paired_recoil_audit.json) contains both matched prefixes, unforced controls, the proposal, the independent selected record and trajectory hashes. The selected record stays outside both prefixes. To reproduce the primary analysis and the selection, use the imports above and run

```python
import json

audit = json.loads(root.joinpath("paired_recoil_audit.json").read_bytes())

def load_prefix(data):
    from atomfab_gym.simulation.quantum_events import RecoilStudy
    return EventLibrary(RecoilStudy(**data["protocol"]), data["records"],
                        controls=data["controls"])

target, screen = load_prefix(audit["target"]), load_prefix(audit["screen"])
w = np.where(target.structure.site[None, :, None] == audit["site"],
             target.study.sections * 1e8, 0.)
print(target.paired_estimate(screen, w, coefficient=audit["coefficient"]))
selection = audit["selected"]
rng = np.random.default_rng(selection["seed"])
replicate = 1 + rng.choice(11, p=selection["proposal"])
record = selection["record"]
assert record["key"][-1] == replicate
print(record["outcome"], target.study.draw(record["key"]))
```

### When would targeting save calculations?

We can test the design without assigning any of the ten unknown PBE labels. Let $h$ be the verified exchange indicator of the other screen hit and $k$ the number of verified PBE exchanges among the nine remaining screen negatives (including unresolved screens). For the **original** one-draw experiment conditional on the finite population, the variance in units of $(w/12)^2$ is

$$
V_{\mathrm{tilt}}=0.5/q_{\max}+k/q_{\min}-(h+k)^2,\qquad
V_{\mathrm{uniform}}=11(1+h+k)-(1+h+k)^2 .
$$

These follow from the second moment of a single inverse-probability residual. Uniform here means one additional direct PBE label with no correction. The tilted design has smaller error **only if $k=0$**. In that case its root mean square error is 0.104–0.229 barn versus 0.646–0.866 for uniform. With even one missed exchange, it rises to 1.311–1.358 versus 0.866–1.000. These ranges are sensitivity to $h$, not confidence intervals. The successful selection alone cannot show a cost saving.

## Thermal challenge at 60 keV

Use the isolated GFN1 minimum and harmonic quantum position and momentum variances at 300 K. Draw independent Gaussian amplitudes of the positive modes after removing translations. Condition on C32's initial normal velocity in units of its own standard deviation. Draw eight phases in each of four strata split at 1.5, 2.75 and 3.75. The phase generator uses NumPy seeds `[39184, i]` for indices 0 through 31. Each phase supplies one impulse in each of three full-azimuth bands, split at $x=0.90$ and $0.97$ with the original 75° cutoff and seed $46352+i$. Every draw uses the instantaneous velocity for both scattering and momentum transfer. The study excludes C32 speeds above 0.1 Å/fs. A union bound on the three Gaussian components gives excluded phase probability below $1.1\times10^{-15}$. This is a model support restriction.

All 32 unforced controls passed. Weight each shot by its velocity stratum probability times the moving-target angular mass divided by eight. Estimate standard errors across independent **phases within strata**, keeping the three impulses on each phase together. For simultaneous 95% bounds, spend 0.05 over 14 one-sided tails in each of 12 velocity–angle cells. Multiply the binomial limits by conservative bounds on the integrated angular mass for allowed velocities, then by the stratum probabilities. Bound the positive scattering factors separately using extrema of target-frame momentum, speed, screening and relative flux. This allows correlation between the event and the mass within a cell. The observed total is 275.270 barns. The upper bounds can exceed that sample total because the phase distribution is random.

| GFN1 outcome | Count | Weighted barns | Standard error | Simultaneous interval, barns | Upper limit allowing unknowns |
|---|---:|---:|---:|---:|---:|
| Exchange | 2 | 0.000262 | 0.000172 | 0.00000344–175.573 | 209.596 |
| Return | 45 | 237.815 | 30.036 | 64.333–275.193 | 275.371 |
| Damage | 3 | 1.423 | 1.384 | 0.000423–176.956 | 210.944 |
| Inversion | 1 | 0.0947 | 0.0947 | 0.0000282–175.665 | 209.644 |
| Unresolved | 45 | 35.937 | 30.181 | 0.142–209.596 | — |

Of the 45 unresolved outcomes, 20 disagreed across windows, 19 lost the original bond-loss signature on relaxation, five had invalid or unstable structures and one had a coordination defect. Only phases 24 and 27 produced verified GFN1 exchanges. Their starting normal velocities were 4.07 and 3.87 standard deviations above zero. Kinetic work was 14.321 and 14.461 eV. Neither exceeded 14.8 eV. All three verified GFN1 damage events occurred below 13.04 eV. A hard work threshold would miss entire channels in this screen. Neither the raw counts nor the cross sections validate a dose response in the experiment.

As a scale check, the capped three-neighbor dose interpretation above gives about 500 times the resolved GFN1 exchange contribution. Reassigning just 0.36% of the unresolved sample mass to exchange would close that gap. No such reassignment is made. This comparison assumes equivalent neighbors, a matching thermal ensemble and negligible omitted mechanisms. None has been established. The sampling interval already spans the dose estimate, so these data can neither validate nor exclude that rate.

### Kinematic importance sampling

Freeze a one-draw proposal with equal shares proportional to the physical weights over all inputs, the subset with work ≥13.04 eV and the subset with work ≥14.8 eV. Keep the unconditional component to cover every input. Test this proposal on the known cheap census by summing its exact single-draw variance over all 96 choices. Compared to drawing in proportion to physical mass alone, the root mean square error in barns falls from 0.269 to 0.0171 for GFN1 exchange but rises from 19.74 to 34.25 for damage and from 94.38 to 373.80 for return. These errors describe the screening census only. A useful proposal for correcting that census must target **disagreement** with the reference across all important channels.

Seed 20261220 selected phase 1, first angular band, with probability 0.0365703, physical weight 30.2001 barns and work 10.2495 eV. PBE retained the unforced preparation and verified a return after the impact. GFN1 disagreed across its two windows. Both providers used the same displaced positions, velocities and impulse. This tests the response of PBE to the GFN1 harmonic preparation. It does not sample a PBE equilibrium ensemble.

For known weights $w_i$ on this fixed pool and selection probability $q_i$, the signed one-draw estimate uses

$$
\sum_i w_i X_i + w_J(Y_J-X_J)/q_J .
$$

The correction moved 825.810 barns from unresolved to return. This gives −789.873 and 1063.625 barns respectively, impossible as physical cross sections. The **expectation over the randomized audit** still equals the finite PBE census. A single audit gives no variance estimate and does not validate the unchanged exchange or damage terms. Even on these 96 fixed inputs, 245.07 barns remain unmeasured by the randomized PBE audit. Clipping or counting only the observed returns would obscure that failure.

### Two mechanisms on one thermal preparation

A separate post-selected check used phase 27, the only preparation with both GFN1 bond damage and exchange at different sampled impulses. Reuse its two impulses (10.006 and 14.461 eV work) and a common unforced PBE control. This check lies outside every rate calculation. **The control failed.** Its energy excursion reached 0.10108 eV at 294 fs, above the original 0.10000 eV limit, before the second hold finished. Neither impact can validate a beam-induced transition on this phase.

To diagnose that failure, restart only 280–294 fs at identical unforced positions and velocities. Use the force-consistent electronic free energy plus nuclear kinetic energy. The table gives energy losses over this segment in eV.

| Original trajectory | Fresh electronic start, 1 fs | Tighter electronics, 1 fs | Tighter electronics, 0.5 fs |
|---:|---:|---:|---:|
| 0.02108 | 0.02103 | 0.01501 | 0.00383 |

Tightening reduced the energy and density convergence thresholds from 0.0005 eV and 0.0001 electrons per valence electron to 0.000001 in each unit. With those settings halving the timestep reduced local energy variation by about fourfold. The largest position difference at common times was 0.00097 Å. This short segment identifies numerical sensitivity. It cannot establish full-path convergence or replace the failed preparation.

Even as structural diagnostics, both PBE impacts remained unresolved. The lower-work impact showed bond damage at 160 fs but returned by 320 fs and relaxed to the original sites. In the other trajectory, both holds showed bond damage. The original bond loss did not survive minimization. Si reached site 32, but C32 had no valid site assignment and the product remained defective. A target-site occupancy check alone would have been misleading.

## Decision for the event library

The primary 80 keV array used 91.85 allocated CPU-hours for 12 PBE impacts and four controls, including the grid failures. The paired GFN1 jobs used 11.07 allocated CPU-hours for 144 impacts and four controls. These totals use allocated CPUs times job wall time, excluding setup, separate convergence tests, subsequent audits and repeats. They reflect this hardware and batching. Cheaper trajectories make screening practical. The scarce quantity is reliable reference information per CPU-hour.

Keep **mechanism evidence**, **conditional numerical predictions** and **experimentally supported rates** separate. The targeted audit found a verified reciprocal exchange. The wider slabs resolved a competing damage channel. Neither result licenses an absolute-rate clock for an arbitrary specimen. Withhold quantitative deployment even for the isolated site at 60 keV. In particular, do not extrapolate by silicon count, transfer cold labels to thermal phases, or add fitted and simulated hazards for the same collisions.

The next economical design would proceed in this order.

1. Resolve energy drift and k-mesh sensitivity on matched controls and representative paths. Check in-plane size, vacuum, thermal preparation and the survival of the relaxed basin. Increasing the sample count at a failing numerical setting cannot fix those errors.
2. Use independent pilots to predict **squared reference residuals** for exchange, return, damage, inversion and unresolved marks. For input weight $w_i$, expected cost $c_i$ and residual vector $R_i$, a proposal proportional to $w_i\sqrt{E[\|R_i\|^2]/c_i}$ minimizes the product of the inverse-weighted second moment and mean cost by Cauchy–Schwarz. Retain an explicit positive physical-mass component, record each actual selection probability before calculating its label and reserve independent audits. A poor pilot can hurt efficiency. Compare error at equal cost against direct stratification before adopting this proposal.
3. Require external dose and outcome data for the same geometries and independent tests of re-equilibration, competing reactions, the angular cutoff and successor states. Compare entire held-out arrangements. Retain unknown hazards wherever coverage or physical support fails.

No signed diagnostic updates a transition table. The simulator, default synthetic dynamics and literature-based clock retain their separate meanings. No fabrication agent or general-purpose potential was trained.
