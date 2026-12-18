# Can an experimental reference calibrate a new silicon arrangement?

**Use the reference to test a prediction. Keep quantitative rate transfer disabled.** Taking differences helped with projected geometry and some electronic energies. It did not consistently predict the ordering of configurations, branching between damage and exchange, or the experimental dose response. The [event library](quantum_events.md) now compares two preparations without changing either clock. No new DFT irradiation trajectories were required.

## Which error might cancel?

For a measured reference $r$ and a new arrangement $a$, consider the prediction $T_a=T_r^{\rm fit}+(T_a^q-T_r^q)$ for a threshold $T$. Only a **shared** error cancels. A variance estimate for the difference must include the covariance of the two errors. A common scale factor on both cross sections is a different hypothesis because the scattering integral depends nonlinearly on threshold and velocity.

[Quantum energy correction](https://arxiv.org/abs/1503.04987) motivates learning residuals. [Uncertainty in empirical DFT corrections](https://perssongroup.lbl.gov/papers/wang_framework_quantifying_2021.pdf) motivates separating experimental error from uncertainty in the correction. [Multifidelity methods](https://arxiv.org/abs/1806.10761) retain independent expensive checks. [Calibration with model discrepancy](https://www.tonyohagan.co.uk/academic/pdf/simmach.pdf) explains the risk of confusing parameter error and model error. Four alternatives guided this test.

| Candidate | Test and limitation |
|---|---|
| Multiply rates by a reference factor | Transfer the jump scale from 55 to 60 keV. A constant bias in energy need not give a constant rate ratio. |
| Shift the reaction thresholds | Anchor the jump channel and predict the other energy and damage. A common shift preserves the width of the exchange window. |
| Add quantum differences | At identical coordinates compare providers and k meshes, then challenge the ordering on a trimer and a fourfold preparation. Frozen energies are evidence about forces and bonding. They do not measure a recoil threshold. |
| Transfer a ratio of event integrals | Needs a strictly positive bounded reference rate, adequate angular coverage and evidence of a common multiplicative bias. None of the new paired audits meets all three requirements. A free discrepancy function could absorb beam normalization and detection error without identifying either. |

## What the excluded images contain

The two [Roccapriore deposits](https://doi.org/10.5281/zenodo.10626248) and [updated example](https://doi.org/10.5281/zenodo.15110658) contain five controller archives and a separate 13-frame RGB montage and movie. The latter lack the per-command exposure ledger required here. We verified the seven source hashes and retained the [original recording splits](quantum_events.md#five-second-experimental-check). Each of the 798 recorded five-second commands at 60 keV had one detected Si before and after. These data cannot validate interacting substitutional Si rates. [Published multi-Si sequences](https://arxiv.org/abs/1710.09416) show possible mechanisms but lack a matched fluence denominator for our arrangements.

A local question survives failed frame registration. Do both images support a threefold or fourfold **projected** neighborhood? For each frame use detected carbon positions within 2 Å of Si. Require radii ≥1.1 Å, a 0.15 Å shell gap and angular spacings within 30° of a regular shell. On the Si-centered raw MAADF image, smooth with a 0.10 Å Gaussian standard deviation. Average the intensity over radii 1.35–1.85 Å at 144 angles. Correlate this angular trace with the threefold and fourfold cosines aligned to the nearest detected neighbors. Require central contrast ≥4 annular standard deviations, correlation ≥0.4 and a lead ≥0.15 over the alternate symmetry. Thresholds were chosen on training images. Images and detections share the same source. This check is not an independent chemical label.

Of 852 frames, 228 passed as threefold, 385 as fourfold and 239 were unresolved. Both ends passed for 474 commands, including **450 of the 764 previously excluded** (336 geometry, 105 registration and nine one-hop exclusions). Only 24 of the original 34 endpoints passed this different screen. No label was added to the position-transition dataset.

| Projected transition | Pairs | Fraction among known endpoints with that start | 95% recording bootstrap range |
|---|---:|---:|---:|
| Three to four | 12 of 150 | 8.0% | 3.7–14.4% |
| Four to three | 8 of 324 | 2.5% | 0.85–4.65% |

Resample 54 complete acquisitions 20,000 times with seed 71989. These intervals describe variation among recordings conditional on selection. Of 215 accepted threefold starts, 65 had missing endpoints. Arbitrary assignment of those endpoints alone permits 12/215 to 77/215 (5.6–35.8%) before sampling or classifier error. Six forward changes and one reverse change persisted for two frames on each side. Only **Exp023, frames 14–17**, retained the same sequence at all nine combinations of 1.9, 2.0 and 2.1 Å cutoffs and −0.10, 0 and +0.10 Å annulus shifts. Counts of forward pairs varied from 4 to 12. A five-second endpoint can include multiple jumps, imaging exposure, healing or a missed carbon. It cannot identify ejection. [Susi et al., Fig. 4](https://arxiv.org/pdf/1407.4274#page=9) also observed recovery from fourfold coordination.

### A positive but limited differential result

Compare the PBE isolated minimum with a separate relaxed vacancy preparation. Remove C32, place Si31 at the midpoint and relax the 47-atom cell. Four carbon neighbors lay within 2 Å. This preparation remains outside the substitutional clock. The **projected** mean Si–C radii were 1.605 and 1.886 Å, a difference of +0.281 Å. For each recording with both accepted motifs, compare its fourfold mean with its own threefold mean plus this difference. Give each recording equal weight.

| Split | Recordings | Observed difference (Å) | Raw PBE fourfold mean absolute error (Å) | Anchored error (Å) |
|---|---:|---:|---:|---:|
| Training | 13 | +0.254 | 0.215 | 0.053 |
| Validation | 6 | +0.249 | 0.224 | 0.042 |
| Test | 7 | +0.194 | 0.240 | 0.087 |

The test recording bootstrap range for the difference was 0.153–0.232 Å (20,000 draws, seed 4484). Simply using the training fourfold mean gave 0.029 Å test error. Nominal magnification, finite resolution, the distance cutoff and assigning a motif by geometry can all bias measured lengths. Even this favorable example does not establish a quantum advantage over a measured baseline.

## Transfer between energies and reaction channels

We recovered bin counts from the vector bars in [Tripathi et al., Fig. 5](https://arxiv.org/pdf/1712.08755#page=10) and checked the [published figure](https://pmc.ncbi.nlm.nih.gov/articles/PMC6089495/figure/fig5/). The 55 keV bars sum to the reported 102. At 60 keV they sum to **177**, with 144 in the first two bins. The text gives 164 and 136. Keep the two summaries separate. The original literature parameters are unchanged.

Under independent exponential waiting times grouped in bins of width $h$, let $n$ be the number of events and $m$ the sum of zero-based bin indices. The fitted rate is $-\log(m/(m+n))/h$. Invert the negative-binomial distribution of $m$ for conditional 95% intervals. At 55 keV the feedback histogram uses 50 s bins. At 60 keV a 10 s exposure block is treated as an interval containing a first hit. Missed reversals, feedback delays, isotope mixtures, frame time and conditioning on observed jumps can violate both assumptions.

| keV | $n$ | $m$ | Fitted jumps/min | Nominal effective barns per targeted C |
|---:|---:|---:|---:|---:|
| 55 | 102 | 295 | 0.356 [0.290, 0.430] | 0.02739 [0.02229, 0.03303] |
| 60 | 177 | 195 | 3.875 [3.311, 4.487] | 0.29787 [0.25447, 0.34486] |

These are sensitivity calculations. The 55 keV fitted rate differs from the reported 0.73/min. Even the lower bin edges total 14,750 s, limiting the pooled count/time ratio to 0.415/min. The published average could use a different weighting. At 60 keV the conditional probability of a maximum wait at least as long as observed is 0.000282 under the common geometric law (uniform compositions of $m$ into $n$ parts). We retained the long waits. The homogeneous clock is questionable.

Conversion assumes 35 pA, 26% of electrons visiting a 2.6194 Å² area and one targeted carbon. Combining the reported 25–45 pA range with the sampling endpoints expands the 55 and 60 keV ranges to 0.0173–0.0462 and 0.198–0.483 barns. This envelope does not cover unknown target fraction or beam shape.

Using the existing literature integral with carbon-12 and 320,000 m²/s² longitudinal variance, start at 14.8 and 16.9 eV. Fit only exchange at one energy. The scale model multiplies both channels. The shift model adds one offset to both thresholds. The published two-threshold fit saw both energies and is excluded from independent calibration.

| Reference | Energy predicted | Scaled exchange (barn) | Shifted exchange (barn) |
|---|---:|---:|---:|
| 55 keV histogram | 60 | 1.968 | 0.405 |
| 60 keV histogram | 55 | 0.00415 | 0.01793 |
| 60 keV scan, all three neighbors | 55 | 0.00183 | 0.00587 |
| Same scan, jumping neighbor alone | 55 | 0.00544 | 0.02614 |

The last two rows use the [same 38 jumps under different dose conventions](quantum_validation.md#independent-dose-check). The apparent success of one convention disappears under the competing-neighbor likelihood. With the 55 keV anchor, the shift is −1.776 eV. It predicts 0.00222 damage events per exchange at 60 keV. The eight conversions and 38 jumps in the scan would give 0.211 [0.085, 0.458] under equal at-risk exposure and detection, using exact binomial odds. The 55 keV one loss and 102 jumps would give 0.0098 [0.00025, 0.0559]. The scan and spot channels have different exposure and detection histories. These odds challenge a universal shift, without establishing an absolute knock-on rate. Even separate 60 keV thresholds fitted to the scan counts predict 55 keV odds of 0.102–0.108 depending on the dose convention.

On the original three held-out registered endpoints in two recordings, the 55 keV shift gave mean conditional negative log likelihood 1.411 nats versus 1.422 for scaling and 3.880 for uncorrected DFT. The first two omitted 20.6% and 47.0% of predicted mass when conditioning on four observable endpoints. Changing assumed probe FWHM from 2.982 to 1.1 Å raised the shifted score to 6.157. The split cannot identify a winner or independently calibrate damage.

## Do electronic errors actually cancel?

Use the [prior 80 keV preparations and recoil paths](quantum_validation.md#prospective-paired-calculations), the randomized thermal check and the post-selected thermal diagnostics. Recompute only missing electronic energies. The new GPAW calculations used 34 single points (10 Γ, 24 on 3 × 3 × 1) and one fourfold relaxation. No extra DFT impact trajectory was run. For the 35 geometries, compare PBE LCAO DZP, GFN1-xTB and SCC-DFTB with [matsci parameters](https://github.com/dftbparams/matsci/tree/57016b4363fd6180f6edff662e5fbaa95276b4bd/skfiles) at 300 K electronic temperature. Retain the original 20 Å slab, periodic in the sheet, fixed +z incidence and the same coordinates for each provider. Central differences at ±0.0001 Å agreed with both cheaper methods' vertical forces within 0.00005 eV/Å at three probes.

For method $m$ and geometry $g$, calculate the energy change $W_m(g)$ between the starting coordinates and a specified snapshot. This removes absolute energy offsets and avoids subtracting total energies of different compositions. Test $W_m(g)+W_{K}(r)-W_m(r)$ against $W_{K}(g)$, where $K$ is the denser PBE mesh and $r$ the corresponding isolated snapshot. Keep coefficient one throughout. This comparison uses PBE-generated coordinates, so success tests the energy on that path only. It cannot show that cheap dynamics would follow the same path. The denser mesh is an independent numerical check within PBE, not experimental truth.

| Comparison | Cases | PBE Γ | GFN1-xTB | SCC-DFTB |
|---|---:|---:|---:|---:|
| Frozen +z displacement, 1.42 Å | 4 | 0.147 → 0.147 | 0.328 → 0.703 | 0.543 → 1.086 |
| Actual paths at 30 fs | 9 | 0.111 → 0.088 | 0.421 → 0.222 | 0.772 → 0.418 |
| Upper-band paths at 90 fs | 2 | 0.116 → 0.116 | 0.723 → 0.723 | 0.761 → 0.794 |
| Held-out trimer, +z and 30 fs paths | 4 | 0.060 → 0.094 | 0.306 → 0.232 | 0.464 → 1.111 |

Entries are mean absolute errors in eV before → after anchoring. Rows overlap. The 30 fs comparisons cover the opposite pair, shared carbon and trimer at 7.978, 14.522 and 15.424 eV. GFN1 predicted the sign of all nine changes, with maximum anchored error 0.477 eV. At 90 fs the trimer had already hit the original grid limit, so it is absent. At 30 fs in the upper band, changing the comparison mesh from 2 × 2 × 1 to 3 × 3 × 1 changed the three contrasts by 0.00036, 0.00243 and −0.0411 eV. This is a sensitivity check, not a convergence bound.

For a 1.42 Å normal displacement, the fourfold-minus-threefold difference was −0.697 eV with denser PBE, +0.849 eV with GFN1 and −0.031 eV with DFTB. The [published dynamic knock-on difference](https://arxiv.org/pdf/1407.4274#page=8) for these coordinations is approximately **+0.250 eV** (17.125 versus 16.875). A frozen displacement omits relaxation and momentum redistribution and even the PBE sign differs. An additional rigid oblique probe brought the reference C and Si within 0.662 Å, violating the existing 0.85 Å collision check. It is excluded from transfer. The actual low-energy oblique path stays in the comparison.

For the 60 keV randomized thermal input, using the isolated 80 keV anchor from the same center-of-momentum angular interval reduced the 30 fs GFN1 discrepancy from 0.345 to 0.300 eV and DFTB from 0.770 to 0.124 eV. On the two post-selected paths GFN1 error grew from 0.054 to 0.226 eV on one and fell from 0.711 to 0.067 eV on the other. Their [control failed](quantum_validation.md#two-mechanisms-on-one-thermal-preparation). No event labels follow from those electronic comparisons.

### Why a shifted threshold is insufficient

At the published fit, increasing the exchange threshold by 0.216 eV at 55 keV or 0.288 eV at 60 keV halves the isolated-model exchange cross section. For the loss threshold the corresponding changes are 0.169 and 0.215 eV. These are sensitivities of the literature integral. Substituting frozen-energy errors into it as if they were threshold errors would be unjustified.

As a more direct test, give a scalar threshold model **every advantage**. Sort all resolved returns, exchanges and damage in a preparation by work and choose the two cut points minimizing misclassified physical mass on exactly those draws. Exclude inversion and unresolved marks from that diagnostic only. For 60 keV thermal GFN1 the best ordered rule still misses 1.423 barns out of 239.238 classified barns. The three damage events lie below both exchanges. Using final normal kinetic energy, total kinetic energy or the angular fraction times the longitudinal maximum leaves the same minimum error. Impulse energy alone fares slightly worse. For 80 keV GFN1 the best work rule misses 19.179 of 144.596 barns for the opposite pair and 10.583 of 48.626 for the shared carbon. These are in-sample contradictions to deterministic ordering in the screen. They are neither error bars on nature nor an evaluation of an independently trained predictor.

## Comparing event libraries

Use the same electronic protocol, cell, temperature, cutoff, keyed draws, angular grid and verification rules for both libraries. Match the struck **site**, even when adding Si changes its atom index. Struck species and phase velocities must match. Other atoms may have different coordinates or species. Both zero-impulse controls must pass. Use prespecified, equal counts in corresponding cells. The method cannot detect post-selection or hidden failed trials.

This example runs on the packaged 14 Å pilot. It does not require a force provider. The table below uses the subsequent 20 Å studies separately.

```python
from importlib.resources import files
from atomfab_gym.simulation.quantum_events import EventLibrary

data = files("atomfab_gym.data")
pair = EventLibrary.load(data.joinpath("recoil_80keV_xtb_pair.json"))
isolated = EventLibrary.load(data.joinpath("recoil_80keV_xtb_single.json"))
change = pair.site_contrast(isolated, site=32, outcome="damage")
print(change["verified_difference"], change["paired_se"])
print(change["identification"], change["interval"])
```

All cross sections are per struck nucleus in barns, conditional on the supplied phases. For each pair let $d$ be the target indicator minus the reference indicator for the verified mark. If the reference is unresolved the minimum is $d-1$, otherwise $d$. If the target is unresolved the maximum is $d+1$, otherwise $d$. An unmeasured cell contributes its entire mass with either sign.

* `verified_difference` integrates the measured verified indicators. `paired_se` uses the within-cell variance of the paired differences with squared cell masses. It is unavailable for a singleton cell. Zero observed variance cannot exclude a rare event.
* `identification` integrates both worst-case endpoints on these draws. It excludes sampling error.
* `interval` adds sampling uncertainty. Each endpoint takes values −1, 0 or +1. For its lower bound subtract a one-sided upper binomial bound on negative disagreements from a lower bound on positive ones. Reverse signs for the upper endpoint. Allocate α across four Clopper–Pearson tails per cell. The result covers one fixed contrast, without requiring independence between the two members. It does not bound missing physics, force-model error or the representativeness of thermal preparations.

At 80 keV the earlier primary audit gave the following differences in verified damage relative to isolated Si at C32. The PBE estimates retain the four original grid failures. See [the wider-cell diagnostics](quantum_validation.md#was-the-grid-censoring-real-damage) separately.

| Provider and configuration | Pairs with unknowns / total | Difference ± paired SE | Assignment range | 95% interval |
|---|---:|---:|---:|---:|
| GFN1, opposite | 21/36 | +30.17 ± 14.72 | +0.76 to +40.20 | −70.09 to +100.01 |
| GFN1, shared | 31/36 | +27.46 ± 14.64 | −1.95 to +133.45 | −84.63 to +153.58 |
| GFN1, trimer | 33/36 | +35.94 ± 16.82 | +6.54 to +154.62 | −82.07 to +154.62 |
| PBE, opposite | 2/3 | +2.45, SE unavailable | −25.18 to +2.45 | −154.08 to +153.99 |
| PBE, shared or trimer separately | 2/3 | 0, SE unavailable | −27.63 to +27.63 | −154.09 to +154.09 |

These conditional differences do not identify even the sign of a general damage correction. A ratio with zero in the reference support has no finite upper guarantee. No endpoint score, correction or negative difference enters the event clock.

## Smallest useful additional measurements

The minimum depends on the claim. First isolate one configuration effect. Interleave a threefold isolated reference with **one** specified arrangement, holding energy, substrate, isotope, temperature, buckling, beam orientation (+z) and imaging schedule fixed. A single comparison can estimate that contrast only. For transfer, repeat at a second energy, keep an entire unseen geometry for testing and include opposite, shared and three-Si specimens individually before claiming coverage of all three. A fourfold site is a separate starting state and requires a separate recovery measurement.

1. Identify the initial structure, persistently track the struck carbon and Si, and record calibrated current, local probe profile, drift, live dwell and imaging dose at **all** competing nuclei. If the struck site cannot be identified, separate site hazards require a full-rank set of exposure patterns. One averaged fluence identifies only their sum.
2. Record **every** at-risk interval through the first resolved change or censoring, including no-change commands. Record event timing or interval bounds, reciprocal exchange, carbon removal, inversion, rebonding, recovery and ambiguous detections. Retain independent pre/post images, neighboring frames, known-motif controls and matched imaging-only intervals for error and background estimates. A delayed observation is needed to separate persistent loss from rapid healing. A null endpoint alone cannot count microscopic recoveries. That requires an independent collision denominator plus resolved transient detection or a separately validated renewal model.
3. Publish recording IDs and complete measurement denominators. Reserve separate acquisitions for validation. For constant cause-specific hazards, a count and calibrated at-risk fluence per channel suffice under independent censoring. A relative fluence suffices only for a ratio. Unknown relative detection efficiency remains confounded with that ratio.

For scale, assume independent Poisson counts, known fluences and perfect readout. Conditional on total count, the target count is binomial. Convert the exact 95% binomial interval to odds and multiply by reference/target fluence. With equal observed counts, **19 per arm per channel** is the first balanced count giving a factor-of-two interval around the estimated ratio. For a factor of 1.5 it takes 52. A 1.25-fold systematic envelope on relative fluence alone raises the first requirement to 40 per arm. For one absolute cross section the analogous exact Poisson minimum is 12 observed events for a factor of two. With zero events, excluding 0.01 barn at one-sided 95% needs at least $-\log(0.05)10^8/0.01$ or about $3.0\times10^{10}$ electrons/Å² of at-risk fluence. These are precision examples for fixed designs, not prospective power guarantees or instructions to stop on a favorable count. Correlated acquisitions, missed events, multiplicity and dose uncertainty require more evidence.
