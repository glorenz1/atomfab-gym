# Can an image justify another pulse?

A controller should be able to withdraw when an image conflicts with its assumed starting pattern or an intact substitutional structure. In a simulated two-Si placement, a local image check reduced mistakes after carbon loss from **11 to 1 in 128 episodes**. Correct completions changed from 42 to 40. Damage events rose from 14 to 15. Detecting possible damage and preventing damage are separate objectives.

There is an important transfer failure. The same check warned on 16 of 37 scorable experimental images with three apparent neighbors. In another simulation, a trusted pair resolved a lattice translation but an incorrect reference pattern passed the same consistency check. Neither image agreement nor a successful simulation establishes safe microscope operation.

## Try a paid scan and a reference check

Use the base installation. This example is a sensitivity test with a known preparation. A registration error of one lattice repeat is hidden from the controller. The target never enters the translation fit.

```python
from dataclasses import replace
from math import sqrt

from atomfab_gym import PulseMonitor, STEMEnv, STEMScenario, StructureDesign
from atomfab_gym.agents.stem import image_controller
from atomfab_gym.physics.microscope import ADFCamera

prepared = StructureDesign("pair", 12, 7, (179, 180), initial=(179, 181))
drawing = replace(prepared, initial=None)
camera = ADFCamera(pixels=(512, 512), pixel_dwell_s=15.9166666666667e-6,
                   current_pA=85.37, fwhm_A=1.1)
case = STEMScenario(interaction="nominal", surround=True, pbe_projection=True,
                    field_scale=1.15, offset_A=(sqrt(3)*1.42, 0.),
                    drift_A_s=(.006, .003), pointing_std_A=.15,
                    settle_s=.15, blank_delay_s=.05,
                    scan_blur_A=sqrt(1.42**2-1.1**2),
                    scan_halo=(.5, 4.26), scan_background_Hz=320000.,
                    loss_image="contracted")
policy = image_controller(drawing, register="sites", reference_si=(179, 181),
                          review="intact", fwhm_A=1.42, dwell_s=10.)

with STEMEnv(prepared, manual=True, scenarios=(case,), camera=camera,
             monitor=PulseMonitor(), scan_order="raster", raster_bin=8,
             max_steps=16, max_dwell_s=10., electron_budget=16e9) as env:
    obs, _ = env.reset(seed=8570600)
    while True:
        cmd = policy(obs)
        obs, score, done, truncated, receipt = env.step(cmd)
        if done or truncated:
            break
    audit = env.audit()
    print(audit["reason"], score, receipt["total_electrons"], audit["damage"])
```

Use one controller per environment and feed it the reset observation. The controller knows a drawing, the count of bright atoms and an optional **independently supplied** starting pattern. Never recover that pattern from the hidden reset or an audit. Establishing it experimentally would itself cost time and potentially dose. That acquisition is outside this experiment. All subsequent scans and pulses are charged. This example has no hardware interface.

## What changes in the image model?

The [earlier raster comparison](stem-raster.md) reproduced relative lattice frequencies and high-frequency variation. An image can match both and still have the wrong contrast between silicon and the rest of the field. We therefore checked the intensity profile around the brightest column relative to graphene more than 7 Å away.

The [simulated detector](../atomfab_gym/simulation/stem.py) now supports two additional optional settings.

* `scan_halo=(fraction, fwhm_A)` distributes that fraction of the **image signal** over a second, broader Gaussian. Its width is the total full width at half maximum in Å. The remaining fraction uses the original imaging width, with optional blur added in quadrature. Both terms integrate over their actual observation interval, including changes during a line.
* `scan_background_Hz` gives an additional uniform mean count rate over active scan time. Each output pixel receives the same share of rate times live duration, including under binning. The sum of signal and background is sampled as Poisson counts. This is an effective background hypothesis. Its physical origin, gain and counting statistics are undetermined.

The default remains a single profile and zero background. The new options leave incident charge, reaction clocks, scan-induced motion, parked-beam profile and monitor counts unchanged for fixed commands. A different image can of course change the next command. The existing `core_halo_A` setting changes **parked irradiation**, which is a different experiment. The numerical tests compare blended images to two full projections under identical jump streams, including binning and sampled readouts.

### How the settings were chosen

We reprocessed all 852 paired images in [Kevin Roccapriore's ORNL MAADF archive](https://doi.org/10.5281/zenodo.10626248), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), from [Schwarzer et al.](https://doi.org/10.1002/admi.202400998). Changes include averaging, pose estimation, radial averaging and grouping by the existing [coordinate screen](../examples/stem_images.py). The original 512² images were averaged to 128² for this check. Locate the brightest column and estimate graphene scale before reading annotations. Keep a 7 Å clearance from all field boundaries. Average each 0.25 Å ring, divide by the mean outside 7 Å and subtract one. Use the median at each radius within each group.

The three-neighbor training profile had a central excess of .851 over the remote mean. With the previous blurred detector the corresponding simulated value was 4.175. The first reciprocal amplitude divided by remote mean was .0234 versus .1005. A constant background could explain much of the discrepancy near the center. It missed a positive residual a few Å away.

As an exploratory estimate, we azimuthally averaged Gaussians on the projected intact graphene lattice, including approximate pixel and peak-location variance. Fitting nonnegative contributions of a 1.42 Å core and a 4 Å component to the three-neighbor training profile gave weights .185 and .213 of the remote mean. The remainder was uniform. This decomposition is nonunique. Rounding to .2, .2 and .6, with the broader width at three bond lengths, gives the second alternative below. We also tried a background without a halo. No absolute camera offset or beam halo was measured.

| Image case | Core FWHM (Å) | Retained signal | Broad share of retained signal | Total broad FWHM (Å) | Additional counts/s |
|---|---:|---:|---:|---:|---:|
| Previous | 1.42 | .10 | 0 | — | 0 |
| Background only | 1.42 | .50 | 0 | — | 426,000 |
| Background and halo | 1.42 | 1 | .50 | 4.26 | 320,000 |

The ideal carbon signal is about 213,000 counts/s at the example current and annulus. Both alternatives have roughly the same central lattice contribution and total rate, chosen to keep the ratio of high-frequency variation to first-shell amplitude similar. The actual incident imaging FWHM stays 1.1 Å throughout. Neither the imaging parameters nor the measured intensities determine the spatial distribution of reactive electrons.

![Recorded radial profiles compared with two simulated backgrounds, with a second row detailing the weaker outer signal](stem-readout.png)

Dots show test medians, shading the central half of individual frame values. Lines are simulation medians. The three-neighbor comparison uses an initially intact single Si. The four-neighbor comparison uses the [hypothetical contracted product](stem-loss.md). The neighbor counts are based on projected coordinates. They cannot verify elemental identity, a prior ejection or a product lifetime.

### Does the profile transfer?

Root mean square error over 28 median radial bins, in units of the remote mean. Positive gains favor adding the halo to the background. Intervals resample contributing recordings 4,000 times with replacement, seed 745299, keeping the simulated profiles and parameters fixed. These splits have been examined in prior studies and during exploratory diagnostics. Treat the comparisons as retrospective.

| Split and neighbors | Frames / recordings | Previous | Background | With halo | Gain with halo, 95% interval |
|---|---:|---:|---:|---:|---:|
| Training, 3 | 155 / 21 | .8944 | .0341 | .0198 | .0143 [.0001, .0252] |
| Validation, 3 | 35 / 7 | .9061 | .0399 | .0327 | .0071 [−.0110, .0302] |
| Test, 3 | 39 / 8 | .8964 | .0212 | .0250 | −.0038 [−.0319, .0312] |
| Training, 4 | 219 / 25 | .8407 | .0282 | .0184 | .0098 [.0038, .0208] |
| Validation, 4 | 75 / 10 | .8354 | .0320 | .0155 | .0165 [−.0005, .0257] |
| Test, 4 | 105 / 9 | .8250 | .0324 | .0082 | .0242 [.0170, .0273] |

Each simulated profile used 192 full scans, with four poses from [the earlier camera benchmark](../examples/stem_raster.py), seeds 737748–737939 for events and 129153–129344 for detector draws. Two initially intact scans had events and remained in the analysis. The 1,728 images include a further stationary vacancy control for each camera. A uniform offset accounts for much of the profile change. The halo helped on four-neighbor test images but had no clear benefit on three-neighbor test images. Distortion remained much smaller than in the recordings. Keep alternatives available for stress testing.

## Resolving a lattice translation

The [reference controller](../atomfab_gym/agents/stem.py) can use `reference_si` with `register="sites"`. Given the first paid image, assign the strongest peak in turn to each member of that reference pattern. Use each proposal to unwrap the three graphene Fourier phases. Rank contrast at **all** mapped sites. Require exactly one spatial mapping that matches the entire pattern. A missing first match causes withdrawal. After a match, follow the nearest lattice translation across scans independently of Si moves. This requires the correct 60° orientation branch and sufficiently small displacements between scans.

The experiment shifts the pair by ±√3 × 1.42 Å, with zero rotation. Without a prior, all 128 episodes failed. With the correct starting pair, 42 succeeded, including 31 with no intermediate spectator movement. Adding the local review yielded 41 successes, 30 preserving the spectator throughout. With a false reference translated by a full repeat, **zero** succeeded with either policy. An initial in-scan change can also invalidate the correspondence. Establish an independent fiducial or experimentally trusted initial correspondence before assigning absolute addresses. These results do not apply to arbitrary unknown starts.

## Testing an intact image before continuing

The `review="intact"` option compares a fresh image to two possible intact geometries, ideal and [projected](stem-calibration.md). Supply the assumed effective core width in Å using `fwhm_A`. The comparison uses the inferred bright sites, including when two visible columns merge. It receives neither coordinates of missing atoms nor a hidden damage flag.

1. Within 3.3 Å of the inferred sites, fit a constant, a common scale for the narrow image and an independent broad bright-column term at three times the width. The narrow template uses relative Si:C contrast 4.53, rounded from the default simulated 60 keV annulus. Pixel averaging contributes pitch squared divided by 12 to variance along each direction. The fit has no access to the active optical case.
2. Prefer the geometry with the smaller squared residual after dividing by the fitted positive narrow scale. For each adjacent C, project its narrow intensity template perpendicular to the three fitted columns. Regress the predicted-minus-observed residual on that remaining template. This estimates the attenuation of **one candidate at a time** after refitting the nuisance terms. Take the largest coefficient. Constant offsets and positive gain changes cancel. A weak or displaced atom, scan motion and a wrong Si assignment can each cause a large coefficient.
3. At half a fitted carbon or more, pay for another image if affordable. Withdraw on a second warning. Missing coverage or an unsupported fit leads to reimaging or withdrawal. Two warnings need not refer to the same candidate. The threshold is a diagnostic midpoint chosen after pilot tests on synthetic frames. It has no calibrated false-alarm interpretation.

The lower-level `intact_deficit` function accepts physical image dimensions and registered positions in Å. It returns a signed score or `None` for insufficient data, including near the drawing boundary. Individual scores can exceed one. They cannot measure the number of atoms lost.

### Independent geometries do not establish experimental reliability

We inserted the 4 × 3 patches from the [previous quantum endpoint study](stem-loss.md) into a larger graphene field. Each of 64 poses had two independent draws of the background-and-halo camera noise, with the specimen held fixed. The seeds were 893573–893636. The camera settings are hypothetical. Earlier quantum geometries include different irradiation conditions and prescribed recoils. The checks ask how a frozen geometry would appear, with no inference about its formation probability.

| Input | Poses with two warnings / 64 |
|---|---:|
| Relaxed isolated recovery | 0 |
| Verified isolated PBE exchange, last 16 fs | 64 |
| Same exchange after relaxation | 0 |
| Relaxed shared pair / triple controls | 0 / 1 |
| Relaxed isolated PBE bridge | 64 |
| Each of four selected PBE shared-pair and triple ejections | 64 |
| Separate asymmetric pair ejection, PBE / GFN1-xTB / DFTB | 64 / 64 / 64 |

Every pair of frames was scorable. The repeated poses are conditional noise trials on a few configurations. A successful hot exchange was indistinguishable from a warning in this test. The actual timescale and geometry of post-impact relaxation matter.

For a separate analysis of all 852 recorded frames we inferred the local lattice near the strongest column under either sublattice, without using the annotation or a goal for registration. Scores used the averaged 128² images. The earlier [angular shell check](../atomfab_gym/agents/stem.py) was also applied with the estimated physical scale.

| Historical test subset | All | Scorable for deficit | Warnings | Threefold shell | Fourfold shell |
|---|---:|---:|---:|---:|---:|
| Three-neighbor reference | 40 | 37 | 16 | 39 | 0 |
| Four-neighbor reference | 107 | 103 | 103 | 0 | 101 |
| Ambiguous coordinates | 29 | 24 | 14 | 19 | 1 |

The two image tests ask different questions. The shell check was substantially more specific for single-Si symmetry in these recordings. A pilot fit allowing a common first-order translation and background slopes reduced warnings on scorable three-neighbor test images to 10/37 but also reduced four-neighbor warnings to 55/103. A flexible image model can absorb the change being sought. Neither test validates missing carbon identification. Do not transfer the threshold to a microscope.

## What changed during fabrication?

We ran 5,888 episodes over ten sensitivity cases. Each comparison used 128 paired seeds, 8570600–8570727, and reused those seeds across cases and post-loss assumptions. These are correlated trials. Each policy saw only ordinary observations and its predeclared drawing. Trial-level audit records were consulted after completion. All cases used the example's scan cost, command cap, 60 keV, 35 pA parked current, noisy count feedback and 50 ms blanking delay. Scans were summed to 64². The four poses in the [raster study](stem-raster.md) include pointing error and slow drift. The two registration tests above changed the initial translations and rotations.

Using the [site contrast baseline](stem-endpoints.md), compare **no review → intact review**. The first three result columns use contracted products. An error after loss means requesting another pulse or falsely declaring success after a simulated knock-on. The model stops before delivering another parked exposure in this unsupported state. Checks can trigger additional scans of a frozen product. These scans cost electrons and assume no further chemistry.

| Case | Completed | Also kept all spectators | Knock-on | Errors after contraction | Errors after stationary vacancy |
|---|---:|---:|---:|---:|---:|
| Single Si, 181 to 180 | 99 → 100 | 99 → 100 | 6 → 6 | 6 → 1 | 5 → 0 |
| Pair with spectator 179 | 42 → 40 | 31 → 30 | 14 → 15 | 11 → 1 | 11 → 0 |
| Three Si around 180 | 25 → 25 | 18 → 18 | 16 → 18 | 12 → 1 | 12 → 0 |
| Pair, previous camera | 42 → 42 | 32 → 32 | 15 → 15 | 12 → 1 | 12 → 0 |
| Pair, ideal geometry | 39 → 39 | 28 → 27 | 10 → 10 | 9 → 0 | 9 → 1 |
| Pair, mismatched camera | 41 → 40 | 31 → 31 | 12 → 11 | 10 → 1 | 10 → 0 |
| Pair, alternative irradiation | 39 → 39 | 32 → 32 | 7 → 7 | 7 → 0 | 7 → 1 |
| Pair, faster drift | 0 → 0 | 0 → 0 | 6 → 6 | 3 → 0 | 3 → 0 |

* The reference camera uses background and halo. The mismatch uses a 1.57 Å core, a 5.2 Å halo and .84 signal fraction while retaining the 1.42 Å review assumption. Alternative irradiation changes the **parked** profile and the [exchange reference](stem-endpoints.md) to a 1.1 Å core with the earlier broad parked halo and parked timing. Nominal interaction scenarios throughout remain uncalibrated.
* For the main pair the change in errors after contraction was −7.81 percentage points, 95% paired bootstrap interval [−12.50, −3.91]. Completion changed by −1.56 points [−3.91, 0], loss by +.78 points [0, +2.34]. Mean incident charge rose from 12.22 to 12.44 billion electrons, a difference of .22 billion [.10, .36]. Intervals use 10,000 paired resamples, seed 973105. They describe simulated reset variation. They exclude model uncertainty, repeated examination of cases and any adjustment for multiple comparisons.
* The nominal pair used 456 scans without review versus 471 with review. One-thread wall times for those runs were 10.14 and 10.64 s per 128 episodes on the same compute node. Time includes different command sequences. Compute and beam-on time have different units of work.
* At drift velocities (.12, .08), (−.12, .08), (.10, −.10) and (−.10, −.10) Å/s, even a **correct** starting reference plus review only recovered 3/128 completions. The image is acquired over 4.17 s and the beam can dwell for 10 s. Motion can exceed the translation branch tolerance between two scans. Field registration alone is insufficient.

### Why some retries survived

Replay of the nine remaining errors under review, excluding the deliberately false preparation, showed seven losses **during the authorizing raster**. Six of these seven used the same seed. Two others followed loss during a parked pulse with at least one later completed image. We recomputed each implicated scan's integrated expected pixels and checked them against the simulator, then withheld the loss at the same time while holding the rest of the exposure fixed.

A loss can even **increase total counts**. After a row is read, a bright Si can move into rows yet to be scanned. The camera may count parts of the same atom twice. The sign of an integrated intensity change is an unreliable conservation test in a changing field. The following independent calculation checks how commonly this occurs under the assumed clocks.

## A weighted test of rare changes during imaging

We asked a narrower question than episode safety. **If the first event of the initial scan is a knock-on, does that same image still pass the intact check?** An unscorable frame does not pass. Use the same four poses, full dose and background-and-halo detector. Preserve the normal scan order, reaction rates and the within-pixel exposure fraction. Compare a loss incurred during the scan to a specimen with the same product already present at its start.

### Sampling and independent numerical check

For each carbon j let Lⱼ(t) be its loss cross section times accumulated native raster fluence, and H(t) the cumulative hazard summed over **all** channels up to the first change. Let T be the scan duration, pⱼ = 1 − exp(−Lⱼ(T)) and S = Σ pⱼ.

1. Select j with probability pⱼ/S. Draw a unit exponential conditioned to be smaller than Lⱼ(T). Use the existing [raster integral and inverse](../atomfab_gym/simulation/stem.py) to find its crossing time t.
2. The resulting proposal density is exp(−Lⱼ(t)) Lⱼ′(t)/S. The physical model assigns first loss density exp(−H(t)) Lⱼ′(t). Multiply by **S exp(−H(t) + Lⱼ(t))** to restore competition with other loss and exchange channels.
3. The mean weight estimates probability mass per initial scan. Divide weighted sums by total weight for conditional frequencies. Recompute only the changed columns for the remainder of that raster. The identical calculation for a loss at time zero agreed with the full frozen-product projection.

Separately we formed every native pixel's integrated hazard using differences of Gaussian CDFs. For total pixel hazard h and loss contribution l, sum survival to the pixel times (1 − exp(−h)) l/h, treating zero hazards as zero. This uses the same physical law and a separate numerical integration. Each dense result fell inside the sampling interval.

| Start | Any first event | First event is loss, dense | Weighted estimate and 95% interval |
|---|---:|---:|---:|
| Single | .022003 | .00050552 | .00050570 [.00050542, .00050598] |
| Pair | .036402 | .00083634 | .00083623 [.00083548, .00083700] |
| Triple | .050589 | .00116229 | .00116340 [.00116192, .00116487] |

These are model probabilities for a particular scan. They exclude loss after an earlier exchange. Multi-Si rates remain sensitivity scenarios. The conditional method provides 512 loss samples per geometry using 128 draws for each of four poses. Direct sampling would need about 612,000 initial pair scans **in expectation** to encounter 512 first losses at the stated rate. This is an event-yield comparison. It excludes differences in computation per draw.

### Conditional results

| Start | More total signal after contraction | Pass if already contracted | Pass if contracted during scan | Pass if C disappears during scan without contraction |
|---|---:|---:|---:|---:|
| Single | 11.1% | 0% | 34.6% [30.4, 38.7] | 50.2% [46.0, 54.5] |
| Pair | 14.6% | 0.6% | 41.5% [37.2, 45.7] | 47.3% [43.0, 51.6] |
| Triple | 8.4% | 0% | 30.3% [26.3, 34.2] | 44.2% [40.1, 48.5] |

The signal column compares **expected** counts with the same unchanging intact specimen. Dropping one C without moving the Si never increased expected counts. No prior stationary vacancies passed and all intact controls passed in these samples. A pass describes only one image check, not the controller's eventual decision or the true status of a specimen. Zero observed passes cannot exclude rare failures.

The two product assumptions reuse the same loss samples. The seed for draw k in pose m is 190854 + 10000m + k, starting at zero. Detector seeds have independent offsets for changing, already damaged and intact fields. Intervals use 4,000 resamples within poses (seed 24666). They cover Monte Carlo variation conditional on the assumed models.

### Is the missing information recoverable?

For two *specified* Poisson images with expected pixel counts u and v, put D = Σ(√u − √v)². The affinity is A = exp(−D/2), from summing the geometric mean of the two Poisson mass functions in each pixel. For equal priors the optimal binary error is half the overlap mass. The pointwise minimum is bounded by the geometric mean. Applying Cauchy–Schwarz to the difference of the square roots times their sum also bounds total variation by √(1 − A²). Thus the error lies between (1 − √(1 − A²))/2 and A/2.

For a known pair, pose, loss site, product and time, the weighted mean bounds for discriminating a changing image from the corresponding unchanging intact image were **1.72–5.35%** after contraction and **0.46–2.31%** for a stationary vacancy. These are bounds for an informed observer under artificial equal priors. A false-negative frequency from the previous table is a different quantity. A deployed controller lacks those nuisance variables and the actual prior is highly imbalanced. The camera may contain evidence discarded by a static fit.

**Next experiment.** Compare time-resolved image hypotheses with fixed templates on new preparations. Keep the unknown loss time and position latent. Report sensitivity at fixed false-alarm and dose costs. Test against independent scans with opposing directions, measured detector background, fiducials, instrument timing and blinded product adjudication before allowing physical retries. Fast drift, false references and adjacent-Si chemistry remain unresolved.

## Software record

The local 0.7.1 checkout passed 645 tests in 201.66 s with 82 warnings on Python 3.11.5, including [20 new checks](../tests/test_stem_readout.py). A fresh base installation reproduced 6,752 previous rows byte for byte across the original, feedback, loss and preservation panels. Another ran the example above and reproduced all fields in 112 new rows across the pair, alias and triple cases. The example withdrew after about 15.48 billion electrons. Development wheel SHA-256 is `5cfd0a4078dfcec74e70e4e846b2c5e9976bd9b46e91bd52ab0b55d170adcb6d`.

No new quantum dynamics were run. No hardware driver, new reaction rate or learned fabrication policy was added.
