# When is a STEM image already out of date?

A small image can represent a long scan. In 512 simulated one-hop episodes at full scan dose, imaging caused at least one modeled atomic event in **78 episodes**. Reducing the physical raster to 128 × 128 at the same pixel dwell cut that number to **5**. Returning a 128 × 128 image by summing counts from 512 × 512 native pixels preserved the full exposure.

**Practical recommendation.** Set the camera from acquisition settings. Choose the observation size independently. Test motion and static distortion as competing explanations for an apparent shift before using that shift to aim a pulse. A repeat scan can itself change the target.

This is an opt-in [STEM-v0](stem.md) study at normal incidence. Only the archived frames and their metadata are experimental observations. The detector model, simulated scan outcomes, two-Si interaction rates and endpoint errors below are conditional predictions. No new electronic calculations, trained agents or instrument commands were used.

## Run a full-dose scan

Use the base installation. This example randomly draws one of two contrast conditions per episode. The same camera, native path and kinetic model apply to both.

```python
import numpy as np
from atomfab_gym import STEMEnv, STEMScenario, StructureDesign
from atomfab_gym.physics.microscope import ADFCamera

design = StructureDesign("one hop", 12, 7, (180,), initial=(181,))
camera = ADFCamera(pixels=(512, 512), pixel_dwell_s=15.9166666666667e-6,
                   current_pA=85.37, fwhm_A=1.1)
base = dict(surround=True, field_scale=1.15, rotation_deg=24., pbe_projection=True)
cases = (STEMScenario(**base),
         STEMScenario(**base, scan_blur_A=np.sqrt(1.42**2-1.1**2), scan_fraction=.1))

with STEMEnv(design, manual=True, scenarios=cases, camera=camera,
             scan_order="raster", raster_bin=4) as env:
    obs, _ = env.reset(seed=927100)
    obs, _, terminated, truncated, receipt = env.step(env.command(env.SCAN))
    print(obs["image"].shape, obs["image_valid"], receipt["delivered_s"],
          receipt["imaging_electrons"])
    if not (terminated or truncated):
        env.step(env.command(env.ABORT))
    print(env.audit()["raster_bin"])
```

* `ADFCamera.pixels` specifies native rows and columns. The camera FWHM is the incident Gaussian diameter at half maximum in Å. A native scan here delivers 4.172459 live seconds and 2.22324 billion incident electrons. The parked beam has its own current and radial profile.
* `raster_bin=k` requires row-major scanning and a positive integer dividing both native dimensions. A value of 1 gives integrated native counts. The default `None` retains the earlier sampled projection. Each observed pixel contains counts summed over a k × k block. The simulator samples one Poisson variate per block, which gives the sum distribution for independent native counts. Different bin sizes need not have identical noise realizations.
* `STEMScenario.scan_blur_A` adds Gaussian FWHM in quadrature to the **imaging signal**. `scan_fraction` retains a fraction of the expected image counts before counting noise. Both leave incident charge, exchange and loss clocks, and the parked monitor unchanged. The extra blur is a sensitivity model for contrast spread. Neither parameter determines the physical probe profile.
* The Gaussian integral over a rectangular block factors into two differences of normal CDFs. During a change of state the code splits each time interval into complete rows and at most two partial rows. It prorates a partially exposed native pixel in time. Reactions and site fluence use the original moving scan and native pixel boundaries. A missing carbon contributes no further counts. Drift still uses the [existing midpoint approximation](stem.md#dynamics-and-uncertainty).

The implementation is in [STEMResponse and _Raster](../atomfab_gym/simulation/stem.py), [STEMEnv](../atomfab_gym/environments/stem.py) and [the integration tests](../tests/test_stem_raster.py).

## What do the recorded images constrain?

We analyzed 852 paired frames from 54 recordings in [Kevin Roccapriore's MAADF archive](https://doi.org/10.5281/zenodo.10626248) (Oak Ridge National Laboratory, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). See the [experimental study by Schwarzer et al.](https://doi.org/10.1002/admi.202400998) and the [original registration analysis](stem-calibration.md). We matched frame indices in the five checksum-verified ZIPs, omitted five unpaired frames, averaged 4 × 4 blocks and derived frequency, contrast and geometry statistics. The original recording split gives 497 training, 179 validation and 176 test frames. Prior studies and preliminary inspection used these recordings. These comparisons are retrospective.

**Timing and current.** All paired metadata give 60 kV, a nominal 3 nm field, 512 × 512 pixels, 15.9167 µs per pixel and 8,404 µs per line. This implies 4.302848 s for 512 line periods, 0.130389 s beyond the recorded active time. Flyback illumination and blanking remain unknown. The simulator uses live time only, so drift over these gaps is omitted. The camera readout median was 85.315 pA (range 4.08–90.43). We used a fixed representative 85.37 pA.

For the [earlier sublattice comparison](stem-preservation.md), median preceding camera readouts were 84.82, 82.18 and 85.70 pA for the 48 midpoint, 69 on-carbon and 26 beyond-carbon commands. A simple drop in recorded current at the midpoint has little support. These readings cannot establish parked current, delivered dose or the reason the model overpredicts midpoint exchanges.

**Estimating image sharpness.** The first three reciprocal lattice peaks supply phase as well as scale. Mask the central 3 nominal Å around the bright peak, taper to 4.5 Å, taper field edges over 4 Å and subtract a slow background. Recenter the three reciprocal vectors to sum to zero. Let the complex first-shell coefficients be Aᵢ, their unit phases uᵢ and the mean magnitude M. Correct for known 4 × 4 averaging relative to a 512-pixel grid.

* At differences of successive vectors, average the real part of Bᵢ uᵢ* uᵢ₋₁ / (2M). The two-carbon basis doubles the amplitude on that shell.
* At twice each vector, average the real part of −Cᵢ (uᵢ*)² / M. Both ratios remove translation. Keeping the sign avoids treating pure noise as positive evidence.
* For an ideal isotropic Gaussian, these ratios are exp(−2aw²) and exp(−3aw²), with a = π² / [4 ln(2) × (2.13 Å)²]. Infer effective width w only from a first ratio strictly between 0 and 1. This worked on 850 of 852 frames. Retain all signed ratios for the comparison. Width combines optics, specimen motion, deformation and detector effects.

For a dimensionless measure of noise and texture, divide the standard deviation of adjacent horizontal pixel differences by M and multiply by the edge window sum. This measure includes real lattice contrast. In 48 static poses, the expected squared difference contains the noiseless squared difference plus the sum of neighboring Poisson means. Matching the excess variance to the training median gave a count fraction of 0.1043, rounded to 0.10. It is an effective noise setting. Detector gain, background, electronic correlations and collection efficiency are not separately identified.

| Source | Effective width (Å) | Signed second ratio | Signed third ratio | Difference statistic | Lattice order | Distortion |
|---|---:|---:|---:|---:|---:|---:|
| Training, 33 recordings | 1.420 | .0424 | .0070 | 6.42 | .905 | .0093 |
| Validation, 11 recordings | 1.465 | .0345 | .0086 | 7.05 | .887 | .0106 |
| Test, 10 recordings | 1.404 | .0453 | .0091 | 5.81 | .913 | .0105 |
| Simulated sharp | 1.100 | .1496 | .0577 | 1.93 | .992 | .00032 |
| Simulated extra blur | 1.417 | .0428 | .0083 | 2.50 | .988 | .00057 |
| Simulated extra blur and thinning | 1.418 | .0426 | .0078 | 6.56 | .912 | .00174 |

Experimental entries are medians of recording medians. A 4,000-resample recording bootstrap gave training 95% intervals of 1.400–1.434 Å for width and 6.06–6.64 for the difference statistic. Simulated entries are medians over 256 single-Si scans per setting with independent seeds 318471–318726. Blur and thinning recover several image statistics. Test distortion is still about six times the simulated value. Normalized peak contrast also remained high at 12.74 versus 10.68 in test images.

**A separate structural check.** The [coordinate-only screen](../examples/stem_images.py) gave 40 three-neighbor, 107 four-neighbor and 29 ambiguous test frames. With 128 × 128 images and scale correction, the [angular intensity test](../atomfab_gym/agents/stem.py) called 39 of the first group threefold and 101 of the second fourfold. It also called 19 ambiguous frames threefold. The same detector called 253 of 256 simulated intact-start scans threefold in the noisy case.

To challenge the [frozen loss hypotheses](stem-loss.md), prepare one neighboring vacancy and vary its orientation without sampling any reaction. With projected neighbors the fourfold count was **0/144** for Si left at its site and **142/144** for Si moved to the bridge. Without projection the corresponding counts were 1/144 and 141/144. Bridge geometry can reproduce this particular signature. Archived four-neighbor frames do not prove carbon ejection, a unique product, or its occurrence probability. The labels are correlated with the same images. No branch weights were inferred.

## How much apparent motion could be static?

A single downward raster cannot distinguish uniform specimen motion from an affine distortion of a static image by lattice frequencies alone. Test the consequences before deciding whether to compensate.

Let x and y be the centered triples of horizontal and vertical reciprocal components. Fit y = a x + b y₀ where y₀ is orthogonal to x and has the same norm. Compute a = (x·y)/(x·x), b = ‖y−a x‖/‖x‖ and horizontal magnification g = 2.13 ‖x‖/√1.5. At nominal height H the apparent travel vector is gH (−a, 1−b) in Å. This follows by substituting a linear row clock into the lattice phase. It neglects motion within a line. It assumes isotropic undeformed graphene and a constant velocity. Static scan shear, anisotropic scale, strain and time-dependent nonrigid distortion violate that interpretation.

```python
from atomfab_gym.physics.registration import graphene_frame
from examples.stem_raster import apparent_travel

# Use the observation returned by the scan above and the nominal drawing.
field = env.lattice.box[:2]
frame = graphene_frame(obs["image"], field) if obs["image_valid"] else None
if frame is not None:
    travel_A, magnification = apparent_travel(frame, field[1])
    print(travel_A, frame.order, frame.distortion)
```

Apparent travel had median magnitude 0.61, 0.66 and 0.71 Å per frame in the training, validation and test partitions, respectively, weighting individual frames. Treat these as stress cases. In 256 simulations we sampled training-frame vectors with replacement, divided by live time to set drift and held the center-time pose fixed. This raised median distortion from .00174 to .00872. The simulated threefold call fraction stayed at 1.00. Motion alone leaves other contrasts unexplained.

For the 250 moving scans with no modeled change, take the measured peak and add a fraction of the inferred travel remaining after its row. Compare against the true endpoint. Then rescore the **same observations** against a hypothetical static position at the row crossing. This second column is a counterfactual assignment of truth to quantify ambiguity. It does not simulate a second optical instrument.

| Fraction applied | Moving endpoint median error | Static alternative median error | Errors ≥0.71 Å, moving / static |
|---|---:|---:|---:|
| 0 | .294 Å | .065 Å | 14 / 0 |
| ½ | .155 Å | .159 Å | 4 / 3 |
| 1 | .073 Å | .294 Å | 2 / 12 |

Six moving scans contained events and are excluded from this smooth-motion check. Of 256 stationary controls, two were censored and two more had modeled changes. On the remaining 252, full correction slightly worsened the median from .067 to .079 Å. The halfway estimate minimizes the maximum distance to two candidate points under equal geometric tolerance. The actual motion can lie outside this interval.

**Opposite scan directions.** We used the 176 test-frame vectors as prescribed simulated travel, with one forward and one immediate reverse scan. A 180° transformation of the drawing, offset and velocity followed by undoing the array rotation reverses pixel order. We retained the specimen and elapsed time between scans. Half the difference of the two inferred vectors isolates the component odd under reversal. The method assumes motion persists at constant velocity and any static shear stays fixed.

* Among 165 pairs with no modeled event, median second-frame endpoint error was .363 Å without adjustment, .087 Å with single-frame adjustment and .079 Å with both directions. Median vector error was .050 Å.
* Including events, second-frame errors ≥.71 Å occurred 22 times without adjustment and four times with either adjustment. Five first and seven second scans contained events, with one overlap. The second view cost another 2.223 billion electrons and 4.172 live seconds per case.
* Only the **input distribution of apparent shear** comes from the archive. The true motion in these trials was prescribed. This is an internal recovery check. A measured scan reversal series with independent fiducials would test whether the odd component persists on the microscope. Automatic compensation is disabled.

## What changed for a controller?

Run the [paired example](../examples/stem_raster.py) from the repository root. The default is 32 episodes per cell.

```bash
python -m examples.stem_raster --episodes 256 --seed 927100 --output /tmp/raster.csv
```

Each case uses the same image-only greedy controller with lattice registration. It knows a registration branch, the requested drawing and the number of bright columns. Move Si 181 to 180 on a 12 × 7 sheet. The pair also needs Si at 179 at completion. Each episode randomly selects one of four scale/angle settings, includes projected geometry, pointing and drift, and permits 16 commands and 16 billion electrons. The controller uses 3 s parked commands at 35 pA with 0.05 s blanking overrun. The two-Si case uses the hypothetical nominal interaction law. We compare seeds 927100–927355 in every arm. Controls use shared random streams until their decisions or hazards diverge.

Each entry below gives **single / pair** counts out of 256 each. A scan event is any modeled change, including a reversal or knock-on. Success requires a correct declaration. The ordinary pair task allows the spectator to leave and return.

| Acquisition | Success | False declaration | Knock-on | Episodes with a scan event | Mean total electrons (billions) |
|---|---:|---:|---:|---:|---:|
| Sharp, 1.1 Å | 129 / 56 | 2 / 0 | 5 / 13 | 32 / 46 | 11.24 / 12.72 |
| Blur to 1.42 Å | 129 / 56 | 2 / 0 | 5 / 12 | 32 / 46 | 11.24 / 12.72 |
| Noisy, blur and 10% count fraction | 129 / 55 | 2 / 0 | 6 / 11 | 32 / 46 | 11.22 / 12.81 |
| Broad incident probe, 1.42 Å and 10% | 128 / 56 | 1 / 0 | 6 / 10 | 32 / 46 | 11.29 / 12.88 |
| Noisy, 8 × 8 sums | 129 / 57 | 2 / 0 | 7 / 17 | 32 / 45 | 11.20 / 12.66 |
| Short scan, 128² native pixels, noisy | 140 / 67 | 5 / 0 | 7 / 10 | 0 / 5 | 3.57 / 4.06 |

The first four rows use 512² native pixels and 4 × 4 sums. All remaining unsuccessful episodes were aborts. No unresolved terminal events occurred in this panel. For noisy full scans the Wilson 95% completion intervals were 44.3–56.5% and 16.9–26.9%. Only 52 of the 55 correct pair endpoints also preserved the spectator throughout. Imaging accounted for 79.3% and 77.9% of aggregate dose.

A physical 128² scan with unchanged dwell accrued 1/16 of the full scan charge. Success changed in 91 individual single-Si trials and 66 pair trials relative to the noisy full scan. The paired average gains of 4.3 and 4.7 percentage points had 95% paired bootstrap intervals of −3.1 to +11.3 and −1.6 to +10.9 points (10,000 resamples). The evidence does not establish a higher success rate. In separate first-scan checks, localization errors of at least half a bond rose from 3/256 to 34/256. The controller frequently paid for another image.

**Throughput.** One CPU thread, 96 paired reset-and-scan trials in randomized order, seed 543880 onward. Median wall times were 37.5 ms for the original projection, 32.3 ms for integrated native pixels, 7.37 ms for 4 × 4 sums and 4.65 ms for 8 × 8 sums. Records and per-site fluences were exactly equal within each trial. This is a comparison of acquisition routines. Full episode time includes registration and control, and changed observations can change later actions.

**Decision for transfer.** Keep full dose when resizing model inputs. Preserve both nominal and reduced-contrast cases. Distinguish an image that is noisy from a specimen that has moved since its row was acquired. Until the origin of shear is independently measured, treat the unadjusted and motion-adjusted aims as competing hypotheses. Use reversals for system identification where their dose is justified. The midpoint exchange discrepancy, interactions at shared carbons and post-loss dynamics remain open.

## Validation record

The local Python 3.11.5 checkout passed 611 tests with 82 warnings in 198.78 seconds. In a clean base installation the local 0.7.1 wheel reproduced 4,864 original, 1,536 detector-feedback, 192 carbon-loss and 160 spectator-preservation rows byte for byte. A separate clean installation ran both code blocks above, matched 48 new paired benchmark rows and reproduced the endpoint-error table. The package version was left unchanged. These checks establish reproducibility of the simulator calculations only.
