# Calibrating a graphene image and testing its reaction model

**Decision.** A graphene lattice can supply a local ruler and recover rotation and translation within one known registration branch. Use it to test relative targets. A whole lattice repeat remains unobservable without an anchor. Better geometry still leaves major uncertainty in the distribution of irradiation outcomes. The new geometry and beam profiles are opt-in sensitivity cases. The default reaction law is unchanged.

This study extends [the image-based STEM environment](stem.md). It uses the [Schwarzer et al. study](https://doi.org/10.1002/admi.202400998), [Kevin Roccapriore's archived MAADF recordings](https://doi.org/10.5281/zenodo.10626248) (Oak Ridge National Laboratory, CC BY 4.0), and the project's [previous GPAW calculations](history/quantum_validation.md). No new quantum dynamics or learned agents were used.

## Try a relative target

In this example the drawing starts with one Si at 25 and asks for one hop to 26. An independently prepared field can be shifted relative to the drawing. The controller is given the **drawing anchor**, meaning where the observed initial Si centroid belongs on the drawing. It receives no true coordinates, drift, chosen scenario, initial site assignment or simulator events.

```python
import numpy as np
from atomfab_gym import STEMEnv, STEMScenario, StructureDesign
from atomfab_gym.agents.stem import image_controller
from atomfab_gym.environments.lattice import Lattice

drawing = StructureDesign("relative hop", 6, 4, (26,))
prepared = StructureDesign("trial", 6, 4, (26,), initial=(25,))
anchor = Lattice(6, 4, bond=1.42).positions[25, :2]
policy = image_controller(drawing, register="lattice", anchor_A=anchor)
cases = tuple(STEMScenario(
    field_scale=1.15, rotation_deg=17., surround=True,
    offset_A=(sign*np.sqrt(3)*1.42, .1), drift_A_s=(.008, .005),
    pointing_std_A=.12, pbe_projection=True,
) for sign in (-1, 1))
with STEMEnv(prepared, manual=True, scenarios=cases, scan_order="raster") as env:
    obs, _ = env.reset(seed=507300)
    while True:
        obs, reward, done, truncated, receipt = env.step(policy(obs))
        if done or truncated:
            break
    print(reward, env.audit()["reason"], receipt["total_electrons"])
```

Use a separate controller for each active environment and feed it the reset observation. It uses the first usable paid image to choose a translation branch, then tracks that branch across scans. It does not recenter on a moving Si after each hop. The simulated success test still uses the independently specified absolute target. A matching anchor is **additional preparation knowledge**. Do not derive one from hidden randomized starts. If the initial motif is uncertain or changes during the first scan, the assumed correspondence can already be wrong.

Without `anchor_A`, the lattice controller assumes an initial displacement within 1 Å of the nominal origin on every scan. Both modes assume known handedness and the correct 60° orientation branch. The lower-level [graphene_frame](../atomfab_gym/physics/registration.py) accepts a prior angle. A completely unknown pose requires a landmark or a trusted reference image. Image agreement alone cannot verify it.

## What the camera can identify

* `field_scale` is physical Å per nominal instrument Å. Scaling acts on **both** image coverage and pulse coordinates. The nominal action bounds do not reveal it. Larger scale reduces the density of a fixed-dose scan. `rotation_deg` rotates the specimen about the image center, clockwise with y down. Offsets and drift are physical in the instrument plane. Beam incidence remains along +z. The audit records the jittered physical focus separately from the nominal request.
* `surround=True` fills the camera background outside the editable region with ideal carbon, including during rotation and drift. The simulator creates no Si replicas, extra reaction channels or periodic shortcuts. A site with an incomplete neighborhood still leaves the model's support.
* For an unstrained 1.42 Å graphene lattice the first reciprocal shell has radius 1/2.13 cycles per Å. From the raw image, remove slow contrast, clip bright extremes, window the field and estimate three diffraction peaks in the 0.35–0.60 cycles per nominal Å band. Their common radius yields apparent scale, their orientation gives the rotation modulo 60° and their phases give translation modulo the two lattice repeats. The controller checks peak order, distortion and agreement among phase estimates. These cuts reject some weak frames. They are not calibrated error probabilities.
* The repeats are about 2.46 Å long. The controller chooses a single displacement within 1 Å of a supplied or tracked hint. No amount of signal-to-noise can distinguish two translations of an infinite perfect lattice differing by a repeat. A shifted specimen with one Si and an unshifted specimen with that Si on the equivalent site produce the same simulated image. The [tests](../tests/test_stem_calibration.py) check this degeneracy directly.

### Recorded scale check

All 852 numeric frames in the five archived ZIPs have nominal 30 Å fields. The scale estimator used the raw images reduced by 4 × 4 area averaging for the Fourier transform. Its check uses the median of the three nearest carbon distances per annotated carbon, measured independently from the 666 × 666 label coordinates. Those detections came from the same specimen images and are not independent metrology.

| Historical split | Frames | Median apparent scale | Median carbon spacing, nominal Å | Median after correction, Å |
|---|---:|---:|---:|---:|
| Train | 497 | 1.1454 | 1.2378 | 1.4183 |
| Validation | 179 | 1.1505 | 1.2326 | 1.4188 |
| Test | 176 | 1.1486 | 1.2350 | 1.4192 |
| All | 852 | 1.1473 | 1.2362 | 1.4186 |

The central 95% of individual apparent scale estimates spanned 1.1360–1.1842. Strain, distortion, resampling and magnification can all enter this number. **Do not program this correction into an instrument.** The historical geometry screen and overlaps below preserve the nominal selection to expose the effect of rescaling on the same frames. They do not reclassify the entire archive using revised physical cutoffs.

The threefold projected Si shell is larger than a normal C–C shell. On 156 training frames with agreeing threefold directions the median projected Si–C distance after scale correction was 1.629 Å. On 39 test frames, the median worst of three one-to-one aim errors was 0.362 Å using 1.42 nominal Å, **0.448 Å** using 1.42 corrected Å and 0.362 Å using the corrected training median. A wrong scale can accidentally offset a wrong local bond length.

Revisiting the [earlier geometry comparison](history/differential_calibration.md) with the same accepted frames and equal recording weights, the seven test recordings with both projected motifs gave threefold and fourfold mean radii of 1.674 and 1.892 Å after correction. The archived PBE values were 1.605 and 1.886 Å. Mean absolute per-recording deviations fell from 0.154 and 0.241 Å to 0.073 and 0.015 Å. This is a length-scale check on selected projections. It does not identify coordination, an ejection event, or its rate.

## Control benchmark

Each row is 192 paired raster episodes. The baseline corrects translation from bright peaks only. The lattice version registers the background using the same image, action budget, detector and greedy move rule. The scale/angle panel is sampled once per episode from (1.14, +16°), (1.15, −21°), (1.17, +9°) and (1.18, −13°). It also includes translation, drift, pointing error and blanking delays. These are sensitivity cases. Angles were chosen to challenge registration, not fitted to the recordings.

| Task | Peak successes → lattice successes | False declarations | Damage | Unknown damage | Paired gain, percentage points (95% interval) |
|---|---:|---:|---:|---:|---:|
| Aligned 25→26 | 156 → 158 | 0 → 0 | 6 → 6 | 5 → 6 | +1 (−1 to +4) |
| Rotated central 40→39 | 69 → 157 | 54 → 0 | 3 → 7 | 0 → 0 | +46 (+38 to +54) |
| Rotated off-center 25→26 | 0 → 157 | 98 → 0 | 1 → 11 | 3 → 4 | +82 (+76 to +87) |
| Same, spectator at 27 | 0 → 69 | 1 → 0 | 5 → 14 | 1 → 6 | +36 (+29 to +43) |
| Same, narrow core with broad tails | 0 → 98 | 2 → 0 | 5 → 10 | 2 → 4 | +51 (+44 to +58) |
| Off-center, one repeat translation | 0 → 0 | 151 → 149 | 5 → 4 | 16 → 15 | 0 (0 to 0) |

The high off-center gain comes with an increase from 1.09 to 3.73 billion mean electrons, partly because false early exits stop exposure. In the shared case the spectator departed in 139 of 192 lattice-controller trials. These counts include temporary displacements.

A second panel used new seeds, comparing lattice registration with and without anchoring. The translated cases combined a whole repeat in either direction with 1.15 scale, ±17° rotation, drift and pointing noise.

| Task | Absolute → relative successes | False claims | Damage | Unknown damage |
|---|---:|---:|---:|---:|
| One repeat | 0 → 166 | 150 → 0 | 10 → 13 | 13 → 4 |
| Translated single | 0 → 163 | 67 → 0 | 6 → 11 | 6 → 3 |
| Translated pair | 0 → 90 | 18 → 0 | 13 → 17 | 13 → 5 |
| Aligned, deliberately wrong anchor | 162 → 0 | 0 → 148 | 16 → 12 | 2 → 14 |

The anchor removed a fundamental ambiguity **when valid**. Its negative control failed confidently. The two tasks require different kinds of knowledge, so the comparison is not a claim of universal policy superiority. Bootstrap intervals in the first panel resample 192 paired success differences 5,000 times with seed 7945. A zero-width bootstrap interval on identical outcomes is a property of these samples, not a guarantee.


## Does projected chemical geometry matter for control?

A neighboring carbon can move relative to its ideal address even before irradiation. The opt-in `STEMScenario(pbe_projection=True)` uses only the pre-impact coordinates from one archived GPAW PBE preparation. After correcting for periodic wrapping and median translation, the mean outward projections of the first two shells were 0.18451651 and 0.06182945 Å. Apply these radial displacements to sites at 1.42 and √3 × 1.42 Å from each Si, sum the vectors and update the locations after each exchange. Both scan contrast and incident flux follow the displaced columns. Cross sections are unchanged. This assumes instantaneous relaxation and linear superposition. It supplies no forces, bond order, buckling or reaction energy.

[The example data](../examples/stem_preparations.npz) contain site-sorted xy positions, Si indices and SHA-256 digests of the source libraries. These are periodic 4 × 3 preparations with 48 sites. The [PBE calculation](history/quantum_validation.md) used a localized DZP basis at Γ. The [regression test](../tests/test_stem_calibration.py) recovers both coefficients from the isolated structure. The three other preparations test the same parameters on new arrangements within that electronic method.

| Initial Si indices | Mean position error of adjacent C, ideal → projected (Å) | Error at C32 (Å) |
|---|---:|---:|
| 31, fit case | 0.185 → 0.016 | 0.178 → 0.016 |
| 31, 34 | 0.244 → 0.064 | 0.261 → 0.083 |
| 31, 33 | 0.239 → 0.066 | 0.339 → 0.155 |
| 19, 31, 33 | 0.212 → 0.065 | 0.067 → 0.067 |

Another sensitivity case uses two coaxial circular Gaussian pulse components. Set `core_halo_A=(c, h)` where the FWHM values satisfy `c < w < h` for the effective width `w`. The core receives the fraction `(1/w² − 1/h²)/(1/c² − 1/h²)` of the electrons. This preserves total current and peak flux relative to a single Gaussian while redistributing exposure away from the peak. The separate imaging profile is unchanged. No measurement selected these tails.

**Ablation.** Each entry gives completions out of 192 with ideal → projected coordinates. Move 25 to 26 and retain any other Si. The same image controller, nominal interaction model and four scale/angle cases run with seeds 617201–617392, offset (0.25, −0.20) Å, drift (0.006, 0.003) Å/s, 0.15 Å pointing noise per axis, 0.15 s settling and 0.05 s blanking delay. The two-component case uses c = 1.1 Å and h = 3w.

| Starting Si | Single Gaussian | Core and halo |
|---|---:|---:|
| 25 | 160 → 166 | 178 → 172 |
| 25, 27 | 83 → 90 | 104 → 95 |
| 25, 27, 41 | 42 → 71 | 53 → 56 |

With two spectators, the projected case increased completion by 15.1 percentage points (paired 95% bootstrap interval +8.3 to +22.4) for the single Gaussian and 1.6 points (−3.1 to +6.2) with the halo. At least one spectator moved on 150/192 trials in both projected cases. Changing geometry can reverse the sign of an apparent gain depending on the beam model. Improving coordinate accuracy does not validate the assumed multi-Si rates. These results measure sensitivity to simulator assumptions.

## Testing endpoint predictions without assigning absolute sites

On an intact honeycomb, the three bond directions reverse their third angular harmonic on every nearest-neighbor hop. Compare the phases of the mean of `exp(3iθ)` before and after exposure. In a common orientation a sign flip is evidence for **odd hop parity**. An unchanged phase allows any even number, including zero. The statistic is invariant to frame translation. It cannot identify the carbon involved, resolve returns, count exchanges or establish that the structure stayed intact.

[The analysis](../examples/stem_calibration.py) checks 798 consecutive frame pairs from 54 recordings. The later record contains the five-second command based on the earlier image. A direction must agree to within 15° of one of the two possibilities. Endpoints with absent or inconsistent signatures stay unresolved. We used three overlapping screens.

* **Joint.** Require the local image triplet and the archived coordinate triplet to agree in direction and their Si centers to lie within 0.71 nominal Å. Use the archived starting center and phase to align the command.
* **Image and lattice.** Require agreement between the local image triplet and the sublattice inferred from the surrounding graphene. The imaginary part of the first-shell Fourier coefficients changes sign with the sublattice. Suppress the central 3 nominal Å, taper to zero at 10 Å and require order above 0.4, distortion below 0.04 and normalized imaginary contrast above 0.5.
* **Image alone.** Use the local triplet without corroboration. Both image screens use the detected center and phase to align the command.

| Screen | Eligible starts | Unresolved | Flips / resolved | Recordings with resolved pairs | Fraction and 95% interval |
|---|---:|---:|---:|---:|---:|
| Joint | 216 | 79 | 45/137 | 28 | 32.8% (23.0–40.7%) |
| Image and lattice | 279 | 47 | 67/232 | 29 | 28.9% (20.2–36.8%) |
| Image alone | 341 | 73 | 77/268 | 35 | 28.7% (21.0–36.1%) |

Intervals resample entire recordings with replacement 10,000 times (seed 82051) and retain the pair denominator. Selection can dominate sampling uncertainty. Assigning every unresolved joint pair to either extreme gives 45/216 to 124/216 among eligible starts, assuming the resolved labels are correct. The other 582 pairs lack even an eligible start. A lattice call also occurred in 100 frames with unclear archived coordination and three with a fourfold signature. The screens are imperfect proxies on overlapping data. Agreement with classifications derived from these images cannot supply independent validation.

### What the competing models predict

The offline [isolated endpoint calculation](../atomfab_gym/simulation/stem.py) propagates the master equation on an open 8 × 5 sheet from site 90. The beam stays at the requested physical focus over the entire dwell. Each subsequent hop uses the new site's channels. The solver returns the site probabilities and separate field exit and knock-on mass. For the conditional comparison, divide the mass at odd graph distance by all remaining intact site mass. This conditioning is only a proxy for image eligibility. The calculation assumes 60 keV, 90 pA, 5 s, static alignment, no scan dose and a single Si. It does not estimate the actual current, drift, missed chemistry or the likelihood of losing a frame.

Use the starting image's scale to transform the command relative to Si. The gap is the distance to the closest **ideal** adjacent carbon, measured after rotation and scaling. The following means use resolved joint pairs from all splits.

| Gap (Å) | Observed flips | Single Gaussian | Core and halo | Projected with core and halo |
|---|---:|---:|---:|---:|
| Below 0.5 | 27/64 | 0.451 | 0.573 | 0.601 |
| 0.5 to below 1 | 16/64 | 0.455 | 0.351 | 0.356 |
| At least 1 | 2/9 | 0.354 | 0.226 | 0.275 |

The observed near-minus-middle contrast is 17.2 percentage points. A recording bootstrap gave +1.9 to +29.7 points (20,000 draws, seed 4181). Only **four recordings** contain both distance bins. Their within-recording differences were +1, −0.5, 0 and 0. Policy, specimen and selection effects can explain a pooled contrast. The halo reproduces a decreasing pattern but overpredicts the level. The default's predicted mean was 44.6% versus the observed 32.8%.

The joint split had 35/101 training flips, 3/16 validation flips and 7/20 test flips. The test set contains seven recordings. Compare mean negative log probability in natural log units, lower being better.

| Candidate | Validation | Historical test |
|---|---:|---:|
| Constant 35/101 from training | **0.5444** | **0.6475** |
| Original nominal coordinates | 0.6630 | 0.6781 |
| Corrected scale, effective width ≈2.982 Å | 0.6529 | 0.6749 |
| Single 1.1 Å Gaussian | 1.2463 | 1.2241 |
| Single 5.328 Å Gaussian | 0.5796 | 0.6564 |
| Alternative DFT threshold set | 0.9481 | 1.6859 |
| Core and halo | 0.6422 | 0.6704 |
| Projected with core and halo | 0.6468 | 0.6642 |

The constant performed best on these joint subsets. On the alternative image-and-lattice test subset, projection plus halo scored 0.7033 versus 0.6639 for the corrected single Gaussian. The small historical splits have been inspected repeatedly. This comparison cannot select a calibrated profile. It also cannot supersede the [previous directional endpoint test](history/quantum_events.md#five-second-experimental-check), which used a different outcome and a smaller sample.

**Priority for transfer.** Test the start anchor independently, retain a landmark and acquire repeated images with known registration. To distinguish chemistry from pointing error, compare interleaved offsets within the same specimen under measured current and profile, retaining incomplete and damaged outcomes. Preserve consecutive frames and timing so that a failed verification can be distinguished from a stable return. A fixed correction or a single preferred reaction model would conceal the present uncertainty.

## Reproduce the checks

From this checkout with Python 3.11, choose a writable output directory outside the source tree. The static geometry check needs only the bundled positions. The recording analysis reads and hashes the five original ZIPs listed in [stem_images.py](../examples/stem_images.py) from the cited Zenodo data. No recordings are downloaded by the scripts.

```bash
python -m pip install .
out=$(mktemp -d)
python examples/stem_calibration.py
python examples/stem_benchmark.py --pose --episodes 192 --seed 153700 --output "$out/posed.csv"
python examples/stem_benchmark.py --relative --episodes 192 --seed 507300 --output "$out/relative.csv"
python examples/stem_calibration.py /path/to/zips --output "$out/changes.json"
```

On 19 December 2026 the full suite passed 551 tests with 77 warnings in 262.81 seconds on Python 3.11.5. The fresh base-only wheel reproduced all rows of the prior 4,864-episode panel, the 2,304 pose trials and the 1,536 relative trials byte for byte. The separate 2,304-trial geometry ablation took 108.74 seconds. The 852-frame archive job took 115 seconds including startup. These are host timings. The wheel carries the working tree's 0.7.1 label, so use the source snapshot or wheel digest for identification.
