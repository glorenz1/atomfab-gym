# Tracking a moving specimen between scans

**A useful image measurement can be a poor forecast.** In a new test on 160 three-Si preparations, tracking the graphene lattice during each scan increased correct placements from 9 to 82 under persistent drift. The same controller missed every placement in a separate test with a sudden displacement of one lattice repeat. A regular lattice cannot establish its own absolute address.

The strongest evidence is about detector information and controller behavior **inside the simulator**. The available single-Si recordings do not support treating their entire apparent scan shear as persistent motion during a pulse. No new chemical rates or quantum trajectories enter this study. There is no hardware interface.

## Try it

The base package is sufficient. The controller sees images, scan duration and observable gaps. It has no access to the hidden motion schedule. Both runs below withdraw for the example seed. The separate endpoint calculation assumes an independently specified motion history.

```python
from dataclasses import replace
from math import sqrt

from atomfab_gym import PulseMonitor, STEMEnv, STEMScenario, StructureDesign
from atomfab_gym.agents.stem import image_controller
from atomfab_gym.physics.microscope import ADFCamera
from atomfab_gym.simulation.stem import STEMResponse

prepared = StructureDesign("pair", 12, 7, (179, 180), initial=(179, 181))
drawing = replace(prepared, initial=None)
camera = ADFCamera(pixels=(512, 512), pixel_dwell_s=15.9166666666667e-6,
                   current_pA=85.37, fwhm_A=1.1)
case = STEMScenario(interaction="nominal", surround=True, pbe_projection=True,
                    field_scale=1.14, rotation_deg=22., offset_A=(.24, -.12),
                    drift_A_s=(.12, .08), drift_changes=((6., -.08, .12),),
                    pointing_std_A=.15, settle_s=.15, blank_delay_s=.05,
                    scan_blur_A=sqrt(1.42**2 - 1.1**2),
                    scan_halo=(.5, 4.26), scan_background_Hz=320000.,
                    loss_image="contracted")

with STEMEnv(prepared, manual=True, scenarios=(case,), camera=camera,
             monitor=PulseMonitor(), scan_order="raster", raster_bin=8, scan_passes=4,
             max_steps=16, max_dwell_s=10., electron_budget=16e9) as env:
    for duration in (None, camera.duration_s):
        policy = image_controller(drawing, register="sites", review="raster",
                                  scan_duration_s=duration, fwhm_A=1.42, dwell_s=10.)
        obs, _ = env.reset(seed=6839220)
        while True:
            obs, reward, done, truncated, info = env.step(policy(obs))
            if done or truncated:
                break
        print(duration, env.audit()["reason"], reward, info["total_electrons"])

    # Separate offline experiment. One isolated Si and a known physical focus.
    model = STEMResponse(env.lattice, STEMScenario(drift_changes=((2., .1, 0.),)), 60., 35.)
    focus = env.lattice.positions[180, :2]
    law = model.isolated_endpoint(181, focus, live_s=5., start_s=0.)
    print(law["sites"][180], law["knock_on"], law["edge"])
```

### Which position does an action use?

* A [scenario](../atomfab_gym/simulation/stem.py) starts at `offset_A` with velocity `drift_A_s`. Each optional `drift_changes` entry sets a new velocity at an increasing positive elapsed time in seconds. Components are physical Å/s in the instrument axes, x right and y down on the display. Position stays continuous through a turn, including during settling and blanking. These are user-specified sensitivity cases. The schedule is available only from configuration and evaluation, never in the Gym observation.
* Every motion interval splits at velocity changes. Within an interval, the existing clocks and projected image use frozen midpoint positions, with at most 0.1 incident FWHM of travel per subinterval. The parked count monitor integrates the moving signal over each overlap. The optional schedule applies to the ordinary dynamics and to [weighted first-event sampling](stem-timing.md).
* The [motion estimator](../atomfab_gym/physics/registration.py) takes three or more equal, successive, top-to-bottom rasters within one command. `raster_motion(frames, field_A)` returns nominal xy Å of travel over the **whole stack**, or `None`. Fit the first three graphene reciprocal vectors on the sum. At those same frequencies, unwrap contrast phase across passes. A least-squares slope against normalized pass midpoint time gives the translation along the three projections. A fixed shear can distort these vectors without advancing their phases. Reject weak lattice order, distortion ≥0.04, any phase step ≥0.4 cycle or maximum fit residual above 0.075 cycle. These operating limits are diagnostic. Phase wrapping can hide a displacement even when the fit looks excellent.
* `align_rasters(frames, field_A, travel_A)` resamples each pass at its estimated displacement relative to mid-scan, including the scan row clock. Cubic interpolation introduces correlations and can undershoot zero. The [controller](../atomfab_gym/agents/stem.py) clips the review images at zero. Detector data and physical dose are unchanged. Reusing the earlier threshold on interpolated data requires a new operating check.
* Set `register="sites"` and pass the total `scan_duration_s` to opt in. Feed every observation in sequence, including reset and the stale image after a pulse. For consecutive scans with total displacements d₀ and d₁ in the specimen frame and a measured gap g, predict the shift between their midpoints as (d₀ + d₁)/2 × (1 + g/T), where T is one complete scan duration. Both velocity estimates come from already purchased images. This prediction selects a translation branch. The current lattice phase supplies the actual within-branch fit. A failed motion fit or unresolved branch causes withdrawal.
* The default tracked pulse uses the estimated position at scan end. To test persistence, `lead_fraction=.5` extrapolates another half of the **requested** dwell. A count trigger may end the pulse early. No realized future duration or motion enters this prediction. The original controller with `scan_duration_s=None` remains available. All comparisons use four rasters per command at the same incident dose as [the timing study](stem-timing.md).

## Decision tests

### Development and failure cases

We first compared using the last measured velocity throughout the gap against averaging the velocities on its two sides. Each condition used 128 paired one-hop episodes with Si at 179 and 181, targeting 179 and 180. The reference uses the same four-pass time-ordered review without global motion correction. All tracked columns aim at scan end. The middle variant informed the choice of the final rule.

| Hidden motion | No tracking | Carry previous velocity | Average both |
|---|---:|---:|---:|
| Steady, about 0.6 Å per scan | 4 | 46 | 46 |
| Stops at first scan end | 52 | 27 | 50 |
| Reverses at first scan end | 15 | 12 | 18 |
| Quarter-turn every six seconds | 28 | 20 | 35 |
| One additional lattice repeat during settling | 3 | 0 | 0 |

The slip test inserts a 2.46 Å translation in 0.1 s after the first image. The first observation contains no warning of that future displacement. The periodic carbon lattice can look the same after a full repeat. A tracked controller then aims at the wrong address. A stable, independently identified landmark or reliable instrument displacement measurement could resolve this ambiguity. An assumed fixed spectator cannot supply that guarantee.

### Fresh arrangements

![Paired changes in placement success and retrospective agreement with recorded endpoint estimates](stem-motion.png)

Each of 160 new starts has one central Si and two others two to four bonds away from it. All three-site sets are disjoint from 648 recorded starting sets in the study exclusion file. The task moves the selected Si by one bond and retains the other two. Initial positions are hidden. Rotation, scale, offset, projected geometry, drift speed and direction vary. The same preparations, episode seeds, time-ordered review, dose limits and count monitor are used for each rule. The stochastic streams can diverge after different commands.

Each cell lists **untracked / tracked to scan end / tracked with half-dwell lead**. Success needs a correct declaration. Preservation also requires that neither spectator ever moved. Damage counts known harm only. Exposure is mean total incident charge expressed in billions of electrons.

| Motion | Completed | Preserved | Damage | False declarations | Exposure |
|---|---:|---:|---:|---:|---:|
| Steady | 9 / 82 / 95 | 9 / 77 / 83 | 8 / 10 / 4 | 0 / 1 / 1 | 12.33 / 10.64 / 10.41 |
| Slow | 93 / 94 / 96 | 83 / 84 / 85 | 11 / 12 / 10 | 0 / 0 / 0 | 10.37 / 10.36 / 10.23 |
| Stops | 82 / 93 / 84 | 76 / 85 / 78 | 6 / 8 / 6 | 0 / 0 / 0 | 10.99 / 10.41 / 11.35 |
| Reverses | 42 / 62 / 30 | 42 / 57 / 28 | 6 / 5 / 8 | 1 / 0 / 1 | 10.53 / 8.44 / 9.02 |
| Random turns | 35 / 58 / 56 | 34 / 56 / 53 | 9 / 7 / 4 | 2 / 2 / 2 | 11.52 / 8.95 / 9.21 |
| Steady, alternative physics | 5 / 53 / 66 | 5 / 53 / 64 | 8 / 12 / 10 | 0 / 0 / 0 | 12.76 / 12.32 / 11.49 |

* Under steady drift, tracking to scan end gained **45.6 percentage points** of completion [38.1, 53.8] and 42.5 points of preservation [35.0, 50.0]. The damage change was +1.25 points [−3.75, +6.25]. Mean scans fell from 4.38 to 3.26 while mean pulse count rose from 1.67 to 2.19. More precise observation allowed more irradiation attempts. A safety benefit remains unproven.
* Half-dwell lead gained a further 8.1 points [1.25, 15.0] under steady drift, but **lost 20.0 points** [−26.9, −13.8] on reversal. The two cases have the same first observation distribution. A policy cannot identify which future motion it will encounter from those pixels alone.
* Alternative physics kept the same motion and varied several assumptions jointly. These include parked-timing exchange, a two-width pulse, favorable or conservative interactions and either exchange or an unresolved branch at a shared carbon. There were 7 / 8 / 13 unresolved episodes. They remain in the denominators. All other cases had no unresolved outcomes. This sensitivity check cannot isolate any one physical effect.
* Each 480-episode case took 83–183 seconds on one CPU thread, including setup and logging. This cost depends on drift, event support, episode length and software. Four passes still cost 4.17246 s and 2.22324 billion incident electrons per scan command under the idealized acquisition assumptions.

### Does alignment hide local damage?

The controller can make fewer mistakes by declining to act. We therefore measured progress **and** risky requests. In a separate conditional study, 240 randomized preparations per condition cover 153 different adjacent pairs with a distant third Si. Each controller can buy one extra scan. It then either requests a pulse, declares completion, withdraws or asks to keep observing. No requested pulse is delivered in this offline test. We use the [weighted first-reaction method](stem-timing.md) and normal dynamics on the second scan. Values below compare untracked → tracked review. Both use the forward temporal test.

| Case | Proceed within two views after a quiet first scan | Request pulse or declare after contracted loss | Same after stationary vacancy |
|---|---:|---:|---:|
| Slow | 100 → 100% | 6.43 → 6.05% | 11.63 → 11.24% |
| Steady | 67.50 → 99.58% | 4.79 → 6.84% | 9.00 → 8.86% |
| Quarter-turn halfway through the first scan | 90.42 → 100% | 6.05 → 7.21% | 11.31 → 11.33% |
| Steady, broader detector signal | 90.01 → 100% | 7.21 → 8.02% | 16.58 → 17.36% |

With steady motion, the median travel error on quiet scans was 0.042 Å. Second-image requests after a quiet scan dropped from 43.33% to 2.50%. The paired change in risky requests after contracted loss was **+2.05 points** [−0.39, +4.51]. Low warning rates on intact starts cannot certify that the controller reliably detects damage. Both the stationary and contracted products are frozen visualization hypotheses.

## Independent checks on archived images

We reused [Kevin Roccapriore's MAADF recordings at Oak Ridge National Laboratory](https://doi.org/10.5281/zenodo.10626248), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), associated with [Schwarzer et al.](https://doi.org/10.1002/admi.202400998). All 852 matched images from 54 recordings had previously been studied. We made three separate checks.

1. **Imposed shifts.** From each 512 × 512 frame, sample four symmetric subsets within 8 × 8 blocks over an interior 480 × 480 field. Translate the crop between views by a known integer offset of up to five native pixels per axis. On 176 historical test frames the fit returned 172 estimates, with median / 95th percentile vector errors 0.033 / 0.077 **nominal** Å. Stationary crops gave 173 estimates and 0.040 / 0.085 Å. Shifted crops may reuse pixels. Each stack comes from one recorded field, so this measures sensitivity to an imposed shift on real texture, without establishing the accuracy of physical motion tracking.
2. **Time order.** Use genuine sequences of three frames. For each of three reciprocal phases predict the third from the second, either holding phase fixed or repeating the last increment. Score the mean of 1 − cos(phase error). Lower is better. Across 744 triplets the averages were 0.5063 and 0.4947. The difference was −0.0116 [−0.0639, +0.0393] after resampling recordings. On 156 test triplets, 0.4704 and 0.4757 differed by +0.0052 [−0.0969, +0.1058]. The intervening pulses, scan corrections, time gaps and modulo-lattice ambiguity prevent a direct physical velocity interpretation.
3. **Physical outcomes.** Repeat the [endpoint comparison](stem-endpoints.md) with the combined projected geometry, two-width pulse and parked-timing exchange hypothesis. Infer apparent travel from [first-frame shear](stem-raster.md) alone. Assume the dopant was read at its row time, then extrapolate through the remaining fraction of that scan and a 5 s, 90 pA pulse. Compare stationary, directed, opposite and rotated motions. The only orientation information used in a motion forecast comes from the earlier frame. As in the prior study, imaging reactions, unknown waiting times and unresolved chemistry are omitted. All 279 original static forecast records match the archived fields.

| Hypothesis | Parity, 232 | Endpoint, 169 | Stricter endpoint, 126 |
|---|---:|---:|---:|
| Stationary | 0.569 | 0.953 | 0.938 |
| Extrapolate apparent motion | 0.593 | 1.003 | 1.006 |
| Opposite | 0.589 | 0.982 | 0.969 |
| Rotate +90° | 0.574 | 0.956 | 0.945 |
| Rotate −90° | 0.583 | 1.013 | 0.997 |
| Equal stationary and directed mixture | 0.567 | 0.957 | 0.949 |
| Equal four-direction mixture | 0.568 | 0.958 | 0.948 |

Entries are negative log probabilities in nats conditional on survival. Lower is better. Mixtures average joint masses before conditioning. On 169 endpoint proxies, extrapolation cost +0.050 nats [−0.038, +0.129]. On the small historical test subset alone (17 endpoints) it improved the score from 0.960 to 0.778. That subset and the aggregate point in different directions. Neither establishes that the shear is actual drift. The endpoint filters exclude the majority of the original 798 pairs. This study cannot identify true damage incidence or validate interacting-Si kinetics.

## Reproduction and limitations

* The simulated observation model uses the [earlier optics and integration conventions](stem-timing.md). The mechanical change is a rigid translation relative to the probe. Rotation, strain and nonrigid motion during a command remain unmodeled. No actuation occurs between passes. The controller assumes a known lattice orientation branch and an initially small offset unless given an independent reference.
* The development panel has 3,456 episodes plus 640 paired tests of the revised gap estimate, starting at seed 6839220. The fresh panel has 2,880 episodes, starting at 8930921. Draw starting sets with seed 702451, poses and velocities with 470933 + k, and turns with 921134 + k for index k from 0 through 159. Initial speeds range from 0.085 to 0.175 Å/s, scaled by 0.05 in the slow case. Random turns occur every 5 s. Stop and reversal occur after the first scan. Half-dwell lead uses the 10 s requested dwell. A model-specific count trigger can cut that short. Budgets are 16 commands and 16 billion incident electrons.
* The 7,680 conditional decisions use preparation indices k from 2800 to 3039. All cases except slow use velocities (±0.1, ±0.1) Å/s initially. The earlier conditional study's independent clock and detector seed rules apply. Motion was estimated from the actual simulated count stacks. The digital shift experiment uses seed 47623. Intervals use 4,000 paired bootstrap resamples of preparation indices or whole recordings, seed 301292. They do not quantify model discrepancy.
* `isolated_endpoint(..., start_s=...)` propagates one sparse matrix exponential per midpoint pose in chronological order. It requires a specified focus and rejects hidden pointing noise. The default retains the stationary guard. One test at 60 keV with two turns predicted 40.12% target occupancy and 1.855% loss, compared to 4,823 and 201 in 12,000 ordinary trials (40.19% and 1.675%). Total variation changed by 0.000261 with eightfold finer time subdivision. This verifies the solver against the simulator for one case. The simulated outcome law has no independent chemical validation from this check.
* The accompanying study archive includes the wheel, relevant source, test logs, original derived observations, scripts and a reproduction guide. It contains no raw microscope images.

**What would change the scientific conclusion?** Acquire independently timed repeated passes with a stable fiducial, known steering corrections and logged detector latency. Measure both the motion over a scan and the displacement during the blind gap, including jumps. Compare forecasts with independently confirmed endpoints and losses. Until then, use persistent drift, unpredictable motion and unresolvable slips as separate stress cases, never as calibrated deployment probabilities.

## Registration limit for the training environment

Even a noiseless image can support two different addresses. In
`tests/test_stem_motion.py::test_full_repeat_alias_after_competing_exchanges`,
one, two or three Si atoms can each exchange to either of two neighboring
carbons. The two resulting patterns differ by one graphene repeat. Moving
the specimen by the opposite repeat in the unobserved gap makes all four
expected raster frames agree, conditional on no further reaction during
readout. This is an ambiguity of the image. Event histories and their
probabilities can still differ.

There is a useful limit on this example. Project positions along the
repeat of length *a* = √3 × 1.42 Å. Each nearest-neighbor exchange changes
the sum of the Si projections by at most *a*/2. Two final patterns related
by one full repeat differ by *N a* in that sum for *N* Si. Starting from
the same known arrangement, the two paths therefore need at least *2N*
exchanges between them. The example attains this bound. It assumes intact,
visible substitutional atoms, known orientation and a rigid lattice.
Multiple exchanges in one dwell are allowed. The [release protocol](stem-release.md)
keeps a whole-repeat slip as a separate stress condition and withholds
the displacement from the policy. An external landmark or independent
position measurement could break the ambiguity.
