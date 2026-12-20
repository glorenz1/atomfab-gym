# Can scan timing reveal a changing specimen?

A scanned image can show the old structure in one row and a different one in the next. In a simulation of an adjacent Si pair and a distant third Si, a static carbon-contrast check cleared **41%** of scans with carbon loss followed by contraction. Splitting the same incident dose across four passes and keeping their time order reduced the missed fraction to **9%**. Summing four passes and applying the old check missed **52%**.

This benefit applies to a **simulated observation problem**. The fast detector model has no calibrated response to a changing specimen. The time-aware check also rejected many intact quantum geometries and warned on 17 of 37 scorable three-neighbor microscope images. Ordinary fabrication trials showed little change attributable to the new review rule. Keep it optional.

![Paired comparison of detector count checks under simulated carbon loss and exchange, alongside full episode completions](stem-timing.png)

## Run one experiment

Use the base package from this checkout. The controller sees the target, a paid scan, instrument status and budgets. The example uses the first pose of the two-Si benchmark. The unconditioned run ends in withdrawal for the listed seed.

```python
from dataclasses import replace
from math import sqrt
import numpy as np

from atomfab_gym import PulseMonitor, STEMEnv, STEMScenario, StructureDesign
from atomfab_gym.agents.stem import image_controller
from atomfab_gym.physics.microscope import ADFCamera
from atomfab_gym.simulation.stem import STEMResponse

design = StructureDesign("pair", 12, 7, (179, 180), initial=(179, 181))
camera = ADFCamera(pixels=(512, 512), pixel_dwell_s=15.9166666666667e-6,
                   current_pA=85.37, fwhm_A=1.1)
case = STEMScenario(interaction="nominal", surround=True, pbe_projection=True,
                    field_scale=1.14, rotation_deg=22., offset_A=(.24, -.12),
                    drift_A_s=(.006, .003), pointing_std_A=.15,
                    settle_s=.15, blank_delay_s=.05,
                    scan_blur_A=sqrt(1.42**2 - 1.1**2), scan_halo=(.5, 4.26),
                    scan_background_Hz=320000., loss_image="contracted")
policy = image_controller(replace(design, initial=None), register="sites",
                          review="raster", fwhm_A=1.42, dwell_s=10.)

with STEMEnv(design, manual=True, scenarios=(case,), camera=camera,
             scan_order="raster", raster_bin=8, scan_passes=4, monitor=PulseMonitor(),
             max_steps=16, max_dwell_s=10., electron_budget=16e9) as env:
    obs, _ = env.reset(seed=5990367)
    while True:
        obs, reward, done, truncated, info = env.step(policy(obs))
        if done or truncated:
            break
    print(obs["scan_frames"].shape, env.audit()["reason"], reward, info["total_electrons"])

    # Offline only. This draw is conditional on a selected first reaction.
    response = STEMResponse(env.lattice, case, 60., 35., scan_order="raster", raster_bin=8)
    draw = response.sample_raster(design.initial, camera, np.random.default_rng(4193800),
                                  passes=4, first="knock-on")
    print(draw["weight"], draw["reason"], len(draw["events"]))
```

### What the policy receives

* In [STEMEnv](../atomfab_gym/environments/stem.py), `scan_passes=1` preserves the original interface. With multiple raster passes, each SCAN divides the specified pixel dwell equally among complete forward rasters. One command buys the whole stack. There is no control opportunity, additional delay or read noise between passes. Motion and specimen changes continue across pass boundaries.
* Each completed stack gives `scan_frames[pass, row, column]` and an `image` summed across passes. Counts are Poisson draws, clipped for int32 storage. Old images age after a pulse. Respect `image_valid` and `image_age_s`. If the response becomes unsupported, no partial image is released. With a frozen product enabled, imaging can continue after loss but the next pulse request is censored before delivery.
* The scan covers 512 × 512 native pixels with 8 × 8 binning, a total of 4.17246 live seconds and 2.22324 billion incident electrons. Four passes give 3.97917 µs per native pixel **per pass**. Total time and electrons per command stay fixed. Sample paths and location-specific dose can change. Drift uses midpoint intervals limiting motion to 0.1 probe FWHM per interval. Splitting the scan also changes that discretization. No assumption about flyback overhead, detector bandwidth or accessibility of such a scan on hardware has been verified.

### Why time order might help

The [review rule](../atomfab_gym/agents/stem.py) estimates lattice pose and one to three bright sites from the total image. It fits an intact field with uniform background, narrow atomic contrast and a broader Si component. It tests both ideal and displaced geometries. For each candidate neighboring C, it checks two possible changes, disappearance alone or disappearance with the neighboring Si atoms shifting toward the missing column. The second template uses the fractional shift 1/(1 + number of owners). It omits the change of the broad halo. Both products are hypotheses.

`raster_scores` divides residuals by the square root of fitted counts, projects out the common intensity fit and scales by residual scatter. The static score tests a change present throughout. The forward score also tests each possible onset pass and seven crossing rows spanning ±0.6 effective FWHM about each C. A crossing row is weighted by its remaining height. Earlier pixels contribute no change, later ones the full template. The reversed control reverses both the order of passes and the slow scan direction on the same data. Both maxima include the static fit. Horizontal timing within a row is unresolved.

The threshold of 4 came from synthetic pilot scans. This maximum over correlated alternatives has no calibrated significance level. The old check uses a deficit of 0.5 apparent C units. The controller requests a fresh, fully charged image on a warning and withdraws on a repeated warning on a separate scan. An unavailable fit prompts another scan when affordable. The controller receives no reaction record, weight or true registration.

### Sample rare events without changing the interaction physics

[STEMResponse.sample_raster](../atomfab_gym/simulation/stem.py) can generate ordinary scans or weighted offline draws. For a fixed preparation let L(t) be cumulative hazard of the selected first event type and H(t) that of all competing types, integrated along the unchanged scan up to t. Both clocks use the existing cross sections and local fluences. To sample a selected first event before the end T, draw uniform U and invert

```text
P    = 1 − exp(−L(T))
L(t) = −log(1 − U P)
w    = P exp(−H(t))
```

Conditional site selection uses instantaneous contributions to the selected clock. Its proposal density is the selected intensity times exp(−L(t))/P. Multiplying by w recovers the joint first-event density, including survival against competing events. Later changes, including reversals, use ordinary dynamics. For a quiet scan the weight is survival against all marks. An impossible requested type raises an error. These weights correct sampling under the chosen model only.

Average w to estimate stratum mass. Divide Σ(w × outcome) by Σw for a conditional fraction. Retain unsupported draws in the mass, report them separately, and count an unscorable image as withheld. For unconditional expectations sum contributions over mutually exclusive first types. Never add the stationary and contracted versions of the **same** loss. Ordinary Gym episodes never request a conditioned reaction.

For one pass over the four pair poses, 300 draws estimated first-loss probability 0.00083563 against 0.00083634 by [independent integration](stem-readout.md). Quiet mass was 0.96359813. The analytic isolated-Si tests check individual weights at one and three passes. These are consistency checks within the model.

## Results

### Blind image checks

Each entry below gives percentages for **one pass with the old amplitude check → four passes with forward timing**, conditional on the indicated first event. Wrong exchange readout means the check passed despite incorrect inferred final sites or subsequent loss. The denominator includes every draw beginning with exchange. A withheld quiet image costs another decision. All rates include failed fits in their denominators.

| Preparation | Poses | Quiet withheld | Loss with contraction cleared | Stationary loss cleared | Wrong exchange readout cleared |
|---|---:|---:|---:|---:|---:|
| Fixed pair | 300 | 0 → 1.67 | 46.30 → 9.50 | 45.28 → 13.17 | 31.96 → 8.71 |
| Mixed, one to three Si | 400 | 0 → 0.50 | 46.92 → 6.61 | 44.71 → 13.51 | 31.92 → 7.74 |
| Same poses with broader signal | 400 | 0.74 → 0 | 40.96 → 9.47 | 41.40 → 23.06 | 22.45 → 9.37 |
| Same poses without halo or background, 10% signal | 400 | 0.25 → 0.50 | 47.69 → 7.63 | 50.04 → 24.03 | 35.85 → 10.51 |
| Pair plus distant Si | 240 | 0 → 0 | 41.15 → 8.66 | 41.75 → 13.17 | 36.43 → 8.02 |

The last group had 161 distinct starting arrangements, disjoint from the 120 mixed and 365 earlier endpoint benchmark starts. The new geometry combines familiar local environments. It does not independently test previously unknown chemistry. A third atom in the 5–6.5 Å annulus around the field center was more than 5 Å from both pair members.

On that group, within four passes, reversing the clock cleared 17.30% of contracted losses, 41.82% of stationary losses and 22.13% of incorrect exchange readouts as a fraction of all exchange-first scans. Forward minus reversed differences were −8.64, −28.65 and −14.11 percentage points. Paired 95% bootstrap intervals were [−12.28, −5.32], [−34.52, −22.93] and [−18.61, −9.91]. A retrospective threshold comparison at about 99% quiet acceptance also favored forward timing for the two loss products. These controls suggest useful temporal evidence beyond summing counts.

There is a cost. The four-pass timing check cleared just 25.95% of exchange-first scans in this group, including the 8.02% with incorrect endpoints. A policy that simply refuses every image would have zero wrong clearances. Under faster motion (±0.1 Å/s on each axis, 150 mixed poses) even **two** passes withheld 18.66% of quiet images, versus 0.66% with one forward pass. Movement of the whole field can mimic a reaction.

### What would the controller actually do?

In an independent **offline decision test**, each drawing moved the lower-index Si of an adjacent pair by one bond while keeping a distant spectator. The controller started from a reset observation and saw only count images, its drawing and the normal instrument fields. We supplied charge and masks for up to two scans using observations from the same instrument. If it requested a second scan, the simulation continued from the first endpoint, with ordinary uncertainty and a second full imaging charge. The test stopped at the next decision. No requested pulse was executed.

There were 200 fresh poses per condition, 131 distinct starts and 48 start sets absent from both the previous endpoint benchmark and the 240-pose group. This gave 9,600 decision records across the three camera conditions, two pass counts, two checks and four strata including the two alternative loss products. Preparation indices were 1500–1699. Random streams for scan j used [801731 + k, j] for clocks and [596012 + k, j] for counts.

| Scenario | Request pulse or declare after contracted loss | Same after stationary loss | Buy second image after a quiet scan | Proceed within two images after a quiet first scan |
|---|---:|---:|---:|---:|
| Matched | 41.09% → 6.28% | 42.43% → 9.77% | 0% → 0.50% | 100% → 100% |
| Broader signal | 38.10% → 8.74% | 38.77% → 20.13% | 0.50% → 0.50% | 99.50% → 100% |
| Faster drift | 44.63% → 3.78% | 41.63% → 9.77% | 0% → 45.00% | 100% → 66.50% |

For the matched contracted case the change was −34.81 percentage points [−41.50, −28.00]. Four passes with amplitude alone still made post-loss requests in 50.69% of those cases. The faster-drift rule often declined to proceed even without an initial event.

**How often does this matter?** In the matched scenario the estimated mass of first loss was only 0.001188 per initial scan. Summing the exclusive quiet, exchange-first and contracted-loss contributions gives the following model expectations. These are weighted projections per 10,000 preparations, not counts from 10,000 ordinary episodes.

| Per 10,000 preparations | Old | Four passes with timing | Paired difference [95% interval] |
|---|---:|---:|---:|
| Post-loss pulse request or declaration | 4.88 | 0.75 | −4.13 [−4.92, −3.32] |
| Pulse requested at an already reached target | 14.99 | 2.39 | −12.60 [−25.68, −0.25] |
| Additional image after the first | 278.01 | 424.90 | +146.89 [+62.63, +269.82] |

One extra image has roughly the same incident charge as **10.18 s** of the 35 pA parked beam, spread across a different area. That comparison concerns charge only. Extra images can themselves trigger changes. In the fast-drift case the projected cost rose by 4,396 extra images per 10,000 preparations. A lower conditional error can be expensive or result from near-abstention. This evidence does not justify a universal scan protocol.

### Ordinary fabrication episodes

These are separate closed-loop tests using standard, unconditioned Gym steps. Each column compares **one pass with amplitude review → four passes with timing review**, with 128 paired seeds per task. Completion requires a correct declaration. Preservation additionally requires that no spectator left its site during any exchange. The controller has a budget of 16 commands and 16 billion electrons. It can request a pulse of up to 10 s, subject to the simulated detector feedback and switch delay.

| Task | Completed | Preserved | Damage | Wrong declarations | Mean scans | Mean incident electrons, billions |
|---|---:|---:|---:|---:|---:|---:|
| Isolated Si | 99 → 102 | 99 → 102 | 3 → 3 | 0 → 0 | 2.86 → 2.88 | 9.22 → 9.27 |
| Pair | 52 → 57 | 41 → 45 | 5 → 5 | 1 → 0 | 3.51 → 3.48 | 11.96 → 11.83 |
| Three Si sharing a C | 22 → 29 | 18 → 21 | 7 → 6 | 3 → 0 | 3.88 → 3.80 | 13.43 → 13.24 |
| Broader pair signal | 51 → 55 | 41 → 43 | 4 → 3 | 1 → 0 | 3.52 → 3.51 | 11.95 → 11.92 |
| Drifting pair | 1 → 2 | 1 → 2 | 7 → 6 | 0 → 0 | 4.41 → 4.39 | 14.80 → 13.56 |

Four passes **with amplitude review** completed 101, 57, 29, 55 and 2 episodes respectively. Nearly all observed gains are therefore shared by the old rule. The pair completion change of +3.91 percentage points had a paired bootstrap interval of [+0.78, +7.05], while the damage change of zero had [−3.12, +3.12]. Very few losses occurred during imaging. Only one such loss was seen in the entire four-pass amplitude panel, in the drifting task. The ordinary trials cannot resolve small differences in post-loss behavior. The drift test uses roughly 0.6 Å travel during one command. Neither controller reliably completes that task.

One CPU thread took about 11–12 seconds for 128 baseline pair episodes and 22 seconds for the four-pass timing controller. The fast-drift case required more pose intervals. These wall times exclude interpreter startup. Splitting dose increases computation even when live beam time stays fixed.

### Tests outside the assumed image templates

**Existing quantum endpoints.** We repeated the [frozen patch experiment](stem-readout.md) with 64 fresh orientation and noise seeds per geometry, one and four passes. All were scorable. At four passes the timing check cleared 63/64 relaxed isolated recoveries and 64/64 relaxed isolated exchanges, but **only 1/64 relaxed shared pairs** and 52/64 relaxed three-Si controls. The old amplitude check on those same stacks cleared 51/64 and 53/64 of the multi-Si controls. Every trial on the hot isolated exchange endpoint was flagged, as were all trials on the isolated bridge, four selected PBE ejections and the three PBE, GFN1-xTB and DFTB asymmetric pair ejection endpoints. This tests detector sensitivity to stored coordinates. It measures neither product lifetimes nor reaction probabilities. Repeated noise draws do not increase the number of independent quantum endpoints.

**Recorded microscope frames.** We reprocessed 852 previously used single-dopant frames in 54 recordings from [Kevin Roccapriore, Oak Ridge National Laboratory](https://doi.org/10.5281/zenodo.10626248), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [Schwarzer et al.](https://doi.org/10.1002/admi.202400998) and [the recording protocol](stem-raster.md). We averaged 4 × 4 and 8 × 8 blocks in each original frame. Exp042 frame 5 included negative block intensities and was withheld at both resolutions. We applied no artificial clipping or background correction. Analog intensities and unknown detector statistics limit this comparison.

On the earlier test split, at 8 × 8 binning, the forward check warned on 17/37 scorable frames with three apparent neighbors (40 total), 104/104 with four (107 total), and 13/23 with ambiguous geometry (29 total). For three neighbors, the reversed control warned on 14/37. At 4 × 4 binning these counts for three neighbors were 25/37 forward and 24/37 reversed. Each recording contains single rasters, with no matched fractionated exposures or independent labels for when a C left during a line. The projected neighbors are a geometry proxy. These results cannot calibrate an in-scan damage detector.

### Scope and reproduction

All cases use the existing 60 keV clocks. Interacting sites use the nominal uncalibrated scenario. Scan signal uses a 1.42 Å effective core and a 4.26 Å broad component with equal fractions and uniform 320,000 counts/s background. The mismatch case uses a 1.57 Å core, 5.2 Å broad component and 84% signal. In both cases the incident probe FWHM is 1.1 Å. Multi-Si projections, instantaneous contraction and stationary vacancies are sensitivity models. A frozen image after loss cannot predict further chemistry. No changes were made to microscopic rates or electronic models.

The accompanying study archive contains the scripts, derived counts, seeds, test logs, source and wheel. Check its START.md for commands. The experiments used the following settings.

* 22,080 offline scan records. Index k starts at 600. Preparation, clock and count seeds were 7427932 + k, 4193200 + k and 9519843 + k. Each k is paired across pass counts and first-event hypotheses. The mixed panel cycles through isolated, adjacent, shared, connected triple and three-owner sites. Rotation ranges from −26° to +26°, field scale from 1.10 to 1.19, translation up to 0.32 Å per axis. Both ideal and displaced starts are used. One, two and four passes were tested except in the faster-drift scan panel, which used one and two.
* 2,816 full episodes, starting at seed 5990367, with one and four passes under each rule, plus two passes on the pair. Pairing shares seeds and poses. Changing the scan order and the number of random variates can change the realized events. Each subpass has its own counting noise in the effective counting model.
* 1,664 frozen endpoint images, using seeds 9589320–9589383. The 13 endpoint geometries were reused without new quantum calculations. Archived microscope frames are retrospective checks.
* Intervals are percentile ranges across 4,000 paired bootstrap resamples of trial indices, seed 119942. The fixed pair and mixed image panels retain pose or shape blocks. Intervals describe finite Monte Carlo samples under the chosen scenarios. They exclude model error, uncertainty in the actual specimen, multiple comparisons and hardware timing. A zero count does not imply zero risk.

**Implication for experimental transfer.** Preserve time-resolved readout as an observation option. A useful next measurement would compare paired forward and reversed rasters of a known stable field under measured motion, matched charge and realistic electronics. Obtain independently checked before/after structures and time-stamped detector data before using any threshold to authorize a pulse. The simulator has no hardware connection.
