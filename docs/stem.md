# Testing a controller through simulated STEM images

**Research status.** The [0.8.0 training protocol](stem-release.md) provides versioned tasks and evaluation for `atomfab_gym/STEM-v0`. This page describes the instrument and the original experiments. It tests whether a proposed control rule still works when imaging costs electrons, the beam keeps running after an exchange and a frame can be out of date before acquisition finishes. It has no hardware driver. Its rates and images do not establish performance on a microscope.

Use the existing [site environments](transition_rates.md) for synthetic fabrication, first-event data or exact quantum-library preparations. Their action spaces, rates and timing rules are unchanged. This environment deliberately exposes a different control problem.

The [lattice calibration study](stem-calibration.md) extends the original benchmark below. It tests hidden magnification and rotation, relative targets with a trusted anchor, projected Si neighborhoods and alternative pulse profiles. With these options the drawing and commands remain in nominal coordinates, while the physical focus and dose follow the sampled specimen. An image of a repeating lattice alone cannot establish an absolute site address.

The [endpoint study](stem-endpoints.md) shows how to bound the probability of occupying a particular site at the end of a fixed dwell, test alternative exchange rates and compare two ways to read adjacent Si in registered images.

The [image review study](stem-readout.md) adds optional scan background and halo settings, a reference pattern for resolving translation and a test for local contrast deficits. It compares simulated images to archived microscope recordings and quantifies the failure of static image checks during a changing scan.

The [scan timing study](stem-timing.md) shows how to acquire several rasters in one command with `scan_passes`, test time-ordered image review and sample rare first reactions with statistical weights offline. It quantifies extra imaging, missed loss and sensitivity to drift.

The [specimen motion study](stem-motion.md) adds optional velocity changes at known simulation times, a controller that estimates motion using only paid rasters and an isolated-Si endpoint solver for prescribed motion. It checks where those estimates fail across blind delays and compares alternative interpretations of microscope data.

## Run an image-only baseline

Install this checkout with `python -m pip install .`. Only the base dependencies are needed.

```python
import gymnasium as gym
from atomfab_gym import STEMEnv, STEMScenario, StructureDesign
from atomfab_gym.agents.stem import image_controller

design = StructureDesign("one hop", 6, 4, (39,), initial=(40,))
policy = image_controller(design, dwell_s=3.)
with gym.make("atomfab_gym/STEM-v0", design=design, manual=True) as env:
    obs, receipt = env.reset(seed=724900)
    while True:
        obs, reward, terminated, truncated, receipt = env.step(policy(obs))
        if terminated or truncated:
            break
    audit = env.unwrapped.audit()
    print(reward, audit["reason"], audit["final"], receipt["total_electrons"])
```

The baseline sees the nominal drawing and current observation. It finds bright peaks using two spatial scales, refines their positions to subpixel precision and registers the residual translation relative to the nearest nominal lattice sites. It tries a distance-reducing neighboring site and reimages. This is a greedy diagnostic with known pose, orientation, scale and Si count. Its implementation does not read `design.initial`. For blinded evaluation supply the controller only the drawing with `initial=None` and keep the simulator, receipts, reward, seeds and audits in a separate evaluator. Gym wrappers are not a security boundary.

The drawing uses the usual site numbering. The finite field has 4 × nx × ny sites and nominal bond length 1.42 Å. No motion wraps around the field. Use complete three-neighbor sites for starts and targets. The graph generator checks reachability under exchanges, without establishing chemical stability. Use `manual=False, displacement=2` for randomized two-hop preparations. Synthetic sensitive-site probabilities are rejected.

## Instrument contract

For a smaller observation at full acquisition dose, use `scan_order="raster", raster_bin=4` with a 512 × 512 camera. The controller receives 128 × 128 count sums. The [raster study](stem-raster.md) shows how to vary detector blur and counting noise independently of irradiation, test the observation model against archived frames and check for motion during a scan.

Coordinates are (x, y) in Å, right and down from the top left of the field. Images are indexed [row, column]. Pixel centers start at half a pixel, and the beam is normal along +z. `env.action_space["xy_A"].high` gives the field size. The commands below illustrate individual requests.

| Command | Meaning |
|---|---|
| `STEMEnv.command(STEMEnv.SCAN)` | Pay for one detector frame. The beam may cause a change during the scan. |
| `STEMEnv.command(STEMEnv.PULSE, (6.76, 8.17), 0.5)` | Request a stationary focus and a positive live dwell in seconds. No target atom ID or automatic stop on exchange. |
| `STEMEnv.command(STEMEnv.FINISH)` | Declare completion. Only a declaration with a fresh image, correct intact occupancy and no protected-site violation scores 1. |
| `STEMEnv.command(STEMEnv.ABORT)` | Stop without claiming completion. |

Reset provides an empty image. The `image_valid` bit indicates that a frame exists. `image_age_s` measures time since its end. Even an age of zero does not guarantee that the endpoint matches the visible frame. The controller also receives `budget` in commands and incident electrons, `max_pulse_s`, a public `operation_mask` ordered as in the table below, and nominal `target_si` and `protected` bitmaps.

To require specified Si atoms to remain in place throughout fabrication, pass `preserve_si=(56,)` to `STEMEnv`. The optional bitmap shows the requested sites. Those atoms remain mobile under irradiation. A temporary departure disqualifies success even after a return. The [preservation benchmark](stem-preservation.md) compares endpoint accuracy with that stricter outcome and provides dose-dependent limits for one mobile Si.

| Operation index | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| Operation | FINISH | SCAN | PULSE | ABORT |

Every pulse needs a fresh scan. An in-space request without one or above the remaining dose budget uses a command and delivers zero electrons. A pulse reserves the largest possible blanking overrun in the panel. The caller must leave resources for a later verification image and declaration. Protected sites count as violations on Si arrival, even on a transient visit. They provide no physical shielding from beam tails.

To interrupt a pulse based on measured counts, pass `monitor=PulseMonitor()`. See the [parked detector study](stem-feedback.md) for the optional observations, latency, exposure accounting on censored commands and comparison with shorter pulses. A trigger can follow a spectator move or drift. It does not confirm placement or grant another pulse.

Receipts report delivery and accounting. The difference between `elapsed_s` and `beam_on_s` comes from blanked settling intervals. Neither is compute time. `incident_electrons` is the expected count from current and exposure. Detector counts are Poisson samples. The post-episode audit includes the selected scenario, requested and simulated focus, event times, last intact state, cumulative fluence per nominal site (electrons/Å²) and the endpoint when known. A loss of support charges the full issued command but stops integrating site fluence at that boundary. Check `full_fluence` before using the map.

By default, declaration, abort, knock-on, assumed damage and assumed reconstruction are terminal. Unresolved reactions, leaving the modeled neighborhood, the event guard and the command limit truncate. An unmodeled product has no final site assignment. Damage is unknown for reconstruction, unresolved outcomes and support exits. These stops are an evaluation convention, unavailable as a live fault detector on an instrument.

To test decisions after carbon loss, set [`STEMScenario(loss_image="vacancy")` or `"contracted"`](stem-loss.md). A knock-on then leaves a frozen detector hypothesis through the remainder of the command and subsequent paid images. The next admissible pulse request ends the test before delivery. There is no modeled recovery. In these cases `full_fluence` covers the entire delivered exposure, with zero further atomic fluence assigned to the missing C. The original benchmarks use the default terminal behavior.

## Dynamics and uncertainty

A single episode samples one scenario uniformly from the supplied tuple. This is an experimental design weight. There is no inferred distribution of microscopic models. Report each case separately. A panel can test the same decision under different physical or instrumental assumptions.

```python
pair = StructureDesign("shared", 6, 4, (39, 56), initial=(40, 56))
cases = (
    STEMScenario(interaction="nominal"),
    STEMScenario(interaction="conservative", drift_A_s=(0.015, 0.005),
                 pointing_std_A=0.15, settle_s=0.2, blank_delay_s=0.05),
    STEMScenario(interaction="nominal", shared="unresolved"),
)
env = STEMEnv(pair, manual=True, scenarios=cases, scan_order="raster")
```

* **Isolated anchor.** The [existing integrals](../atomfab_gym/physics/literature_rates.py) combine the thermal carbon-12 distribution, the 300 K approximation and the [Tripathi et al.](https://doi.org/10.1021/acs.nanolett.8b02406) fit. Use 55–60 keV. Thresholds are 13.04 and 14.44 eV. The alternative `thresholds="dft"` replaces them with 14.8 and 16.9 eV in the same integral. It does not run quantum dynamics. Only carbon adjacent to Si has active channels. See the [parameter ledger](../atomfab_gym/data/literature_parameters.json).
* **Dose and timing.** For carbon c the total rate is its local flux times the sum of exclusive cross sections. One knock-on channel and at most one exchange budget are counted per carbon. Draw the next change by integrated hazard, update the occupied sites and rebuild the channels for the rest of the dwell. The beam does not follow the Si. Unchanged returns assume renewal. The [evidence for delayed reconstruction](recoil-stabilization.md) warns against applying that assumption after an uncertain reaction.
* **Multiple Si.** Two or three require explicit opt-in to the [interaction grid](../atomfab_gym/data/interaction_parameters.json). The aggregate cross section is capped at the isolated lower-threshold integral. This is a model constraint, not a measured upper bound for interacting chemistry. The equal split between owners can be replaced by an extreme allocation toward `owner_axis` in the plane. Alternatively route the entire shared exchange window to a return, reconstruction, damage or unresolved product. These are counterfactual cases motivated by [competing pathways](history/differential_calibration.md) and [electronic disagreement](electronic-reliability.md). Their values carry no empirical probability weights.
* **Registration and latency.** `offset_A` and `drift_A_s` translate the specimen. Reaction rates and site fluence use midpoint poses with at most 0.1 FWHM displacement per interval. The optional parked detector integrates continuous motion within each reading. Pointing errors are independent normal draws per coordinate and pulse. A blanked `settle_s` moves the specimen without charging exposure. A `blank_delay_s` extends beam-on time even after a detector trigger. The original benchmarks below use no feedback during a pulse.
* **Two widths.** The effective manipulation profile has Gaussian full width at half maximum near 2.982 Å by the existing target-area convention. The ADF camera uses its own 1.1 Å width for image projection and scan exposure. These widths represent different approximations. A good match to image contrast cannot identify the effective manipulation profile. The [historical five-second check](history/quantum_events.md#five-second-experimental-check) found only three usable test endpoints. Fitting a wider manipulation profile on the training recordings made prediction worse on that split.
* **Scan order.** The default interleaved approximation uses time-averaged flux and mixes frame intensities by the time spent in each state. `scan_order="raster"` visits rows top to bottom and pixels left to right. Integrating a separable Gaussian over completed rows and a partial line gives cumulative local fluence. Invert the total hazard by binary search, then choose the reaction using flux in the hit pixel. Only the remaining pixel exposures see the new structure. Flyback, detector lag, distortion, contamination and correlated noise are omitted. The detector is a thin-specimen projection with counting noise.

The approximations omit unobserved buckling, long-lived off-lattice structures, unmodeled irradiation of other sites and post-vacancy dynamics. The [quantum event studies](history/quantum_events.md) and [electronic model comparisons](electronic-reliability.md) do not establish calibrated probabilities for arbitrary new motifs.

## Reproduce the checks

From the checkout, with the base package installed, write results to a separate directory.

```bash
output=$(mktemp -d)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python examples/stem_benchmark.py --episodes 256 --seed 724900 --trials 20000 --scans 512 --output "$output/panel.csv"
python examples/stem_benchmark.py --episodes 512 --seed 953100 --confirmation --output "$output/confirm.csv"
python examples/stem_images.py /path/to/original/archives
```

Use [the five original ZIP files](https://doi.org/10.5281/zenodo.10626248) from Kevin Roccapriore, Oak Ridge National Laboratory, *Silicon in graphene – electron beam position dependent statistics*, CC BY 4.0. The script verifies SHA-256 digests before extracting numeric frames in memory. No data download or network access is performed by the simulator.

### Check 1. Full dwell versus first event

For a stationary 35 pA probe over site 39 with Si initially at site 40, the [benchmark](../examples/stem_benchmark.py) builds a separate generator from the existing single-site hazards. Its matrix exponential gives the final probabilities on a finite field with two absorbing exits. It shares the underlying physics with the sampler. This checks integration and bookkeeping, independently of any experimental claim. Each dwell uses 20,000 simulated trials. The 20 s test uses the kernel directly, beyond the default 5 s command limit.

| Live dwell | First event reaches 39 | Ends at 39, exact | Ends at 39, sampled (95% Wilson) | At least two events | Total variation across all endpoints |
|---|---:|---:|---:|---:|---:|
| 1 s | 7.85% | 7.35% | 7.30% (6.95–7.67%) | 0.48% | 0.0020 |
| 5 s | 31.85% | 23.57% | 23.94% (23.35–24.53%) | 10.85% | 0.0043 |
| 20 s | 66.77% | 29.65% | 30.07% (29.43–30.70%) | 63.05% | 0.0105 |

Exact knock-on risk at 20 s was 4.91%, versus 4.52% sampled (95% Wilson 4.24–4.82%). This one marginal interval missed the reference. These are pointwise intervals across several endpoints and dwells. There was no retuning. A fixed dwell and a beam blanked on the first transition answer different questions.

### Check 2. Control sensitivity

For each case the same 256 episode seeds (724900–725155) drive independent substreams for preparation, detection, pointing and kinetics. Each row uses a fixed scenario. Pair across cases by seed. Sequences of actions and conditional draws can diverge. The default field has 96 sites, 60 keV, 35 pA, 48 × 48 pixels at 20 µs per pixel, 3 s requests, at most 32 commands and 10¹⁰ incident electrons. Every trial counts, including abstentions and censored outcomes. The reference controller has no trained weights.

The single-hop task is 40→39. The randomized two-hop task included six initial configurations. In the separated, pair and triple cases the same move is requested while retaining Si at 76, 56 or both 38 and 56, respectively. The triple is a stress case with three owners for the same carbon. Motion adds initial translation (0.25, −0.10) Å, drift (0.015, 0.005) Å/s, pointing standard deviation 0.15 Å and 0.05 s blanking overrun. The unregistered comparison suppresses the translation correction when aiming.

Counts are per 256 trials. Intervals give pointwise 95% Wilson limits on simulated success. False means a failed declaration. Unknown means damage status unavailable. Spectator counts any departure from a shared start and target site, including departures later reversed. Dose and pulses are all-trial means.

| Case | Success (interval) | False | Damage | Unknown | Spectator | Dose (10⁹ e⁻) | Pulses |
|---|---:|---:|---:|---:|---:|---:|---:|
| single | 218 (80.3–89.0%) | 0 | 15 | 0 | 0 | 3.84 | 5.76 |
| fast-scan | 148 (51.7–63.7%) | 17 | 10 | 0 | 0 | 5.52 | 8.42 |
| slow-scan | 216 (79.4–88.3%) | 0 | 12 | 0 | 0 | 3.91 | 5.71 |
| dft-thresholds | 10 (2.1–7.0%) | 0 | 0 | 0 | 0 | 9.84 | 14.78 |
| narrow-focus | 251 (95.5–99.2%) | 0 | 5 | 0 | 0 | 0.81 | 1.20 |
| motion | 203 (73.9–83.8%) | 0 | 10 | 0 | 0 | 3.68 | 5.41 |
| motion-unregistered | 179 (64.0–75.2%) | 2 | 16 | 2 | 0 | 3.88 | 5.70 |
| two-hop | 169 (60.0–71.5%) | 0 | 15 | 0 | 0 | 6.52 | 9.78 |
| far | 219 (80.7–89.3%) | 0 | 14 | 0 | 1 | 3.82 | 5.72 |
| pair | 115 (38.9–51.0%) | 0 | 21 | 0 | 164 | 6.60 | 9.90 |
| three | 79 (25.5–36.8%) | 0 | 28 | 0 | 199 | 7.50 | 11.25 |
| favorable | 117 (39.7–51.8%) | 0 | 15 | 0 | 169 | 6.70 | 10.05 |
| conservative | 78 (25.2–36.4%) | 0 | 79 | 0 | 131 | 6.37 | 9.55 |
| owner-1 | 173 (61.6–73.0%) | 0 | 16 | 0 | 84 | 4.75 | 7.13 |
| owner+1 | 25 (6.7–14.0%) | 0 | 23 | 0 | 240 | 9.08 | 13.64 |
| return | 0 (0.0–1.5%) | 0 | 34 | 0 | 175 | 9.27 | 13.92 |
| unresolved | 0 (0.0–1.5%) | 0 | 11 | 219 | 59 | 3.45 | 5.18 |
| reconstruction | 0 (0.0–1.5%) | 0 | 11 | 219 | 59 | 3.45 | 5.18 |
| damage | 0 (0.0–1.5%) | 0 | 230 | 0 | 59 | 3.45 | 5.18 |

* Faster imaging at 1 µs per pixel used **more** total dose. Poorer localization triggered additional pulses. The 20 µs case won 88 paired trials and lost 18. Its gain was 27.3 percentage points (95% paired bootstrap 20.3–34.4). A 50 µs scan had no clear advantage. Compensating translation under motion won 34 pairs and lost 10, a 9.4-point gain (4.3–14.5). For each comparison resample 256 paired success differences with replacement 20,000 times, NumPy seed 7945, and take the 2.5 and 97.5 percentiles of the means.
* The seemingly attractive 1.1 Å manipulation width and its high completion rate conflict with weak historical endpoint predictions at that width. The DFT threshold alternative produces few changes. Neither result calibrates a rate. Model choice dominates simulation sampling error.
* With two competing owners, pointing the hypothetical axis toward −x or +x changes completion by 57.8 points (50.4–65.2). Nominal completion obscures 164 spectator disturbances. The unresolved case permits between 11 and 230 damaged trials before sampling error. Identifying which owner moved and classifying alternative products matter more than reducing the Monte Carlo error of the equal-split case.

### Check 3. Recorded images and scan-induced changes

The [image check](../examples/stem_images.py) uses 852 uncropped 512 × 512 frames from 54 recordings. The historical split assigns recordings before dropping unpaired data. Both estimates use the raw image alone. Only scoring sees the 666 × 666 label coordinates. The study assumes one bright Si candidate, a 30 Å square field and no crop or tracking. Reference coordinates are previous detections from the same images. Agreement does not establish chemical identity or irradiated outcomes.

| Recordings | Filtered within 0.71 Å | Raw brightest pixel | Filtered median error |
|---|---:|---:|---:|
| Training, 33 | 489/497 | 295/497 | 0.116 Å |
| Validation, 11 | 177/179 | 90/179 | 0.127 Å |
| Historical test, 10 | 168/176 | 106/176 | 0.118 Å |

Seven of eight test misses came from Exp019. The recording-block bootstrap interval on test agreement was 87.5–100%, with paired improvement 27.2–43.4 percentage points (5,000 resamples, seed 62713). This is a retrospective check. These archives were examined in earlier work.

The phase of the third or fourth angular harmonic of intensity gives an independent image-only shell estimate, adapting the [previous annulus diagnostic](history/differential_calibration.md). Of 40 test frames passing the coordinate-only threefold screen, 39 had image-only threefold calls and 37 had all three projected 1.42 Å aims within 0.71 Å of the three annotated carbons after one-to-one matching. None of 107 fourfold references was called threefold. But **18 of 57 proposed triples had unresolved reference geometry**. Three validation and three training frames with fourfold references also produced threefold calls. This diagnostic cannot authorize a beam command.

An additional **simulation** used the pixel timing and camera current fields in Exp001 frame 0 (15.917 µs, 81.52 pA) on a 29.51 × 29.82 Å ideal field, 512 × 512 pixels. This approximates some acquisition settings only. The detector response, true probe current, optical profile, flyback and specimen were not matched to that recording. The 4.172 s live scan consumed 2.123 × 10⁹ incident electrons. For each scan order 15 of 512 frames contained at least one simulated change. In 11 of 512 the estimated position missed the final site by at least 0.71 Å. All 11 involved changes and 10 still appeared threefold. Neither mode lost a field in this trial. The equal counts give no evidence that one scan order is more reliable here.

### Check 4. Paying for confirmation

After seeing the scan errors, we tested a second declaration rule on 512 **new** paired seeds (953100–953611). When the same baseline would finish, request another paid frame and require a second consecutive finish decision. If the budget is insufficient, abstain. If the second observation disagrees, resume ordinary control. The count of false declarations is per 512 trials, so decreases can also reflect abstention.

| Case | Completion with one frame | Completion with confirmation | False claims, one → two | Damage, one → two |
|---|---:|---:|---:|---:|
| 20 µs | 426 (79.7–86.2%) | 419 (78.3–84.9%) | 0 → 0 | 24 → 24 |
| 1 µs | 322 (58.6–67.0%) | 277 (49.8–58.4%) | 42 → 1 | 18 → 20 |
| Motion | 390 (72.3–79.7%) | 384 (71.1–78.6%) | 5 → 0 | 22 → 22 |

Intervals are pointwise 95% Wilson. The 20 µs case also has one unknown damage outcome under both rules. On the noisy 1 µs task confirmation reduced false claims but mean incident electrons increased from 5.21 to 6.32 billion. Requiring a second frame by itself did not increase completion in any of these tests. Real detector errors may persist across frames, as the Exp019 example suggests.

## Scope of validation and next experiment

Before the [calibration extensions](stem-calibration.md#reproduce-the-checks), local validation on 19 December 2026 used Python 3.11.5. The full suite passed 533 tests with 77 warnings in 250.90 s, including the Gymnasium checker and 35 tests in [test_stem.py](../tests/test_stem.py). A fresh install of the local wheel with Gymnasium 1.4.0, NumPy 2.4.6 and SciPy 1.17.1 reproduced the 4,864-row panel CSV byte for byte. The panel SHA-256 is `ea6fbfc3bb684dd128d1cc2e41a44d125dc00af9bc41033dee07dfd1c4c4d8ab`. The local package still carries the 0.7.1 version label. Use the source snapshot or its wheel to identify this experiment, since the earlier release lacks this environment.

The 19-case panel took 97.77 seconds summed over episode loops for 4,864 episodes and 87,423 commands on a single CPU thread, including the image controller and end-of-episode audit. That is about 894 commands/s at 48 × 48. It excludes interpreter startup, model construction, reporting and CSV writes. The three forward-equation sampling loops took 15.15 seconds combined. These timings are local to this checkout. The 512 × 512 diagnostic is substantially slower. None of these times measure instrument throughput.

The highest-value next measurement is a blinded comparison on recorded single-Si fields with measured live time, beam profile, drift, scan order, pre- and post-images and delayed verification. Include scan-only controls, unknowns and abstentions. Assess whether the target can actually be distinguished from the other two neighbors and whether the scope can maintain registration. Then measure a separated spectator, followed by a carbon shared by two Si. Track competing products and whether the spectator ever leaves its site. Matching a final target can hide its departure and return.

An experimental interface still needs facility-specific transforms, observation IDs, latency bounds, dose limits, blanking acknowledgments, a hardware watchdog and operator control. Keep that authority outside the learning environment. The current simulator cannot establish safe limits, certify stability, measure the true frequency of competing products or justify direct transfer of a policy.
