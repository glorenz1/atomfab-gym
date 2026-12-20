# Which silicon moved, and where did it land?

**Main result.** A simulated fabrication failure can be an observation error. With ideal lattice geometry, two neighboring Si often produced one bright maximum. Changing only how the controller reads a registered image raised correct pair completions from 9 to 52 in 128 paired simulations. With a projected relaxation of the local lattice, the same change moved the count from 55 to 56. Neither method recovered from an error of a whole lattice repeat in the assumed origin.

![Two simulated detector images with the true Si centers marked and the paired completion counts under four assumptions](stem-endpoints.png)

This study adds alternative exchange clocks and a calculation of the full dwell distribution to [STEM-v0](stem.md). The existing simulator defaults are unchanged. The experimental comparison below is a retrospective test on single-Si images. All multi-Si results are simulated. The data still lack independent, registered two-Si outcomes at known fluence.

## Try a finite pulse

Use the base installation. Supply a hypothetical preparation and focus, independently of a Gym episode. Here Si 40 should move to 39 without Si 56 ever leaving. Both Si are adjacent to C39. The controller receives no simulator state from this calculation.

```python
from atomfab_gym import STEMScenario
from atomfab_gym.environments.lattice import Lattice
from atomfab_gym.simulation.stem import OPEN, STEMResponse

lat = Lattice(6, 4, pbc=OPEN, bond=1.42)
scenario = STEMScenario(interaction="nominal", pbe_projection=True,
                        core_halo_A=(1.1, 3*STEMScenario().fwhm_A),
                        exchange_reference="parked_timing")
model = STEMResponse(lat, scenario, 60., 90.)
result = model.pulse_distribution(
    (40, 56), lat.positions[39, :2], 5., preserve_si=(56,),
    tolerance=1e-5, max_states=512)
lower = result["intact"].get((39, 56), 0.)
print(lower, min(1., lower + result["omitted"]))
print(result["departed"], result["knock_on"], result["omitted"])
```

The requested duration is actual live seconds, current is pA and the focus is physical xy in Å at normal incidence. This offline calculation excludes scan dose, pointing uncertainty, blanking delays, feedback and drift. The stochastic environment supports those effects separately.

* `intact` maps sorted tuples of Si site IDs to endpoint probabilities. Mass back at the start includes paths that moved and returned. `edge`, `knock_on`, `damage`, `reconstruction` and `unresolved` record separate stopping events. These are first exits from intact dynamics, even when the simulator can render a frozen post-loss image.
* With `preserve_si`, `departed` absorbs the first exchange away from a requested spectator, including a move to the boundary. Later arrivals and damage on that path are excluded. Omit this option to calculate ordinary endpoint occupancy and unconditional modeled loss. A preservation calculation cannot by itself quantify all damage.
* `omitted` is numerical truncation mass. A small value says nothing about model error. The unresolved chemical branch is a distinct modeled event. Under the stated model, bound any collection of outcomes by summing its reported mass and adding at most **one** copy of the omitted mass, up to floating point error.

### Why the bound holds

The [pulse solver](../atomfab_gym/simulation/stem.py) builds a sparse continuous-time generator on a growing set of intact configurations. It uses the same local marks, conditional owner weights and probe as the sampler. A path that crosses the frontier enters an absorbing bin indexed by its first outside state. Propagating a unit mass at the start with the matrix exponential gives the probability of each event before any crossing. Only paths that crossed could add further mass. The solver expands the bins carrying the most probability and recomputes from time zero, restoring returns. It stops once the total frontier mass reaches tolerance or the state cap binds. Check the returned mass in either case. This is the [finite state projection method](https://doi.org/10.1063/1.2145882) applied to a stationary dwell.

The [regression tests](../tests/test_stem_endpoints.py) compare against the previous single-Si solver and a dense equation enumerating every interior pair on a 3 × 2 sheet, including spectator stops and all five shared-branch scenarios. A separate check compared six five-second cases with 12,000 stochastic simulations each (seeds 469181–469186). All 54 category bounds overlapped simultaneous 95% binomial intervals using Bonferroni correction. The stochastic check shares the transition law and validates numerical consistency.

| Case | Expanded configurations | Omitted probability | Forward solve (s) | 12,000 samples (s) |
|---|---:|---:|---:|---:|
| Single | 21 | .0000021 | .009 | 2.57 |
| Pair | 187 | .0000054 | .220 | 6.17 |
| Triple | 332 | .0000080 | .440 | 5.04 |
| Triple with two spectators | 15 | .0000007 | .023 | 6.67 |
| Pair with unresolved shared reaction | 158 | .0000053 | .185 | 4.73 |
| Triple with shared reconstruction | 440 | .0000058 | .335 | 2.57 |

These single-thread times are for one start, focus and duration per case, 60 keV, 90 pA and tolerance 10⁻⁵. They compare two ways of estimating a distribution. The sampler remains cheaper for an individual step. A tight tolerance can exceed the state cap. In a separate default triple at 256 states the remaining mass was .0023 with tolerance 10⁻⁷.

## Which physical hypotheses should be tested?

The 60 keV default isolated productive exchange area is 0.38254 barn and the fitted loss area is 0.008996 barn. The optional `exchange_reference` applies a different **effective** productive area before the shared-carbon and local interaction rules. The remaining exchange window produces no change under the renewal assumption. The loss window stays fixed. The same case persists during scans and parked commands. Lower exchange can increase loss during a long dwell if the Si stays near the irradiated carbon longer.

| Option | Effective exchange (barn) | Evidence and assumption |
|---|---:|---|
| `None` | .38254 at 60 keV with fitted thresholds | Existing [literature integral](transition_rates.md) |
| `"parked_timing"` | .29787 | [Reanalysis of the 60 keV timing bars](history/differential_calibration.md#transfer-between-energies-and-reaction-channels) in [Tripathi et al., Fig. 5](https://arxiv.org/pdf/1712.08755). Grouped first-hit times, 35 pA, one carbon and 26% target fraction |
| `"scan_capped"` | .13129 | [38 jumps in Susi et al., Table I](https://arxiv.org/pdf/1407.4274#page=20), divided by summed exposure to all three neighbors with each fraction capped at 1 |
| `"scan_raw"` | .11615 | Same 38 jumps using the unmodified three exposure fractions |

These are conditional sensitivity cases. The [three-neighbor likelihood](history/quantum_validation.md#independent-dose-check) and the authors' single-jumping-carbon convention have different denominators. The parked histogram and paper text disagree on counts, and the scan data challenge a stationary rate. A change in beam profile, isotope or missed reversals can masquerade as a different productive cross section. Use these alternatives only at 60 keV with fitted loss. The constructor rejects other energies and mixed DFT thresholds. The older irradiation and synthetic training environments retain their own laws.

## Can the models predict destinations in recorded images?

We reanalyzed [Kevin Roccapriore's MAADF data](https://doi.org/10.5281/zenodo.10626248) (ORNL, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)) from the [single-dopant study](https://doi.org/10.1002/admi.202400998). The derived results use image alignment, angular classification and command metadata. The five original ZIPs are checksum-verified by the loader. From a repository checkout run

```bash
python -m examples.stem_endpoints /path/to/archives --output /tmp/endpoints.csv
```

The [analysis](../examples/stem_endpoints.py) assumes an intact 1.42 Å graphene lattice. It uses the earlier [image and lattice screen](stem-calibration.md) and the five-second command stored in the next record. The threefold signature changes sign under every nearest-neighbor hop. A reversal constrains parity but does not specify a direction.

1. Require initial agreement of the local image triplet with the background lattice. Orient an ideal lattice by the triplet. The beam request cannot select the observed endpoint.
2. Estimate displacement directly from the two bright maxima. Also estimate it after adding the later record's drift vector, reversing its component order and interpreting it in 30/666 nominal Å units. Multiply both by the starting frame's apparent scale. This sign and unit convention is a hypothesis. On 320 four-neighbor pairs without a recorded offset change in an exploratory check, median apparent displacement fell from .52 to .19 Å but the 90th percentile rose from 1.00 to 1.36 Å. Neither estimate is an independent motion reference.
3. Require both offset records, no recorded offset change, the same nearest site within half a bond under both displacement estimates, and agreement of that site's graph parity with the image pair. Keep all ambiguous outcomes separate. Compare to the beam's nearest initial carbon only after determining the destination.

Of 798 pairs, 279 passed the start screen. Of these, 16 lacked a starting offset, 12 changed offset and 251 had a recorded constant offset. Among the 251, 209 had resolved parity and **169** in 28 recordings passed the endpoint checks. There were 112 apparent returns to the start, 42 endpoints at the nearest requested neighbor, four at another neighbor, ten two bonds away and one three bonds away. The 42 intended neighbors among 47 odd endpoints should not be read as an overall success probability. A final location does not determine the number of exchanges.

Only 17 endpoint proxies in five recordings were in the historical test split, including three odd endpoints. The same recordings have been studied repeatedly. The criteria favor stable, easily registered fields. Report the 110 unmatched endpoints among eligible starts, plus the 519 other pairs, when interpreting these results.

### Predictive checks

Propagate each actual command for 5 s on an open 8 × 5 lattice at nominal 90 pA, 60 keV and a stationary focus, omitting imaging exposure. Divide intact site mass by total intact probability for the scores. Use the [existing projected Si neighborhood and peak-matched core plus halo](stem-calibration.md) with core 1.1 Å and halo three times the effective Gaussian width for the combined model. No cross sections were selected from endpoint labels.

| Model | Parity, 232 | Exact site, 169 | Four outcome groups, 169 |
|---|---:|---:|---:|
| Default | .652 | 1.153 | 1.064 |
| Projected | .648 | 1.119 | 1.031 |
| Combined | .596 | .980 | .890 |
| Combined, capped scan | .575 | 1.017 | .924 |
| Combined, parked timing | .569 | .953 | .863 |
| Projected, single 1.1 Å Gaussian | 1.241 | 2.985 | 2.760 |
| Distance baseline | — | — | .870 |

Lower scores are better, in nats per selected observation. The parity check uses all 232 classified pairs regardless of offset. Four groups distinguish the start, intended neighbor, other neighbor and more distant sites. The empirical baseline holds out a recording and uses distance to the nearest ideal neighbor in three bins with cutoffs .5 and 1 Å. Each bin borrows two observations of the remaining recordings' prevalence with half-count smoothing per class.

The combined timing hypothesis gained .200 nats on exact sites over the default (95% recording bootstrap .079–.328). The gain remained positive on the stricter 0.55 Å screen (.197, 126 endpoints), the joint coordinate and image screen (.144, 99), and the local triplet alone (.231, 188). These overlapping checks are exploratory. On four groups its gain over distance alone was **.007 nats** (−.068 to +.107). These intervals resample whole recordings 10,000 times with seed 706443 and keep predictions fixed.

The combined timing model still predicts 51.8 intended and 14.1 other neighbors across the selected commands, compared with 42 and four inferred. At the midpoint it predicts 21.95% odd outcomes, above the earlier 6.25–14.58% range from resolved and unresolved pairs. The capped scan case fits that contrast better but predicts 31% on-carbon parity, below the corresponding 36.23–49.28% range. **Keep competing cases available.** There is no validated replacement for the default.

## How much does image interpretation matter?

```python
from dataclasses import replace
from atomfab_gym import PulseMonitor, STEMEnv, STEMScenario, StructureDesign
from atomfab_gym.agents.stem import image_controller
from atomfab_gym.physics.microscope import ADFCamera
import numpy as np

drawing = StructureDesign("adjacent", 12, 7, (179, 180), initial=(179, 181))
camera = ADFCamera(pixels=(512, 512), pixel_dwell_s=15.9166666666667e-6,
                   current_pA=85.37)
base = STEMScenario(interaction="nominal", surround=True, field_scale=1.15,
                    rotation_deg=24., scan_blur_A=np.sqrt(1.42**2-1.1**2),
                    scan_fraction=.1, blank_delay_s=.05)
panel = (base, replace(base, pbe_projection=True),
         replace(base, pbe_projection=True, core_halo_A=(1.1, 3*base.fwhm_A),
                 exchange_reference="parked_timing"))
policy = image_controller(replace(drawing, initial=None), register="sites", dwell_s=10.)
with STEMEnv(drawing, manual=True, scenarios=panel, camera=camera,
             monitor=PulseMonitor(), scan_order="raster", raster_bin=8,
             max_steps=16, electron_budget=16e9, max_dwell_s=10.) as env:
    obs, _ = env.reset(seed=1179380)
    while True:
        obs, reward, done, truncated, receipt = env.step(policy(obs))
        if done or truncated:
            break
    print(reward, env.audit()["reason"], receipt["total_electrons"])
```

This illustrative panel samples one sensitivity case per episode. Equal frequency is a design choice, unrelated to likelihood. Use separate cases to score worst-case performance.

The original `register="lattice"` [reference controller](../atomfab_gym/agents/stem.py) searches for distinct bright peaks. `register="sites"` evaluates the same filtered contrast at registered lattice coordinates, ranks **all** visible sites and selects the known number of dopants. It abstains on failed registration, insufficient coverage, ties at the cutoff or a weakest selected signal no more than five scaled median absolute deviations above the median. This is a heuristic contrast check. Both controllers need the correct translation branch. The site method cannot infer a relative anchor or perform the peak-based loss review.

### Independent simulated starts

A pilot used seven fixed site sets. The subsequent comparison drew 365 other preparations across single, adjacent pair, separated pair, connected triple and three neighbors around a carbon, using 192 fresh trials per family, with varying rotations, magnifications and translations. Each paid scan used the [noisy 8 × 8 readout](stem-raster.md). Score against the **end** of the scan, including trials with events. Registration failure and abstention count against accuracy.

| Geometry | Correct set by peaks | Correct set by site contrast |
|---|---:|---:|
| Ideal, adjacent pair | 40/192 | 185/192 |
| Ideal, connected triple | 29/192 | 184/192 |
| Ideal, all five families | 633/960 | 930/960 |
| Projected, all five families | 929/960 | 931/960 |
| Projected with an unreported translation near a full lattice repeat | 0/960 | 0/960 |

The ideal pair is 1.42 Å apart. Superposing the isolated-site projection shifts the two Si centers to 1.789 Å separation. That geometric stress case alone can change whether a bright pair resolves into two peaks. Neither separation has been established as the correct interacting configuration under this beam.

### Closed-loop trials

Both methods used the same command rule, 10 s maximum dwell and [count feedback](stem-feedback.md) with 0.05 s blanking delay. The task moves 181 to 180 with 179 occupied at the endpoint. The 512² camera, 64² observed counts, current, budget and step cap match the code above. The four scale and angle conditions, Gaussian pointing uncertainty, settling and slow drift are in [the raster example](../examples/stem_raster.py). Each condition has 128 paired seeds starting at 1179380. Entries show peak finding → site contrast.

| Case | Correct completion | Also preserved 179 | Knock-on | False declaration |
|---|---:|---:|---:|---:|
| Ideal, default rates | 9 → 52 | 9 → 46 | 8 → 10 | 0 → 0 |
| Projected, default rates | 55 → 56 | 48 → 49 | 2 → 2 | 0 → 0 |
| Projected, halo and parked timing | 49 → 49 | 46 → 46 | 6 → 6 | 0 → 0 |
| Wrong registration origin | 0 → 0 | 0 → 0 | 10 → 8 | 3 → 3 |

For ideal geometry, the paired completion gain was 33.6 percentage points (95% bootstrap 25.8–41.4) and mean electron consumption fell by 2.50 billion (1.87–3.15 billion). The damage difference was +1.6 points (−2.3 to +5.5). The projected case gained only 0.8 points. Bootstrap intervals resample paired seeds 10,000 times with seed 844913. The wrong-origin case used zero rotation and a 2.46 Å translation. Both methods committed to the wrong branch.

**Loss countercheck.** Given a frozen contracted vacancy and enough budget after the first post-loss frame, the site method requested another pulse on 178/192 pair images and incorrectly declared completion on the other 14. Peak finding requested 171 pulses, declared three times and asked for 18 new images. Both requested another pulse in all 192 uncontracted pair images. These are counterfactual decisions on synthetic images. No pulse was executed on a damaged structure. Keep explicit [post-loss challenges](stem-loss.md) and a separate damage detector in any transfer assessment.

### Changing the clock can change the value of feedback

A separate 5,760-episode panel used the original peak controller on the same sheet and instrument. Compare a fixed 10 s pulse to a count-interrupted pulse under matched budgets. The table gives correct completions out of 192 per arm, seeds 736195–736386. Each comparison uses independent commands after observations diverge. The archived rows also retain a 3 s control.

| Response assumption | Single fixed → feedback | Pair fixed → feedback | Pair knock-on fixed → feedback |
|---|---:|---:|---:|
| Default | 119 → 151 | 5 → 14 | 16 → 11 |
| Projected | 118 → 155 | 57 → 79 | 19 → 15 |
| Combined | 148 → 153 | 65 → 71 | 7 → 6 |
| Combined, parked timing | 130 → 136 | 56 → 60 | 6 → 6 |
| Combined, capped scan | 87 → 92 | 37 → 40 | 10 → 11 |

For the pair, the feedback gain was 11.5 points with projection alone (95% paired interval 5.2–17.7), versus 2.1 points with the combined timing case (−1.0 to +5.2). This apparent policy benefit depends on both chemistry and the assumed spatial distribution of signal. A correct detector response to an unintended move can worsen a placement decision.

**Implications for a microscope.** The first priority is paired imaging of independently identifiable adjacent Si, including an absolute registration marker and a control for altered coordination. Blind the readout to the goal and verify it after a delay. Then compare intended placement, wrong neighbors, remote endpoints, preservation and damage under matched dose. A lower aggregate prediction loss alone cannot warrant a control policy, an automatic retry or a new default exchange clock.

## Local verification

The complete suite on Python 3.11.5 passed 625 tests in 197.54 s with 82 warnings. A fresh CPU environment installed the local 0.7.1 wheel with only base dependencies. It reproduced 6,752 previous benchmark rows byte for byte across the original panel (4,864), feedback (1,536), loss (192) and preservation (160). A separate clean installation ran both examples above and reproduced every field in 132 paired-controller rows. In the first example the requested endpoint with spectator preservation had probability between 0.204817 and 0.204825 under the specified scenario. The second example aborted after about 15.48 billion electrons. An abort is a valid trial outcome.

The snapshot uses the existing development version number. Its wheel SHA-256 is `f405a9fe2c846f351757a2680d9941f283f0b585b4b50bbb386fae0ec72db71b`. These checks establish software consistency. They leave the physical accuracy of the interaction and imaging assumptions open.
