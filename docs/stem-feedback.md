# Can a detector signal improve a fabrication decision?

**Simulation result.** For one isolated Si under the default spatial response, a count-triggered pulse left the Si on the target in 1,008 of 2,048 trials. Reassigning the same charged durations between independent trials gave 517 successes. The difference measures the value of timing a stop to the specimen. Whether a microscope can supply enough contrast, with low enough delay and drift, remains an experimental question. Once two Si share the illuminated carbon, the signal can be equally strong for the wrong atom.

This opt-in experiment extends [image-only control](stem.md) and [lattice registration](stem-calibration.md). No new forces, reaction rates, event labels or learning algorithm are used. The environment's default remains a full live pulse followed by a separate paid image.

![Feedback timing improves simulated capture, but the advantage shrinks for shared carbon and drift produces false triggers.](stem-feedback.png)

## Try it

The requested dwell is a maximum before blanking delay. Reserve enough electrons for that maximum, regardless of whether a trigger is likely. Use the last pulse's counts to investigate a decision. A new scan is still required for a declaration to earn credit or to issue another pulse.

```python
from dataclasses import replace
from atomfab_gym import PulseMonitor, STEMEnv, STEMScenario, StructureDesign
from atomfab_gym.agents.stem import image_controller

plan = StructureDesign("one hop", 6, 4, (39,), initial=(40,))
panel = (STEMScenario(surround=True, blank_delay_s=.05),)
sensor = PulseMonitor(integration_s=.15, period_s=.22, relative_rise=.10)
controller = image_controller(replace(plan, initial=None), register="lattice", dwell_s=10.)
with STEMEnv(plan, manual=True, scenarios=panel, monitor=sensor,
             scan_order="raster", max_dwell_s=10.) as env:
    obs, info = env.reset(seed=308700)
    while True:
        cmd = controller(obs)
        obs, reward, ended, truncated, info = env.step(cmd)
        if cmd["operation"] == env.PULSE:
            n = obs["pulse_samples"]
            print(info["delivered_s"], obs["pulse_counts"][:n], obs["pulse_trigger"])
        if ended or truncated:
            break
    print(env.audit()["reason"], reward, info["total_electrons"])
```

* Pass `monitor=None` for the original observation space. Use `PulseMonitor(relative_rise=None)` to observe a full planned dwell without interrupting it.
* `pulse_counts[:pulse_samples]` is the prefix of completed readings from the last delivered pulse. The remaining entries are padding. `pulse_trigger` is a detector decision. A short pulse can deliver electrons without completing any reading. A subsequent scan keeps the trace for the next decision. Reset clears it.
* The [monitor](../atomfab_gym/physics/microscope.py) begins integrating at onset. Each gate spans `integration_s` and gates start `period_s` apart. A count strictly above `(1 + relative_rise)` times the positive mean of **earlier** counts requests blanking. The first reading supplies a baseline. A jump early in this gate can go undetected. No further counts are collected once blanking has been requested. Reactions and dose continue through `blank_delay_s`.
* The [receipt](../atomfab_gym/environments/stem.py) charges actual simulated exposure including the delay when known. The receipt reports delivery and accounting without a reaction label. The [simulator](../atomfab_gym/simulation/stem.py) stops tracking sites and fluence on losing reaction support. On such a stop it withholds the trace from the terminal observation. The offline audit retains the observed prefix and the trigger time in live seconds after onset, if any. If later blanking is unknowable, `censored_delivery=True` marks a **maximum charge** through the planned end plus delay. Neither the terminal boundary nor the audit is an instrument fault signal.

## Instrument evidence and simulation assumptions

[Tripathi et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC6089495/) used 150 ms averages of an analog MAADF voltage at 55 keV with a 10% change criterion. [Supplementary Fig. S2](https://arxiv.org/pdf/1712.08755#page=18) describes a 30 s timeout. They also describe 10 s exposures at 60 keV. A simulated feedback comparison at 60 keV is a counterfactual application of that readout principle.

I checked the [published supporting PDF](https://doi.org/10.1021/acs.nanolett.8b02406.s001) by reading the centers of 729 square vector markers, calibrating against the axis ticks and splitting on gaps longer than two seconds. The seven segments had 137, 61, 113, 69, 136, 136 and 77 points. Mean time between plotted samples by segment was 0.220–0.225 s. Three lasted about 30 s. The previous-mean rule applied to the absolute plotted voltage fired at the last marker in three shorter segments. A fourth ended at an 8.0% increase. This does **not** recover the original control software, sampling timestamps or all triggers. It motivates varying integration time, readout interval and blanking lag independently.

For a stationary pulse the instantaneous expected count rate is

$$
R(t) = R_{bg} + \sum_i \Phi(x_i,t)\,\sigma_{Z_i}^{ADF}.
$$

Here flux is in incident electrons per Å² per second, and the camera's accepted scattering areas are in Å² including efficiency. The optional background is in counts/s. The pulse current and spatial profile drive both irradiation and this readout. The scan current, pixel dwell and imaging width apply to imaging. With `surround=True` exterior carbon contributes detector contrast only. The 70–200 mrad default camera, an ideal Poisson sensor and the pulse footprint are **hypotheses**. They do not reproduce an MAADF voltage amplifier, gain, dark offset, lag, correlated noise or measured transmission.

The event sampler integrates each gate over all overlapping structural states and drift slices. A waiting time can span many gates. Completed counts use a separate random stream. A trigger cuts the current interval only at the delayed beam-off time. An earlier exchange, including one during the delay, changes all subsequent rates. Gaps cost dose. There is no event interrupt or signal to identify the moving atom. In a symmetric pair, exchanging either Si into the central carbon replaces the same scattering contrast at the same two radii. Both sides therefore have identical centered count distributions for that change under the ideal geometry.

## How much could any predetermined pulse schedule achieve?

The offline `STEMResponse.open_loop_bound(target, live_s)` gives an upper bound for reaching an **exact configuration at the endpoint**, from outside it. It applies to a single fixed hypothesis, including the projected geometry or a Gaussian mixture, at fixed current and energy and the same spatial profile throughout. One may vary the focus or randomize duration independently of specimen evolution. No decision may depend on the current trajectory. All exits count against occupancy. The bound does not apply across paid scans, observation-dependent stops, survival selection or an initially occupied target.

For a single Gaussian let the target be one interior site, the bond length be $d$, and the peak exchange rate be $a$. At any focus the arrival rate into the target from a neighbor is proportional to flux at the target. After arrival the same beam can move the Si away again. The three displacement vectors to the new neighbors sum to zero. Dividing their fluxes by target flux and applying the arithmetic–geometric mean inequality cancels the linear focus term. Escape divided by the incoming rate is at least

$$
r = 3(1+\sigma_{loss}/\sigma_{jump})\exp(-4\log(2)d^2/w^2)
$$

for FWHM $w$ and ideal, unshifted sites. Let $A(t)$ be the largest instantaneous arrival rate from any single precursor and $p(t)$ the unconditional target mass. Then $A(t)\le a$ and

$$
p'(t)\le A(t)[1-(1+r)p(t)],\qquad
p(T)\le \frac{1-\exp(-(1+r)aT)}{1+r}.
$$

The inequality follows by integrating the linear differential inequality, including all reversals. Averaging over independent schedules preserves it. Increasing the overall clock rate cannot exceed the asymptote $1/(1+r)$.

For a general target, enumerate only one-jump predecessors. Each predecessor places one carbon at the incoming position. Sum leaving areas by carbon in the target structure. For each triangle of those carbons surrounding the incoming position, use positive barycentric weights $u_i$, relative positions $x_i$, outgoing areas $b_i$ and incoming area $c$. The weighted geometric mean gives the following lower bound on the escape-to-arrival ratio.

$$
\exp\left[\sum_i u_i\log\frac{b_i}{cu_i} -
\frac{4\log 2}{w^2}\sum_i u_i\|x_i\|^2\right].
$$

Take the strongest triangle per Gaussian component. Weight components by their **center** intensities. This is conservative because the component bounds increase with width, and displacement raises the relative weight of broader components. Take the smallest ratio and largest peak arrival over possible precursors. If no triangle qualifies the ratio contribution is zero, giving a weaker bound. If there is no arriving channel the bound is zero. These numerical checks concern the implemented finite-field Markov process. They make no claim about unmodeled chemistry.

### A falsifiable difference between beam models

Under the default effective width of 2.982 Å at 60 keV, the asymptote is 37.92%. Even with unbounded dose a single Gaussian would need FWHM at most 2.232 Å for the bound to allow 50%, keeping the other assumptions fixed. [Schwarzer et al., section 5](https://advanced.onlinelibrary.wiley.com/doi/10.1002/admi.202400998) report approximately 50% intended transitions on neighbor at nominal 90 pA and 5 s. This tension merits checking the width and whether the same rate law applies immediately after the switch. The published aggregate does not establish the unconditional intact endpoint probability under a known profile. Selection, image dose, registration, beam shape and sample size matter.

The following calculation starts at site 90 of an open 8 × 5 drawing. Aim at its first ideal neighbor and use 60 keV, 90 pA and 5 s without feedback, drift or scans. The forward equation includes recrossings, knock-on and field exits. All entries are simulated probabilities.

| Profile or geometry | Exact target | Knock-on | Any predetermined schedule, upper bound |
|---|---:|---:|---:|
| Default Gaussian | 0.303 | 0.032 | 0.356 |
| 5.328 Å Gaussian | 0.163 | 0.016 | 0.196 |
| 1.1 Å Gaussian | 0.941 | 0.031 | 0.970 |
| Core plus halo at unchanged peak and current | 0.529 | 0.020 | 0.575 |
| Default with projected sites | 0.340 | 0.030 | 0.388 |
| Core plus halo with projected sites | 0.514 | 0.019 | 0.582 |

The two-component profile uses 1.1 Å and three times the effective width. Agreement on one approximate number cannot select it. Its [held-out parity predictions](stem-calibration.md#what-the-competing-models-predict) failed to beat a constant on the joint screen. Conversely, the 5.328 Å model's better conditional parity score coexists with weak spatial control. Measure the response versus offset and repeated irradiation after a switch before attributing discrepancies to timing alone.

## Test 1. Does the detector tell us when to stop?

Isolate timing with a specified initial state and beam at the ideal position of site 39. There are no scans, drift or steering decisions. The request is to move 40 to 39, retaining 56 for the pair or 38 and 56 for the triple. Each row uses 2,048 independent seeds, 935600–937647. Default conditions are 60 keV, 35 pA, a 10 s request, 50 ms blanking lag and 10% trigger. Use nominal interaction factors and equal owner allocation. At 55 keV request 30 s.

Compare three pulse rules on the same stochastic streams.

1. **Fixed** delivers the full request plus lag.
2. **Feedback** uses the integrated counts and latency.
3. **Reassigned** delivers the duration charged to the neighboring independent feedback trial, swapping adjacent seeds in pairs. No information from the current trial determines its own stopping time. The charged durations have exactly the same empirical distribution. This is an offline control for the benefit of any shortening. Because unsupported tails are charged conservatively, it cannot establish equality of dose absorbed by intact material.

| Case | Fixed | Reassigned | Feedback | Feedback gain over reassigned, percentage points (95%) | Predetermined bound |
|---|---:|---:|---:|---:|---:|
| Single | 614 | 517 | 1,008 | +24.0 (22.1 to 25.9) | 33.7% |
| Pair | 252 | 201 | 428 | +11.1 (9.7 to 12.5) | 22.8% |
| Triple | 172 | 145 | 267 | +6.0 (4.9 to 7.0) | 22.8% |
| Single at 55 keV | 259 | 237 | 298 | +3.0 (2.2 to 3.7) | 13.7% |
| Projected geometry | 655 | 532 | 1,019 | +23.8 (21.9 to 25.6) | 36.3% |
| 5.328 Å Gaussian | 304 | 304 | 304 | 0.0 (0.0 to 0.0) | 17.1% |
| Core and halo | 954 | 714 | 1,066 | +17.2 (15.6 to 18.7) | 50.8% |
| 1 s blanking lag | 617 | 552 | 952 | +19.5 (17.6 to 21.5) | 34.5% |
| Background 300,000 counts/s | 614 | 612 | 617 | +0.2 (−0.05 to 0.6) | 33.7% |

Entries count supported exact endpoints. Each interval resamples the 1,024 independent two-seed blocks 5,000 times (seed 7862). Identical outcomes give a degenerate bootstrap interval. These pointwise intervals quantify simulation sampling only. All additional beam and electronics cases are sensitivity tests.

The isolated feedback success fraction was 49.2% (Wilson 95% interval 47.1–51.4%). That exceeds even the 37.9% unlimited-time bound under the same Gaussian response. Mean charged time was 7.143 s for both feedback and reassigned controls. Mean time in modeled support was 7.070 and 7.075 s, respectively. The exact forward equation predicts 29.6% under fixed dwell and 24.3% averaged over the reassigned durations. Feedback is useful here because it correlates exposure with state. The pair and triple feedback results stay below the corresponding bounds. This test does not establish optimal control or an advantage over all controllers that reimage.

**A trigger can follow the wrong move.** Of 1,045 triggers for the pair, the first prior event came from a spectator in 540 cases. Only 421 ended on the exact target. For the triple these counts were 654 and 262 out of 982. The pair had 893 spectator departures under feedback versus 769 under reassignment. A signal that helps completion can also increase a competing risk. Even for one Si, raising blanking lag from 50 ms to 1 s reduced the number of correct triggered endpoints from 986 to 883 out of 1,049.

## Test 2. Does the benefit survive paid imaging?

The [benchmark](../examples/stem_feedback.py) uses a greedy image controller with lattice registration, a 48 × 48 raster at 20 μs/pixel, 32 commands, fixed normal incidence, and the same targets as Test 1. The controller sees a drawing without the starting assignment. It must detect the endpoint on a paid image and declare completion. Both arms record the signal. Only the feedback arm interrupts the pulse. Cases use 256 paired seeds (308700–308955). The 60 keV and 55 keV electron caps are 10 and 30 billion respectively. A command reserves its entire requested dwell plus the maximum delay. Earlier blanking releases unused budget for the next decision.

| Fixed → feedback | Completed | First pulse with multiple changes | Known damage | Mean charge, billion electrons |
|---|---:|---:|---:|---:|
| Single | 159 → 215 | 76 → 16 | 13 → 8 | 5.64 → 3.40 |
| Pair | 67 → 116 | 93 → 49 | 18 → 17 | 7.48 → 6.11 |
| Triple | 56 → 72 | 100 → 61 | 20 → 24 | 7.77 → 6.99 |
| 55 keV | 95 → 106 | 3 → 0 | 0 → 0 | 22.02 → 20.23 |
| Projected | 185 → 225 | 63 → 15 | 9 → 4 | 5.27 → 3.33 |
| Wide | 80 → 80 | 21 → 21 | 6 → 6 | 7.48 → 7.48 |
| Core and halo | 212 → 223 | 14 → 1 | 11 → 10 | 4.39 → 3.06 |
| 1 s lag | 162 → 210 | 85 → 27 | 15 → 8 | 6.10 → 3.73 |
| Background | 159 → 159 | 76 → 76 | 13 → 13 | 5.64 → 5.63 |
| Motion | 123 → 192 | 81 → 18 | 9 → 6 | 5.05 → 3.24 |
| Moving pair | 45 → 87 | 96 → 51 | 18 → 21 | 6.04 → 5.65 |
| Faster drift | 78 → 145 | 67 → 7 | 14 → 6 | 6.57 → 3.34 |

Motion combines 13° rotation, scale 1.15, initial offset (0.20, −0.15) Å, drift (0.025, −0.010) Å/s and 0.15 Å pointing noise per axis. Faster drift uses (−0.080, 0.030) Å/s alone. These directions are in instrument coordinates. Test 3 below deliberately varies direction **relative to the targeted bond**.

The dwell caps exclude the blanking lag. Counts of multiple changes include subsequent losses. The 10 s completion gains were +21.9, +19.1 and +6.3 percentage points for one, two and three Si respectively (paired 95% intervals 16.8–27.3, 13.3–25.0 and 1.6–11.3). With a one-second lag 31 of 270 triggers were followed by a change before beam-off. With a 50 ms lag this happened for 4 of 272. The wide Gaussian gave no triggers in 867 pulses. Adding a Poisson background of 300,000 counts/s gave four in 654 pulses. Neither change in detector response justifies altering the reaction law.

### Compare shorter alternatives

It is easy to overstate the benefit by comparing only against a long open-loop dwell. Repeat the controller on the same seeds and 60 keV budgets with earlier mandatory reimaging. These follow-up comparisons are exploratory. Counts are completions per 256 episodes.

| Pulse rule | Single | Pair | Triple | Mean pair commands | Mean pair charge (10⁹ electrons) |
|---|---:|---:|---:|---:|---:|
| Fixed 1 s | 150 | 89 | 48 | 25.94 | 2.88 |
| Fixed 3 s | 207 | 120 | 62 | 20.97 | 6.46 |
| Fixed 5 s | 198 | 91 | 49 | 14.29 | 6.92 |
| Fixed 10 s | 159 | 67 | 56 | 8.66 | 7.48 |
| Feedback 3 s | 223 | 143 | 72 | 21.18 | 5.91 |
| Feedback 10 s | 215 | 116 | 72 | 9.62 | 6.11 |

For the pair, 10 s feedback versus 3 s fixed gave −1.6 points (−8.6 to +5.9). At the same 3 s cap, feedback gained 9.0 points (+5.1 to +13.3). In that comparison 169 versus 177 episodes disturbed the spectator and 19 versus 21 had known damage. Both arms had one unknown damage outcome. These paired bootstrap intervals resample 256 seeds 5,000 times with seed 4109. They do not cover selection of an optimum over many schedules. Shortening dwell uses more images and commands. The choice can reverse if scanning is slower or more damaging.

### Change the chemistry

On a new set of 192 seeds (498752–498943), pair completions with 10 s feedback ranged from 15 to 138 when extreme allocations assigned a shared-carbon reaction toward +x or −x. Equal allocation gave 73. The corresponding fixed results were 4, 102 and 44. Routing the entire shared exchange window to return or unresolved products gave zero completions for both controllers. In the unresolved case feedback gave 10 known damaged and 162 unknown episodes. The resulting possible damage count spans 10–172 before sampling uncertainty. Under the conservative interaction grid 56 episodes had known damage. For a single Si, alternative DFT thresholds gave only 2 completions with either rule. These are conditional stress cases. The simulator assigns no measured frequencies to them.

## Test 3. Can drift masquerade as exchange?

Yes. The experimental timeout was intended to limit the impact of gradual drift. For a separate simulated negative control, use the single parked focus from Test 1 and translate the specimen **along the vector from the initial Si to the beam**. Keep all reaction channels active. Count triggers that occur before any modeled change. Use seeds 101470–101981 per condition.

| Energy, cap | Drift (Å/s) | Alarms | Before any change | Exact endpoints |
|---|---:|---:|---:|---:|
| 55 keV, 30 s | 0 | 71 | 0 | 71 |
| 55 keV, 30 s | +0.008 | 72 | 0 | 70 |
| 55 keV, 30 s | +0.025 | 169 | 107 | 62 |
| 55 keV, 30 s | +0.080 | 501 | 468 | 30 |
| 55 keV, 30 s | −0.025 | 65 | 0 | 66 |
| 55 keV, 30 s | −0.080 | 46 | 0 | 53 |
| 60 keV, 10 s | 0 | 270 | 0 | 260 |
| 60 keV, 10 s | +0.080 | 317 | 78 | 219 |

A converged detector calculation matters here. The first implementation froze detector contrast over the coarser reaction-clock slices. At +0.025 Å/s and 55 keV it produced 296 early alarms before a change. The revised implementation integrates linear drift with two Gauss points per structural overlap with each gate. It gave 107 out of 512 (20.9%). The clock and site-fluence calculation still freeze pose over at most 0.1 FWHM displacement. This retains the original kinetics, including the approximation's limitations.

**Independent numerical check.** Up to the first change, the detector and the event clock can be separated. Draw a tentative first trigger time $T_a$ for the translating, unchanged specimen. Weight each finite trigger by the probability $\exp(-\int_0^{T_a}\lambda(t)\,dt)$ of no earlier reaction. Count absent triggers as zero. This uses the total hazard including all live gaps. Across 12,288 count sequences (seed 412100), four-point quadrature for both signal and hazard gave early-alarm probabilities of 19.49% (Monte Carlo standard error 0.31 points) at +0.025 Å/s and 91.93% at +0.080 Å/s for 55 keV. At +0.080 Å/s and 60 keV the prediction was 15.12% versus 78/512 simulated. A midpoint per detector gate gave 19.54%, 91.95% and 15.16%. Freezing both at the original clock resolution gave 55.22%, 93.58% and 34.33%. The independent check tests integration and timing inside the same signal model. No experimental false-alarm probability has been measured here.

## What to measure next

The first discriminating measurement is the joint record of raw parked signal, actual read windows, blanking latency, registered pre/post images and specimen movement, including timeouts, ambiguous products and trigger-free controls. Compare approaches and retreats along the same carbon bond and check whether a rise is followed by identity-resolved target occupancy on **independent** images. A repeatable hardware detector response would constrain beam shape and the value of feedback separately from the absolute reaction rate. Use a short fixed-dwell control. Extend to a passive spectator before testing shared-carbon moves. No simulated threshold or timing setting here is an instrument recommendation.

## Reproduction

From the checkout in a Python 3.11 environment, the primary panel uses only the base dependencies.

```bash
python -m pip install .
out=$(mktemp -d)
python examples/stem_feedback.py --episodes 256 --seed 308700 --output "$out/panel.csv"
python -m pytest tests/test_stem_monitor.py
```

The last command requires pytest. Use `--case single --case shared` for a shorter panel. The [tests](../tests/test_stem_monitor.py) include independent readout quadrature, partial gates, movement in readout gaps, reversals during latency, missed changes before baseline, rejection on lost support, unchanged passive trajectories and bounds on one-, two- and three-Si generators.

On 19 December 2026, the corrected implementation passed 571 tests with 78 warnings in 208.05 s on Python 3.11.5, including 20 monitor tests. A fresh base-only wheel with NumPy 2.4.6, SciPy 1.17.1 and Gymnasium 1.4.0 reproduced the original 4,864-row CSV and 1,536 single, pair and triple feedback-comparison rows byte for byte. The wheel is a local working snapshot with the existing 0.7.1 version label. Its SHA-256 is `c33d4c868c5102fd7dc61f9752d1d5b6db8ab8a6f1c5b496d33c45397a76c529`.

The 6,144-episode feedback panel took 198.78 s across timed case loops, including image acquisition, scoring, the controller and CSV writes. The 55,296 single-pulse timing trials across the three Si counts, took 33.72 s including forward checks. The 6,144 direction-specific drift trials took 59.75 s. These are local single-threaded CPU timings on shared nodes. They do not measure microscope time. Static-body comparisons remained unchanged after correcting the moving readout.

The accompanying local evidence archive contains the scripts for the supplementary timing, dose reassignment, reimaging, competing-channel and drift studies, the earlier failed drift result, the simulated episode data, test logs, source and wheel. Experimental raw data and the original publication graphics are excluded.
