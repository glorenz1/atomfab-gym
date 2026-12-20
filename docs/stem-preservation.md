# Moving one silicon atom while preserving its neighbors

A final image can hide a failed manipulation. In a simulated adjacent-pair task, an image-only controller declared the correct structure in **113 of 192 trials**. Only **65** kept the second Si in place throughout. For the triple, 67 correct endpoints included only 36 clean completions.

The [STEM environment](stem.md) now supports a path constraint. Here **clean** requires a valid, intact, correct declaration with no departure of a specified Si site at any time, including during imaging. This definition covers the modeled events only. Real images may never resolve an intermediate departure and return.

![Two beam routes to the same target. The simulated detour reduces departures of the second silicon, increases clean completion and also increases carbon loss.](stem-preservation.png)

## Run a task

```python
from dataclasses import replace
from atomfab_gym import PulseMonitor, STEMEnv, STEMScenario, StructureDesign
from atomfab_gym.agents.stem import image_controller

drawing = StructureDesign("pair", 6, 4, (38, 56), initial=(40, 56))
case = STEMScenario(interaction="nominal", surround=True, blank_delay_s=.05)
with STEMEnv(drawing, manual=True, preserve_si=(56,), scenarios=(case,),
             max_steps=48, electron_budget=1.6e10, max_dwell_s=3.,
             scan_order="raster", monitor=PulseMonitor()) as env:
    print(env.preservation_limits()[0]["by_start"][40])
    policy = image_controller(replace(drawing, initial=None), register="lattice")
    obs, _ = env.reset(seed=7719630)
    while True:
        obs, reward, done, truncated, receipt = env.step(policy(obs))
        if done or truncated:
            break
    audit = env.audit()
    print(audit["endpoint_success"], audit["spectator_departed"], audit["success"])
```

- A preserved location must belong to the target and the initial Si sites. Leave at least one mobile Si. With `manual=False` the reverse graph generator keeps these locations occupied and displaces the mobile Si. This affects preparation only. During exposure the simulator recomputes every reaction channel as usual.
- The optional observation bitmap `preserve_si` gives the task requirement. A breach provides no alarm, immediate reward or termination. The [post-episode audit](../atomfab_gym/environments/stem.py) distinguishes a declaration that would pass the original test from continuous preservation. A departure can coincide with later damage. For censored trials the record only covers observed simulation support. The existing `protected` sites must remain carbon.
- With one mobile Si, `env.preservation_limits()` gives an offline table for **every** scenario and starting address without reading the sampled case or start. `success_upper` includes a relaxed charge constraint. `next_site` reports the best route in an idealized unlimited-dose problem. The two ratio fields are lower bounds on event probabilities per unit of success probability, not forecasts or conditional probabilities given success.
- To test a different targeting rule with the same registration, pass `aim_fn(estimated_sites, mapped_xy_A, obs)` to [image_controller](../atomfab_gym/agents/stem.py). Return nominal xy in Å or `None` to withdraw. The callback sees estimated addresses and the public observation. It does not receive simulator coordinates, sampled parameters or event records. A custom policy can also bypass this reference entirely.

## Which decisions can the beam influence?

Under the [current mark law](../atomfab_gym/simulation/stem.py), the rates of **all** outcomes assigned to one carbon equal a common local flux times their separate cross sections. Changing aim or dwell can redistribute exposure **between carbons**. At a particular carbon and configuration the relative odds of its competing marks stay fixed. The model cannot establish that a real beam has the same limitation.

Consider a target carbon shared by the mobile Si and one spectator. Under equal owner allocation the two Si have identical instantaneous hazard of exchanging with that C. If the spectator must stay in place, its departure probability is at least as large as the probability of clean completion. With two spectators both bonded to that target, it is at least twice as large. This holds for any adapted policy, including perfect feedback and arbitrarily accurate images. Focusing more precisely cannot distinguish the owners in this model.

### Calculating the limits

Fix a scenario and the required Si positions. Each possible position of the remaining Si is a graph vertex. For a legal move from i to j, let a be its exchange area and q the area of competing outcomes at j. Both are in Å². A missing or zero-area edge is unavailable. Define edge cost log(1 + q/a). Run a shortest-path search to the goal, giving remaining costs D(i).

For all competing outcomes together, the upper bound on clean success from s is exp(−D(s)). It can be attained in a relaxation that activates one carbon exclusively and halts at each change. Borrowing this power allows unlimited waiting and eliminates exposure to neighboring carbons. Real commands have neither advantage.

For a particular competing outcome, use only its area for q. Let S denote the probability of clean success. Then the probability of that competitor is at least S × [exp(D(s)) − 1]. We compute this separately for spectator departure and knock-on. These minima can require different paths.

**Why these bounds survive adaptive control.** Before the first failure or target arrival, assign vertex i the value h(i) = max(0, exp(D(s) − D(i)) − 1). The shortest-path inequality implies a h(j) ≤ (a + q) h(i) + q. Set the value to zero on other exits. Multiplying by each carbon's nonnegative flux and summing shows that expected value can grow no faster than the selected competitor's accumulated incidence. Initial value is zero. At first clean arrival it is exp(D(s)) − 1. A successful declaration requires such an arrival. For all competing outcomes, their total probability before arrival is at most 1 − S. The argument includes scans, reversals, steering and feedback. It assumes the specified memoryless mark law. When no path exists, the success bound is zero and the two ratios are undefined.

### Finite charge

A long detour can make the unlimited-dose calculation misleading. For each possible number of scans, reserve one final declaration. Each pulse requires a preceding image and a subsequent image before another pulse or a valid declaration. Bound incident electrons by the command limits, maximum live time including blanking delay and the episode budget. Convert each component to a peak fluence bound using the actual profile maximum. For raster scans use a Gaussian peak, for uniform interleaving the reciprocal field area. Maximize over scan counts. This bounds the integral of maximum instantaneous flux along **successful histories**, in electrons/Å². It is usually much larger than the accumulated fluence at any one atom.

Uniformize the relaxed jump process with clock area K equal to the largest row sum of all a + q over movable neighboring carbons, using all rivals. Given peak fluence F, even an adaptive controller can be given a Poisson number of opportunities with mean KF. Unused opportunities are padded with no change. The relaxation reveals that count in advance, lets each destination independently use any intensity up to the peak and removes hazards unrelated to a candidate move. For k remaining opportunities, start at V₀ equal to one on the goal and zero elsewhere, and update

```text
Vₖ(i) = Vₖ₋₁(i) + Σⱼ max(0, aᵢⱼ Vₖ₋₁(j) − (aᵢⱼ + qᵢⱼ) Vₖ₋₁(i)) / K.
```

Average over the Poisson count and upper-bound any uncomputed tail by the unlimited result. The [tests](../tests/test_stem_preservation.py) check a two-stage Erlang solution, a separate scan generator, dose constraints, forced temporary departures and unreachable branches. These are numerical checks within the model.

| Task | Unlimited, 60 keV | 12 commands | 24 commands | 48 commands | 48 commands at 55 keV |
|---|---:|---:|---:|---:|---:|
| Shared landing | 48.9% | 37.6% | 46.9% | 48.8% | 17.8% |
| Three owners | 32.6% | 25.1% | 31.2% | 32.5% | 11.8% |
| Detour possible | 91.1% | 20.9% | 47.8% | 82.6% | 3.6% |
| Two competing routes | 72.2% | 20.6% | 39.5% | 47.3% | 3.6% |

Conditions match the nominal benchmark below apart from energy and command cap. The lower energy reduces the modeled damage-to-exchange ratio for an isolated owner from 0.02352 to 0.00668. It also slows the exchange clock. The bounds are optimistic even for a controller that knows the full state. An observed sample fraction may exceed a probability ceiling through sampling noise.

## Paired control benchmark

Run from the repository root with base dependencies. No training or optional physics libraries are needed.

```bash
for case in shared triple detour halo conservative two_routes rotated random; do
    python examples/stem_preservation.py --case "$case" --output "/tmp/preserve-$case.csv"
done
```

Each task uses 192 seeds from 7719630 through 7719821 per controller. The 7,680 episodes use a 6 × 4 open field, 60 keV, 35 pA, normal incidence, 48 commands, 16 billion electrons and 3 s requested pulses. Exposure includes 50 ms blanking delay, a [parked detector](stem-feedback.md) and paid 48 × 48 raster scans at 20 µs per pixel. Knock-on stops the task here. This isolates prevention from [recognition after loss](stem-loss.md). Pairing matches the initial configuration, scenario and random streams by command index. Different command choices can change later stochastic outcomes.

[Five simple controls](../examples/stem_preservation.py) share lattice registration. Greedy minimizes matching distance and may try to restore a spectator. The other four withdraw if the estimated sites lack a required Si. Short uses the fewest hops excluding spectator locations. Selective follows the unlimited-dose route above. Spill uses a finite lookahead over neighboring foci with [competing first events](../atomfab_gym/simulation/first_events.py). Offset adds positions halfway to and half a bond beyond each carbon. Both lookahead rules assume immediate interruption and reobservation after the first event during planning, then execute the command through the full environment. They use the remaining command count and check affordability before each pulse. They do not optimize cumulative dose. All model-based choices use the same nominal prior, including on changed geometries.

| Task | Greedy | Short | Selective | Spill | Offset |
|---|---:|---:|---:|---:|---:|
| 40 → 39, preserve 56 | 65 | 63 | 63 | 63 | 60 |
| 40 → 39, preserve 38 and 56 | 36 | 34 | 34 | 34 | 34 |
| 40 → 38, preserve 56 | 55 | 41 | 60 | 59 | 55 |
| Same with halo and motion | 66 | 63 | 70 | 72 | 43 |
| Same with conservative interactions and motion | 50 | 48 | 47 | 50 | 42 |
| 40 → 38, preserve 21 and 56 | 42 | 31 | 3 | 31 | 34 |
| 25 → 41, preserve 27, mixed profiles | 69 | 70 | 57 | 66 | 59 |
| Random two-hop starts → 38, preserve 56 | 85 | 84 | 78 | 79 | 64 |

Entries are clean completions. Motion cases use [projected Si neighborhoods](stem-calibration.md), scale 1.15, rotation 14°, pointing standard deviation 0.15 Å, translation (0.2, −0.1) Å and drift (0.008, −0.004) Å/s. The halo preserves the effective Gaussian's peak and current. The mixed case samples the moving Gaussian or halo once per episode. The random case adds the conservative moving Gaussian and covered five starts. These are sensitivity panels with no empirical population weights.

- **Choosing a route trades one harm for another.** In the nominal detour case, Selective increased clean completion over Short by 9.9 percentage points (95% interval +1.1 to +18.6). Departures fell by 23.4 points (−33.0 to −13.9) and carbon loss rose by 7.8 (+2.6 to +13.0). Mean charge rose from 3.33 to 7.97 billion electrons. These pointwise intervals use the paired standard error of per-seed binary differences and a 1.96 multiplier. They exclude model uncertainty and selection across tasks.
- **Withdrawing early can reduce damage.** On the shared landing, Short had 4 losses versus 22 for Greedy, charging 2.42 versus 7.83 billion electrons on average. It still disturbed the spectator 119 times versus 124. A controller can reduce subsequent damage while having little effect on the initial mistake.
- **Optimistic paths need a clock.** With spectators at 21 and 56, Selective proposed a 14-hop route around both, lost carbon 20 times and achieved 3 clean completions. Short had 6 losses and 31 completions. Spill recovered 31 completions with 5 losses. A finite-dose ceiling can expose overly optimistic assumptions but cannot rank practical controllers on its own.
- **Generalization remains weak.** At the rotated placement, Selective reduced departures from 119 to 87 but increased known damage from 3 to 19, with one additional unknown. It completed fewer tasks. The apparent advantage on the original pair did not transfer consistently.

### Dependence on the unmeasured branch law

A further 6,400 runs crossed five response changes, two tasks and the same five controllers. Each cell uses 128 paired seeds starting at 508368. The controller prior was unchanged. For the detour task the comparison below gives clean completions and known carbon loss.

| Response change | Short, clean / loss | Selective, clean / loss |
|---|---:|---:|
| Allocate a shared exchange toward +x | 0 / 6 | 24 / 11 |
| Allocate toward −x | 46 / 6 | 37 / 13 |
| Return at a shared exchange | 1 / 11 | 27 / 13 |
| Unresolved shared reaction | 0 / 5 | 24 / 11 |
| Projected geometry, equal allocation | 33 / 9 | 34 / 11 |

Under unresolved chemistry, 81 Short and 24 Selective episodes had unknown damage, so possible totals were 5–86 and 11–35. On the *shared landing* task, the +x, return and unresolved rules make clean arrival impossible for the specified spectator. Under −x the Short controller achieved 72/128. A change to a single unmeasured branching assumption can change whether fabrication is possible at all. These are counterfactual limits with no assigned likelihood.

## Do the offset assumptions match single-Si images?

The offset controller can request a focus 0.5, 1 or 1.5 bond lengths from the Si along a predicted bond. We used these positions to interrogate [Roccapriore's MAADF recordings](https://doi.org/10.5281/zenodo.10626248) (ORNL, CC BY 4.0). This is an exploratory reanalysis of the same 852 frames, 54 recordings and 798 consecutive pairs as the [calibration study](stem-calibration.md). A reversal of the threefold bond signature is a proxy for **odd hop parity** on intact graphene. It cannot confirm the intended swap, preserve a spectator or identify the reaction mechanism.

Use the earlier frame to identify a threefold Si and orient the nearest ideal bond. Read the subsequent five-second command from the later metadata and transform to physical Å using the starting image's estimated scale. Keep commands within 0.35 Å of one of the three positions. The windows are disjoint. The lattice screen requires agreement between the local triplet and the background graphene sublattice. The joint screen uses archived coordinates and the local triplet. The image-only screen uses the triplet alone.

| Screen | Half bond, flips / resolved | On carbon | Beyond carbon |
|---|---:|---:|---:|
| Joint | 2/26 | 21/49 | 5/12 |
| Lattice | 3/44 | 25/60 | 6/18 |
| Image alone | 3/46 | 25/60 | 10/28 |

For the lattice screen, **4, 9 and 8** more endpoints were unresolved, respectively. Assigning either parity to each unresolved frame gives the ranges below among all eligible starts. These are descriptive ranges assuming correct classified labels. They exclude sampling uncertainty. The resolved pairs came from 5, 12 and 9 recordings respectively, with repeated observations in each. All 48 inner commands carry the archived short-of-neighbor policy label. Comparing bins also compares acquisition runs and policies.

The [isolated forward equation](../atomfab_gym/simulation/stem.py) evaluates each command at 60 keV, nominal 90 pA for 5 s, with static alignment and no imaging dose. Average over the three equivalent graphene rotations. Count intact odd endpoints unconditionally, retaining exits and knock-on as other outcomes. This is a model prediction at the estimated focus. The experiment has no equivalent guarantee of intactness.

| Lattice screen, eligible starts | Observed range | Effective Gaussian | Projected geometry with halo |
|---|---:|---:|---:|
| Midpoint, 48 | 6.25–14.58% | 48.17% | 25.73% |
| On carbon, 69 | 36.23–49.28% | 43.90% | 60.10% |
| Beyond, 26 | 23.08–53.85% | 39.00% | 43.88% |

**Can a common dose correction explain this pattern?** Scale the exposure of every archived command by the same factor u between zero and two. For the effective Gaussian, no factor in this range put all three model means within the descriptive ranges. For projected geometry and the core plus halo, the calculation established overlap for u from 0.421875 to 0.431641. Thin intervals around that band remained numerically undecided. This is a compatibility check on these point summaries. It neither estimates actual current nor statistically rejects a beam shape.

To check the continuum of factors, the rate per unit u is at most 3.274725 for any occupied site, from three neighbors each at peak intensity and the sum of the two cross sections. Coupling at the shorter duration bounds the change in each predicted probability over an additional h by 1 − exp(−3.274725 h). Starting with [0, 2], evaluate interval midpoints and use the corresponding half-width bound. Discard intervals with any separated bin. Accept intervals where all bounds fit. Otherwise bisect down to width 1/512. The calculation used the unrounded rate and 10⁻¹⁰ numerical slack, with 16 final intervals for the Gaussian and 86 for projected geometry with halo. Rotation changed the five-point dose sweep by at most 4.8 × 10⁻⁹. The uncertainty in the experimental interpretation dominates these numerical details.

### Does that alternative predict new recordings?

A retrospective factor of 0.425 sits inside the overlap. It would require a large change to the effective exposure. It cannot tell us whether the current, local illumination, reaction rates, registration or outcome selection is wrong. In particular, **this factor is not an instrument setting or a new default**.

As a separate diagnostic we selected one exposure factor per model and training fold, minimizing mean negative log probability over nine factors from 1/8 to 2 at half-octave spacing. The 0.425 value was excluded. Hold out an entire recording at a time. Predict only the resolved parity proxies, conditional on intact survival in the model. The constant baseline uses training prevalence. A second baseline uses measured distance to the nearest ideal neighbor in three bins (below 0.5, below 1, or at least 1 Å), adding two observations' worth of training prevalence to each bin. This uses all resolved examples across the original splits. Hypotheses and screens were chosen after exploring these recordings.

| Screen, resolved pairs / recordings | Constant | Distance | Gaussian | Projected | Halo | Projected + halo |
|---|---:|---:|---:|---:|---:|---:|
| Joint, 137 / 28 | 0.6429 | 0.6323 | 0.6638 | 0.6480 | 0.6458 | 0.6105 |
| Lattice, 232 / 29 | 0.6107 | 0.5957 | 0.6207 | 0.6125 | 0.5741 | 0.5547 |
| Image only, 268 / 35 | 0.6077 | 0.5885 | 0.6195 | 0.6112 | 0.5924 | 0.5676 |

Lower is better. Scores are nats per resolved pair. The estimated gain over the constant on the lattice screen was 0.0560 (descriptive 95% interval 0.0170–0.0928). The joint interval included zero (−0.0093 to 0.0725). These intervals resample recorded groups 10,000 times with seed 198532, holding the cross-fitted predictions fixed. They omit refitting uncertainty. Screens overlap substantially.

**Countercheck.** Using only the original training partition to select scale, projected geometry plus halo scored 0.6269 on the historical lattice test split, worse than the constant at 0.6188 and distance at 0.5936. This split has just 23 pairs in five recordings. On the historical joint test split with 20 pairs it scored 0.6296 versus 0.6475 and 0.6547. These are reused splits. There is no independent experimental validation of this model or any shared-carbon parameter.

A useful next test would interleave midpoint, on-carbon and beyond-carbon commands within the same recording, include scan-only controls and independently measure the current, probe tails and drift. Record unresolved products and departure timing as well as endpoints. Only after resolving that single-Si contrast can a shared-carbon experiment isolate the relative owner hazards from optical errors.

## Local verification

The source checkout passed 603 tests with 82 warnings in 211.98 s on Python 3.11.5. An isolated base installation of the local wheel reproduced 4,864 original STEM rows, 1,536 feedback rows, 192 loss rows and 160 preservation rows byte for byte, as well as the bound tables excluding timings. The local version remains 0.7.1. Use the exact snapshot for these experimental features.

Summed over CPU jobs, the 7,680 main episodes took 739.3 s and 6,400 branch checks took 343.9 s, including image generation, controller inference, audit and CSV logging. Preparation of the corresponding controllers took 3.33 s and 4.34 s. Timings include different episode lengths. They are computational costs, separate from beam-on time. No new electronic calculations were run.
