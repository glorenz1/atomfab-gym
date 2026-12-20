# Can an image-only controller recognize carbon loss?

In 192 simulated two-Si trials with raster acquisition, the original controller requested another pulse after **47 of 49** carbon losses. An experimental image review rule requested **0 of 57** after an assumed stationary vacancy. It also completed fewer tasks, **54 versus 71**, and the total number of losses increased. This distinction matters for transfer. Recognizing damage after the fact does not establish that a controller can prevent it.

These are results under explicit [STEM sensitivity assumptions](stem.md), with no microscope connection or fitted product probabilities. An immediate stop at a simulated knock-on gives a controller a fault detector it will lack at the instrument. The experiment removes that cue while bounding the scope of the chemistry.

## Try the test

Use the base installation and a drawing with no more than three Si. A scenario with multiple Si requires an explicit interaction assumption.

```python
from dataclasses import replace
from atomfab_gym import PulseMonitor, STEMEnv, STEMScenario, StructureDesign
from atomfab_gym.agents.stem import image_controller

design = StructureDesign("shared carbon", 6, 4, (39, 56), initial=(40, 56))
case = STEMScenario(interaction="nominal", surround=True, blank_delay_s=.05,
                    loss_image="contracted")
policy = image_controller(replace(design, initial=None), register="lattice", review="bond")

with STEMEnv(design, manual=True, scenarios=(case,), max_dwell_s=3.,
             monitor=PulseMonitor(), scan_order="raster") as env:
    obs, _ = env.reset(seed=637410)
    while True:
        obs, reward, done, truncated, receipt = env.step(policy(obs))
        if done or truncated:
            break
    result = env.audit()
    print(result["reason"], result["damage"], result.get("missing_carbon"))
```

**What changes at the first loss.** The [response](../atomfab_gym/simulation/stem.py) uses the existing stochastic channels until a knock-on. The default `loss_image=None` still terminates there. Two alternatives bracket different image assumptions without assigning likelihoods.

- `"vacancy"` removes the carbon signal at its event time and keeps other columns where they were.
- `"contracted"` also moves each of the *n* neighboring Si columns a fraction 1/(*n*+1) toward the missing C from its ideal site. This centroid shares one vacant site equally. An enabled intact Si projection is replaced at these owners to avoid applying two displacements. Other columns retain their pre-loss positions.

Both freeze the product relative to the specimen. Motion, beam blanking, [parked detector readout](stem-feedback.md), scan order, shot noise and exposure accounting continue. A mid-raster loss changes only the remaining pixels. Site fluence after loss excludes the missing atom. There is no model of later chemistry, including reactions caused by additional scans. Simulated pulses can still deliver dose in the remainder of the command that caused the loss.

The [Gym interface](../atomfab_gym/environments/stem.py) supplies no loss flag, privileged mask, reward or free image. The controller can pay for new images, withdraw or declare. After a loss, declaring always fails. A subsequent admissible pulse request ends the test with `reason="pulse after loss"` and zero additional delivery. This records a decision at the model boundary. **No such interlock is assumed on a real instrument.** Only the offline audit gives the missing site, the last intact Si addresses and a null final assignment. Other unsupported marks, including assumed reconstruction and unspecified damage, still stop immediately. A broken bond does not imply ejection.

## What supports these projections?

The study reused [archived quantum trajectories and product checks](history/quantum_validation.md). No force fields, event rates, verification windows or energies were changed. No new quantum runs were needed. A relaxed 47-atom PBE model prepared with a C vacancy and a bridging Si placed the Si at 0.498 of the bond with four neighbors at 1.871–1.900 Å. That minimum says nothing about how often the system reaches it.

The table reports mean lateral error in Å over neighboring Si, after minimum-image registration and median translation removal. Dynamic endpoints use the last 16 fs. A half shift moves every owner halfway regardless of how many share the C.

| Selected archived endpoint | Stationary | Half shift | Shared shift |
|---|---:|---:|---:|
| PBE relaxed isolated bridge | 0.707 | 0.003 | 0.003 |
| PBE shared pair, 14.522 / 15.424 eV | 0.510 / 0.487 | 0.237 / 0.243 | 0.126 / 0.094 |
| PBE triple, same impulses | 0.325 / 0.334 | 0.397 / 0.389 | 0.072 / 0.064 |
| Separate 15 eV paired preparation, PBE | 0.370 | 0.449 | 0.328 |
| Same earlier preparation, GFN1-xTB / DFTB | 0.364 / 0.343 | 0.367 / 0.428 | 0.306 / 0.259 |

The four 80 keV PBE examples are wider-cell repeats selected after open-grid failures. They show outward ejection at both verification holds. They motivated the centroid approximation and cannot validate its transfer. The separate prescribed-impulse preparation used a different lattice spacing, rescaled here by 1.42/1.460601 for geometry only. It produced asymmetric motion. In PBE one Si moved roughly 41% along its bond and the other just 1%. A symmetric projection can miss an individual column by 0.47 Å. None of these examples establish product lifetimes through a millisecond scan.

## What can be inferred from the detector?

The [optional controller](../atomfab_gym/agents/stem.py) registers the graphene and locates bright columns without access to site identities. It has a known Si count and a drawing. Its review rules are exploratory. They request another paid image on a warning and abort on repeated evidence. Missing registration prompts a rescan subject to budget.

1. **Geometry** projects the observed bright-column offsets onto the collective displacement expected for each candidate missing neighbor. The score is the dot product divided by the squared norm of that displacement. Half the proposed displacement raises a warning.
2. **Contrast** adds a warning if a neighboring carbon has less than one quarter of the fitted graphene amplitude. A linear fit uses the existing camera projection, one background, a common carbon signal, free bright-column amplitudes and signed deviations for their neighbors. Pixels within one bond of the field boundary are excluded. This assumes a known imaging width. The quarter threshold was chosen using exploratory synthetic images after a half-amplitude rule produced frequent false alarms.
3. **Bond** uses the same signals and matches an unordered pair of adjacent endpoints across scans. A bright column at a midpoint can switch its nearest site under small localization errors. Requiring the same missing site can then discard repeated evidence.

### Image tests outside the frozen product model

The same-bond comparison used 64 paired noisy renderings per geometry (seed 13249681). Each pair has one pose and independent Poisson counts. A 4 × 3 archived patch was embedded in a 6 × 4 graphene drawing. We varied rotation by ±20°, field scale from 1 to 1.17 and each translation component by ±0.35 Å. The assumed imaging FWHM was 1.1 Å, with 48 × 48 pixels at 20 µs each, 60 keV and 35 pA. Rendering a geometry produced by an 80 keV event at these imaging settings makes no claim about its formation at 60 keV.

| Geometry, true imaging FWHM 1.1 Å | Both frames scored / 64 | Repeated site warning | Repeated bond warning |
|---|---:|---:|---:|
| Relaxed isolated bridge | 63 | 35 | 63 |
| Shared PBE ejections | 64 / 64 | 46 / 58 | 64 / 64 |
| Triple PBE ejections | 64 / 64 | 64 / 62 | 64 / 62 |
| Earlier PBE / xTB / DFTB pair | 64 / 64 / 64 | 44 / 32 / 51 | 49 / 61 / 51 |
| Verified isolated PBE exchange, final 16 fs | 64 | 33 | 33 |
| Same exchange after relaxation | 64 | 0 | 0 |
| Opposite-pair bond damage, no ejection | 63 | 47 | 63 |

Here a warning can involve **any** candidate. It does not localize a missing C or identify the reaction. All 64 pairs are in each denominator, including failed registrations. At a true 1.3 Å FWHM, only 52 pairs scored for the isolated bridge. Bond matching flagged those 52, site matching 28. These repetitions measure sensitivity to imaging on a few selected geometries. They are not independent chemical events. The large change after relaxing the verified exchange illustrates the danger of treating a hot endpoint as a static microscope image.

**Separate experimental check.** A proposed site-versus-bridge test used first-shell graphene Fourier phases in an annulus 3–10 nominal Å from the bright peak. We applied it to [Kevin Roccapriore's MAADF recordings](https://doi.org/10.5281/zenodo.10626248) (ORNL, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), with the [existing recording splits and coordinate-derived shell references](stem-calibration.md). Across 852 frames in 54 recordings, the test partition contains 176 frames in 10 recordings. Among 107 four-neighbor references it returned 104 bridges and three sites. Among 40 three-neighbor references it returned 22 sites, five bridges and 13 abstentions. The existing local shell test recovered 103 and 39 respectively with no swaps, but called 18 of the 29 ambiguous references threefold. The phase test already called a bridge in Exp023 frames 14 and 15 while both local and reference shells were threefold. We left it out of the controller. These correlated frames provide no independent elemental-loss labels or validation of the simulated detector thresholds.

## Closed-loop experiment

From the repository root, run [the paired benchmark](../examples/stem_loss.py). Scenarios use normal incidence, the original effective manipulation profile, 60 keV, 35 pA, 3 s requested pulses with feedback, 50 ms extra blanking delay, 32 commands and a cap of 10¹⁰ electrons. Starting Si40 should reach 39. The pair keeps 56 occupied and the triple keeps 38 and 56 occupied. The stress case uses the conservative pair grid, projected Si offsets, 14° rotation, scale 1.15, translation (0.2, −0.1) Å and per-axis pointing noise of 0.15 Å. The final two runs use a fresh seed block with raster acquisition. Imaging FWHM changes both the camera signal and the scan irradiation profile. The manipulation profile is held fixed.

```bash
for case in single pair triple stress; do
    python examples/stem_loss.py --case "$case" --output "/tmp/$case.csv"
done
for width in 1.1 1.3; do
    python examples/stem_loss.py --case stress --raster --image-fwhm-A "$width" \
        --seed 12437001 --output "/tmp/r$width.csv"
done
```

Each entry compares **ordinary controller → bond review**, 192 trials each. An error means a follow-up pulse request or a false declaration after loss. Counts refer to entire episodes. A later abort or timeout is neither a successful fabrication nor a decision error by this definition.

| Task | Successful | Knock-on | Errors, stationary vacancy | Errors, contracted |
|---|---:|---:|---:|---:|
| Single | 164 → 164 | 7 → 7 | 7 → 0 | 7 → 0 |
| Pair | 95 → 96 | 16 → 16 | 16 → 4 | 16 → 0 |
| Triple | 52 → 57 | 21 → 18 | 21 → 3 | 21 → 0 |
| Stress, interleaved | 68 → 55 | 49 → 51 | 46 → 0 | 46 → 1 |
| Stress, raster 1.1 Å | 71 → 54 | 49 → 57 | 47 → 0 | 47 → 2 |
| Stress, raster 1.3 Å | 64 → 47 | 46 → 45 | 46 → 6 | 46 → 4 |

Success and knock-on counts coincide across the two post-loss hypotheses because the model can only diverge after damage. Seeds 637410–637601 are shared across the first four tasks, 12437001–12437192 across the last two. The 9,216 rollouts include four review settings and two product assumptions. They are paired, with repeated randomness across cases. Extra scans change the later command stream. The loss subsets can differ between policies, so a conditional hit rate alone would be misleading.

- On the matched raster stress case, 30 paired successes were lost and 13 gained. The success difference was −8.85 percentage points (approximate paired 95% interval −15.45 to −2.26). With a stationary vacancy the difference in decision errors was −24.48 points (−30.58 to −18.38). Zero errors in 192 episodes still permits a marginal Wilson upper limit of 1.96% at 95% confidence.
- With the broader imaging spot, the six stationary-vacancy errors were pulse requests. The four contracted errors included three pulse requests and one false declaration. For the latter, the mean delivered dose fell from 6.14 to 5.17 billion electrons per episode as success fell. Early exits can make a controller appear dose-efficient.
- Geometry alone left 46 and 54 stationary-vacancy errors in the two raster cases. Adding contrast with site matching reduced these to zero and six. Changing to bond matching helped mainly on the archived midpoint examples. In the contracted raster tests it reduced three to two errors and six to four. It did not restore completion.

The paired intervals use the empirical standard error of per-seed differences and a 1.96 multiplier. They describe simulation noise under individual scenarios. They exclude model uncertainty, selection effects and multiple comparisons. No probabilities are assigned across scenarios.

**Computational cost.** Across 2,304 rollouts per rule, mean CPU job wall time per episode was 50 ms without review, 54 ms for geometry, 86 ms for site-based contrast and 83 ms for bond matching. These measurements include Python control, simulation, rendering and row logging. Separate jobs ran concurrently with one numerical thread each. Differences include varying episode lengths and machine load. These timings do not represent beam dwell or instrument latency.

**Practical consequence.** Benchmark the tradeoff between completion, total damage, post-loss decisions, abstention and dose separately. Before using such warnings for control, collect registered pre/post frames, detector timing, a measured imaging profile and independent product adjudication including ambiguous products. Compare with a human reviewer offline. The experiment supports testing that decision boundary in simulation. It does not demonstrate a reliable safety system or multi-Si transfer.
