# Which part of an exchange can we predict cheaply?

**Offline study `phonon-aoZndyBy`.** On a sheet with three Si atoms, two
carbon recoils reached both destination neighbors at exactly 93 fs.
One trajectory spent 276 samples in the complete swapped graph, the other
only eight. Both are unresolved by the event verifier. A first crossing,
a choice of neighbors and a lasting reconstruction are distinct prediction
targets even when a single collision initiates the motion.

This study changes no beam law, force, event label or Gymnasium transition.
The [preceding contact study](recoil-contacts.md) explains the definitions
of arrival and the finite-time limits of a graph test.
The [follow-up on return and persistence](recoil-opening.md) tests
speed and direction separately, including changes in the surrounding
structure and independent electronic forces.

## Holding the reaction center fixed

Use a three-coordinate carbon i adjacent to Si j. Call the other two
neighbors of i the pair A and the other two neighbors of j the pair B.
Keep the positions and velocities of these six atoms exactly equal within
a pair of launches. Also keep the scattering angles and velocity impulse
identical. Only the surrounding vibrations change. This tests the limits
of a local predictor directly.

Write the harmonic preparation as x = x₀ + Xξ and v = Vη, with independent
standard normal coordinates ξ and η. For a scalar observation at time t,
pull its gradient back along one nominal path to initial position and
velocity derivatives g and h. Project Xᵀg and Vᵀh onto the null spaces of
the six-atom rows of X and V respectively. This removes every displacement
that changes those six atoms.

```python
from atomfab_gym.simulation.recoil_spectrum import phase_response

# X, V have shape (atoms, 3, modes). g and h have shape (atoms, 3).
a, b = phase_response(g, h, X, V, fixed_atoms=core)
variance = a @ a + b @ b
```

This is the conditional variance of the **linearized** observation in the
Gaussian preparation, before cuts on the realization. Reflection about
the hyperplane normal to the concatenated response preserves Gaussian
density. It need not conserve the energy of an individual realization.

The measured offset u is the position of i relative to the midpoint of B,
projected on the instantaneous unit vector from the first member of B to
the second. Use a fixed order of atom indices. For comparison, measure
advance along the original in-plane i-to-j direction. The estimated
fractions of linearized variance remaining at 45 fs are quite different.

| Geometry | Lateral offset | Advance |
|---|---:|---:|
| Isolated Si | 18.5% | 1.9% |
| Second Si across the ring | 22.7% | 3.4% |
| Outer carbon on a sheet with a shared neighbor | 8.5% | 2.2% |

Use the existing compact force derivatives along a cold axial maximum
transfer at 80 keV for each 4 × 3 sheet. The reference positions use the
[processed force split](recoil-response.md#sparse-force-processing)
with 2.5 fs outer and 0.5 fs inner steps. Differentiate on a 1 fs grid
using `displacement_gradient`, adding back the terminal position gradient
because that routine differentiates displacements. Repeating the derivative
at 0.5 fs on the same nominal path changed predicted pair differences by
less than 0.0005 Å. This checks derivative sampling only.

## Where the simple response works

For actual trials, sample normal-incidence +z, 60 keV irradiation in the
upper angular stratum sin²(θ_CM/2) ≥ 0.97. Use 300 K harmonic preparations
including zero-point motion, selected carbon velocity above 0.012 Å/fs
along +z and rejection proportional to the angular cross section. Require
both members to be valid. These are **conditional** trials.

For the first 12 pairs, four per geometry, reflect a single direction using
the frozen 45 fs response. Select absolute projections of at least one
standard deviation. This deliberately tests the predicted sensitive
direction. Rerun the first pair per geometry from the very same kicked
states with independent PBE forces through 45 fs.

| Offset difference at 45 fs | Correct signs | Mean absolute error (Å) | Predicting no effect (Å) |
|---|---:|---:|---:|
| GFN1, processed reference | 12/12 | 0.100 | 0.364 |
| GFN1, compact reference only | 12/12 | 0.096 | 0.364 |
| GFN1, static geometry and force derivative | 4/12 | 0.358 | 0.364 |
| PBE, processed reference | 3/3 | 0.113 | 0.355 |

Any predictor using only the fixed inputs must give the same prediction
to the two members. On the selected GFN1 pairs its root mean squared error
for absolute offset is at least 0.193 Å, the root mean square of half
the observed differences. This bound is specific to this sample.

For the processed reference the error on differences rose to 0.250 Å
at 60 fs and 0.496 Å at 80 fs. Predicting zero at those times gave 0.256
and 0.297 Å. Even at 45 fs, mean absolute advance error was 0.304 Å on
GFN1 and 0.635 Å on PBE. Predicting a response to a perturbation is easier
here than predicting the entire position.

### Motion of the two receiving atoms

For carbon displacement r from the midpoint and pair axis e, the exact
difference is Δu = Δr · mean(e) + mean(r) · Δe. Split Δr into motion of
carbon and of the midpoint. For each term c report Σ(c Δu) / Σ(Δu²).
These signed contributions sum to one and can cancel. They are geometric
identities, with no assumption of independent causes.

| Trials | Time (fs) | Carbon | Midpoint | Axis rotation |
|---|---:|---:|---:|---:|
| Selected GFN1 | 45 | 0.277 | 0.078 | 0.645 |
| Selected PBE | 45 | 0.247 | 0.070 | 0.683 |
| New sheets, GFN1 | 45 | 0.348 | 0.029 | 0.624 |
| Selected GFN1 | 80 | 0.819 | 0.050 | 0.131 |
| New sheets, GFN1 | 80 | 0.790 | 0.144 | 0.066 |

A raised carbon gives a small tilt of B a long lever arm. In the first
cohort, propagating the unforced harmonic modes analytically and reading
out their motion with the gradient of u at the elevated carbon gave
0.088 Å error at 45 fs. Using actual zero-impulse paths gave 0.094 Å.
Both use a single rotated isolated-Si readout. At 80 fs these errors were
0.244 and 0.240 Å. The importance of the moving receiver is transient.

### A failed transfer test

Prepare two previously unused 3 × 4 sheets with Si at sites (20, 23)
and (20, 23, 26), initially buckled upward by 0.7 Å before minimization.
The resulting GFN1 minima retained the graph and had positive frequencies
after removing translations. Use carbon sites 22, 24 and 40 next to Si
23 with two pairs per orientation. Reflect **all** exterior residual
coordinates, without selecting their predicted effect. The change of
sampling and the change of geometry are confounded.

Rotate the isolated 4 × 3 compact gradient into the bond frame and retain
13 sites within 2.85 Å of the struck carbon. Remove uniform translation
and drift. This transfers a response only. The target box width of about
7.38 Å fails the compact force model's 7.56 Å minimum width check. No
compact dynamics were run inside this box. The original force fit includes
other interacting structures, so this is a test on new geometries, not
a test with all multi-Si training data removed.

| 45 fs readout, 12 pairs | Correct signs | Error (Å) | Zero effect (Å) |
|---|---:|---:|---:|
| Planned independent minimum images | 9/12 | 0.190 | 0.194 |
| Same prediction, consistent images | 8/12 | 0.226 | 0.195 |
| Larger 4.85 Å source patch, consistent images | 9/12 | 0.254 | 0.195 |
| Unforced harmonic modes, consistent images | 7/12 | 0.205 | 0.195 |

An identity check failed when wrapping both neighbors independently
relative to the moving carbon. Eight of 24 launches at 45 fs selected a
different periodic copy of at least one neighbor, making the pair appear
over 6 Å wide in some frames. Use equilibrium minimum-image vectors along
i–j and j–B, then track unwrapped displacements continuously. The largest
pair span through 80 fs was then 3.18 Å. Both measurements are retained.
The original contact cutoffs and graph calculations still use minimum
images. Across 12 pairs the average reduction in error for the planned
patch with consistent images was −0.031 Å with a descriptive paired
standard error of 0.049 Å. No reliable transfer gain was demonstrated.

## Separate the choice of neighbors from persistence

Consider the conditional question of which two of the four outer atoms
would belong to carbon if both centers had three neighbors, retained the
central bond and shared none of the outer atoms. Minimize the sum of
four squared center-to-neighbor distances. For each outer atom k compute

    saving(k) = distance(j, k)² − distance(i, k)²

Assign the two largest savings to carbon. The gap between the second and
third savings is the exact cost difference to the next assignment. This
avoids fitting a threshold or enumerating products. The gap has units of
Å² and has no interpretation as a barrier or probability.

```python
from atomfab_gym.simulation.recoil_contacts import arm_preferences

for result in arm_preferences(
    study.lattice, study.species, study.structure.graph, carbon, frames
):
    t = result.first_contact
    if t is not None and result.gap_A2[t] > 1e-12:
        print(t, result.silicon, result.carbon_neighbors[t], result.gap_A2[t])
```

Here t is the first sampled frame where carbon contacts **either**
destination atom. No arrival leaves the question open. Both B atoms
suggest a swap. One from each side suggests a competing bond switch.
Even a large gap cannot establish that the coordination assumption holds.

Compare the assignment to the **entire graph**, requiring the same
two-and-two allocation, the central bond and no other graph change
throughout the final 16 fs of samples. The test includes the original
graph. For each neighboring Si consider a separate candidate. The
archive comparison uses the 1.42 Å, 4 × 3 panels of at least 120 fs,
54 GFN1 paths sampled every 0.5 fs and 21 PBE paths sampled every 1 fs.
The cohorts use different launch distributions and durations. They
include earlier exploratory runs and share configurations.

| Set | Candidates | First contacts | Contacts with a matching class of final graph | Correct choices among those | Median lead to first complete graph |
|---|---:|---:|---:|---:|---:|
| Archived GFN1 | 59 | 38 | 29 | 29 | 21 fs |
| Archived PBE | 31 | 5 | 4 | 4 | 44 fs |
| Selected GFN1 | 24 | 10 | 7 | 7 | 18.5 fs |
| New sheets, GFN1 | 24 | 7 | 1 | 1 | 43 fs |

For the two archive rows, choosing the two closest atoms to carbon gave
24/29 and 4/4 respectively. On three of the 33 comparable archive contacts
the whole graph was already present at first contact. In ten further
archive contacts the final graph failed the test. Only one of seven new
sheet contacts had a comparable held graph. Treating all arrivals as
lasting products would give a misleading result.

A separate check minimizes a copy of each final state with GFN1 LBFGS
for up to 150 steps at 0.02 eV/Å, reusing verifier minima when available.
For the selected arrivals nine of ten minima had a candidate graph, all
nine matching the preference. Two had unresolved controls. On the new
sheets two of seven arrivals had a candidate minimum and both matched.
Four had different graphs and one was unusable. These checks concern
graph identity, without any conclusion about the lattice site assignment.

### Cost of reaching the first contact

On the first 24 trajectories, compare the exact identities of the two
preferred atoms at arrival by 160 fs. Include a separate class for no
arrival yet. There were nine arrivals and 15 without arrival. Include
unsupported predictions as failures. Reference and model use the same
time limit. Each compact model excludes the corresponding geometry group
from the original force fit.

| Input to compact propagation | Correct out of 24 | Correct arrivals out of 9 | Unsupported | Median absolute timing error on correct arrivals |
|---|---:|---:|---:|---:|
| Initial kicked state | 17 | 7 | 4 | 2.5 fs |
| Measured state at 45 fs | 22 | 8 | 0 | 5 fs |
| Measured state at 60 fs | 23 | 9 | 0 | 4.5 fs |
| Processed forces through 45 fs | 22 | 8 | 0 | 5 fs |
| Processed forces through 60 fs | 23 | 9 | 0 | 5 fs |

The last method uses 28 GFN1 evaluations versus 321 callbacks for
uninterrupted 0.5 fs integration through 160 fs. Reconstruct the handoff
velocity from three backward position samples. Median time on the study
CPUs was 14.48 s for the force prefix and 0.10 s for the remaining compact
propagation and readout, excluding setup. The 45 fs prefix shares the
first part of the longer run. The 60 fs method predicted one early arrival
that GFN1 recorded at 180 fs. None of this validates skipping the rest
of an event verification. The new box is outside this force model's domain.

### A competing reconstruction on the isolated sheet

In selected pair 2/3, both recoils first reached B through atom 31. In
trial 3 the struck carbon 32 regained contact with its old neighbor 20
at 67.5 fs. In 2 it never did. Carbon first touched 31 at 75.5 fs in 3
and 81 fs in 2. The assignments at arrival were (20, 31) and (31, 44)
respectively. In 3 the entire single-switch graph appeared at 88 fs.
It replaces edges 31–0 and 32–33 by 31–32 and 0–33. In 2 all four
destination contacts coexisted at 116 fs. Extra contact 0–44 delayed
the complete swapped graph until 165.5 fs. Both records remain unresolved.

Start independent PBE calculations from the 80 fs GFN1 states. In 3
PBE reproduced the first switch graph at 88 fs. In 2 PBE had no
simultaneous contact through 125 fs, missing the second carbon contact
by at least 0.217 Å. The compact continuation put the entire swapped
graph at 112 fs, much too early. Independent PBE relaxations of the
**GFN1** 320 fs configurations preserved the swap and single-switch
graphs with signed margins +0.263 and +0.136 Å respectively. This
tests the existence of two relaxed structures, separately from whether
the PBE dynamics reach either one.

To check the disagreement at 116 fs, continue the trial 2 PBE run to
180 fs. Both destination pairs first coexisted at 154.5 fs, 38.5 fs later
than in GFN1. Yet PBE first attained the complete graph at 164 fs, only
1.5 fs earlier than GFN1. This late extension was chosen after observing
the timing discrepancy. The largest absolute energy excursion over the
100 fs continuation starting at 80 fs was 0.0631 eV.

## A radial velocity test after both new contacts form

The three-Si example uses new trials 12 and 13, struck carbon 24 next
to Si 1 in persistent atom order. Both unforced controls were unchanged.
Both preferred atoms 25 and 40 at first contact. Both acquired this pair
at 93 fs. The central C–Si bond then opened. At 100 fs the outer contacts
were present and the central separations differed by just 0.0062 Å. Their
**outward relative speeds** differed by a factor of 2.23.

| Trial | Separation at 100 fs (Å) | Outward speed (Å/fs) | At 120 fs, GFN1 (Å) | At 120 fs, PBE (Å) |
|---|---:|---:|---:|---:|
| 12 | 2.4752 | 0.02459 | 2.5517 | 2.3770 |
| 13 | 2.4814 | 0.05472 | 3.2699 | 3.1324 |

In 12 the central contact returned at 130.5 fs. In 13 it returned at
173.5 fs but carbon reconnected to old neighbor 23 at 177 fs. Trial 13
lost Si contacts to 23 and 24. The final 32 GFN1 samples showed the
swapped graph in 32 and zero frames respectively. A 320 fs quench gave
the swap graph for 12 and a graph outside the candidate set for 13.

For relative displacement r, distance D and unit axis e, the initial
rate is e · v and the radial acceleration is

    D'' = e · (a_C − a_Si) + (|v|² − (e · v)²) / D

Here v is the relative velocity. Resolve the distance change exactly
on the Verlet grid. Project each second difference of r onto the local
axis. The remaining part of the second difference of D comes from turning
of the axis. Weight both terms by the remaining steps and include the
first half kick. The following are contributions to D₁₃ − D₁₂ after 20 fs.

| Forces from 100 fs | Initial gap (Å) | Initial rate × 20 fs (Å) | Projected acceleration (Å) | Turning (Å) | Total (Å) |
|---|---:|---:|---:|---:|---:|
| GFN1 | 0.0062 | +0.6026 | +0.2773 | −0.1678 | 0.7182 |
| PBE | 0.0062 | +0.6026 | +0.3126 | −0.1660 | 0.7554 |

The two electronic methods share the initial rate term by construction.
Both independently give an additional positive difference from forces
and an opposing contribution from turning. This is a decomposition of
a realized trajectory. It requires future forces to calculate exactly.

### Change only the initial rate, then check the energy confound

Exchange the two outward rates at 100 fs, leaving the pair center of
mass velocity, positions and transverse relative velocity fixed. Both
rates remain outward. This changes kinetic energy by ±1.042 eV. Run a
second version that pays back this energy by scaling the component of
the exterior mass-weighted velocity orthogonal to translation and rigid
rotation about Si in the selected minimum images. It preserves kinetic
energy, total linear momentum and the angular momentum of the perturbation
in that image convention. The remaining four core atoms are unchanged.
The compensation also changes the exterior vibrational state. Neither
intervention is a draw from the incoming electron distribution.

| GFN1 restart | At 120 fs (Å) | First central return (fs) | Swapped graph samples, 100–320 fs | Of last 32 |
|---|---:|---:|---:|---:|
| 12, original | 2.552 | 130.5 | 276 | 32 |
| 12, faster | 3.287 | 184.5 | 44 | 17 |
| 12, faster and compensated | 3.283 | 182.5 | 68 | 16 |
| 13, original | 3.270 | 173.5 | 7 | 0 |
| 13, slower | 2.539 | 131.0 | 258 | 32 |
| 13, slower and compensated | 2.538 | 131.0 | 255 | 32 |

Unmodified restarts reproduced the uninterrupted trajectories to within
0.000007 Å on every atom. Energy excursions were below 0.012 eV in all
six restarts. Over the first 20 fs, halving the step to 0.25 fs in
both original and compensated cases changed the central distances by
at most 0.00010 Å on shared frames and individual positions by less
than 0.00058 Å. Exchanging outward speeds reversed which state returned
first. Late behavior was asymmetric. Increasing the speed in 12 did
not reproduce the final separation of 13.

### Test the intervention with independent forces

From the same two 100 fs GFN1 states, run both the original and the
energy-compensated velocities with PBE. This comparison was selected
after the initial GFN1 reversal. The outcome tested is a distance after
20 fs of independent propagation.

| Initial state | GFN1 original → compensated (Å) | PBE original → compensated (Å) |
|---|---:|---:|
| 12 | 2.552 → 3.283 | 2.377 → 3.169 |
| 13 | 3.270 → 2.538 | 3.132 → 2.404 |

The ordering reversed under both methods. The separations for the
two slow launches agreed within 0.027 Å in PBE, and the two fast launches
within 0.037 Å. The original PBE separation difference was 0.755 Å.
This supports a local role for the radial speed. There are only two
initial states, with no PBE observation of a late product in this test.

One exploratory way to economize on electronic calculations is to use
one nominal PBE result per initial state and add only the change estimated
by the cheaper method. On the two perturbed states, the 120 fs errors in
Å were as follows.

| Forecast of perturbed PBE separation | Trial 12 | Trial 13 |
|---|---:|---:|
| Carry forward the original PBE prediction | 0.792 | 0.729 |
| Add the outward speed change × 20 fs | 0.189 | 0.126 |
| Use perturbed GFN1 directly | 0.114 | 0.134 |
| Add the GFN1 change to the original PBE prediction | 0.060 | 0.003 |

This comparison was proposed after inspecting early parts of the PBE
perturbations, before the final distances were available. It has no
independent estimate of out-of-sample error. It is a candidate for
reusing a trajectory locally, with no evidence yet for transferring
the correction across configurations.

### Can this speed alone predict the next return?

At the first sampled double carbon contact in historical trajectories,
estimate the separation rate by a three-point backward difference. Compare
constant separation against linear extrapolation at that rate. These
are exploratory forecasts of distance in Å. Forecast errors are means
of absolute errors, with both methods using exactly the same frames.

| History | Candidates | 5 fs constant / linear | 10 fs constant / linear | 20 fs constant / linear |
|---|---:|---:|---:|---:|
| Archived GFN1 | 31 | 0.141 / 0.041 | 0.273 / 0.128 | 0.467 / 0.470 |
| Archived PBE | 3 | 0.080 / 0.025 | 0.190 / 0.099 | 0.333 / 0.246 |
| Selected GFN1 | 6 | 0.139 / 0.032 | 0.301 / 0.103 | 0.489 / 0.214 |
| New sheets, GFN1 | 2 | 0.257 / 0.019 | 0.451 / 0.100 | 0.721 / 0.382 |

The rate helps over short windows. Even on the archived GFN1 paths,
that gain disappears by 20 fs. Starting seven fs later gives 20 fs
errors of 0.374 and 0.498 Å there. Adding a constant acceleration from four backward
samples at first double contact reduced the 5 fs error in archived GFN1
to 0.013 Å but increased the 20 fs error to 0.581 Å. On the two new paths
it worsened all three forecasts relative to linear motion. No universal
rate threshold follows.

## Evidence boundaries and replication

| GFN1 cohort | Verified exchanges | Damage | No change | Unresolved | Unchanged controls | Unresolved controls |
|---|---:|---:|---:|---:|---:|---:|
| Selected launches | 1 | 5 | 3 | 15 | 22 | 2 |
| New sheets | 0 | 2 | 0 | 22 | 22 | 2 |

Run unaltered GFN1-xTB in ASE with 300 K electronic occupations, 0.5 fs
steps and the existing 160 and 320 fs verification procedure. Every launch
had a zero-impulse control through 320 fs. Controls for selected trials 18
and 19 and new trials 2 and 17 were unresolved. All four kicked records
also remained unresolved. Keep them in the geometric tests, with no
attribution of changes to the beam. Two new trajectories raised a
possible periodic image interaction warning. The largest absolute
energy deviation was below 0.039 eV in the kicked runs and below
0.0063 eV in the controls. Three selected trajectories ended at the
first assessment. All other kicked observations run to 320 fs.

PBE calculations use GPAW 26.7.0, LCAO DZP, Γ, a 0.2 Å grid setting,
300 K electronic occupations, 0.5 fs velocity Verlet and the corresponding
GFN1 nuclear starting states and masses. These are independent electronic
forces on shared preparations. The selected 45 fs tests start at the
initial impulse. The later restart pairs and endpoint relaxations were
chosen after examining the GFN1 trajectories. The original PBE output cadence saved blocks of six steps.
For the last two steps of the 125 and 180 fs windows and the last four
steps of the compensated PBE windows, rerun from the last complete
checkpoint. Check both halves of each restart separately. The largest
force discontinuity was 0.0119 eV/Å or less. Energy excursions of the
four PBE tests on the three-Si pair were below 0.009 eV. The two
methods have different electronic approximations. Neither establishes the experimental
mechanism in these particular geometries.

[Susi and colleagues](https://arxiv.org/pdf/1407.4274) observed Si jumps
at 60 keV. Their estimates of a jump cross section depend on what happens
to a nearby carbon adatom. The individual scattering angles, selected
vibrational states and femtosecond contacts in this calculation cannot
be inferred from those images. No new absolute cross section, experimental
rate or lifetime follows from this study.

For a fast research calculation, the supported result is to screen for
first arrival, record which neighbors compete, and retain radial position
and velocity when the central pair opens. Reevaluate when an old neighbor
returns, a bridge opens or the force model leaves support. Keep unresolved
records separate. Before predicting a rate one would need tests on new
thermal ensembles and larger cells, converged electronic dynamics,
representative samples across the recoil distribution, and independent
evidence for late products and competing damage. The rotated response
alone fails even the smaller transfer test.

Run `bash run.sh` in a fresh copy of the local
`phonon-aoZndyBy-full.tar.gz` archive. The archive includes the plans,
checkpoints, force queries, tool versions, audit code, graph scores and
unmodified event records. All analyses are offline.
