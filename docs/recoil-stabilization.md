# Which motions decide whether a silicon exchange holds?

**Research note, study `spectrum-KNgaZ4rk`.** The first passage of carbon past
silicon, attachment to two new carbon neighbors, and persistence of the
whole product graph need separate checks. They share the same phase space.
The calculations here retain velocities and positions through all stages.
The simulation environments, force providers, collision sampler and
verification rules are unchanged.

**Key finding.** Two selected lower-speed passages missed simultaneous
capture by 160 fs. Both acquired the complete swapped graph later.
The [extended checks](#delayed-capture-and-recrossing) explain why the
official records remain unresolved.

## Perturb the lattice while keeping the reacting atoms identical

Start from 16 earlier 48-atom GFN1-xTB paths. Four cold isolated exchanges,
four warm exchanges and their four other-energy partners, and four cold
two-Si directions (indices 0, 2, 4, 6) include eight verified exchanges in
total. These selected paths share preparations. At 90 and 130 fs retain
all coordinates, the velocities of C, Si and their four other neighbors,
and the center-of-mass velocity of the other 42 atoms. Reflect the latter
atoms' relative velocities in selected subspaces, orthogonally in the mass
metric. This preserves kinetic energy, total linear momentum and the
instantaneous electronic forces. It changes vibrational phase. These are
deliberate sensitivity tests in periodic cells, outside the distribution
of electron collisions.

Continue with 0.5 fs NVE to 160 fs. The margin is the minimum signed
clearance from the existing bond cutoffs across **every** pair and every
1 fs frame in 145–160 fs. Positive clearance means all required bonds
present and all forbidden ones absent. This is a graph diagnostic. It
cannot certify a product. The [earlier study](recoil-response.md#passage-and-capture)
describes the difference from two-window verification and relaxation.

| Reflected exterior motion | Graph held from 90 fs restart, among eight exchanges | Held from 130 fs restart |
|---|---:|---:|
| None | 8 | 8 |
| All relative motion | 3 | 7 |
| Along links to the six atoms | 7 | 8 |
| Orthogonal complement of links | 4 | 7 |

For the links, project each original boundary bond direction at the
restart geometry onto the exterior atoms, remove net translation and
take the span. No branch turned a negative parent graph into a positive
one under these three interventions. All 32 unperturbed restarts reproduced
their original decisions within 0.000002 Å maximum position error. The
0.5 fs readout agreed with every 1 fs decision in 200 GFN1 runs, including
eight boost checks below. Maximum energy departure was 0.0269 eV.

A state consisting only of six atoms, instantaneous forces and scalar
exterior kinetic energy cannot distinguish these branches. The exterior
can deliver different impulses over time. Earlier interventions have longer
to propagate, so these counts alone cannot locate a unique commitment time,
identify a particular phonon or establish irreversible dissipation.

## A direction that matters, and why one direction is insufficient

At the nominal weakest pair and time, pull the distance gradient back to
the restart velocities using `displacement_gradient` with directional force
derivatives from the earlier short-range approximation. Exclude the entire
structural family from its fit. For the eight thermal paths use the earlier
processed 2.5 fs forecast as the nominal path. For the cold and PBE cases
use the unperturbed measured path. No perturbed-path force or endpoint
enters this calculation.

Project the derivative into the exterior translation-free mass coordinates.
Reflect the velocity along this **one** direction and separately reflect its
orthogonal complement. At 90 and 130 fs the selected direction carried a
median 0.80% and 0.85% of exterior relative kinetic energy. Its reflection
changed the selected signed distance by median absolute 0.084 and 0.055 Å,
with the predicted sign in 16/16 cases at each time. This is a test on a
direction chosen for sensitivity. It does not estimate predictive accuracy
under random thermal disturbances. Under full exterior reflection the
limiting pair changed relative to the nominal prediction in 5/16 and 7/16
cases. A single projected coordinate misses competition between contacts.

### Propagate the differences and reconsider every contact

Use the public offline helper on a uniformly sampled nominal path `q`
in Å. Supply an initial velocity difference `dv` in Å/fs and the same
compact force approximation `force` in eV/Å.

```python
import numpy as np
from atomfab_gym.simulation.recoil_regions import force_response

def change(j, displacement):
    return force(q[j] + displacement) - force(q[j])

dx, _, _ = force_response(
    np.zeros_like(q), masses_u, 1.0, change, velocity_shift=dv
)
branch = q + dx
```

The common force error cancels to the extent that it is unchanged by the
perturbation. The finite difference is exact for two paths integrated by
the same Verlet scheme with the same force and step. Here the center and
force differ, and the 1 fs forecast is compared with 0.5 fs electronics.
A linear alternative uses the directional force derivative in place of
the finite change. Read all constraints again on the resulting path.

| Test branches | Ignore perturbation | Single gradient | Linear, all pairs | Finite change, all pairs |
|---|---:|---:|---:|---:|
| 90 fs, full exterior, links and complement (48) | 7 | 8 | 4 | 2 |
| 90 fs, selected direction and complement (32) | 6 | 4 | 0 | 0 |
| 130 fs, full exterior, links and complement (48) | 5 | 0 | 0 | 0 |
| 130 fs, selected direction and complement (32) | 2 | 2 | 1 | 0 |

Entries count wrong held-graph decisions. The 160 branches descend from
16 paths. On the 80 branches with previously forecast thermal centers,
the finite-change method made one error. For the 48 first-row branches the
mean absolute margin error fell from 0.1331 to 0.0755 Å. For the 48
third-row branches the linear method gave 0.0264 Å and the finite change
0.0261 Å. More elaborate dynamics did not improve every subgroup.

Median additional forecast time was 57 ms for 70 fs and 25 ms for 30 fs,
against 65 and 27 s for one electronic continuation on single CPU cores.
These timings exclude making the center, fitting, graph checks, validation
and relaxation. The residual force anchored to a center can do spurious
work far from that path. A speed comparison for nearby perturbations
cannot be applied to arbitrary new collisions.

### Independent electronic checks

Repeat the late branches on an earlier PBE isolated exchange and a PBE
two-Si bond-damage trajectory with GPAW, PBE, DZP, Γ, 0.2 Å grid setting,
300 K electronic occupations and 0.5 fs steps. Omit the corresponding
family when obtaining the PBE short-range approximation. These use a
recorded center. Values below are signed graph margins in Å.

| PBE branch from 130 fs | Electronic | Finite-change forecast |
|---|---:|---:|
| Isolated, all exterior motion reflected | +0.113 | +0.121 |
| Isolated, selected direction | +0.236 | +0.236 |
| Isolated, complement | +0.106 | +0.114 |
| Two Si, all exterior motion reflected | −2.603 | −2.604 |

The unperturbed PBE restarts gave +0.209 and −2.477 Å. Neither full
reflection reversed the sign. There is no test here of a verified
interacting-Si exchange. The PBE continuations test one electronic setup,
with finite cell, grid, basis and k-point errors.

## Can one launch inform several beam energies?

Yes, for internal observables after a single instantaneous elastic impulse,
given a suitable continuous preparation law. A fixed microscopic state
can be common to two beams even when its statistical weight differs greatly.
This does not make one molecule's trajectory transferable to other geometries.

Let $s$ be the unit **lab recoil** direction, $M$ the atomic rest energy,
$E,p$ the incident electron's total energy and momentum (in energy units),
and $v$ the struck atom's pre-impact velocity. In Å/fs use the same $c$
as the forward sampler. For the two-body center-of-momentum boost $b$,

$$
b=\frac{p+M\gamma_a v/c}{E+M\gamma_a},\qquad
D=1-(b\cdot s)^2,\qquad
k=\frac{2c(p-Eb)\cdot s}{MD}.
$$

The velocity increment is $ks$. The inverse spatial boost of $s$ has
squared length $D$. Its unit direction projected onto the incoming CM
electron gives $t=(p-Eb)\cdot s/(p_*\sqrt D)$ for incoming CM momentum
magnitude $p_*$. For positive $t$, $x=\sin^2(\theta_{CM}/2)=t^2$. The
angular change of variables is

$$
dx\,d\phi/(2\pi)=t\,d\Omega_s/(\pi\gamma_b D^{3/2}).
$$

This includes both the recoil-angle transformation and the normalized
inverse boost's solid-angle Jacobian. Use the existing screened
McKinley–Feshbach law with its moving-target relative flux.

For zero total momentum before impact, let $f$ be the struck mass
fraction. Define $L$ by putting the identity at the struck atom and
$-fI/(1-f)$ elsewhere. The post velocity **relative to the new center
of mass** is $W=V+(1-f)kLs$. With $z=v\cdot s$ the only unknown,
solve $z+(1-f)k(z)=W_i\cdot s$. The determinant is
$J=1+(1-f)\partial_z k$ since transverse components do not change.
For unconstrained absolute velocities use $f=0$. Do not use the
center-of-mass version with a substrate, pinned atoms, external momentum
sink or a classifier sensitive to absolute drift.

```python
import numpy as np
from atomfab_gym.simulation.recoil_spectrum import inverse_launch

s = np.array([0., 0., 1.])
r = inverse_launch(60., 12.011, 6, [0., 0., .15], s)
np.testing.assert_allclose(r.velocity[0] + r.kick[0]*s, [0., 0., .15])
# Impose the study's CM angle cut after inversion.
allowed = r.x >= np.sin(np.deg2rad(75/2))**2
weight = np.where(allowed, r.density / r.jacobian, 0.)  # Å²/sr before thermal weighting
```

In post coordinates the target measure multiplies this weight by the
joint thermal density evaluated at the inverse velocity. For a Gaussian
mode factor $H$ and velocities $V=H\xi$, the change in log density at
$V+L\delta$ is $-\xi^T H^+L\delta-\|H^+L\delta\|^2/2$.
Use `conditional_velocity` to condition on the other coordinates when
a scalar or vector proposal is used. Include the proposal density and
any preparation selection. Never reweight a fixed zero-temperature launch
or a finite list of phases as though it had a continuous density.

Eight fresh GFN1 propagations changed beam energies (80 to 60, 55 to
60 or 60 to 55 keV) and matched internal initial states through the
forward impulse. Maximum drift-corrected error at 1 fs samples through
160 fs was below 4.1 × 10⁻¹² Å. At the four warm exchange directions the
60/55 differential weight ratios were 71, 28, 161 and 34 under the
harmonic law. They are selected points, **not** an estimate of a rate
ratio. Applying the corresponding uniform shift and accumulated drift at
130 fs to the two PBE centers gave maximum 30 fs position discrepancies
of 0.0041 and 0.0031 Å from the archived paths. The unshifted restarts
already differed by 0.0012 and 0.0014 Å. Do not assume numerical
translation invariance for a real-space grid.

## Does the fast part of the distribution carry enough cross section?

Consider only a single neighboring carbon at normal incidence, $x$ above
the 75° CM cut. Use the archived isolated GFN1 300 K harmonic velocity
factor with three translations projected out. The estimates integrate
kinematics before excluding any unstable preparations or requiring a
reaction. They are generous *available areas* within that model.

Every one of the eight earlier isolated GFN1 exchanges had post-impact
carbon speed at least 0.148 Å/fs relative to the COM. This is a
retrospective envelope of selected shots. It is not a fitted barrier.
Compare the area above that speed with the [nominal histogram conversion
and its limitations](history/differential_calibration.md#transfer-between-energies-and-reaction-channels)
from [Tripathi et al., Fig. 5](https://arxiv.org/pdf/1712.08755#page=10).

| Area per targeted carbon, barns | 55 keV | 60 keV |
|---|---:|---:|
| Incident events above angle cut, approximately | 328 | 275 |
| Post axial component ≥ 0.148 Å/fs | 0.0002534 ± 0.0000004 | 0.010170 ± 0.000004 |
| Post speed ≥ 0.148 Å/fs | 0.000977 ± 0.000002 | 0.030454 ± 0.000026 |
| Post axial speed relative to two departing C neighbors ≥ 0.145209 Å/fs | 0.08833 ± 0.00013 | 0.49559 ± 0.00082 |
| Nominal inferred jumps, for comparison | 0.02739 | 0.29787 |

The last line assumes a current and a site fluence and is sensitive to
bin interpretation. The published waiting-time summary at 55 keV differs
from that conversion. The kinetic high-speed region could supply about
3.6% and 10.2% of those nominal areas even at unit success. This rules
out relying on that region alone **under the stated assumptions**.
Lower-speed pathways, thermal modeling, the electronic approximation,
sample history and experimental dose mapping remain open. The relative
speed test uses the smallest value among the same eight shots. Its
larger available area alone says nothing about the probability of bonding.

### Numerical checks

* The broad proposal mixed seven shifted Gaussian velocities along the
  lab direction and covered six beam energies with common samples. The
  integral of the pointwise minimum of the two normalized joint densities
  was 0.695 for 55/60 and 0.081 for 55/80 keV. Reuse across a wide energy
  range needs overlapping proposals. There is no guarantee of overlap
  in the reaction subset.
* The broad proposal gave axial areas 0.0002434 ± 0.0000024 and
  0.009979 ± 0.000059 barn. The errors underestimated the discrepancy
  with direct integration. The narrow-tail calculation instead samples
  the positive excess over each cut on an exponential scale and includes
  its exact density and scalar Jacobian. It uses 16 independent scrambled
  Sobol replicates of 32,768 points each. Errors in the table are one
  standard error across scrambles. They omit all physical uncertainties.
  The proposal covers lab recoil cosine 0.5–1, which contains the angular
  cap here for the nonrelativistic thermal domain. Gaussian tails beyond
  that domain and the reversed high-speed lobe are neglected.
* Independently integrate the forward CM angular caps over Gaussian
  velocities. For speed, bound the lab impulse norm squared by the CM
  norm squared and its boost factor $\gamma_b^2$ times that norm. Both
  inequalities reduce to planes because the CM norm squared is linear in
  $x$. Increasing transverse Gaussian order from 5 to 9 changed the
  55 keV speed area from 0.0009764 to 0.0009803 barn. At 60 keV both
  gave 0.03045. Corresponding axial estimates were 0.00025353 and
  0.01016845 barn. The bracket controls the boost approximation only.
  It does not bound quadrature error.

## A prospective test of a lower-speed route

Does relative motion suffice? Draw 12 new collisions from a specified
part of the 55 keV distribution, with no substitutions after observing
outcomes. Use the same C32, 4 × 3 sheet, isolated silicon, independent
harmonic positions and momenta, fixed +z incidence, original
`RecoilStudy.draw` and electronic verification. Select the following region.

* CM $x$ at least 0.90.
* Incoming vertical velocity relative to the average of the two original
  C neighbors above 0.014 Å/fs. Draw the projected harmonic normal from
  its truncated Gaussian and preserve the conditional orthogonal modes.
* Post vertical velocity relative to that average at least
  0.145209322659 Å/fs and speed relative to the sheet COM below 0.148 Å/fs.

Use seed 9814782 for preparations and accept according to the actual
angular-cell area divided by 40 barns, checking the envelope on each
draw. Among 92 proposals, none failed preparation, 19 entered this
region and 12 were accepted. Its estimated area before structural checks
was 0.08728 ± 0.00013 barn. The experiment tests a mechanism in that
region, independently of the earlier selected shots.

| Diagnostic through 160 fs | GFN1 | Autonomous short force | Processed 2.5 fs forecast |
|---|---:|---:|---:|
| Both old C–C contacts absent at once | 11 | 11 | 11 |
| Si acquired both outgoing neighbors | 6 | 7 | 6 |
| Carbon passed Si in projection by 96 fs | 2 | 4 | 2 |
| Carbon acquired both destination neighbors | 0 | 2 | 0 |
| Whole swapped graph held | 0 | 1 | 0 |
| Median trajectory RMS error (Å) | — | 0.13510 | 0.00110 |
| Median forecast time per launch on one core (s) | — | 0.132 | 22.27 |

These are separate readouts. The 95% Wilson intervals are 4.7–44.8% for
passage and 0–24.2% for graph hold in this selected region. The processed
calculation used 68 electronic evaluations per 160 fs against 321 at
0.5 fs. This omits dense energy checks, later windows and product
verification. Both forecasts use the earlier fit excluding the entire
isolated family. The processed calculation matched each passage and hold
decision. This new set contains no true holds.

**Verification.** All 12 matched zero-impulse controls returned no
change. Irradiation gave six verified no-change results, four apparent
bond losses that did not survive relaxation, and two inconsistent
verification windows. The last six remain unresolved. Both passages
belong to the inconsistent group. The verified exchange count is zero.
The unknown outcomes preclude inferring a physical zero or a rate from
these data.

### Why the two passages missed simultaneous capture by 160 fs

Let $L$ be the distance between the two destination carbon atoms, $e$
their instantaneous unit axis, $r$ the struck carbon relative to their
midpoint, $u=r\cdot e$ and $\rho^2=|r|^2-u^2$. The squared distance to
the farther neighbor is exactly

$$
d_{far}^2=\rho^2+(L/2+|u|)^2.
$$

Evaluate both distances in a consistent periodic image. Both new passages
had frames with $\rho^2+(L/2)^2$ below the squared contact cutoff.
Neither attained both contacts by 160 fs. This geometric counterfactual leaves all
forces unchanged because it is only an analysis of the recorded
coordinates. The earlier eight GFN1 exchanges had $|u|$ below 0.46 Å
at 120 fs. This descriptive comparison supplies no universal cutoff.

For each half-step pair of frames decompose the change exactly as
$\Delta u=\bar e\cdot\Delta r+\bar r\cdot\Delta e$, with bars denoting
endpoint averages. Split the first term into struck carbon and midpoint
motion in the COM frame. From 90 to 120 fs the contributions in Å were

| Case | Initial offset | Struck C | Midpoint | Axis rotation | Final offset |
|---|---:|---:|---:|---:|---:|
| 1, GFN1 | +0.613 | +0.690 | −0.130 | +0.258 | +1.430 |
| 3, GFN1 | −0.685 | −0.328 | +0.039 | −0.320 | −1.294 |

Rotation contributed almost as much as carbon translation in case 3.
The autonomous short model put that carbon at −0.233 Å, and incorrectly
brought both distances inside the cutoff. The sparse forecast gave
−1.298 Å. Propagating just one distance or a scalar energy will miss
the rotation of the receiving pair.

**Independent check of this segment.** Restart the two passing GFN1
states at 90 fs with PBE. At 120 fs the two distances were 3.41 and
1.38 Å in case 1, and 1.67 and 3.40 Å in case 3. GFN1 gave 3.10 and
1.14 Å, and 1.56 and 3.09 Å respectively. Both methods favored the
same single neighbor in each case. PBE offsets reached +1.752 and
−1.631 Å, including +0.220 and −0.314 Å from axis rotation. PBE
energy departures stayed below 0.026 eV. Only this segment used PBE.
The selected starting states and the 30 fs duration preclude inferences
about independent initiation, eventual trapping or long-time recovery.

## Delayed capture and recrossing

Inspection of the second recorded window revealed a late second contact
in case 3. For both passing shots, restart the 320 fs endpoint with
the same velocities, no impulse and no temperature reset. Stop at
480 fs and relax a copy using GFN1 and the usual 0.02 eV/Å tolerance.
This follow-up is retrospective. The 0.5 fs grid resolves the following
milestones.

| Case | First of the two new C contacts | Both simultaneously | Complete swapped graph | Held through | Relaxed margin |
|---|---:|---:|---:|---:|---:|
| 1 | 108 fs | 419.5 fs | 419.5 fs | 480 fs | +0.246 Å |
| 3 | 114.5 fs | 208.5 fs | 214.5 fs | 480 fs | +0.246 Å |

Both relaxed to the exchanged site arrangement. In case 1 the returning
C32 contacted C44, Si0 and an additional C45 at 160 fs. At 320 fs it
still lacked C31. In case 3, C32 contacted C31 alone at 160 fs and
later acquired C44. Contact cutoffs give a geometric description, not
bond orders. Delayed incorporation is consistent with the possibility
of recombination discussed by [Susi et al.](https://arxiv.org/pdf/1407.4274#page=6).
These two launches do not determine the weight of such a channel.

The two existing classifications are still **unresolved**. This is
evidence of a slow route on selected electronic paths. Replacing
only their outcomes after looking further would introduce selection
bias. Forecasts and weight integrals must keep incompletely observed
paths separate from permanent damage and recovery.

### Independent tests of the final approach

For each case restart the 160–320 and 320–480 fs segments separately
at 0.25 fs from the original GFN1 endpoints. Compare the sampled graph
at identical times. The largest position difference over the earlier
segment was 0.0042 Å for case 1 and 0.0023 Å for case 3. Test PBE
over 30 fs starting at 400 and 200 fs respectively. These deliberately
start near the second contact. They cannot predict how long the system
would have waited under PBE.

At the smaller GFN1 step the last 160 fs differed by at most 0.0017 and
0.0024 Å in the two cases. The full graph first appeared at 419.5 fs
in case 1, and remained present throughout this segment in case 3.
Both smaller-step endpoints relaxed to the exchanged arrangement.

| Restart | Both destination contacts (fs) | Complete graph (fs) |
|---|---:|---:|
| Case 1, GFN1 from 320 | 419.5 | 419.5 |
| Case 1, PBE from 400 | 418.5 | 418.5 |
| Case 3, GFN1 through 320 | 208.5 | 214.5 |
| Case 3, PBE from 200 | 209.0 | 214.0 |

The close timings concern the **last approach conditional on the incoming
state**. Finite-size recurrences and electronic-method errors could still
control entry into that state. These short comparisons provide no
experimental waiting times or independently initialized PBE exchanges.

### Does the sparse prediction survive the long wait?

Retain the same 2.5 fs processed scheme and fit exclusion. Run to 480 fs
from the original inputs. No new launch was selected to improve accuracy.

| Case | First whole graph, sparse / GFN1 (fs) | RMS path error (Å) | Worst atom error (Å) | Maximum sampled energy departure (eV) |
|---|---:|---:|---:|---:|
| 1 | 426.5 / 419.5 | 0.0489 | 0.266 | 0.0247 |
| 3 | 214.5 / 214.5 | 0.0609 | 1.227 | 0.0148 |

At 320 fs the sparse predictions still separated the cases correctly.
At 480 fs both predicted the complete graph. Each forecast used 196
electronic calls against 961 for a continuous 0.5 fs reference.
The actual restarted reference has an extra call at 320 fs.
Energy checks every 10 fs used a further 147 calls. Small sampled
energy errors coexist with a large late coordinate error in case 3.
The computation is useful for localization of the approach. It does
not verify the trajectory.

## Can a geometry optimization anticipate later capture?

Take 54 archived GFN1 trajectories. The analysis requires exactly one
neighboring Si, leaving 49 with 320 fs histories. They include isolated
and interacting configurations, repeated directions and common
preparations. Use the last 32 half-femtosecond samples at 160 and 320 fs
for this audit. Relax copies of all endpoints independently with the same
electronic method, LBFGS, 150 steps maximum and force tolerance 0.02 eV/Å.
Measure whether the relaxed lattice is intact and its site assignment
equals exactly the original with Si and struck C permuted.

| Recorded outcome | Count | Swapped graph held at 160 fs | Held at 320 fs | Exchanged sites after relaxation at 320 fs |
|---|---:|---:|---:|---:|
| Verified exchange | 8 | 8 | 8 | 8 |
| Unresolved | 37 | 1 | 19 | 21 |
| Bond damage | 4 | 0 | 0 | 0 |

Of the 18 unresolved trajectories that gained the held graph between
assessments, all had acquired both destination contacts by 160 fs.
Fourteen had already visited the complete graph. Eleven had conflicting
verification windows, and seven had an invalid or unstable structure.
All 18 minimized to the exchanged assignment from their 320 fs endpoints.
Two more failed the final held-graph test but minimized to the exchanged
assignment. None of these new diagnostics changes the verified counts.

On the same 49, using any visit to both contacts by 160 fs to predict
the relaxed 320 fs arrangement made one error. Using the first whole
graph visit by 160 fs made six. Requiring persistence at the first
assessment made 20. A separate 160 fs minimization converged on 48/49
and matched the 320 fs minimization on all 48, including 29 positive
and 19 negative arrangements. Median cost was 60 optimizer steps.
The failure (`arc32m`) remains unclassified by this shortcut.

That agreement is specific to the archived set and the endpoint chosen.
Neither new slower case acquired both contacts by 160 fs. Separate
minimizations every 40 fs from 80 to 440 fs showed why stopping on a
single structure is risky. In case 1 the 280 fs geometry minimized to the
exchanged assignment. Both 320 and 360 fs geometries did not. The 400 and
440 fs geometries did. In case 3 the 120 fs geometry minimized to the
exchanged assignment but the 160 fs optimization failed to converge.
The 200 fs and all subsequent sampled geometries converged to exchanged
sites. Optimization removes the kinetic information that can move a
trajectory between these regions.

## Implications for event prediction

See the [prospective contact test](recoil-contacts.md) for later trials with
multiple candidate partners and a delayed return at 406 fs.

Use an initiation calculation to transport a state into the return.
Track the identity and motion of each candidate pair, simultaneous
contact, loss and re-entry. Test the entire resulting graph and its
persistence separately. A recorded or sparsely calculated path can
support inexpensive nearby response calculations. Unknown basins,
large departures, competing contacts and near-cutoff returns still need
independent electronic checks. No safe acceptance radius has been
established. The branch errors here cannot calibrate predictive uncertainty
on an unseen structure.

The local study archive contains the electronic traces, prepared states,
Gaussian modes, fit exclusions, controls, decision tables, code and
hashes. Run `bash run.sh` from a fresh extraction to recompute the
forecasts and verify the recorded trajectories. No event probabilities
from this study are installed in the environment.
