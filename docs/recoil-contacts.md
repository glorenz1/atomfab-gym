# Predicting a return to the other side of a C–Si pair

**Offline study `commitment-MnnYdCP7`.** The fast force model missed both
verified exchanges in a new set of trials. It sent the struck carbon to
the wrong part of a moving pair of destination atoms. There is also a
separate failure after arrival. Two trajectories that reached one neighbor
at almost the same time had different outcomes hundreds of femtoseconds
later. Keeping both open for further calculation caught the ambiguity.

This is a diagnostic study of trajectories. The collision law, event
verifier, environment and reward remain unchanged.

For paired tests of the surrounding vibrations, competing neighbors and
central bond reopening, see [the phase and reattachment study](recoil-phase.md).

## A contact test that can defer a decision

In the pre-impact graph, let carbon i neighbor silicon j. Let A contain
the two other neighbors of i and B the two other neighbors of j. A direct
swap would bring j into contact with A and i with B. Enumerate each Si
neighbor separately, including when two Si share the struck carbon.
Always use persistent atom indices. An index can differ from a lattice
site number.

For an edge, take the existing first-shell cutoff minus the minimum-image
distance in Å. At each frame let a be the smaller of the two j–A margins,
b the smaller i–B margin and c the larger i–B margin. Compute

* **Simultaneous** = max over time of min(a, b).
* **Partial** = min(max over time of a, max over time of c).

The first cannot exceed the second. A positive simultaneous margin
witnesses all four destination contacts together. A positive partial margin
allows the two sides to arrive at different times and only requires carbon
to reach one neighbor. Old edges, extra edges and the central bond still
need separate checks.

```python
from atomfab_gym.simulation.recoil_contacts import exchange_contacts

# study is a RecoilStudy. Frames are ordered (time, atom, xyz) in Å.
contacts = exchange_contacts(
    study.lattice, study.species, study.structure.graph, carbon, frames
)
pending = [m for m in contacts if m.partial > 0]
if len(pending) == 1 and pending[0].simultaneous > 0:
    candidate = pending[0].silicon
elif pending:
    candidate = "continue"
else:
    candidate = "no direct swap predicted"
```

To process a long trajectory in chunks, merge the per-partner results
with `left.merge(right)` for the same initial graph, carbon and silicon.
The four raw maxima have constant storage per partner. Compute `partial`
after merging. Taking the maximum of two partial scores would lose
one-sided arrivals on opposite sides of a chunk boundary. Combining full
histories in 37- and 160-frame chunks exactly reproduced the single-pass
margins on all 24 launches.

The helper also returns the silicon pair, carbon single and carbon pair
maxima. It requires three-coordinate reactants with four distinct outer
neighbors. Arrival is a geometric observation at sampled times. It cannot
identify bond order, exclude another reconstruction, certify recovery or
decide whether to record a verified exchange.

If each observed position is within ε Å of its true value in Euclidean norm,
the triangle inequality bounds every distance error by 2ε. Taking minima
or maxima preserves this bound. One simultaneous score above 2ε with
all other partial scores below −2ε protects the partner choice. All partial
scores below −2ε protect the negative readout. The bound only protects
the readout on that time grid. The position error is generally unknown
before a reference run.

## Prospective test

The earlier [49 relaxation comparisons](recoil-stabilization.md#can-a-geometry-optimization-anticipate-later-capture)
were used for exploration. Both carbon destination contacts by 120 fs
separated all 49 relaxed 320 fs site assignments retrospectively. That
shortcut missed both [slower returns](recoil-stabilization.md#delayed-capture-and-recrossing)
in the preceding study. Both qualify as partial at 160 fs.

Freeze the two contact rules, endpoint, 120 and 160 fs readouts and
comparisons before inspecting the new paths. Use 24 independent thermal
launches on three 48-atom sheets with a 20 Å z repeat. Sample a 300 K
harmonic ensemble with zero-point motion, conditioned on incoming carbon
velocity above 0.012 Å/fs along +z. Use normally incident 60 keV electrons,
the interval sin²(θ_CM/2) ≥ 0.97 and rejection sampling proportional to
its elastic cross section. The protocol excludes one invalid starting
phase. This selection intentionally enriches energetic recoils.

A proposed three-Si reference failed the pre-impact lattice checks. Site
32 was vacant and the coordination had changed. Before propagation we
substituted a different carbon on the shared pair. The last two rows
below therefore share a prepared minimum. No failed collision was replaced.

Run GFN1-xTB with 300 K electronic occupations, 0.5 fs Verlet steps, the
existing two-window verifier and a matching 320 fs zero-impulse control.
The record counts below use the original verifier throughout.

| Starting geometry and struck site | Verified swap | Damage | No change | Buckling inversion | Unresolved | Usable 480 fs endpoints |
|---|---:|---:|---:|---:|---:|---:|
| Isolated Si, 32 | 0 | 1 | 0 | 1 | 4 | 6 |
| Two Si across a ring, 32 | 2 | 2 | 0 | 0 | 2 | 6 |
| Two Si sharing carbon 32 | 0 | 1 | 0 | 0 | 5 | 2 |
| Outer neighbor 30 on that sheet | 0 | 1 | 4 | 0 | 1 | 6 |

All 24 controls gave no change. The force change at restart was below
0.00033 eV/Å on every atom. Separately, continue the actual nuclear
positions and velocities to 480 fs. Minimize a copy with the same method
and LBFGS, up to 150 steps at 0.02 eV/Å. Score whether the intact relaxed
graph has exactly the original site assignment with i and j exchanged.
All 20 usable decisions agreed with registration relative to the prepared
site offsets as well. Four shared-carbon cases reached the half-cell
height limit, including one originally classified as damage. These have
no long-time endpoint. Maximum energy departure was 0.0252 eV in the
original runs and 0.0178 eV in the continuations.

| Forecast of relaxed assignment, 120 fs inputs | Positive calls | Negative calls | Deferred | Wrong calls |
|---|---:|---:|---:|---:|
| Simultaneous with partial deferral | 2 | 16 | 2 | 0 |
| Carbon ever touched both together | 2 | 18 | 0 | 1 |
| Any partial counts as positive | 4 | 16 | 0 | 1 |
| Entire swapped graph ever visited | 2 | 18 | 0 | 1 |
| Entire graph present for last 32 frames | 0 | 20 | 0 | 3 |

At 160 fs the same comparisons held except that the last row had
two positives and one error. The three relaxed swaps all arose on the
ring. The two-candidate group had only two usable endpoints, both negative.
The test did not demonstrate successful partner selection in that group.
In particular 18 agreements among 18 calls with two deferrals give little
information about sensitivity to rare channels.

## Which calculations can be skipped?

Reuse the [processed force split](recoil-response.md#sparse-force-processing)
with 2.5 fs outer intervals. Exclude all isolated training paths when
predicting the one-Si sheet and all two-Si training paths for both
two-Si sheets. No new force fitting. The sparse calculation still queries
GFN1 along each new path. No electronic trajectory for that configuration
is required in advance.

At 120 fs the processed calculation used 52 electronic calls, versus
241 for the half-step run without restarts. It reproduced all 24 contact
decisions, including the two deferrals. Among the 20 usable cases the
median maximum position error over the local atoms was 0.008 Å. The
measured-error bound protected 17 of the 18 calls. At 160 fs it used
68 calls and the median error rose to 0.024 Å. Median propagation time
for 160 fs was 35.3 s on one CPU core. Autonomous short forces took about
0.15 s but failed to call either positive at 120 fs. Both positive paths
left model support before 160 fs.

An exploratory calculation stopped electronic updates at 15, 30, 60,
80, 90 or 100 fs and continued with the compact force model. Reconstruct
velocity from three backward samples at the handoff. At 120 fs the numbers
of disagreements with the full contact readout were 2, 3, 1, 1, 0 and 0
out of 24 respectively. The 90 fs handoff used 40 electronic calls but
the median local maximum error was already 0.233 Å across the 24.
This comparison chose the handoff after inspection. A fixed 90 fs
switch has no general error guarantee.

## Two ways to miss an exchange

### Momentum accumulated before arrival

Measure carbon relative to the midpoint of B, projected onto the moving
unit axis of B. At 90 fs the autonomous model's signed offset errors for
the two verified exchanges (6 and 11) were +1.363 and +1.312 Å. In the
center-of-mass frame the exact decomposition of the offset difference
into carbon movement, midpoint movement and axis rotation gave

| Case | Carbon (Å) | Midpoint (Å) | Rotation (Å) | Carbon contribution accumulated during first 20 fs (Å) |
|---|---:|---:|---:|---:|
| 6 | +1.368 | −0.017 | +0.012 | +0.722 |
| 11 | +1.357 | +0.023 | −0.068 | +0.880 |
| 10 | +1.735 | +0.116 | −0.187 | +1.361 |

For displacement r and axis e use Δ(r·e) = Δr·mean(e) + mean(r)·Δe.
Resolve carbon's displacement into discrete second differences weighted
by the number of remaining steps, including the first half kick. These
are accumulated path differences. They include feedback from previous
errors. In both verified exchanges, starting the same compact integrator
from the true state at 60 fs restored simultaneous contacts by 120 fs.

### Does correcting a single coordinate suffice?

Take six paths with a return to at least one destination, trials 0, 6,
10 and 11 together with earlier slower cases 1 and 3. During the first
60 fs, keep only a projection of the electronic force correction in
the 2.5 fs scheme. Recompute at the actual query positions. Continue
with the short forces until 120 fs. Each restricted calculation uses
28 electronic calls. Compare partial and simultaneous contact to the
dense calculation on the same grid.

For the axial projection, project the correction onto the instantaneous
gradient of carbon's offset in the inverse mass metric. For a selected
group of atoms, retain its residual forces and distribute the balancing
reaction over all other masses in proportion to mass. This preserves
total linear momentum. These force interventions can do spurious work
and are diagnostic only.

| Correction through 60 fs | Simultaneous calls | Partial returns missed |
|---|---|---|
| Offset gradient alone | None | 10 |
| Struck carbon alone with balancing reaction | 6, 11, earlier 3 | 10 |
| Complement of that carbon correction | 6 | 10 |
| Carbon and its two destinations | 6, 11, earlier 3 | 10 |
| Carbon and the candidate Si | 6, 11, earlier 3 | None |
| Reference through 120 fs | 6, 11 | None |

Correcting carbon alone reduced the absolute 90 fs offset errors of 6
and 11 to 0.054 and 0.029 Å. It still made the wrong joint contact call
on the earlier slow case 3. Restricting the update to the measured
direction missed both positives. The observable that best exposes an
error can be a poor choice of direction in which to correct forces.

### Delayed reconstruction

In trials 0 and 10 carbon reached the first destination atom at 90.5 and
94 fs. In 0 the contact broke twice. In 10 the contact persisted and the
two destination atoms themselves came within the C–C cutoff at 132–179
and 267–307.5 fs. They separated again. At **406 fs** the second carbon
contact and the full swapped graph appeared together. At 480 fs the graph
had held for the final 32 frames. The original classification of both
trials remains unresolved.

Independent relaxations every 40 fs from 120 to 480 fs in trial 10 first
gave the swapped arrangement at 360 fs. The minimum from 320 fs was
still defective. Trial 0 never reached the swapped minimum in these
checks. Among two delayed returns in the earlier study the destination
atoms never met one another by 160 fs. Temporary closure of that pair
is one possible intermediate feature. It is neither required nor sufficient.

The same sparse approximation that tracked trial 10 within 0.019 Å at
200 fs deviated by 0.647 Å at 280 fs. Even with 196 electronic calls
through 480 fs it missed the delayed swap. In trial 0 it correctly found
no simultaneous capture. Escalate a partial return to a separate,
convergence-checked calculation. No rate or lifetime follows from this pair.

## Changing momentum at fixed geometry

For a receiving pair with unit axis e and length L, write r for carbon
relative to its midpoint, u = r·e and ρ = ‖r − ue‖. The three coordinates
distinguish offset, radial approach to the axis and pair separation. For
each scalar q in {u, ρ, L} reflect velocity v using the gradient g = ∇q
evaluated at the restart geometry and diagonal mass matrix M.

$$
v' = v - 2 M^{-1} g (g^T v)/(g^T M^{-1} g).
$$

This reverses the rate of q, preserves kinetic energy and total momentum
and leaves all positions and instantaneous forces unchanged. The
coordinates are coupled. For example, changing the sign of the offset
rate in trial 10 changed the radial rate from −0.0257 to −0.0233 Å/fs.
These are paired sensitivity tests, outside the collision distribution.
Perturbations in different directions need not have equal size.

### Capture and retention can respond differently

Restart the six selected trajectories at 80 fs. At 160 fs assess
whether all four destination contacts had coexisted, then whether
the whole product graph held for the final 32 half-femtosecond samples.

| Velocity intervention | Four contacts observed | Whole graph held |
|---|---|---|
| None | 6, 11 | 6, 11 |
| Reverse offset rate | 6, 10, 11 | None |
| Reverse radial rate | None | None |
| Reverse pair separation rate | 6, 11 | 6, 11 |

After offset reflection in 6, 10 and 11 the **central Si–C edge**
was the only edge to fail the hold test. It was outside the cutoff for
12, 3 and 23 of the last 32 samples respectively. Every other required
and forbidden edge passed at every sample. This separates an observable
failure of retention from failure of the carbon to arrive. A temporarily
long bond need not imply chemical rupture.

Repeat in both 0 and 10 at 360, 390 and 420 fs, now through 480 fs.
Include a fourth perturbation that reverses all exterior velocities
relative to their mass center, holding the six local velocities fixed.
After observing the behavior at 360 fs also check 280 and 320 fs in 10.
The 14 unaltered restarts across both studies reproduced their original
paths within 0.000007 Å maximum position deviation. The maximum energy
excursion over all 64 restart runs was below 0.019 eV.

* At 280 fs in 10, reversing exterior motion prevented capture through
  480 fs. Reversing pair separation brought the first graph visit forward
  to 356 fs, but the final window failed.
* At 320 fs in 10, reversing pair separation prevented capture. Exterior
  reversal allowed a visit at 400.5 fs and failed the final window.
* At 360 fs in 10 all five restarts visited and held the product.
  At 390 fs all visited but two failed to hold. At 420 fs a new exterior
  reversal also broke persistence. No restart of 0 visited the product.

The exterior intervention preserves instantaneous local coordinates,
velocities and forces, as well as the total energy. Its effects establish
sensitivity to collective phase in this finite cell. No specific phonon
lifetime, irreversible bath or universal commitment time follows.

### Reusing a nominal calculation

Test the [finite force difference](recoil-stabilization.md#propagate-the-differences-and-reconsider-every-contact)
on these large perturbations. For 18 perturbed early runs use sparse
nominal paths and the imposed velocity changes. Reusing the unperturbed
graph decision gave four hold errors. Propagating finite changes gave one
error. First-order propagation gave zero hold errors but missed three
graph-visit decisions. On the 32 late perturbations, even using the
measured nominal trajectory, finite changes left support twice and made
nine hold errors on the remaining 30. Simply retaining the nominal
decision gave eight errors on 32. A response approximation around a
single trajectory is unreliable during long trapping.

## Independent electronic and numerical checks

Use GPAW PBE, LCAO DZP, Γ, 0.2 Å grid setting, 300 K electronic
occupations and 0.5 fs steps. Each calculation starts from the same
GFN1 positions, velocities and masses as its comparison window.
These are independent electronic forces on selected segments. The
initial conditions and the choice of segments depend on GFN1.

For seven unperturbed 30 fs windows use trials 0, 6, 12 and 18
(the first of each group), the next shared-carbon case 13, and ring
cases 10 and 11 selected to compare partial and complete returns.
Start at 90 fs except for the rapidly departing carbon in 12, started
at 60 fs. Read out contacts inside each window only. The sparse-to-short
calculation uses its own predicted state at the same times. Save these
predictions before comparing to the PBE paths. The choice of cases and
handoff time used the GFN1 results.

| Trial IDs | Contact category in all three calculations |
|---|---|
| 6, 11 | Four destination contacts coexisted |
| 0, 10 | One carbon destination reached |
| 12, 13, 18 | No carbon destination reached for any candidate |

These seven agreements include two departing carbons with two candidate
partners each. There are no two-candidate positive examples. PBE agreement
on a short window of an outgoing path cannot validate a later ejection.

For a separate test of the delayed stage, restart 0 and 10 at 390 fs
and run to 420 fs. In 0 neither electronic method reached both contacts.
In 10 PBE first reached the full swapped graph at **405 fs**, GFN1 at
**406 fs**. Both ended with the graph present. Neither held it throughout
the last 32 frames. The largest absolute departure of the total energy
from its starting value across all eleven PBE windows, including the
perturbation test below, was below 0.053 eV.

### A paired test of the offset intervention

Take trial 10 at 80 fs and use two velocity states. One is the original
state. In the other, reverse the offset rate from +0.01358 to −0.01358
Å/fs at fixed kinetic energy. Integrate both through 140 fs. This
case was selected because GFN1 responded to the intervention.

| State | GFN1 first four contacts | PBE first four contacts | GFN1 first complete graph | PBE first complete graph |
|---|---:|---:|---:|---:|
| Original | None | None | None | None |
| Reflected | 122.5 fs | 111 fs | 122.5 fs | 113.5 fs |

GFN1 visited the full graph for 12 of 121 frames in the reflected
window, PBE for 43. A compact-force continuation from the exact
reflected starting state failed to capture. The electronic methods
agree on sensitivity to momentum but differ on timing and persistence.
These short runs cannot establish either a verified event or a rate.

### Site registration and longer observation

Continue 0 and 10 from the free 480 fs states through 960 fs with
GFN1, keeping the earlier relaxations out of the dynamics. Trial 0
never acquired both contacts. In trial 10 both carbon contacts held
at all 961 samples of this extension, all four outer contacts at 935,
and the entire product graph at 825. The final 32 samples held the
whole graph. Again these observations leave the event records unchanged.

After relaxing trial 10 at 960 fs, the whole graph matched the exchange.
The ideal-site test failed because two atoms were outside the 0.75 Å
site tolerance. Both the prepared reference offsets and the existing
`sheet_translation` registration recovered the swapped site assignment
independently. The latter estimated an in-plane drift of (−0.348,
+0.152) Å. The fixed-site criterion remains the primary diagnostic.
All three registrations and the relaxed graph agreed on the 20 usable
480 fs endpoints. The longer run illustrates why physical persistence,
geometric bond persistence and lattice registration should be reported
separately.

### Integration checks

The 160 and 320 fs GFN1 restarts of both paths used 0.25 fs instead of
0.5 fs until 480 fs. The two restarts of 10 reproduced both first
simultaneous contact and the first graph visit at 406.0 fs. Maximum
atomic position differences at shared frames were 0.0051 and 0.0019 Å
or less. Both restarts of 0 remained negative, with deviations below
0.029 Å. Energy excursions were below 0.0023 eV in all four. This checks
the delayed return conditional on those restart states. The pre-impact
ensemble, initial impulse and preceding integration are shared.

## How to interpret the evidence

[Susi and colleagues](https://arxiv.org/pdf/1407.4274) observed individual
Si jumps under 60 keV irradiation. Their calculations also considered
nearby carbon adatoms and alternative recombination assumptions. This
motivates separating temporary displacement, return and reconstruction.
Experimental images do not resolve the femtosecond histories here.
The selected high-velocity, high-transfer simulations supply neither
an absolute cross section nor a quantitative test of the observed rate.
Interactions in larger, differently buckled sheets, finite-cell reflections,
spin, electronic approximations and alternate damage pathways remain open.

For replication, the local study archive includes the frozen analysis
plan, inputs, electronic traces, controls, force queries, calculations,
tables and checksums. Run `bash run.sh` in a newly extracted copy.
The working hypothesis is to screen early approach, retain unresolved
partners, and treat competing reconstructions and bridge persistence as
separate checks. No new physical transition law has been released.
