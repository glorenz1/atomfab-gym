# What happens after carbon reaches the other side?

**Offline study `bridgeforce-RkTX0WMW`.** On one family of paths we can
predict how changing momentum will change the separation of C and Si
over the next 20 fs. The same estimate misses their actual separation
by nearly an ångström. A useful application is to reuse one electronic
trajectory for a few nearby perturbations. Predicting the final structure
still requires following the surrounding atoms.

**Main result.** Reducing the outward speed advanced first return
in all 15 matched comparisons. The same 13 structures held the complete
swapped graph at the end at both speeds. On larger sheets, [simultaneous
arrival at two neighbors](#a-less-restrictive-test-for-candidate-products)
transferred better as a screen for the relaxed product.

This follows the [first radial intervention](recoil-phase.md#a-radial-velocity-test-after-both-new-contacts-form).
All interventions below start from a prepared nuclear state. They have
no assigned probability under an electron beam. The collision sampler,
event verifier, rewards and environment dynamics are unchanged.

## Define the stage before comparing paths

Keep atom identities fixed. C and its original Si neighbor each have
two other neighbors. Require both atoms to touch both of the other's
outer neighbors and neither of their own. Use the existing species
cutoffs. The central distance D may still be large. For each partner
record the first outward crossing of 2.48 Å satisfying these conditions
at the sampled crossing frame. This value comes from the original
pair's 100 fs separations, 2.475 and 2.481 Å. It is a comparison surface,
not a bond cutoff or energy barrier.

```python
from atomfab_gym.simulation.recoil_contacts import exchange_openings

# X and V have shape (frames, atoms, 3), in Å and Å/fs.
openings = exchange_openings(
    study.lattice, study.species, study.structure.graph, carbon, X, V,
    distance_A=2.48,
)
for opening in openings:
    print(opening.silicon, opening.frame, opening.radial_A_fs,
          opening.transverse_A_fs, opening.normal_component_A_fs)
```

An empty result means no qualifying outward crossing was sampled.
It says nothing about whether exchange occurred. Of 126 archived
GFN1-xTB histories and 21 archived PBE histories screened, **all 17
qualifying paths were unresolved**. None of the 12 histories labeled
exchange qualified. Some exchanges closed directly. In another example
the central distance was already 2.558 Å when the outer contacts first
qualified. The screen would miss an opening that occurred earlier.

Exclude the original two three-Si paths from the following 15 tests.
The others have 48 sites, seven single-Si preparations, seven two-Si
preparations and one three-Si preparation. Two are symmetry-related
and several share a sheet. The sample is enriched in delayed returns.
The counts below describe the tests themselves.

## Speed predicts a delay

For each crossing keep the pair center velocity, transverse relative
motion and all positions fixed. Give the pair each of the two outward
speeds from the earlier study, 0.0245863 and 0.0547151 Å/fs. Change
kinetic energy outside the six reacting atoms by rescaling the internal
part of the mass-weighted velocities. Project out translation and
rotation first. This preserves total kinetic energy and instantaneous
linear and angular momenta in the chosen local images.

The fast member had a larger D in every GFN1 pair at 20 and 40 fs.
At 20 fs the difference ranged from 0.478 to 0.691 Å. Omitting the
exterior correction changed the difference by at most 0.0147 Å.
This control checks whether changing the exterior to balance energy
could explain the result. It does not rule out longer-range effects.

### A cheap estimate of the difference

Write u for the radial velocity and w for the transverse relative
velocity. With a fixed starting distance and a horizon t, compute

    L(u) = sqrt((D + t u)² + t² |w|²)
    predicted change = L(fast) − L(slow)

This is free flight in Cartesian space. It accounts for rotation of the
line joining the atoms. It uses no fitted stiffness or force calls. The
large contribution from the restoring force partly cancels when we
subtract two launches from the same geometry.

| Mean absolute error at 20 fs (Å) | 15 GFN1 pairs | 3 PBE pairs |
|---|---:|---:|
| Copy the response of the original trial 12 | 0.191 | 0.190 |
| Speed difference × 20 fs | 0.081 | 0.061 |
| Difference of free-flight lengths | 0.041 | 0.041 |
| Free-flight length as an absolute distance | 0.907 | 0.861 |

The last row measures a different quantity and illustrates the danger
of rolling out this approximation. It also has no guarantee on a single
path. The worst GFN1 difference error increased from 0.124 Å for the
speed-only estimate to 0.166 Å for the length difference. A separate
proposal to integrate the original speed response against the offset
in initial acceleration increased mean absolute distance error from
0.158 to 0.350 Å across the 30 GFN1 restarts.

### Test with independent electronic forces

Select the first crossing by archive name for each Si count before
computing either new PBE trajectory. Start each method from the exact
same GFN1 positions and assigned velocities.

| Si count | PBE slow / fast (Å) | PBE increase | GFN1 increase | Free-flight increase |
|---|---:|---:|---:|---:|
| 1 | 2.725 / 3.193 | 0.469 | 0.492 | 0.516 |
| 2 | 2.345 / 2.940 | 0.595 | 0.630 | 0.557 |
| 3 | 2.689 / 3.248 | 0.560 | 0.552 | 0.522 |

Given one slow PBE calculation per geometry, adding the paired GFN1
increase gave **0.022 Å** mean absolute error on the fast PBE endpoint.
Using fast GFN1 directly gave 0.088 Å. This checks the earlier proposal
to transfer a *change* between electronic methods on three more
geometries. It still costs one PBE run and two GFN1 runs for a single
comparison. The free-flight difference needs just the first PBE run
and arithmetic. That saving applies only to a local comparison.

## Direction matters even at identical radial acceleration

At each crossing fix D, u and |w|. Rotate w about the instantaneous
C–Si line. This preserves the initial radial acceleration exactly
for position-dependent forces because

    D'' = e · (a_C − a_Si) + |w|² / D

Here e points from Si to C. The four receiving velocities and the pair
center velocity are unchanged. Correct angular momentum outside the
six atoms by a minimum-norm change in mass coordinates, then rescale
the remaining internal motion to conserve energy. Without this correction
the mean angular contrast changes by at most 0.0011 Å per GFN1 case
at 20 fs.

Choose the transverse direction S that minimizes the sum of the four
squared bond extension rates induced by a unit change of pair velocity
at fixed center velocity. This is the smaller eigenvector of a 2 × 2
Gram matrix of unit bond vectors with mass factors. Orient it toward
the observed motion. Run along S and at ±40° toward its perpendicular
in the transverse plane. These angles describe nuclear velocities after
passage, independent of the electron beam direction.

Two distinct effects can now be measured.

* The **symmetric change** is D along S minus the mean of the tilted
  distances. A large value means tilting either way reduces opening.
* The **directional split** is half the positive-tilt distance minus
  half the negative-tilt distance. A symmetric model misses this effect.

### Why a two-bond constraint helps

Carbon can initially move perpendicular to the plane of its two new
bonds without stretching either to first order, with the receiving
atoms fixed. Let N be that unit normal. Only the projection N · w is
available to this motion. If N is nearly parallel to e, even a large
transverse speed contributes little. At collinearity the plane is
undefined and the diagnostic returns `None`.

For the symmetric change, difference the same free-flight lengths with
|w| replaced by |N · w|. Retaining the full speed along S overestimated
the effect. Mean absolute error on the 15 GFN1 contrasts at 20 fs fell
from 0.124 Å to 0.037 Å with the projection. Predicting no effect gave
0.087 Å. Leaving out each named group in turn gave 0.022–0.042 Å for
the projection. The projection is an exploratory explanation developed
on these cases.

To estimate the directional split, let A contain the gradients of the
four new outer bond lengths in mass-weighted coordinates and p the
gradient of D. Let Δv be half the difference in the two mass-weighted
tilted velocities. The ideal elastic reflection of velocity across the
tangent space gives

    P = I − Aᵀ (A Aᵀ)⁻¹ A
    estimated split = 2 t pᵀ P Δv

The original pᵀΔv vanishes. This limiting calculation allows all six
atoms to move. It uses no force constants and applies no impulse in the
actual simulation. It neglects compliance, force variation and later
impacts. The pair of estimates gives the shifts to add to an aligned
endpoint, minus the symmetric change plus or minus the split.

| State | Symmetric change, GFN1 | PBE | Plane estimate | Split, PBE | Elastic estimate |
|---|---:|---:|---:|---:|---:|
| Isolated Si | −0.033 | 0.003 | 0.018 | −0.021 | 0.031 |
| Two Si | 0.036 | 0.062 | 0.014 | −0.094 | −0.079 |
| Three Si | −0.055 | −0.022 | 0.007 | 0.050 | 0.024 |
| Second isolated Si | 0.163 | 0.216 | 0.229 | 0.080 | 0.068 |

All entries are in Å at 20 fs. The fourth state was chosen because
its normal was nearly perpendicular to the C–Si line. Its GFN1
contrast was known before selecting it. The first three had absolute
direction cosines above 0.92. The fourth had 0.029. The omission of
this selection detail would overstate generalization.

With an aligned PBE endpoint, the two estimates gave 0.035 Å mean
absolute error on eight tilted PBE endpoints, versus 0.095 Å copying
the aligned value and 0.037 Å transferring GFN1 differences. On the
first three states alone the geometric estimate gave 0.043 Å versus
0.055 Å copying the aligned value. It gets the sign of some small
effects wrong. The calculations share nuclear states. They establish
neither statistical independence nor experimental accuracy.

### Where the direction estimate fails

Keep the formula fixed and halve the tilt to 20°. On the original 15
states the mean absolute tilted-distance error fell from 0.040 Å
for copying the aligned endpoint to 0.024 Å. But on the two 3 × 4
sheet states from the original speed study, excluded from angular
development, it **increased** from 0.056 to 0.089 Å. At 40° on those
two states the error increased from 0.120 to 0.167 Å.

The largest error is revealing. At the sampled opening in trial 12, the
40° tilts give a directional split of +0.180 Å. The elastic projection
predicts −0.076 Å. One tilt loses the carbon contact to atom 25 at
7.5 fs, the other loses contact to atom 40 at 12 fs. The aligned case
preserves both through 20 fs. A fixed tangent space assumes the same
four contacts continue to constrain motion. In the original 15 triplets,
24 of 30 tilted paths and eight of 15 aligned paths crossed an outer
cutoff before or at 20 fs. The contact threshold alone cannot establish
bond order or explain all errors. A model continuing beyond such changes
needs to reconsider which atoms are exerting the restoring forces.

## Delay, return and persistence

Continue the 30 speed interventions to 320 fs measured from the original
impulse. Here a return means the first sampled D below 2.057 Å. For the
graph test, permute C and Si in the entire initial adjacency matrix.
Every edge and nonedge must agree under the existing cutoffs. The final
test requires this in all 32 half-femtosecond samples ending at 320 fs.

| Measurement | Slower opening | Faster opening |
|---|---:|---:|
| Time from crossing to central return, median (range), fs | 37.5 (31.5–51.5) | 60 (54–196) |
| Pairs reopening at least once after return | 7/15 | 7/15 |
| Median time to first complete graph, fs | 48.5 | 65.5 |
| Complete graph throughout last 32 samples | 13/15 | 13/15 |
| Intact swapped sites after endpoint minimization | 15/15 | 15/15 |

Every slow member returned before every fast member. In three pairs
the fast member nevertheless acquired the *whole* graph first.
The same two geometries in both groups missed the final persistence
test. The time ordering survived the intervention much more clearly
than a difference in final structure. This sample has no negative
minimized endpoint with which to test a product classifier.

For the 15 original paths, the full graph held over 32 samples in 1,
7, 8, 7 and 13 paths at 160, 200, 240, 280 and 320 fs respectively.
Nine reopened after central return. Independently minimizing copies
at both 160 and 320 fs gave the intact swapped assignment on all 15
paths at both times. Some atoms moved as much as 1.45 Å during the
160 fs minimizations. Minimization can remove a barrier-crossing
velocity or guide an atom to a new neighbor. These minima cannot
certify persistence on a moving sheet.

At 5 fs the aligned GFN1 pair retained on average 0.427 eV more relative
kinetic energy than the two 40° tilts. At 20 fs it retained 0.098 eV
less. The mean symmetric distance change at 20 fs was 0.0665 Å. On
the Verlet grid, 0.0347 Å came from projected relative acceleration
and 0.0318 Å from turning of the pair axis, using the
[discrete decomposition](recoil-phase.md#a-radial-velocity-test-after-both-new-contacts-form).
These are signatures of redistribution. They do not identify a particular
phonon or demonstrate irreversible damping. Kinetic energy outside
the relative motion includes translation of the pair itself.

## Transfer to larger sheets

Prepare six 4 × 4 sheets with 64 atoms, carbon 39 and Si 40. The Si site
sets are {40}, {40, 27}, {40, 26}, {40, 26, 22}, {40, 41} and {40, 56}.
Start Si 0.7 Å above the plane and minimize to 0.001 eV/Å. All six
initial graphs and site assignments remained intact. All unforced
controls retained their assignments on relaxation. Two prescribed
recoil panels use nuclei initially at rest.

* Give carbon 39 a +z impulse of 14.5, 16 or 17.5 eV and follow for
  320 fs. On {40, 56} all three left the supported slab height at
  142, 98 and 82 fs respectively. Exclude these from endpoint tests.
* On the first four sheets rotate the earlier 15.2851 eV carbon impulse
  about +z in 45° increments, beginning toward Si 40. Follow all 32 to
  160 fs. Azimuth describes nuclear recoil. The beam assumption stays
  fixed at normal incidence.

**None of these 50 launches supplied a qualifying 2.48 Å crossing**
in the observed interval. Applying the formulas at an earlier stage
gave poor results. On five +z states at the first four new contacts
without old ones, the speed-difference error grew to 0.208 Å for the
free-flight estimate. The angular estimate gave 0.166 Å error versus
0.144 Å copying the aligned endpoint. The early states include both
inward and outward motion, at distances from 1.775 to 2.727 Å.

### A less restrictive test for candidate products

The [previous quench study](recoil-stabilization.md#can-a-geometry-optimization-anticipate-later-capture)
suggested looking for carbon touching both destination atoms *at the
same sampled instant*. Test this against the exact swapped assignment
after relaxing the endpoint. For all rules, examine only the first
160 fs of dynamics. Counts are hits / false alarms for that assignment.

| Screen | +z, 4 swapped of 15 at 320 fs | Oblique, 5 swapped of 32 at 160 fs |
|---|---:|---:|
| Either destination touched | 4 / 5 | 5 / 8 |
| Both carbon destinations simultaneously | 4 / 1 | 5 / 0 |
| Four new contacts with old ones absent | 3 / 1 | 5 / 0 |
| Complete graph visited | 2 / 0 | 5 / 0 |
| Complete graph held over last 32 samples | 1 / 0 | 4 / 0 |

All 47 relaxations converged. Three +z and ten oblique minima had the
original site assignment. Eight +z and 17 oblique minima failed the
intact lattice test. Count them as lacking that precise swapped product,
without inferring the type or cause of damage. The oblique cases compare
a diagnostic with minimization at the same endpoint. The +z panel tests
an additional 160 fs of motion. Cutting the screen to 120 fs missed two
of four +z products. The false alarm occurred at 17.5 eV on isolated Si.
The rule gives a candidate list for expensive verification, with no
proven bound on omissions in new preparations.

```python
from atomfab_gym.simulation.recoil_contacts import exchange_contacts

contacts = exchange_contacts(study.lattice, study.species, study.structure.graph,
                             carbon, X)
candidates = [record.silicon for record in contacts if record.carbon_pair > 0]
```

A practical decomposition is to predict approach, screen for both
receiving contacts, and follow central return and subsequent recrossing
separately. Use a matched response only on a tested stage. Preserve the
whole event verifier and defer unsupported cases. No rate follows from
counting these selected perturbations.

## Electronic and numerical checks

The same three original 160 fs snapshots used for the one-, two- and
three-Si comparisons were independently minimized with GPAW PBE.
All three returned the exact swapped graph and intact site assignment.
The optimizations took 73, 59 and 60 LBFGS steps respectively. Maximum
forces fell below 0.019 eV/Å. This is evidence for an accessible minimum
under another electronic approximation. These calculations start from
GFN1 snapshots, so they cannot independently establish that a PBE
trajectory would reach that minimum from the initial collision.

The calculations use 0.5 fs velocity Verlet, periodicity in the sheet,
20 Å cell height, 300 K electronic occupations and the original masses.
Use ASE 3.30.0 with tblite 0.8.0 for GFN1-xTB, and GPAW 26.7.0 with
PBE, LCAO DZP, Γ and a 0.2 Å grid setting for independent forces.
Endpoint relaxations use LBFGS with 0.02 eV/Å tolerance, tightened to
0.01 eV/Å after the speed interventions. This study does not test
convergence with cell size, basis, spin or k mesh. The larger cells also
differ in preparation, so their results do not isolate a size effect.

Check positions, velocities, forces and kinetic energy against both
Verlet updates separately for each recorded segment. All 18 PBE runs
through 20 fs stayed within 0.0152 eV of initial total energy. The
30 long GFN1 continuations restarted 60 fs after the crossing. A fresh
electronic solve at the same positions and velocities produced small
differences from the last force of the preceding segment. Retain both
forces, as in the existing verifier. The largest difference was
0.000846 eV/Å or less, with a potential energy jump below 0.0000002 eV.
The largest absolute total energy excursion from the start of any of
these 30 runs was below 0.032 eV.

Repeat both speeds without a restart on the one-Si state with the
largest force discontinuity, the two-Si PBE comparison state and the
three-Si state with the longest delay. All six matched the restarted
first return, reopening count, first complete graph and number of
matching final frames. The maximum position deviation was below
0.0000034 Å. This includes the 196 fs return.

## Scope and replication

[Susi and colleagues](https://arxiv.org/pdf/1407.4274) observed silicon
jumps under a 60 keV electron beam and used atomistic calculations to
study the transient carbon motion. The observations cannot identify
the later nuclear velocities used here. The prepared paths are selected
and correlated. Neither a binomial rate estimate nor a claim about a
beam setting is supported. The errors above quantify discrepancies on
specified pairs. Predictive uncertainty on unseen thermal preparations,
alternative reconstructions and competing damage remains unknown.

Extract `bridgeforce-RkTX0WMW-full.tar.gz` from the local research
artifacts directory and run `bash run.sh` inside the extracted copy.
The archive contains all new traces, prepared inputs, the 17 qualifying
histories, prior screen results, analysis code, numerical checks,
checksums and the summary figure `bridge.png`. The replay uses stored
electronic calculations and writes new analysis tables. The archive
README describes how to recompute the electronic steps.

The [capture study](recoil-capture.md) follows the extra contacts in the
17.5 eV false alarm with independent electronic forces and tests the
arrival rules on new sheets.
