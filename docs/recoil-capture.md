# Does the new bond network survive?

**Offline study `capture-HGiMTY8G`.** A carbon can arrive at the correct
site and still have the wrong neighbors. It can also acquire both intended
neighbors during relaxation without ever having both contacts in the
preceding 320 fs. This matters for an event simulator. An arrival test can
suggest a product for verification. Using it as a gate on the probability
of exchange would discard competing routes.

This study follows [the opening of the central pair](recoil-opening.md).
Atom numbers here are persistent zero-based identities. A contact means
a distance below the existing species-dependent cutoff. A complete
graph match checks every required and every forbidden edge. A relaxed
product, a transient graph and a verified event are different observables.

## A case where the site assignment looks right

In the earlier 64-atom isolated-Si case 3, give C39 a prescribed 17.5 eV
impulse along +z. The GFN1-xTB minimum obtained from the 320 fs frame puts
C39 and Si40 at each other's original sites. Two extra contacts persist,
C39–C24 and Si40–C23. At the minimum the corresponding electronic bond
orders returned by tblite are 0.761 and 0.862, compared with 0.531 for
C39–C23. Dropping the extras simply because the sites look swapped
would lose electronic information. These numbers are model outputs.
They cannot establish chemical stability or justify a universal cutoff.

From identical positions and velocities at 120 fs, independently
integrate 20 fs with GPAW PBE. Both calculations briefly have both extra
contacts together with the intended C39–C23 and C39–C41 contacts. At
140 fs the C39–C24 separation is 1.616 Å under GFN1 and 1.868 Å under
PBE. Its radial velocity is −0.005 and +0.022 Å/fs respectively.

In a further 40 fs PBE segment the extra contacts first disappear at
143 and 149 fs. C39–C23 also opens for 23 sampled frames. The complete
swapped graph matches 24 of the final 32 frames, compared with zero in
the GFN1 parent. **This is insufficient evidence for sustained exchange.**
A new electronic solve at the segment boundary changes the maximum
atomic force by 0.0281 eV/Å, above the library's 0.02 eV/Å restart limit.
The combined energy excursion is 0.0427 eV. Keep the two segments as
a sensitivity test only.

### Test the momentum explanation

Restart GFN1 at 140 fs and run to 320 fs. The unchanged restart retained
the two extras in its relaxed endpoint. Substituting the PBE nuclear
state changed the GFN1 energy by −1.59 eV. This continuation ended in the
swapped graph, retained throughout the last 32 samples and after
minimization.

Test five additional substitutions, each followed by rescaling the
velocities relative to the center of mass to match the original GFN1
energy and linear momentum. Use positions alone, velocities alone, both,
the radial component of the C39–C24 velocity difference, and its
complement. All five also yielded the swapped graph. Both the radial
change and the remainder could divert the trajectory. These tests
cannot identify one necessary component, and rescaling couples the
atoms. Angular momentum was not constrained. The tests do not assign
any probability to these perturbations.

### Change the force provider and the optimizer

Apply PBE relaxation independently to six selected configurations.
Use unconstrained LBFGS with a 0.02 eV/Å tolerance and 150 steps.

| Starting configuration | Steps | PBE result |
|---|---:|---|
| 17.5 eV isolated, GFN1 minimum | 150 | Unconverged, maximum force 0.479 eV/Å |
| Same shot, unminimized 320 fs coordinates | 116 | Exact swapped graph |
| 16 eV isolated, GFN1 minimum | 46 | Exact swapped graph |
| 14.5 eV isolated, GFN1 minimum | 70 | C39 has two contacts, Si40 four |
| 14.5 eV with second Si at 27 | 87 | C39 has four contacts, Si40 five |
| 14.5 eV with adjacent Si41 | 48 | The two centers retain three contacts each after a partial switch |

The first optimization repeatedly visits lower energies and then steps
back up. A BFGS line search from the same coordinates converged in
128 steps to the exact swapped graph, with a maximum force of 0.0153
eV/Å. Both initializations therefore admit the same product. The
unconverged optimizer does not establish a second basin. Neither
optimization is a dynamical exchange test.

At five selected geometries, tighten the SCF tolerance, seed a local
moment of +2 μB on C39 or opposite moments on C39 and Si40, and
separately change the wave-vector grid. Both moment seeds return to
near-zero net magnetization. Changing Γ to 2 × 2 × 1 gives maximum atomic
force differences of 0.317–0.400 eV/Å from the original Γ calculations.
The reference is sensitive to Brillouin-zone sampling. No basis,
cell-size or magnetic ground-state convergence is claimed.

### One electronic correction has a short useful lifetime

Take four 20 fs PBE segments starting from GFN1 states in cases 3, 2, 15
and 19 at 120, 88, 122 and 168 fs. The latter two include three Si and an
initial Si–Si edge respectively. Try adding half the initial difference
in accelerations times elapsed time squared to the GFN1 coordinates.
Measure mean absolute length error in Å over C39 to 23, 41, 24 and 40,
and Si40 to 23, 38 and 56.

| Case | GFN1 at 5 fs | Corrected at 5 fs | GFN1 at 20 fs | Corrected at 20 fs |
|---|---:|---:|---:|---:|
| 3 | .0115 | .0019 | .0893 | .1058 |
| 2 | .0075 | .0030 | .0275 | .1924 |
| 15 | .0054 | .0015 | .0328 | .1038 |
| 19 | .0194 | .0058 | .0857 | .3485 |

All four first segments pass both velocity-Verlet updates and have
energy excursions below 0.025 eV. The correction improves every short
estimate and worsens every long estimate. It cannot be reused as a
constant bias across the reattachment stage.

## Which local descriptions transfer?

Use GFN1 trajectories sampled every 4 fs and predict the entire graph
obtained by minimizing their endpoints. For the electronic heuristic
average the reported bond orders over the final five available frames
through 160 fs and test each pair against 0.5. For the force-weighted
estimate choose nonnegative weights of sum one minimizing the norm of
the weighted mean force, then analyze the weighted mean geometry.
The local variant uses the six reacting atoms in the force objective.
These are exploratory comparisons. See also the related use of
[bond-order histories](https://pubmed.ncbi.nlm.nih.gov/32003992/).

| Exact graph predictions at 160 fs | 64 sites, +z | 64 sites, oblique | Older 48-site paths |
|---|---:|---:|---:|
| Number of paths | 15 | 32 | 49 |
| Last snapshot | 5 | 19 | 20 |
| Whole-sheet force weighting | 6 | 20 | 19 |
| Local force weighting | 5 | 18 | 20 |
| Mean electronic order | 8 | 20 | 26 |

The oblique trajectories end at 160 fs, the others at 320 fs. Even at
the relaxed endpoint, thresholding the electronic values disagrees
with the geometric definition on five of the 47 larger-sheet cases.
Independent recalculation of the sampled GFN1 forces differs from the
stored trajectories by at most 0.0018 eV/Å per atom.

For a simpler model keep the central edge, assign each of the four
outer neighbors to one center and hold all other edges fixed. This can
represent 35 of the 47 larger-sheet and 38 of the 49 older products.
Across these 96 cases Si always gains at least as many opposite-side
contacts as carbon. The following new calculation falsifies that pattern.

### Prospective 60-site test

Prepare a 5 × 3 sheet with Si at 28, then paired with 18, then paired
with 29, then with 30 and 19. The fourth relaxation changed the initial
structure and is ineligible. On the first three, kick C27 at 0, 14.5,
16 and 17.5 eV. All 12 completed 320 fs and minimization. Three are
zero-impulse controls.

At 160 fs, if carbon has touched a receiving neighbor, assign each
outer neighbor by its mean distance to the two centers over 144–160 fs.
Otherwise predict the original graph. This gives 6/12 correct, including
all three controls. Copying the latest graph also gives 6/12. Checking
stable preferences, majority contacts, unchanged exterior and predicted
Si coordination of three or four retains seven cases and still makes
one error.

* At 14.5 eV with Si28 alone, the first receiving contact appears at
  220.5 fs. A 160 fs screen misses the partial switch.
* With adjacent Si29 at 14.5 eV, the minimized Si28 has no contacts.
  C27 gains a contact to Si29 and a new edge forms between 15 and 29.
  The four-neighbor model omits both central rupture and exterior edits.
* With adjacent Si29 at 16 eV the relaxed graph and sites match the swap.
  C27 never simultaneously contacts both receiving neighbors during the
  320 fs parent. At 17.5 eV that simultaneous contact appears at 167.5 fs
  and the relaxed product still fails the intact graph test.

Separately apply the rule to 28 older PBE trajectories, using a 120 fs
prefix. If multiple Si partners compete choose the one with the largest
maximum single receiving-contact clearance. Score the graph against
every sample of the final 16 fs. Only 17 had any single graph throughout
that window. The rule matches 15, compared with 12 from the last snapshot.
It also increases the sum of per-path mean edge errors from 26.8 to 56.6.
On the ejection subset alone, assuming an intact exterior increases
that sum from 2.8 to 26.8. These are retrospective graph checks, independent of
the original event labels.

## Reproduction and limits

All new integrations use 0.5 fs steps. The 60- and 64-site systems have
periodic in-plane boundaries, 20 Å cell height and 300 K electronic
occupations. Use ASE 3.30.0, tblite 0.8.0 GFN1-xTB and GPAW 26.7.0
PBE LCAO DZP at Γ with a 0.2 Å grid setting. The calculations start from
prescribed impulses or selected nuclear states. Experimental observations
of [60 keV Si jumps](https://arxiv.org/abs/1407.4274) provide no labels
for the intermediate momenta in these tests.

Extract the local research archive `capture-HGiMTY8G-full.tar.gz` and
run `bash run.sh` in its directory. The replay checks stored calculations
and regenerates the scores. For the separate probability test on new
electron impacts see [reaction networks](reaction-networks.md).
