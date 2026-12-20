# Can bond changes tell us when to run a quantum calculation?

**Decision.** Keep the electronic dynamics as the reference. Updating a
short-range network whenever contacts change missed all five verified
GFN1-xTB exchanges in 108 independent impacts on three unseen sheets.
Even the *true* contact graph can stay fixed while the discrepancy in
mechanical work grows. The expensive part that can safely be skipped
is a second observation window when the existing verifier has already
ruled out every resolved outcome.

There is a separate positive result. Twelve unresolved shots on one
sheet relaxed into two competing ring reconstructions. Selected examples
of both survived independent PBE relaxation. Keeping atom identities
and the complete bond graph exposes a channel lost in the coarse
exchange/damage labels.

This is offline study `rewire-zdFWaUtK`. The [capture study](recoil-capture.md)
explains why first passage, momentum redistribution and a stable product
need separate tests. No candidate here supplies a new Gym transition law.

## Independent irradiation test

Prepare four periodic 5 × 3 sheets with 60 sites, 1.42 Å nominal bonds,
20 Å cell height and stationary nuclei. Use 300 K electronic occupations,
ASE 3.30.0, tblite 0.8.0 GFN1-xTB and a 0.5 fs integration step. The
initial Si displacement is +0.7 Å except Si14 on C at −0.7 Å.
Require a registered substitutional sheet and maximum force ≤0.001 eV/Å
after at most 400 LBFGS steps. The order of the rows matters.

| Sheet | Si atom IDs | Seed | Preparation |
|---|---|---:|---|
| A | 28, 38 | 883013 | Both positive heights |
| B | 28, 29, 46 | 883014 | Rejected before sampling, graph lost and maximum force 0.326 eV/Å |
| C | 28, 14 | 883015 | Both negative after relaxation, with C15 shared |
| D | 28, 11, 43 | 883016 | Dispersed triplet, all positive |

A and B were the initial test. C and D were added while investigating
preparation of B, before seeing the randomized outcome labels. All three
eligible zero-impulse controls passed. There are no rates for B.

Apply the existing screened elastic sampler to **carbon 27 only** at
80 keV and normal +z incidence. Split the retained region θ ≥ 75° at
sin²(θ/2) = 0.75 and 0.97. For each sheet draw 12 independent scattering
events per band, with uniform azimuth and uniform cumulative cross section
inside each band. Pair all methods on those identical impulses. Band
masses are 126.99545, 25.17515 and 2.45018 barns. The upper band accounts
for only 1.585% of the retained scattering.

Use the unmodified force-free holds of 16 fs ending at 160 fs and, when
required, 320 fs. Keep the energy, image, topology, agreement and
relaxation checks, including the 0.02 eV/Å product limit. A first-window
return can finish at 160 fs. Unresolved samples retain their weight.

| Sheet | Verified exchanges by band | Damage | No change | Unresolved |
|---|---|---|---|---|
| A | 0, 0, 3 | 3, 1, 0 | 4, 2, 0 | 5, 9, 9 |
| C | 0, 0, 0 | 0, 0, 0 | 9, 0, 0 | 3, 12, 12 |
| D | 0, 0, 2 | 0, 0, 0 | 11, 4, 0 | 1, 8, 10 |

Weight each band's empirical frequencies by its mass and divide by
154.62077 barns. All entries below are percentages conditional on this
nucleus and angular cut. There were no verified buckling inversions.

| Sheet | Exchange | Damage | No change | Unresolved | 95% interval, verified exchange | Allow arbitrary unresolved products |
|---|---:|---:|---:|---:|---:|---:|
| A | 0.396 | 21.890 | 30.091 | 47.622 | 0.029–43.39 | 0.029–86.19 |
| C | 0 | 0 | 61.600 | 38.400 | 0–42.94 | 0–76.43 |
| D | 0.264 | 0 | 80.716 | 19.020 | 0.007–43.27 | 0.007–62.00 |

The last two columns use the library's conservative simultaneous binomial
bounds over channels and bands on each sheet separately. The corresponding
verified exchange estimates are 0.613, 0 and 0.408 barns. The small
samples leave rare events in the large low-angle band poorly constrained.
These are model-conditional observations. A cross section needs fluence
to become an expected count. Absolute experimental rates would also need
a validated beam model, competing channels, thermal states, other nuclei
and control of the excluded angular region.

## Two distinct closed reconstructions

This analysis was prompted by the outcomes. In 20 trials the verifier
reported `bond loss did not survive relaxation`. The check for damage
requires an originally lost pair still missing **and** undercoordination
at one of its ends. The message alone cannot tell whether the original
pair reformed. Inspect every contact in the final graph.

On A, all 12 such trials kept all 60 atoms threefold coordinated. The
C27–Si28 edge remained. Two edges broke and two formed in each product.
Count faces by cyclic order around each nucleus in the projected sheet,
checking simple loops, zero periodic winding and Euler's relation for a
torus. The initial sheet and full exchange each have 30 hexagons. Both
new networks have **two pentagons, 26 hexagons and two heptagons**.

| Lost pairs | Gained pairs | Minima | Same graph throughout both holds | GFN1 ΔE (eV) | PBE ΔE (eV) |
|---|---|---:|---:|---:|---:|
| 15–28, 27–40 | 15–27, 28–40 | 4 | 2 | +1.688 | +2.433 |
| 26–27, 28–29 | 26–28, 27–29 | 8 | 4 | +1.092 | +1.743 |
| Union of both edits | Union of both gains | 3 verified exchanges | 3 | −1.220 | −1.173 |

The union gives the graph of the reciprocal swap. This identity provides
a small set of candidate networks. It says nothing about the order of
edits, their independence or whether the two partial products are on
the exchange path. All 12 match the final 32 frames and the relaxed
product. Only six match all 64 hold frames. On D, the other eight cases
with the same message had coordination changes and none passed that
two-edge test. Repeating the text search on four older GFN1 libraries
found 16 cases out of 144. Those records lack the full graphs required
for this check.

Across the 12 minima the lowest electronic bond order of an added pair
was 0.939 and the largest on a lost pair was 0.356 in fresh GFN1 solves.
These are supporting measurements, without a new classification cutoff.
For energy comparisons take the first occurrence of each topology on A
(trials 1, 2 and 24) and the prepared sheet. Relax the same geometries
independently with GPAW 26.7.0, PBE, LCAO DZP, Γ, 0.2 Å grid setting and
300 K occupations. All four retain the graph and converge below 0.02 eV/Å.
Energies are relative to each method's own relaxed starting sheet.
They give neither barriers nor branching ratios. Small forces do not
prove positive curvature or long-term stability.

In a **retrospective** diagnostic count only a two-edge switch that
retains every degree and agrees across both complete holds and the
converged minimum in the bond-damage branch. The six examples on A
give 29.56 barns (two, four and zero by band). A nominal 95% stratified
binomial interval is 3.30–88.05 barns with a Bonferroni split over three
bands. This exploratory interval ignores selection of the diagnostic.
The dynamic network identified five of those six with the correct
edges and no additional calls of this kind, giving 27.46 barns.
The fixed list also hit five, with one additional call and 38.04 barns.
There are zero positive examples on C or D for testing transfer.
All six reference marks remain unresolved in the primary estimates.

This is a Stone–Wales-like topology. [Experimental work on Si in
graphene](https://doi.org/10.1021/acs.nanolett.8b02406) reported a
neighboring C–C rotation under different irradiation conditions.
The observed [Si jumps at 60 keV](https://arxiv.org/abs/1407.4274)
also involve different preparations. Neither measurement calibrates
these 80 keV simulations.

## Which quantum information was missing?

Use the earlier 274-coefficient mechanical energy with unit ridge from
54 older 48-site GFN1 paths. No test trajectory enters the fit. Its
directional, coordination and angular terms include derivatives of
the smooth contact weights. Eligible pairs extend 1.43 Å beyond reference
lengths of 1.42, 1.78 and 2.35 Å for C–C, C–Si and Si–Si respectively.
Eligibility differs from the geometric cutoffs used for reporting bonds.

* F freezes eligible pairs at preparation. Within that list interactions
  still vary and can switch off. D rebuilds the list at each step.
* P gives D one electronic gradient from preparation using the earlier
  one-point weighting. E matches the initial residual using minimum-norm
  internal tensions. For E each energy correction is a calibrated tension
  times the change in edge length times its smooth cutoff. Its anchored
  atom identities limit its use after permutation. E is exploratory.
* For the online test, recompute P or the tension correction at each
  sampled change of the complete contact graph. Discard the old correction
  and preserve positions and momenta. Offset the energy by a constant to
  maintain continuity. Such a reset can still introduce work errors.

For each preparation take the first independent draw of each band and
the control. Measure the 160 fs electronic energy excursion at query
nodes. Also test whether all contacts agree with direct GFN1 at every
sample of the last 16 fs. These are first-window diagnostics only.

| Method on nine impacts | Electronic queries | Within 0.1 eV | Exact graph histories | Summed worker seconds |
|---|---:|---:|---:|---:|
| Direct GFN1 through 160 fs | 2,889 | 9 | 9 | 1,893.7 |
| Rebuild P on contact changes | 101 | 0 | 4 | 81.8 |
| Rebuild P uniformly, matched count | 101 | 0 | 5 | 84.0 |
| Rebuild tensions on changes | 135 | 0 | 2 | 118.6 |
| Symmetric residual impulses at predicted changes | 109 | 0 | 1 | 102.2 |
| Uniform symmetric impulses, matched count | 109 | 0 | 3 | 104.1 |
| Symmetric impulses every 2.5 fs | 585 | 9 | 7 | 455.9 |
| Same grid plus predicted changes | 654 | 9 | 7 | 511.2 |

The matched online grid uses the other run's count. Its timing excludes
that run. Residual schedules use a fixed pilot before propagation,
charging the D pilot where needed. Split the electronic minus mechanical
force into symmetric half impulses around 0.5 fs internal Verlet steps,
following the principle of [multiple time step dynamics](https://pubmed.ncbi.nlm.nih.gov/24588157/).
Node checks cannot bound the energy between queries. The uniform 2.5 fs
grid remains a useful baseline for testing proposals. Adding bond
triggers cost more and yielded no additional exact histories.

All three unforced trajectories passed the electronic energy test after
the tension rebuild. All nine irradiated ones failed, with 0.81–61.37 eV
excursions. The P rebuilds failed even at rest, with 0.21–0.31 eV of
electronic drift despite at most 0.0001 eV drift in the internally
shifted energy. Continuity of the latter is a poor diagnostic.

### A failure even with perfect knowledge of when bonds change

Give the network the true reference path and every true contact change.
For each uninterrupted visit to one graph let r be electronic minus
mechanical potential energy on the same frames. Even with hindsight
the best constant offset has maximum error (max r − min r)/2. Record
the worst visit per shot. Allow a fresh tension fit to the true first
force of *every* visit as a second test.

| Median worst discrepancy, eV | A | C | D | 12 older PBE paths |
|---|---:|---:|---:|---:|
| D plus ideal offsets | 0.398 | 0.379 | 0.308 | 0.604 |
| Refreshed tensions plus ideal offsets | 1.014 | 0.483 | 0.596 | 0.754 |

Both values exceed 0.1 eV on every one of the 108 GFN1 and 12 PBE
paths, using the available prefix up to 160 fs. For D alone the median
minimum numbers of pieces needed for a 0.1 eV offset approximation were
30.5, 22 and 25 on A, C and D, versus 16, 8 and 13 graph visits.
This lower bound applies to constant shifts along these paths. It cannot
set a universal minimum number of electronic calculations.

At 35 of the 108 impacts the available edge directions at C27 lose
rank at some point. A component of the residual force outside their
span cannot be supplied by any choice of radial tensions on those edges.
The largest missing component is 1.12 eV/Å. C27 never loses *all*
interactions on these sheets. Four of 12 historical PBE paths do lose
all support, for up to 81 fs, with up to 2.51 eV/Å still acting. All
four original outcomes are unresolved. Longer-range interactions could
address that specific defect. A rank loss cannot explain all failures,
particularly on C where every sampled frame retains rank three.

**Independent force-provider check.** From the GFN1 states at 140 fs
of the first upper-band shot on each sheet, integrate 20 fs with PBE
under the conditions above. Kinetic energies and both Verlet updates
were replayed. Energy excursions were 0.013, 0.009 and 0.012 eV.
GFN1 matched the PBE contact graph on 32, 32 and 6 of the last 32
frames. Launching D at that same state gave 17, 29 and 5. One tension
fit to the PBE force gave 32, 32 and 30. This short-range improvement
does not survive the full online consistency tests. These are local
continuations of selected trajectories. They cannot validate absolute
transition rates. On the older 12 full PBE records, six were unresolved.
Of the six resolved D reproduced three, abstained twice and called
damage on one return. The P variant also failed one unforced control.

## Does a cheap network reduce probability error per unit cost?

In order A, C, D the measured times for the 36-shot reference panels,
including preparation and control, were 16,149, 13,900 and 11,390
single-worker seconds. The failed preparation cost another 309 seconds.
The independent PBE sensitivity checks used 11.71 allocated CPU-hours.
These are summed costs on the study hardware. Offline fitting of older
electronic paths, storage and scheduler latency are separate.

| Forecast | Propagation including controls (s) | Correct / wrong / abstained among 39 resolved | Mean five-mark total variation |
|---|---:|---:|---:|
| Fixed eligible pairs | 50.5 | 22 / 4 / 13 | 0.116 |
| Changing pairs | 51.8 | 21 / 4 / 14 | 0.137 |
| One initial gradient | 52.2 | 21 / 4 / 14 | 0.168 |
| Internal tensions | 63.3 | 15 / 6 / 18 | 0.383 |
| Pooled older GFN1 frequencies | — | No paired forecasts | 0.237 |

All network forecasts require the 207 seconds of successful electronic
preparations. Times include requested endpoint optimizations. Total
variation is half the sum of absolute probability errors, keeping
unresolved as a fifth mark and averaging the three sheets equally.
On these samples all four models declined all five actual exchanges.
Matching the abundance of unresolved cases contributes little evidence
for distinguishing the other channels.

As an alternative, form six disjoint pairs per band by minimizing summed
squared distance between the complete contact histories, averaged over
ten 16 fs bins. Audit one random draw per pair. Each member retains a
one-half inclusion chance. Sum the exact conditional variances over
the pair choices, add the estimated full-pool sampling variance, and
multiply by expected cost, including the screen. Relative efficiency
(full cost × variance divided by proposed cost × variance) for the
dynamic pairing was 1.015, 0.872 and 1.025. A fixed half-strength
residual correction gave 1.200, 0.918 and 1.456. The latter uses
uniform samples of six from each twelve with the full-pool mean
forecast added back at half weight. Neither improved all three cases.

### Exact savings for a restricted question

With `RecoilStudy.verify(..., outcomes_only=True)`, a first-window label
incapable of yielding a resolved product stops as unresolved. A second
window must either disagree, failing verification, or preserve that same
unacceptable label. All trials still contribute. Keep default operation
for late pathways, mechanism studies and the full diagnostic record.

On rechecking all 108 impacts this skipped 37 second windows, preserving
every mark and the reported bounds. The stored timing records imply
7,562 worker seconds and 11,840 of 63,544 impact and relaxation calls
could be saved. The shortened traces have different durations, digests
and diagnostic reasons. These savings apply to the original five marks
only. They cannot address the physical meaning of the unresolved mass.

## Reproduction

Extract the local research archive `rewire-zdFWaUtK-full.tar.gz` and
run `bash run.sh` in the extracted directory. The archive includes
the complete electronic records, matched proposals, plans, held-graph
tables, clocks and cost records, plus `comparison.png` and `rings.png`.
`contact_blocks` and `radial_force_gap` in
`atomfab_gym.simulation.recoil_contacts` calculate the fixed pilot
schedule and the force projection diagnostic. The follow-up
[adaptive sampling study](adaptive-sampling.md) tests how to spend a
limited quantum budget on new arrangements.
