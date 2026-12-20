# What can transfer between silicon arrangements?

A beam command depends on three separate maps. Scattering defines the
distribution of post-impact momenta. The electrons determine how the
sheet responds to a disturbance. Observation of the ensuing dynamics
determines the distribution of verified products. Test transfer at
each level. In particular, a good predictor of electronic work for a
specified motion can still fail to predict whether that motion occurs.

This is an offline investigation. All calculations retain the original
normal-incidence beam and the original verification rules. None of the
forecasts below enters the event library.

## First test whether archived gradients are enough

One electronic calculation gives force vectors for every nucleus. Can
we compress this information from different sheets into a single energy
function, then discard the trajectories? In the spirit of
[quadratic atomic energy models](https://arxiv.org/abs/1711.11131),
use smooth radial functions, angular moments through degree three and
products of low-order moments. Sum site energies. There are 1,348
coefficients, no site IDs, and no prescribed chemical connectivity.
Fit the gradients, energy differences since launch and one-femtosecond
gradient changes on 8,472 frames from 180 earlier GFN1 impacts.
The latter term tests transfer of how the force changes when the sheet
moves. Direct directional derivatives and reverse contraction agree
with numerical differences to within $5\times10^{-8}$ in the test cases.

Hold out six GFN1 panels on five different preparations, including new
impulses on the same C preparation in two panels. The fit uses three
60-site and two 48-site arrangements. Evaluation uses 48-site sheets
with different Si site sets. The distance between two Si atoms can match
a training example. This is retrospective, with the design fixed before
fitting. For an independent electronic comparison use the four earlier
PBE panels with three paired impulses each. Keep PBE forces out of the fit.

| Mean of panel RMS errors | GFN1 force | GFN1 work | PBE force | PBE work |
|---|---:|---:|---:|---:|
| Linear moments | 0.434 | 1.244 | 0.524 | 1.303 |
| Quadratic moments | 0.341 | 0.762 | 0.576 | 0.928 |
| Quadratic plus force changes | 0.344 | 0.827 | 0.579 | 0.951 |

Forces are per Cartesian component in eV/Å, work in eV. Evaluate
on the actual electronic states every 12 fs. Next let the last model
propagate freely. Use the original input vectors, Verlet steps,
unforced controls, energy and image checks, both holds when required,
and relaxation on the proposed energy. Count failed checks as unresolved.

* On 168 GFN1 impacts there were 75 resolved references. The model got
  35 right, 12 wrong and left 28 unresolved. It missed the sole verified
  exchange. All six control panels passed.
* On 12 PBE impacts, six references were resolved. The model got one
  right, two wrong and left three unresolved. It failed the three-Si
  control, so all proposals there are unresolved.
* Integrate the five marks within each panel using the original cross
  sections, conditioning on sampled bands and weighting addressed
  carbons equally. Mean total variation from observed frequencies was
  0.283 for GFN1 and 0.657 for PBE. Simply pooling the earlier GFN1
  outcomes by angular band scored 0.202 and 0.342. These are small
  finite samples, especially the three common directions across PBE
  sheets. No absolute experimental accuracy follows.
* On GFN1 the summed stratified sampling variance estimate across
  marks and panels was 0.197. Even granting a known proposal mean,
  correcting with half or all of its paired fluctuation raised this
  to 0.259 or 0.507. No variance reduction is established.
* The GFN1 test propagations including controls took 40,943 summed
  worker seconds. Proposals took 129 seconds and fitting took another
  93 seconds. The original training trajectories cost 60,680 seconds.
  The roughly 318-fold marginal speed advantage disappears if we must
  acquire all training data for just this test. None of these times
  includes electronic preparation.

Reject this constitutive law for rates. The differentiable energy and
small test derivative errors provided no guarantee about the dynamics.

## Intervene on the material itself

Borrow the [double-mutant cycle](https://journals.plos.org/ploscompbiol/article?id=10.1371%2Fjournal.pcbi.1004771)
from molecular biophysics. Hold one Si at site 31 and strike C30.
Switch three other sites from C to Si, singly and jointly. Their bit
values are 1 for Si29, 2 for Si22 and 4 for Si11, respectively one,
four and seven bonds from C30. Mask 5 contains Si31, Si29 and Si11.
A simple proposed transfer law for any response Y is

$$
Y_{i+j} = Y_i + Y_j - Y_0 .
$$

If it worked, one reference and one measurement per possible substitution
would handle exponentially many combinations. The residual is a mixed
finite difference. Distinguish its value for a single impact from its
expectation under the physical incoming measure.

Use cold GFN1-xTB in a periodic 48-site sheet at nominal bond spacing
1.42 Å, 64 Å cell height, 300 K electronic occupations and the original
0.5 fs Verlet protocol. Start Si atoms 0.7 Å above the ideal sheet and
minimize each preparation independently. Mask 7 converged in force and
retained the original bond graph, but atoms 30 and 41 failed unique
site registration. Keep this failure. There is no third-order result.

For every eligible preparation acquire one unforced control and the
same ten 80 keV elastic impulses at C30. Draw six, two and two in
the bands cut at 75° CM and at $x=0.75,0.97$ for
$x=\sin^2(\theta_{CM}/2)$, seed 837461. Match the actual velocity
vectors across masks. All controls passed. Each row below is in draw
order with R for verified return, D for verified damage and ? for
unresolved. Neither exchange nor inversion was verified.

| Mask | Lower | Middle | Upper | Return | Damage | Unknown |
|---|---|---|---|---:|---:|---:|
| 0 | RRRRRR | RR | ?? | .984 | .000 | .016 |
| 1 | ???RR? | D? | DD | .274 | .097 | .629 |
| 2 | RRRRRR | ?? | ?? | .821 | .000 | .179 |
| 3 | ?DDRRD | DD | DD | .274 | .589 | .137 |
| 4 | RRRRRR | RD | ?R | .911 | .081 | .008 |
| 5 | ?DDRRD | D? | DD | .274 | .508 | .218 |
| 6 | RRRRRR | ?? | ?? | .821 | .000 | .179 |

The last three columns weight the bands by their carbon cross sections.
These are **sample fractions conditional on a retained hit on C30**.
They exclude other nuclei, beam flux and repeat exposure. In particular
a row with D = 0 does not establish safety.

### A test of interaction that accounts for sampling noise

For each indicator and stratum h, form a signed contrast $Z_{hj}$
across configurations **within** matched draw j. Include physical
masses in the coefficients. Independent repetitions give the estimate
$M=\sum_h \bar Z_h$ and its estimated variance
$V=\sum_h s_h^2/n_h$. An unbiased estimate of the squared population
contrast is $M^2-V$. A negative estimate means the measurement is
noisy. Clipping at zero would bias a comparison.

```python
import numpy as np
from atomfab_gym.simulation.recoil_sampling import paired_mark_contrast

def interaction(band_masses, samples):
    # One binary array per band with shape (draws, four masks, marks).
    # The masks are 0, i, j and their union in that order.
    a = np.outer(band_masses, [1, -1, -1, 1])
    return paired_mark_contrast(a, samples)
```

The function gives simultaneous Hoeffding intervals over the requested
marks using the range in each stratum, and a variance comparison with
independent draws. Prespecify the contrast and any multiplicity split
across contrasts. Keep unresolved as a mark. For example, the empirical
frequency of nonzero pathwise interaction, with simultaneous 95%
binomial bounds over the three tests and bands, is 0.573 [0.053, 0.955]
for mask 3 and 0.500 [0.045, 0.955] for mask 5. These wide bounds on
pathwise discordance cannot resolve the signs of population interactions.

Across the three two-switch sheets, adding single effects gave mean
total variation 0.380. Using the mean of the two single-switch responses
gave 0.348. Matching the immediate Si neighbors gave 0.355. The shared
draws did reduce estimated variance of the additive contrasts from
0.117 to 0.058 on average, summed over marks. This includes the unknown
indicator. Neither method predicts a useful exchange law. Even the
additive forecast for the carbon displacement degraded from 0.0035 Å
mean absolute vector error at 4 fs to 0.560 Å at 160 fs.

## Separate chemical identity from the strain it induces

What did the distant switches actually change? At the relaxed nuclear
positions X, displace C30 alone by 1.50 Å along +z. Measure the electronic
work $W(X)=E(X+u)-E(X)$ and force changes at fixed stoichiometry.
Use the same coordinates for GFN1 and GPAW 26.7.0 PBE, LCAO DZP,
0.20 Å nominal grid, 300 K electronic occupations. Repeat PBE with
a 2 × 2 × 1 k mesh. This is a static probe, with no ionic relaxation
after the displacement. There is no inferred reaction threshold.

| Mask | GFN1 work (eV) | PBE Γ | PBE 2 × 2 × 1 |
|---|---:|---:|---:|
| 0 | 8.022 | 8.352 | 8.038 |
| 1 | 6.847 | 6.662 | 6.558 |
| 2 | 8.766 | 9.258 | 9.037 |
| 3 | 6.764 | 6.671 | 6.466 |
| 4 | 8.702 | 9.279 | 9.062 |
| 5 | 6.642 | 6.504 | 6.399 |
| 6 | 9.951 | 10.293 | 10.158 |

For mask 3 the interaction is −0.826, −0.896 and −1.091 eV,
respectively. Freezing every atom at the original mask-0 coordinates
before the lift reduces all three GFN1 pair interactions below 0.011 eV
in magnitude. Those common positions put a substituted Si in a carbon
site without relaxing it. This is a deliberately strained intervention.

For a stronger test use the **actual positions of each target**, masks
2–6. Replace Si at 22 and 11 by carbon wherever present, without
moving a nucleus. Recompute both terms in W. Never subtract absolute
energies of different compositions. With this intervention the mean
absolute work difference is **0.041 eV in GFN1 and 0.031 eV in PBE Γ**.
Simply reusing the corresponding reference work (mask 0 or 1 according
to the chemistry at site 29) gives 0.728 and 0.788 eV. The first-order
estimate using the reference derivative $F(X)-F(X+u)$ still gives
0.705 and 0.568 eV. These comparisons suggest a large contribution
from how the distant dopants deform the sheet. The calculation with
substituted atoms still requires electronic forces and is a sensitivity
test, with no inherent speed advantage.

### Rotate the response into the local frame

In mask 6 the nominal lift brings C30 within 1.491 Å of Si31,
compared with 1.781 Å in mask 0. The large response change along the
same laboratory displacement could reflect bond compression. Fit a
proper rotation R from the reference's three incident bond vectors to
the target's, with equal weights and no scaling. Use row vectors. The
local normals differ by 5.86° to 10.77°.

First change the question by applying $u R$ on the target. Rotate the
reference force increment by the same R. This reduces mean PBE Γ work
error from 0.788 to 0.173 eV and mean C30 force increment error from
5.70 to 0.64 eV/Å. The respective GFN1 errors fall from 0.728 to
0.201 eV and from 7.89 to 0.80 eV/Å. There are only five target sheets.
This motivated a more stringent test that keeps the question fixed.

### A compact table that keeps the requested displacement fixed

Compute a single table on mask 0 and one on mask 1. For each, record
the work and the C30 force increment at radius 1.50 Å for the nine
directions with x and y cosines in {−0.22, 0, 0.22} and positive z.
For a target with registered coordinates choose the donor with the
same chemistry at site 29. Rotate the requested unit vector back by
$R^T$, interpolate both outputs on this square with tensor quadratic
Lagrange weights and restore the force vector with R. Compare to
interpolating the same table in laboratory coordinates. Reject queries
outside the square. There is no target-dependent parameter fit.

Fix this procedure before obtaining seven more target responses.
Use x and y cosines both 0.04 on masks 2–6, then both 0 and both
0.04 on a new Si31,29,36 sheet. These are seven probes on six
preparations, without enough independent sheets to infer an accuracy
guarantee. The new PBE checks are at Γ. The inputs include the actual
GFN1 equilibrium of each target.

| Table → target | Work error in lab / local frame (eV) | C30 force change error in lab / local frame (eV/Å) |
|---|---:|---:|
| GFN1 → GFN1 | 0.840 / 0.246 | 7.50 / 1.44 |
| PBE → PBE | 0.850 / 0.217 | 5.23 / 1.08 |
| GFN1 → PBE | 1.113 / 0.307 | 7.43 / 2.77 |

These are mean absolute work errors and mean vector error norms.
On mask 6 the aligned PBE force error was still 5.33 eV/Å.
On the wholly new sheet the average PBE work error changed only from
0.206 to 0.197 eV. The large overall improvement is concentrated
on a few compressed contacts. The 18 source probes plus two reference
energies cost more than calculating these seven points directly.
Reuse across many more queries would amortize their cost. Independently
interpolated forces are **not** a gradient of the interpolated work.
The table is a diagnostic on a surface at one radius, unfit for MD.

### From imposed fields to freely moving atoms

Test a stronger claim by transplanting the entire displacement field
from each mask-0 or mask-1 trajectory at 4, 12, 24, 48 and 96 fs.
Translate onto the appropriate target equilibrium with and without
the same local rotation. Recompute the electronic energy and force,
without constraints on the original trajectories. These are artificial
single-point probes. One imposed field included a 0.52 Å separation.
One additional counterfactual calculation with changed elements failed.
Retain the failure and never treat these as physical outcomes.

On the five targets, weighting angular bands by their cross sections,
rotation reduced mean work error at 4 fs from 0.316 to 0.070 eV.
At 96 fs it barely helped, 1.119 versus 1.077 eV. The C30 force change
error at 96 fs fell from 5.17 to 0.97 eV/Å. A correction to one force
cannot repair an entire trajectory. A remote atom can receive substantial
energy after the outgoing impulse even when it weakly affects the current
force at C30.

## Does a local rotation preserve physical sampling?

For a stationary target and fixed electron energy the impulse lies on
a two-dimensional surface. For recoil direction with positive beam
cosine c and CM boost γ, the scattering coordinate is
$x=c^2/[\gamma^2-(\gamma^2-1)c^2]$. Rotating a kick changes c and
usually requires a different magnitude. Matching the rotated direction
with the same 80 keV electron energy gave a median absolute recoil
energy discrepancy of 0.955 eV on 50 matched probes. Nine would even
fall below the CM retention cutoff. The two rotated cold surfaces
intersect only on sets of scattering measure zero. Reweighting a cold
library cannot make the rotated kicks physical.

A separate sensitivity test draws a free carbon velocity with isotropic
Maxwell components of variance $k_B T/m$. These temperatures apply to
this kinematic exercise only. In a common material frame keep the
actual beam fixed along the lab normal, represented locally by two
different axes. Using [inverse launch coordinates](recoil-stabilization.md),
evaluate the joint mass density of a post-impact velocity u and a recoil
direction s for each axis. It is the Gaussian density at the corresponding
pre-impact velocity times differential cross section divided by the
velocity Jacobian. Apply the cutoff for each axis. The shot histories
are absent from this calculation.

* Integrating the smaller of the two normalized joint densities gives
  a lower bound on overlap after marginalizing direction.
* Classify u by whichever cold surface has the closer speed along u.
  Reflection interchanges both laws. If the probability of choosing
  the other surface is p under one law, the overlap is at most
  $2\min(p,1-p)$. This follows by retaining just that binary choice.
* Use 12 scrambled Sobol replicates at 4,096 and 32,768 points per
  temperature. Sample post velocities around the cold kick with the
  thermal width. The proposal covers recoil cosines 0.5 to 1 relative
  to the first axis. The retained cold edge is about 0.609. This
  numerical truncation neglects extreme thermal tails. The integrated
  value 154.6213 barn at 300 K agrees with direct thermal averaging
  at 154.6208 barn. The finer overlap estimates have replicate standard
  errors below 0.001. These are numerical diagnostics, not rigorous
  coverage of quadrature error.

For the largest rotation the overlap estimates bracket 9–12% at
30 K and 27–40% at 300 K. For the smallest rotation they bracket
16–22% and 47–61%. Even perfect matching here concerns only a single
velocity. It cannot establish equality of the surrounding nuclear
state, electronic forces or structural reaction.

## Try to falsify transfer on a new arrangement

Across the first six lower-band shots on masks 1, 3 and 5, the 160 fs
hold labels agreed exactly. Three damage verifications then differed
between 1 and 3. This suggested that the earlier, coarser question
might transfer. Fix the following test before new electronic sampling.

Compare Si31,29 against the new preparation Si31,29,36. Site 36 lies
five bonds from either Si and six from C30. Use identical independently
drawn lower-band launches within each pair. Seed 982723 matches the
12 C30 draws of the [previous F study](verified-exposure.md). The new
prepared sheet and donor trajectories were acquired after fixing this
comparison. The older F data were already known. Both new controls
passed.

| Observation | Mismatches / 12 on new sheet | Exact 95% interval for mismatch | Probability of at least that agreement after random permutation |
|---|---:|---:|---:|
| First hold label | 5 | 0.152–0.723 | 0.096 |
| Final return versus rest | 3 | 0.055–0.572 | 0.236 |
| Full final mark | 7 | 0.277–0.848 | 0.571 |
| Confirmed damage versus rest | 4 | 0.099–0.651 | 1.000 |

Intervals are individual two-sided binomial limits. Permutation keeps
the observed label frequencies fixed, with ties included. The donor
had four returns, two damages and six unresolved. The new sheet had
three returns, two damages and seven unresolved. **Neither damaging
draw was shared**. For the difference in verified damage frequencies,
the paired variance estimate was 0.0606 versus 0.0505 with independent
draws. For return it was 0.0442 versus 0.0745. Coupling can hurt as
well as help.

The total variation between empirical final mark distributions was
only 0.083. An individual one-sided 95% upper bound on the probability
of a mismatch in this coupling is 0.819. This also upper-bounds
population total variation but is far too weak to certify 0.10
accuracy. Even zero mismatches in 12 could not certify that tolerance.
The older F comparison looked better with three mismatches on full
marks, but uses the same impulses. No independent validation of
transfer follows from that favorable comparison.

## Which part of the environment needs to be represented?

The most promising separation was between the identities of distant
atoms and their actual coordinates. Test it directly on snapshots from
the electronic trajectories. Neither intervention below is allowed to
generate a verified label.

1. Keep all nuclear coordinates. Replace just the remote Si with carbon
   as in the static experiment. Recompute the electronic force.
2. Use a common reference environment with the same first neighbors.
   Center the target positions on the **initial** struck-carbon position,
   rotate back into the reference frame and use full target positions
   within two graph steps. Blend the third shell equally with the
   reference. Beyond it keep the reference positions. Use the original
   periodic images. Recompute the force, then rotate it back to compare.

The table reports mean GFN1 force vector errors in eV/Å, weighted by
the scattering distribution among successful probes. The five targets
are masks 2–6 on 50 impacts. The final column tests the two
interventions on Si31,29,36 with 12 lower-band impacts. All comparisons
use actual coordinates from the answer trajectory, so this measures
conditional locality only.

| Time | C30, change elements | C30, embed three shells | Second shell, embed three shells | C30 on new sheet, change / embed |
|---|---:|---:|---:|---:|
| 4 fs | .052 | .112 | 1.279 | .062 / .144 |
| 12 fs | .066 | .130 | 1.310 | .055 / .063 |
| 24 fs | .062 | .130 | 1.634 | .059 / .066 |
| 48 fs | .069 | .211 | 2.731 | .068 / .138 |
| 96 fs | .066 | .314 | 3.651 | .067 / .191 |
| 160 fs | .072 | .390 | 4.762 | .103 / .502 |

Of 434 proposed solves per intervention, two with changed elements
and four with the embedded coordinates failed. These were all on masks
3 and 5 at 96 or 160 fs. Neither method supplies a guaranteed error
bound at those snapshots. For comparison the observed mean C30 force
norm was about 3.39 eV/Å at 160 fs. On the new sheet the second-shell
error of the embedding reached 5.07 eV/Å. Preserving just the center
of the reaction cannot preserve the forces that feed back into it.

A useful follow-up would test whether the rest of the sheet can be
represented by its time-dependent forces on the boundary of the
reacting cluster. Compare those forces under the **same imposed boundary
motion** on multiple sheets, then test the response of a freely moving
cluster. Require success on the actual products before using it for
a rate. The results give a reason to investigate this separation, with
no evidence yet that such a boundary response can be transferred cheaply.

## Costs, limitations and replay

* The factorial experiment took 42,823 GFN1 electronic evaluations and
  17,640 summed worker seconds including preparation, controls and the
  failed preparation. Stopping after mask 0 and the single interventions
  would use 22,994 calls but miss large interactions. The repeat study
  took a further 15,415 calls and 5,598 seconds. It reused the donor
  preparation. Both studies together add 94
  irradiation trials, independent within sheets and paired across sheets. There are
  only 22 distinct random inputs across the two designs.
* Allocated time for the new electronic analyses was 23.24 CPU-hours,
  including 12.33 for PBE probes. This includes inactive cores in batch
  allocations. It excludes the earlier libraries, fitting, inference,
  tests and packaging. The three-shell calculation still uses the
  entire cell. There is no demonstrated end-to-end acceleration at
  equivalent physical accuracy.
* These quantities describe a cold finite sheet and a particular
  electronic model and verifier. [Si motion observed at 60 keV](https://arxiv.org/abs/1407.4274)
  and [manipulation of isolated silicon](https://arxiv.org/abs/1712.08755)
  provide independent evidence for the phenomenon. Neither supplies
  the conditional product frequencies of these interacting sheets
  at 80 keV. The new PBE comparisons are static. Only the older
  matched PBE tests include independent trajectories.
* The local archive `work-7oRAkFss-full.tar.gz` includes study plans,
  measured trajectories, input panels, force and energy records,
  scheduler accounting, scripts, package snapshot and figure. Run
  `bash run.sh` on a fresh extraction with the recorded numerical
  versions. Replay verifies the stored electronic observations and
  regenerates 19 tables. It does not run new quantum calculations.
