# Where should the next quantum calculation go?

A sampling method can learn **which inputs to verify** even when it cannot
predict the product of an impact. Keep the physical distribution fixed.
Choose expensive calculations with a known probability. Use the verified
results and the sampling probabilities to estimate an integral. This
study tests that separation on new C–Si arrangements. All code is
offline and leaves the Gymnasium clock and the original verifier intact.

## Target and physical measure

At a fixed prepared state, split scattering into disjoint strata. Let
$w_h$ be their masses. Use the existing moving-nucleus collision integral
and inverse sampler in `RecoilStudy`. For an arbitrary channel vector
$Y$, such as indicators of verified exchange, damage and unresolved
outcomes, the target is

$$
\theta=\sum_h w_h\,E_h[Y].
$$

Use barns for a cross section and normalized masses for probabilities
conditional on the retained collisions. The tests below concern **one
struck carbon**. Never interpret the fraction of successful oversampled
impacts as the probability of a successful beam command. Fluence,
multiple nuclei, competing hazards, initial thermal states, incident
energy and angular support all matter.

Distinguish three uncertainties.

1. Given a fixed pool of candidate collisions, which were actually
   verified? This randomization error can be computed exactly on a
   completed audit.
2. The pool itself is a finite sample of scattering directions. Even
   verifying the entire pool leaves Monte Carlo uncertainty.
3. Some completed calculations are ambiguous. With no further physical
   assumptions, verified exchange is a lower endpoint and exchange plus
   all unknown outcomes is an upper endpoint. Sampling uncertainty expands
   these limits. Neither endpoint accounts for errors of the force provider.

The main comparison uses nine indicators. These are the five original
marks (exchange, damage, no change, buckling inversion, unresolved)
and each of the four resolved marks combined with unresolved. Summing
their individual variances gives equal weight to each reported quantity.
Separate results for exchange and damage are essential. A method can
estimate the overall distribution well and miss a rare process.

## Allocate verification without fitting a reaction surface

Generate $N_h$ independent inputs per stratum. Audit a simple random
pilot of $a_h$ per stratum. Based on those labels and earlier studies,
choose $n_h$ fresh verifications uniformly without replacement among
the remaining $M_h=N_h-a_h$. Every remaining candidate needs positive
inclusion probability. For $P_h$ the pilot and $B_h$ the fresh sample,
use the estimate

$$
\widehat\theta=\sum_h\frac{w_h}{N_h}
\left[\sum_{i\in P_h}Y_i+\frac{M_h}{n_h}\sum_{i\in B_h}Y_i\right].
$$

Condition on the pool and the pilot. Each unverified item has probability
$n_h/M_h$ of inclusion. Its expected contribution is therefore its exact
physical weight. Pooling pilot and fresh observations into an ordinary
sample mean after adaptive allocation can bias the answer.

With $S_h^2$ the finite-population variance of the remaining values
(denominator $M_h-1$), the conditional variance for each channel is

$$
\sum_h(w_h M_h/N_h)^2(1/n_h-1/M_h) S_h^2 .
$$

A census contributes zero. For equal costs, the next draw goes to the
largest estimated decrease $\tilde w_h^2 V_h/[n_h(n_h+1)]$, where
$\tilde w_h=w_h M_h/N_h$ and $V_h$ is predicted variance or its sum
over channels. The gain decreases in each stratum. Thus the greedy
allocation is integer optimal for that supplied objective, even when
the predictions turn out to be poor. For continuous allocation with
unequal costs $c_h$ the corresponding rule is proportional to
$\tilde w_h\sqrt{V_h/c_h}$. The implemented integer rule targets
a fixed **number** of calculations. Score actual cost separately.
See [Étoré and Jourdain on adaptive allocation](https://arxiv.org/abs/0711.4514).

### Using the offline functions

This example uses the measured scattering masses of the cold 80 keV
test. Replace `pilot` and `fresh` below with real verifier outputs for
a new study. A frozen random permutation of twelve inputs per band
supplies the pilots first and then the fresh indices. Do not inspect
unselected outcomes or use features of unselected inputs to set these
counts.

```python
import numpy as np
from atomfab_gym.simulation.recoil_sampling import (
    allocate_audit, audit_indicators, condition_on_counts,
)

def audit(w, order, verify, prior):
    # verify(band, index) returns the index of one of five marks.
    # Prior rows are earlier mark frequencies, each summing to one.
    N = np.full(len(w), 12)
    eye = np.eye(5, dtype=int)
    def observe(h, ids):
        return np.array([eye[verify(h, int(i))] for i in ids])

    def choose(p):
        q = (p + .5 + 2 * prior) / 6.5
        z = np.column_stack([q, q[:, :4] + q[:, 4:]])
        risk = (z * (1 - z)).sum(axis=1)
        return allocate_audit(w * (N - 2) / N, risk, N - 2, 12, minimum=2)

    pilot = [observe(h, ids[:2]) for h, ids in enumerate(order)]
    n = choose(np.array(pilot).sum(axis=1))
    fresh = [observe(h, ids[2:2+k]) for h, (ids, k) in enumerate(zip(order, n))]
    counts = np.array([p.sum(0) + f.sum(0) for p, f in zip(pilot, fresh)])
    result = audit_indicators(w, N, pilot, fresh)
    result["conditioned"] = condition_on_counts(w, N, counts, 2, choose)
    return result

w = np.array([126.99544771, 25.17514903, 2.45017536])
w = w / w.sum()
order = np.random.default_rng(770914).random((3, 12)).argsort(axis=1)
```

`condition_on_counts` averages the two-stage estimate over all pilot
identities compatible with the observed final sample and the original
allocation rule. Given the final sample each compatible subset has the
same probability. Multiple ways of choosing identical marks must be
counted. This is [Rao–Blackwell conditioning in adaptive sampling](https://www.asasrms.org/Proceedings/papers/1998_123.pdf).
It cannot increase variance of a linear estimand relative to that
specific adaptive design. It can still lose to a simpler fixed design.
Enumeration is for small pilots, few strata and count-based allocations.

`audit_indicators` uses exact hypergeometric inversion for the fixed
pool and exact binomial intervals on the independent fresh labels for
the underlying probability. Each family is separately simultaneous
over its supplied indicators and strata at the requested level by a
union bound. Include merged mark-or-unknown columns when bounding the
possible physical assignments. Use the actual pilot split for intervals.
They do not authorize selecting a method from the results or optional
stopping. These intervals do not apply to unequal-probability audits.
Never load a sampled subset as if it were a complete ordinary event
library.

## Alternatives and evaluation protocol

* **Transfer across arrangements.** Fit sampling priorities only on
  earlier data. Compare physical mass, pooled earlier within-band
  variance, a random pilot alone and a pilot with two pseudo-observations
  distributed according to earlier frequencies. Use +0.5 smoothing
  per mark for design only. Also test floors protecting the upper
  angular band and constraints on predicted damage and exchange variance.
* **Individual impacts.** Express the three neighboring bond vectors
  in the recoil azimuth frame, sort with atomic species and append
  the normal velocity impulse. Use nearest earlier inputs in the same
  angular band, with neighbor count the ceiling of the square root of
  the training count. For the unequal design mix uniform subsets equally
  with subsets weighted by the product of predicted standard deviations.
  Compute the exact inclusion probability $\pi_i$ by summing over subsets.
* **Multifidelity correction.** For any fixed predictor $X_i$ use
  $b X_i + I_i(Y_i-b X_i)/\pi_i$ per item before averaging in the
  stratum. Here $I_i$ is the verification indicator. Coefficients
  0, 0.5 and 1 were fixed. This works even for a biased predictor.
  Its precision depends on residuals, including missed reactions.
  Signed estimates can leave the probability simplex. Keep them for
  inference only. See [active statistical inference](https://proceedings.mlr.press/v235/zrnic24a.html).
* **Commitment and splitting.** An observed contact, partial switch or
  passage can define a sampling stratum. Replicating an identical state
  during deterministic force-free dynamics gives identical continuations.
  Adding fresh velocities would change the experimental ensemble.
  A genuine [multilevel splitting scheme](https://arxiv.org/abs/1505.02674)
  would need a valid conditional sampler in initial impulse and thermal
  phase space, including paths that bypass a proposed milestone. We
  retain randomized checks of both positives and negatives instead.
* **Different beam energies.** The [inverse launch identity](recoil-stabilization.md#can-one-launch-inform-several-beam-energies)
  can transport probability densities when the thermal law has the
  required support. These cold sheets have no such continuous thermal
  density. Only sampling priorities are transported between sheets.


## Transfer test on unseen preparations

Fit on 252 older GFN1-xTB impacts. Four older sheets shared scattering
angles. The other three used separate seeds on 60-site sheets. Treat
these as seven sources of design information, never as 252 independent
geometries. The two test sheets below have new Si arrangements and
independent, freshly sampled directions. No test marks entered the
initial predictions. Sampling plans, follow-up criteria, coefficients
and the historical data were frozen before reading test labels.

* Prepare periodic 4 × 3 sheets with 48 sites, 1.42 Å nominal bonds,
  64 Å slab height and an initial +0.7 Å Si displacement. Require
  forces at most 0.001 eV/Å, a complete substitutional sheet and
  unchanged site identities. The attempted arrangement (31, 34, 7)
  lost coordination at Si7 despite small forces. Keep this failed
  preparation in the cost record. There is no rate estimate for it.
* **Shared carbon** has Si at 31, 19, 40 and seed 195078. **One Si
  neighbor** has Si at 31, 15 and seed 195079. The latter is a separate
  test specified after the preparation failure and before inspecting
  irradiation results. Both are multi-silicon sheets.
* Strike C32 under normal +z incidence at 80 keV. Use stationary
  nuclei, 300 K electronic occupations, tblite 0.8.0 GFN1-xTB, ASE
  3.30.0 and 0.5 fs Verlet steps. Integrate the retained CM angles
  ≥75° in three bands split at $x=\sin^2(\theta/2)$ of 0.75 and
  0.97. The inverse-scattering sampler supplies 12 draws per band.
  Their **band** cross sections are 126.9954, 25.1751 and 2.4502
  barns, respectively. Use a separate zero-impulse control per sheet.
* Preserve the original 160 fs decision, second 320 fs window where
  required, 16 fs holds, energy and slab checks and relaxed minimum
  criterion of 0.02 eV/Å. Follow unresolved cases and controls
  continuously up to 480 fs where supported. Check both late holds
  and their union, the full Verlet identities, energy, height and
  minimum. Separately check for a changed graph with all degrees
  preserved, identical throughout both holds and at the minimum.
  Keep this diagnostic distinct from any verified product.

The primary comparison spends **18 verifications per sheet**.
The reference acquisition actually paid for all 36, so each proposed
subset can be scored against the same complete data. Sum over all
fixed-size subsets or pilot and fresh count combinations, including
multiplicities. Add the estimate
$\sum_h w_h^2 s_h^2/12$ of full-pool variance from the 12 draws
per band. Use the recorded single-worker seconds for the selected
trajectories, setup, control and relevant screen. The reported effort
is expected time times estimated variance. Under independent repetition
this estimates the cost ratio for a common mean-squared error. It is
distinct from a measured wall-clock speedup of one study. Shared
preparations, repeated trials on a cluster and other hardware can change
the ratios.

### What would have looked promising on historical data?

* Swapping the two families of older cold sheets as development and
  evaluation sets, allocation by physical mass with a floor of three
  gave 0.45–0.67 times the aggregate effort of equal allocation.
  Keeping at least six in the upper band gave 0.63–0.81. For the
  four earliest sheets these ratios use trajectory counts since
  matched timings were unavailable. Pooled historical variance picked
  exactly the same counts as mass alone. Azimuth and local geometry
  with half-strength correction and unequal inclusion at equal band
  counts gave 0.96–1.10. There was no reliable individual advantage.
* On [24 earlier thermally selected impacts](recoil-contacts.md),
  use the sparse 120 fs contact proposal and verify three of six
  in each of four groups. Mix uniform subsets equally with subsets
  weighted by two per flagged case. Enrichment alone gave 1.108
  times the effort of simple random verification. Adding the half
  residual correction gave 0.741. This charges 68 sparse electronic
  calls per candidate and counts direct dynamics calls only. The
  two exchanges came from one group. The selected 60 keV high-speed
  launches and incomplete cost accounting preclude a general rate or
  speed claim.
* On 12 older matched PBE and GFN1 impulses across four geometries,
  estimate a fixed four-sheet mean by randomly verifying two in
  each band with PBE. The conditional nine-channel variance sums for
  no, half and full GFN1 correction were 0 / 0.120 / 0.479 in the low
  band, 0.313 / 0.313 / 0.313 in the middle and 0.313 / 0.078 / 0
  in the high band. A strong correction can help in one region and
  inject error in another. Each comparison uses only one matched
  direction per band, separately relaxed preparations and equal
  weights across sheets. This checks sensitivity to the force provider. Validation
  of a PBE rate would need more evidence.

### Observed marks on the new sheets

The two controls retained the initial structure. The 72 impacts gave the
following counts. Each row represents 12 independent directions, with
very different scattering mass in each band.

| Si neighbors at C32 | Band | Exchange | Damage | No change | Inversion | Unresolved |
|---|---|---:|---:|---:|---:|---:|
| Two | Lower | 0 | 2 | 3 | 0 | 7 |
| Two | Middle | 0 | 6 | 0 | 0 | 6 |
| Two | Upper | 0 | 12 | 0 | 0 | 0 |
| One | Lower | 0 | 0 | 9 | 2 | 1 |
| One | Middle | 0 | 0 | 4 | 2 | 6 |
| One | Upper | 1 | 0 | 0 | 1 | 10 |

After weighting, the shared-carbon sheet has 0% verified exchange,
23.41% damage and 56.05% unknown. The other has 0.1321% verified
exchange (0.2042 barn), 0% damage and 16.31% unknown. Without sampling
error, allowing every unknown to be exchange gives upper endpoints of
56.05% and 16.44%. These are estimates for a particular protocol.

Using the event library's simultaneous 95% binomial bounds per sheet,
verified exchange alone spans 0–42.94% and 0.00016–43.13% of the
retained collisions. The upper limits rise to 91.06% and 60.81% if
unresolved cases may be exchanges. Verified damage alone spans
3.14–68.27% and 0–42.94%. These conservative intervals reflect
how little 12 impacts per band establish. They use a different tail
allocation from the nine two-sided audit intervals. They do not cover
changes of geometry, temperature, electronic method or verification
protocol.

### The rare-channel blind spot

An empty band has zero sample variance. This can make a survey look
precise even when the data are weak. For example, consider a **single**
one-sided 95% check of the combined contribution of the two bands below
$x=0.97$ to verified exchange. If neither has any verified exchanges, an
upper limit is the largest $w_1p_1+w_2p_2$ consistent with

$$
(1-p_1)^{n_1}(1-p_2)^{n_2}\geq 0.05.
$$

This procedure would return the entire two-band mass if any success
occurred. Maximizing over the unknown rates gives
$p_i=\max(0,1-\lambda n_i/w_i)$ with $\lambda$ chosen to saturate
the inequality. With 12 observations per band the resulting limit is
**18.15% of all retained collisions**. This is a separate sensitivity
calculation, without simultaneous coverage across sheets and endpoints.

For comparison, a single upper-band positive in 12 contributes only
0.1321% of the retained measure. Suppose the two less energetic bands
each hide the same arbitrarily small probability. Even a perfectly
allocated zero-count survey using only band membership needs at least
2,232 independent negative checks to exclude a hidden contribution
as large as this one upper-band positive at 95% confidence. Approximately
mass-proportional sampling achieves this limit. The calculation concerns
verified exchanges under an unrestricted band model. It puts no bound
on what the unresolved traces eventually do. It also explains the value
of *validated* physical exclusions or informative predictors within a
band. A few high-angle successes cannot supply those exclusions.

### Cost and precision on the new sheets

Each number below is **cost × variance relative to equal allocation**
on the same sheet. Lower is better. Two and one refer to the Si
neighbors of the struck carbon. Report individual channels only where
the reference had nonzero empirical variance.
The zero count on the
other sheet provides no basis for a rate-efficiency claim.

| Design | Aggregate, two | Aggregate, one | Damage, two | Exchange, one |
|---|---:|---:|---:|---:|
| Full library, 12 / 12 / 12 | 0.977 | 0.973 | 0.977 | 0.973 |
| Equal, 6 / 6 / 6 | 1 | 1 | 1 | 1 |
| Mass or pooled prior, 12 / 3 / 3 | 0.535 | 0.521 | 0.581 | 1.758 |
| Protected, 9 / 3 / 6 | 0.695 | 0.715 | 0.736 | 0.955 |
| Pilot plus prior | 0.644 | 0.644 | 0.693 | 1.992 |
| Same pilot, conditioned | 0.618 | 0.603 | 0.646 | 1.379 |
| Individual unequal sampling, half correction, 6 / 6 / 6 | 0.996 | 0.962 | 0.971 | 0.964 |

Equal allocation cost 5,459 and 4,546 expected worker seconds. The
protected design cost 5,327 and 4,341. The full libraries required
10,669 and 8,851. The gain from protection over equal allocation is
mostly precision on abundant channels. For the one-neighbor exchange
indicator both designs have the same estimated standard error, 0.187
percentage points. Reducing the upper count to three increases it to
0.264 points. In fact the frozen random order missed the single exchange
for all four example audits, including the protected one.

**Transfer was modest.** The constrained historical design chose
9 / 3 / 6. The unconstrained pilot chose 10 / 4 / 4 for every possible
pilot in both observed populations. Conditioning recovers the efficiency
of using those labels together. No improvement can be attributed to
learning a new allocation from these pilots. Growing the historical
data from four through seven sheets changed the individual half-correction
variance ratios from 1.024 to 0.995 and from 1.012 to 0.963, with a
reversal at six sheets on the latter. This is a sensitivity check in
one ordering. Learning the locations of informative individual impacts
has yet to establish a reliable advantage over allocation by mass.

Two further checks qualify the apparent savings.

1. In 10,000 paired within-band bootstrap resamples, the 2.5–97.5
   percentiles for the mass effort ratio were 0.503–0.591 and
   0.480–1.677. For protected allocation they were 0.671–0.742 and
   0.673–1.858. The second preparation is particularly uncertain.
   Resampling cannot reveal a missing process.
2. For the cost of matching **each** estimable marginal standard
   error, use the largest individual variance ratio times the time
   ratio. In a supplementary calculation, minimize trial count subject
   to the old empirical aggregate, exchange and damage precision of
   equal sampling and floors of 3 / 3 / 6. This gives 7 / 3 / 6.
   Its observed worst-channel effort ratios were 0.817 and 0.877,
   over seven and eight measurable channels. Asking for full-library
   precision under the same caps returned the entire library. None
   of these sample-dependent comparisons guarantees future precision.

### Following ambiguous impacts

Of the 13 original unknowns on the shared-carbon sheet, five later met
the damage checks and one returned. The remaining unknown mass was
25.96% of retained scattering after this diagnostic. On the other sheet
three of 17 later met exchange checks and four showed inversion, leaving
6.22% unknown. Of the 17 still ambiguous across both sheets, 13 had
apparent bond loss that failed relaxed verification and four had
different holds. No unresolved case passed the extra persistent
degree-preserving reconstruction test.

Impacts 28, 30 and 33 on sheet 2 exchanged Si31 and C32 under the
**later** protocol. The first two had unstable early structures. Impact
33 began with an apparent damage label. All three later agreed across
both full holds, their union and the assigned minimum. Maximum energy
excursions were 0.0098–0.0117 eV and maximum relaxed forces were
0.0164–0.0181 eV/Å. They contributed an additional 0.3962 percentage
points. Carrying the original resolved outcomes forward gives 0.5282%
exchange (simultaneous 95% sampling interval 0.073–41.88% across five
marks on this sheet). This combines two observation protocols. It does
not establish persistence of the original positive to 480 fs.

**Which continuations to buy?** With the original unknown cohort fixed,
audit seven of 13 and nine of 17, respectively. Estimate each of five
late marks plus the reconstruction flag. Compared with uniform
verification, allocation by angular mass reduced conditional variance
sums from 0.02247 to 0.00685 and 0.00475 to 0.000042. Including the
original dynamics, control and underlying collision variance changed
the effort ratios to 0.753 and 0.845 versus uniform subsampling, or
1.074 and 0.896 versus following every unknown. Once the initial
trajectory has been paid for, finishing every ambiguity can be more
efficient. Grouping by agreement or graph stability helped different
sheets. Transferring stability-conditioned variances from the other
sheet gave the same allocation as stability alone.

**An exact exclusion for a narrower question.** After seeing the first
late exchanges, test a logical implication of the delayed decision.
An accepted delayed exchange requires an eligible 320 fs hold, a
consistent site assignment throughout and a reciprocal exchange at its
end. The damage branch cannot emit an exchange. Decompose the probability
of delayed exchange as the mass reaching this eligible branch times
its conditional chance of passing the remaining checks. A failed
necessary condition contributes zero to this specific indicator and
keeps its full physical weight. It cannot certify no change.

Only 0 of 13 and 3 of 17 were eligible. Full follow-up confirmed all
three positives and no missed late exchanges. Checking all eligible
cases and one uniformly selected exclusion per sheet would have required
five late continuations. Expected savings on these records were 4,030
of 4,834 worker seconds after the required hold, **16.3% of the complete
two-sheet study** before screening costs. This is a retrospective estimate
from recorded timings. All 30 were actually followed. The rule gives
no audited saving for all products together, and no exclusion for a
different observation window or eventual physical exchange.

### Was sparse electronic prediction worth its cost?

Run the frozen [differential integrator](reaction-networks.md) with
2.5 fs electronic corrections through 160 fs on all 24 upper-band
inputs and both controls. Require the entire held exchange graph and
reject a proposal on an energy excursion above 0.1 eV, failed control
or unsupported calculation. The 1,690 electronic queries cost 851 worker
seconds. The one flagged impact was the one primary exchange. Among
the other 23 there were 12 damage cases, one inversion and ten unknowns.

For the mean upper-band verified exchange fraction over the two sheets,
verify six random cases per sheet, allowing positives and negatives.
Mix uniform subsets 50:50 with subsets weighted by two per flag, and
use the exact inclusion probabilities. Relative effort was 1.042 for
enrichment alone, 0.717 with the half correction and 0.608 with the
full correction. The full census was 0.938 on the same scale. There
was just **one** verified positive, so the zero observed residual
variance for the full correction is fragile.

As a post hoc check, include the later exchanges in the target. All
three were unflagged and had varying graph forecasts. The same enriched
half correction now cost **1.084** times simple random verification at
matched estimated precision. This reversal directly tests the danger
of using a transient proxy to guide a later-product calculation.

### Decision and reproduction

Use the physical masses first. Reserve observations in every channel
of scientific interest, randomize verification and recompute priorities
from earlier independent evidence. For a limited **exchange** budget,
use the prespecified protected allocation as a comparison and test any
learned correction on fresh sheets. Ask the verifier which outcomes
are still possible before paying for long continuations. Retain a
random audit and estimate the unresolved contribution explicitly.
These tests do not justify changing simulator transition probabilities.

All 74 direct propagations including controls required 44,816 electronic
evaluations through the original decisions and 12,360 additional calls
for follow-up, including optimizations. Preparations used another 303
including the failed attempt (48.5 seconds). With the sparse screen,
recorded computation totaled approximately 25,593 single-worker seconds
(7.11 hours). The electronic study jobs reserved 14.34 CPU-hours with
two logical CPUs allocated per single-thread worker. This excludes
historical data acquisition, queue time and offline statistical analysis.
For the original five marks alone the existing early exit would have
skipped six second windows, saving 1,920 evaluations and about 806
worker seconds. Do not add those savings to the follow-up calculation.

Extract the local study archive `adaptive-eRAh82WU-full.tar.gz` into
an empty directory. With Python 3.11, the listed versions and a C++17
compiler, run `bash run.sh` there. The archive includes the plans,
impulses via seeds and prepared structures, full trajectories, gradients,
controls, timing data, sampling comparisons, uncertainty calculations
and `comparison.png`. The replay checks archived forces and decisions
without rerunning electronic structure. The statistical functions live
in `atomfab_gym.simulation.recoil_sampling`. The simulator's physical
models and production event selection are unchanged.
