# Can we pay for a calibration sample instead of every quantum trajectory?

The experiment estimates the same five probabilities as direct GFN1-xTB
verification. It uses a transferable response to decide **which impacts to
verify**. The forecast never becomes a physical observation. The cheapest
strategy depends strongly on the preparation and on the required precision.

**Recommendation.** Start with direct sampling stratified by the
known elastic cross section. Use a return screen only after checking
its errors on the new preparation. It reproduced the 32-impact
frequencies on sheet C with 17 verifications. The first screen on B
missed seven cases where the verifier could not confirm recovery.
None of these tests justifies replacing the event clock.

![Impact outcomes and costs for three sheets. Sheet B has seven false returns.](return-audit.png)

Si counts at left refer to the struck carbon's nearest neighbors.
Vertical offsets separate consecutive points. Costs include sheet
preparation and controls with an existing fitted energy. Only the gray
bars are measured workloads. Green estimates equal summed variance.
Orange shows the budget for the same worst-case sensitivity to
observing a rare event at least once.

## Experimental protocol

Prepare periodic 4 × 3, 48-site sheets with 1.42 Å nominal bonds, 64 Å
cell height, stationary nuclei and 300 K electronic occupations. Start Si
0.7 Å above the lattice. Require a registered substitutional minimum
at 0.001 eV/Å within 400 LBFGS steps. Compare the site sets with the
earlier three-Si layouts under translations and rectangular reflections.
The two primary sheets are the first eligible preparations in two
predeclared lists. The replication uses the next distinct one-neighbor
preparation. These are new site sets for the experiment. Both local
motifs and the cell size have appeared before.

Apply the existing screened elastic law at 80 keV, +z, to C30, retaining
center-of-mass angles ≥75°. Each sheet gets 32 independent draws with
one angular cell and a fresh seed. There is no sharing of outcomes
between sheets. The retained cross section is 154.621 barns per struck
carbon. Multiply a conditional probability by this mass for a partial
cross section. Other sites, lower angles, target motion, fluence and
competing hazards are outside this calculation.

| ID | Si sites | Si neighbors of C30 | Scattering seed | Audit seed |
|---|---|---:|---:|---:|
| A | 31,29,5 | 2 | 4819356 | 604209 |
| B | 31,0,21 | 1 | 4819360 | 604213 |
| C | 31,4,18 | 1 | 4819361 | 604214 |

Use ASE 3.30.0, tblite 0.8.0 GFN1-xTB, 0.5 fs Verlet, 16 fs holds
ending at 160 fs and, when required, 320 fs. Use the original
`RecoilStudy` verifier, including energy, image and graph checks,
force-off relaxation to 0.02 eV/Å and a two-window unforced control.
Stop when the original outcome-only rule permits it. Keep unresolved
as an explicit fifth mark. A verified return is specific to this
observation window and registration test. Neither an observed defect
nor an unresolved calculation establishes irreversibility.

1. Use [sparse electronic response](sparse-electronic-response.md).
   Keep 19 exact evaluations through 9 fs. Query 38 electronic forces
   at predicted points through 160 fs. Reconstruct the first hold,
   using the existing quadratic energy only to predict short force
   changes. The initial screen flags everything except a forecast of
   no change. Ignore estimated energy in the proposal. Enforce the
   energy tolerance on every reference.
2. Verify every flag, including forecast failures. Randomly audit one
   quarter of the predicted returns, rounding up, with at least two or
   all if fewer exist. Resume from the original momenta and force at
   9 fs. The sparse continuation is discarded.
3. Freeze the estimates from these records. Independently account for
   completing the remaining trajectories to measure missed events and
   compare precision. The validation calculations can run concurrently.
   Their labels stay out of the selection and estimate. Only the complete
   censuses qualify for a versioned event library.
4. On C apply the additional basin check described below **before**
   sampling the audit. The choice was fixed after A and B. Measure the
   earlier first-window rule on C separately.

## Statistical correction

Use [two-phase stratified sampling](https://online.stat.psu.edu/stat506/Lesson10)
within a fixed physical scattering stratum. For N impulses, let R be
the r predicted returns and S the m uniformly selected indices from R.
Y is the one-hot vector from **dense** verification. Compute

$$
\widehat p=\frac{1}{N}\left(\sum_{i\notin R}Y_i+
                 \frac{r}{m}\sum_{i\in S}Y_i\right).
$$

The second term vanishes for an empty R. Conditional on the complete
finite batch, each return has inclusion probability m/r. This gives
the empirical frequencies in expectation for any screen, even if every
prediction is wrong. For each channel the conditional audit variance is

$$
V_a=(r/N)^2(1-m/r)S_R^2/m.
$$

Use the sample variance of the audited rows to estimate the population
variance within R, with the usual degrees of freedom correction.
A census contributes zero audit variance. For iid impulses the full
variance is $p(1-p)/N+E[V_a]$. An unbiased estimate is
$[\widehat p(1-\widehat p)+N\widehat V_a]/(N-1)$.

```python
import numpy as np
from atomfab_gym.simulation.recoil_sampling import return_audit, audited_mark_law

# One prepared sheet, one physical scattering cell, one independent batch.
# forecast_return is a boolean for every impulse. verify(i) runs the
# reference calculation and returns its record, including any failure.
channels = ("exchange", "damage", "no change", "buckling inversion", "unresolved")
ids = return_audit(forecast_return, .25, np.random.default_rng(604214))
observed = [verify(int(i))["outcome"] for i in ids]
result = audited_mark_law(forecast_return, ids, np.equal.outer(observed, channels))
```

For multiple cells weight estimates by their actual cross sections,
variances by squared weights for independent cells and split the error
budget across cells. A selected sample cannot be passed as contiguous
independent trials to the clock.

**Uncertainty.** Invert the hypergeometric tails to bound the hidden
count in R. Add the known counts from outside R. Apply exact binomial
limits to the two extreme possible totals for the full iid batch. Use
.05 divided across the two steps, five marks and both tails. This covers
both the finite batch and the scattering distribution jointly at 95%
for a fixed sheet and method. Random forecast group proportions are
not known physical masses. A design that always verifies everyone
uses the whole .05 on the binomial step. Neither treatment bounds
force-model error. An audit with no observed mistakes can have zero
estimated extra variance and substantial remaining uncertainty.

## What a restored bond graph misses

On B, four of the six audited returns passed. Two had an unverified
change of buckling. The dense first hold said no change, but relaxation
changed the sign of a Si atom's height relative to its neighbors. All
seven false returns in the full batch were unresolved. A stable set of
contacts is insufficient to identify the minimum.

After seeing the pilot outcomes, freeze a second test **only on the
remaining 21 forecast returns** of A and B. Retain each of the 43
prior observations exactly once. Let $E$ be the previously fitted energy
and $x_0$ the prepared sheet. Use the affine correction

$$
E_0(x)=E(x)+F_E(x_0)\mathbin{\cdot}(x-x_0).
$$

Its gradient vanishes at the preparation. Its curvature is unchanged.
Start a minimization from the last sparse position after removing the
sheet translation. Require convergence within 150 LBFGS steps, intact
registration, the original site assignment and the original sign of
each Si height. Failures are flags. This tests attraction to a basin.
A stationary point need not be a minimum and this energy cannot verify
a reaction.

The inexpensive minimization and an actual GFN1 minimization of those
same forecast positions agreed on all 21 decisions. They took 2.49 and
606.99 worker-seconds respectively. Both flagged the five unresolved
outcomes and retained the 16 true returns. Looking only at the last
position flagged one of those five and two genuine returns. This was a
follow-up to an observed failure, with just five counterexamples.

Run a fresh quarter audit on the remaining predicted returns with seed
95407 plus the sheet index (0 or 4). Conditional on the pilot,
the same estimator applies with the pilot counted in the known sum.
On B the cheap refinement used eight more verifications, for 23 total.
Its estimated cost at equal summed variance was 0.883 of direct,
versus 1.314 for selecting eight additional checks at random and
0.968 for the GFN1 minimization. A still cost 1.055 of direct. These
estimates condition on this pilot. They exclude the exploratory
alternatives from the cost of deploying a single rule.

## What the complete experiment cost

The counts are from the completed dense batches. No verified exchange
or buckling inversion occurred. The estimates and return intervals
use only the preselected checks. B reports the original screen,
before the follow-up.

| Sheet | Return / damage / unresolved | Verified for estimation | Estimated return | Joint 95% return limits | Direct limits |
|---|---|---:|---:|---:|---:|
| A | 6 / 9 / 17 | 28 | .188 | .002–.440 | .051–.419 |
| B | 16 / 0 / 16 | 15 | .479 | .030–.863 | .272–.728 |
| C | 21 / 1 / 10 | 17 | .656 | .116–.863 | .415–.851 |

On C, all 21 sparse return predictions passed the basin test and all
21 were actual returns. The additional check made **no difference**
to selection. The six audited returns and 11 fully verified flags
reproduced the census frequencies. The cheap and GFN1 minimizations
agreed again, taking 1.91 and 478.08 seconds on the forecasts. The
effect of the intervention seen on B has yet to replicate independently.

Costs are summed single-worker seconds. Direct and selective share the
same exact prefixes. Both pay for identical preparation and controls.
The last validation column is extra work to finish every hidden path
after recording the selective estimate. It is charged to this study
and would be unavailable to a selective estimator in use.

| Sheet | Preparation | Control | All forecasts | Selected continuations | Selective total | Direct total | Additional validation |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 316 | 209 | 997 | 7,457 | 8,979 | 8,726 | 457 |
| B | 130 | 158 | 886 | 2,946 | 4,119 | 5,960 | 2,467 |
| C | 45 | 175 | 910 | 3,735 | 4,865 | 6,498 | 2,273 |

The estimates include 0.04–0.07 seconds per sheet for reading the
selected evidence and computing uncertainty. The direct totals use
the same dense times without sparse probes. Subsecond aggregation,
archive writes after each trajectory and job startup are outside the
timed kernels. Timings vary across hosts. Electronic call counts
including preparation and controls were 19,390 vs 19,618 on A,
10,192 vs 15,356 on B and 11,368 vs 15,521 on C, selective vs direct.
Charge all four candidate preparations on A, including one registration
failure, and all three on B. C was one of B's spare preparations.
Its standalone comparison charges that preparation again. Count it
only once for actual study expenditure.

### Match accuracy before comparing throughput

Use the sum of variances across the five marks. Let V be the sum of
the census sample variances divided by N. Compute the exact conditional
audit variance using the full hidden outcomes **for evaluation only**.
Average continuation costs over all possible audits by inclusion
probability. With fixed cost F and expected variable cost C, the
estimated cost at the direct precision is
$F+C(1+\sum V_a/V)$. This is a repeated-batch scaling estimate with
shared preparation. It assumes the observed variances and costs are
representative. It is neither a confidence guarantee nor evidence for
a mark whose sample variance is zero.

| Sheet | V | Additional variance | Matched seconds | Relative seconds | Relative electronic calls |
|---|---:|---:|---:|---:|---:|
| A | .01947 | 0 | 8,928 | 1.023 | .989 |
| B | .01613 | .02817 | 10,844 | 1.820 | 1.716 |
| C | .01518 | 0 | 4,843 | .745 | .733 |

On B the relative factor is 1.820 for each varying channel, return
and unresolved. On A and C every varying channel has zero extra
variance **in the completed batch**. On C a single extra error among
the 21 would add about .0049 to the summed variance. Even seeing
zero out of 21 in a census allows a one-sided 95% binomial upper
error rate of .133 for future predicted returns on this preparation.
The fixed fitted energy reuses 60,680 worker-seconds of earlier
trajectories and 93 seconds of fitting. Starting from scratch costs at
least 65,616 seconds for the C estimate at matched variance. At the
measured C savings it takes 37 similar batches to cover that investment,
excluding historical preparation. No such break-even follows on A or B.

### Rare outcomes require a separate calculation

For zero verified exchanges, direct 95% simultaneous upper bounds
over the five marks are .153 per sheet. The two-stage bounds are .365,
.635 and .605. Counting every unresolved outcome as potentially
exchange gives observed upper endpoints .531, .500 and .313 in the
censuses **before** sampling error. These data cannot establish a
physical exchange rate.

A separate worst-case sensitivity calculation avoids the conservatism
of propagating two confidence intervals. For H real hits in a batch
of 32, missing them all requires all H to lie in R. The probability of
missing them under the audit is at most

$$
\binom{r-m}{H}/\binom{r}{H}
\le \binom{24}{H}/\binom{32}{H}.
$$

The inequality follows term by term since $m/r\ge 1/4$ and $r\le32$.
Any hit in the fully checked group is detected. Averaging over iid
batches with probability p bounds the no-detection probability by
$(1-p)^8$. In the worst case the screen guarantees the zero-hit power
of just eight direct trials. Four independent batches with shared
preparation suffice to match direct 32-trial sensitivity. At the
measured expected costs that is **3.91, 2.63 and 2.88 times direct**
for A, B and C. This comparison holds sensitivity at zero fixed,
separately from the approximate variance comparison above.

## Is the electronic screen necessary?

**Angular sampling.** Invert the elastic integral to split at half the
retained cross section. The thresholds come from scattering, with no
outcome fit. For 16 direct shots per half, using within-half variance
and cost estimates from the entire sample gives estimated cost ratios
.986, .301 and .588 against 32 iid shots at matched summed variance.
Independent equal numbers in each half also preserve the worst-case
zero-hit sensitivity of iid sampling by the arithmetic–geometric mean
inequality. The precision estimates depend on small within-half samples.

After A and B, freeze an additional comparison before reading C.
Take the first 12 draws per half, retain equal weights and compare with
direct verification of those same 24. Use separate quarter audits with
seeds 343641 and 343642. The hybrid screens only the lower half.
The table reports estimated ratios at matched summed variance.

| Sheet | Return counts, lower / upper | Screen both | Screen lower only |
|---|---|---:|---:|
| A | 5 / 1 | 1.023 | .980 |
| B | 12 / 3 | 1.347 | .779 |
| C | 12 / 5 | .717 | .764 |

The 24-shot C batch omitted the only verified damage, which was at
cumulative fraction .795. Relative efficiency on the varying channels
cannot validate damage precision. All 12 lower-half outcomes on B
and C were identical. This makes simple unequal allocation an important
control for the apparent advantage.

**Remove the screen altogether.** As a retrospective check, take 3
uniform lower-half shots and 12 upper-half shots, still giving each
half weight 1/2. Relative costs at estimated equal variance against
12 + 12 are 1.704, .716 and .697. On B and C this was cheaper than
screening the lower half. On A it performed poorly. A more robust
alternative takes three lower pilots. If any fails to return, finish
the lower half. Otherwise take three more uniform draws from the
remaining nine and expand only those three to nine. Enumerating this
design conditional on the actual 24 outcomes gives ratios 1.024, .811
and .798. This needs a prospective test. A few lower-band returns
cannot exclude an unseen damage mechanism.

**Remove the trained energy.** Starting from the prepared state, run
coarse 2 fs GFN1 Verlet for 64 fs. Rank bonds by electronic bond order
averaged over 48–64 fs. Forecast return if the strongest 3N/2 edges
for N atoms are the original bonds. This costs 33 solves per impact.
A comparison ranks the same pairs by distance divided by the pair
cutoff. Neither early graph test verifies a product.

| Method | A | B | C |
|---|---:|---:|---:|
| Electronic order, matched cost / direct | 1.436 | 1.771 | .732 |
| Scaled separation, matched cost / direct | 1.063 | 1.672 | .706 |

In the [previous 60-site test](reaction-networks.md), the order rule
flagged all five verified exchanges among 108 impacts. Applying the
same audit within each original angular band, the matched cost ratios
were 1.056, 2.734 and .924 on those earlier A, C and D sheets. It
predicted ten unresolved hits as returns on the earlier C. Use the
original band masses and the outcome-only stopping rule in this
comparison. This is retrospective.

Apply the GFN1 screen to the starting states and impulses of 12
independent archived GPAW PBE calculations on four sheets. The
unforced predictions all retained the graph. Only two of the five
PBE returns were predicted as such. The other three returns, one
damage and six unresolved cases were all flagged. There were no
PBE exchanges here and only one trial per angular band. This cannot
validate PBE probabilities. The GFN1 proposals never change a PBE label.

**Remove the affine correction.** Among the five problematic returns
on the held-back part of B, uncorrected minimization flagged four and
the corrected energy flagged all five. On 46 earlier sparse return
forecasts, both missed one unresolved case. The correction also
flagged one real return unnecessarily. Those earlier panels include
shared angles and mirror arrangements. Neither universal improvement
nor experimental transfer has been established.

## Reproducibility and scope

Splitting nuclear propagation at 9 fs preserved the exact positions,
momenta and last force. The electronic solver can keep a previous
solution as its initial guess when called continuously. The restart
uses a fresh guess for the first new solve. On the first impacts of
A and B the uninterrupted public worker agreed on both outcomes and
differed in both trajectory hashes. The maximum recorded height
differed by less than 0.000001 Å on these two checks. Keep a separate
protocol identifier for each restarted census.

Repeat all 32 C impacts with the uninterrupted public worker. **All
32 outcome labels and reasons agreed**, including the one damage.
All 32 trajectory hashes differed. Without prefix reuse the same 17
checks plus screening, preparation and control took 4,915 seconds
against 6,443 direct. The matched-variance estimate is 0.767 of direct.
This check holds the electronic method fixed. It cannot establish agreement
with DFT or real irradiation.

[Observed Si motion at 60 keV](https://arxiv.org/abs/1407.4274) supports
the existence of the exchange mechanism. It supplies no calibration for
these cold multi-Si preparations at 80 keV. No rates from this study
enter Gymnasium. The most informative next independent test would
include enough exchange and reconstruction cases to bound errors on
those channels, with the angular-only pilot as a competing design.

### Local record

Study `orbit-t8n5pQ6N-full.tar.gz` includes the package snapshot,
measurements, preselection notes, independent libraries, selected
records, trajectories, costs and checksums. In a fresh extraction,
`bash run.sh full` repeats the analyses and structural checks against
saved queries. `python experiment.py` after building the kernel replays
the uninterrupted selective estimate without looking at validation
labels. The archive README also describes an opt-in fresh calculation.

Through model comparisons and regression, the scheduler recorded
79,288 allocated CPU-seconds (22.02 CPU-hours), including staging,
waiting, controls, extra validation, the uninterrupted reruns and
one two-second analysis task rerun after fixing a missing masses field.
This excludes historical training, final packaging and archive replay.
The Python 3.11 suite passed 468 tests. Exact enumeration checks
the audit correction and the variance contributions from sampling
both the original impulses and the random subset.
