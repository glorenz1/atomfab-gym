# Can the high-fluence part of the beam be cleared cheaply?

The [damage-constrained study](damage-bounded-progress.md) showed the limit
of verifying only likely exchanges. What matters for how long we can keep
the beam on is often a different question. How much of the incident
collision rate can we establish as harmless up to the first change?

The answer depends on the observation. Here an *intact* mark means an
exchange, inversion or return that passed the original 160/320 fs
verifier. Damage and unresolved outcomes supply no such evidence.
This intentionally coarse observation is a lower bound on intact
probability if the verification is sound. Its complement is an upper
bound on physical damage within the model. It is **not** a damage
measurement. An inversion or an exchange at the wrong site can still
be undesirable.

## Share evidence instead of sharing unverified rates

For a prepared state and beam energy, integrate the existing elastic
scattering law into strata. Let $p_i$ denote the unknown probability
of the specified binary observation in stratum $i$. Different strata,
including the same carbon in different geometries, can have completely
different probabilities. A geometry prediction $q_i$ is allowed to
be wrong.

Take $n_i$ independent impulses and observe $k_i$ confirmations. The
stratum selected next may depend on earlier results. Use the acquisition
order, not the completion order of concurrent calculations. Do not look
at the next impulse before selecting a stratum. Do not present shared
random directions across geometries as independent measurements.

For every candidate vector $p$, let $L(p)$ be the likelihood of this
**ordered** binary sequence. Use the same sampling policy in numerator
and denominator. Its selection probabilities cancel. A prediction for the
next observation can come from historical data, within-stream counts,
or both. We use the following probability of the complete sequence

$$
Q = \tfrac12 L(q) + \tfrac12
\prod_i \frac{B(k_i+1/2,n_i-k_i+1/2)}{B(1/2,1/2)}.
$$

The second term integrates each Bernoulli parameter against an independent
Jeffreys prior. Without a forecast use just this term with weight one.
Mixture weights above apply to the **whole sequence**, so a poor forecast
costs at most $\log 2$ additional units of log likelihood relative to
the unassisted choice. This does not imply a fixed loss of precision.

Under the true law, $Q/L(p)$ is a nonnegative likelihood ratio
supermartingale starting at one. The supermartingale case covers
probabilities exactly zero or one. Ville's inequality therefore gives
one simultaneous region at all sample sizes. With empirical fractions
$\hat p_i$ and binary relative entropy $d$ it is

$$
\mathcal C=\{p:\sum_i n_i d(\hat p_i,p_i)
\le \log L(\hat p)-\log Q + \log(1/\alpha)\}.
$$

An unobserved cell remains completely free. This applies the
[universal inference likelihood argument](https://pmc.ncbi.nlm.nih.gov/articles/PMC7382245/)
to adaptively selected streams. See also
[sequential stratified inference](https://arxiv.org/abs/2409.06680).
The historical model affects the shape of the statistical test through
the likelihood budget. It supplies no observed counts. The bound does
not apply to studies selected after inspecting their outcomes, arbitrary
screened subsets or dependent draws. For selectively inspected **fixed**
pools see [the witness method](damage-bounded-progress.md#selective-verification-with-a-valid-denominator).

### Query a rate or the difference of two rates

The region is shared by every linear query, including an adaptively
chosen one. To minimize $a^T p$, change variables to $1-p_i$ and
swap successes with failures wherever $a_i<0$. After recording the
constant shift and normalizing the remaining nonnegative weights $w$
to sum to one, minimize cost plus $\lambda$ times the divergence. The
smaller root of the per-cell stationarity equation is

$$
p_i(\lambda)=\frac{2\lambda k_i}
{w_i+\lambda n_i+
\sqrt{(w_i-\lambda n_i)^2+4\lambda w_i(n_i-k_i)}}.
$$

Use zero for a zero denominator. If the divergence budget is $B$, the
penalty at $\lambda=1/B$ cannot exceed the unit range of the objective
when compared with the empirical optimum. Bisect on $[0,1/B]$ and use
the dual objective for a conservative lower limit. Negation gives the
upper limit. The calculation takes a fixed number of vector operations
per query and needs no additional electronic forces.

```python
from atomfab_gym.simulation.decision_bounds import shared_rate_bounds

def compare_exposures(w0, w1, confirmed, trials, frozen_forecast):
    # Each w is a NumPy vector of collision hazards in inverse seconds.
    return shared_rate_bounds(
        [w0, w1, w1 - w0], confirmed, trials,
        forecast=frozen_forecast, alpha=.05,
    )
```

When the binary observation is verified intact, the third row concerns
the **difference of verified intact rates**. For a contrast of physical
damage rates, the missing products could take either interpretation.
One cannot subtract two ceilings to bound their difference.

### Convert evidence into a dwell limit

Let $w$ be the integrated collision counts at deadline $T$ including
all nuclei, all scattering bands and probe tails. The adverse hazard is
at most $A=\sum_i w_i-\min_{p\in\mathcal C}w^T p$ in deadline units.
Treating all confirmed intact outcomes as renewing and everything else
as damaging maximizes the chance of first damage when this binary
information alone is available. At damage cap $b$, a supported maximum
dwell is

$$
T\min\{1,-\log(1-b)/A\}.
$$

If $A=0$ use the full deadline. This protects the worst case for
a stationary beam blanked on the first nonreturn. It does not say an
extended pulse is worth using. Successful fabrication requires evidence
of progress as well.

To combine a separate exchange witness with intact evidence from a
disjoint band, reserve error probability for each. At the same chosen
dwell use the adverse marginal for each objective. Confirmed low-band
intact outcomes can all be returns for the damage ceiling. For the
progress floor they can all be nonprogress stops. The two marginals
need not be attained by the same chemistry.

## Prospective comparison

Use the original cold, periodic 48-atom GFN1-xTB protocol, 0.5 fs
Verlet, fixed +z 80 keV beam, 75° CM retention cutoff and an unforced
control per accepted study. In the lower band
$\sin^2(37.5°)\le x=\sin^2(\theta_{CM}/2)<0.75$, carbon contributes
126.9954 barn of the retained 154.6207 barn. Azimuth is sampled over
the full circle. The beam has 1.1 Å FWHM, 35 pA and a 1 ms maximum dwell.
For each probed carbon the 97 foci are the center and 24 directions
each at 0.1, 0.2, 0.3 and 0.4 Å. Use actual registered positions and
periodic flux. A weak tail never licenses deleting an unseen nucleus.

The forecast uses **only** one versus several neighboring Si atoms.
Fit on 13 historical panels, 17 struck carbons, with half-count smoothing.
With a single Si neighbor it predicted 0.722 intact, with several 0.174,
and pooling predicted 0.557. Historical leave-one-seed-out losses were
0.599 and 0.710 nats per impact for the grouped and pooled forecasts.
Common random directions were held out together. This score is exploratory.

* C, Si31 and Si27, reused the registered preparation where a high-band
  exchange had been found. Draw 24 fresh lower-band impulses at C30,
  seed 982721. This tests new impacts on an already chosen site.
* E, Si31, Si29 and Si43, lost the required coordination at Si43 upon
  preparation. Keep that cost. No irradiation or probabilities for E.
* F, Si31, Si29 and Si11, was fixed before seeing fresh outcomes.
  Its C30 has two Si neighbors and C32 one. Draw twelve independent
  impulses per carbon, seed 982723. The directional hypothesis was a
  larger confirmed intact fraction at C32. F is the fresh spatial test.

Allocate 0.025 to C and 0.025 to F. Each method is assessed as a
separate analysis. Fix the grouped mixture in advance for inference.
Comparison methods include a pooled prediction, no historical prediction,
two-sided exact fixed-size Bonferroni bounds, binary spending over all
sample sizes, and the older separate channel floors. The fixed-size
comparison cannot be monitored for early stopping.

## Fresh outcomes and the beam decision

Both unforced controls passed. Every confirmed intact mark was a return.
There were no verified exchanges or inversions in these 48 lower-band draws.

| Sheet and site | Return | Damage | Unresolved | Simultaneous intact interval | Dwell without evidence | Dwell with evidence |
|---|---:|---:|---:|---:|---:|---:|
| C at C30 | 12 | 7 | 5 | 0.190–0.810 | 39.89 µs | 47.06 µs |
| F at C30 | 5 | 0 | 7 | 0.061–0.859 | 37.41 µs | 39.21 µs |
| F at C32 | 10 | 0 | 2 | 0.337–0.997 | 39.52 µs | 53.99 µs |

Dwell is centered at the specified carbon with a 1% first-damage cap.
All unsampled cells can be adverse. Grouping got the direction on F right.
Its log loss was 0.662 versus pooled 0.671 there, but 0.803 versus 0.700
on C. Overall the pooled forecast did better, 0.685 versus 0.733.
Taking the grouped forecast literally would choose 95.01 µs on C.
Applying the empirical adverse completion to that pulse gives 1.42%
damage. This is a sample calculation, not a measured risk.

On F the estimated difference C32 minus C30 was +0.417. The joint
projection gives [−0.277, 0.877] versus [−0.522, 0.936] from subtracting
separate endpoints of the same region. Weighting by collision counts
at the two centers gives [−0.056, 0.177] extra confirmed intact marks
per ms **from the sampled cells**. Both signs remain possible. No
sequential method decided the direction or crossed either 0.50 or 0.75
for any individual intact fraction. There was no early stopping gain.

At C30, using separate channel floors supported 44.41 µs, unassisted
joint inference 47.37 µs, pooled 48.64 µs and fixed-size exact bounds
50.79 µs. Choosing the longest dwell after comparing methods would
invalidate the stated coverage.

### Stress test an earlier command

The earlier empirical library allowed 347.42 µs at C30 using just two
lower-band returns in that cell. On the independent 24 impacts, count
even the earliest competing collision as preempting known damage. If
the expected counts over that dwell are V for the sampled cell and W
in total, first damage has probability at least
$(V/W)(1-\exp(-W))p_D$. Substituting 7/24 gives 1.963%, with a nominal
one-sided 95% lower bound of 0.981% (exact binomial p = 0.0547 for
the 1% cap). The adverse empirical ceiling is 5.103%. These results warn
against treating that pulse as safe. They do not conclusively reject it.

In a separate 95% analysis, spend 0.04 across the four historical
upper-band pools and 0.01 on this fresh lower-band study. Keep the
C30 high-band witness of one exchange in eight. With equal error budgets
the guaranteed first progress rises from $1.946\times10^{-7}$ to
$2.256\times10^{-7}$, or $2.456\times10^{-7}$ with fixed-size exact
inference. Even granting the entire C30 lower band as returns, the
schedule ceiling on the guarantee is $9.888\times10^{-7}$ at the same
high-band floor. More precise clearance of that band alone cannot turn
the high-band observation into a useful success guarantee.

## Reverse the question and test for futility

The following **exploratory** test was developed after seeing the data.
Ask how much progress even a perfectly informed choice could make. Let
$m$ be a lower bound on the fraction of collision rate in one sampled
cell across a fixed menu. Let $d$ and $r$ be probabilities in that cell
of verified damage and disjoint verified nonprogress, including returns.
Treat all remaining collisions everywhere as progress. The instantaneous
progress to damage ratio is at most

$$
\frac{1-m(d+r)}{md}=\frac{1}{m z}-1,
\qquad z=\frac{d}{1-mr}.
$$

This also bounds the ratio of integrated first-event probabilities
because the two densities share survival up to the first nonreturn.
The inequality survives switching, randomization and early blanking
inside this menu. It does not cover hidden changes on a nominal return.

To lower-bound $z$, test $d+zm r\le z$ at each candidate $0<z<1$.
With D damages and R other nonprogress draws in a fixed pool of n, order
the data by $D/(n-mR)$, taking zero when D is zero. Relabeling an unknown
as either mark can only increase that statistic. A worst-case law is
therefore on the upper frontier, a mixture of two distributions.

* A draw from the first has damage probability $z$ and otherwise is free.
* A draw from the second has damage probability $z(1-m)/(1-mz)$ and
  otherwise is other nonprogress.

Condition on the number of second-type draws. The two damage counts
are independent binomials. Sum the exact upper tail including ties
and maximize over that number. This bounds the tail for **every**
mixture. Both endpoint damage probabilities increase monotonically
with $z$. Invert by bisection. The full denominator makes the test
conservative at any partial inspection of this fixed pool. Do not
increase the pool or choose the cell after looking without adjusting
the analysis.

```python
from atomfab_gym.simulation.decision_bounds import progress_ratio_limit

ratio = progress_ratio_limit(7, 12, 24, min_fraction=0.7289182738347213)
progress_upper = min(1., 0.01 * ratio)  # a 1% first-damage cap
```

For the 97 C30 foci, at least 72.89% of collisions are in the sampled
cell. The nominal 95% progress upper limit is **4.735%**, versus 6.289%
using separate exact limits on damage and all nonprogress, and 8.417%
using damage alone. This is an upper bound on achievable progress under
the model, distinct from the tiny lower guarantee above. At the center
alone the upper limit is 4.152%. Downgrading one or two damage labels
to unknown relaxes the menu result to 6.842% or 10.640%. Bonferroni
allocation over 20 historical and fresh site panels gives 10.094%,
without accounting for retrospective method development. Of seven
panels with observed damage the direct test beat damage alone on five.
It gave no exclusion on either F site. No method here establishes a
universal beam policy.

Retrospectively replay 2,048 random orders of the 24 C draws. Charge
the unforced control and complete costs of inspected draws. At a 10%
progress requirement and 1% damage cap the joint test rejected after
20.30 draws on average (85.7% of full cost), versus 21.89 (92.7%)
for damage alone. At 5% it needed 96.2% of full cost and damage alone
could not reject. At 20% damage alone was cheaper, 67.7% versus 69.3%.
These are different inspection orders of the same data. They do not
provide additional experimental replication.

## What was physically verified?

For the seven C damage events the struck carbon lost a C–C bond.
Its former neighbor gained a bond to Si31. The struck atom was
two-coordinate and Si31 four-coordinate. Four involved C29 and
three C41. The larger instantaneous extension rate of the two
initial C–C bonds selected the lost edge in all seven. This post hoc
observation is conditional on a break. It did not predict how often
breaks occur. The five ambiguous cases also lost a bond but ended
with balanced changes of two edges after relaxation. They stay unknown.
All 12 and the control kept their original verdicts and minimized
graphs in an additional 320/480 fs check. Maximum restart force
difference was 0.000302 eV/Å and energy excursion was below 0.013 eV.

For two earlier GFN1 examples of the first motif, independently relax
both reactant and product at PBE, GPAW LCAO DZP, 300 K electronic
occupations, Γ, nominal 0.20 Å grid and 64 Å cell height.

* On B the same defect survives relaxation. Its formation energy
  is 4.657 eV versus 3.540 eV at GFN1 and 11.462 eV delivered recoil.
  Changing the grid to 0.16 Å at fixed positions gives 4.655 eV.
  With 2 × 2 × 1 k sampling it gives 4.490 eV and a maximum product
  force of 0.806 eV/Å. The structure needs further convergence checks.
* The second product failed the 0.02 eV/Å test after 120 steps
  (0.241 eV/Å). This is an unresolved PBE comparison.
* For the smallest confirmed recoil on each C branch (7.694 and
  9.977 eV), PBE single points on the GFN1 geometries cost about
  3.19 eV above the corresponding GFN1 geometry of the reactant at Γ,
  3.01 eV at 2 × 2 × 1. Residual product forces reach 1.24 eV/Å.
  Energy alone does not establish access to either product.

All four earlier PBE trajectories with the same sampled lower-band
impulse returned, whereas GFN1 gave two returns, one damage and one
unknown. That was a single matched random direction across geometries.
Neither the stationary checks nor the small paired comparison validate
a damage probability. [Susi et al.](https://arxiv.org/pdf/1407.4274#page=2)
describe four-coordinate Si occupying a divacancy. The simulated
undercoordinated carbon is still present here. The structures cannot
be equated from Si coordination alone. The instantaneous blanking
assumption also needs independent validation. For example,
[Tripathi et al.](https://arxiv.org/pdf/1712.08755#page=4) used a
150 ms detector average in a different experiment. The microsecond
limits here are model sensitivities, unsuitable as microscope settings.

## Cost and reproducibility

* Counting the reused C preparation at zero marginal cost, both
  unforced controls, F preparation and the rejected E preparation,
  complete verification took 26,093 GFN1 electronic evaluations and
  10,072 summed worker seconds. The existing first-window screen
  for any resolved product retains 25,453. Asking only about intact
  evidence would retain 18,354 and 7,055 seconds, a **29.7%** saving
  in calls at identical binary marks. This retrospective saving
  sacrifices the damage witnesses needed for the reverse test.
* The additional delayed study cost 4,866 calls and 2,075 worker
  seconds. Allocated time for the electronic studies totaled 24.45
  CPU-hours including 17.59 for PBE and two failed static launches.
  These totals exclude queueing, statistical replay, tests and earlier
  library construction. Allocated time includes unused cores.
* Enumerating adaptive observation paths through 24 draws for 11
  Bernoulli pairs gave a largest crossing probability of 0.03164
  at nominal 0.05. On 100 independent two-dimensional optimization
  checks the absolute discrepancy was below $1.1\times10^{-14}$.
  The ratio tests also enumerate all outcomes of five draws across
  three collision fractions and a grid of trinomial laws. These
  checks concern inference only.

The local archive `dose-9ucuJhyp-full.tar.gz` contains the study plans,
acquisition records, stored trajectories, electronic checks, package
snapshot and numerical comparisons. Run `bash run.sh` on a fresh
extraction to verify the records and regenerate the 20 tables.
No generated probability has been installed into the simulator.
