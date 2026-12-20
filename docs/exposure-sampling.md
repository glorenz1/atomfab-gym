# From quantum impacts to finite beam exposures

**Use a fixed budget set by the beam schedule.** Transfer the electronic
calculation and the sampling rule between layouts. Compute new outcomes
on each accepted preparation. Track exactly which exposures the evidence
can support. In the two new tests a screening model recognized many
returns on one sheet and few on the other. It saved little work overall
and had a weaker guarantee for undetected reactions.

Across the two sheets, the same 80 paired impacts took 21,129
worker-seconds with the original wheel and 6,370 with the accelerated
calculation. Charging the build and an analysis allowance gives a
3.12× speedup. All five historical exchanges reproduced. Neither new
sheet supplied a verified exchange.

This is an offline experiment. It assumes independent impacts after
return to the same basin and stops at the first change or censoring.
It does not establish a general reaction model for unseen structures.

![Measured work and weighted verified outcomes on two preparations. Screening is slower on B.](exposure-sampling.png)

Bars compare the same sampled impacts. The right panel uses the full
verification results. The audit has weaker rare-event guarantees.

## Experiment

Prepare two previously untested four-Si site sets on a periodic 4 × 3
sheet of 48 atoms. Use 1.42 Å C–C spacing, 64 Å cell height, Si initially
0.7 Å above the lattice, stationary nuclei and 300 K electronic occupations.
Require a registered intact minimum within 400 LBFGS steps at 0.001 eV/Å.
Use the stock minimum for both solvers and a separate unforced control
on each. Reject (31,29,8,15), (31,29,4,26) and (31,29,4,10) under the
original checks. The second arm includes their preparation costs, even
the last one prepared concurrently with the successful replacement.
Alternative layouts after the first two failures were selected for
spatial separation before examining new outcomes.

| Sheet | Si IDs | Si neighbors of struck C30 | Scattering seed |
|---|---|---:|---:|
| A | 31, 7, 13, 24 | 1 | 612083 |
| B | 31, 29, 1, 24 | 2 | 612084 |

Use normal incidence along +z at 80 keV. Retain center-of-mass angles
of at least 75°. The existing inverse scattering sampler gives 154.621
barns per struck carbon. Set the upper band at
$x=\sin^2(\theta/2)\ge .97$ and divide the rest into equal cross
sections at $x= .52643781$. The masses are .492077, .492077 and
.015846. Take 16, 16 and 8 independent draws respectively, uniform
in azimuth. The high band contains the five earlier exchanges. The
design protects at least the variance and zero-hit sensitivity of 32
independent unstratified draws even if every new exchange occurs
elsewhere. Each solver gets identical impulses and the original
0.5 fs Verlet, 16 fs verification holds ending at 160 and when
required 320 fs, image and energy checks, relaxation to 0.02 eV/Å
and outcome-only stopping rule.

### Outcomes per retained C30 collision

| Sheet | Returns / damage / unresolved by increasing band | Weighted return | Damage | Unresolved | Verified exchange |
|---|---|---:|---:|---:|---:|
| A | 16/0/0 · 8/1/7 · 0/0/8 | 73.81% | 3.08% | 23.11% | 0 |
| B | 5/2/9 · 0/4/12 · 0/8/0 | 15.38% | 20.04% | 64.59% | 0 |

Neither sheet recorded a verified inversion. All eight high-band
impacts on A were unresolved. Six lost bonds failed the relaxed
damage criterion. All eight on B verified damage. Do not count
either as evidence of exchange. These are two preparations with
several differences. Neighbor count alone cannot explain the contrast.

Simultaneous 95% sampling limits on each sheet separately give
0–15.49% for **verified** exchange on either sheet. If unresolved
products can include exchanges, the upper limits increase to 51.45%
and 87.30%. Damage mark limits are 0.005–23.65% and 4.20–47.96%.
These are wide despite deliberately oversampling the upper band.

### Cost at matched fidelity and precision

All 80 fresh pairs agreed on labels, exchanged IDs and the damage
diagnostics of resolved products. The two extra paired impacts below
also agreed. Each solver made 45,554
electronic evaluations for the primary comparison. Both give the
same point estimates and intervals. With zero mismatches the
one-sided 95% upper limit for an outcome discrepancy is still 8.80%
per sheet under the physical angular weights. No claim of identity
on other configurations follows.

| Design | Sheet | Original wheel, s | Accelerated, s | Ratio |
|---|---|---:|---:|---:|
| 40 impacts | A | 9,755 | 2,807 | 3.48× |
| 40 impacts | B | 11,374 | 3,564 | 3.19× |
| 28 impacts for 25 commands | A | 6,575 | 1,919 | 3.43× |
| 28 impacts for 25 commands | B | 8,083 | 2,595 | 3.12× |
| Poisson, 27 realized | A | 6,545 | 1,909 | 3.43× |
| Poisson, 27 realized | B | 8,334 | 2,664 | 3.13× |

These are summed single-thread worker seconds from the paired jobs.
They include the shared stock preparation (74 and 268 s), controls, dynamics,
the original outcome-only verifier, minimization and trace writes.
The smaller studies reuse subsets of the same jobs. Do not add the rows.
On the 40-impact comparison the pooled speedup is 3.32×.
The 95% paired bootstrap ranges, resampling 5,000 times within bands
at fixed preparation cost, were 3.45–3.50×
and 3.07–3.31×.
They describe variation over these impacts, not future hardware.

The accelerated build and initial timing probes cost an additional
392 allocated CPU-seconds once (49 s on eight CPUs). Charging all of
that plus ten seconds for analysis to these two accelerated runs
alone still gives 3.12×. The two 225-command sweeps,
library assembly, confidence bounds and checks took less than this
allowance. The first build used cached source dependencies. Under
Slurm, nominal single-thread tasks received two allocated CPUs.
Across all experiments, failed attempts, diagnostic builds, reference
runs, extra checks, staging and tests the scheduler recorded 82,560
allocated CPU-seconds (22.93 CPU-hours), excluding the final
packaging and archive replay. The final Python 3.11 suite passed 485
tests. These costs are unrelated to simulated dwell or MD duration.
The implementation remains experimental. Solver changes are shipped
only as source transformations in the local archive.

### Did selectively resolving predicted returns help?

Repeat the [sparse electronic and basin screen](return-audit.md) on
the first two bands only. Use 19 exact force queries through 9 fs,
38 electronic corrections to predicted positions through 160 fs,
a reconstructed hold, and a cheap force-off minimum when the hold
suggests recovery. Verify all flagged cases, the entire upper band
and a random quarter of predicted returns per remaining band, rounded
up with a minimum of two when possible. Use independent audit seeds
179200, 179201, 179240 and 179241. The estimate weights each audited
group by its original size. No approximated trajectory enters the
library. No credit is taken for sharing an electronic prefix.

| Sheet | Returns forecast / screened | Audited returns | Total verified | Screen seconds | Total seconds | Full accelerated verification |
|---|---:|---:|---:|---:|---:|---:|
| A | 24/32 | 6 | 22 | 311 | 2,161 | 2,807 |
| B | 5/32 | 2 | 37 | 322 | 3,751 | 3,564 |

A separate full census found zero false returns among these 29. Thus
both estimates matched the census, with zero *observed* added variance
from subsampling. This does not establish perfect sensitivity. The
earlier study missed unresolved outcomes. The audit's simultaneous
upper limits on verified exchange were 85.56% and 48.28%, using
hypergeometric and binomial inversion with the error budget divided
across bands. A simple sufficient design for matched worst-case
discovery power is four independent audited blocks sharing preparation.
Using the observed workload mix gives projected costs of 2.93 and
3.93 times direct accelerated verification. This is a conservative
comparison, not an optimality bound. Acquiring the earlier fit from
scratch would add [60,680 seconds for trajectories and 93 seconds
for fitting](quantum-response-transfer.md), before their preparation.


## What can we infer for an actual beam command?

This secondary analysis reuses the same evidence. It is retrospective.
Use a stationary 35 pA, 1.1 Å FWHM Gaussian, 30 mrad convergence,
normal incidence, 1 ms dwell. Vary the focus in a 5 × 5 grid
±0.8 Å in x and y centered at C30 and its relaxed z coordinate.
The hazard of a retained impact on C30 peaks at 246.363/s. Keep all
other sites as an unmeasured competing risk. This is a **first**
change calculation. It does not predict a succession of reconstructed
states or recovery after later irradiation.

The two designs below target the variance of 100 independent fresh
exposures at each position. Both choose sample sizes from the collision
law alone. Both use one set of impacts per sheet for all 25 positions.
The proofs and the different stopping rules are given below.

* **Fixed counts.** Take 13, 13 and 2 impacts. The variance ceiling is
  equivalent to at least 107.23 fresh exposures per command with the
  same censoring. The chance of an additional censoring event from
  running out of records or exceeding the hit limit is below
  $9.9\times10^{-9}$ per command.
* **Random counts.** The Poisson design requests 24.636 impacts in
  expectation. The independent schedule seed 20261219 requested
  9, 17 and 1 on both sheets. We acquired the extra middle-band
  trajectory per sheet on both solvers. The other draws are fixed
  prefixes of the original design. The allocation is shared across
  sheets, so keep comparisons paired. The estimator averages to the
  correct model law over new counts and outcomes. On B the conditional
  estimate of blanking at the center was 75.87%, below even the known
  zero-collision probability of 77.02%. The random count can move a
  point estimate outside physical bounds for one realization. We
  retained this result and recommend the fixed design for reporting.

| Fixed design at C30 | Blank or return | Damage | Unresolved measured | Unmeasured | 95% limits allowing unknown exchanges |
|---|---:|---:|---:|---:|---:|
| A | 90.82% | 0.89% | 5.72% | 2.57% | 0–15.20% |
| B | 79.19% | 4.51% | 14.98% | 1.32% | 0–21.27% |

No measured exchange appeared. The limits refer to the possible
underlying first cause with unidentified products, conditional on the
model. **Equal variance does not establish adequate rare-event power.**
At the center only about one in four 1 ms commands even proposes
a retained collision. At longer dwell, increase the budget or accept
censoring. We also evaluated 225 commands per sheet with three widths
and three dwell times, retaining all censoring terms. The largest difference in first-mark probabilities between
the solvers over these 450 commands was zero. The short-dwell
precision claim does not extend to that whole sweep.

If all 25 positions were evaluated separately for 100 exposures each,
the expected numbers of C30 verifications are between 178.8 and 199.8
on A and between 182.2 and 199.8 on B. The lower bound counts only
the first collision when it is on C30. The upper bound includes
every C30 arrival even after stopping. These are mathematical cost
bounds, not measured runs. A better comparator couples all commands
by thinning one common Poisson schedule. That already needs at most
24.636 expected C30 calculations before early stopping. Against this
comparator there is **no demonstrated reduction in sample count**.
The advantage of analytic averaging is a reproducible probability
estimate, with no extra simulation noise from assigning events to
commands or ordering them in time.


## Let the exposure set the budget

Consider just one registered preparation. For a beam command a, integrate
each retained collision hazard over its dwell to get expected counts
$\mu_{ah}$. Keep the unmeasured nuclei in the race. A collision there
censors the calculation. A measured collision draws an independent mark
in its cell. Only a verified return renews the initial state. Neither
chemical reversibility nor thermal equilibration follows from that rule.

### Fixed counts

Draw $n_h$ independent records in each measured cell. Randomly permute
each list and use the next record whenever that cell wins a collision.
Stop on the first non-return, including an unresolved record. Censor a
request for an empty list. A request for record 1 of a wholly missing
cell is unmeasured. A request after consuming a list is exhausted.

Average over **all** clock realizations and permutations using
`EventLibrary.finite_probabilities`. This is a form of
[averaging over subsamples](https://eml.berkeley.edu/~bgraham/Teaching/CEMFI_August2015/Lecture_4_U_Statistics.pdf).
With $r$ returns in a list of $n$, the probability that the first $k$
are all returns is $(r)_k/(n)_k$ with falling factorials. The next mark
has conditional probability $c_j/(n-k)$ for a stopping type with count
$c_j$. Multiply by the corresponding powers of the cell's share of the
total hazard. Divide each coefficient by $k!$ so convolution interleaves
the cells in all orders. Weight $k$ returns followed by blanking with
$P(K=k)$ and a stop on the next collision with $P(K>k)$, where $K$
is Poisson with mean total retained exposure. A request beyond 128 hits
by default is a separate limit. All terms are nonnegative.

Before seeing the records this gives exactly the average law of fresh
independent verification **with those censoring rules**. The error from
running out of measured records or hitting the numerical limit is at most

$$
\sum_h P(\operatorname{Pois}(\mu_{ah})>n_h)
+P(\operatorname{Pois}(\mu_{a,\mathrm{all}})>128).
$$

This bound does not cover unresolved trajectories or missing nuclei.
The original `probabilities` answers a different question. It uses the
empirical distribution with replacement. For example, if the change
probability is $p$ at one site, the plug-in estimate of $1-e^{-\mu p}$
is biased downward on average by concavity. Both calculations are
available. No change to the simulation clock is required.

**Variance guarantee.** Let $X$ be the array of independent records,
$S$ the independent complete collision schedules and permutations,
and $Y$ any bounded observable of the stopped exposure. The estimator
is $T(X)=E_S[Y\mid X]$. For a fixed schedule reveal records in a fixed
order. Write $D_i$ for the difference in conditional expectations
before and after revealing record $i$. These increments are orthogonal
over $X$. If record $i$ is absent from the schedule even before early
stopping, $D_i=0$. Thus by Cauchy–Schwarz over schedules,

$$
\operatorname{Var}(T)
=\sum_i E_X[(E_S D_i)^2]
\le \max_i P_S(i\text{ scheduled})\sum_i E_{X,S}[D_i^2]
\le \max_{h:n_h>0}\frac{\mu_{ah}}{n_h}\operatorname{Var}(Y).
$$

A record in h is scheduled with probability at most
$E[\min(K_h,n_h)]/n_h$. This proof requires independent records.
To bound the variance by that of $B$ independent fresh exposures, take
at least $\lceil B\max_a\mu_{ah}\rceil$ records per measured cell and
increase counts where needed for the exhaustion tolerance. This is a
variance comparison for each command. It supplies no independent trials
across commands and no relative-error guarantee on a rare mark.

### A random budget with no exhaustion

For the same commands take independent Poisson counts with means
$L_h=B\max_a\mu_{ah}$, fixed before seeing outcomes. Compute every
requested mark. Assign each to one of B independent schedules uniformly,
give it a uniform arrival time fraction and accept it with probability
$B\mu_{ah}/L_h$ for command a. By Poisson splitting, each schedule has
exactly the intended measured collision law. Share the candidate
schedules across commands. Compete against the missing hazard separately.
Average out assignment, acceptance and times. Conditioning reduces
variance for **any fixed linear contrast** of these paired commands
relative to averaging the B fresh coupled schedules. This result includes
randomness in the number of calculations. Fixing the counts afterwards,
discarding excess requests or choosing a favorable seed invalidates it.

At a single cold site only the flux varies, so $q=\mu_{ah}/L_h$ is
independent of band for this design. Ignore verified returns after paying
for them. If there are $m$ remaining marks and the missing mean is $u$,
blanking has probability $e^{-u}(1-q)^m$. A missing hit wins with
probability $u\int_0^1 e^{-us}(1-qs)^m ds$. Split the remainder among
the $m$ stopping marks in proportion to their counts. The study uses a
binomial mixture over accepted counts and checks it by quadrature.
Enumerating two independent Poisson mark counts on four analytic cases
recovered the known laws within $9\times10^{-16}$ and satisfied the
covariance bound. This tests the mathematics only.

### Statistical and physical uncertainty

For fixed counts, normalize the measured cross sections to masses $w_h$.
A hit in band h contributes $a_h=w_h/n_h$. Set $m=1/\max_h a_h$.
For any binary mark with total probability $p$, stratification gives
variance at most $p(1-p)/m$. The chance of zero detections is at most
$(1-p)^m$ by concavity of log. Indeed, by convexity of the log moment
generating function, each weighted Bernoulli contributes at most
$m a_h\log(1-p_h+p_h e^{t/m})$ to the log transform. Summing and
applying Jensen in $p_h$ gives the binomial Chernoff bound with size m.
Invert it on both sides. For zero detections maximize $\sum w_h p_h$
subject to $\sum n_h\log(1-p_h)\ge\log(\mathrm{tail})$.
The maximizing $p_h=\max(0,1-c n_h/w_h)$ gives the sharper zero limit.
Use the complementary result for all successes.

For Poisson budgets, each mark count has marginal mean $p\sum_h L_h$
here because all bands share a common flux multiplier. Invert Poisson
tails. For each preparation and design split 5% over both tails of the
five marks and the union of exchange with unresolved. Propagate this
one simultaneous set through the competition of hazards for all foci.
Treat unmeasured and unresolved collisions as possible causes or
returns when forming physical limits. The per-command probabilities
keep both as distinct stopping categories. Intervals are conditional on
the model and angular cut. They exclude electronic model discrepancy.

## Transfer the computation, keep the chemistry

The experimental provider accelerates the existing
[tblite 0.8.0](https://pypi.org/project/tblite/0.8.0/) GFN1-xTB
calculation. It is a separate local build, with its own protocol
identifier. It changes no parameter, electronic convergence tolerance,
time step, product criterion or Gymnasium default.

* When the entire dipole and quadrupole potential arrays vanish, their
  integral derivatives multiply exact zeros. Use the existing overlap
  derivative for the force contraction. Retain the original forward
  integrals and electronic observables.
* In the [reciprocal part of the periodic sum](https://manual.gromacs.org/current/reference-manual/functions/long-range-electrostatics.html),
  compute sine and cosine once per site and wave vector. The cosine of
  a phase difference is an inner product of the two site vectors. Form
  the two weighted matrices for the existing Coulomb kernel with dense
  matrix multiplication. For the contracted gradient and strain, apply
  the two symmetric charge contractions to the site vectors before
  differentiating. The second contraction retains the dependence on both
  shells' Hubbard parameters. Keep all original reciprocal modes,
  direct-space terms and self terms. Batch special-function evaluation.
* The transferable object is the electronic calculation itself. No
  donor forces, bond decisions or outcome labels are copied to a new
  layout. This still requires electronic solves during verification.

On 12 identical frames per size the median single-core seconds per force
call were as follows. All source builds used sequential MKL, GCC 13.4
with Haswell instructions and no unsafe fast-math transformations.

| Sites | Original wheel | Unchanged source build | Overlap derivative | Also reciprocal and tensor changes | Also vector functions |
|---:|---:|---:|---:|---:|---:|
| 48 | .522 | .321 | .243 | .180 | .136 |
| 60 | .786 | .439 | .331 | .237 | .189 |

A substantial part of the gain comes from compiler and library choice.
Compared with the wheel, maximum absolute differences on these frames
were below $2\times10^{-12}$ eV in energy, $2\times10^{-13}$ eV/Å in
forces, $10^{-15}$ eV/Å³ in stress, $2\times10^{-13}$ elementary
charges and $2\times10^{-14}$ in bond order. An independent clean build
of the accelerated code reproduced all five numerical arrays exactly.
These checks cover this implementation and these small C–Si cells only.

### Independent checks

Replaying the [three earlier 60-site sheets](reaction-networks.md)
reproduced 30 returns, five exchanges, four damage marks and 69 unresolved
outcomes in 108 trials, including the five exchanged identity pairs.
The largest difference in an exchange product coordinate was
$5.2\times10^{-8}$ Å. None of the 108 trajectory hashes matched.
The 54,028 electronic evaluations including controls and preparation
took 10,316 worker-seconds against 33,881 from the earlier campaign.
This historical timing comparison includes different machine loads.

Compare the 12 prespecified common angular draws from the independent
GPAW PBE and GFN1 archives on four other sheets. The electronic methods
use their own prepared minima and 1 and 0.5 fs steps respectively.
Two returns and one damage were resolved identically. Six were
unresolved in both. GFN1 called one PBE return damage and left two
other PBE returns unresolved. None of the 12 PBE draws verified an
exchange. The separately selected PBE exchange in the
[paired audit](adaptive-sampling.md) cannot be added to that random
sample. The [observed 60 keV Si jumps](https://arxiv.org/abs/1407.4274)
support the mechanism. They supply no rate calibration for either
four-silicon sheet here.

## Using the offline interface

This example uses the packaged, controlled single-Si archive. The budget
is for a new, independent study. It cannot retroactively make adaptively
selected records independent.

```python
from importlib.resources import files
from atomfab_gym.physics.probe import ScanningProbe
from atomfab_gym.simulation.quantum_events import EventLibrary
from atomfab_gym.simulation.recoil_sampling import exposure_allocation

path = files("atomfab_gym.data").joinpath("recoil_80keV_xtb_single.json")
bank = EventLibrary.load(path)
probe, focus, dwell = ScanningProbe(), bank.positions[32], .001
hits = dwell * bank.hazards(probe, focus)[0, 32]
print(exposure_allocation(hits[None, :], exposures=100))
print(bank.finite_probabilities(probe, focus, dwell, pair=(0, 32)))
```

Use one row of expected hits per command, all on the same preparation.
The columns must refer to the same cells for every row. Generate the
chosen independent records with `RecoilStudy.draw` and the regular
verifier. Use `stratified_indicators` for the fixed-count analysis.
Pass successes and total draws including failures. Keep randomized
screen audits separate. Their inverse sampling weights cannot be treated
as repeated observations in a library.

### Reproduction

The local archive `measure-TqJrAPNB-full.tar.gz` contains the Gym source
snapshot, electronic source transformations, fixed protocols, all
measured traces and minima, independent reference banks, calculations,
per-job costs and checksums. In a clean extraction use `bash run.sh`
to repeat the probability and timing analysis. Use `bash run.sh full`
to additionally replay the numerical verification and sparse forecasts.
The archive README gives the optional fresh calculation commands.
