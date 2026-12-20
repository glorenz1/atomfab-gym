# How accurately must we know the beam response to choose a move?

A command can be near optimal even when its probability of success is
poorly known. The converse matters too. A reliable ranking can still
leave too little time to finish fabrication. This study separates the
**choice**, the **chance of completing the task** and the **evidence
supporting the physical model**.

The functions in [decision_bounds.py](../atomfab_gym/simulation/decision_bounds.py)
are offline calculations. They do not replace any rates, train a controller
or change a Gymnasium transition. The two settings below have different
scientific support.

* An isolated substitutional Si at 55–60 keV has a conditional spatial
  model with repeatable successors. Here we can bound multi-step decisions.
* For interacting Si at 80 keV we have electronic trajectories at individual
  preparations. Here we can compare commands up to the first event. A
  successor would need its own evidence.

## 1. Remove the absolute clock from a planning problem

**Question.** With a fixed number of equal-duration commands, which
neighbor should we aim at to reach a target before loss? In the isolated
model each command can miss, cause an exchange or cause loss. Conditional
on an exchange the three spatial probabilities are the incident fluxes
on the neighboring carbons divided by their sum. The common exchange
cross section cancels. Compute the fluxes at the actual focus including
periodic images. Keep the conditional spatial probabilities separate
from the number of chances to move.

First suppose the sequence of misses, moves and terminal loss is
independent of the spatial choices and branching outcomes. Imagine
drawing this sequence before the run and hiding it. Let K be the number
of moves available before loss or the command limit. K can have **any**
distribution. Give a comparison planner the advantage of knowing K.
With target absorbing, its optimal reach probability in k moves is

$$
V_0(s)=1\{s=g\},\qquad
V_k(s)=\max_a\sum_j B_{saj} V_{k-1}(d_{sj})\quad(s\ne g).
$$

Here B is the exchange-conditional law and d lists destinations. For a
fixed spatial choice table, replace the maximum by that choice to get
$U_k$. Its regret in completion probability is at most

$$
\max_{0\le k\le H}\big(V_k(s)-U_k(s)\big)
$$

for any such clock. Condition on K, bound by the informed planner, then
average. A common maximizing action across all k, if one exists, maximizes
the sum of the action values. Use that sum to propose a table and compute
the actual gap even when no common maximizer exists. An initial state
farther than H moves from the target can have zero gap and zero success.

**Small departures from a common clock.** Let $A_{sa}$ be total flux
on the three neighbors. For an exponential race, the miss probability is
$\exp(-c A_{sa})$ for a common unknown scale c including dwell. Suppose
the proportion of exchanges among hits is constant. The derivative of
$\exp(-\exp(x))$ has magnitude at most $1/e$. Replacing all activities by
the midpoint on the log scale changes each command law by at most
$\operatorname{range}(\log A)/(2e)$ in total variation, uniformly over c.
Couple up to H commands and charge both the candidate and the optimal
planner. Add $H\operatorname{range}(\log A)/e$ to the gap. The result is
conditional on the specified branching kernel and fixed dwell. It gives
no license to vary dwell, omit damage, or carry the kernel to different
local chemistry.

### Reproduce the spatial check

```python
import numpy as np
from atomfab_gym.environments.lattice import Lattice
from atomfab_gym.physics.literature_rates import EFFECTIVE_FWHM_A, normal_flux
from atomfab_gym.physics.probe import ScanningProbe
from atomfab_gym.simulation.decision_bounds import opportunity_regret

lat = Lattice(4, 3, bond=1.42)
x, d = lat.positions, lat.neighbors
probe = ScanningProbe(fwhm_A=EFFECTIVE_FWHM_A, dwell_s_per_unit=1.)
flux = np.array([[normal_flux(probe, x[ns], x[c], lat.box, lat.pbc)
                  for c in ns] for ns in d])
activity = flux.sum(axis=2)
cert = opportunity_regret(d, flux / activity[..., None], 18, 12,
                          activity=activity)
print(cert["bound"].max())
```

### Isolated-Si results

Use all initial sites, full optima at each finite horizon and targets
18 on 4 × 3 and 8 × 6 sheets and 93 on the larger sheet. Freeze choices
at the nominal effective 2.982 Å FWHM for each geometry and horizon.
Re-evaluate at nominal and ±10% width. The width perturbations and
threshold alternatives are sensitivities, without statistical weights.

| Check | Maximum loss in completion probability |
|---|---:|
| 12 moves, all three tasks, known exchange count, three widths | < 10⁻¹³ |
| Including arbitrary common clock and flux variation, nominal, 4 × 3 | ≤ 1.44 × 10⁻⁷ |
| Including flux variation, all 12-command cases | ≤ 2.51 × 10⁻⁶ |
| Known number of moves, first shortest neighbor in lattice order | up to 0.0744 |
| 32 moves, 8 × 6, target 93, nominal | 0.000472 |
| 32 moves, same task, worst tested width | 0.000738 |

The 32-move example shows the limit of simultaneous optimality. The
gap to a planner told the number of opportunities can be positive even
if no tested realistic clock realizes that gap.

Check independently with the actual finite-duration Bellman recursion,
including every miss, every off-target move and loss. At 55, 57.5 and
60 keV use fitted or DFT thresholds from the existing literature model
and 1 or 3 seconds per command. Over 108 twelve-command combinations the
largest loss against the optimum knowing the clock was 4.91 × 10⁻¹¹ or
less. The shortest-neighbor baseline lost up to 0.00991. Constructing
the choices, including flux evaluation, took 0.023 s on 48 sites and
about 0.08 s on 192 sites in one CPU run.

For site 31 to 18, 12 one-second commands at nominal width and 35 pA,
the fitted model predicts completion probabilities 0.00004235 at 55 keV
and 0.06096 at 60 keV. The same spatial decisions with DFT thresholds
give about 1.49 × 10⁻¹³ and 5.48 × 10⁻⁸. The DFT thresholds are inputs
to this model, not a new DFT irradiation simulation. At each energy
1,000 public Gym runs with the fitted model, reset seeds 819272–820271,
gave 1 and 65 completions and 0 and 22 losses respectively. These runs
check implementation consistency only. [Tripathi et al.](https://arxiv.org/abs/1712.08755)
report important discrepancies between calculated and fitted thresholds.

## 2. Compare commands using shared quantum evidence

An [adaptive sample](adaptive-sampling.md) can target a rate. Here
the target is a **difference between commands**, related to
[transductive experimental design](https://proceedings.neurips.cc/paper_files/paper/2019/file/8ba6c657b03fc7c8dd4dff8e45defcd2-Paper.pdf).
The measurements are randomized recoil inputs. Decisions are beam
commands, which can be different from the inputs we measure.

For a fixed preparation at fixed energy and normal incidence, let
$w_{ai}$ be the expected number of retained collisions before thinning
for command a and cell i, including dwell. Cells index thermal phase,
struck nucleus and scattering band. Take these directly from
`EventLibrary.hazards`. A change in focus or dwell changes w. Each
cell's conditional product probabilities are common to the commands.
A different energy, geometry, velocity law, support or force provider
requires a separate calculation.

Score a prespecified progress event +1, damage −1, another stopping
event or timeout zero. A verified return renews the process. The
definition of progress must stay identical across commands. Let $y_i$
be expected signed score per collision and $r_i$ the chance of a stop.
The exact score at the first event is

$$
Y_a=w_a y,\quad R_a=w_a r,\quad
F_a=Y_a f(R_a),\quad f(x)=\int_0^1 e^{-tx}dt.
$$

Given lower probabilities for the four disjoint outcomes in each
cell, the remaining mass $u_i$ may be distributed arbitrarily among
them. Never drop failed or missing trials. The support interval for
$Y_b-Y_a$ uses center $(w_b-w_a)y_{known}$ and radius
$\sum_i |w_{bi}-w_{ai}|u_i$. With independent random cells and a
common sample in each, the variance estimate of the signed differential
rate uses **squared weight differences** times within-cell sample
variances divided by counts. Separate simulations instead use the sum of
squared weights. These formulas concern linear rates. Use the nonlinear
clock for the actual decision.

### Controlling the first-event comparison

Factor $F_b-F_a=f(R_b)(Y_b-qY_a)$ with $q=f(R_a)/f(R_b)$.
Use the individual ranges of $R_a,R_b$ and their shared difference
to enclose q. The derivative of log f is minus a weighted mean of
time on [0,1], hence between −1/2 and 0. At a fixed q the largest
possible bracket is bounded by

$$
(w_b-qw_a)y_{known} + \sum_i |w_{bi}-q w_{ai}|u_i.
$$

This is convex in q, so evaluate both endpoints. Multiply by the
appropriate live-fraction limit according to sign. Intersect with
separate score bounds. Assigning all residual mass to positive or
negative stops according to the sign at the all-stopping live fractions
gives an attainable witness for each contrast. A witness tests what
the available evidence permits, not whether that chemistry occurs.

For each candidate take its largest upper gap to a rival. Minimize this
worst regret. If the minimum exceeds the chosen tolerance the result
is inconclusive. If even the smallest worst witness exceeds it, no
deterministic command can meet the tolerance under the stated ambiguity
set. The study also minimizes the upper gap over randomized choices
using a linear program. This draws a command once per fresh preparation,
with no guarantee on the realized choice in a particular attempt.

```python
from atomfab_gym.simulation.decision_bounds import (
    channel_floors, first_event_regret, first_event_variation,
)

def compare(bank, probe, focuses, seconds, counts, trials):
    if not bank.controls_passed:
        raise ValueError("Failed or missing control")
    # Columns are progress, damage, other terminal, verified return.
    # Use the flattened phase, atom, angular cell order of hazards().
    w = np.array([bank.hazards(probe, x).ravel() for x in focuses])
    w *= np.asarray(seconds)[:, None]
    w = np.vstack([w, np.zeros(w.shape[1])])  # blanking
    lower = channel_floors(counts, trials)
    return first_event_regret(w, lower), first_event_variation(w)
```

The supplied confidence function uses one-sided exact binomial limits
with error spending proportional to $1/[n(n+1)]$ at sample size n.
The union bound covers all rows, four columns and all times. This is
one conservative approach to [time-uniform inference](https://arxiv.org/abs/1810.08240).
The sampling order inside each cell must be independent of its unseen
labels and features. A prespecified unmeasured region can be assigned
zero lower probabilities. Splitting error across the two sheets and
three targets gives family coverage of at least 95% for all the beam
queries at once, conditional on the verifier and dynamics. This is
different from identifying an unknown physical product with a known
zero-credit stop in an empirical archive.

## 3. Transport an error bound without a trajectory

Two commands can be compared even when every product distribution is
unknown. Set

$$
d(a,b)=\max\left\{\sum_i(w_{ai}-w_{bi})_+,\;
                       \sum_i(w_{bi}-w_{ai})_+\right\}.
$$

For **any** common terminal mark law in each cell, including arbitrary
return probability, the total variation between the two first-mark
laws (including timeout) is at most $1-\exp[-d(a,b)]$. This bounds
the difference in any event probability. Multiply by two for the
signed score with range [−1,1].

To see this, fix a set of marks. Let $v_a(t)$ be its probability at
normalized duration t, with initial value one or zero according to
whether the set contains timeout. Let $u_i$ now denote its per-collision
stopping probability and $r_i$ the all-stop probability. Then
$v_a'=\sum_i w_{ai}(u_i-r_i v_a)$. Write $D=v_a-v_b$. Whenever
$D\ge0$, the common intensity in each cell damps D. Command a's
excess can increase D by at most its mass times $1-v_a$ and b's
by at most its mass times $v_b$. Therefore
$D'\le d(1-v_a+v_b)=d(1-D)$. Integrate from zero and interchange
commands to bound both signs. The set was arbitrary. Disjoint
exposures with distinct terminal products attain the bound. Simply
coupling the Poisson streams would add both excesses in the exponent.

This transports a bound on the whole **first-mark** distribution
across beam commands on one preparation. It does not transport a
waiting-time distribution or a product assignment to another sheet.

### A test of angular resolution

On each new prepared sheet take 16 directions at radius 0.2 Å about
each of C30 and C32. Match depth at the chosen nucleus. Its fluence is
the same in all directions. Only other nuclei distinguish the commands.
Compute an exact finite set cover using the bound and require a
representative within 0.01 probability for every event, including
unseen outcomes. No collision labels enter this calculation.

| Dwell, width | A, C30 | A, C32 | B, C30 | B, C32 |
|---|---:|---:|---:|---:|
| 0.1 ms, 1.1 Å | 1 | 1 | 1 | 1 |
| 1 ms, 1.1 Å | 2 | 2 | 3 | 1 |
| 3 ms, 1.1 Å | 6 | 7 | 9 | 3 |
| 1 ms, 2.982 Å | 5 | 6 | 5 | 5 |

At 1 ms and 1.1 Å the coarser coupling needed 3, 3, 4 and 2
representatives. These counts describe action resolution, **not
savings in molecular dynamics**. The existing event library already
uses one trajectory for many commands. The result shows when the
additional physical distinction between commands is too small to
justify learning it. Wider beams and longer dwell can break this
equivalence. No bound is claimed between grid angles here.

## 4. Independent test on interacting Si

Prepare two previously unused periodic 4 × 3 sheets with 48 atoms,
1.42 Å nominal bonds, 64 Å cell height and +0.7 Å starting Si height.
Both registered with forces below 0.001 eV/Å. Fix all nuclei initially
at rest, use 300 K electronic occupations, GFN1-xTB with tblite 0.8.0,
ASE 3.30.0 and 0.5 fs Verlet integration. Use the original 160 fs
decision, 320 fs checks where required, 16 fs holds, slab and energy
checks and 0.02 eV/Å relaxation criterion. No later relabeling.

| Sheet | Silicon IDs | Seed | Competing struck carbons |
|---|---|---:|---|
| A | 31, 33, 15 | 931021 | C30 has one Si neighbor and C32 has two |
| B | 31, 22 | 931022 | C30 and C32 each have one Si neighbor |

Strike C30 and C32 separately with independent random streams, six
draws per band per atom. The two normal-incidence 80 keV studies use
the [same angular support and physical masses](adaptive-sampling.md#transfer-test-on-unseen-preparations)
as the previous study. They include one zero-impulse control per sheet.
A change of position, angular band or atom is never counted as an
independent trial of the same input. Commands competing for the same
shot use its single observed mark. Every other nucleus contributes
its full unmeasured intensity.

**Decision.** Move Si31 toward site 18 via either C30 or C32. Also
test each destination alone. Compare focusing directly on either
carbon or moving 0.2 Å away from or towards Si31 along the projected
bond. Use +z incidence, 35 pA, 1.1 Å FWHM and 1 ms by default.
Compare both the six active commands and the same set with blanking.
The example tolerance of 0.01 is an absolute expected score difference.
It is not an experimental safety threshold and can exceed a rare
exchange probability.

### How much verification buys a decision?

The finite test pays for the full independent panel, then hides the
unqueried outcomes. All policies see the same random order within
each cell in each of 128 repetitions. At every prefix divide observed
counts by the **final cell capacity** of six, with the remaining mass
free. In this comparison the archive itself counts an unresolved or
unmeasured first mark as a zero-credit stop, exactly as in the empirical
clock. For each command set minimize the joint regret bound, and also
try separate command intervals. Stop the first time the chosen bound
meets tolerance. With no certificate at budget, abstain.

Compare balanced random cycles, maximum beam weight divided by one
plus the cell count, the existing double priority for mixed or
unresolved labels, and the current minimax action versus its leading
rival. For this last design rank cells by the largest absolute
coefficient at the two endpoints of q. Reserve 10% of draws for
uniform verification among all remaining inputs. This ranking is a
heuristic. The bound holds for every order. Timing comparisons
charge setup, control and all selected original computations.
The random permutations measure sensitivity to verification order.
They are not independent new sheets.

### Results

Both unforced controls stayed intact. All 72 impact decisions and
both controls reproduced from the recorded trajectories. The counts
below are unweighted. Each carbon received six draws in each of three
bands. The last two columns give the physically weighted first-event
probabilities for a 1 ms on-site focus in the **empirical** clock.
Here all other stopping marks were unresolved, including unmeasured
collisions. Return collisions renew.

| Sheet / carbon | Verified exchanges | Damage | Returns | Unresolved | Recorded damage | Unresolved stop |
|---|---:|---:|---:|---:|---:|---:|
| A / 30 | 0 | 1 | 6 | 11 | 0.0617% | 10.25% |
| A / 32 | 0 | 9 | 2 | 7 | 2.180% | 15.30% |
| B / 30 | 0 | 2 | 5 | 11 | 3.737% | 10.94% |
| B / 32 | 0 | 3 | 1 | 14 | 0.1753% | 19.51% |

The preferred carbon under compulsory irradiation **reverses** between
preparations. B has more raw damage observations at C32, yet the C30
hits carry much higher physical weight. With blanking allowed the
archive favors blanking for every target. No exchange was verified.
All three targets consequently share the same realized score vector
on a sheet. Repetitions with different orderings cannot turn them into
independent positive examples. Of the 43 unknowns, 24 apparent bond
losses failed verification after relaxation and 12 had inconsistent
observation windows. Neither failure establishes a return.

Mean results over sheets, targets and randomized orders at 0.01
tolerance using joint bounds are below. A full archive cost 9,903
and 9,706 single-worker seconds, or 9,804 on average. The count column
is the mean number of the 36 irradiations purchased. The seconds
include the fixed cost on each sheet.

| Acquisition | Blank allowed, count | Seconds | Active only, count | Seconds |
|---|---:|---:|---:|---:|
| Balanced | 34.01 | 9,272 | 33.48 | 9,133 |
| Beam mass | 21.90 | 6,186 | 20.14 | 5,653 |
| Existing priority | 21.87 | 6,165 | 20.15 | 5,649 |
| Decision contrast | 20.22 | 5,592 | 20.83 | 5,814 |

Decision contrast saved an estimated 43% against full verification
and 9.3% against the existing priority with blanking. With irradiation
required it cost 2.9% more than the existing priority. The advantage
with blanking came from B. On A the original priority was slightly
cheaper. Computing all comparisons through the selected stop took
under 0.01 s on average. With separate command intervals and the same
decision acquisition order, compulsory exposure required 24.58 checks
and 6,912 seconds. For the active choice, **sharing the uncertainty**
mattered more than the new query order.

Across 6,144 simulated purchases and both certificate types, no
certified stop exceeded its finite-archive tolerance. At the 0.01
decision-contrast stop the worst observed regret was 0.00162 or less
with blanking and 0.0000031 or less without it. At 18 purchases
67.6% and 81.5% respectively had yet to qualify. Requiring exact
agreement up to 10⁻¹² increased the means to 26.84 and 29.89 queries.
At 0.05 tolerance they dropped to 12.58 and 14.78. With no certificate
and a fixed 18 draws, selecting the joint minimax choice among active
commands gave mean archive regret 0.00147 versus 0.00725 for separate
intervals under the same decision schedule.

**Actual expenditure.** The comparison required the complete panels.
They took 46,426 electronic evaluations including setup, controls and
optimizations, 19,609 worker seconds or 5.45 single-worker hours. The
cluster reserved 10.97 CPU-hours for those jobs because each single
thread had two logical CPUs allocated. No electronic savings were
claimed for this validation, and replay timings are separate.

### What survives outside the archive?

* **Cancellation depends on the decision.** For the signed rate
  contrast of on-center versus outward on the same carbon, using the
  same impulses gave about 0.00419 times the plug-in variance of using
  independent impulses for each arm at the same sample size per arm.
  For C30 versus C32 on-center the ratio was 0.9999999. The two beams
  illuminate mostly different nuclei. Close-focus comparisons can
  cancel large common errors. This estimates sampling error in the
  recorded signed rate, without resolving missing products or assessing
  force bias. All tested finite first-mark laws also satisfied the
  trajectory-free variation bounds.
* **Reusing frequencies by coordination failed on B.** Use the nine
  earlier cold libraries as input. Estimate within-band outcomes from
  earlier carbons with as many Si neighbors. Compare the five marks
  after weighting by the scattering measure. Total variation errors
  were 0.151 and 0.109 at A's two carbons, 0.270 and 0.610 at B's.
  For target 18 the active decision was correct on A and worse by
  0.0324 on B. The pooled alternative gave the same loss on B.
  It could not assign the shared owner on A without a branching
  assumption. No transferred labels were used in the certificates.
* **Physical decisions remain ambiguous.** Allowing all unknown and
  missing outcomes their full range, even before adding sampling
  uncertainty, the minimum worst regret with blanking is 0.131 on A
  and 0.193 on B. The simultaneous sampling envelopes raise these
  to 0.227 and 0.229. These are worst cases over the uncertainty set,
  not estimates of actual damage. With a choice among active beams
  only the population upper bounds were 0.432 and 0.433. Even the
  most favorable deterministic lower witnesses exceed 0.42. Randomizing
  before exposure reduced the upper bounds to 0.229 and 0.231,
  still insufficient for a 0.01 certificate.
* **Where verification is unnecessary.** For the three nearby commands
  at a fixed carbon, population upper bounds were 0.026–0.037 versus
  0.428–0.439 with separate intervals. The same choices already had
  bounds below 0.037 from the incident geometry alone. At 0.05
  tolerance none of the new quantum work was required to decide among
  those offsets. The between-carbon comparison remained open even
  after all that work.

This distinguishes two ways to avoid an expensive calculation. Stop
when it cannot change the choice enough to matter. Also withhold a
choice when the present evidence cannot support it. Replaying the
same uncertain records more often cannot close a physical ambiguity.
The next discriminating measurement is a matched directional and
damage comparison at the **two different carbons** with delayed
product verification and measured probe spill. A finer scan at one
carbon alone would leave the distinguishing uncertainty largely intact.

### How little missing information could reverse the choice?

For the comparison with blanking there is a sharper test. The live
fraction is strictly positive. The **sign** of the score therefore
depends only on the difference between progress and damage rates.
Let D be the verified damage rate and U the entire unknown collision
rate including beam spill. There was no verified progress on either
new sheet. A command would beat blanking if progress minus damage
among its unknown collisions exceeded D/U. Returns among the unknowns
can change the magnitude of the score without changing this criterion.

The archived `scores.csv` makes the calculation reproducible. Divide
`damage` by `other_stop` on each centered 1 ms row at 1.1 Å. These
are first-mark probabilities with a common live factor, and on these
panels every other stop is unknown.

| Focus | A, required net progress among unknowns | B, required net progress among unknowns |
|---|---:|---:|
| C30 | 0.602% | 34.17% |
| C32 | 14.24% | 0.898% |

This is a sensitivity threshold, never a proposed branching probability.
On A at C30 and B at C32 even the unmeasured spill alone is larger
than the verified damage rate. Reclassifying only the central impacts
while assuming the spill is harmless could reverse a fabrication
decision. Conversely on the other two commands the spill alone cannot
overcome the measured deficit if the remaining unknowns are neutral.
The calculation holds the sampled mark fractions fixed and excludes
sampling and force-provider errors.

### Independent evidence and limits

* Repeat the comparison at the struck carbon on each of nine earlier
  36-impulse GFN1 panels. Among these were nine verified exchanges
  across five panels. Three panels favored firing at the carbon over
  blanking for their recorded net score. For a choice among three
  active focuses on the same carbon, allowing all unresolved and
  unsampled sites their full uncertainty and adding simultaneous sampling
  uncertainty, worst-regret upper bounds ranged from 0.0242 to 0.0448.
  Separate intervals gave 0.357–0.451. Reintroducing blanking made the
  worst-case decision harder. Even the lower witnesses for the best
  deterministic choice were 0.171–0.215. These supplemental comparisons
  spend 0.05 over the nine panels as a separate family.
* Recheck 12 earlier PBE and GFN1 pairs, one matched angular draw
  per band on each of four separately relaxed sheets. One resolved
  disagreement is enough to matter. The low-band hit on the shared
  preparation was damage with GFN1 and a return with PBE. The same
  impulse at different equilibria is a sensitivity check. These data
  cannot validate a universal response, and no PBE data were used
  to supply missing probabilities on the new sheets.
* Recompute the relative-fluence diagnostic from
  [Susi et al., Table I](https://arxiv.org/pdf/1407.4274#page=20).
  Over 38 observed jumps, using the [earlier dose convention](history/quantum_validation.md#independent-dose-check)
  with each fraction capped at one gives effective first-half and
  second-half rates of 0.239 and 0.0905 barn. Directional log loss
  in natural units was 1.103 for proportional exposure, versus 1.099
  for uniform directions. With uncapped fractions it was 1.096.
  Ties, nonstationarity, scan history and the different illumination
  protocol limit this check. These observed jumps do not test the six
  proposed steering commands. They give little reason to assume our
  conditional spatial kernel is accurate experimentally.

### Local evidence

The local archive `decision-T8p3vqrh-full.tar.gz` contains the frozen
design, simulator snapshot, trajectories and controls, first-mark
comparisons, per-query costs and regrets, prior evidence, statistical
checks, `decision.png` and the replay instructions. On Python 3.11 with
the versions in the archive, run `bash run.sh full` on a fresh extraction.
The replay rechecks the stored gradients and decisions and regenerates
the randomized audit paths. A new electronic solve is separate.
