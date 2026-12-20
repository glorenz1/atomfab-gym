# What does it cost to certify a useful beam command?

Suppose the question is how much progress we can guarantee before the first
damaging event. We can leave some collision outcomes entirely unknown. In
particular, resolving damage versus uncertainty buys **nothing** for one
specific worst-case decision. For a damage-rate measurement that distinction
is essential.

This is an offline study of [shared first-event laws](decision-directed.md).
It changes no simulator probabilities. Three meanings of success must stay
separate.

* A verified exchange is a particular finite-time, relaxed electronic product.
* A probability guarantee here is conditional on a model and preparation.
  Its confidence level covers sampling of impulses, never electronic error.
* A reliable fabrication procedure needs validated continuation after each
  product. A positive lower bound on one move can still be far too small.

## The decision determines what to verify

Fix a preparation, beam energy, angular support, verification protocol and
set of acceptable exchanges. Include **all** nuclei and retained collision
strata in every beam calculation, using periodic probe flux, phase weights
and the elastic cross sections. A stationary exposure ends at the first
nonreturn or at the deadline. Verified returns restore the same statistical
state. Count a different known intact product as a stop with zero progress.

For each stratum let $s,d,o,r$ be **lower** probabilities of progress,
damage, other intact change and return. They may sum to less than one.
Give the entire remainder to damage. This is a single adverse completion
for **every** command. To see why it is sharp, couple paths using the same
collision times and marks. Replacing any first free mark by damage can
only increase the chance of first damage and decrease the chance of first
progress. This argument includes unknown returns. It assumes that every
free mark may be damaging and that verified classifications are correct.

For focus $a$, let $w_a$ be the row of expected collision counts at maximum
dwell $T$. Set

$$
S_a=w_a s,\quad D_a=w_a(1-s-o-r),\quad H_a=w_a(1-r).
$$

The corresponding progress floor and damage ceiling at fraction $t$ of
the deadline are

$$
(P_a,B_a)=(S_a,D_a)\,(1-\exp(-tH_a))/H_a .
$$

Use the continuous limit at zero. For each focus invert $B_a$ at a chosen
risk cap $b$, truncating dwell at $T$. Select the largest $P_a$ or abstain
when all floors vanish. No relative price for damage is needed.

**Check whether switching foci could help.** At all times before a change,
the progress and damage densities have the same survival factor. Integrate
the pointwise ratio inequality under the shared adverse completion. Also,
a success requires at least one progress arrival. Even an arbitrary
schedule from this menu with the same deadline and no information about
the hidden law cannot guarantee more than

$$
\min\{1-\exp(-\max_a S_a),\ b\max_a S_a/D_a\}.
$$

Ignore zero-over-zero and omit the second bound if a productive focus
has zero adverse damage. The ceiling constrains the *guarantee*. It is
not an upper confidence limit on actual success. A stationary focus that
maximizes the ratio and exhausts the cap by the deadline attains the
ratio bound. Reaching the ceiling rules out any benefit of more complicated
scheduling for this objective and evidence set.

**How to spend the next calculation.** A progress threshold $g>0$ under
$b>0$ requires some productive row with

$$
w_a [(1+g/b)s + (g/b)(o+r)] \ge (g/b)\sum_i w_{ai}.
$$

This is necessary even with switching. A unit of confirmed progress has
more leverage than a unit of harmless return. The difference between two
rows weights that same evidence by the **difference** of their fluences.
One calculation informs both rows. At the deadline the full exponential
test is still needed. If even granting the best possible labels to every
outstanding trial cannot reach the requested guarantee, stop for insufficient
evidence. That conclusion concerns the design, not chemical impossibility.

## Selective verification with a valid denominator

Draw a fixed pool of $N$ independent elastic impulses **within** a stratum.
A cheap model, geometric filters, previous results or a human can order
their inspection. Let $k$ be the number of distinct successes confirmed
by the specified reference method. Keep the denominator $N$ including
every failed, unresolved and uninspected draw. Use zero for $k=0$ or

$$
L(k,N)=\operatorname{Beta}^{-1}(\alpha;k,N-k+1)
$$

otherwise. The unknown count after exhaustive reference inspection has
the binomial distribution. Its one-sided exact lower limit is monotone
in the count. Every partial count is bounded above by that same full count,
even if the screening model is systematically wrong. The lower guarantee
therefore holds at **all inspection stops** for this fixed pool. Split the
error budget across pools and definitions. Choosing a new pool size after
seeing results needs a different procedure. This gives neither an unbiased
rate nor a basis for declaring uninspected trials misses.

To answer a threshold question, compare the current guarantee and a second
one computed with all unseen candidates hypothetically confirmed. Both
use the same total pool size. Stop once the answer is identical. Random
audits outside the proposed region remain essential for measuring other
channels, testing support and finding missed mechanisms.

### Try it with the packaged, independently checked PBE evidence

The [paired audit](history/quantum_validation.md#a-targeted-first-principles-check)
drew 12 upper-band impulses before selective verification. Two had PBE
dynamics. The first was unresolved and a screen-selected impulse passed
both holds and relaxation. Counting one success in two would be invalid.
Count one confirmed witness in the original twelve. Leave the selected
record outside the simulator library.

```python
import json
from importlib.resources import files
import numpy as np
from atomfab_gym.physics.probe import ScanningProbe
from atomfab_gym.simulation.quantum_events import EventLibrary, RecoilStudy
from atomfab_gym.simulation.decision_bounds import witness_floor, progress_under_damage_cap

data = json.loads(files("atomfab_gym.data").joinpath("paired_recoil_audit.json").read_bytes())
ref = data["target"]
study = RecoilStudy(**ref["protocol"])
bank = EventLibrary(study, ref["records"], controls=ref["controls"])
hit = data["selected"]["record"]
assert bank.controls_passed and hit["study"] == study.digest
assert hit["key"] == [0, 32, 2, 8] and hit["exchanges"] == [[0, 32]]
lower = np.zeros((study.sections.size, 4))
cell = np.ravel_multi_index(hit["key"][:3], study.sections.shape)
lower[cell, 0] = witness_floor(1, 12, alpha=.05 / 12)
w = .001 * bank.hazards(ScanningProbe(), bank.positions[32]).reshape(1, -1)
result = progress_under_damage_cap(w, lower, cap=.01)
print(result["progress"], result["fraction"] * 1000)  # probability and microseconds
```

The archived recheck validates all five original PBE traces including
the zero control, the random proposal, the hashes, the impulses and the
product assignments. The isolated 80 keV upper band has mass 2.4502 barn
on C32. With 5% error split over 4 earlier preparations and 3 bands for
the specified exchange, the resulting contribution floor is **0.0008524
barn**. The single-pool sensitivity is 0.01045 barn. This is a retrospective
inference for that fixed family, with no adjustment for unrelated studies.
It does not establish an experimental cross section.

At 35 pA, 1.1 Å Gaussian FWHM and a 1 ms deadline, the best of 97 tested
foci guarantees only **5.29 × 10⁻⁸** progress at a 1% first-damage cap,
with a 40.07 µs pulse. Centering gives 5.28 × 10⁻⁸. At 2.982 Å FWHM
the best guarantee drops to 1.02 × 10⁻⁸. In both cases the stationary
command reaches the schedule ceiling to roundoff. This is an example of
a solved robust decision with very little guaranteed utility.

The historical isolated preparation, electronic checks, PBE control, three
initial PBE impacts, selected PBE impact and GFN1 screen including its control
reserved 46.75 CPU-hours in total. The selected impact alone reserved 12.14.
Ten upper-band PBE calculations remain unobserved. Their runtime and
additional yield are unknown. There is no measured equal-precision
speedup for estimating a PBE rate.

## How much dynamics can be skipped?

For the original 160/320 fs primary verifier an intact exchange or
inversion must retain its first classification in the combined hold and
survive relaxation. A first no-change label needs the normal relaxation
check. When a complete first hold can only yield damage or unresolved,
a driver computing just this guarantee can stop there. Keep the record
unresolved with its key and denominator. See
[can_verify_intact](../atomfab_gym/simulation/collision_response.py).
Do not do this when estimating damage or planning a later hold on the
same trajectory. The standard verifier still runs all its original checks.

The reason this shortcut is exact is visible in the formula for $D_a$.
The explicit damage count drops out. All that matters is confirmed intact
mass. Keep exactly the same strata, denominators, channel definitions and
confidence allocation in both calculations. Every useful confirmation is
retained. With the same ceilings and progress floors, every dwell calculation
is identical. This also works for a competing unintended exchange if it
counts as another intact stop.

### A blind test and a separate follow-up

Use 48-atom periodic 4 × 3 sheets with 1.42 Å nominal bonds, a 64 Å cell,
cold nuclei, 300 K electronic occupations, normal +z incidence, 80 keV
and a 75° CM retention cutoff. Use the original GFN1-xTB verifier, 0.5 fs
Verlet, 16 fs holds, 0.1 eV energy gate and 0.02 eV/Å relaxation threshold.
Every layout passed preparation registration and its own two-window
unforced control. Either verified Si31–C30 or Si31–C32 exchange counts
as first progress. Also test each individually. No direction or success
fraction transfers between arrangements.

* A (Si31,33,15) and B (Si31,22) are the prior decision study.
  There were six draws per band for each of two carbons.
* C (Si31,27) and D (Si31,18,46) were new, with seeds 948171 and 948172.
  All nine exchanges in nine historical GFN1 panels had occurred in
  $x=\sin^2(\theta_{CM}/2)\ge0.97$. Transfer only where to **sample**.
  Take eight draws there per source and two each below 0.75 and from
  0.75 to 0.97. Keep the physical masses 126.9954, 25.1751 and 2.4502
  barn in increasing order for carbon. The unusual sample fractions
  are never substituted for the scattering law.
* Use 35 pA, a 1.1 Å FWHM Gaussian and 1 ms maximum dwell. At each
  source use its center and radii of 0.1 through 0.4 Å in 0.1 Å increments
  with 24 azimuths and focus depth matched to the nucleus. Every comparison
  reuses the same electronic evidence at all 194 foci. No new random
  outcomes are generated when moving the probe.

### Endpoint dependence

Continue **all** 43 previously unresolved A/B impacts and both controls
from 320 to 480 fs. Keep the original classifications. Recheck the
phase-space state, both restart gradients and energies, kinetic energy,
Verlet equations, periodic image gate and the holds at 320 and 480 fs
separately and jointly. The maximum restart gradient discrepancy was
0.000315 eV/Å or less. Maximum energy drift was below 0.0342 eV.
The controls returned. Among the impacts, three later returned, one
inverted and 39 remained unresolved. None demonstrated a late exchange.
Twenty-four apparent bond losses did not persist through relaxation.

This follow-up took **16,398** additional electronic evaluations and
7,124 single-worker seconds including controls. Filtering for any
potentially resolved mark at **320 fs** still needed 14,151 calls.
Filtering for a possibly intact mark needed **2,766** calls and 1,110
seconds on the recorded prefixes. This would save 83.1% of follow-up
evaluations for this objective. It cannot be added to the 160 fs saving
because every delayed test first needs the full 320 fs prefix.

There is a strong independent counterexample to treating the early
filter as physical irreversibility. In the [earlier follow-up](adaptive-sampling.md),
**all three** delayed exchanges had ineligible 160 fs holds, two invalid
and one bond damage. Filtering then would lose all three. The 320 fs
filter kept them all and could skip 7,636 of 12,360 extension calls.
This is a statement about which verifier can still confirm a product.

## Cost and decision quality

All runs were performed through the full verifier so that the shortcuts
could be tested on identical inputs. Counts include preparation, unforced
controls and relaxation. The selective figures are **replays** charging
the saved prefix on a rejected continuation. They exclude scheduling,
loading, file compression and offline bookkeeping.

| Sheet | Exchange | Damage | Return | Inversion | Unknown | Full calls | Existing early exit | Intact evidence only |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 0 | 10 | 8 | 0 | 18 | 22,966 | 22,326 | 12,771 |
| B | 0 | 5 | 6 | 0 | 25 | 23,460 | 21,540 | 12,974 |
| C | 1 | 0 | 5 | 2 | 16 | 15,140 | 14,180 | 10,201 |
| D | 0 | 0 | 4 | 0 | 20 | 15,316 | 14,356 | 8,674 |

On C and D the same bound required 18,875 calls versus 30,456 full
(**38.0% fewer**) or 28,536 with the existing outcomes-only exit
(**33.9% fewer**). Estimated single-worker compute fell from 11,533 to
7,175 seconds. Across A–D the corresponding totals are 44,620 versus
76,882 calls and 18,180 versus 31,141 seconds. The new GFN1 runs,
follow-ups and two additional PBE relaxations reserved 14.64 CPU-hours,
including 4.16 for PBE. These allocation totals exclude earlier data
acquisition, regression tests and analysis. Jobs ran concurrently.

The full and selective protocols agreed to absolute tolerance
$10^{-13}$ on every focus's dwell fraction, progress floor, damage
ceiling and the schedule bound. The comparison covered three goals,
caps of 0.1%, 1%, 10% and 100%, four sheets and nine earlier panels
with one goal each. Two uncertainty sets were checked separately.

1. **Finite library.** Within a sampled cell use observed frequencies as
   lower masses for the fixed ledger, leaving all unidentified mass free.
   This says nothing about new impulses.
2. **Sampling uncertainty.** Use the existing simultaneous anytime
   channel floors, splitting 5% across six sheet/goal pairs separately
   for A/B and C/D and across nine older panels separately. This protects
   many possible sample sizes and causes. It is extremely conservative.

### How a decision changes

The new C exchange occurred on upper-band C30 replicate 5
($x=0.9813948354$). Its NVE excursion was 0.00654 eV and final force
maximum 0.01874 eV/Å or less. No lower-band audit produced an exchange.
Those 16 audits cannot rule out another path. D had 20 unresolved
impacts. No observed damage on either preparation is **not** evidence
of zero risk.

A diagnostic planner constrained only by *observed* damage chooses the
full 1 ms on C30. It reports 0.0004761 progress and no damage. Assigning
the unknown mass to damage permits **2.83%** first damage. The robust
finite-library calculation chooses 347.42 µs on C30 for a 1% cap and
0.0001681 guaranteed progress on that ledger. The same failure of the
observed-damage test occurred on all five older panels with positive
progress. Possible damage reached 1.60–5.67% there. The library itself
reports censoring explicitly. Ignoring it is the diagnostic mistake.

For a stronger test of transfer, count **only** upper-band successes
on the specified struck carbon. Use fixed pools of eight and a separate
joint 95% lower guarantee across both sources on both fresh sheets.
All other evidence may remain unknown. C now gives **2.435 × 10⁻⁷**
at 39.90 µs on C30. The schedule ceiling is attained to roundoff. D
gives zero and the rule abstains. The multi-purpose anytime calculation
gave only $9.40\times10^{-11}$ on C. The fixed-pool improvement comes
from answering a narrower question. It is not evidence that the true rate
changed or that we know the optimal choice given the true rates.

### Can we stop acquiring evidence?

Replay the two upper-band pools per sheet at progress thresholds from
$10^{-8}$ through $10^{-2}$ by decades. Use 1,024 random orders per sheet,
a deterministic alternation and descending $x$. Charge every inspected
prefix, both-window checks for possible positive products, and setup and
control costs. This separate threshold study omits the low/middle audits
from both sides. It preserves the yes/no answer of the complete fixed-pool
test in all cases. The number of orders is not a physical sample size.

* At $10^{-7}$ random order on C needed 8.59 of 16 inspections on average
  and 61.3% of the all-inspected positive-only cost. Alternation needed
  11 and largest $x$ first needed 14. D needed all 16. There is no
  evidence that prioritizing the largest momentum transfers is reliable.
* At $10^{-6}$ both failed. Random order required 15.36 and 14.46
  inspections. Savings were small near that decision boundary.
* At $10^{-4}$ both designs fail **before the first impact**. Even
  eight confirmed successes out of eight on each source could only
  certify $9.04\times10^{-5}$ and $8.93\times10^{-5}$ respectively.
  This tells us to change the evidence requested.

The last conclusion extends beyond these particular sample sizes.
Even perfect knowledge of 100% success in both upper cells could
certify at most 0.0001574 on C if the rest is free. They account for
at most 1.550% of retained collision exposure. To guarantee equal
progress and damage probabilities with success confined to those cells,
the odds test requires covering at least **96.9%** of total exposure
with additional harmless evidence. Even granting harmlessness everywhere
else, the 1 ms deadline caps progress supported by those cells alone at
0.003897. These optimistic limits describe the information design. They
are not transition probabilities. The most useful additional measurement
would constrain the aggregate non-damaging fraction of the high-fluence
lower bands, or measure success outside the proposed support.

## Independent physical checks

* For C, independently relax the original preparation and the GFN1
  exchange product using GPAW 26.7.0 PBE, LCAO DZP, Γ, nominal 0.20 Å
  grid, 300 K electrons and the original 64 Å cell. Both kept the
  registered graph and expected atom identities, with maximum forces
  of 0.01704 and 0.01951 eV/Å. Changing to 0.16 Å at Γ changed force
  components by 0.0120 and 0.0119 eV/Å RMS. At 2 × 2 × 1 k sampling
  they changed by **0.259 and 0.274 eV/Å RMS**. These are independent
  checks of two structures only. The forces are not numerically converged
  with respect to k sampling. No independent PBE irradiation trajectory
  has established this interacting-Si exchange.
* Of 12 earlier matched PBE/GFN1 impacts, eight had at least one
  unresolved result. One of the four resolved comparisons disagreed
  on damage versus return. The isolated PBE witness cannot be lent
  to another site, provider or arrangement.
* [Tripathi et al.](https://arxiv.org/pdf/1712.08755#page=7) report
  102 moves and one observed knock-on damage event in their 55 keV
  single-Si series. These are a useful reason to study progress versus
  damage. Their feedback, beam, thermal preparation and observation
  process differ. Those counts do not calibrate our cold 80 keV response.
  The [independent direction check](decision-directed.md#local-evidence)
  also gives little support for predicting directions from fluence alone.

The result transfers a verification procedure and an impossibility
test across geometries. It does not validate a universal chemical law,
experimental risk budget or multi-step policy. Changing the angular
cutoff, recoil ensemble, duration, force provider, renewal rule or
ability to blank on the first mark requires fresh validation. A later
outcome, exposure cost or history-dependent damage objective may require
the very checks skipped here.

## Reproduction

The local bundle `contrast-1Q4JTpA6-full.tar.gz` includes the raw
trajectories, controls, PBE gradients, protocols, scheduler accounting,
analysis scripts, tests, figure and package snapshot. Run `bash run.sh`
on a fresh extraction with the recorded packages. It checks the archive
and recomputes 11 comparison tables. Rechecking stored forces and
trajectories is distinct from running new electronic calculations.
