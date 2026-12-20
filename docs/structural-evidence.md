# Which quantum calculations can a return forecast replace?

On two new three-silicon layouts, a frozen response model identified 27
recoveries in 64 screened impacts. The reference solver confirmed all 27.
Paying for only a randomized subset would have saved **4.1%** of the
total work on 80 impacts. It would also have more than doubled the
statistical upper limits on verified exchange. **Keep direct verification
at the current precision target.**

![Cost and sampling limits on C and D, with secondary evidence for unresolved impacts](structural-evidence.png)

There is a second way to use the same electronic calculations. Ask which
chemical assignments are still possible, even if the dynamics did not
give a single verified product. A persistent ring incompatible with
graphene rules out every intact site permutation at that observation.
Conversely, one distant contact flickering across a distance threshold
can veto recovery. Independent relaxations at two times help distinguish
the two cases. Both are additional observations. The original
`RecoilStudy` and `EventLibrary` labels and renewal rule remain unchanged.

## End-to-end test

Follow the [matched solver and exposure protocol](exposure-sampling.md).
Use the accelerated GFN1-xTB implementation for **both** arms. The earlier
comparison to the stock solver is separate. No refitting or extrapolation
of collision rates. Compare against the previous three-silicon design
list under in-plane reflections and periodic translations. The new site
sets are distinct. The struck motifs and cell dimensions have been seen
before.

* C has Si at 31, 13, 6 and scattering seed 731264. D has Si at 31, 29,
  10 and seed 731265. C30 has one Si neighbor on C and two on D.
* Prepare the 48-atom periodic 4 × 3 sheet at 1.42 Å with 64 Å cell
  height, initial Si elevation 0.7 Å, stationary nuclei, electronic
  temperature 300 K and LBFGS force tolerance 0.001 eV/Å. Both first
  preparations and both unforced controls passed.
* At 80 keV, +z incidence and scattering angle ≥75° in the center of
  mass, sample independent impulses on C30. The three intervals of
  sin²(θ/2) split at 0.52643781 and 0.97 carry 49.2077%, 49.2077%
  and 1.5846% of 154.621 barns. Use 16, 16 and 8 draws. Include every
  failure. Identical impulses, Verlet integration at 0.5 fs, 16 fs
  holds ending at 160 and when required 320 fs, NVE and image checks,
  and unconstrained 0.02 eV/Å endpoint relaxations apply to both arms.
* In the selective arm only, run the frozen [response and recovery
  test](return-audit.md) in the first two bands. Use 19 electronic
  evaluations through 9 fs, 38 corrections and the inexpensive relaxation.
  Verify every alert and the entire upper band. For each of the other
  two bands independently, permute 16 indices then audit the first
  quarter of the predicted returns in that order, rounded up with at
  least two when possible. Use NumPy default_rng seeds 112937 and
  112938, one stream per layout. Retain the unselected dense records
  strictly for checking this procedure.
* Estimate the mark law, then use the fully verified records for the
  finite first-change clock. An unresolved event or a hit on any other
  site censors an exposure. A return renews the preparation by
  assumption. No forecast, uncertainty weight or extra relaxation
  enters this clock.

### What actually happened

| Sheet | Returns / damage / unresolved by band | Weighted return | Damage | Unresolved |
|---|---|---:|---:|---:|
| C | 11/0/5 · 11/1/4 · 0/2/6 | 67.66% | 3.47% | 28.87% |
| D | 6/7/3 · 1/6/9 · 0/8/0 | 21.53% | 41.57% | 36.91% |

Zero verified exchanges and zero inversions on either sheet. These are
conditional probabilities of verifier outputs. The largest cause of
uncertainty is the set of possible outcomes inside the unresolved class.
For a 35 pA, 1.1 Å FWHM probe centered on C30 for 1 ms, the finite
clock gives the following estimates. Exhaustion and the hit limit
contributed zero to the displayed precision.

| Sheet | No stopping mark | Damage | Unresolved on C30 | Hit elsewhere |
|---|---:|---:|---:|---:|
| C | 91.46% | 0.82% | 6.82% | 0.90% |
| D | 80.62% | 9.22% | 8.18% | 1.97% |

### Cost and precision

| Sheet | Preparation + control, s | Dense evaluations including setup | Dense, s | Forecasts, s | Predicted / audited returns | Dense impacts kept | Selective total, s |
|---|---:|---:|---:|---:|---:|---:|---:|
| C | 15.8 + 55.2 | 18,378 | 2,078 | 256 | 20 / 6 | 26 | 1,771 |
| D | 10.8 + 74.9 | 24,625 | 2,798 | 269 | 7 / 3 | 36 | 2,906 |

Summed single-thread worker seconds with an existing provider and fit,
including trace writes. No prefix reuse credit. The rows share records.
Verification of the held-back 18 forecasts adds 723 seconds to the
selective workload. Thus purchasing every reference outcome at equal
precision costs 4,876 s directly or 5,401 s after screening. This is a
sufficient way to match precision. An optimal allocation is unknown.
Both arms would pay the same previous 392 CPU-second build and timing
cost on a cold installation. Acquiring the training trajectories and
fitting from scratch would add [at least 60,773 worker-seconds](quantum-response-transfer.md)
only to the forecast arm. Analysis and independent checks are itemized below.

| Simultaneous 95% upper limit on verified exchange, five marks per sheet | C | D |
|---|---:|---:|
| Full verification | 15.02% | 15.02% |
| Separate cell audit intervals, combined by physical mass | 80.88% | 51.27% |
| Joint bound on missed events | 55.11% | 39.69% |

The point estimates were identical, with zero **observed** audit
variance. The upper limits allow hidden reactions. The joint calculation
was developed after inspecting the audits. Its coverage argument does
not require exchange to be rare or the forecast to be good.

### How to combine audits

For each cell pass a Boolean forecast, selected indices and one-hot
verified marks to `stratified_mark_audit` in
`atomfab_gym.simulation.recoil_sampling`. Include unresolved as its
own mark. Call `return_audit` or sample the same way as above **before**
reading the selected outcomes. Supply physical masses and the recovery
column. An audited recovery forecast represents r/m forecasts when m
of r were selected. Every alert counts once. The routine aggregates
estimates with normalized masses and variances with squared masses.

Conditional on all latent outcomes, if f forecasts are wrong in a cell,
the chance that none is discovered is

$$
\prod_{j=0}^{f-1}(r-m-j)/(r-j).
$$

Multiply across independent audits. Each hidden error in a cell of
mass w and size n adds w/n to the possible missed probability. The
negative log of the factor above is its increasing cost. With zero
observed errors use a fractional knapsack upper bound with total cost
log(2/α). Any larger true missed mass escapes detection with probability
at most α/2. With any observed error allow every remaining forecast to
be wrong. Apply the [fixed design limits](exposure-sampling.md) to
the outer weighted frequencies, reserving α/2 for sampling impacts.
This covers all marks jointly and allows different error rates in every
cell. The finite-batch missed mass bounds here were 25.24% and 12.30%.
Do not use these limits across untested preparations or adaptively
chosen verification counts.

## What the reaction left behind

A separate diagnostic, `honeycomb_obstruction(lattice, species, frames)`
in `atomfab_gym.simulation.recoil_contacts`, requires persistent atom IDs.
It checks a three-regular reference with no odd cycles or squares.
No permutation of this graph can contain a forbidden cycle or have a
vertex of degree other than three. This argument applies even to a
coordinated exchange of several atoms.

For each pair use the existing contact cutoff minus the minimum-image
distance. Consider independent distance errors smaller than a margin t.
Edges whose smallest gap across all frames exceeds t must be present.
Those whose greatest gap is below −t must be absent. Test for an odd
cycle, a square or four required neighbors in the first graph, or fewer
than three possible neighbors in the second. Return the largest supported
margin in Å and the weaker version allowing different witnesses in every
frame. Zero is inconclusive. These are distance margins, not probabilities
of chemical bonds.

Use the common witness in all 64 held frames and both minima. Require
the two relaxed products to agree on the complete labelled graph.
A single compatible frame rules out this certificate. Continue truncated
paths only if still eligible and check their original prefixes. Preserve
failed electronic calculations and unconverged relaxations as missing
evidence. Never turn an exclusion into a damage or exchange label.

| Sheet | Original unresolved impacts | With common witness and matching minima | Their physical mass | Mass with margin above 0.10 Å |
|---|---:|---:|---:|---:|
| A, four Si, development | 15 | 11 | 16.57% | 16.57% |
| B, four Si, development | 21 | 8 | 24.60% | 24.60% |
| C, three Si, held out | 15 | 2 | 3.27% | 0.20% |
| D, three Si, held out | 12 | 3 | 9.23% | 3.08% |

On C and D, all five products reversed the electronic bond-order
ranking of gained and lost edges in both relaxed structures. Two common
distance margins were below 0.02 Å. None was a fully three-coordinated
ring reconstruction. Recomputing terminal forces from a cold electronic
start left the convergence decisions unchanged. One D product failed
both force checks at approximately 2 eV/Å. Two additional D relaxations failed electronic
convergence. Keeping the old unresolved labels guards against overclaiming.

Computing this evidence only for unresolved impacts adds 231 and 98 s,
including full repeated prefixes and the initial bond-order queries.
At equal counts the combined direct route costs 2,309 and 2,896 s.
The selective route costs 2,003 and 3,004 s with the weaker precision
above. Checking the already resolved damage cases too brings the direct
supplementary costs to 258 and 360 s. In the [three older 60-site
cohorts](reaction-networks.md) seven, zero and one unresolved impacts
passed. On the middle sheet 15 reruns cost 2,001 s in total and yielded
no new exclusions. All five earlier verified exchanges remained intact.

In a pessimistic calculation, allow every unmeasured hit and every
remaining ambiguity to produce an intact exchange. Treat a common
exclusion as a competing stop. For each sheet use simultaneous 95%
limits over ten binary indicators, bounding the possible rate from
above and its competition from below. At the same centered 1 ms exposure,
the upper limits fall from 14.32% to 13.59% on C and from 16.66% to
14.72% on D. This concerns the observed intact product only. Even a
persistent reconstruction could change again after the observation ends.

## Can an apparently unstable sheet just be vibrating?

Five of the early C failures lost only the 6–7 contact in some frames,
far from C30. This motivated an exploratory second test **after**
observing the failures. Inspired by [mapping configurations to local
minima](https://journals.aps.org/pra/abstract/10.1103/PhysRevA.28.2408),
compare independent LBFGS relaxations of the actual 160 and 320 fs
coordinates. These minimizations discard momentum and need not follow
the dynamical path.

Consider original first-window failures only. Require at least one
occurrence of the initial labelled contact graph in each hold, no new
contacts anywhere in either hold and two relaxed products with intact
registration, original site IDs and the original sign of every Si height.
A hold with new edges or no visit to the original graph cannot pass.
Re-run eligible impacts without interruption from the given impulse.
Across the 15 additional paths the largest prefix coordinate difference
was below 6 × 10⁻¹⁴ Å. Both tests keep the original physical weights.

| Sheet | Original unresolved | Persistent exclusion | Repeated basin return | Neither diagnostic | Added return work, s |
|---|---:|---:|---:|---:|---:|
| A | 23.11% | 16.57% | 6.15% | 0.40% | 217 |
| B | 64.59% | 24.60% | 9.23% | 30.75% | 406 |
| C | 28.87% | 3.27% | 18.45% | 7.14% | 608 |
| D | 36.91% | 9.23% | 9.23% | 18.45% | 304 |

All nine candidates on C and D passed, as did five of six on A and B.
No earlier 60-site case qualified. The extra return calculations included
6,790 electronic evaluations on C and D, including redoing the prefixes.
The combined dense study with both supplementary checks on unresolved
products costs 6,116 worker-seconds on these two layouts. This brings
evidence for 14 of 27 unresolved impacts. No claim of improved rate
accuracy follows. Applying the fixed-design four-indicator analysis
descriptively gives 95% ranges of 0.32–29.65% and 3.82–44.95% for the
remaining mass on C and D. Selection of this return criterion on the same
data prevents a confirmatory interpretation.

**A counterexample to early stopping by connectivity alone.** On B,
impact 5 preserved the graph in all 32 frames of the second hold. Si1
stayed above the mean of its starting neighbors throughout the dynamics.
The 160 fs relaxation left its height at +0.779 Å. Relaxation from 320 fs
instead led to −0.746 Å. This is a change in the relaxed basin, not a
dynamically observed inversion. Even complete graph recovery and one
matching minimum cannot certify renewal. The next discriminating test is
whether the electronic response to small displacements along out-of-plane
Si modes anticipates such ambiguity on an independent cohort.

## Independent electronic checks and limits

On A and B take the first observed degree-preserving two-edge switch
in a relaxed 320 fs product (indices 21 and 1). Use those geometries
and their two original preparations as starting points for unconstrained
GPAW 26.7.0 PBE, DZP, Γ, 0.20 Å grid parameter, 300 K occupations and
open z. Keep the 64 Å cell. Use the same 0.02 eV/Å force test and
150-step cap. Both selected products preserved the loss of 30–41 and
31–32 and gain of 30–32 and 31–41. Final maximum forces were 0.0164
and 0.0146 eV/Å. The A preparation also converged. The switched
structure was 1.686 eV higher in electronic free energy. The B
preparation failed at 0.0630 eV/Å. No converged energy difference
is available for B. Its 160 fs GFN1 minimum also had different
connectivity, so even persistence of the later minimum under PBE
does not establish the two-window observation.

Rechecking the [12 independent PBE irradiation
trajectories](exposure-sampling.md#independent-checks) on other
preparations gave four incomplete paths. Of the eight with complete
observations, the recorded holds have a common obstruction in one
unresolved isolated-Si case and one ring damage case. The required
paired minima are absent. There were no verified exchanges. These
checks do not estimate a PBE irradiation probability on C or D.
[Experimental beam manipulation](https://pubs.acs.org/doi/full/10.1021/acs.nanolett.8b02406)
provides precedent for competing rearrangements under different
conditions. It cannot calibrate these simulated rates.

## Reproduction and total accounting

The local archive `basin-3PC1vEj5-full.tar.gz` contains the study
protocols, Gym snapshot, code, raw trajectories, supplementary minima,
independent controls, results, job accounting and checksums. Run
`bash run.sh` in a fresh extraction to reconstruct the estimates.
Use `bash run.sh full` to re-check all recorded trajectories and
sparse forecasts. The README gives the solver build and acquisition
commands. No configuration-specific rates have been installed.

The main analysis including archive reads, library construction, both
types of intervals, structural checks and exposure calculation took
3.16 seconds for C and D. The 80 comparisons above reuse individual
job measurements. The scheduler recorded 80,190 allocated CPU-seconds
(22.28 CPU-hours) for this investigation through the additional
relaxations, including failed attempts, repeated electronic queries,
prior-cohort checks and both regression runs. The four independent
PBE jobs alone used 55,968 allocated CPU-seconds. This accounting
excludes the previous provider build, original evidence acquisition,
local summary work, final packaging and archive replay. The final
Python 3.11 run passed 493 tests. No synthetic transitions, physical
parameters or product definitions changed.

The raw scheduler log includes one failed environment setup and a
cancelled dependent survey. Of 41 interrupted scientific workers, 35
stopped on a comparison of cold and warm electronic forces and six on
supplementary self-consistency failures. Resume from completed records,
store the force differences and keep failures in the denominator. Nine
endpoint calculations failed in six trials. Every planned impact has an
original outcome record.

A fresh extraction reproduced the estimates, all 268 primary records,
seven controls, 34 additional paths and 64 sparse forecasts. Packaging,
replay and plotting added 580 allocated CPU-seconds for a total of
22.44 allocated CPU-hours. The report and figure in the repository
include the post-replay accounting. The archive holds the study snapshot
taken before plotting.
