# Which part of the electronic response can transfer?

**Research result.** An inexpensive energy model that failed on its own
can help locate sparse electronic force measurements on other sheets.
On six test sheets, 57 GFN1 evaluations per impact reproduced all 62
first-window classifications obtained with 321 evaluations. Four final
outcomes disagreed even with a second window and electronic relaxation.
On two further sheets the first-window score fell to 56/60. A selected
exchange failed its second hold. The most promising statistical use was
predicting a return to the original sheet, with independent verification.

The scientific target is the original verifier's distribution over
products including unresolved events. All sparse paths are **forecasts**.
The Gymnasium transition law, event library and acceptance tests are
unchanged.

## First, try transferring the surrounding lattice

The [previous chemical interventions](quantum-response-transfer.md)
suggested that distant dopants matter through deformation. To isolate
the effect of lattice dynamics, supply the true recorded coordinates
within two graph steps of C30. All other atoms start at rest at their
relaxed positions. For displacements u, propagate

$$M_E \ddot u_E = F_E(0) - K_{EE}u_E - K_{EI}u_I.$$

I denotes the ten supplied atoms, E the exterior. This tests the
[idea of a harmonic environment](https://www.beilstein-journals.org/bjnano/articles/2/90)
on the actual finite periodic sheet. Use 0.5 fs Verlet, central force
differences at ±0.01 Å, symmetrization and projection off uniform
translations. Halving the displacement changed the projected matrix
by 0.039% and 0.080% in relative Frobenius norm on sheets 0 and 8.
The transferable matrices use only donors 0 and 1, matching the
species on site 29. Use target masses and initial forces in both cases.

Mean exterior RMS displacement error in Å through each time on masks
2–6, with scattering weights within sheets and equal sheet weights,
was as follows.

| Response | 12 fs | 48 fs | 160 fs |
|---|---:|---:|---:|
| Frozen | .00237 | .0487 | .274 |
| Target matrix | .00110 | .0229 | .101 |
| Donor matrix | .00128 | .0242 | .117 |
| Target matrix omitting the C30 displacement | .00246 | .0164 | .066 |
| Donor matrix omitting the C30 displacement | .00246 | .0178 | .097 |

Extrapolating a small-displacement coupling from a departing atom can
degrade a forecast even when using that sheet's own matrix. Omitting it
also removes a real early response. This ablation does not justify a
physical cutoff.

Check the force that the reconstructed exterior exerts by recomputing
the **full electronic problem** at the imposed interior coordinates.
A further comparison drives the exterior with the older fitted energy,
correcting only the constant initial force error. Here are mean force
vector errors on shell two, in eV/Å, conditional on successful solves.

| Exterior | 48 fs, masks 2–6 | 160 fs, masks 2–6 | 160 fs, Si31,29,36 |
|---|---:|---:|---:|
| Frozen | 2.955 | 6.888 | 8.348 |
| Target matrix | .950 | 1.452 | 1.547 |
| Donor matrix | .927 | 1.647 | 1.589 |
| Fitted energy with initial correction | .322 | .650 | .547 |

At 160 fs the four rows retained 50, 49, 50 and 48 of 50 solves on
masks 2–6 and all 12 on the other sheet. Errors near C30 itself were
less predictable. The donor matrix gave .714 eV/Å at 160 fs on masks
2–6, compared with .694 when frozen. These conditional results motivate
using a cheap model over a short interval near an electronic measurement.
They do not supply trajectories for a freely moving reaction center.

## Transfer short force changes in time

Reconsider the [failed quadratic energy](quantum-response-transfer.md)
as a predictor of force **differences**. The surrounding sheet and
the reacting atoms now move together. No Hessian, bond switch, fitted
rate, target trajectory after startup or per-sheet fit is used.

Let h be the reference Verlet spacing, H the measurement spacing, and
a the reference acceleration. On a temporal Fourier component at
frequency ω the inverse centered second difference at spacing s has
symbol $-s^2/[4\sin^2(ωs/2)]$. Subtract the symbols at h and H.
The leading correction resembles [Numerov integration](https://user.it.uu.se/~perl/ODE_07/NumODEsbook.pdf#page=143)
with a finite reference spacing. Keeping one more term gives

$$
c=(H^2-h^2)/12, \qquad d=(H^4-h^4)/240,
\qquad y=x-ca+d\ddot a,
\qquad y_{j+1}=2y_j-y_{j-1}+H^2a_j.
$$

This expansion assumes smooth accelerations below the coarse sampling
limit. Rapid collisions can violate that assumption. No formal order
of convergence is claimed for the approximate nonlinear solve.

1. Initialize the two shifted coordinates from the original dynamics at
   H and 2H, including a centered ±1 fs acceleration difference. At
   H = 4 fs and h = 0.5 fs the prefix costs 19 electronic evaluations.
2. Predict x at the next y using the cheap acceleration plus the last
   measured bias. Approximate the second derivative of acceleration
   from the cheap model at two local Taylor displacements of ±1 fs.
3. Query the electronic force once at that predicted position q.
   Update the bias to the measured minus cheap acceleration there.
   Solve for x again at fixed y. Each solve uses six fixed iterations,
   refreshing the curvature every other iteration.
4. For comparing holds, interpolate accelerations with a quintic spline
   and solve the discrete position equation with pinned endpoints
   within each interval. Apply two corrections using cheap forces
   and cubic interpolation of the bias. Compute centered velocities
   with a Verlet endpoint estimate. The first and second holds use
   their own available samples.

```python
from atomfab_gym.simulation.recoil_fit import sampled_recoil

x, acceleration, probes = sampled_recoil(
    prefix_A, prefix_forces, masses_u, 0.5, 8, 38,
    fast_force, electronic_force, curvature_steps=2,
)
```

Supply the initial 19 fine frames, including the launch, unwrapped in Å.
Both force functions take positions and return eV/Å. The three outputs
cover 12, 16, …, 160 fs. The measured gradients belong to the query
positions. Do not pass these arrays as a reference trajectory.

On ten pilot impulses on the donors, extrapolating the last two
accelerations to locate each probe gave median 160 fs path RMS error
.01036 Å. Using the fitted force differences with the leading term
gave .00179 Å. Including the curvature term gave .00138 Å and reduced
the largest atom error from .164 to .033 Å relative to the leading
term. The three methods matched 9, 10 and 10 first labels. The pilot
is for method selection.

## Challenge the forecast

Keep the cold 48-site preparations, fixed +z incidence, 80 keV,
75° minimum center-of-mass angle and original 160 fs windows. The
[previous matched designs](quantum-response-transfer.md) supply six
lower, two middle and two upper draws on each of masks 2–6 and twelve
lower-band draws on Si31,29,36. Match impulses across masks. These
62 paths contain 22 distinct angular inputs. They were available
before the study. Use the archived GFN1-xTB protocol, with 300 K
electronic occupations and stationary nuclei before impact.

| Test | First label matches | Final forecast matches | Estimated excursion ≤0.1 eV through requested holds |
|---|---:|---:|---:|
| Masks 2–6 | 50/50 | 48/50 | 24/50 |
| Si31,29,36 | 12/12 | 10/12 | 9/12 |
| Selected Si31,27 exchange | 1/1 | 0/1 | 0/1 |

All six main control projections retained the sheet. Median path
RMS error among the 62 impacts was .00164 Å through 160 fs. The
largest single atom error was .441 Å. For estimated energy, integrate
work from q to x by endpoint trapezoid and use reconstructed kinetic
energy. At the first-window node of largest estimated excursion on
each of 70 paths including controls and the selected case, recomputing
GFN1 changed the energy by at most .00040 eV. None changed sides of
the 0.1 eV threshold. This checks the work approximation only. There
is no all-frame energy guarantee.

The full forecast applies the hold, image and relaxation tests to the
proposal, with its energy error separately recorded. It matched 27
returns, 16 damages and 15 unresolved outcomes. It predicted damage
for four more unresolved cases. Requiring the estimated energy screen
changed the match count from 58 to 47. No exchange occurred in this
sample. On the separately selected C5 exchange, the original GFN1
path retained all expected contacts in the final hold, with minimum
contact margin +.077 Å. The forecast failed 23 of 32 topology checks,
reaching −.260 Å at 304.5 fs. A successful first hold was insufficient.

For independent electronic evidence use the archived isolated and
shared-carbon PBE draws numbered zero, and repeat with 38 new GPAW
PBE force probes per case. The ten startup frames use the original
1 fs grid. Keep Γ, LCAO DZP, 0.20 Å nominal grid and 300 K
occupations. Both references and predictions returned at 160 fs.
Their path RMS errors were .00385 and .00164 Å. Estimated excursions
were .165 and .079 eV. Neither test involved a PBE exchange. They
test integration against PBE, leaving model disagreement and
experimental calibration unresolved.

## Count costs against the right statistical target

![The selected exchange loses a required contact in the second sparse hold. Relative costs depend on which quantity we estimate.](sparse-electronic-response.png)

Left, the minimum signed clearance over all required and forbidden
contacts in the exchanged graph. Positive values mean the entire graph
matches. Shading indicates the two holds. Right, estimated relative
cost at fixed precision using four forecasts per verification. One is
break-even. The three rows answer different questions.

Use nested [multifidelity sampling](https://epubs.siam.org/doi/10.1137/16M1082469).
Let Y be a verified one-hot mark, including unresolved. X is a frozen
forecast. Draw rn independent impulses and verify a random n, selected
independently of X. On that subset compute the difference on **the same
impulses**. For any fixed forecast, even a biased one,

$$
\hat p = \overline X_{rn} + \overline{(Y-X)}_n,
\qquad n V(\hat p)=V(Y)/r+(1-1/r)V(Y-X).
$$

V sums variances across the chosen channels. The formula accounts for
shared inputs. For stratification, combine means with physical masses
and independent variances with squared masses. Include failures in
every denominator. The estimate can fall outside the simplex. Clipping
it can introduce bias. The actual trials here are **paired validation
censuses**. The cost ratios project future nested designs from those
censuses. No verified records were substituted by predictions.

For a fixed stratum the projected cost × variance ratio against direct
sampling is

$$
(1-C_0/C_Y + r C_X/C_Y)
\left[1/r+(1-1/r)V(Y-X)/V(Y)\right].
$$

Here $C_0$ is the startup shared on an audited draw. For the six
sheets take total cost times the sum of the six separate variance
estimates at fixed sample proportions. This objective is a sum of
marginal errors. It does not assume the five sets of matched impulses
are independent or give the variance of their mean.

| Quantity estimated and control used | Six sheets, r=2 | r=4 | Mirror test, r=2 | r=4 |
|---|---:|---:|---:|---:|
| All marks, full projected product | 1.003 | 1.014 | .727 | .486 |
| All marks, forecast filtered by energy | 1.598 | 2.236 | .817 | .667 |
| All marks, first bond loss counted as damage | .949 | .983 | .992 | 1.063 |
| All marks, ambiguous first bond loss | .889 | .874 | .878 | .857 |
| Verified return only, first hold | .687 | .451 | .683 | .449 |

A genuine first hold classified as bond damage can finish as damage or
unresolved under the original verifier. Its minimum, second window
and other checks matter. The fourth row uses the midpoint of these two
unit vectors for this provisional label, minimizing the worst squared
distance to either endpoint. This is a numerical control for estimating
a mean. It assigns no physical probability. The fifth row asks only
whether the complete trial would verify an unchanged sheet. Both
alternatives were motivated by the first six sheets, then fixed before
the fresh trials finished. The gain is specific to the observable.
A return alone cannot distinguish a desired exchange from damage among
the remaining outcomes.

For the 62 impacts, dense propagation and checks took 14,102 worker
seconds. Stopping at the first hold when resolution is impossible
reduces the comparator to 13,786 seconds and 33,287 electronic calls.
The full forecast cost 3,892 seconds and 7,923 calls including 3,109
relaxation calls. The first hold cost 1,827 seconds, including startup
and reconstruction. Startup shared by an audit took 494 seconds in
total. The six dense and projected controls added 1,083 and 225 seconds.
Ratios use marginal cost on already prepared sheets. They exclude
fixed costs, interpretation overhead and queue time.

**Give the direct calculation the same narrower objective.** For the
last row, a single required hold frame with a changed bond, exchange,
non-intact graph, collision or incorrect site registration rules out
a verified return. Stop at that frame. For an inversion that requires
the entire hold, finish the hold. Only the provisional returns need
relaxation. This reduces the six-sheet reference cost to 8,463 seconds
and 20,434 electronic calls. The stop concerns the binary question only.
The unresolved and damage rates cannot be recovered from those prefixes.
The stopping times were measured by replay using the recorded frame
timings. The comparison omits incremental time for the early rejection
check, favoring the dense calculation.

## Fresh impacts and the limits of the claim

Two prospective three-Si configurations reached the force tolerance
but failed threefold coordination. Si31,41,8 failed at 8 and 43.
Si31,41,16 failed at 31. The predeclared fallback Si31,41 passed,
including its unforced control. Reflection about C30 followed by
site permutation and a common translation reproduced the earlier
Si31,29 donor to within 0.000000081 Å per coordinate. This is a test
of **new impulses on symmetry-equivalent chemistry**. The three
preparations cost 537 calls and 211 worker seconds together.

Seed 9301518 drew 24 independent impacts at C30 from the full retained
cross section, without splitting into energy bands. The measured GFN1
outcomes were as follows. Intervals are individual two-sided 95% exact
binomial intervals.

| Verified mark | Count | Fraction | Interval |
|---|---:|---:|---:|
| Return | 6 | .250 | .098–.467 |
| Damage | 7 | .292 | .126–.511 |
| Unresolved | 11 | .458 | .256–.672 |
| Exchange | 0 | 0 | 0–.142 |

The unscreened full forecast matched all 24 outcomes, including
the unresolved ones. Nineteen passed the estimated energy screen.
The first hold by itself called 14 cases bond damage, of which
only seven verified as damage. Marginal worker seconds were 5,686
for the dense trajectories, 1,392 for complete projections and
692 for first holds. Direct verification of returns alone cost 3,221
seconds and 7,370 calls. The dense control took another 207 seconds.
The training data for the existing energy model cost about 60,680
seconds and its fit another 93 seconds. This study alone could not
amortize that investment from scratch.

### Can the savings survive statistical uncertainty?

```python
from atomfab_gym.simulation.recoil_sampling import paired_screen_variance

result = paired_screen_variance(verified_one_hot, forecast_one_hot)
```

Use separate strata and independent paired draws. The function reports
sample variances and simultaneous population bounds. Write d for
disagreement probability. Then $2d(1-d) \le V(Y-X) \le 2d$,
since the squared norm of an error is two and its conditional mean
has norm at most $\sqrt{2}$. Use simultaneous binomial limits on d
and all mark probabilities. For direct variance use $1-\sum p_i^2$,
the largest class bound and binary groupings. Even with perfect
agreement, the simultaneous upper bound on d for the complete
product was .240 when splitting .05 across the three hard forecasts.
There is no certification of the full product cost advantage.

For the binary return test, a tighter test was fixed before the first
new outcomes. With any error it returns no finite bound. Otherwise use
the smaller of the two correct counts as the statistic k. Under
$V(Y-X)/V(Y) \ge t$ and minority probability p, disagreement must be
at least $t p(1-p)$. Cover $[0,1/2]$ with 4,096 intervals $[l,u]$.
Within one interval the mass of all correct predictions is at most
$s=1-t l(1-l)$, and the mass of correct minority predictions at most u.
The probability of zero errors and at least k successes of each kind
is increasing in each correct mass. At a fixed sum it is largest at
equal masses, subject to the minority cap. An upper bound is therefore

$$
s^n \Pr\{ k \le \operatorname{Bin}(n,\min(1/2,u/s)) \le n-k\}.
$$

Maximize over intervals, then invert this upper tail. With k=6 the
one-sided 95% upper bound on the residual/direct variance ratio was
.557 rounded up. Holding the measured relative worker costs fixed,
this implies upper cost ratios 1.064 and 1.199 for r=2 and 4 with
the early-stopping comparator. Both allow a slowdown. Timings
themselves vary. The bound is specific to this binary question, one
preparation, fixed sample size and predictor.

An **exploratory** check includes uncertainty in electronic call count.
For iid nonnegative direct costs C with mean μ,
$\mathbb E[\prod C_i]=μ^n$. Markov's inequality gives the lower
limit $(.005\prod C_i)^{1/n}$, here 245.17 calls. Using .045 for
the variance test gives .580. For two predictions per verification
the extra work is bounded by 57 plus 38 calls with prefix reuse.
Combining the limits gives 1.097 rounded up for relative call count
times variance. Charging the dense calculation for every competing
product would give an apparently favorable .972 bound. That extra
work is unnecessary for the binary question. This choice
of cost analysis was made after seeing results. A prospective
replication is needed. It excludes non-electronic costs and makes
no guarantee about total runtime.

### Different arrangements and a different beam site

Test the frozen first-window method on two further archived GFN1
sheets with different three-Si arrangements and independent seeds.
Use both C30 and C32. A has Si15,31,33 and D has Si18,31,46.
First labels matched 35/36 and 21/24. Estimated energies passed on
16/36 and 4/24. Both unforced first windows returned. These are
retrospective tests. The frequency estimates below apply the actual
angular band weights within each site.

| Sheet and site | Dense return | First-hold forecast | Estimated relative cost × variance, r=4 |
|---|---:|---:|---:|
| A, C30 | .602 | .739 | 1.252 |
| A, C32 | .274 | .274 | .467 |
| D, C30 | .821 | .821 | Undefined |
| D, C32 | .492 | .492 | .481 |

One incorrect return on A at C30 had mass .137. On D at C30 every
within-band reference indicator was constant, so the variance ratio
is undefined. Treating a zero sample residual as a known zero would
give unwarranted confidence. All 60 trials together had one error
on binary return. These tests establish neither universal savings nor
a transferable rate.

## Scope and replay

The dense references describe cold finite periodic sheets. Real
[Si motion](https://arxiv.org/abs/1407.4274) and
[atom-by-atom manipulation](https://arxiv.org/abs/1712.08755)
establish the phenomenon. They do not validate the absolute 80 keV
rates on these interacting sheets. A first-change beam probability
would also need every illuminated nucleus, the physical fluence,
competing products and uncertainty on unresolved mass. Keep the
original event library for that purpose.

The local archive `boundary-CfNml0PS-full.tar.gz` contains the design
notes, measurements, accounting, scripts and package snapshot. Run
`WORKERS=6 bash run.sh full` in a fresh extraction to replay analyses
with recorded electronic queries. The audit additionally spent 2,880
GFN1 evaluations on matrix construction and stability checks, 1,488 on
the boundary interventions, 70 on the work check and 76 new PBE probes.
None are required by the sparse GFN1 estimator. A useful next test is
to fix the computational budget and error criterion on an unrelated
preparation before evaluating a return forecast. Keep independent
audits even for impacts predicted to be harmless.
