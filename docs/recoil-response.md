# Inverse recoil calculations

See the [lattice perturbations and inverse launch tests](recoil-stabilization.md) for new evidence on passage, capture and statistical support.

**Research status** — These offline tools estimate first-flight motion and the elastic cross section of a proposed region of initial velocities. They also test [energy available for passage](#can-a-single-projected-state-diagnose-passage) and [sparse electronic force evaluations](#can-cheaper-inner-steps-reduce-the-number-of-electronic-solves). See the [static force tests](#can-a-few-static-force-calculations-replace-recoil-trajectories), [audit design](#how-small-an-omission-could-an-independent-audit-exclude) and [four-Si transfer test](#four-silicon-dopants-on-a-previously-unseen-sheet). The released synthetic, literature, molecular dynamics and event models keep their original behavior.

For the newest tests, see [transfer from one axial recoil](#transfer-from-one-axial-recoil), [passage and capture](#passage-and-capture) and [sparse force processing](#sparse-force-processing).

A carbon that rises can return to its site, exchange with Si, form another structure or leave. A long excursion alone distinguishes none of these endpoints. For verified outcomes use [controlled recoil trajectories](history/quantum_events.md). See also [primary knock-on space and branching](https://doi.org/10.1126/sciadv.aav2252) and [direct Si jumps](https://arxiv.org/abs/1407.4274).

## Integrate before drawing directions

At one nucleus, each plane imposes a condition on the instantaneous velocity increment in Å/fs. For a condition on the final velocity, subtract the initial projection from the threshold. Integrate disjoint regions separately. One barn equals 10⁻⁸ Å².

This example checks an exactly soluble geometric cut on a stationary carbon. The half-plane and angle below have no chemical meaning.

```python
import numpy as np
from atomfab_gym.physics.probe import ElasticCollisions
from atomfab_gym.simulation.recoil_regions import region_cross_section, sample_region_angles

law = ElasticCollisions(80., [0, 0, 1], np.array([12.011]), np.array([6]), np.zeros((1, 3)))
xmin = np.sin(np.deg2rad(75 / 2))**2
normals = np.array([[1., 0., 0.]])
thresholds = np.array([0.])
area = region_cross_section(law, 0, normals, thresholds, xmin)
np.testing.assert_allclose(area, law.cross_section(xmin)[0] / 2)
rng = np.random.default_rng(91)
x, phi = sample_region_angles(law, 0, normals, thresholds, xmin, rng)
dv = law.impulse(0, x, phi)
assert np.all(normals @ dv >= thresholds)
```

Write $x = \sin^2(\theta_{CM}/2)$ and map $(x,\phi)$ to the unit sphere with latitude coordinate $2x-1$. The moving-target impulse is affine on this sphere. Each plane clips out a spherical cap. Intersect its circular boundary with the remaining caps, including the lower scattering cutoff. Stokes' theorem reduces the integral to oriented arcs of the existing cross-section tail times $d\phi/(2\pi)$. This borrows the boundary-integration idea from [spherical lighting integrals](https://cseweb.ucsd.edu/~viscomp/projects/ash/PaperData/ash.pdf). The weight here is the screened elastic law.

The inverse sampler raises the cutoff until the remaining area equals a uniform draw in the original area. It then samples the surviving azimuth intervals in proportion to their lengths. For a randomized audit, draw from both the proposed region and its complement and weight each by its own area. A hand-picked impact cannot estimate an unconditional rate. Include unresolved outcomes and cutoff exclusions separately. See [stratified evidence and uncertainty](history/quantum_validation.md).

On 200 seeded moving-target regions with 1–6 planes and a 75° cutoff, doubling twice from 32 to 128 quadrature nodes per arc and independently splitting each region with a new plane both changed the answer by less than 7 × 10⁻¹² of the full cutoff area. This is a convergence diagnostic. Small regions can have larger relative errors. The [tests](../tests/test_recoil_regions.py) include an independent polar integration and a rotated cap occupying 5 × 10⁻⁸ of the sphere.

### When the required work depends on direction

For three post-impact transverse velocity vertices in Å/fs, `work_patch_bounds(law, atom, velocity_xy, work_eV, xmin)` returns a lower and upper cross section for passing an affine energy threshold, followed by the total cross section in that triangle. The required positive axial speed is proportional to the square root of the threshold. The plane through the three speeds underestimates the required speed and gives an outer area. A tangent overestimates the speed and gives an inner area. Subdivide at edge midpoints to narrow the numerical gap. This bounds the area of the stipulated affine model only.

In one test with a stationary carbon, six triangles extended to 0.05 Å/fs at 60° intervals. They covered 7.9192 of 154.6208 barns above the angular cutoff. The rest was outside that model's support. An independent meridian integral of a nonuniform test threshold gave 4.714952 barns. Two rounds of subdivision gave 4.714463–4.716268 barns. The threshold in this numerical test has no product interpretation.

## Estimate outward work once per preparation

Let $h$ be the increase in the struck atom's coordinate along the beam. A low-cost electronic method supplies the axial force on a curved probe path as neighboring coordinates respond. At a few matched static displacements, hold the other coordinates fixed and compute the high minus low energy $D(h)$ and corresponding force difference. The approximation is

$$
W(h)=-\int_0^h F_{\rm low,curved}(s)\,ds + D(h)-D(0).
$$

This assumes that the correction due to motion of the surroundings transfers between electronic methods. It also assumes one outgoing work curve can describe different impulses at the same preparation. Both approximations can fail. The threshold for a desired rise is set by the largest intermediate work, even if the endpoint energy is lower.

```python
from atomfab_gym.simulation.axial_response import AxialResponse

def probe_response(ray_h, ray_fz, static_h, delta_energy, delta_fz, speed):
    profile = AxialResponse(12.011, ray_h, ray_fz, static_h, delta_energy, delta_fz)
    threshold = profile.required_speed([2.84, 5.0])
    rise, elapsed_fs, turned = profile.excursion(speed)
    return threshold, rise, elapsed_fs, turned
```

Both height grids increase from zero to the same final height. Use Å, eV, eV/Å and Å/fs. A false turn flag means the atom reached the last probe. The predicted time is a microscopic flight time. Never convert it into a dwell, fabrication time or rate. To integrate a positive-z threshold, use a plane with normal `[0., 0., 1.]` and subtract the initial axial velocity. This yields the cross section for the modeled excursion with no time limit.

The implementation integrates a cubic force spline and adds a Hermite interpolation of the static correction with slope equal to minus the force difference. It locates stationary points before inversion. Near a stationary barrier the transit time can diverge. Test convergence by varying both the scan spacing and the time quadrature panel count. The solver refuses heights outside the scans.

### Initial tests

The cold pilot used the [reference PBE settings](history/quantum_validation.md), C32 on a 48-site periodic sheet, normal +z incidence at 80 keV, and GFN1-xTB as the cheaper electronic method. These are comparisons with particular numerical calculations. The k-point and preparation limitations of the reference still apply.

For each geometry sample both static curves at 0, 0.5, 1, 1.42, 2, 2.5, 2.84, 3.5, 4.2 and 5 Å. For the auxiliary probe prescribe the axial speed from 16.875 eV minus the increase in frozen GFN1 energy. Stop if insufficient energy remains. Propagate the other coordinates from rest by velocity Verlet at 0.5 fs, subtracting the initial GFN1 residual forces on those coordinates. Use the raw axial force for the work integral. This auxiliary prescription estimates where to probe. No driven path qualifies as an irradiation trial. Every reference flight uses its own unmodified recoil and forces.

On 15 observed trajectories from five preparations, compare the first turn or first 5 Å crossing. A turn below 2.84 Å counts as short. A higher turn counts as long. A 5 Å crossing before a turn counts as an outward crossing. Report decisions later than 100 fs as indeterminate. The two cases on the offset pair that invalidated the first model were already known during development of the corrected curve.

| Model | Mean absolute rise error, capped at 5 Å | Mean absolute time error | Correct by 100 fs | Indeterminate |
|---|---:|---:|---:|---:|
| Two fitted work curves mixed by bonded Si count | 0.293 Å | 7.56 fs | 13/15 | 0 |
| Frozen PBE alone | 0.734 Å | 18.97 fs | 9/15 | 1 |
| Frozen GFN1 alone | 0.492 Å | 13.98 fs | 10/15 | 0 |
| Curved GFN1 alone | 0.333 Å | 7.88 fs | 13/15 | 0 |
| Curved GFN1 plus static correction | 0.166 Å | 10.20 fs | 14/15 | 1 |

The corrected model predicted the remaining crossing at 115.4 fs. PBE crossed at 69.7 fs. Omitting the deadline gives 15/15 on this development panel but hides a large timing error.

### Prospective checks

The test inputs and predictions were recorded before calculating these flights. Two kicks use the same reflected specimen. The third uses a new three-Si arrangement with two Si neighbors of C32. The sample is too small to establish generalization to arbitrary configurations.

| Preparation | Initial axial energy | Predicted rise or crossing | PBE rise or crossing | Predicted time | PBE time |
|---|---:|---:|---:|---:|---:|
| Reflected isolated Si | 13.384 eV | 2.404 Å | 2.535 Å | 30.4 fs | 31 fs |
| Reflected isolated Si | 15.280 eV | 2.684 Å | 2.766 Å | 31.9 fs | 33 fs |
| Si at 18, 31, 33 | 13.384 eV | 5 Å crossing | 5 Å crossing | 132.0 fs | 70.8 fs |

The third prediction was indeterminate at the 100 fs deadline. Its energy exceeded the estimated 5 Å barrier by only 0.098 eV. The largest work error over the two higher angular strata of the development set was 1.28 eV. Varying this barrier by that much changed the implied 80 keV crossing area from 7.13 barns to a range of 3.18–11.76 barns. This stress range has no statistical coverage guarantee.

**Why the initial side matters.** Reflecting the entire relaxed isolated sheet about the midplane preserves composition, connectivity, in-plane positions and pair distances. The beam stayed along +z. At the [previously selected exchange impulse](history/quantum_validation.md), both velocity arrays matched exactly, including the 15.51685 eV total recoil. The original calculation verified an exchange. The reflected calculation verified no change. Both no-impulse controls passed. The holds and relaxed endpoints determined the marks. A connectivity key alone loses the relevant three-dimensional orientation.

**A third outcome at the same impulse.** With Si at 31 and 22, C32 still had just one Si neighbor. The 20 Å calculation ran out of electronic grid after the 150 fs checkpoint and remains unresolved. Translating that same preparation into a 52 Å slab and repeating the recoil and control gave a verified C32 ejection at 320 fs. The largest position difference between cells over the first 100 fs was 0.00241 Å or less. The other kick on this arrangement had inconsistent windows and remains unresolved. The separate three-Si test also verified ejection. All four new PBE preparation controls passed. These selected calculations show the risk of using one threshold per first-neighbor count. They cannot estimate frequencies or isolate the effect of just one bond. The denser k-point check changed the root mean square force by about 0.23 eV/Å on the new multi-Si preparations, so electronic convergence remains a material limitation.

**Opposite azimuth.** Six extra curved probes at a transverse speed of 0.05 Å/fs allowed a quadratic fit to work as a function of transverse velocity. For a further test, reverse both transverse components of the middle-band kick on the isolated, opposite, offset and shared preparations. Keep its axial component and total energy fixed. On these four new PBE flights, mean absolute work error fell from 0.564 to 0.253 eV while mean absolute rise error increased from 0.033 to 0.281 Å. Both methods gave three correct classifications by 100 fs. The single probe abstained once and the quadratic predicted one wrong category. These comparisons stopped at the first turn or 5 Å. No structural outcome was assigned.

Once the profile was built, 1,000 single-speed queries on one CPU took about 0.10 ms each at the median. Computing three thresholds together took about 0.022 ms. Setup is substantial. Each of seven probes required ten PBE static points, ten GFN1 static points and 92–125 GFN1 path points in addition to the preparation. Use the curve for repeated queries on the same preparation only.

### Where the approximation fails

* Across four earlier GFN1 panels of 36 draws each, the 5 Å criterion selected 31 verified ejections, one unresolved result and no resolved non-ejections. One verified ejection fell outside. It missed all nine instances of structural damage on the opposite pair. The isolated returning-flight region contained two verified exchanges and ten unresolved outcomes. These stratified counts cannot be used as event probabilities.
* At 1.42 Å the axial curve predicted 8.75 eV of work on an oblique thermal trajectory where PBE lost only 4.64 eV. A first-order harmonic correction also failed. Orientation, velocity, evolving coordination and phase matter.
* For the isolated case, averaging the 2.84 Å criterion over only Gaussian axial velocities of variance 320,000 (m/s)² gave 0.000668 and 0.0214 barns at 55 and 60 keV. The [conditional jump scales from experimental timing](history/differential_calibration.md) are roughly 0.0274 and 0.298 barns. Flight and exchange are different observables. This comparison rules out a direct substitution under those assumptions. No parameters were adjusted to the timing data.
* `displacement_gradient` pulls a finite-time displacement back through velocity Verlet, using one transposed force-Jacobian product per step. Its input is a local derivative. In one PBE finite-difference test the time-shift derivative even had the wrong sign. Check force convergence, translation invariance and perturbed trajectories before using a tangent plane for sampling.
* `force_response` propagates differences between two force calculations forward through the same integrator. Evaluate both forces at each **same reference geometry** and supply alternative minus reference. This isolates how a discrepancy early in the flight could affect a later measurement.

### Testing a force approximation

Assume positions in Å, time in fs, masses in u and forces in eV/Å. For a reference force $F$, perturb it by $\epsilon R$, then differentiate the discrete trajectory at $\epsilon=0$. The initial positions and velocities do not change. At frame $j$, the force variation is $R_j + D F(x_j)\,\delta x_j$. Use this in both half kicks of velocity Verlet. The forward calculation needs one force Jacobian times a vector for each subsequent frame. The Jacobian need not be symmetric.

```python
import numpy as np
from atomfab_gym.simulation.recoil_regions import force_response

def estimate_change(path, masses, dt, reference, alternative):
    differences = np.stack([alternative(x) - reference(x) for x in path])

    def derivative(j, direction):
        step = 1.e-5 / max(1., np.linalg.norm(direction))
        x = path[j]
        return (reference(x + step*direction) - reference(x - step*direction)) / (2*step)

    return force_response(differences, masses, dt, derivative)
```

Use unwrapped coordinates and a fixed simulation cell. Check the finite difference step against electronic noise. If only a few alternative forces are available, interpolation introduces an additional assumption. Test it on separate full paths. The returned arrays estimate changes in position, velocity and force to first order. Adding them to a reference trajectory does not yield a verified trajectory. Keep approximate paths out of the event library.

Keep the distinction between a proposal for selecting calculations and a calibrated event model. A physically valid transition still requires evidence for isolated and interacting structures, competing channels, thermal phases and independent experimental rates.

## A short trajectory as a test of the mechanism

These calculations use an initial segment of **unmodified** recoil dynamics. They address two different geometric questions. Does C reach a specified height before it turns? Does its projection pass that of a particular Si? A carbon can pass Si and then leave the sheet. Even a return to the sheet with the projected order reversed does not verify exchange. The [structural procedure](history/quantum_events.md) still applies.

### Force decay on the outgoing path

`exponential_excursion` takes two heights, the two corresponding axial forces and the later speed. Let the current opposing acceleration be $g>0$ and $s$ the remaining displacement from the second sample. Approximate the acceleration by $-g\exp(-ks)$, where $k$ is the negative logarithmic slope of the opposing force with height. This is a local description of **work along the actual path**, including movement of the neighbors. It is independent of the force provider.

For initial speed $v$ and later speed $u$, conservation of work on this one-dimensional curve gives $du/dt=-(g-kv^2/2)-ku^2/2$. Integrating this scalar equation gives a turn or crossing without another force call. The implementation handles the constant force limit and uses a hyperbolic sine identity when the terminal force is small. Use two samples on the same outward branch. The method rejects nonretarding forces. Re-evaluate when different sample windows disagree.

```python
from atomfab_gym.simulation.axial_response import exponential_excursion

def remaining_flight(trace, carbon_id):
    # Here trace contains frames 0 through 30 at a spacing of 1 fs.
    h = trace["unwrapped"][:, carbon_id, 2]
    vz = trace["velocities"][:, carbon_id, 2]
    if (vz <= 0).any() or (h - h[0]).max() >= 5:
        return None  # the requested first flight already ended
    fz = trace["forces"][:, carbon_id, 2]
    return exponential_excursion(12.011, h[[25, 30]]-h[0], fz[[25, 30]], vz[30], 5.)
```

Retrospective test with forces at 25 and 30 fs. Score height and time at the first 5 Å rise or the last positive-velocity frame before reversal. Errors are averages over eligible flights only. The baseline continues at the 30 fs acceleration. Several preparations and impulses repeat across providers, so the rows are separate tests of the approximation on their respective dynamics.

| Dynamics | Eligible / examined | 5 Å crossings | Wrong crossing decisions, constant / exponential | Mean height error, constant / exponential | Mean time error, exponential |
|---|---:|---:|---:|---:|---:|
| PBE | 28 / 32 | 8 | 4 / 0 | 0.107 / 0.010 Å | 1.75 fs |
| GFN1 | 33 / 46 | 6 | 6 / 0 | 0.153 / 0.017 Å | 7.36 fs |
| SCC-DFTB | 37 / 44 | 7 | 5 / 0 | 0.159 / 0.018 Å | 2.45 fs |

Three PBE, twelve GFN1 and six DFTB flights had already ended. One PBE and one GFN1 segment lacked two retarding samples. One DFTB flight ended recording before its reference measurement. The PBE set includes older preparations, thermal diagnostics and short runs. These numbers test flight geometry only. Some preparation controls failed for studies in this group, precluding their use for rates.

Across the 28 eligible PBE flights the first turn or crossing took 1,401 integration steps in total. Observing 30 fs each cost 840 steps. This comparison excludes setup, initial force calls and all product verification. On one GFN1 flight the estimated time was 202.7 fs against 36 fs observed. Shortening the window to 2 fs even got the crossing decision wrong on that flight. Local force decay can change quickly. No global error guarantee follows from the small mean height errors.

### Projected passage

Define +x along the initial projected C-to-Si direction, with +z along the beam. Follow the same periodic images throughout. Use a continuous relative vector from Si to C, starting with $x<0$. At the observation time, let $I=x^2+z^2$, $L=z\dot{x}-x\dot{z}$ and $Q=z\ddot{x}-x\ddot{z}$. The masses cancel in these specific quantities. Freeze $I$ and $Q$. Estimate the time $T$ for carbon to fall to a return plane by continuing its instantaneous negative axial acceleration. The margin in radians is

$$
(LT + QT^2/2)/I - \operatorname{atan2}(-x,z).
$$

`passage_margin` returns $T$, the margin omitting $Q$ and the full margin. A positive sign predicts passage. The inputs are relative coordinates, velocity and acceleration in the xz plane and **absolute** carbon height above the return plane, signed axial velocity and axial acceleration. Convert forces to acceleration with `force_eV_A / (mass_u * FS**2)` using `FS` from `atomfab_gym.physics.units`. This local projection discards out-of-plane motion relative to the xz plane, later torque changes and rebonding.

The test used one initially bonded Si, a 30 fs observation and the first crossing of $x=0$ after a 1.42 Å rise. Stop at the first sampled return below that height, a 5 Å rise or 96 fs. Use the full inferred $T$ for the forecast. Only score traces covering 96 fs with the carbon still in the observation window, a negative axial acceleration and no earlier passage. Of 32 PBE traces, eight had multiple Si neighbors, four were short and three were outside the window. The torque estimate got 17/17 eligible cases right during development. Omitting torque gave 16/17. Treating a turn at 2.84–5 Å as a passage gave 14/17. On 24 eligible GFN1 traces and 22 eligible DFTB traces the torque estimate got 23 and 20 right respectively. These checks compare each provider to itself.

### New PBE tests at four carbon sites

The angular predictor, its comparators and the scoring rule were fixed before four additional 96 fs PBE trajectories. Both sheets received the same first high-band recoil at each of two sites near Si31, using 80 keV along +z, seed 20261218 and 1 fs steps. The 30 fs forecasts were logged before step 40 of every calculation. Each trajectory passed the integration and energy checks through 96 fs, with maximum energy excursion 0.0571 eV.

| Preparation | Site | Momentum margin | Including torque | Observed passage by 96 fs |
|---|---:|---:|---:|---|
| Si31 | 30 | −0.325 rad | −0.530 rad | No |
| Si31 | 44 | +0.323 rad | +0.527 rad | Yes, 67 fs |
| Si31 and Si34 | 30 | −0.968 rad | −1.253 rad | No |
| Si31 and Si34 | 44 | +0.069 rad | −0.179 rad | No |

The torque predictor got 4/4, versus 3/4 for momentum alone and 2/4 for the height rule. With only one positive, always predicting no passage also gets 3/4. C30 on the isolated sheet came within 0.072 Å of reversing the order. These are four selected directions on two known preparations. None lasts long enough for a structural mark. The separate two-point height estimate gave 0.0168 Å mean absolute error here. It was developed during these simulations and is a retrospective comparison.

For a sensitivity test hold positions and velocities fixed at 30 fs. Allow both C and Si force vectors to vary independently within balls of radius $\epsilon$. Bound the torque error by $\sqrt{I}\epsilon(1/m_C+1/m_{Si})$ in consistent units. Use the extreme axial accelerations to bound $T$, then take extrema of the quadratic over that interval and the torque bounds. The outer interval kept all four signs at 0.23 eV/Å. At 0.45 eV/Å it contained zero for C44 with two Si (−0.422 to +0.103 rad). These are stipulated stress levels. The bounds omit errors accumulated before 30 fs, changes to later dynamics and model discrepancy.

## Integrating uncertainty in a proposed boundary

Consider a directed launch feature vector $f=A\Delta v+c$. One hypothesis is that the sign of $w^T f-b$ predicts a specified geometric event. Orient each feature so that increasing it should favor the event and restrict weights to the nonnegative unit simplex. All resolved positives and negatives must be strictly separable. Omit unresolved records from the constraints and report their counts. If separation fails the entire family is rejected.

`threshold_vertices` returns extreme weights and cuts of the closed feasible polytope, using linear programming and half-space intersection. The worst and best margins occur at vertices. This is useful with two or three features. The number of vertices can grow rapidly in larger problems. For each extreme plane the impulse normal is $w^T A$ and the threshold is $b-w^T c$. There is no need to simulate collisions to integrate that family.

`boundary_regions` splits the impulse domain by the first plane that disagrees with the first sign, adapting the principle of [disagreement-based active learning](https://jmlr.csail.mit.edu/papers/volume13/hanneke12a/hanneke12a.pdf). The cells partition the domain except for boundaries of zero area. The following function returns three areas in Å², keyed by unanimous positive (+1), disagreement (0) and unanimous negative (−1).

```python
from atomfab_gym.simulation.recoil_boundary import boundary_regions, threshold_vertices
from atomfab_gym.simulation.recoil_regions import region_cross_section

def split_launches(law, atom, xmin, features, passed, A, c):
    weights, cuts = threshold_vertices(features, passed)
    area = {-1: 0., 0: 0., 1: 0.}
    for sign, normals, levels in boundary_regions(weights @ A, cuts - weights @ c):
        area[sign] += region_cross_section(law, atom, normals, levels, xmin)
    return area
```

For targeted calculations choose a positive-mass cell with probability proportional to its area within the requested group. Use `sample_region_angles` on that cell. Retain independent checks in both agreement groups. Freeze the partition before collecting a validation batch. For an unconditional estimate, weight the three groups by their areas, account for every unresolved and excluded case, and keep the sampling records. Separately constrain the support in geometry, phase and velocity. The functions do not infer where a material model is valid.

### Trying to eliminate the initial 30 fs

Three attempts illustrate how confident extrapolation can fail.

* A reflection-augmented kernel prediction of the reduced state at 30 fs reproduced the sign of the full angular margin in 12 of 20 archived PBE tests with entire groups held out. It got all four new signs right, including the isolated C30 case where its margin was only −0.061 rad. A probe calculation using driven GFN1 paths plus a static PBE correction reproduced 8 of 12 margin signs. These data include short trajectories used only for their early states.
* A launch-only family used velocities along +z and the upward normal through the three neighbors of Si, both relative to the other four atoms bordering the C–Si edge. The third feature was the mean length of the two C–C bonds of the struck carbon. All three weights were nonnegative. For Si on the outgoing side, this separated the 18 archived cases with complete projection records across both lattice spacings. These features were selected on those data. On the four new launches at 80 keV the disagreement areas were only 0.0145–0.0257 barns out of 154.621 barns. Despite this near unanimity the family predicted two false passages and failed the joint separation test. With only the 1.42 Å calibration data, combining all three feasible two-feature alternatives left two of the four new launches undecided. The other two signs were correct.
* A separate ejection hypothesis used initial axial speed relative to the mean of the three neighbors and the sum of their distances from the struck carbon. It fitted the 15 resolved cold PBE endpoints, with three unresolved. Axial speed with Si-neighbor count alone did not separate them. On 144 cold GFN1 cases the distance model agreed on 71 resolved events, abstained on 12 and encountered 61 unresolved. In the 96-shot 300 K GFN1 panel one verified exchange fell in the unanimous ejection region. Another 45 outcomes were unresolved. Agreement on selected cold geometries does not justify transfer across thermal states or electronic methods.

As a further stress test, the rejected three-feature family on isolated C32 gave unanimous-positive to possible-positive areas of 0.00121–0.00123 barns at 55 keV and 0.0336–0.0340 at 60 keV. This integration varied only the struck atom's axial speed with variance 320,000 (m/s)², retaining its effect on the elastic collision law. The [nominal jump scales from exposure records](history/differential_calibration.md) were 0.0274 and 0.298 barns. The observables differ. The disagreement interval is conditional on a family and has **no statistical coverage or product meaning**. Neither a universal rate nor a calibrated experimental transition follows from this exercise.

## Can a shared approximation replace the 30 fs quantum prefix?

A subsequent offline test fitted **early motion** using 36 older PBE launches on 48-atom sheets. A common 210-coefficient force approximation used gradients of bond lengths, angles and distances between neighbors in the original three-neighbor graph. The angular and radial form was motivated in part by [graphene valence force models](https://arxiv.org/abs/0905.3718). The fit used only the first 30 fs. A soft stationarity condition used the positions of a relaxed start. No force observations at a new preparation went into the initial prediction. This is a local effective potential on a fixed graph. It has no validated continuation through changes of coordination.

Withhold groups of related paths, keeping the reflected isolated configurations together. The short calculation predicted 20 of 21 observable projected crossings or non-crossings correctly. An earlier direct regression predicted 15. These are development results. In a harder test, withholding **every** trajectory with the same number of Si neighbors around the struck carbon reduced agreement with the 30 fs PBE angular sign from 23/24 to 14/24. There were no initial Si–Si first-neighbor bonds in training.

### Independent preparation check

Two new cells used opposite buckling of Si31 and Si34, and same-side buckling of Si29, Si31 and Si34. Both retained the intended graph after relaxation. For each, two launches struck C32 and a third struck C30. Use the fixed 80 keV normal beam and the original draw keys, bands 2 and 1 with replicates 8 and 0 at C32, band 2 replicate 0 at C30. The high C32 draw had been selected for an earlier isolated exchange. These paired challenges cannot estimate occurrence frequencies.

Predictions were fixed before each preparation's unforced recoil calculations. Compare the 30 fs state to GPAW PBE with the original Gamma-point, 0.20 Å grid, DZP, 1 fs step protocol. The GFN1-xTB comparison uses exactly the same initial nuclear states and kicks, with its own 0.5 fs step. Each figure is a mean absolute error or a mean vector error norm.

| Observable | Shared approximation | Comparison |
|---|---:|---:|
| Carbon position, six cases | 0.127 Å | 0.217 Å for GFN1-xTB |
| Relative C–Si position, five single-neighbor cases | 0.156 Å | 0.236 Å for direct regression |
| Angular margin, five | 0.434 rad | 0.384 rad for direct regression |
| Correct angular sign, five | 4 | 3 for direct regression and 3 for GFN1-xTB |

The reference itself is sensitive to the electronic approximation. At the two starting geometries, moving to a 2×2×1 k mesh changed force components by 0.200 and 0.256 eV/Å RMS, compared with 0.0124 and 0.0116 eV/Å when changing the grid alone to 0.16 Å. A closer match to this PBE calculation does not establish experimental accuracy.

A secondary study asked how much six independent electronic force calls could correct. Evaluate PBE at **predicted** positions at 3, 9, 15, 21, 27 and 30 fs. Use the first five as midpoint samples of the effect of force differences on each observable. Include the endpoint force for velocity and angular quantities. This adapts [dual-weighted residual estimation](https://doi.org/10.1017/S0962492901000010) to the discrete trajectory. The angular error fell to 0.156 rad. Alternatively, linearly interpolating discrepancies and using `force_response` gave 0.217 rad. Both still missed the same sign.

**A failure on C30 matters.** Every fit omitting one earlier training group at a time predicted a positive angular margin for the opposite-buckling pair. The PBE state gave −0.129 rad. Yet the actual projected order did reverse at 62 fs. The cheap estimate got the crossing right while mispredicting its input. With the same kick on isolated Si, the carbon rose 2.853 Å, close to the pair's 2.815 Å, but never passed Si in the observation window. Neither similar heights nor unanimous predictions certify an exchange.

The longer GFN1-xTB checks retained both unchanged zero-impulse controls. One irradiation produced verified bond damage and five remained unresolved. Two apparent bond losses disappeared on relaxation, two structures were invalid or unstable and one trajectory risked a periodic image encounter. These checks supplied no exchange calibration. The short approximation and the sparse corrections remain research diagnostics outside the event clock.

### Projected passage within 96 fs

All six PBE flights passed the discrete integrator and energy checks. One of five eligible flights crossed. The short-time rule got 4/5, the direct regression 5/5 and the angular formula using the actual PBE prefix 3/5. Always predicting no crossing would get 4/5. Lower position error has yet to establish better event prediction. The pair's high C32 flight ended only 0.0091 Å short of crossing and was still approaching at 0.0233 Å/fs. Retain the negative at the registered horizon. The sixth flight, C30 with two Si neighbors, reached the 5 Å height cap at 57 fs. This is a geometric observation only.

## Integrating a nonlinear angular hypothesis

An offline `RecoilMap` integrates a signed score tabulated on rings of fixed
$x = \sin^2(\theta_{CM}/2)$ and equally spaced azimuths. Use the same atom,
initial state, collision law and azimuth convention throughout. As a check,
the stationary example below has equal mass in the sectors dominated by
either transverse component. The sign test here has no chemical meaning.

```python
import numpy as np
from atomfab_gym.physics.probe import ElasticCollisions
from atomfab_gym.simulation.recoil_map import RecoilMap

law = ElasticCollisions(80., [0, 0, 1], np.array([12.011]), np.array([6]), np.zeros((1, 3)))
grid = np.linspace(.97, 1., 9)
angles = 2*np.pi*np.arange(24)/24

def score(x, phi):
    vx, vy, _ = law.impulse(0, x, phi)
    return vx**2 - vy**2

table = [[score(x, phi) for phi in angles] for x in grid]
mapping = RecoilMap(law, 0, grid, table)
print(mapping.positive_fraction, mapping.band_area_A2 * 1e8)

rng = np.random.default_rng(122)
draws = [law.sample_angles(rng, 0, grid[0]) for _ in range(1024)]
outcomes = [score(x, phi) > 0 for x, phi in draws]
x, phi = np.asarray(draws).T
print(mapping.audit(x, phi, outcomes))
```

In this example the total angular band covers 2.450175 barns. The interpolant
assigns half to positive scores. The 1,024 independent evaluations include
seven missed and five spurious positives. The resulting 95% interval for the
direct score's positive fraction is 0.4892–0.5147.

The radial coordinate is cumulative scattering mass in the band. In that
coordinate and azimuth each rectangle has uniform density. Split it along
the same diagonal used to evaluate the score. Clipping the two triangles at
zero integrates the **interpolant** exactly up to floating point error.
An entire zero triangle contributes no positive area. No assumptions about
a unique threshold, monotonicity or connectedness are needed.

For an independent reference event $Y$ and frozen sign test $G$,

$$P(Y) = P(G) + P(Y,\neg G) - P(\neg Y,G).$$

`audit` bounds the two disagreements and the direct outcome using simultaneous
one-sided binomial bounds with a sixth of the error budget each. Intersect
the direct and corrected intervals. An empty intersection sets
`inconsistent=True` and returns the direct bounds. Check sampling, units and
frame alignment before interpreting such a result. Keep unresolved labels as
`np.nan`. They can contribute to either possible resolution. This procedure
can improve precision for a good screen, especially away from 0 and 1.
It can also widen an interval when uncertainties in the errors dominate.

Choose the map and audit size **before** drawing the reference sample.
Use independent draws from the same conditional scattering law, including
negative regions. Deliberately selected directions, reuse of fitting data,
or stopping when a result looks precise invalidate the coverage argument.
The interval covers sampling uncertainty under the reference protocol.
It cannot cover a wrong Hamiltonian or unmeasured configurations.

### What can be compressed?

A diagnostic used the 30 fs angular margin from the shared force approximation
above in seven cold preparations. At 80 keV and $x \ge 0.97$, compute six
azimuths at each of 0.97, 0.98 and 0.99, plus the pole. Expand each ring to
second angular harmonic. Interpolate the radial coefficients after removing
the factors $[x(1-x)]^{k/2}$ for harmonic $k$, then restore those factors and
evaluate on a 65 by 128 grid. This defines a candidate screen with 19 calls.
Extension to the pole is a modeling assumption. Its accuracy must be checked.

The screen disagreed on 12 of 7,168 fresh evaluations of the **same reduced
model**. Each case used 1,024 independent draws from a separate child of
`SeedSequence(650723)`. All errors occurred on the two mixed-sign cases at
C32. Five other cases had zero or one minority example. For the isolated case
the 95% interval narrowed from 0.772–0.822 to 0.775–0.795. For the opposite
Si pair the change was 0.884–0.921 to 0.893–0.911. At a constant observed
outcome the upper bound on the minority increased from 0.00360 to 0.00466.
Building and querying the map took 0.071–0.074 s per case on one CPU versus
3.70–3.82 s for evaluating every prefix. This excludes force-model fitting
and the independent audit. These timings and errors concern the projected
motion score alone. They establish neither chemical accuracy nor a speedup
for verified events.

## Does the direction of an early recoil transfer?

Consider two prescribed kicks at the same scattering angle whose projections
point along and against the initial in-plane C to Si axis. Project the
carbon-minus-silicon separation onto this same axis. Divide the difference
between the two shots by the initial difference in projected velocities.
Call this response R(t), in fs. Its sign tells which shot leads. Even a sign
reversal does not establish that either carbon passed silicon.

In cold, normal-incidence 80 keV tests at x = 0.97 on C32, the isolated Si31
preparation reversed the ordering by 16 fs in PBE. With a second Si34 across
the ring, the ordering was preserved at 30 fs. The reduced force model had
predicted reversal at 17 fs on the first sheet and no reversal by 30 fs on
the second.

| R(30 fs), in fs | Isolated Si | Opposite Si pair |
|---|---:|---:|
| PBE | −6.97 | +4.71 |
| GFN1-xTB | −9.03 | +5.52 |
| Fitted short dynamics excluding that preparation group | −6.43 | +5.77 |

A separate experiment replaced dynamics by a two-coordinate perturbation
calculation. Sample the force derivatives along one straight axial ray at
isolated Si. Transfer the C–Si coupling as a function of distance and the
remaining stiffness as a function of height. Propagate only the change in
projected coordinates. In seven fresh pairs of GFN1 shots with one Si
neighbor the static calculation got 7/7 signs at 80 keV and 6/7 at 55 keV.
The respective mean absolute errors were 4.17 and 6.02 fs. A simple height
cut found after the 80 keV shots matched both sign counts. The fitted rule
got 7/7 at both energies, with errors of 1.64 and 1.68 fs. The static
calculation incorrectly predicted a reversal for C30 on the two-Si ring at
55 keV (+5.79 fs versus −11.93 fs). A rigid straight path omits slowing
and movement of the neighboring atoms. The results argue against replacing
the early dynamics with that table.

These are paired responses on seven related site preparations. Initial
coordinates were prepared with PBE. In the seven corresponding zero-kick
GFN1 controls the largest displacement reached 0.114 Å in 30 fs. All short
checks passed the discrete integrator and 0.1 eV energy-drift tests.
No final structures were classified from those checks.

### Loss of predictive accuracy on return

On the two C32 sheets, eight prescribed GFN1 azimuths per sheet gave four
verified exchanges (all isolated), two persistent bond-damage events (both
paired), and ten unresolved trials. A first harmonic fitted at four cardinal
directions per sheet predicted all eight withheld 30 fs margin signs versus
five for a constant. But the mean carbon position error of a first harmonic
fitted to coordinates grew from 0.029 to 0.754 Å on isolated Si and from
0.012 to 0.910 Å on the pair between 30 and 96 fs. It missed both persistent
swapped geometries among the withheld directions.

The short dynamics rule predicted 14 of 16 projected passages by 96 fs.
Of 12 archived random upper-band GFN1 trials per sheet, its compressed
margin was positive on all three verified exchanges, two of three damage
events and 15 of 18 unresolved trials. This retrospective check shows why
the margin cannot decide an exchange. Retain the original verification
windows, relaxation checks and competing outcomes for event estimates.

In four separately computed PBE shots at 0° and 180° on these two sheets,
the short model got the within-sheet margin ordering right on both. The
paired 0° margin from PBE was only +0.000025 rad and the carbon stopped
0.158 Å short in projection. Treat its sign as fragile. Only the isolated
180° trajectory passed the Si projection (66 fs). The short rule predicted
three of four passages correctly, tying direct regression and an always
negative rule. GFN1 also predicted a passage on the paired 0° shot, at
51.5 fs. Agreement on the early response coexists with disagreement on
later motion. These four 96 fs PBE trajectories carry no product labels.

## Can competing bond assignments describe the return?

**Experimental offline fit.** For each trivalent starting graph, also
consider the graphs obtained by exchanging the struck C with each of its
Si neighbors in turn. Keep the initial periodic image for each candidate
bond. All graphs use the same 210 coefficients. The goal is to learn from
multiple paths without storing a different event law for each environment.
[Multiscale reactive molecular dynamics](https://pmc.ncbi.nlm.nih.gov/articles/PMC3432097/)
motivated comparing bond assignments. Here a simple geometric cost determines
the weights. They have no interpretation as electronic populations.

For each graph sum $[1-\exp(-1.6(r-r_0))]^2$ once per edge, using distances
in Å and reference lengths 1.42, 1.78 and 2.35 for CC, CSi and SiSi.
Normalize the exponential of −1.5 times this cost across graphs.
`assignment_response` in `atomfab_gym.simulation.recoil_fit` combines
their energies and differentiates the weights as well as the energies.
`force_work_gram` accumulates squared force errors and squared cumulative
work errors for each atom and Cartesian component. Keep axes consistent
across fits. The work term depends on that choice.

Fit the 36 earlier PBE paths at 2 fs spacing through 160 fs or the first
5 Å rise, whichever comes first. Multiply residuals by 4 on the struck
atom, 2 on its three neighbors and 1 elsewhere. Use a work weight of
1 Å⁻², unit ridge penalty and a soft zero-force constraint of weight
1000 at relaxed starts. One triangular array of 22,366 doubles suffices
to update the fit for this basis and protocol. Retain raw paths for
validation. Adding one of ten later PBE paths to the full fit and testing
on the others lowered the mean 96 fs carbon error from 1.012 to 0.993 Å
over 81 correlated comparisons. Three projected passage predictions
became incorrect. There is no automatic model update in the environment.

### Checks on early and late motion

Compare the same fit on the starting graph alone. The first two sets
were already known, with related preparation groups excluded from fitting.
The last set used predictions stored before the GFN1 calculations.
The passage test requires one Si neighbor. Position errors use the paths
still within range at 96 fs. Entries give fixed graph → competing graphs.

| Reference | Projected passage decisions correct | Mean carbon position error |
|---|---:|---:|
| Ten earlier PBE shots | 4/9 → 8/9 | 1.136 → 1.028 Å |
| 22 earlier GFN1 shots | 17/21 → 15/21 | 1.170 → 1.432 Å |
| 16 new prescribed GFN1 shots | 11/12 → 10/12 | 1.035 → 1.097 Å |

For an isolated PBE exchange the predicted peak rise was 3.270 Å against
3.327 Å. The model missed the persistent exchanged contacts. It missed
all four such geometries on the development paths and all four verified
exchanges on the 22 earlier GFN1 shots. Starting at the **reference**
turn with all positions and velocities recovered the latter four geometries
but also predicted three extra ones. This diagnostic requires future data.

The 16 prescribed shots used 80 keV along +z, scattering variable 0.97,
four oblique azimuths and two sites each on the three-Si and opposite-buckling
two-Si sheets. The original 20 Å cell gave one ejection, one bond-damage
event and 14 unresolved outcomes. All four two-neighbor shots rose 5 Å.
Three raised periodic image warnings. Repeating the four in a 52 Å cell
gave four ejections and the unforced control remained unchanged. Keep both
protocols distinct. A height threshold alone cannot verify ejection.

### Rare thermal events

On the 144 cold and 96 thermal archived GFN1 shots the model flagged all
32 verified ejections but missed all five exchanges. Even a retrospective
two-neighbor and axial-speed cut at 0.14 Å/fs captured all 32 ejections.
That observation supplies no independent evidence for a transferable cut.

At each of 55 and 60 keV, sample 128 phases in each of four velocity
strata and four angular bands per phase for isolated C32. Count a geometric
swap only if the central bond, all four new outer contacts and none of the
four old outer contacts persist at every 1 fs sample from 145 to 160 fs.
The harmonic ensemble gave four flags at each energy. The integrated
areas were 0.0000150 ± 0.0000074 and 0.000116 ± 0.000102 barn respectively
(one sampling standard error, clustering the four angles per phase).
The axial-only ensemble had zero flags. These geometric areas cannot be
used as [experimental jump cross sections](history/differential_calibration.md#transfer-between-energies-and-reaction-channels).

Recompute the eight flagged cases and their eight other-energy partners
with GFN1. All seven distinct unforced controls retained their structures.
**Each group gave two verified exchanges and six unresolved outcomes.**
This selected comparison cannot estimate a rate. Reducing the model step
from 1 to 0.5 to 0.25 fs left all 16 swap flags unchanged. Supplying the
exact GFN1 unforced motion as a time-dependent force correction increased
mean carbon position error at 160 fs from 1.466 to 2.131 Å on the 15
comparable paths. Correct unforced motion alone is insufficient.
The fit remains unsuitable for assigning products or driving a beam clock.

## Let neighboring atoms compete for directions

A second offline fit removes the need to enumerate swap graphs. For each
atom, represent a possible bond by a unit vector
$v=(\sqrt{a},\sqrt{1-a}\,\hat r)$ with an isotropic component and three
directional components. At $a=1/3$, directions separated by 120° are
orthogonal in this representation. Form
$R=(I+\sum_j h_j v_j v_j^T)^{-1}$. The dimensionless quantity
$p_j=h_j v_j^T R v_j$ measures how much of one direction remains available
to that link. Its sum is $4-\mathrm{tr}(R)$. Competing parallel links
suppress each other. A radial control sets $a=1$.

The design draws on [bond order models](https://www.cond-mat.de/events/correl20/manuscripts/drautz.pdf).
Here the four coordinates are geometric features. They convey no electronic
occupations. The selected model uses $h=6\exp[-4(r-r_0)]$ with the same
reference lengths as above and a quintic taper over the last 0.5 Å before
$r_0+1.43$ Å. Combine the two ends and the trace of the product of their
spatial blocks with local stretch and angular terms. Differentiate the
entire energy, including the inverse matrices. The fit uses a fixed number
of coefficients independent of the number of input geometries.

### Distinguish development accuracy from transfer

Ten feature sets and three ridge penalties were compared on 36 earlier PBE
paths. One fit recovered all four persistent geometric permutations. When all
isolated, thermal and pilot paths were withheld together, the fit recovered
two, missed the verified exchange and predicted one extra permutation.
On ten later PBE paths its 96 fs mean carbon position error was 1.209 Å
on the nine eligible cases. The competing graphs gave 1.028 Å there.

In a separate retrospective test, apply the original hold, relaxation,
energy and unforced checks to each approximate trajectory. Use the
matched elastic draws of 272 GFN1 shots. Keep 119 unresolved electronic
outcomes separate. Count every refusal or failure as a missing prediction,
including all exits beyond the 5 Å training domain.

| PBE fit | Exchange / 9 | Bond damage / 26 | No change / 79 | Wrong resolved decisions | Abstentions on 153 resolved references |
|---|---:|---:|---:|---:|---:|
| Directional | 3 | 7 | 74 | 7 | 62 |
| Radial control | 1 | 1 | 70 | 7 | 74 |
| Competing graphs | 0 | 1 | 66 | 4 | 82 |

None recovered any of 36 ejections or three buckling inversions.
Six of nine directional exchange predictions fell on unresolved references.
A separate continuation past 5 Å only while fully disconnected recovered
18 ejections but misclassified one exchange and one bond-damage event as
ejections. Retain the cutoff. The sample mixes angular strata, thermal
phases and preparations, with related shots. Counts give no absolute rates.

The thermal phases were drawn around a GFN1 minimum using its normal modes.
Adding force constraints from the vibrational modes of other GFN1 minima
reduced relative stiffness errors on four held minima from 11–21% to 9–12%.
Two held structures still had negative curvature modes, and six of 38 cold
trajectories failed the propagation checks. Keep the force methods separate.

### Which force calculation would change a prediction?

Use `displacement_parameter_gradient` from `atomfab_gym.simulation.recoil_fit`
to obtain derivatives with respect to coefficients without perturbing them
one by one. Supply an array of force features for each step, excluding
the terminal frame, and the same transposed force derivative used by
`displacement_gradient`. For a displacement Jacobian $J$ and positive
definite regularized normal matrix $H$, compare
$\mathrm{tr}(J H^{-1} J^T)$ before and after adding the proposed
measurement's contribution to $H$. This measures local sensitivity within
the fitted model. It supplies no confidence level for a physical outcome.

On five eligible 96 fs PBE challenges, selecting one of six archived force
measurements this way changed the mean carbon position error from 1.367 to
1.362 Å at unit weight and to 1.294 Å at weight 20. At the latter weight,
averaging over a uniformly selected measurement gave 1.325 Å. Only three
of five selections beat their respective random average. This small,
retrospective check leaves the problem of reliable acquisition open.

### Predictions frozen before four new PBE continuations

The 0° and 180° recoil paths above for isolated and paired Si originally
stopped at 96 fs. Freeze both models' predictions from time zero before
extending all four electronic trajectories to 160 fs. Restart PBE at the
saved positions and velocities and audit the Verlet equations on both
segments. No four-contact permutation persisted in any reference window
from 145 to 160 fs. The directional model predicted two, including the
opposite-direction isolated shot. These tests have no final product labels.

The maximum force-vector difference on restarting paired 180° was
0.0238 eV/Å, above the 0.02 eV/Å tolerance used for restarts in the event
verifier. On the other three shots the mean carbon position error at 160 fs
was 2.483 Å for directional competition, 2.382 Å for competing graphs and
2.763 Å for GFN1. Including the flagged case changes the means to 2.046,
2.413 and 2.626 Å. The ranking depends on the failed check.

At the four 96 fs geometries, changing the nominal real-space grid from
0.20 to 0.16 Å changed the largest atomic force vector by 0.046–0.055 eV/Å.
Switching from Γ to a 3 × 3 × 1 mesh under tighter electronic convergence
changed it by 0.407–0.906 eV/Å. The 2 × 2 × 1 to 3 × 3 × 1 differences
were still 0.038–0.210 eV/Å. No mesh convergence or experimental validity
is established. Both fits used the original Γ data. Neither is suitable
for assigning rates or generating new structural labels.

### Electronic sampling and the direction of a force error

At fixed nuclear coordinates the cost of a force measurement depends on
the electronic quadrature. Test one shifted sample at (¼, ¼, 0) in fractional
reciprocal coordinates. For a time-reversal symmetric integrand it cancels
the first cosine terms along each reciprocal axis. Mixed terms can survive.
This is motivated by [special-point integration](https://doi.org/10.1103/PhysRevB.7.5212).
Averaging two independently converged calculations at (¼, ±¼, 0) can differ
from a joint 2 × 2 calculation with a common density and occupations.

Four new comparisons used two interacting structures, each with a C30
snapshot at 30 fs and a C32 snapshot at 96 fs. Use identical PBE settings
at each geometry and compare with a 3 × 3 × 1 mesh. Compute the RMS of
atomic force-vector errors within each snapshot, then average over snapshots.
Times are mean wall seconds per cold single point on 16 MPI ranks.

| Electronic sampling | All atoms (eV/Å) | Struck carbon (eV/Å) | Seconds |
|---|---:|---:|---:|
| Γ | 0.3261 | 0.1795 | 20.9 |
| Shifted sample | 0.0956 | 0.0340 | 26.1 |
| Joint 2 × 2 | 0.0340 | 0.0198 | 43.0 |
| 3 × 3 comparison | — | — | 106.6 |

A half-filled orbital graph with [strain-dependent carbon hopping](https://arxiv.org/pdf/1803.09031#page=4)
was tested as a cheap estimate of the change from Γ to 3 × 3. The Si
coupling and cutoff were exploratory. The correction reduced mean RMS to
0.2375 eV/Å but increased the error on the struck carbon to 0.4205 eV/Å.
Two fits using narrow electronic occupations collapsed on ten initial
conditions even with no impulse at 0.5 fs steps. A smoother variant
recovered one of nine exchanges on the same 272 GFN1 comparisons, with
one extra exchange on a resolved unchanged case and seven on unresolved
cases. Keep these models out of outcome generation. The shifted sample is
useful for checking sensitivity. Mesh convergence remains open.

### Measure a directional derivative with two forces

For a known reference path, estimate the change in motion when the
electronic calculation changes. Measure the force difference at the initial
geometry. Use its acceleration direction for a centered force probe.
The following example assumes positive masses in u, positions in Å, forces
in eV/Å and a nonzero force difference. The local product approximates
the derivative of the force, with the opposite sign to the energy Hessian.

```python
import numpy as np
from atomfab_gym.simulation.recoil_fit import force_secant_correction

def corrected_product(x0, masses, difference, alternative_force, local_product):
    direction = difference / masses[:, None]
    s = 0.01 * direction / np.linalg.norm(direction, axis=1).max()
    measured = (alternative_force(x0 + s) - alternative_force(x0 - s)) / 2
    extra = force_secant_correction(s, measured - local_product(0, s), masses)
    return lambda j, d: local_product(j, d) + extra(d)
```

Use the resulting product with `force_response`. With mass matrix M and
force-change residual y, the correction K satisfies K s = y and is symmetric.
It makes the smallest Frobenius-norm change in mass-weighted coordinates
by the [Powell symmetric Broyden construction](https://backoffice.biblio.ugent.be/download/8644687/8644688#page=5).
The implementation stores two Cartesian arrays. Holding the correction
or the initial force difference fixed along the path is an approximation.
Neither stability nor a physical uncertainty interval follows from this fit.

### Can one nearby impulse predict another?

Two retrospective pairs on the same prepared sheets differed in initial
velocity by 0.00537 and 0.00514 Å/fs. Propagate the difference in positions
using local forces evaluated at both positions at each step. At 8, 24, 40,
56, 72 and 88 fs, query PBE at the known trajectory and at the **predicted**
shifted geometry. Form a secant from their separation and the error in
their force difference. Interpolate the six corrections linearly in time,
holding the first and last outside the probe interval. Integrate again
from the initial impulse. Compare to adding the same force residuals
directly. Neither calculation sees future target coordinates.

| Carbon position error at 96 fs (Å) | Isolated | Paired |
|---|---:|---:|
| Directional fit alone | 0.6562 | 0.2046 |
| Copy nearby trajectory | 0.1643 | 0.0543 |
| Propagate differences | 0.1029 | 0.1536 |
| Add force residuals | 0.0492 | 0.1669 |
| Update directional derivatives | 0.0579 | 0.0260 |

The secant update reduced all-atom RMS errors from 0.0175 and 0.0267
to 0.0107 and 0.0136 Å, respectively. It increased the error on the
neighboring silicon in both cases. The 12 single points per trajectory
took 220 and 209 summed wall seconds on 16 ranks each. These costs exclude
the known trajectory and the fit. The time-dependent correction can do
work and is unsuitable for verifying products. These particular tests
stop before the flagged restart. The uncorrected relative approximation
also lost accuracy with increasing velocity separation or time.

### A check against new electronic dynamics

Switch from Γ to 2 × 2 PBE at the same 96 fs coordinates and velocities,
then integrate a further 16 fs. Check both Verlet segments, with energy
excursions below 0.015 eV on these intervals. Predict the shift from the
known Γ trajectory, using a constant initial force difference and a local
force derivative along the path. For the corrected column, add the same
centered secant at every step. Each probe moves the most displaced atom
by 0.01 Å in each direction. Compare RMS position errors in Å at 112 fs.

| Preparation and azimuth | Reuse Γ | Local derivative | One probe pair |
|---|---:|---:|---:|
| Isolated 0°, exploratory | 0.00564 | 0.00930 | 0.00176 |
| Paired 0°, exploratory | 0.01065 | 0.00844 | 0.00796 |
| Isolated 180°, predicted | 0.00463 | 0.01288 | 0.00279 |
| Paired 180°, flagged | 0.01532 | 0.00673 | 0.00640 |

The paired 180° Γ restart had already failed the incoming force check.
Keep that result diagnostic. For isolated 180° the struck carbon's position
error went from 0.00249 Å on the unmodified Γ path to 0.00274 Å with the
probe pair. A single projected oscillator gave 0.00188 Å on that atom.
Changing the centered probe to a one-sided one changed predicted positions
by up to 0.00045 Å RMS across the four trials.

A second probe targeted the struck carbon's normal displacement. Assume a
small constant symmetric error in the mass-weighted force derivative that
vanishes on the first measured direction. Use the Verlet adjoint to form
the symmetric gradient of the final observable with respect to this error.
Project out the measured direction. The sum of absolute eigenvalues bounds
first-order sensitivity per unit spectral norm, since each diagonal entry
of a unit-norm perturbation in this basis has magnitude at most one.
Measure the eigenvector with largest absolute eigenvalue next.

The sensitivity dropped from 0.317 to 0.143 Å fs² for isolated 180° and
from 0.885 to 0.283 Å fs² for paired 180°. The actual normal errors rose
from 0.00089 to 0.00137 Å and from 0.00499 to 0.00809 Å, respectively.
There is no established physical bound on the derivative error. The model
also omits changes in the applied forcing and curvature over time. Reject
this sensitivity alone as a confidence estimate. No event classification
or change to a production transition model follows from these comparisons.

## What changes when the carbon leaves its neighbors?

### Learn the change in energy due to one carbon

Tag the struck atom $i$ for one shot. Add $U(Q)-U(Q_{-i})$ to the
directional fit, where the second evaluation removes just that atom from
the same coordinates. Differentiate both terms. Interactions independent
of $i$ cancel, and neighbors can still respond to changes in each other's
geometry. This gives a conservative energy during that shot. The identity of
the tag matters, so switching tags mid-trajectory has no physical justification.

The wide variant tapers the added directional terms from $r_0+1.4$ to
$r_0+2.4$ Å. The soft variant also reduces the inverse decay length from
4 to 2.6 Å⁻¹. A simpler alternative sums $\exp[-2.4(r-r_0)]$ over neighbors
and their in-plane images, with a smooth taper at 6–7 Å **absolute distance**.
Call this sum $S$. Use eleven energy terms $-S/(S+c)$ with
$c=\exp(-2.4g)$ for $g=-0.4,0,\ldots,3.6$ Å. Compare one sum with
separate C and Si sums. Fit to forces and accumulated work, preserving the
earlier group exclusions and the 5 Å rise limit.

| Fit | Mean C error at 96 fs (Å) | Exchanges / 9 | Bond damage / 26 | Correct / 153 | Wrong | No decision |
|---|---:|---:|---:|---:|---:|---:|
| Directional | 1.209 | 3 | 7 | 84 | 7 | 62 |
| Wide insertion | 0.944 | 2 | 0 | 75 | 7 | 71 |
| Soft insertion | 0.868 | 1 | 4 | 81 | 6 | 66 |
| One density | 1.156 | 1 | 7 | 83 | 7 | 63 |
| Separate densities | 1.262 | 5 | 4 | 84 | 7 | 62 |

The first column compares the same nine later PBE paths. The rest reuse
the 272 GFN1 draws above, including the original control and endpoint
requirements. The separate densities changed four wrong or missing decisions
to correct and lost four correct decisions. They also predicted eight exchanges
on the 119 unresolved references. Adding distant frames from wider cells in
the training folds lost all five exchange hits. These fits remain exploratory.

Twenty additional Γ-point single points removed the struck C, including
its basis functions and valence electrons, at fixed nuclear coordinates.
On eight later geometries the original three neighbors accounted for a
mean 46.7% of the squared force change on the rest of the sheet. The
mean per-geometry RMS vector error for that change fell from 0.563 to
0.503 eV/Å with soft insertion. Extending the same features to all atoms
gave 0.491 eV/Å. These results leave the proposed locality assumption open.
Removing C tests the electronic response. It does not prepare a relaxed vacancy.

### How much work remains after separation?

Measure the minimum gap $r-r_0$ to the struck C. After the gap first reached
1.43 Å, the original directional model gave zero force on that atom. In six
PBE ejections the remaining loss of normal kinetic energy through 320 fs
was 0.90–1.82 eV. The mean absolute error dropped from 1.254 to 0.195 eV
when integrating the one-density force **along the recorded trajectory**.

With just the first snapshot at that gap, freeze the surroundings and take
the impulse on C parallel to its density force. Solve for the smallest
impulse that supplies the remaining separation work from kinetic energy.
Compare to propagating the full fit from that snapshot until all terms on C
vanish. The errors were 0.268 and 0.183 eV respectively. Allowing an equal
and opposite impulse on the sheet, distributed according to the instantaneous
gradient, failed the energy test on one of six PBE and all four GFN1
departures. A rejected impulse cannot establish a return. Selection on
known ejections excludes estimates of sensitivity to non-ejections.

### Prospective tests

Two 48-site configurations were initialized before looking at their
relaxations. Both had one direct Si neighbor of C32. Adjacent Si30 and
Si31 on opposite sides of the sheet failed the structural screen. The
relaxed Si–Si distance was 2.488 Å at Γ and 2.511 Å after relaxing at
2 × 2, above the 2.442 Å cutoff. Both Si atoms remained assigned to
their sites. This geometric decision does not establish whether an
electronic bond exists. No impulse was launched.

Si29 and Si31 on the same side passed. Freeze 33 forecasts, then apply
the same 80 keV draw to C32 using Γ-point PBE, 1 fs steps and a 96 fs
horizon. The maximum energy departure was 0.0343 eV. The primary wide
insertion forecast gave a 3.219 Å peak against 3.232 Å observed. At 96 fs
it reduced the Si position error from 0.944 to 0.821 Å and raised the C
error from 0.487 to 0.538 Å. The maximum force on the initial geometry
rose from 0.020 to 0.489 eV/Å at 2 × 2. These are predictions of a
specific electronic calculation. The trajectory is too short to verify
a structural product.

An apparently reliable early screen failed on targeted challenges.
Measure carbon speed along +z on the first 1 fs frame at a gap of at
least 0.75 Å. Ask whether the first outward flight reaches 5 Å before a
turn. The 24 eligible earlier PBE paths separated at 0.087502 Å/fs,
midway between the fastest turn and slowest rise. This also separated
the nine eligible later PBE and 27 eligible archived GFN1 paths.

Use the one-density model to search the 80 keV elastic impulse surface
at eight azimuths for the same C30. At each azimuth choose the transfer
giving a speed closest to the boundary. Freeze the choices, then run
GFN1-xTB at 0.5 fs. By 120 fs five had turned and one reached 5 Å. Two
remained undecided. The speed test missed three of five turns. One return
was faster than the confirmed rise. Even starting from the exact observed
early state, the fitted dynamics predicted eight rises. The selected
shots deliberately probe a gap in coverage and cannot estimate rates.

Two attempted restarts differed in force by up to 0.000068 eV/Å and
were rejected. Uninterrupted reruns from launch reproduced all 241
saved frames exactly. One reached 5 Å at 173 fs. The other turned at
278 fs after rising 4.432 Å. On the eight extended flights the speed
threshold gave five correct predictions and the one-density propagation
gave two. A turn and a rise both require further structural verification.

### Is the electronic reference stable under spin polarization?

At 13 stored Γ geometries recompute PBE with paired electrons and with
[initial magnetic moments](https://gpaw.readthedocs.io/tutorialsexercises/magnetic/iron/iron.html)
followed by unconstrained self-consistency. Keep nuclei, cell, basis, grid,
occupations and tighter SCF conditions identical. Start the polarized
calculation with 2 μB on C, then independently try an opposite total
moment on its three original neighbors to compensate that initial moment.
The differences below use the first start. These are fixed-geometry
sensitivity checks. A related [ion-impact study](https://doi.org/10.1021/acs.jpclett.1c03995)
involves a different projectile and cannot validate these electron recoils.

At 34 fs on an isolated exchange path, allowing spin shifted the normal
force on C by +0.851 eV/Å at Γ and +0.878 eV/Å at 2 × 2. At 29 fs on a
paired-Si departure path the shifts were +0.651 and +0.559 eV/Å. Both
reduced the magnitude of the restoring force. The direction and size
of the change cannot be treated as a constant acceleration correction.

Fit the paired-to-polarized difference on seven Γ geometries outside the paired-Si path,
using nonnegative coefficients of $-c/(S+c)$ for the same single density
above. Two of eleven coefficients were nonzero. On six frames of the
paired-Si path the mean absolute free energy error decreased from 0.686
to 0.082 eV. The corresponding normal force error on C decreased from
0.370 to 0.110 eV/Å. These six points come from one trajectory.

The mean norm of the error across **all** Cartesian forces barely changed,
from 0.797 to 0.750 eV/Å. For any differentiable scalar function of $S$
the correction must be parallel to its gradient. Even fitting this
multiplier separately to the exact force change at every test geometry
leaves 0.725 eV/Å. Allowing arbitrary central forces between C and each
partner along its nearest image still leaves 0.589 eV/Å. This is a
limitation of those coordinates, independent of training-set size.

The two polarized starts at 16 fs converged to different solutions at Γ.
Their electronic free energies differed by 0.0242 eV and the maximum
atomic force difference was 0.306 eV/Å. Repeating this check at 2 × 2
reduced the latter to 0.000036 eV/Å. A difference between self-consistent
solutions at one numerical resolution cannot establish physical memory.
These comparisons leave spin dynamics and mesh convergence open. None
supports changing a beam rate or inferring [experimental cross sections](history/differential_calibration.md).

Removing each of four training preparations in turn gave mean absolute
axial force errors between 0.104 and 0.121 eV/Å on the six frames. All six
reference axial force changes lay outside the ranges spanned by the four refits
of the spin correction. Agreement among fits would give false confidence.

## Can a single projected state diagnose passage?

One electronic calculation at a hypothetical geometry can help identify
where a flight loses energy. Choose a reaction coordinate $q(X)$ and a
smooth projection $P(X)$ to the proposed crossing section. Write $M$ for
the mass matrix, $v$ for velocity, $n$ for the gradient of $q$, and $p$
for $n^T v / (n^T M^{-1} n)$. The kinetic energy in the normal direction
is $p n^T v/2$. Subtract the electronic cost $U(P(X))-U(X)$ to get a margin.
Its exact instantaneous rate on a conservative path is

$$
F(P(X))^T DP(X)v + (p \dot n - F(X))^T (v - p M^{-1}n).
$$

The last term includes rotation of the normal. The projected geometry
moves at $DP(X)v$. For example, a plane at fixed carbon height removes
only the carbon's normal velocity.

```python
import numpy as np
from atomfab_gym.simulation.axial_response import section_margin

def axial_margin(i, masses_u, velocity, force, energy, plane_force, plane_energy):
    # Arrays use Å, fs and eV. Supply both electronic solves at the same
    # sheet geometry. Only the struck carbon's z differs between them.
    n = np.zeros_like(velocity)
    n[i, 2] = 1.
    projected = velocity.copy()
    projected[i, 2] = 0.
    return section_margin(masses_u, velocity, force, n, np.zeros_like(n),
                          energy_cost=plane_energy - energy,
                          projected_force=plane_force, projected_velocity=projected)
```

At the first 0.75 Å gap frame, take the plane 5 Å above the initial
carbon height. The margin changes by minus the work of the difference
between actual and projected forces on all other coordinates. Along 35
recorded GFN1 paths, integrating this power up to a turn or first arrival
agreed with the measured margin change to about 0.007 eV mean absolute
error. On the eight targeted flights, the mean absolute sheet contribution
was 1.23 eV and the transverse carbon contribution was 0.44 eV.

The sign of the initial margin gave 9/10 correct on selected PBE flights
and 26/27 on archived GFN1 flights. It predicted eight rises on the eight
targeted flights, including **all six returns**. An exponential pulse with
decay time equal to threshold momentum divided by the initial restoring
force magnitude gave 7/8 with freely accelerating surroundings. Halving
that time gave 3/8. Adding positive stiffness from the fitted force
derivative gave 6/8 at the original time, missing both rises. These are
retrospective diagnostics. No decay law has been established.

### Rotation and capture

At 30 fs, use the initial projected C-to-Si bond and the surface normal as
axes. Rotate the relative C-minus-Si vector in this plane until C is
vertically aligned in projection, holding the pair center of mass,
projected radius and component perpendicular to this plane fixed. For this comparison
require a single Si neighbor, C still on the approach side and elevated
by 1.42–5 Å. Reject any sampled projection with a separation below 0.9 Å.
Estimate the maximum energy along the arc from a cubic matching both
energies and both torques. Compare angular kinetic energy with that
barrier and require positive angular speed. The observation ends at
the first return below 1.42 Å, rise to 5 Å or 96 fs.

| Comparison with observed passage | Earlier GFN1 | Selected Γ PBE | New GFN1 |
|---|---:|---:|---:|
| Always predict passage | 38/49 | 5/13 | 3/5 |
| Earlier constant torque rule | 43/49 | 10/13 | 4/5 |
| Frozen cubic arc | 43/49 | 12/13 | 4/5 |
| Both agree, correct / answered | 37/37 | 10/11 | 3/3 |
| Disagreements withheld | 12 | 2 | 2 |

The agreement rule was chosen after seeing the earlier cases. It still
gave one false positive on PBE. Allowing the radius to change and
retaining the force difference on the other coordinates in a linear
expansion gave four false positives and four abstentions on 13 PBE
cases. Halving the integration step cap preserved the decisions. At the
same 30 fs geometry on the opposite-buckling sheet, the cubic margin
changed from −0.446 eV with paired Γ PBE to +0.367 eV with GFN1.
On the bent PBE trajectory, allowing spin changed the constant torque
margin from −0.189 to +0.063 rad.

The new GFN1 tests used the bent PBE preparation with Si at sites 29 and
31. The zero-impulse control remained intact. One C32 shot repeated the
previous PBE impulse. Four used 0.97 of the elastic transfer range at
80 keV with azimuths a quarter turn apart, starting toward Si31.
The three previous launch-only fits all got the five passage decisions
right at 0.5 and 0.25 fs. One shot led to verified bond damage in GFN1 at
0.5 fs. The short fit predicted exchange there and the others abstained.
The other four outcomes remained unresolved. Even letting each element
pair have its own arbitrary distance cutoff, none of the five held a
complete swapped graph from 145 through 160 fs. A required bond was at
least as long as a forbidden one of the same type somewhere in that window.

For two more impulses on C at site 30, which has two Si neighbors, the
20 Å cell gave two periodic image warnings. Repeating from launch in a
60 Å cell with the sheet recentered gave two GFN1 ejections and an
unchanged control. Keep both records separate. Nuclear coordinates
already differed by up to 0.043 Å through 160 fs. These prescribed shots
provide no sampling weights for cross sections.

The finer GFN1 run on the damage case also lost the bond between Si
atom 1 and carbon 44. Reducing the step from 0.5 to 0.25 fs reduced the
maximum energy departure from 0.00725 to 0.00181 eV. The corresponding
relaxed distances were 2.15246 and 2.15224 Å (cutoff 2.057 Å). Both
unforced controls held. One **different** shot relaxed into an intact
exchanged graph under GFN1 that survived a further Γ PBE relaxation.
The required held trajectory did not verify the exchange. The shot
remains unresolved.

## Can cheaper inner steps reduce the number of electronic solves?

Use [multiple time steps in ab initio dynamics](https://pubmed.ncbi.nlm.nih.gov/24588157/)
as a numerical control. The offline helper below integrates a cheap
conservative force on the inner grid. Half a kick from the difference
between reference and cheap forces brackets each block. The result is
time reversible for a prescribed schedule followed in reverse. It
reduces to reference velocity Verlet with unit blocks.

```python
import numpy as np
from atomfab_gym.simulation.recoil_fit import split_recoil

def compare_grids(x, v, masses, fast_force, reference):
    # reference(x) returns (potential energy in eV, forces in eV/Å).
    # Both calculators must implement identical boundaries and atom order.
    for stride in (1, 2, 4, 8):
        blocks = [stride] * (320 // stride)
        positions, velocities, energies = split_recoil(
            x, v, masses, .5, blocks, fast_force, reference)
        outer = np.cumsum([0, *blocks])
        yield positions[outer], velocities, np.max(abs(energies - energies[0]))
```

The inner force was the earlier short density fit to PBE with the related
preparation group excluded. GFN1 supplied the electronic corrections.
Compare 160 fs paths to ordinary 0.5 fs GFN1 dynamics. The ten cases
were two cold and two thermal exchanges chosen from the archive, the
five bent C32 shots and their unforced control. Use 0.1 eV as a screen
on maximum sampled energy departure. The geometric diagnostic checks
the complete swapped graph on every 0.5 fs frame from 145 to 160 fs.
All columns include failures in the denominator.

| Outer interval | Electronic calls per path | Within energy bound | Same swapped-graph decision | Largest position error |
|---|---:|---:|---:|---:|
| 1 fs | 161 | 10/10 | 10/10 | 0.025 Å |
| 2 fs | 81 | 9/10 | 10/10 | 0.126 Å |
| 4 fs | 41 | 2/10 | 9/10 | 1.243 Å |

The dense calculation uses 321 calls. On four earlier exchanges the largest
energy errors with 2 fs blocks occurred at 110–122 fs. Refining only the
initial kick would miss this interval. Extrapolating the residual force,
then correcting its integrated impulse and deferring the position correction
until the next block gave 8/10 within the energy bound at 2 fs. At 4 fs
it gave 2/10.

A separate adaptive experiment used the latest inner force $A$, residual
$R$, a backward difference for its rate, and the inverse mass matrix.
In consistent units the leading splitting error estimate is proportional to

$$
(H^2-h^2)\left|v^T\dot R + (A+R/2)^T M^{-1}R\right|/12 .
$$

Start at 1 fs and choose the largest $H$ of 0.5, 1, 2 and 4 fs with an
estimate below 0.025 eV, allowing at most a doubling. Only one of ten
runs passed the sampled energy screen. Summing absolute component
contributions before cancellation instead gave 10/10, with 1,101
electronic calls across ten runs. It retained the passage and graph
decisions but the worst position error was 0.166 Å. The estimate is
heuristic. Neither version is a guaranteed error controller.

These screens are useful for comparing numerical approximations. They
cannot observe energy excursions between electronic solves. Even perfect
contact agreement at 160 fs would leave the second verification window
and relaxation untested. Keep the sparse results out of event libraries.

### Compare at equal electronic cost

On twelve additional GFN1 paths use a 1 fs outer interval followed by
106 intervals of 1.5 fs. The initial interval fits the 160 fs horizon.
Compare ordinary velocity Verlet on that grid with splitting each
interval into 0.5 fs inner steps. Both methods used 108 electronic
evaluations per path. Four earlier exchange paths, four interacting
examples and four other isolated or ring shots were selected before
the numerical comparison. Their original trajectories were already known.

| Metric against dense GFN1, evaluated at the same outer times | Direct Verlet | Split |
|---|---:|---:|
| Paths within the sampled energy tolerance | 4/12 | 12/12 |
| Median maximum energy departure | 0.1321 eV | 0.0271 eV |
| Median RMS atomic position error | 0.01379 Å | 0.00134 Å |
| Largest single position error | 0.442 Å | 0.083 Å |
| Median observed single-process runtime | 76.6 s | 75.9 s |

RMS is the square root of the mean squared Euclidean distance over all
atoms and sampled times in each path. Splitting reduced it on 12/12.
The timings are comparable and subject to node load. The split runs
also preserved the projected passage and held graph decisions on all
twelve paths. Splitting also reduced RMS position error in all 30
equal-cost comparisons on the original ten paths at 1, 2 and 4 fs.
At 4 fs even the improved positions deviated by up to 1.237 Å on the
shared electronic grid. These examples share preparations. Agreement on this panel
does not establish a transferable reaction model. The electronic
evaluations still dominate the cost.

### Cross-provider uncertainty in the final structure

Relax the unforced control and all four available C32 GFN1 minima with
paired Γ PBE. Four of five retained the GFN1 bond graph. In the damage
case the Si–C distance remained above the 2.057 Å cutoff at 2.088 Å.
The Si–Si distance reached 2.453 Å, just above its 2.442 Å cutoff,
changing that graph edge. For the five Γ minima the maximum force was
below 0.02 eV/Å. Recomputing at fixed nuclei with a 2 × 2 mesh gave
0.488–0.665 eV/Å. The stability of those geometrical classifications
under mesh-converged dynamics remains open.

## Can a few static force calculations replace recoil trajectories?

**Check the atoms that move.** Even when two calculations both reported damage,
they usually broke different contacts. The following are offline comparisons.
The reference for each score is a specific electronic approximation. None of
these fits runs inside a Gym step.

### A contact's influence on its own environment

The [directional model](#let-neighboring-atoms-compete-for-directions)
builds a small matrix at each atom. Write its inverse as
$R=(I+\sum_j h_j v_j v_j^T)^{-1}$. A strong contact suppresses the
response along its own direction. To ask how available that direction would
be without the contact, remove its rank-one contribution. For $u=v^T Rv$
the resulting response is $u/(1-hu)$. This follows by multiplying the
updated inverse by $v$. No electronic occupations are inferred from it.

Combine that response at both ends of the pair with $hu$, the two traces,
the overlap of the spatial blocks and smooth counts of other Si neighbors.
Use linear and quadratic terms in sums and differences with five radial
windows and differentiate through the inverses. Omit odd terms under
interchange of identical species. The ablation omits the two responses
with the contact removed. Check the gradients, translation, reflection,
axis exchange with the cell, and atom permutations. The largest absolute
directional derivative error over 72 numerical checks was $5.31\,10^{-8}$.

Fit separately to 54 GFN1 and 29 paired Γ PBE trajectories. Omit all paths
of the test family, grouping thermal and cold isolated Si together and
grouping opposite buckling with the same site pattern. Exclude pilot paths
from all fits. No four-Si examples enter any fit. The 2 fs fitting grid
ends at 160 fs or the 5 Å rise limit, whichever comes first. During
prediction use 0.5 fs inner steps. The first-turn test can include the
last half step at the cutoff. Score position errors at exact integer times.

| Mean struck C position error in Å on common paths | Directional | Separate densities | Pair terms, ablated | Full pair terms |
|---|---:|---:|---:|---:|
| GFN1 at 30 fs, 51 of 54 | 0.129 | 0.125 | 0.096 | 0.090 |
| GFN1 at 96 fs, 46 of 54 | 0.687 | 0.689 | 0.716 | 0.737 |
| GFN1 at 160 fs, 46 of 54 | 1.008 | 0.995 | 1.184 | 1.354 |
| PBE at 30 fs, 29 of 29 | 0.192 | 0.205 | 0.165 | 0.157 |
| PBE at 96 fs, 19 of 29 | 0.801 | 0.814 | 0.970 | 0.975 |
| Later PBE at 96 fs, 9 of 11 | 0.969 | 1.102 | 1.180 | 1.172 |

A path can leave support, violate the energy check or end before the stated
time. The common subset changes between rows. The early error reduction did
not persist on return.

### Fit to the accumulated effect of a force error

An impulse $p_j$ at time $t_j$ in an initially resting unit-mass oscillator
contributes a phase-rotated vector to its final velocity and frequency-scaled
position. Twice its final energy is $|\sum_j p_j e^{i\omega t_j}|^2$.
Average over an assumed frequency band. For lag $s$, the Gram matrix
entry is $\cos(\bar\omega s)\sin(\Delta\omega s/2)/(\Delta\omega s/2)$
with the continuous limit at zero. This gives an offline, rotation-invariant
test of coherent errors. A zero-frequency band measures net impulse alone.

```python
import numpy as np
from atomfab_gym.simulation.recoil_fit import impulse_modes

def response_loss(t_fs, impulse_errors, masses_u):
    # One impulse error per time and Cartesian coordinate. Use consistent units.
    modes = impulse_modes(t_fs, 0., .12)  # angular frequency in radians/fs
    p = impulse_errors / np.sqrt(np.asarray(masses_u)[None, :, None])
    return np.sum((modes @ p.reshape(len(t_fs), -1))**2)
```

As a fit objective, weight the sampled force errors by the earlier atom
weights (4 for the struck carbon, 2 for its neighbors and 1 otherwise)
and the oscillator part by the additional factor $\sqrt{12/m}$
before squaring. Use equal kick weights and equal coefficients for the
instantaneous and oscillator losses. These frequency ranges are hypotheses.
On GFN1, the full pair model with the 0–0.12 rad/fs band gave 0.928 Å at
96 fs on 43 paths, with six integration or support failures. The zero-frequency
limit gave 1.323 Å on 47. The original force and work fit gave 0.716 Å on 49.
Adding the band loss to the original gave 0.765 Å on 45. Retain the work fit
for the comparison below.

### Five probes before choosing a recoil direction

Use one electronic force on the initial geometry and four more with only
the selected carbon raised by 0.75, 1.50, 2.25 and 3.00 Å. Update the
regularized normal equations with those forces at weight ten, using the
same relative atom weights as training. The probes are shared by different
kicks at the same site and preparation. A separate test adds four geometries
interpolating a hypothetical exchange with a single Si neighbor. No endpoint
or constraint is imposed during propagation. All 444 static GFN1 solves
including variants over 52 distinct input geometries converged.

For the full pair fit, five probes changed the carbon error at 30 fs from
0.089 to 0.082 Å on all 54 earlier GFN1 paths, and at 96 fs from 0.716
to 0.673 Å on 49. The additional geometries gave 0.664 Å on 49. All three
variants recovered only one of nine sustained swapped graphs on the
145–160 fs diagnostic. Those graph checks cannot assign final products.

Replay the 272 earlier GFN1 draws with matched preparation, impulse,
unforced control, verification windows and relaxation checks. Score only
the 153 resolved references. Count any failed control, unsupported path
or unresolved prediction as a refusal. Keep all 119 unresolved references
in a separate ledger. These are repeated, stratified calculations on a
development set. The counts carry no experimental weighting.

| Model fit to GFN1 | Correct label | Wrong | Refused | Exchange / 9 | Bond damage / 26 |
|---|---:|---:|---:|---:|---:|
| Directional | 72 | 6 | 75 | 3 | 7 |
| Separate densities | 65 | 6 | 82 | 2 | 1 |
| Pair terms, ablated | 77 | 3 | 73 | 3 | 7 |
| Full pair terms | 78 | 3 | 72 | 2 | 7 |
| Ablated, five probes | 82 | 2 | 69 | 3 | 8 |
| Full, five probes | 82 | 2 | 69 | 2 | 10 |
| Full, additional geometries | 81 | 3 | 69 | 2 | 10 |

The full five-probe fit took a mean 0.52 s per attempted draw on one CPU
thread, excluding fitting, the electronic probes and the unforced control.
It made two exchange predictions among unresolved references. Across 28
variants all exchange hits came from the 32 pilot draws. None recovered
the three exchanges on the other cold sheets or the two on thermal starts.
No variant recovered the 36 ejections. Stopping at the support limit
prevents following long departures.

Recompute each of the 230 matching change labels across the variants
and compare the atom IDs. Of the ten matching bond damage labels for
the full five-probe model, seven shared at least one broken pair, two
matched the complete reported list and one also matched the recorded defect
IDs. Both exchange hits identified the correct pair. The damage records
do not contain complete relaxed coordinates. Even matching both lists
cannot verify a unique product geometry.

### How small an omission could an independent audit exclude?

Replacing only predicted unchanged outcomes with an immediate return would
have skipped 77 of 272 calculations for the full five-probe fit. One was
verified thermal bond damage and seven had unresolved references. Counting
an unresolved reference as a safe omission would bias an audit.

For planning, freeze a rule and disjoint strata of known measures $w_i$.
Draw $n_i$ new independent reference trials per stratum. A failure includes
any unresolved audit of a skipped event. If the conditional failure
probabilities are $p_i$, the probability of observing zero failures is
$\prod_i(1-p_i)^{n_i}$. Set $t_i=-\log(1-p_i)$. Maximize
$\sum_i w_i(1-e^{-t_i})$ subject to $\sum_i n_i t_i\le -\log\alpha$
and $t_i\ge0$. Equalizing the largest marginal gains solves this concave
problem. Charge unsampled regions their full mass. The resulting upper
limit on missed measure has one-sided coverage at least $1-\alpha$ if
used only at zero failures and replaced by total measure otherwise.
For a true missed measure above that limit the chance of zero failures
is at most $\alpha$.

```python
from atomfab_gym.simulation.recoil_boundary import zero_failure_limit

# Design calculation for three cold 80 keV elastic strata on one C.
areas_barn = [126.99544771, 25.17514903, 2.45017536]
print(zero_failure_limit(areas_barn, [12, 12, 12]))  # 28.056 barns at 95%
```

At total measure $W$ and sample count $N$, constant failure probability
across strata gives a lower bound on the best achievable limit,
$W(1-\alpha^{1/N})$. Proportional allocation attains it when integral.
For 36 trials this is 12.346 barns. Even the ideal allocation requires
at least 46,319 zero-failure audits to reach 0.01 barn over the full
154.621 barns. This is a planning example. The archive was used to develop
the methods and contains shared random streams. It cannot supply this
independent certificate. Narrowing the audit region requires separate
physical justification for the remaining region.

Requiring an unchanged prediction from all four launch-only fits would
have skipped 59 shots, including four unresolved references. Adding the
two five-probe fits left the same 59. Unanimity across all 28 variants
left only nine, all thermal and all unchanged in this sample. Evaluating
all variants separately took a summed mean of 13.1 CPU-thread seconds
per attempted shot before probe and fitting costs. This would require
more than 396 seconds of avoided calculation per skipped case just to
break even on these data. No production screening rule follows.

## Four silicon dopants on a previously unseen sheet

Start with 48 sites in a 4 × 3 periodic graphene cell, 1.42 Å bonds and
20 Å slab height. Replace sites 31, 34, 15 and 9 with Si. Initialize
31 and 34 at +0.7 Å and 9 at −0.7 Å relative to the sheet. Start Si15
above or below. Relax separately with GFN1-xTB and paired Γ PBE. Preserve
the requirement of an intact registered trivalent sheet and maximum
force below 0.02 eV/Å. With 15 above, GFN1 gave four neighbors each
on sites 31 and 34. PBE ended at 0.098 eV/Å after 120 steps. Neither
preparation entered dynamics. This limits the planned comparison of
distant perturbations.

With 15 below, both methods passed their preparation checks. They gave
the same registered graph. After removing translation, the largest
difference in initial positions was 0.931 Å. At the GFN1 coordinates
the largest PBE force was 2.206 eV/Å at Γ and 2.478 eV/Å at 2 × 2.
GFN1 on the Γ minimum gave 0.830 eV/Å. A relaxed start for one method
can contain considerable strain in the other.

### Follow atom identity through the product

Freeze the forecasts before each electronic trajectory. Use fixed +z
incidence and the 80 keV elastic draw at C32 from the highest of three
bands (seed 20261218, one azimuthal sector, repeat index 8). Reverse
only the azimuth by π in the second GFN1 test. In a third test use the
corresponding site-seeded draw at C33. C32 has one Si neighbor at 31.
C33 also has one, at 34. All other nuclei start at rest. These selected
launches have no sampling weights.

| GFN1 test at 0.5 fs | Maximum C rise to 96 fs (Å) | Projected passage margin (Å) | Verified outcome |
|---|---:|---:|---|
| C32 | 2.808 | −0.562 | Unresolved, invalid or unstable |
| C32 reversed | 2.964 | +0.535 | Bond damage |
| C33 | 2.992 | +1.412 | Unresolved after relaxation |

Each trajectory ran for 320 fs. The unforced control remained unchanged.
For C33 the three recorded original contacts were still missing at the
relaxed minimum. None had an endpoint with fewer than three neighbors,
as required for a persistent damage label. The verifier's message about
bond loss concerns this combined criterion. Do not infer recovery.

For the reversed recoil, three atoms changed assigned sites on relaxation.
Carbon from 32 occupied 34, Si from 34 occupied 33 and carbon from 33
occupied 32. Si initially at 31 had four neighbors and Si from 34 had
two. The latter's distance to carbon from 45 increased to 3.009 Å
against a 2.057 Å contact threshold. Positive projected passage with
the Si at 31 did not identify the moving Si.

The 16 forecasts per shot combined four bases, two choices about omitting
the related two-Si family, and fitting with or without one initial force
observation at weight 1000. These fits are correlated. Eight predicted
damage for the reversed recoil, two included the observed contact in
their broken-contact lists and none recovered the simultaneous site
changes and coordination numbers. For the two unresolved references
one and ten forecasts respectively predicted damage. These cannot be
scored as true or false.

At fixed coordinates the GFN1 relaxed damage product was 0.800 eV above
its relaxed control. Single-point paired PBE gave 0.076 eV at Γ and
0.028 eV at 2 × 2. The maximum force on the product was 1.098 and
1.070 eV/Å respectively. Those energy differences compare nonequilibrium
structures in PBE. They establish neither a PBE product nor a barrier.

### Sensitivity to electronic resolution

On the accepted PBE preparation, use the same paired DZP basis, 300 K
electronic occupations and nominal 0.2 Å grid. Tighten the energy and
density convergence thresholds to $10^{-6}$ and vary the in-plane
mesh on the same nuclei. The Γ tightening alone changed the largest
atomic force vector by 0.0061 eV/Å. Changing the nominal real-space
grid at Γ from 0.2 to 0.16 Å with the original convergence settings
changed force components by 0.0128 eV/Å RMS.

| Mesh comparison | RMS component difference (eV/Å) | Maximum atomic difference (eV/Å) |
|---|---:|---:|
| Γ to 2 × 2 | 0.239 | 0.581 |
| Γ to 4 × 4 | 0.259 | 0.615 |
| 2 × 2 to 4 × 4 | 0.024 | 0.075 |
| 3 × 3 to 4 × 4 | 0.016 | 0.088 |

Reapply the [earlier scalar spin correction](#is-the-electronic-reference-stable-under-spin-polarization)
without refitting on seven new Γ geometries. Take the first C32 GFN1
shot at 0, 16, 32, 64 and 96 fs and both other shots at 32 fs. With
the polarized start centered on the struck carbon, the correction reduced
mean absolute error in the normal force change from 0.323 to 0.095 eV/Å.
The mean norm of the full force error fell from 0.853 to 0.744 eV/Å.
Free energy error rose from 0.095 to 0.098 eV. Several points belong
to the same trajectory. Predicting one component gives insufficient
information for updating a dynamic force.

### Timestep check on the damage case

Repeat the reversed C32 trajectory and its unforced control from launch
using 0.25 fs instead of 0.5 fs. Both unforced controls remained unchanged.
The peak absolute energy deviation on the kicked path fell from 0.01195 to
0.00296 eV. On common frames the maximum atomic displacement difference
was 0.0118 Å at 96 fs and reached 0.229 Å over 320 fs. After relaxation
the maximum difference after removing translation was 0.0064 Å. The two
step sizes gave the same three changed sites, two coordination defects
and broken contact. The respective relaxed Si34 to C45 separations were
3.00861 and 3.00859 Å. This establishes reproducibility under this step
refinement in GFN1. The electronic method remains a separate uncertainty.

### A prospective test on the four-Si PBE preparation

Apply the same C32 impulse vector as in the first GFN1 test. Its kinetic
energy at rest is 15.517 eV. Run paired Γ PBE for 96 fs at 1 fs, without
claiming a structural product. The maximum energy deviation was 0.0613 eV.
On the common 1 fs grid the first nonpositive normal velocity occurred at
46 fs for PBE and 36 fs for GFN1. The PBE maximum rise was 3.255 Å and
the passage margin was −1.333 Å. The two methods' carbon displacement
vectors differed by 0.388, 1.475 and 1.035 Å at 30, 60 and 96 fs.
This comparison combines force and preparation differences.

| Frozen PBE forecast | C error at 30 fs (Å) | C error at 96 fs (Å) | Passage margin (Å) |
|---|---:|---:|---:|
| Directional | 0.151 | 0.254 | −0.335 |
| Separate densities | 0.125 | 0.342 | −0.500 |
| Pair terms, ablated | 0.199 | 2.907 | +0.202 |
| Full pair terms | 0.175 | 2.877 | +0.042 |

All four launch-only predictions excluded the related two-Si family.
Including that family reduced the full model's 96 fs error to 0.478 Å
and corrected its sign. The directional error then fell to 0.182 Å.
The ranking on this one preparation and the sensitivity to related
training geometries argue against adopting the pair correction as a
general replacement. The mesh check above also limits what agreement
with this Γ trajectory could establish.

### Two initial spin distributions at identical nuclei

Use the first C32 GFN1 trajectory to fix all nuclei. Put an initial
moment of 2 μB on the recoiling carbon, then independently try the
same start compensated by −2/3 μB on each of its original neighbors.
Allow unconstrained self-consistency in both cases. At 32 fs the two
solutions agreed to 0.000044 eV/Å in the maximum force difference at Γ
and 0.000032 eV/Å at 2 × 2. Spin polarization changed the carbon's
normal force relative to paired electrons by +0.478 and +0.490 eV/Å
respectively for the centered start.

The 16 fs Γ solutions instead differed by 0.03036 eV in free energy
and up to 0.604 eV/Å in force. The total moments were 1.965 and
0.000025 μB. The normal force shifts relative to the paired calculation
were +0.534 and +0.674 eV/Å. These are two self-consistent electronic
solutions on the same nuclei. They do not establish physical spin memory.

Repeat this selected point at 2 × 2. The default MSR1 centered start
missed the density tolerance by more than two orders of magnitude at
iteration 80. It was stopped after iteration 81 without a force record.
The queued sequential compensated start in that job did not run. Test
both initializations separately with Pulay mixing on the spin channels
and the same physical settings and tolerances. The compensated start
converged with total moment 0.00968 μB and normal force change
+0.486 eV/Å relative to paired electrons.
The centered Pulay start failed to converge within 80 iterations. Keep
both solver failures explicit. The denser mesh has only one converged
polarized start at 16 fs. The apparent Γ branching therefore remains
unverified at higher resolution. No conclusions about absolute rates
or experimental behavior follow from these selected geometries.

The local study is identified by `resolvent-RLChOeI5`. Its replay bundle
contains the launch inputs, reference and control traces, failed runs,
comparisons, numerical settings and a figure of the three-atom rearrangement.
No change to the event clock or Gymnasium transitions is enabled.

## Transfer from one axial recoil

Can one electronic trajectory predict nearby directions? Use an axial
80 keV normal-incidence recoil with maximum transfer at the same carbon
as the oblique shot. Write the oblique path as the stored axial motion
$q(t)$ plus a displacement $d(t)$. Propagate only the difference with
the earlier short directional force $F$ excluding the target family,

$$
M\ddot d = F(q+d)-F(q).
$$

The new initial velocity comes from the scattering law. All tests here
use prescribed impulses. Each new sheet still costs one electronic path.
This is a test of transfer across directions. A true electronic force
at the target oblique coordinates is unavailable to the predictor.

Use two separate geometric checks. The first asks whether carbon passes
silicon in projection during the first excursion to 1.42 Å above its
start, through the first return below that height or rise to 5 Å, by
96 fs. The second requires the entire contact graph with the two atom
identities interchanged at every 1 fs sample from 145 to 160 fs. A
single visit can fail this second check. Both checks are distinct from
verification, which also examines a later window and relaxed structure.

| GFN1-xTB test | Usable | Correct passage | Mean carbon error at 30 / 96 fs (Å) | Held swaps recovered |
|---|---:|---:|---:|---:|
| Earlier shots, autonomous | 32/35 | 29/32 | 0.133 / 0.824 | 1/4 |
| Earlier shots, nonlinear difference | 35/35 | 31/35 | 0.064 / 0.630 | 0/4 |
| New four-Si shots, autonomous | 4/4 | 3/4 | 0.273 / 1.321 | none present |
| New four-Si shots, nonlinear difference | 4/4 | 4/4 | 0.040 / 0.656 | none present |

Exclude unsupported or unstable forecasts from position averages.
With the split density fit, the nonlinear difference gave 32/35 passage
decisions and missed all four held swaps. Linearizing the short force
about the axial trajectory gave a mean 160 fs carbon error of 12.14 Å
across the earlier shots. A conservative interpolation of energy and
gradient along that trajectory with a 0.4 Å Gaussian width retained two
swaps and introduced one false held graph. On one paired-electron PBE
four-Si path the nonlinear difference reduced the 30 fs error from
0.121 to 0.020 Å but increased the 96 fs error from 0.186 to 0.825 Å.
Both predictions correctly missed passage.

### Sensitivity of the passage decision

In `recoil_boundary`, `passage_distance` measures the smallest uniform
coordinate change needed to flip the sampled decision.
`passage_fractions` integrates it over a piecewise linear family of
paths with optional coordinate uncertainty. For six preparations at
transfer fraction 0.97, interpolating height and projection between
16 azimuths missed 4 of 192 cyclic midpoint decisions for the nonlinear
short approximation. Interpolating signed distances missed 12.
These compare the approximation to itself at finer spacing. Against
32 GFN1 directions, even the 32-node nonlinear calculation got 28 right,
compared with 29 for the autonomous one. For four Si the two predicted
angular fractions were 0.457 and 0.753. Allowing a uniform 0.1 Å error
gave intervals of [0, 0.475] and [0, 0.823]. The assumed error has no
coverage guarantee. No exchange probabilities follow from these areas.

### An alternative product near four silicon atoms

Freeze four predictions before running GFN1 on the original four-Si
sheet. Use carbon 32, transfer fraction 0.97 and azimuths 45°, 135°,
225° and 315° from the direction toward Si31. All four outcomes remained
unresolved. At 225° the quenches at 96, 160 and 320 fs converged to a
three-coordinated graph. Contacts 19–32 and 33–34 were replaced by
19–33 and 32–34. The projected C32–C33 line turned 91.48°, with two
pentagons and two heptagons. The missing bond alone did not establish
persistent undercoordination. The full rotated graph was present in
272 of 641 frames. It failed the complete holding windows, also at
0.25 fs where 545 of 1,281 frames had the graph. The corresponding
relaxed margins were +0.1816 and +0.1815 Å. Use `bond_switch_margins`
to score these competing assignments without forcing a site match.
The 96 fs nonlinear quench also predicted this motif incorrectly at 315°.

Starting from the rotated and intact geometries, independent paired PBE
relaxations preserved both graphs at Γ and on a 2 × 2 mesh. The rotated
structure was higher in electronic free energy by 2.096 and 2.204 eV,
respectively. At 2 × 2 the maximum forces were 0.0196 and 0.0180 eV/Å.
A 3 × 3 single point gave a difference of 2.161 eV and maximum forces
of 0.052 and 0.118 eV/Å. The geometry still depends on sampling. Static
survival does not establish how often this reconstruction forms. The
[observations of bond rotation near silicon](https://arxiv.org/abs/1712.08755)
involve different irradiation and local geometry.

## Passage and capture

One electron can initiate a concerted rearrangement. For prediction,
separate the *first excursion*, *arrival at a new contact pattern* and
*retention*. These depend on the evolving state of the same atoms.
Multiplying independent stage probabilities would discard that dependence.
The separation is consistent with the simultaneous Si relaxation and
carbon return in [Susi et al., Fig. 2](https://arxiv.org/pdf/1407.4274#page=5).

### Follow the same atoms through each stage

Use every eligible 160 fs path in the earlier comparison with exactly
one adjacent Si, including unresolved paths. Label the departing carbon
C, that silicon Si, and the other two original neighbors of each A and
B, respectively. Track the first frame satisfying each condition.

| Milestone | Eight GFN1 exchanges (fs) | One archived PBE exchange (fs) | New GFN1 exchange (fs) |
|---|---:|---:|---:|
| C loses both A contacts | 9–11 | 10 | 10 |
| Si contacts both A atoms | 41–48 | 49 | 43 |
| C passes Si in projection | 47–54 | 69 | 57 |
| C contacts both B atoms | 89–119 | 117 | 116 |

All nine archived exchanges followed this order. Seven GFN1 exchanges
lost the complete swapped contact pattern at least once after arrival.
Of 60 GFN1 paths, 44 passed Si, including four damage cases. Of those,
24 completed the ordered sequence, including 16 unresolved paths. Of
18 PBE paths, three completed the sequence including one exchange.
Tightening all contact cutoffs by 5% retained the order in just six
GFN1 exchanges. This sensitivity test leaves the actual classifier
unchanged. Counts describe selected paths, with repeated preparations.

### Cross the force sources at 90 fs

For all eight cold isolated directions use either the actual positions
and velocities or the forecast at 90 fs. From that state integrate
70 fs with the indicated force at 0.5 fs. No rescaling, steering,
quenching or thermostat. In the four original exchanges the complete
graph held from 145 to 160 fs in the following counts.

| State at 90 fs | GFN1 continuation | Autonomous short fit | Nonlinear difference |
|---|---:|---:|---:|
| Measured GFN1 | 4/4 | 3/4 | 1/4 |
| Nonlinear difference | 3/4 | 2/4 | 0/4 |

No other direction produced a held graph in this test. The joined
segments test where errors arise. They do not verify new reactions.
The nonlinear difference visited a swapped graph on three of the four
exchange paths from launch. Its equivalent additive force
$F_{electronic}(q(t))-F(q(t))$ acts at the **axial** phase of motion.
It can supply or remove energy on a different path. At 160 fs its
cumulative work across the four was +1.92, +0.88, −0.54 and +4.32 eV.
On an interacting test below the work reached +21.32 eV. Simply turning
it off after launch does not restore correct late dynamics.

### Motion along the candidate contacts

Use the five distances C–Si, C–B and Si–A. With distance Jacobian $J$,
project $M^{1/2}v$ onto the row space of $JM^{-1/2}$. This counts shared
motion only once. For each step, change velocities at fixed axes, then
axes at fixed velocity, and average with the reverse order.

```python
from atomfab_gym.simulation.recoil_fit import contact_motion

pairs = [(carbon, silicon), *((carbon, b) for b in B), *((silicon, a) for a in A)]
v_pairs, kinetic, impulse, rotation = contact_motion(lattice, x, v, masses_u, pairs)
# np.diff(kinetic) == impulse + rotation within floating-point precision.
```

During the eight earlier GFN1 exchanges, mean kinetic energy in this
subspace fell from 2.305 eV at 90 fs to 1.380 eV at 160 fs. Changes of
momentum accounted for −0.282 eV and changing axes for −0.643 eV.
Over the same interval, internal kinetic energy of the other 42 atoms
increased from 3.28 to 6.92 eV. Its in-plane component rose from 2.16 to
4.87 eV. The projection is a kinematic partition. It omits potential
energy and other local motion. These finite periodic cells allow energy
to return. This does not identify a particular phonon or establish
irreversible damping.

To locate the consequential force errors, restart on the measured paths
at 130 fs. Replay different parts of the *known* reference force minus
the short force on the measured coordinates. Propagate differences
about that path on the 1 fs grid. This diagnostic uses the future and
cannot be used for prediction. Correcting everything reproduces the
path by construction. One PBE ejection lies outside the height limit.

| Replayed part, GFN1 | Held among eight exchanges | False holds relative to the measured graph across 60 paths |
|---|---:|---:|
| None | 4 | 3 |
| Outside the internal motion of the six local atoms | 4 | 2 |
| Six-atom internal motion | 8 | 0 |
| Five original contact directions | 7 | 2 |
| Five candidate product directions | 8 | 0 |
| All except candidate product directions | 3 | 3 |

The five product directions contained a mean 17.5% of squared Cartesian
force error in the eight exchange cases. Projection is orthogonal in
the mass metric. The shares in the Cartesian metric need not sum to one.
At 0.5 fs on the four isolated exchanges the held counts were 1 without
correction, 4 with product directions and 1 with their complement.
At 90 fs on the full set the product correction gave six hits and six
false holds. Near return, other directions and the history leading to
the local state still matter.

A single clamped Si–C stretch of the earlier isolated preparation
reduced the cold exchange radial force error from 0.909 to 0.354 eV/Å
RMS on the final 31 frames. The initial maximum GFN1 force was 0.739
eV/Å. This preparation still had residual strain.
On other in-range GFN1 paths without verified exchange, the error
increased from 0.944 to 1.519 eV/Å. A fresh electronic force at a
predicted 130 fs state, held as Cartesian forces or projected onto
rotating contacts, also failed to recover the new exchange from launch.
A static spring or constant friction would have little justification.

### Two fresh sheets and a change of electronic method

Use 3 × 4 cells with Si23 or Si23 and Si26 above the sheet. Omit the
respective isolated or paired family. The short-range single-image bound
exceeds the new x period. Evaluate the same energy on two periodic copies
along x, fold back derivatives, and divide extensive terms by two. Check
against the original implementation on a larger period and finite
differences on the new cells. Both zero-impulse controls were unchanged.
Freeze all 128 position forecasts or explicit failures before the eight
oblique GFN1 runs. Use C24 at 80 keV, normal incidence, transfer fraction
0.97, with angles measured from C24 toward Si23.

| Si sites | 0° | 90° | 180° | 270° |
|---|---|---|---|---|
| 23 | Bond damage | Exchange | Unresolved | Unresolved |
| 23, 26 | Bond damage | Unresolved | Unresolved | Bond damage |

The nonlinear short and split predictions both agreed on all eight
passage decisions (seven positive) and missed the one held swap.
The autonomous short fit had one support exit, five correct passage
decisions among seven scored shots and a false held graph. Switching
from nonlinear to autonomous motion at 90 fs reduced mean 160 fs
carbon error from 1.622 to 1.138 Å without recovering the swap. One
frozen table column called `k` also recorded the contact multiplier.
The audit recovered the launch IDs from file names and block order,
checking each saved initial velocity against the prescribed impulse.

At 90° and 180° on the isolated sheet the complete graph appeared at
116 and 100 fs. At 130 fs the former Si–C separation was 1.812 Å with
nearly zero radial speed. The latter was 2.544 Å and opening at
0.047 Å/fs. The outer atoms already carried 4.06 and 4.59 eV of internal
kinetic energy respectively. Greater redistribution alone did not
distinguish capture. The 180° trajectory remained unresolved.

Continue both 130 fs states with independent paired Γ-point PBE for
30 fs at 0.5 fs, on unchanged nuclei, velocities and cell. The worst
swapped-graph clearances over 145–160 fs were +0.276 and −1.073 Å
versus +0.244 and −1.181 Å with GFN1. Maximum atomic deviations between
providers were 0.116 and 0.201 Å, and the PBE energy excursions were
0.0077 and 0.0141 eV. The two continuations support the late distinction.
They start after the paths have already separated. Neither checks the
PBE branching from launch, interacting Si stability or experimental rates.

### Compare the first rebound at equal separation

On those two GFN1 paths, start at the first Si–C distance minimum
after 100 fs. Resolve their relative motion with reduced mass $\mu$.
The radial kinetic energy obeys

$$
\Delta K_r =
\int \mu\hat r\cdot(F_C/m_C-F_{Si}/m_{Si})\,dr
+\int 2K_{\perp}\,dr/r .
$$

The first term uses the **total** forces on the two atoms. The second
accounts for rotation of their separation vector. In a many-body
calculation the first term cannot be assigned uniquely to the Si–C
bond. Compare at 1.80 Å on the outward leg, chosen retrospectively as
a common separation, using 0.5 fs samples.

| Recoil | Minimum (Å) | Time at 1.80 Å (fs) | Radial force work (eV) | Rotation term (eV) | Outgoing radial energy (eV) |
|---|---:|---:|---:|---:|---:|
| 90° | 1.587 | 125.81 | −0.129 | +0.145 | 0.016 |
| 180° | 1.522 | 117.56 | +1.882 | +0.234 | 2.111 |

The small imbalance, under 0.006 eV, comes from sampling and quadrature.
At 1 fs resolution the corresponding energies were 0.016 and 2.097 eV.
The first pair turned again at 1.812 Å. The second crossed 2.057 Å at
121.29 fs carrying 1.94 eV radially. At identical separation their
mechanical states were very different. Two of the eight older GFN1
exchanges also crossed this contact cutoff during their first opening
after 100 fs, then recovered. The opening is informative without being
a one-way boundary.

Evaluate the autonomous short force on the measured opening up to the
turn, cutoff or 160 fs. For seven of the eight earlier GFN1 exchanges
it supplied excess radial work, from +0.17 to +0.49 eV. The exception
was −0.05 eV. The archived PBE exchange also had the opposite sign
(−0.044 eV). A provider-independent damping constant would hide this
difference. A better target for approximation is the time-dependent
force on the returning atoms, with a separate check on recrossing.

## Sparse force processing

The remaining question is how to resolve rapidly changing forces
without evaluating an electronic Hamiltonian every half femtosecond.
Compare the earlier [split propagator](#can-cheaper-inner-steps-reduce-the-number-of-electronic-solves)
with a coordinate transformation motivated by
[processed Verlet integration](https://arxiv.org/abs/1511.01979).
This test changes the numerical representation of the initial state.
The prescribed physical momentum and both force providers stay fixed.

Use constant outer spacing $H$, inner spacing $h$ and residual
acceleration $A=M^{-1}(F_{electronic}-F_{short})$. To leading order
in the residual, transform internal states $(X,V)$ to physical states by
$x=X+cA(X)$ and $v=V-cA'(X)V$ with $c=(H^2-h^2)/12$.
Use the leading inverse at launch and a centered directional difference
at $X\pm(0.05\,\mathrm{fs})V$. Inside a block subtract
$s(H-s)A/2$ from the reconstructed position for elapsed time $s$,
interpolating acceleration between the endpoints. This compensates
for applying half the residual impulse at the start of the block.
The truncated map need not be exactly reversible. Even its reconstructed
initial frame can differ slightly from the input.

```python
from atomfab_gym.simulation.recoil_fit import processed_recoil

# Use the same deterministic force providers and units as split_recoil.
# Dense outer checks here are intentionally more expensive than forecasting.
x, v, energies = processed_recoil(
    positions, velocity, masses_u, .5, [5] * 64, fast_force, reference,
    audit_nodes=range(65),
)
```

Without audit nodes only the position path is returned with populated
data. Each requested velocity and energy costs three further electronic
calls. Check convergence before interpreting a new preparation.
The raw integration-variable energy is inappropriate for this check.
All comparisons below use 1 fs geometry samples through 160 fs and
a 0.1 eV screen at **all** outer nodes. Four archived cold exchanges,
four interacting four-Si launches and eight new 3 × 4 launches form the
cold test. The approximation was developed after their outcomes were
available. No additional force fit or axial trajectory was used.

| Cold test | Electronic calls for path / with energy checks | Median path RMS (Å) | Max atom error (Å) | Energy passes | Passage matches | Held-graph matches |
|---|---:|---:|---:|---:|---:|---:|
| 4 fs split | 41 / 41 | 0.04608 | 3.278 | 0/16 | 15/16 | 14/16 |
| 4 fs processed | 44 / 167 | 0.02912 | 2.366 | 8/16 | 16/16 | 15/16 |
| 2.5 fs split | 65 / 65 | 0.01576 | 1.369 | 14/16 | 16/16 | 16/16 |
| 2.5 fs processed | 68 / 263 | 0.00383 | 0.427 | 16/16 | 15/16 | 16/16 |

RMS averages squared 3D position error over atoms and frames before
taking the root for each trajectory. The median is over trajectories.
Full reference dynamics require 321 electronic calls in this interval.
The processed 2.5 fs position forecast reduced call count by 79%.
On one CPU core per path, median prediction time was 38.0 s, versus
36.8 s for the 2.5 fs split. With every processed energy checked it was
136.2 s. These timings exclude verification, the second window, relaxation
and fitting. The 4 fs result shows why sparse energy checks and low
median errors alone do not establish accuracy.

Keep the same 2.5 fs settings for **all 16 archived thermal paths**.
The raw split passed the energy screen on 12, reproduced 14 held-graph
decisions and retained two of four verified exchanges. The processed
method passed on all 16 and reproduced 15 held-graph decisions, retaining
three of the four exchanges. Median path RMS fell from 0.00471 to 0.00112 Å
and worst atom error from 0.331 to 0.089 Å. Both obtained all 16 passage
decisions. One thermal reference had a held graph but an unresolved
physical classification. Graph matches do not establish event matches.

The missed cold passage had projected clearance +0.00952 Å at 96 fs
versus a prediction of −0.00397 Å. The missed thermal hold had graph
margin +0.00915 Å versus −0.00321 Å. Flagging either absolute predicted
margin at or below 0.01 Å for review caught both misses and retained
28 of 32 paths. On 20 of these 28 at least one actual coordinate
error exceeded 0.01 Å. This retrospective warning does **not** bound
the error or supply a confidence level.

### Which part of the computation matters?

Ablate the position and velocity terms of the initial transformation
separately on all 32 cold and thermal tests. Keep the full reconstruction
of the observation at each step. The ablations are diagnostic internal
coordinates only. Applying the shifts as physical impulses would change
the experiment.

| Launch map, same output reconstruction | Median path RMS (Å) | Median RMS after 90 fs (Å) | Passage matches | Held-graph matches |
|---|---:|---:|---:|---:|
| Neither term | 0.01033 | 0.01518 | 32/32 | 30/32 |
| Position alone | 0.00898 | 0.01267 | 32/32 | 30/32 |
| Velocity alone | 0.00282 | 0.00408 | 31/32 | 30/32 |
| Both | 0.00242 | 0.00345 | 31/32 | 31/32 |

Keeping both initial terms but reading the raw integration positions
gave 0.00242 Å median RMS. Most of the path improvement therefore came
from matching the initial momentum to the numerical scheme. The median
largest velocity adjustment was just 0.000224 Å/fs. The median fraction
of its mass-weighted squared norm on the struck carbon was 0.162.
The full map reduced median RMS error in the five contact distances
after 90 fs from 0.0300 to 0.0064 Å. These tests isolate a numerical
source of phase error. They do not show that an initial adjustment
could replace electronic forces on return.

The struck carbon and its three original neighbors accounted for a
mean 78.4% of the squared mass-weighted velocity adjustment in the
cold sample and 36.3% in the thermal one. The total mass-weighted
momentum shift canceled to numerical precision. This comparison mixes
different initial geometries and kicks. It cannot estimate a temperature
coefficient or isolate phonon lifetimes.

### Prospective test on new impulse directions and energies

Keep the same numerical method, family exclusions, cutoffs and marginal
warning at 0.01 Å. Use the same two 3 × 4 preparations with normal
incidence, 45° and 225° azimuths crossed with transfer fractions 0.94
and 0.99. Freeze both sets of 2.5 fs predictions before computing any
of the eight GFN1 reference trajectories. This tests new impulses on
known preparations. It needs electronic forces on each predicted path
but no stored trajectory for that preparation.

Both methods reproduced all eight early decisions and all eight
held-graph decisions. Five trajectories passed in projection and none
held the swapped graph. The test therefore gives no new evidence of
sensitivity to sustained swaps. All eight passed the outer energy
screen with either method. Processing reduced median trajectory RMS
from 0.01294 to 0.00288 Å, worst atom deviation from 0.426 to 0.120 Å,
and maximum energy departure from 0.0989 to 0.0323 eV. No forecast
triggered the 0.01 Å warning. Five of eight would be flagged at 0.1 Å.

Full GFN1 verification found one bond damage case (two Si, 45°, 0.99)
and seven unresolved cases. In two, the lost bond did not stay broken
after relaxation. Two failed structural stability checks, two had
inconsistent verification windows, and one relaxation did not converge
(maximum force 0.174 eV/Å). The eight negative held-graph decisions
cannot distinguish those mechanisms.

### Limits of this result

A compositional model can carry the same evolving atomic state through
release, passage, rebound, contact formation and a persistence check.
Retain an explicit alternative for reconstruction or damage and allow
recrossing. Never reset velocities at a milestone. A predicted change of
contact graph requires an independent check. Processed integration is
useful here as a cheaper numerical probe. It still needs an approximate
Hamiltonian and repeated electronic calls. The grouped force fits are
offline research inputs. There is no fitted cross section, experimental
calibration, universal error bound or fast production backend for
arbitrary interacting structures.

The local study identifier is `wavefront-CpbOlo3x`. Its replay archive
includes electronic traces, forecast hashes, ablations, failure logs,
comparison tables and the two-return figure. The environment's action
semantics, reward and physical outcome verification remain unchanged.
