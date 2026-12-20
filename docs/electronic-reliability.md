# Which electronic errors change a silicon exchange?

**Keep the experimental event library and its probabilities unchanged.**
A six-geometry energy correction brought a departing carbon back to the sheet.
It returned to the wrong arrangement. Even the sign of the change in predictive
accuracy depended on whether we tested bond separation, return or reconstruction.
On a separate exchange a model predicted the energy cost of moving
the carbon with an error of 0.035 eV while [reversing the sign of the energy
change for rearranging the sheet](#can-the-force-providers-reproduce-the-coupling).
The study found a transferable numerical improvement for generating
reference labels. It did not establish a transferable reaction potential.

![Separation energy, carbon height and transfer to other Si arrangements](electronic-reliability.png)

The left and right panels evaluate energies at identical archived coordinates
using a 2 × 2 plane-wave PBE comparator. The center follows each provider's
own trajectory. Its PBE curve is the earlier Γ-only localized-basis trajectory.
The orange curve stops at the cell guard. The fitted model uses six isolated
frames including 42 fs, with neither two-Si layout in the fit.

## Try another electronic model

Run `python examples/electronic_benchmark.py` from the repository root.
The main panel covers 32 archived structures. Four new force queries
stress the corrections on their own paths. A separate eight-geometry
panel isolates the coupling between the carbon and the remaining sheet.
The two compact files contain 40 of these 44 plane-wave calculations.
All 44 are available in the [local evidence bundle](#reproduction).
Only NumPy is needed for the recorded panel. To supply another model,
pass a factory that constructs an independent ASE calculator per frame.
For example, reproduce the GFN1 check with ASE and tblite 0.8.0 installed.

```python
from examples.electronic_benchmark import load_panel, evaluate, compare
from tblite.ase import TBLite

def make_calculator():
    return TBLite(method="GFN1-xTB", electronic_temperature=300, verbosity=0, cache_api=False)

panel = load_panel()
energy, forces = evaluate(panel, make_calculator, force_consistent=False)
rows = list(compare(panel, energy, forces))
print(max(rows, key=lambda row: row["carbon_eV_A"]))
```

Use the **force-consistent** energy when available. Check the electronic
periodicity and vacuum convention of a new calculator. Hold the cell,
positions and atom order fixed, including the out-of-plane coordinates.
There is no relaxation step. The [data file](../examples/electronic_reference.npz)
contains numerical predictions, no pretrained weights. `frame` is time in fs
on paths and a 0/1 preparation/product index for endpoint pairs. Every energy
gap is relative to frame 0 of the **same group**. Absolute energy zeros
can differ between providers. The score excludes the trivially zero launch
gaps. Force errors include all frames. We report vector norms at the labeled
carbon, the mean of vector norms over Si in each frame, and the RMS over
all force components in each frame, then average frames. The signed normal
error is predicted minus reference along +z.

### Where the 32 structures came from

* The [earlier matched recoil study](history/quantum_events.md) supplied
  two moving-nucleus isolated-Si paths. The archival tags `exchange` and
  `damage` identify launches, not ground truth. C32 and C30 received
  14.5602 and 14.5800 eV of kinetic work. Sample 0, 18, 42, 80, 104, 130
  and 160 fs. The archived exchange persisted. For C30 the PBE holds
  disagreed, GFN1 found persistent damage and SCC-DFTB found exchange.
* The transfer paths have Si31 plus Si1 (`far`) or Si33 (`pairwide`),
  with a 15 eV normal impulse on C32. Sample 0, 18, 42, 80 fs on each
  and 120, 160 fs on the distant pair. All four paths are from 48-site
  4 × 3 cells at 1.460601 Å nominal bond length and 14 Å cell height
  except the 26 Å shared-carbon case. The preparation is held fixed
  across methods. It need not be at equilibrium for each method.
* The [four endpoint pairs](structural-evidence.md) are
  `f0` (31, 7, 13, 24), `f4` (31, 29, 1, 24), `f7` (31, 13, 6) and
  `f8` (31, 29, 10), in site IDs. Take the GFN1 minima before impact
  and after relaxation of shots 21, 1, 17 and 24, respectively, with
  C30 tagged. These include closed bond switches and open defects.
  These sheets have 1.42 Å nominal spacing. Translate into a 16 Å cell
  from the 64 Å dynamics cell for static calculations. The new boundary
  precludes using those energies to certify the original products.

Only the two isolated paths supplied fit labels. The other six arrangements
are unseen by the fits, but were studied previously. Frames on a path are
correlated. These structures are unsuitable for estimating event frequencies.

## Separate numerical error from chemistry

Use GPAW 26.7.0 with PBE PAW data, 450 eV plane waves, spin-paired
electrons, Fermi–Dirac occupations at 300 K and a 2 × 2 × 1 Monkhorst–Pack
mesh. Specify periodic x/y, open nuclear z, no symmetry reduction and
Mermin free energies. Plane waves still introduce a repeated electronic
slab. The reference is a calculation at fixed nuclei, with neither
thermal nor finite-size convergence implied. On four isolated snapshots
(0, 42, 104 fs on the exchange and 42 fs on C30), increasing the Γ cutoff
from 450 to 600 eV changed force components by 0.007–0.011 eV/Å RMS.
Replacing plane waves with DZP at Γ changed the returning C force by
0.94 eV/Å at 104 fs.

**Transfer the change of electronic sampling between bases.** On the same
nuclei, add the dense-minus-coarse PBE/DZP energy difference to the coarse
PBE/plane-wave energy. Use the identical linear combination of gradients.
All terms use the same occupations and functional. No fit, trajectory
alignment or outcome labels are involved.

| Direct plane-wave check | Frames | Mean force RMS before → after (eV/Å) | Mean C vector error before → after (eV/Å) |
|---|---:|---:|---:|
| Γ to 2 × 2, isolated | 4 | 0.2104 → 0.0027 | 0.2102 → 0.0031 |
| Γ to 2 × 2, other layouts | 12 | 0.2189 → 0.0054 | 0.2772 → 0.0129 |
| 2 × 2 to 4 × 4, mixed | 4 | 0.0198 → 0.0023 | 0.0402 → 0.0057 |

The 12 transfer points cover launch and 42 fs on each two-Si path and
all eight endpoint geometries. On six paired energy gaps the error fell
from 0.1370 to 0.0066 eV. Using SCC-DFTB for the sampling increment left
0.0420 eV/Å force RMS error and 0.0775 eV gap error. The 4 × 4 check
uses exchange104, damage42, pairwide42 and f7_1 with time reversal,
no spatial symmetries and tighter SCF tolerances. No matched 4 × 4
launch gaps were available. The archived `gamma_index` and `dense_index`
map the smaller tables into the full panel.

### Check the spin state at bond separation

At C30 after 42 fs, changing the sampling from 2 × 2 to 4 × 4
changed the carbon's normal force by +0.073 eV/Å. Changing from
paired PBE to paired RPBE at 2 × 2 changed it by +0.151 eV/Å.
Allowing spin polarization in PBE changed it by **+0.559 eV/Å**.
The latter two checks also use time reversal and tighter SCF tolerances.

Start one spin solve with 2 μB on C30. Independently start another
with the same moment on C30 balanced by −2/3 μB on each of the three
nearest nuclei at this geometry. Let both magnetizations relax.
Both converged to a state 0.15453 eV below the paired calculation,
with about 0.108 μB total moment. The maximum difference between
their force vectors was 0.00055 eV/Å. The normal restoring force changed
from −2.869 to −2.310 eV/Å. On the C32 reattachment geometry at 104 fs
and the f7 changed endpoint, the first initialization instead gave
less than 0.003 eV/Å change in the tagged carbon vector.
A fourth spin run on the shared carbon at 42 fs reached its 25-minute
time limit. The charge density was still outside tolerance after 119
iterations. No force or spin label from that run enters the comparison.

This is evidence for a local failure of the spin-paired reference.
It does not prove which state a scattering experiment occupies.
A Born–Oppenheimer calculation with freely relaxing spin cannot
measure spin relaxation, ionization or nonadiabatic charge transfer.
The benchmark preserves the paired values so that every row uses
one protocol. Treat the C30 separation label as sensitive to that choice.

## Equal-label comparison

Compare two frozen [MACE materials models](https://mace-docs.readthedocs.io/en/latest/guide/foundation_models.html),
MP-0b2 small and MPA-0 medium, in float64 with mace-torch 0.3.14.
Use SCC-DFTB with the [matsci tables](https://github.com/dftbparams/matsci/tree/57016b4363fd6180f6edff662e5fbaa95276b4bd/skfiles)
at 2 × 2, 300 K, C p and Si d maximal angular momentum, plus
GFN1 and GFN2 from tblite 0.8.0 at 300 K. The pretraining cost is
external. Test the unmodified providers before adjusting any parameters.

**Fixed labels.** Use the 0, 42 and 104 fs points on each isolated
path. Fit energy differences divided by 0.5 Å and all Cartesian force
components with unit ridge penalty. The radial fit uses seven Gaussians
of width 0.30 Å from 1.2 to 3.6 Å per C–C and C–Si pair type, with
a cosine cutoff at 4 Å. The coordination fit adds the same terms
weighted by the sum of both atoms' deficits from three smooth neighbors.
Neighbor counts use logistic widths of 0.1 Å centered at 1.85, 2.15
and 2.5 Å for C–C, C–Si and Si–Si with a cosine taper from 3.5 to
4 Å. Differentiate the whole energy, including the counts. Check all
32 directional derivatives numerically. There is no fitted Si–Si term.

**Disagreement queries.** Keep both launches. Pick the two largest
force disagreements at least 30 fs apart among nonzero frames per path.
Use the norm of componentwise standard deviations over the two MACE
models and SCC-DFTB on the carbon and Si. This selects 104 and 160 fs on
C32 and 104 and 18 fs on C30. No PBE labels enter selection. Compare
these choices with all 225 balanced six-label subsets in the archived
pool. This is a retrospective test of an acquisition rule.

**Electronic update.** Perturb the on-site p levels of C and Si and
the C–C and C–Si ppσ and ppπ hopping channels. One parameter unit means
0.25 eV or 2% respectively. Use central differences at ±0.15 units,
one bounded least-squares step within ±2 units and new self-consistent
solutions at the actual updated Hamiltonian. Keep overlap and repulsive
tables fixed. Both fits hit a bound. The original tables are unchanged.
The force improvement was small at the reaction center.

**Mixing control.** Fit one convex energy combination of SCC-DFTB and
MPA using the same energy and force observations, without the ridge term.
MPA weights are 0.5344 and 0.5888 for fixed and queried labels.
This exploratory control was motivated by opposite errors already seen
in some geometries. It requires both electronic providers at inference.

| Method | Two-Si gap MAE (eV) | Two-Si mean C error (eV/Å) | Endpoint gap MAE (eV) | Endpoint mean C error (eV/Å) |
|---|---:|---:|---:|---:|
| GFN1 | 0.521 | 0.875 | 0.891 | 1.115 |
| GFN2 | 0.573 | 1.028 | 0.328 | 1.566 |
| SCC-DFTB | 0.658 | 1.118 | 0.776 | 1.147 |
| Electronic update, fixed | 0.597 | 0.982 | 0.803 | 0.919 |
| Electronic update, query | 0.566 | 0.961 | 0.770 | 0.904 |
| SCC-DFTB + coordination, fixed | 0.484 | 0.789 | 0.585 | 1.196 |
| SCC-DFTB + coordination, query | 1.020 | 0.950 | 0.624 | 1.095 |
| MACE small | 2.674 | 1.440 | 0.643 | 0.859 |
| Small + coordination, fixed | 0.867 | 1.272 | 0.540 | 1.927 |
| Small + coordination, query | 0.514 | 1.027 | 0.512 | 1.905 |
| MPA | 1.297 | 0.846 | 0.370 | 0.938 |
| MPA + radial, fixed | 0.281 | 1.059 | 0.380 | 1.123 |
| MPA + coordination, query | 0.374 | 0.709 | 0.454 | 1.065 |
| Mix, fixed | 0.433 | 0.436 | 0.163 | 0.894 |
| Mix, query | 0.519 | 0.415 | 0.104 | 0.886 |

The simple mix is interesting for relative energies. All four reference
product gaps were positive. Getting all signs right on such a panel
is a weak test. Querying disagreement improved some errors while
worsening others. For example, 68 of 225 subsets gave a lower two-Si
gap error than the queried small coordination fit, versus 205 of 225
for the queried DFTB coordination fit. Neither selection rule wins
consistently. These are dependent subsets, not independent trials.

## Does a better energy gap recover the mechanism?

On the original exchange path, small MACE assigned only 7.65 eV to
the 42 fs configuration relative to launch, versus 11.50 eV for PW PBE.
The fixed coordination fit raised that prediction to 11.32 eV.
In free evolution its carbon turned back at 2.53 Å above the median
sheet, earlier than the archived PBE carbon at 3.35 Å. It failed to
exchange. Both frozen MACE models reached the electronic image guard
on all four prescribed launches. These censored records cannot establish
ejection. The underestimation of displacement energy is consistent with
[softening reported on other benchmarks](https://www.nature.com/articles/s41524-024-01500-6).
The matched calculations here are specific to these materials and models.

At 42 fs on the C32 launch the carbon still carried 2.74 eV of kinetic
energy in small MACE, 1.94 in MPA and 0.64 in the old PBE path. The
other nuclei had gained 1.73, 2.28 and 3.16 eV, respectively.
On the distant pair the corresponding carbon values were 2.85, 2.29
and 0.40 eV. Energy conservation can coexist with very different
partitioning between the struck atom, sheet motion and stored bond
energy. These path comparisons use 0.5 fs MACE and 1 fs archived PBE.
They do not isolate an integration error.

A separate intervention took a force law A, subtracted the energy of
the system without the struck atom under A, and added the energy of
the same remaining atoms under B. This keeps the direct force on the
struck atom equal to A at identical coordinates. In the disputed C30
case DFTB with the GFN1 background retained bond damage. The reciprocal
combination showed a late exchange but failed the first hold. The first
combination also inverted buckling in the unforced control. The
intervention implicates the environment of the collision but fails
as an alternative physical Hamiltonian.

### Ask for new labels where the correction acts

Let the two fixed coordination fits drive the distant-pair trajectories.
For each, search 1–160 fs for the largest norm of the fitted force
change on C32 and Si31 together. Request a **fresh** 2 × 2 PW PBE
label there and at 42 fs. Compare the original and corrected forces
at those exact positions. The last column tests the fixed, single-weight
combination of DFTB and MPA on those same four geometry queries.

| Source of geometry | Time (fs) | Original error | After fit | Cosine with needed correction | Mix error |
|---|---:|---:|---:|---:|---:|
| DFTB + fit | 42 | 2.169 | 0.757 | +0.937 | 1.855 |
| DFTB + fit | 111 | 3.782 | 3.429 | +0.938 | 1.166 |
| Small + fit | 42 | 3.412 | 4.660 | −0.811 | 0.627 |
| Small + fit | 23 | 3.440 | 7.790 | −0.188 | 1.365 |

Errors are norms of the six Cartesian components in eV/Å. In the DFTB
case at 111 fs the direction was helpful but the best length along it
was only 0.528 times the learned correction. For small MACE the direction
itself was wrong. Better fitting of the archived route can hide a failure
on the geometry the model actually visits. The mix lowered the mean
error to 1.25 eV/Å from 2.31 for straight DFTB and 2.85 for MPA at
these query points. It did not beat DFTB at every point. These are four
targeted tests on a single layout. None of these labels entered a fit.

The unforced controls matter even on short trajectories. On the distant
pair unmodified DFTB had two exchange holds and a matching relaxed
product. DFTB with the coordination fit produced apparent persistent
damage but also inverted buckling in its first control window. Small MACE
with the fit produced persistent buckling inversion under impact, with
a stable control. On the shared-carbon trajectory the DFTB solver stopped
after its last 160 fs checkpoint. Repeating from that checkpoint with
solver logging exposed SCC failures at steps 173 and 167 for the original
and fitted versions. Both remain unresolved despite early separation.
A successful scheduler exit alone would have missed both failures.

## Independent reaction tests at 80 keV

Use the [previous PBE study](history/quantum_validation.md) at 1.42 Å
with a 20 Å cell, 1 fs Verlet steps, 16 fs holds ending at 160 and
when required 320 fs, 0.1 eV energy guard and relaxation to 0.02 eV/Å.
Reproduce the exact impulses from seed 20261218. Test one selected
isolated exchange (C32, 15.517 eV, bin 2, replicate 8) and the three
draws for the opposite pair (Si sites 31 and 34, C atom 33, replicate 0).
Both targets are carbon **site 32**. The saved arrays store the Si atoms
first, so the struck atom index is 32 in the isolated sheet and 33 in
the pair. The launch keys and archived PBE trajectories agree.
Both preparations have an unforced control for every model. Use
`RecoilStudy.verify_control` and `verify` unchanged. A failed control
prevents credit even if an impact appears to pass. The PBE comparison
uses the older Γ/DZP dynamics and is itself uncertain.

| Method | Isolated | Ring 7.978 eV | Ring 14.522 eV | Ring 15.424 eV | Agreements |
|---|---|---|---|---|---:|
| Archived PBE | Exchange | Return | Return | Damage | — |
| DFTB | Exchange | Return | Damage | Damage | 3/4 |
| DFTB + coordination | Control failed | Return | Damage | Unresolved | 1/4 |
| MACE small | Unresolved | Unresolved | Unresolved | Unresolved | 0/4 |
| Small + coordination | Damage | Unresolved | Unresolved | Damage | 1/4 |
| Fixed DFTB + MPA mix | Unresolved | Return | Unresolved | Unresolved | 1/4 |

The earlier GFN1 comparison on these inputs at 0.5 fs gave exchange,
return, unresolved and damage respectively. The isolated event was
selected using GFN1, so it cannot measure that model's recall.
[Costs](#reproduction) include both controls. These four selected
trials do not estimate a success fraction in nature.

The mixed model was tested after the static screen. Its weight was
frozen before the dynamics. Both controls passed. In the isolated case
the carbon reached the image guard, leaving the exchange unresolved.
In the middle ring shot the first and second holds disagreed.
In the last shot the apparent bond loss disappeared on relaxation.

At 42 fs on the isolated shot the PBE carbon retained 0.448 eV of
kinetic energy. The other atoms held 3.480 eV. For the same initial
conditions DFTB gave 0.899 and 4.831 eV, small MACE gave 3.594 and
2.381 eV and the mix gave 1.289 and 3.245 eV. The mix reduced the
discrepancy in energy stored in the rest of the sheet while increasing
the discrepancy in the struck atom's kinetic energy relative to DFTB.
All three used the same 1 fs integrator in this comparison.

### How did the mix miss the exchange?

At every 1 fs step through 64 fs, evaluate both DFTB and MPA on
the **same archived PBE coordinates**. Integrate the discrepancy in
normal force on the struck carbon using the same half weights at the
two ends as velocity Verlet. Divide by the carbon mass. Compare with
the actual velocity error under free evolution. Denote the resulting
linear operation by I, the mixed force by F, its trajectory by x, and
the archived force and trajectory by G and y. The initial velocities
are identical, so the following split is exact to integration roundoff.

```
v_mix − v_PBE = I[F(y) − G(y)] + I[F(x) − F(y)]
                 same nuclei       changed coordinates
```

| Shot at 64 fs | PBE normal velocity | DFTB error on PBE path | Mix error on PBE path | Mix from changed coordinates | Total mix error |
|---|---:|---:|---:|---:|---:|
| Isolated | −0.01870 | −0.02617 | +0.00369 | +0.05120 | +0.05489 |
| Ring 7.978 eV | −0.00302 | +0.00212 | +0.01350 | −0.03549 | −0.02200 |
| Ring 14.522 eV | +0.01637 | −0.04175 | −0.00540 | −0.03015 | −0.03555 |
| Ring 15.424 eV | −0.06457 | −0.03085 | +0.00278 | +0.06916 | +0.07195 |

Values are in Å/fs. Positive velocity is outgoing. On the isolated
shot the archived C had already turned back. Integrating the mixed
forces on that path would also predict a returning atom. Under its own
forces it was still departing at +0.03619 Å/fs. Even the **cumulative**
normal impulse along a reference trajectory can look right while the
model misses a return. Cancellation over time matters. The mix error
at fixed nuclei on this shot was +0.00892 Å/fs at 42 fs. The choice
of archived path defines this decomposition. The archived Γ trajectory
is a comparator with known basis and sampling errors.

### Which coordinates matter?

Recalculate the mixed force for two more geometries at each step.
First place the freely evolved carbon on the archived sheet. Then
place the archived carbon on the freely evolved sheet. This adds 520
force evaluations across the four shots. The minimum distance from
the carbon to another atom stayed above 1.30 Å. These are probes of
the force law at fixed positions. No swapped trajectory is propagated.

Measure each displacement's contribution by averaging the result of
changing it first and changing it last. This allocates half of any
nonadditive term to each group. Their sum must equal the changed
coordinates term above. Also report the interaction itself, equal to
the joint change minus the two changes made separately from the
archived coordinates. All entries use Å/fs at 64 fs.

| Shot | Carbon share | Other atoms' share | Interaction already split between them |
|---|---:|---:|---:|
| Isolated | +0.03392 | +0.01728 | −0.00625 |
| Ring 7.978 eV | −0.01759 | −0.01790 | +0.03516 |
| Ring 14.522 eV | −0.02113 | −0.00902 | +0.05635 |
| Ring 15.424 eV | +0.04746 | +0.02170 | −0.00101 |

![Struck carbon normal velocity and contributions from both groups of atoms](electronic-momentum.png)

On the isolated shot the other atoms account for 34% of the
coordinate contribution under this symmetric split. On the 14.522 eV
ring shot, moving just the carbon gives −0.04930 and moving just the
sheet gives −0.03720. Together the effect is only −0.03015. The
interaction term even reverses the sign of the effect of moving the
carbon if the sheet is moved first. At 42 fs the interaction on that
same shot was only −0.00175. A height-only correction has no
input describing the changed geometry of the other atoms. These are
properties of the candidate force law. The next test checks whether
independent electronic calculations also find a coupling.

### Can the force providers reproduce the coupling?

Use the 64 fs coordinates of the isolated and 14.522 eV shots, chosen
after seeing the different sizes of the interaction terms above.
Request eight new, direct 2 × 2 PW PBE calculations at precisely the
same geometries. The tested models receive no further updates. At
the isolated geometry, moving just the sheet changes the nearest Si–C
distance from 2.31 Å to 2.98 Å. In the pair it changes from 1.68 Å
to 1.91 Å. The return probes distinct parts of the Si–C interaction.

Call the archived positions 0 and the freely evolved mix positions 1.
Write E with the carbon choice first and the sheet choice second.
Evaluate E11 − E10 − E01 + E00. Arbitrary additive carbon-only or
sheet-only energies cancel, leaving a direct test of how the energy
of moving the carbon depends on its surroundings. Apply the same
contrast to the normal force. This is an instantaneous force in
eV/Å. The preceding table integrated over 64 fs and used the mix only.

The [eight geometries and calculated values](../examples/electronic_interactions.npz)
can be used with the same calculator interface. The isolated shot comes first,
followed by the pair. Here `frame` indexes 00, 10, 01, 11.
Every row has the same `time_fs`. The 10 and 01 geometries are
deliberate swaps and carry no sampling probability.

```python
import numpy as np

with np.load("examples/electronic_interactions.npz", allow_pickle=False) as data:
    pairs = dict(data)
for model in ("reference", "gfn1", "dftb", "mpa"):
    energy = pairs[model + "_energy_eV"]
    print(model, energy.reshape(2, 4) @ [1, -1, -1, 1])
# To evaluate a new calculator, use energy, forces = evaluate(pairs, make_calculator).
```

| Model | Isolated ΔΔE (eV) | Pair ΔΔE (eV) | Isolated ΔΔFz (eV/Å) | Pair ΔΔFz (eV/Å) | Mean C vector error (eV/Å) |
|---|---:|---:|---:|---:|---:|
| PW PBE | -1.488 | 0.652 | -0.275 | 5.564 | 0.000 |
| GFN1 | -2.211 | 0.423 | -0.769 | 5.878 | 0.766 |
| GFN2 | -1.988 | 0.439 | -0.815 | 7.159 | 0.434 |
| DFTB | -2.474 | 0.542 | -1.226 | 4.677 | 0.929 |
| DFTB electronic update | -2.400 | 0.528 | -1.132 | 4.594 | 0.829 |
| DFTB + coordination | -2.279 | 0.095 | 0.967 | 3.371 | 0.858 |
| Small MACE | -1.736 | 0.982 | -1.791 | 1.385 | 0.923 |
| Small + coordination | -0.995 | 0.287 | -0.343 | 3.144 | 0.875 |
| MPA | -0.804 | 0.635 | -0.753 | 4.073 | 0.569 |
| Fixed mix | -1.582 | 0.592 | -0.973 | 4.354 | 0.459 |

The table uses the six **fixed** training labels for every fitted
entry. The last column averages the carbon force-vector errors over
all eight points. GFN2 had the lowest value here despite its poorer
result on the two earlier Si paths. These deliberately difficult
cases can falsify a hypothesis. They cannot rank general accuracy.

The mix recovered both interaction energies within 0.10 eV. Yet at
the archived carbon position on the isolated sheet it predicted that
changing only the remaining atoms would **lower** the energy by
0.601 eV. PW PBE raised it by 0.413 eV. DFTB gave +0.172 eV and MPA
−1.274 eV. Even with that error, moving just the carbon on the
archived sheet cost 2.332 eV in the mix and 2.297 eV in PW PBE.
The same sheet comparison on the pair was −1.234 eV in the mix
and −0.835 eV in PW PBE.

This identifies a missing constraint for training. Fit the sheet
rearrangement at fixed carbon as well as the carbon separation at
fixed sheet and the coupling. A model can get the last two right
while misordering the first. There is no proof that correcting one
of these terms alone would reverse a dynamical outcome. A single
64 fs point cannot give an integrated impulse or a cross section.

All eight primary spin-paired calculations converged with the original
protocol, taking 1,840 s in the eight-rank solves. All are marked
`w2450` in `pw_solver`. No substitute results enter the table.

Repeat the four isolated solves with Pulay density mixing and time
reversal enabled, holding the plane-wave cutoff, meshes, temperatures,
spin pairing and electronic convergence thresholds fixed. All four
repeats converged. The maximum energy difference was 0.00000171 eV.
Two repeat calculations exceeded the 0.02 eV/Å component tolerance
set for accepting a substitute. The largest discrepancy was 0.04086
eV/Å. Force component RMS differences ranged from 0.00192 to 0.00569
eV/Å, comparable in size to some residual errors in the numerical
mesh correction. Across the four points the energy contrast changed
by −0.00000058 eV and the normal force contrast by −0.00149 eV/Å.
The energy reversal survived this check. Spin polarization and larger
cells remain untested on these eight points.

## What survives physical weighting?

Reuse the [60 keV thermal design](history/quantum_validation.md#thermal-challenge-at-60-kev).
Sample two of the eight archived preparations in each velocity stratum
without replacement with NumPy seed 672192. These are indices 0, 7, 13,
15, 20, 22, 26, 30. Give each the same three independent conditional
impulses as before. All models passed all eight controls. The identical
300 K harmonic inputs come from GFN1, so these tests probe preparation
transfer. They do not sample equilibrium under each provider. Use the
original +z beam, moving-nucleus law, 75° cutoff and 0.5 fs integration.

Weight an outcome by the stratum probability times the integrated angular
cross section at the actual velocity, divided by two phases. Group the
three angular draws within each phase when computing standard errors.
Counts are exchange, damage, return and unresolved, in that order.
The entries are contributions in barns per targeted C32. Values after
± are sampling standard errors estimated from **two** phases per stratum.

| Model | Counts | Exchange | Damage | Unresolved |
|---|---|---:|---:|---:|
| GFN1 | 0 / 0 / 13 / 11 | 0 observed | 0 observed | 0.715 ± 0.379 |
| DFTB | 3 / 2 / 13 / 6 | 0.00725 ± 0.00656 | 0.150 ± 0.144 | 0.558 ± 0.235 |
| MACE small | 0 / 2 / 3 / 19 | 0 observed | 2.249 ± 2.110 | 146.31 ± 117.37 |

For comparison with zero counts, take simultaneous 95% binomial limits,
spending 0.05 over three models, twelve cells and fourteen one-sided tails
per cell. Apply the earlier conservative bounds on angular mass at allowed
velocities. For DFTB the verified exchange interval spans about
0.0000007–272.63 barns. Including all unresolved mass raises the upper
bound to 272.64. For GFN1 and small MACE the corresponding intervals
including unresolved hits are 0–272.64 and 0–275.36 barns. These
intentionally conservative limits cover sampling within the chosen
design, excluding uncertainty in the electronic model and preparation.
In particular the zero counts do not establish absence of exchange.
The archived 96-shot GFN1 census is a different estimate.

In a **separate** mechanism check outside those sums, DFTB verified
both rare GFN1 exchanges on thermal phases 24 and 27. Small MACE hit
the image guard twice. Both providers passed both controls. The
earlier PBE control failed on phase 27. These hits are useful targets
for future quantum calculations, not independently measured exchanges.

### Experimental constraints

[Susi et al.](https://arxiv.org/abs/1407.4274) observed 38 lattice
jumps at 60 keV. Their dose convention gives 0.389 barn with a 95%
interval of 0.244–0.629. Excluding the three highest doses gave
0.613 barn (0.423–0.893) in the same paper. Counting all three
competing carbon exposures
in the [previous same-data analysis](history/quantum_validation.md#independent-dose-check)
gives 0.1313 barn (0.0929–0.1762) under the capped convention.
All three estimates use the same underlying study. The verified DFTB
contribution is below all three. Even before sampling uncertainty, its
unknown mass could bridge the gap to either full-sample estimate.
Beam targeting, endpoint detection, selection and different thermal
states limit this comparison. [Tripathi et al.](https://arxiv.org/abs/1712.08755)
provide additional isolated-impurity evidence at 55 and 60 keV.
Their fitted thresholds already inform the separate literature backend.
No experimental rate, threshold or chosen event outcome was fitted here.

The same [microscopy study](https://arxiv.org/pdf/1407.4274#page=8)
found eight threefold-to-fourfold Si changes and estimated 0.08 barn.
Both DFTB damage records here lost the 32–33 carbon bond with no
ejection. Small MACE gave one bond damage record and one ejection.
These labels cannot establish the microscope's coordination change
or the much later recovery by carbon addition. Comparing the summed
damage estimates directly to 0.08 barn would conflate distinct events.
[Observed Si cluster transformations](https://arxiv.org/abs/1710.09416)
do not supply absolute per-neighbor cross sections for these layouts.

## Decision for AtomFab Gym

Changing only the electronic force provider changes both the
unforced stability and the reaction under the same initial impulse.
At fixed nuclei, the errors in the energy of separation are already
present before there is an integrator, verifier or event sampler.
Electronic reliability is a demonstrated bottleneck. Other limitations
remain, including preparation, electronic boundaries, grid convergence,
observation time and the microscope's observation process.

Use the sampling correction to **propose reference labels**, retaining
direct plane-wave checks on new layouts. Keep the spin-sensitive points
separate. Retain the original event libraries and all existing acceleration
methods with their current scope. None of these alternative force providers
has earned a new rate table.

For a further fit, reserve independent preparations before inspecting
the labels. Extend the two swap tests to new impact directions and
local arrangements from paths that return or reconstruct. Compare spin-resolved energy differences
and the forces that favor either arrangement, including checks for
multiple self-consistent solutions. This directly tests whether the
model distinguishes competing bonds at fixed separation. Require
stable unforced controls, improved branching on new layouts and an
independently dose-weighted test with small unknown mass before
adopting any correction. The current results establish none of those
conditions jointly.

## Reproduction

The 32-frame benchmark uses SHA-256
`c211300441120a4e13ef66680dc5836a6b380bab6a182188447575250e0ba1c0`.
The eight-row interaction panel uses
`9e1fa62f43662a6405879d7881903dd0e1cf2ab17364d0b029a8922d1ea13e59`.
With tblite 0.8.0 in this environment, fresh calculators reproduced
all 40 recorded GFN1 energies and force arrays exactly. Reusing a
calculator across geometries gave up to 0.0004045 eV/Å component
difference even with API caching disabled. Keep restart history
explicit when testing a new electronic method.

* The common fixed six-label set took 677 s summed over eight-rank
  plane-wave calls (1.50 rank-hours in the calls). The queried
  six took 640 s (1.42 rank-hours). Ranking all 14 isolated structures
  with the three cheap providers took 31.6 s in the calls. The fixed
  and queried electronic fits incurred a further 38.1 and 34.7 s
  respectively for the centered Hamiltonian differences and zero check.
  Training labels are shared across methods. The complete 32-frame
  plane-wave panel took 4,316 s inside the eight-rank solves.
* For the twelve non-isolated Γ-to-2 × 2 checks the composite calculation
  took 1,159 s across all three terms versus 1,708 s for direct PW at
  2 × 2 on the same eight-rank allocation. The smaller numerical error
  is relative to using Γ alone. Direct dense sampling is still the
  numerical target.
* The independent reaction panel uses the same six calculations
  (four irradiations and two controls), the same 320 fs ceiling per
  calculation and at most 150 relaxation steps. Total seconds in the
  workers were 866 for DFTB, 792 for fitted DFTB, 524 for small MACE,
  685 for fitted small MACE and 2,780 for the fixed mix. As a
  retrospective equal-time check, allocate 1,000 worker-seconds per
  method. Run both controls first, then the isolated event, then the
  ring in increasing energy order. All four single-provider methods
  fit. Only the controls fit for the mix (973 s). Early unresolved
  outcomes can cost less.
  On the separate 60 keV panel including two extra rare-event probes
  and their controls, DFTB took 9,495 s and MACE small 7,422 s.
  These are sums of one-thread calls, excluding cluster queues and
  prior archive acquisition. A fixed label and trajectory budget does
  not equalize runtime on heterogeneous nodes.

The entire study used 63.53 allocated CPU-hours across 237 Slurm
tasks, including failures, timeouts, retries and regression runs. The
260 matched and 520 crossed force pairs together took 0.74 of those
hours. Slurm includes any unused allocated hardware threads. These
totals exclude earlier archive preparation, external model training
and local setup and analysis. The full Python suite passed 498 tests
in 217.54 s with 76 warnings.

The local evidence bundle `electrons-evNV6eVx-full.tar.gz` contains the stage
designs, inputs, convergence logs, numerical checks, Hamiltonian
perturbations, trace data, verifier outputs, software versions and
scheduler accounting. Original Slater–Koster tables and model weights
are not redistributed. The matsci parameters are by J. Frenzel,
A. F. Oliveira, N. Jardillier, T. Heine and G. Seifert,
*Semi-relativistic, self-consistent charge Slater–Koster tables for
density-functional based tight-binding (DFTB) for materials science
simulations*, TU Dresden, 2004–2009. See the [parameter references
and license](https://github.com/dftbparams/matsci/tree/57016b4363fd6180f6edff662e5fbaa95276b4bd).
