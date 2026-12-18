# Which transition rates can I use?

For general structure construction use the synthetic benchmark. For a physical question choose a preparation, a beam and a first event you can observe. **No available measurement establishes a transferable rate for interacting silicon.** The current evidence supports a conditional model of one substitutional Si and limited tests on specific pairs.

## One Gymnasium interface

Use `gym.make("atomfab_gym/Fabrication-v0", design=..., settings=..., backend=...)`. All three backends accept the same packed Si slot, neighbor slot and level 1–3. Use `legal_actions(obs)` to select from the current action mask. Site occupancy, targets, protected sites, persistent atom IDs, neighbors and remaining action and exposure budgets have the same layout. The clock, reward, extra observations and valid preparations depend on the backend.

| Choice | Scope and stopping rule |
|---|---|
| `fast`, `hybrid` | Original training and hackathon laws, including their existing rewards, masks and seeds. The hybrid check tests a proposed swap. Neither supplies a physical dose or time. |
| `irradiation` | One intact Si, ideal 1.42 Å lattice, 300 K carbon-12 approximation, 55–60 keV. The endpoints constrain the fit. Intermediate energies are model predictions. |
| `irradiation` with `recoil=bank` | Exact registered coordinates, atom order, energy and cutoff of a controlled [quantum library](history/quantum_events.md). Unknown hits censor the episode. Only verified returns permit continued irradiation of the same basin. |
| `irradiation` with `recoil=RecoilModel(...)` | Explicit [impact dynamics](history/irradiation.md). Estimate outcomes by independent trials. There is no analytic response table. |
| `irradiation` with `measurements=table` | One registered preparation and one of its measured foci. A single command per reset. No transfer to a new geometry, beam or exposure history. |

The original `FabricationEnv` and `IrradiationEnv` constructors and `Irradiation-v0` ID remain available. Pass `render_mode="ansi"` or `"rgb_array"` and call `env.render()` to inspect the site map. After a censored or damaging irradiation, the map shows the last intact structure.

Irradiation uses +z incidence, a stationary probe, physical positions in Å and a binary intact-completion reward. It debits the requested level and reports the actual `delivered_s` before blanking. This excludes imaging and instrument overhead. The synthetic `site_rates` table and sensitive-site penalties have no physical interpretation here.

```python
from importlib.resources import files
import gymnasium as gym
from atomfab_gym import StructureDesign, encode_action
from atomfab_gym.simulation.quantum_events import EventLibrary

design = StructureDesign("one hop", 4, 3, initial=(31,), target=(32,))
bank = EventLibrary.load(files("atomfab_gym.data").joinpath("recoil_80keV_xtb_single.json"))
with gym.make("atomfab_gym/Fabrication-v0", design=design, manual=True,
              backend="irradiation", beam_keV=80., recoil=bank) as env:
    obs, info = env.reset(seed=971, options={"positions_A": bank.positions})
    a = encode_action(0, obs["neighbors"][31].tolist().index(32), 1)
    report = env.unwrapped.rate_report(a, alpha=.05)
    print(info["model"], info["library_sha256"], report["rates_s"])
    print(report["probabilities"], report["uncertainty"])
    obs, reward, terminated, truncated, info = env.step(a)
```

### Interpreting a report

Check `info["outcome_status"]` after each irradiation. A `classified` result can include a miss. An `unresolved` hit stops the episode at the last accepted geometry. An `unsupported` command has no measured coverage and consumes no dose. An `invalid` command violates the action constraints. For batched Gymnasium results, always filter `info["damage"]` with `info["damage_known"]` before computing a damage frequency. Stacking nullable values can turn an unknown into a Boolean false. Report unknown counts alongside the classified denominator.

For constant cause-specific rates $r_i$ per second, total $R$ and requested dwell $t$, the first-event probabilities are $P_0=\exp(-Rt)$ and $P_i=r_i(1-\exp(-Rt))/R$. At zero hazard the command is a miss. Physical clocks include off-target channels even at protected sites. Changing the intended Si at a shared carbon only relabels a recorded exchange.

* `probabilities` describes the clock that actually runs. A zero count can yield zero empirical probability and a substantial upper limit. A censored hit has `damage=None` and leaves the last intact observation. Keep such trials in the denominator.
* `uncertainty` is absent (`None`) for the isolated fit. The two fitted thresholds lack a joint sampling law. The studies below constrain different observables, so combining their intervals into a universal confidence band would be misleading.
* For a library, `unmeasured_s` and `unresolved_sampled_s` are rates in s⁻¹. The [cell bounds](history/quantum_events.md#fixed-designs-and-uncertainty) split α across intended exchange, other exchange, inversion, damage and return. Subtracting the return limits from the retained collision rate bounds $R$. Unknown collisions can be returns or any change.
* For measured counts, every unresolved mark is a detected change with unknown identity. The total includes it exactly once. The cause intervals allow every allocation of those marks.
* For either set of simultaneous rate limits, bound $P_i=r_i\int_0^t\exp(-Rs)ds$ using the lower cause and upper total for the minimum. Use the upper cause and the larger of that cause and the lower total for the maximum. Exponentiate the total limits in reverse order for the miss. These conservative limits are for **one prespecified command**. They need not sum to one. They exclude systematic errors in beam calibration, classification, unmodeled mechanisms, force laws and preparation. Repeated simulated episodes add no measurements.

All site environments measure matching distance in hops through editable sites. An unintended irradiation exchange can land on a protected site even when the commanded focus was legal. The episode then terminates with the actual product and cost. Read `info["distance_defined"]` before using irradiation distance. Defined irradiation distances use floating-point hop counts so a batch can also contain unknown values. A silicon atom on a protected site has no legal route, so distance is `None` (possibly NaN in a vector batch). The violation alone does not establish physical damage.

## Sensitivity of a one-hop fabrication attempt

Run `python examples/irradiation_validation.py --isolated 0 --sensitivity`. Keep the beam centered on C32 next to Si31 until the first event or 30 s of cumulative dwell, equivalent under renewal to ten three-second requests stopping on any change. No agent or new force calculation is involved. The baseline uses 35 pA and the 2.982 Å effective Gaussian FWHM implied by the published target-area average.

| Energy | Intended / other exchange / knock-on rates (s⁻¹) | Intended by 30 s | Other by 30 s | Damage by 30 s | Mean live s |
|---|---|---:|---:|---:|---:|
| 55 keV | 0.005621 / 0.001705 / 0.0000489 | 15.13% | 4.59% | 0.132% | 26.91 |
| 60 keV | 0.08295 / 0.02515 / 0.002542 | 72.26% | 21.91% | 2.214% | 8.71 |

The following ranges vary one input at a time. The ±10% and ±0.1 eV changes are sensitivity probes, with no assumed frequency distribution.

| Input | 55 keV intended | 60 keV intended | 60 keV damage |
|---|---:|---:|---:|
| Current 25–45 pA | 11.14–18.87% | 67.97–73.92% | 2.08–2.27% |
| Effective FWHM ±10% | 12.64–18.42% | 65.31–79.86% | 2.18–2.24% |
| Longitudinal velocity variance ±10% | 9.71–21.51% | 70.06–73.10% | 1.53–2.98% |
| Exchange threshold ±0.1 eV | 11.35–19.83% | 69.23–74.12% | 1.81–2.68% |
| Loss threshold ±0.1 eV | 15.08–15.16% | 71.63–72.72% | 1.61–3.03% |

**First measure the spatial dose and event denominator.** At 60 keV the width dominates the intended fraction over these perturbations. Interpreting the reported approximate diameter as a 1.1 Å Gaussian FWHM instead would predict 97.7% intended with 1.60 s mean live time. That interpretation changes both peak intensity and spill and lacks independent calibration. At 55 keV the thermal tail and lower threshold dominate. Damage is especially sensitive to the upper threshold and thermal variance. Using both DFT thresholds instead of the fit gives only 1.78% intended at 60 keV.

[Tripathi et al.](https://doi.org/10.1021/acs.nanolett.8b02406) supplied the threshold fit. Their timing histograms give conditional estimates of 0.0274 [0.0223, 0.0330] and 0.298 [0.254, 0.345] effective barns at 55 and 60 keV under the [one-carbon assumptions](history/differential_calibration.md#transfer-between-energies-and-reaction-channels). The text, timing bins and exposure protocols differ. [Susi et al., Table I](https://arxiv.org/pdf/1407.4274#page=20) give 38 jumps. Dividing by 97.11, 289.44373 or 327.17213 units of 10⁸ electrons/Å² yields 0.391, 0.131 and 0.116 barn depending on whether one counts the jumping neighbor alone or all three with capped or raw exposure fractions. Holding the modeled loss hazard fixed, these alternatives give **72.49%, 49.95% and 46.57%** intended at 60 keV. The [three-site intervals and split check](history/quantum_validation.md#independent-dose-check) also challenge stationarity. None of these substitutions changes the installed clock.

## Does local coordination suffice?

At 80 keV, compare the original matched 20 Å [C32 calculations](history/quantum_validation.md#prospective-paired-calculations). Si31 alone and Si31 with Si34 opposite it in a ring both give C32 one Si neighbor. Si31 and Si33 share C32. Adding Si19 gives three owners. Reuse each center-of-momentum direction on both preparations and compare the five recorded outcomes. Count a disagreement only when both labels are resolved. These are conditional **mechanism differences**, which can cancel when integrated into rates.

| GFN1-xTB comparison | Definite disagreements by angular band | Pairs with an unknown by band | Assignment range (barn) | Simultaneous 95% limits (barn) |
|---|---|---|---:|---:|
| Isolated vs opposite | 1, 2, 1 | 1, 9, 11 | 14.98–46.69 | 0.09–111.14 |
| Isolated vs shared | 2, 1, 0 | 8, 11, 12 | 23.26–133.45 | 0.42–154.20 |
| Opposite vs shared | 1, 1, 0 | 8, 10, 12 | 12.68–120.77 | 0.009–152.69 |
| Shared vs three owners | 1, 0, 0 | 11, 12, 12 | 10.58–154.62 | 0.007–154.62 |

Each band has 12 paired draws. Multiply definite and possible fractions by the corresponding C32 scattering masses (127.0, 25.18, 2.45 barn rounded). For simultaneous limits replace the fractions by one-sided Clopper–Pearson endpoints with tail 0.05/(2 methods × 6 pairs × 3 bands × 2 tails). The original PBE audit has one draw per band, two unknown pairs per comparison and **no** definite disagreement, giving 0–154.53 barn. The [wider slabs](history/quantum_validation.md#was-the-grid-censoring-real-damage) reveal escape but do not constitute new random draws.

A single owner count cannot reproduce the GFN1 trajectories. Even the sign of the [damage rate contrast](history/differential_calibration.md) remains uncertain. Use geometry to index experiments. Neither independent per-owner rates, equal splitting, nor a universal pair factor is supported. The historical `hybrid_interacting_si_v1` scenario factors remain confined to sensitivity studies. [Cluster observations](https://arxiv.org/abs/1710.09416) show reconstruction and Si loss. [On-site motion under strain](https://www.osti.gov/servlets/purl/1876355#page=2) also cautions against pooling by graph alone. The [recording audit](history/differential_calibration.md#what-the-excluded-images-contain) found one detected Si per command. Projected coordination changes cannot supply a pair loss rate.

### Which missing outcomes matter?

The bundled 80 keV pilots use different preparations from the paired audit above. For a 1 ms, 35 pA, 1.1 Å FWHM focus on C32, compare the unresolved contributions to `rate_report`. The following damage ranges assign none or all of the empirical unresolved probability to damage. The last column also allows sampling uncertainty.

| Library | Unsampled s⁻¹ | Sampled but unknown s⁻¹ | Damage assignment | 95% conditional limits |
|---|---:|---:|---:|---:|
| GFN1 single | 6.54 | 181.84 | 0–17.08% | 0–22.35% |
| GFN1 shared | 10.84 | 76.84 | 6.33–14.45% | 0.0014–22.67% |
| GFN1 shared, wider slab | 10.84 | 72.93 | 6.69–14.45% | 0.0019–22.67% |
| DFTB shared | 10.84 | 130.00 | 1.41–14.45% | 0.0007–22.67% |

DFTB single fails its zero-impulse control. The narrow spot is limited mainly by classification. At 2.982 Å FWHM the GFN1 shared library instead leaves 197.07 s⁻¹ unsampled and 10.46 s⁻¹ sampled but unresolved. Better verification at C32 cannot resolve the missing beam tails. Neither the [selected PBE exchange](history/quantum_validation.md#a-targeted-first-principles-check) nor a prescribed successful impulse supplies a random event frequency. The [thermal study](history/quantum_validation.md#thermal-challenge-at-60-kev) and [provider contrasts](history/differential_calibration.md#do-electronic-errors-actually-cancel) do not validate a correction from these cold calculations to 55–60 keV.

## Smallest measurement that changes a decision

**Start with one 60 keV focus, C32, on a shared carbon and a matched isolated reference.** Use the same threefold preparation of Si31, then add Si33. A single shared-carbon acquisition measures which Si moved, including both owner branches. It avoids the need to infer their allocation from separate fits. Add Si31 with Si34 opposite for the smallest three-arm test of a more distant interaction. There is no need to scan a beam grid to estimate these particular command rates.

1. Record preparation and acquisition IDs, isotope, substrate, temperature, buckling, strain, registered sites, +z alignment, energy, current, measured point-spread function, drift and focus. Interleave fresh preparations. Match imaging schedules and run blinded imaging-only and known-structure controls. Measure beam tails on all competing nuclei for any later cross-section claim.
2. Prespecify the aggregate **live seconds at risk** per focus. After each first structural change blank the beam and reprepare. Sum exposure only up to that change or independent censoring, including all no-change intervals. Exclude dead time. Record onset, branch identity and a delayed confirmation image. Keep carbon and Si loss, inversion, rebonding, healing and ambiguous frames distinct in the source ledger. An unobserved onset, imaging-induced motion or a five-second endpoint with possible reversals needs a separate observation model.
3. Compare early and late dwell hazards, fresh versus repeated starts, acquisition blocks and drift strata. Reserve independent acquisitions for validation of predicted waiting times and cause frequencies. If missed changes, contamination, history, nonstationarity or clustered counts remain consequential, withhold the constant-rate table. A second energy, reversed buckling, different focus, vacancy or successor requires its own test. Repeat at 55 keV only for an energy-transfer claim.

### Observation budget

Choose the endpoint before acquisition. There is no universal minimum without a detection threshold and power target. For the primary comparison use the Si31→C32 rate. Estimate a planning value $r$ per second from an independent same-protocol pilot. Use the following **fixed times**, without stopping when an event count looks favorable.

| Question | Design for 80% marginal power to detect a halving or doubling | Power for half / double |
|---|---|---|
| Shared vs isolated | $50/r$ live seconds each | 80.17% / 98.21% |
| Shared and opposite vs the same isolated reference | $66/r$ for isolated and $55/r$ for each pair | 80.09% / 98.73% |

For reproducibility, let the reference receive $q$ times the test live time and let $m$ be the expected test count under equal rates. At a true rate ratio $b$, average the two-sided [conditional Poisson test](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/poisson.test.html) over totals $N$ distributed as Poisson with mean $(q+b)m$. The test count conditional on $N$ is binomial with probability $b/(q+b)$. Reject when either inclusive tail under $b=1$ is at most $0.05/(2K)$ for $K$ comparisons. Sum through 1200 (omitted mass below 10⁻¹²). Minimize $(q+K)m$ on $q=0.5,0.6,\ldots,3$ and integer $m=1,\ldots,120$ at $b=0.5,2$. These are grid minima with perfect detection, independent stationary Poisson processes and known live time. For two comparisons equal allocations would require 180 instead of 176 total expected events under the null. Joint power is lower than marginal power. Budget controls and independent validation separately.

Reuse these observations for secondary questions. In a separate fixed-count design, 72 identified exchanges at the shared carbon give 81.0% power for a two-sided exact 5% test of 1:1 versus 2:1 owner odds. For a fixed sample of first changes with zero losses **and zero unknowns**, the one-sided 95% upper loss fraction is $1-0.05^{1/N}$, below 5% at 59 and below 1% at 299. Under fixed live time with zero losses, excluding a damage hazard of 0.001 s⁻¹ instead requires 2,996 s for one focus or 4,095 s per focus with simultaneous protection across three. Charge ambiguous changes to the adverse side. Do not apply fixed-time coverage to event-stopped samples.

## Incorporating a measurement

Keep raw images, per-interval records, validation and exclusion decisions together outside the package. Supply one versioned JSON document per preparation. Use a source identifier resolving to the audit ledger and its checksums. No existing dataset is shipped as a validated table.

| Required field | Meaning |
|---|---|
| `protocol`, `source`, `preparation` | `"measured_first_event_v1"`, ledger reference and unique preparation ID including material and history |
| `nx`, `ny`, `initial` | Registered sheet and sorted list of one or two initial Si site IDs. The 1.42 Å ideal grid is for site registration only. |
| `temperature_K`, `beam_keV`, `current_pA`, `fwhm_A`, `convergence_mrad` | Fixed protocol, stationary normal beam, transverse full width at half maximum. Retain the actual profile and instrument calibration in the ledger. |
| `max_dwell_s` | Largest validated duration of a constant hazard starting from the preparation |
| `records` | One row per measured carbon focus. Each row has `focus_site`, `live_s`, `exchanges`, `damage` and `unresolved`. |

Use integer counts. In each row `exchanges` lists **every** adjacent Si→C product as `[origin_site, carbon_site, count]`, including off-target products and observed zeros. For Si31 and Si33 the destinations are 30, 32, 44 and 22, 32, 34 respectively. Record a common loss only once in `damage`. Use `unresolved` for detected changes without a supported label, including a transition to a new unmodeled basin. Unreadable intervals with unknown event status cannot be treated as detected changes. Missing branch data are grounds to withhold that focus. The table encodes the aggregate first-change law of a command. It needs no assumption about the struck nucleus or division by a local probe area.

```python
import json
from pathlib import Path
import gymnasium as gym
from atomfab_gym import StructureDesign, legal_actions
from atomfab_gym.physics.probe import ScanningProbe
from atomfab_gym.simulation.first_events import MeasuredRates

def inspect_measurement(path, target):
    record = json.loads(Path(path).read_text())
    table = MeasuredRates(**record)
    design = StructureDesign("measurement", record["nx"], record["ny"],
                             target=target, initial=record["initial"])
    probe = ScanningProbe(current_pA=record["current_pA"], fwhm_A=record["fwhm_A"],
                          convergence_mrad=record["convergence_mrad"],
                          dwell_s_per_unit=record["max_dwell_s"] / 4)
    with gym.make("atomfab_gym/Fabrication-v0", backend="irradiation", design=design,
                  manual=True, measurements=table, beam_keV=record["beam_keV"], probe=probe) as env:
        obs, info = env.reset(seed=971)
        return info["library_sha256"], [env.unwrapped.rate_report(a) for a in legal_actions(obs)]
```

The table itself selects the preparation. Code checks site registration, branches, probe scalars, energy and dwell. It cannot authenticate the source or validate unseen physical attributes. The environment reports `calibrated=False` throughout. `info["structural_action_mask"]` describes legal commands and `obs["action_mask"]` restricts them to covered commands. Requesting an uncovered legal command raises on a rate query or truncates a step with `event="unsupported"`, zero delivered dose and unknown damage. A supported command also stops after one dwell, even on a miss, since the next history is unmeasured.

For live exposure $T$, the replay uses the observed rates $k/T$, including a separate unresolved clock. To bound a physical cause with $k$ verified and $u$ ambiguous events use the lower exact Poisson limit for $k$ and the upper limit for $k+u$, divided by $T$. For the total use all events once. Allocate α/8 per tail across three cause rates and the total. A zero count has positive upper uncertainty. Rebuild the table from the complete ledger at a prespecified analysis time. Repeated looks, changing protocols or selecting a favorable focus require a new error budget.
