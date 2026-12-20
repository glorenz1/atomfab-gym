# AtomFab Gym 0.8.0 · STEM training protocol

**Ready for RL research in simulation.** Use `atomfab_gym/STEM-v0` for control
from detector counts. The protocol identifier is `stem-2026.1`. The learning
problem is to decide when to inspect a changing specimen, where to point,
how long to irradiate, and whether to declare success or withdraw. No
agent gets a free image or a signal that an atom reached its goal.

**Transfer to a microscope remains unverified.** The most important unknowns
are the rates for interacting Si, the camera and probe response on a specific
instrument, and the specimen displacement between images. The release
supports experiments on sensitivity to those unknowns. Its scenarios carry
no measured population weights. It cannot operate a microscope.

## What counts as complete

| Release criterion | Check |
|---|---|
| A learning system can act through Gymnasium with the CPU base install | Registered environment, native and normalized actions, vector rollouts, space checks and isolated wheel run |
| Perception and control are replaceable | Reset and scan without loading registration, image interpretation or any controller. The benchmark supplies only the drawing and observations |
| Sensing changes the world and costs exposure | Pixel-clock tests, scan-induced reactions, charge and latency accounting, delayed blanking, stale image and vacancy checks |
| Uncertainty survives evaluation | Competing channels share a carbon budget. Spectator movement, unresolved events, censored delivery and damage bounds are recorded across all attempts |
| Generalization can be measured | Frozen training, validation, test and stress panels. Disjoint targets and possible one-hop starts across the first three splits for each task |
| Changes can be audited | [Regression results](validation.md), historical replays, seeded episode digests and paired measurements below |

Completion rates measure the controller. A simulator that
quietly corrects drift, masks a risky aim or announces a successful exchange
would make this benchmark easier and undermine its purpose.

## Start a rollout

Python 3.11 and `python -m pip install .` from the source tree suffice.
Use `split="train"` for learning. The example shows an acquisition and a
fixed command to illustrate the API. It does no targeting.

```python
import gymnasium as gym
from atomfab_gym import STEMEnv, stem_config

cfg = stem_config("pair", split="train")
with gym.make("atomfab_gym/STEM-v0", **cfg) as env:
    obs, _ = env.reset(seed=24)
    obs, reward, done, truncated, info = env.step(STEMEnv.command(STEMEnv.SCAN))
    if obs["operation_mask"][STEMEnv.PULSE]:
        xy = env.action_space["xy_A"].high / 2
        dwell = min(0.8, float(obs["max_pulse_s"]))
        cmd = STEMEnv.command(STEMEnv.PULSE, xy_A=xy, dwell_s=dwell)
        obs, reward, done, truncated, info = env.step(cmd)
    print(obs["budget"], info["elapsed_s"])
```

Use an independent environment and policy memory per vector slot. Seed
once, then reset without reseeding for new training episodes. For a library
requiring dense boxes, this optional adapter only converts commands.

```python
from contextlib import closing
from atomfab_gym import STEMBoxActions

def make():
    env = gym.make("atomfab_gym/STEM-v0", **stem_config("single", preview=True))
    return gym.wrappers.FlattenObservation(STEMBoxActions(env, min_dwell_s=0.01))

with closing(gym.vector.SyncVectorEnv([make, make])) as batch:
    batch.action_space.seed(352)
    obs, _ = batch.reset(seed=351)
    obs, reward, done, truncated, info = batch.step(batch.action_space.sample())
```

The first normalized component selects an operation in four equal bins
starting at −1, −0.5, 0 and 0.5 in the order below. The last bin includes
+1. The other three components span the nominal field and the chosen
positive minimum to 10 s. There is no automatic aiming or budget clipping.
The operation bins are discontinuous. Prefer the native hybrid space if
your algorithm supports it. Flattening does no count normalization.
The frame stack, count scale and site masks can be handled
separately in a policy. Do not mix incompatible observation spaces in
one vector batch.

## Public contract

[STEMEnv](../atomfab_gym/environments/stem.py) uses four commands.

| Index | Operation | Effect |
|---|---|---|
| 0 | `FINISH` | Declare the endpoint. A stale or missing image cannot earn success |
| 1 | `SCAN` | Acquire a paid image. Reactions may occur during acquisition |
| 2 | `PULSE` | Park the beam at a continuous nominal `xy_A` for requested `dwell_s` |
| 3 | `ABORT` | Withdraw without a claim |

Coordinates are in Å from the upper left, x right and y down. Images use
[row, column]. The beam is normal along +z. Incidence energy is 60 keV.
A pulse needs a new scan and a positive dwell. Use the current
`max_pulse_s` to reserve blanking delay. An in-space over-budget request
or stale pulse consumes one command with zero delivery. Malformed commands
raise. Neither the mask nor the actuator supplies the actual focus.

| Observation | Meaning in the release panels |
|---|---|
| `image`, `image_valid`, `image_age_s` | 64 × 64 int32 detector counts, validity and seconds since acquisition ended. Reset starts invalid. An image can already contain several configurations |
| `scan_frames` | Four ordered 64 × 64 count images whose sum is the image. Absent in preview |
| `target_si`, `protected` | 336 binary flags each on the nominal 12 × 7 open drawing. No current occupancy |
| `preserve_si` | Additional required site mask for the preservation task only |
| `pulse_counts`, `pulse_samples`, `pulse_trigger` | Last parked readout, zero padded to 45 entries, valid prefix length and trigger flag. No element identities or event labels |
| `budget`, `operation_mask`, `max_pulse_s` | Remaining commands and incident electrons, four admissibility flags and maximum requested pulse in seconds |

The limits are 16 commands and 16 billion incident electrons. A 512 × 512
scan split over four successive passes and binned 8 × 8 costs 4.17246 s
at 85.37 pA, about 2.223 billion incident electrons. Preview instead
uses interleaved 64 × 64 acquisition with the same integrated beam time
and charge. It loses the timing between rows and passes. Do the final
evaluation with rasters.

A parked command uses 35 pA, 0.15 s blanked settling, and 0.05 s live
blanking delay. The monitor integrates for 0.15 s every 0.22 s.
A reading more than 10% above the preceding cumulative mean requests
blanking. The count trace can be short, misleading or empty. Delivered
time includes overrun. Read `info` for delivery, expected incident electrons,
cumulative imaging and total charge, live and elapsed seconds. Unsupported
outcomes can reserve the remaining exposure without observing its tail.
Wall-clock computation, instrument time and synthetic exposure are separate.

Reward is one for a fresh, exact declaration with no loss or protected-site
violation and all required spectators continuously retained. Otherwise it
is zero. Any shaping or cost tradeoff belongs outside the dynamics.
The evaluator tracks charge on all attempts. Abort, declaration, known
damage or reconstruction and attempted continued irradiation after a
simulated loss can end the episode. The loss itself may be
hidden in a frozen vacancy image. Unresolved reactions, exits from support,
event guards and the command limit truncate. Reset on either flag. A
truncated trajectory outside the model has no validated continuation.
Do not automatically bootstrap those states as ordinary timeouts.

The [dynamics](../atomfab_gym/simulation/stem.py) integrate competing
exposures, detector counts and motion. The [perception helpers](../atomfab_gym/perception.py)
and [registration](../atomfab_gym/physics/registration.py) operate on
observed images. The [reference controller](../atomfab_gym/agents/stem.py)
is a separate diagnostic. The policy has to handle registration,
uncertain sites and possibly misleading detector transients.
`env.unwrapped.audit()` is available only after termination or truncation
for offline scoring. Never train on audit fields as policy inputs.
In-process Python wrappers do not enforce isolation from adversarial code.

## Randomization and generalization

[`stem_config`](../atomfab_gym/environments/stem_tasks.py) returns fresh
constructor arguments. Each reset selects a one-hop randomized preparation
and one of four equally weighted scenarios. The scenario persists for the
episode. The specimen can move across pixels, beam exposures and blanked
intervals. The parked beam stays where it was commanded. Each scan can
reveal changes that occurred since its first row.

| Split | Single target | Pair target | Triple target | Intended use |
|---|---|---|---|---|
| train | 124 | 125, 126 | 124, 125, 126 | Learning with static, slow, steady and changing drift |
| validation | 208 | 208, 210 | 182, 208, 210 | Checkpoint and hyperparameter selection |
| test | 185 | 184, 187 | 184, 185, 187 | Frozen comparison including changed optics, a turn and a reversal |
| stress | 180 | 179, 181 | 151, 179, 181 | Unknown chemistry, reconstruction, damage and a whole-repeat shift |

The fourth task, `preserve`, uses the pair target with its first site
occupied from the start. A departure anywhere during the trajectory fails
preservation even if the atom returns. No beam action is blocked to keep it
in place. A plain pair task can still succeed after such a return.

Each scenario binds pose, motion, optics, counting response, probe profile,
post-loss appearance and a multi-Si interaction hypothesis. For example,
the third test case has a drift change at 5 s, low collection, a core and
halo probe and return at a shared carbon. The fourth stress case moves by
one lattice repeat during 4.19–4.29 s. The first three stress cases route
the shared exchange channel to an unresolved product, reconstruction or
damage respectively. Single-Si never uses a shared-carbon branch.
All four use 0.15 Å per-axis pointing noise. The exact definitions are in
the linked source and effective scenarios appear in every report. The
bundles are controlled contrasts. An agent could memorize correlations
between image style and chemistry, so inspect each condition and test new
combinations before claiming transfer.

Splits are held out within this protocol. They are public and may share
motifs with earlier research. A few possible starting sites per task do
not demonstrate general fabrication. Use `stem_config(StructureDesign(...))`
to supply other interior targets on the same drawing or vary the drawing
size. An explicit `initial` selects a manual start. Otherwise set
`cfg["displacement"]` to vary the reverse graph preparation. Keep custom
training examples disjoint from evaluation. Site numbering is public,
the actual registration is hidden. Only one through three substitutional
Si are supported. Synthetic sensitivity weights are rejected. For larger
graph tasks use [Fabrication-v0](../README.md), whose actions and exposure
units have different meanings.

## What the physics supports

* The [instrument model](stem.md#dynamics-and-uncertainty) anchors isolated
  Si to literature cross sections. The event clock integrates local flux
  times cross section per exposed neighboring carbon. After each exchange
  it rebuilds the active channels for the rest of the exposure. Several
  moves, reversals and competing loss can occur before the next image.
  Endpoint probability differs from first-event probability.
* [Electronic disagreement](electronic-reliability.md), [delayed capture](recoil-stabilization.md)
  and [competing reconstructions](history/differential_calibration.md)
  motivate retaining alternative outcomes. Each shared carbon has a single
  reaction budget. Its allocation and the interaction envelopes are model
  assumptions. Projected distortions use two shells from one relaxed PBE
  preparation. They provide no force or branch estimate. Exact preparation
  studies remain in the [quantum libraries](history/quantum_events.md).
* [Imaging](stem-raster.md), [parked feedback](stem-feedback.md),
  [loss readout](stem-readout.md) and [timing](stem-timing.md) have
  separate checks. The 1.1 Å scan width, detector blur and effective
  manipulation profile describe different effects. Poisson counts and a
  projected lattice omit scan flyback, nonrigid strain, correlated
  electronics, contamination and explicit out-of-plane dynamics.
* In the [motion study](stem-motion.md), registration improved 9 to 82
  completions in 160 persistent-drift trials. Adding a half-dwell lead
  improved 82 to 95, but cut 62 to 30 after reversal. Extrapolation on 169
  archived endpoint proxies changed negative log score by +0.050 nats
  (interval −0.038 to +0.129). This evidence does not justify imposing
  one motion predictor. Two different exchange histories can give the
  same expected image after a full-repeat slip even with three Si.

## Compare a policy

Use `atomfab_gym.evaluation.stem.evaluate_stem(factory, "pair", split="validation")`.
The factory takes the nominal drawing with no initial sites and returns
a callable from an observation to a native command. A fresh callable
is built for each trial. Load weights once outside the factory and reset
policy memory inside it. Give stochastic policies their own reproducible
randomness. The evaluator withholds simulator state, evaluation seeds,
receipts, rewards and future draws from the callback. Invalid commands
raise. The caller must address any such error before reporting a panel.

For each split and task, seeds come from
`np.random.SeedSequence([80231, split_index, task_index])` with
`generate_state(repetitions, dtype=np.uint64)`. Indices are zero based in
the listed order, with preserve last. Each condition and policy uses the
same seed list. Randomness is separated by command and purpose. Different
actions can lead to different physical histories. Use all attempts, pair
differences by seed and show individual conditions. Freeze the policy
before opening the test and stress results.

### Reference measurements

The [reference script](../examples/stem_release.py) uses the existing
image controller, a maximum 10 s request and detector feedback. In raster
mode it uses ordered image review and motion estimation. Preview uses
single-image review. These are two complete workflows. The difference
cannot be attributed to scan timing alone.

Each task column counts completions out of 64 attempts. Each row pools
256 attempts. The final two columns count known damage plus unknown
damage status, and false success declarations.

| Mode and split | Single | Pair | Triple | Preserve | Completed, 95% interval | Damage + unknown | False |
|---|---:|---:|---:|---:|---|---:|---:|
| Raster validation | 45 | 34 | 28 | 36 | 143 · 49.2–62.5% | 14 + 0 | 2 |
| Raster test | 41 | 33 | 15 | 37 | 126 · 43.4–55.1% | 7 + 0 | 1 |
| Raster stress | 25 | 21 | 14 | 21 | 81 · 25.4–37.9% | 28 + 11 | 12 |
| Preview validation | 34 | 27 | 21 | 29 | 111 · 37.9–48.8% | 15 + 0 | 8 |
| Preview test | 16 | 21 | 7 | 18 | 62 · 19.9–28.5% | 8 + 0 | 7 |
| Preview stress | 8 | 7 | 3 | 5 | 23 · 5.5–12.5% | 20 + 9 | 8 |

There are 16 random seeds per task, reused over four conditions. There were
3, 6, 7 and 3 distinct test starts respectively. For each row, bootstrap
the 16 indices within each task 4,000 times, keeping its conditions together.
Use NumPy `default_rng(80232)` once per row, sample tasks in table order,
average equally, then take the 2.5 and 97.5 percentiles. The intervals
reflect seed variation given these fixed panels. They exclude model error
and uncertainty about the frequency of each condition.

On the raster test, 30 of 33 pair completions and 14 of 15 triple
completions retained all initially correct spectators throughout. Mean
total charge was 11.71 billion electrons per attempt. Imaging consumed
64.9% of aggregate charge. In raster stress the damage fraction is bounded
by 28/256 and 39/256 (10.9–15.2%) by treating all unknowns in turn as
undamaged or damaged. These are identification bounds, separate from
sampling intervals. The whole-repeat case alone gave **0/64** completions.

### Computational cost

Measured with the installed Python 3.11.5 base wheel on CPU, one thread
per numerical library. Each mode includes 768 episodes across the three
evaluation splits. Times are sums over separate workers. Simulator time
includes reset and step. Reference inference is measured separately.
Environment construction, policy creation, hashing, audit, I/O and gradient
updates are excluded.

| Workflow | Commands | Simulator s | Policy s | Simulator commands/s | With policy |
|---|---:|---:|---:|---:|---:|
| Raster | 5,084 | 164.65 | 27.99 | 30.9 | 26.4 |
| Preview | 5,484 | 99.95 | 10.70 | 54.9 | 49.6 |

At this command mix one million commands would take about 9.0 and 5.1
single-worker simulator hours respectively. These are projections. Imaging
frequency, controller compute and machine differences matter. Preview is
useful for development. Its poorer results here argue for checking raster
performance early.

## Reproduce from the source distribution

Use the base installation above. The measured stack used NumPy 2.4.6,
SciPy 1.17.1 and Gymnasium 1.4.0. To run a small check, use one task and
`--repetitions 1`. The complete panel uses the following commands.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
out=$(mktemp -d)
for split in validation test stress; do
  for task in single pair triple preserve; do
    python examples/stem_release.py --task "$task" --split "$split" --repetitions 16 \
      --output "$out/$split-$task-raster.json"
    python examples/stem_release.py --task "$task" --split "$split" --repetitions 16 \
      --preview --output "$out/$split-$task-preview.json"
  done
done
echo "$out"
```

The release bundle includes the reference JSON and a comparison script.
Each trajectory digest covers the sorted observation fields presented at
each decision and the completed command records, including hidden events
for offline comparison. Compare reports excluding only `timings`. Exact
hash equality is checked on the measured stack. Floating-point and RNG
implementations can differ on other platforms.

## Readiness decision

No remaining issue blocks controlled RL studies of these one-to-three-Si
tasks. Sparse success, few starts per task and the possibility of sensor
aliasing make learning and generalization genuine questions. The release
does not demonstrate a learned policy or experimental transfer. Keep
failure to declare, wrong declarations, uncertainty, exposure and damage
visible alongside success.

Before attempting transfer, obtain synchronized scan, steering, detector,
current and blanker records on the intended instrument. Establish absolute
registration with an independently identifiable feature or displacement
measurement. Measure both successful and competing outcomes on held-out
local configurations, including loss and post-loss appearance. Check
predicted dose, counts, timing and errors in replay before any supervised
instrument trial. Hardware integration, independent dose interlocks and
operator authorization are outside this simulator. Claims about arbitrary
interacting structures, recovery after damage or absolute multi-Si rates
would require new evidence.
