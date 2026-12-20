"""Paired image-only closed-loop stress tests and an independent jump-process check."""
import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import expm
from scipy.stats import binomtest

from atomfab_gym import STEMEnv, STEMScenario, StructureDesign
from atomfab_gym.agents.stem import image_controller
from atomfab_gym.perception import locate_peaks, projected_shell
from atomfab_gym.environments.lattice import Lattice
from atomfab_gym.physics.literature_rates import site_hazards
from atomfab_gym.physics.microscope import ADFCamera
from atomfab_gym.simulation.stem import STEMResponse


ONE = StructureDesign("one hop", 6, 4, (39,), initial=(40,))
PAIR = StructureDesign("shared carbon", 6, 4, (39, 56), initial=(40, 56))
FAR = StructureDesign("separated", 6, 4, (39, 76), initial=(40, 76))
THREE = StructureDesign("three owners", 6, 4, (38, 39, 56), initial=(38, 40, 56))


def exact_check(trials, seed):
    """Independent forward equation for all single-Si states, plus loss and exit."""
    lat = STEMEnv(ONE).lattice
    model = STEMResponse(lat, STEMScenario(), 60., 35.)
    focus = lat.positions[39]
    rates = site_hazards(model.probe, lat.positions, focus, lat.box, lat.pbc, 60.)
    n = len(lat.ids)
    q = np.zeros((n+2, n+2))
    for i, neighbors in enumerate(lat.neighbors):
        if len(neighbors) != 3:
            continue
        for j in neighbors:
            q[i, j if len(lat.neighbors[j]) == 3 else n] += rates[j, 0]
            q[i, n+1] += rates[j, 1]
        q[i, i] = -q[i].sum()
    for dwell in (1., 5., 20.):
        exact = expm(q*dwell)[40]
        first = -np.expm1(q[40, 40]*dwell)*q[40, 39]/-q[40, 40]
        counts = np.zeros(len(q), int)
        multiple = 0
        rng = np.random.default_rng(seed)
        start = perf_counter()
        for _ in range(trials):
            final, events, _, stop = model.expose((40,), 0., dwell, rng, focus=focus[:2])
            counts[{None: final[0], "edge": n, "knock-on": n+1}[stop]] += 1
            multiple += len(events) > 1
        print(f"{dwell:g}s first-target={first:.5f} multiple={multiple/trials:.5f} "
              f"TV={np.abs(counts/trials-exact).sum()/2:.5f} wall_s={perf_counter()-start:.2f}")
        for i in (39, 40, n, n+1):
            lo, hi = binomtest(counts[i], trials).proportion_ci(method="wilson")
            print(f"  {i}: exact={exact[i]:.5f} sampled={counts[i]/trials:.5f} [{lo:.5f},{hi:.5f}]")


def panel():
    base = STEMScenario()
    motion = STEMScenario(offset_A=(.25, -.1), drift_A_s=(.015, .005),
                          pointing_std_A=.15, blank_delay_s=.05)
    yield "single", ONE, base, 20, True
    yield "fast-scan", ONE, base, 1, True
    yield "slow-scan", ONE, base, 50, True
    yield "dft-thresholds", ONE, STEMScenario(thresholds="dft"), 20, True
    yield "narrow-focus", ONE, STEMScenario(fwhm_A=1.1), 20, True
    yield "motion", ONE, motion, 20, True
    yield "motion-unregistered", ONE, motion, 20, False
    yield "two-hop", StructureDesign("two hops", 6, 4, (39,)), base, 20, True
    nominal = STEMScenario(interaction="nominal")
    yield "far", FAR, nominal, 20, True
    yield "pair", PAIR, nominal, 20, True
    yield "three", THREE, nominal, 20, True
    for regime in ("favorable", "conservative"):
        yield regime, PAIR, STEMScenario(interaction=regime), 20, True
    for sign in (-1, 1):
        case = STEMScenario(interaction="nominal", owner_axis=(sign, 0))
        yield f"owner{sign:+}", PAIR, case, 20, True
    for branch in ("return", "unresolved", "reconstruction", "damage"):
        case = STEMScenario(interaction="nominal", shared=branch)
        yield branch, PAIR, case, 20, True


def scan_check(trials, seed):
    """Geometry and live time near Exp001 frame 0, without claiming matched optics."""
    design = StructureDesign("frame", 12, 7, (180,), initial=(181,))
    cam = ADFCamera(pixels=(512, 512), pixel_dwell_s=15.9166666666667e-6, current_pA=81.52)
    for order in ("interleaved", "raster"):
        env = STEMEnv(design, camera=cam, scan_order=order, manual=True)
        lat = env.lattice
        counts = dict(changes=0, lost=0, wrong=0, changed_wrong=0, three=0, wrong_three=0)
        for i in range(trials):
            env.reset(seed=seed+i)
            obs, _, terminal, truncated, _ = env.step(env.command(env.SCAN))
            if not terminal and not truncated:
                env.step(env.command(env.ABORT))
            a = env.audit()
            changed = bool(a["records"][0]["events"])
            counts["changes"] += int(changed)
            if a["final"] is None:
                counts["lost"] += 1
                continue
            points = locate_peaks(obs["image"], lat.box[:2], 1)
            actual = lat.positions[a["final"][0], :2]
            wrong = not len(points) or np.linalg.norm(points[0]-actual) >= .71
            three = bool(len(points) and len(projected_shell(obs["image"], lat.box[:2], points[0])) == 3)
            counts["wrong"] += int(wrong)
            counts["changed_wrong"] += int(changed and wrong)
            counts["three"] += int(three)
            counts["wrong_three"] += int(three and wrong)
        print(order, trials, counts, "field Å", lat.box[:2], "s", cam.duration_s,
              "incident electrons", env.scan_cost)


def episode(env, controller, seed, *, confirm=False):
    obs, _ = env.reset(seed=seed)
    pending = False
    while True:
        command = controller(obs)
        # Optional second declaration on a newly charged frame. Do not use the
        # audit, reward or hidden configuration to decide whether to reimage.
        if confirm and not pending and command["operation"] == env.FINISH:
            can_check = obs["operation_mask"][env.SCAN] and obs["budget"][0] >= 2
            command = env.command(env.SCAN if can_check else env.ABORT)
            pending = True
        else:
            pending = False
        obs, reward, terminated, truncated, info = env.step(command)
        if terminated or truncated:
            break
    a = env.audit()
    records = a["records"]
    spectator = set(a["target"]).intersection(a["initial"])
    return dict(seed=seed, initial=str(a["initial"]), success=int(reward),
                false_declaration=int(a["reason"] == "declared" and not reward),
                damage=int(a["damage"] is True), unresolved=int(a["damage"] is None),
                reason=a["reason"], spectator_moved=int(any(event["origin"] in spectator
                    for r in records for event in r["events"])),
                electrons=info["total_electrons"], imaging=info["imaging_electrons"],
                pulses=sum(r["operation"] == env.PULSE for r in records),
                multi_event=sum(len(r["events"]) > 1 for r in records),
                scan_events=sum(len(r["events"]) for r in records if r["operation"] == env.SCAN),
                commands=len(records))


def benchmark(episodes, seed, output, confirmation=False):
    with output.open("w", newline="") as f:
        writer = None
        for name, design, case, us, register, confirm in experiments(confirmation):
            env = STEMEnv(design, manual=design.initial is not None, displacement=2,
                          scenarios=(case,), camera=ADFCamera(pixel_dwell_s=us*1e-6))
            drawing = StructureDesign(design.name, design.nx, design.ny, design.target)
            controller = image_controller(drawing, register=register)
            start = perf_counter()
            rows = [episode(env, controller, seed+i, confirm=confirm) for i in range(episodes)]
            wall = perf_counter()-start
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=["case", *rows[0]])
                writer.writeheader()
            writer.writerows(dict(case=name, **row) for row in rows)
            f.flush()
            metrics = ("success", "false_declaration", "damage", "unresolved", "spectator_moved",
                       "electrons", "imaging", "pulses", "multi_event", "scan_events", "commands")
            sums = {m: sum(row[m] for row in rows) for m in metrics}
            lo, hi = binomtest(sums["success"], episodes).proportion_ci(method="wilson")
            print(f"{name} 95% Wilson [{lo:.3f}, {hi:.3f}] sums={sums} wall_s={wall:.2f}")


def experiments(confirmation):
    for name, *configuration in panel():
        if confirmation:
            if name not in ("single", "fast-scan", "motion"):
                continue
            yield name+"-confirm", *configuration, True
        yield name, *configuration, False


def pose_check(episodes, seed, output, *, relative=False):
    """Paired task success with and without using the full carbon image for registration."""
    off = StructureDesign("off-center", 6, 4, (26,), initial=(25,))
    shared = StructureDesign("off-center pair", 6, 4, (26, 27), initial=(25, 27))
    central = StructureDesign("central", 6, 4, (39,), initial=(40,))

    def cases(design, *, profile=None):
        # The starting pose is unknown within one lattice branch.
        return tuple(STEMScenario(
            interaction="nominal" if design.dopant_count > 1 else None,
            surround=True, field_scale=gain, rotation_deg=angle, offset_A=(.30, -.12),
            drift_A_s=(.006, .003), pointing_std_A=.15, settle_s=.15,
            blank_delay_s=.05, core_halo_A=profile)
            for gain, angle in [(1.14, 16.), (1.15, -21.), (1.17, 9.), (1.18, -13.)])

    controls = [
        ("aligned", off, (STEMScenario(surround=True),)),
        ("central", central, cases(central)),
        ("off", off, cases(off)),
        ("shared", shared, cases(shared)),
        ("tails", shared, cases(shared, profile=(1.1, 3*STEMScenario().fwhm_A))),
        # Deliberately outside the assumed registration range. A whole lattice
        # translation is indistinguishable in an unbounded pristine background.
        ("alias", off, (STEMScenario(surround=True, offset_A=(np.sqrt(3)*1.42, 0.)),)),
    ]
    if relative:
        # The user supplies a drawing anchor for the observed centroid. Only
        # compare against absolute labels when this relation holds at preparation.
        plus = np.sqrt(3)*1.42
        both = tuple(STEMScenario(surround=True, offset_A=(sign*plus, .1),
                                  rotation_deg=sign*17., field_scale=1.15,
                                  drift_A_s=(.008, .005), pointing_std_A=.12,
                                  interaction="nominal") for sign in (-1, 1))
        controls = [controls[-1], ("shifted", off, both), ("shifted-pair", shared, both),
                    ("wrong-anchor", off, (STEMScenario(surround=True),))]
    with output.open("w", newline="") as f:
        writer = None
        for name, design, scenarios in controls:
            env = STEMEnv(design, manual=True, scenarios=scenarios, scan_order="raster")
            drawing = StructureDesign(design.name, design.nx, design.ny, design.target)
            comparison = []
            for mode in (("lattice", "relative") if relative else ("peak", "lattice")):
                anchor = None
                if mode == "relative":
                    # Nominal task drawing, never the environment's sampled sites.
                    start = (25, 27) if design == shared else (25,)
                    sketch = Lattice(design.nx, design.ny, bond=1.42)
                    anchor = sketch.positions[list(start), :2].mean(0)
                    if name == "wrong-anchor":
                        anchor += [plus, 0.]
                controller = image_controller(drawing, register=True if mode == "peak" else "lattice",
                                              anchor_A=anchor)
                start = perf_counter()
                rows = [episode(env, controller, seed+i) for i in range(episodes)]
                wall = perf_counter()-start
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=["case", "registration", *rows[0]])
                    writer.writeheader()
                label = mode
                writer.writerows(dict(case=name, registration=label, **row) for row in rows)
                f.flush()
                totals = {m: sum(row[m] for row in rows) for m in
                          ("success", "false_declaration", "damage", "unresolved",
                           "spectator_moved", "pulses", "commands", "electrons")}
                comparison.append(np.array([row["success"] for row in rows]))
                print(name, label, totals, f"wall_s={wall:.2f}")
            diff = comparison[1]-comparison[0]
            rng = np.random.default_rng(7945)
            boot = rng.choice(diff, (5000, episodes), replace=True).mean(axis=1)
            print(name, "gain", diff.mean(), "95% paired interval", np.quantile(boot, [.025, .975]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=32)
    parser.add_argument("--seed", type=int, default=724900)
    parser.add_argument("--trials", type=int, default=0, help="Forward equation check per dwell")
    parser.add_argument("--scans", type=int, default=0, help="Large-field trials per scan order")
    parser.add_argument("--confirmation", action="store_true", help="Compare one and two declarations")
    parser.add_argument("--pose", action="store_true", help="Compare peak and graphene registration")
    parser.add_argument("--relative", action="store_true", help="Compare absolute and anchored drawings")
    parser.add_argument("--output", type=Path, default=Path("stem-results.csv"))
    args = parser.parse_args()
    if args.trials:
        exact_check(args.trials, args.seed)
    if args.scans:
        scan_check(args.scans, args.seed)
    if args.episodes and (args.pose or args.relative):
        pose_check(args.episodes, args.seed, args.output, relative=args.relative)
    elif args.episodes:
        benchmark(args.episodes, args.seed, args.output, args.confirmation)
