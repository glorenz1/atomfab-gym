"""Compare parked detector feedback with the same image controller at fixed dwell."""
import argparse
import csv
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np

from atomfab_gym import PulseMonitor, STEMEnv, STEMScenario
from atomfab_gym.agents.stem import image_controller

if __package__:
    from .stem_benchmark import ONE, PAIR, THREE, episode
else:
    from stem_benchmark import ONE, PAIR, THREE, episode


def cases():
    base = STEMScenario(surround=True, blank_delay_s=.05)
    shared = replace(base, interaction="nominal")
    motion = replace(base, drift_A_s=(.025, -.01), pointing_std_A=.15,
                     rotation_deg=13., field_scale=1.15, offset_A=(.2, -.15))
    yield "single", ONE, base
    yield "shared", PAIR, shared
    yield "triple", THREE, shared
    yield "55keV", ONE, base
    yield "projected", ONE, replace(base, pbe_projection=True)
    yield "wide", ONE, replace(base, fwhm_A=5.328)
    yield "halo", ONE, replace(base, core_halo_A=(1.1, 3*base.fwhm_A))
    yield "motion", ONE, motion
    yield "moving-pair", PAIR, replace(motion, interaction="nominal")
    yield "late", ONE, replace(base, blank_delay_s=1.)
    yield "pedestal", ONE, base
    yield "drift", ONE, replace(base, drift_A_s=(-.08, .03))


def diagnostics(audit):
    """Describe the detector decisions offline. No access during a command."""
    pulses = [r for r in audit["records"] if r["operation"] == STEMEnv.PULSE and r["delivered_s"]]
    start = audit["initial"]
    stationary = set(start).intersection(audit["target"])
    hits = quiet = spectator = post = 0
    for r in pulses:
        if r["trigger_s"] is None:
            continue
        hits += 1
        trigger = r["elapsed_s"] - r["delivered_s"] + r["trigger_s"]
        before = [e for e in r["events"] if e["time_s"] <= trigger]
        quiet += not before
        spectator += any(e["origin"] in stationary for e in before)
        post += len(before) < len(r["events"])
    return dict(triggers=hits, no_prior_event=quiet, spectator_before=spectator,
                event_after=post, censored=sum(r["censored_delivery"] for r in pulses),
                first_target=int(bool(pulses) and pulses[0]["sites"] == audit["target"]
                                 and all(e["kind"] == "exchange" for e in pulses[0]["events"])),
                first_multiple=int(bool(pulses) and len(pulses[0]["events"]) > 1))


def benchmark(path, n, seed, selected):
    """Use the same scan, dose cap and command policy in each paired comparison."""
    with path.open("w", newline="") as f:
        writer = None
        for name, design, scenario in cases():
            if selected and name not in selected:
                continue
            start = perf_counter()
            dwell, energy = (30., 55.) if name == "55keV" else (10., 60.)
            background = 300000. if name == "pedestal" else 0.
            results = []
            for mode, threshold in (("fixed", None), ("feedback", .1)):
                monitor = PulseMonitor(relative_rise=threshold, background_Hz=background)
                env = STEMEnv(design, manual=True, scenarios=(scenario,), beam_keV=energy,
                              max_dwell_s=dwell, electron_budget=dwell*1e9,
                              scan_order="raster", monitor=monitor)
                policy = image_controller(replace(design, initial=None),
                                          register="lattice", dwell_s=dwell)
                rows = []
                for i in range(seed, seed+n):
                    result = episode(env, policy, i)
                    row = dict(case=name, mode=mode, **result, **diagnostics(env.audit()))
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=row)
                        writer.writeheader()
                    writer.writerow(row)
                    rows.append(row)
                env.close()
                results.append(np.array([r["success"] for r in rows]))
                print(name, mode, {k: sum(r[k] for r in rows) for k in (
                    "success", "false_declaration", "damage", "unresolved", "spectator_moved",
                    "first_target", "first_multiple", "triggers", "no_prior_event",
                    "spectator_before", "event_after", "censored", "pulses")},
                    "mean e9", round(np.mean([r["electrons"] for r in rows])/1e9, 3))
            diff = results[1]-results[0]
            boot = np.random.default_rng(4109).choice(diff, (5000, n)).mean(1)
            print(name, "gain", diff.mean(), "paired interval", np.quantile(boot, [.025, .975]),
                  "seconds", round(perf_counter()-start, 2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=32)
    parser.add_argument("--seed", type=int, default=308700)
    parser.add_argument("--case", action="append", choices=[name for name, *_ in cases()])
    parser.add_argument("--output", type=Path, default=Path("feedback.csv"))
    args = parser.parse_args()
    if args.episodes <= 0:
        parser.error("Supply positive --episodes")
    benchmark(args.output, args.episodes, args.seed, args.case)
