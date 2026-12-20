"""Can one Si reach a target without another ever leaving its site?"""

import argparse
import csv
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np

from atomfab_gym import PulseMonitor, STEMEnv, STEMScenario, StructureDesign
from atomfab_gym.agents.stem import image_controller
from atomfab_gym.environments.lattice import Lattice
from atomfab_gym.simulation.first_events import competing
from atomfab_gym.simulation.stem import OPEN, STEMResponse

if __package__:
    from .stem_benchmark import episode
else:
    from stem_benchmark import episode


def cases():
    base = STEMScenario(interaction="nominal", surround=True, blank_delay_s=.05)
    stress = replace(base, pbe_projection=True, field_scale=1.15, rotation_deg=14.,
                     pointing_std_A=.15, drift_A_s=(.008, -.004), offset_A=(.2, -.1))
    halo = replace(stress, core_halo_A=(1.1, 3*base.fwhm_A))
    # Initial mobile site, goal, spectators, hidden response panel.
    return {
        "shared": (40, 39, (56,), (base,)),
        "triple": (40, 39, (38, 56), (base,)),
        "detour": (40, 38, (56,), (base,)),
        "halo": (40, 38, (56,), (halo,)),
        "conservative": (40, 38, (56,), (replace(stress, interaction="conservative"),)),
        "two_routes": (40, 38, (21, 56), (base,)),
        "rotated": (25, 41, (27,), (stress, halo)),
        "random": (None, 38, (56,), (stress, halo, replace(stress, interaction="conservative"))),
    }


def first_event_plan(prior, goal, fixed, limits, fractions, dwell_s, pulses):
    """A finite menu of nominal foci and a first-event lookahead.

    Assume a fresh observation and immediate blanking on each mark in this
    approximation only. The environment still simulates full exposures.
    """
    lat = prior.lattice
    aims, states, matrix = [], [], []
    for i in sorted(set(limits) - {goal}):
        sites = tuple(sorted((*fixed, i)))
        pos = prior.translate(0., sites)
        for c in lat.neighbors[i]:
            if c not in limits:
                continue
            for fraction in fractions:
                focus = pos[i, :2] + fraction*(pos[c, :2]-pos[i, :2])
                marks, rates = prior.rates(sites, prior.pulse_flux(pos, focus))
                probs = competing(rates, dwell_s)
                row = np.zeros(len(lat.ids))
                row[i] = probs[0]
                for mark, p in zip(marks, probs[1:]):
                    if mark.origin == i and mark.site in limits:
                        row[mark.site] += p
                states.append(i)
                aims.append((int(c), fraction))
                matrix.append(row)
    matrix = np.asarray(matrix)
    states = np.asarray(states)
    value = np.zeros(len(lat.ids))
    value[goal] = 1.
    plan = [{}]
    for _ in range(pulses):
        score = matrix @ value
        value.fill(0.)
        value[goal] = 1.
        np.maximum.at(value, states, score)
        # Deterministic tie break in menu order.
        select = {}
        for k in np.flatnonzero((score == value[states]) & (score > 0)):
            select.setdefault(int(states[k]), aims[k])
        plan.append(select)
    return plan


def controller(drawing, fixed, rule, dwell_s, steps):
    """Only a drawing and public task settings. No sampled scenario or start."""
    lat = Lattice(drawing.nx, drawing.ny, pbc=OPEN, bond=1.42)
    goal, = set(drawing.target) - set(fixed)
    # Use this single, declared prior for every case, including the hidden panel.
    prior = STEMResponse(lat, STEMScenario(interaction="nominal"), 60., 35.)
    limits = prior.preservation_limits(goal, preserve_si=fixed, protected=drawing.protected)
    if rule == "short":
        distances = lat.target_distances(tuple(limits), (goal,))[:, 0]
        path = {i: (int(c), 1.) for i in limits for c in lat.neighbors[i]
                if c in limits and distances[c] < distances[i]}
    elif rule == "selective":
        path = {i: (b["next_site"], 1.) for i, b in limits.items() if b["next_site"] is not None}
    elif rule in ("spill", "offset"):
        fractions = (1.,) if rule == "spill" else (1., .5, 1.5)
        plan = first_event_plan(prior, goal, fixed, limits, fractions, dwell_s, steps//2)
    elif rule != "greedy":
        raise ValueError("Unknown reference")

    def aim(sites, mapped, obs):
        if not set(fixed).issubset(sites):
            return None
        i, = set(sites) - set(fixed)
        remaining = max(0, (int(obs["budget"][0])-1)//2)
        route = plan[remaining] if rule in ("spill", "offset") else path
        if i not in route:
            return None
        c, fraction = route[i]
        return mapped[i] + fraction*(mapped[c]-mapped[i])

    return image_controller(drawing, register="lattice", dwell_s=dwell_s,
                            aim_fn=None if rule == "greedy" else aim)


def benchmark(case, episodes, seed, output):
    start, goal, fixed, panel = cases()[case]
    drawing = StructureDesign(case, 6, 4, (*fixed, goal))
    design = drawing if start is None else replace(drawing, initial=(*fixed, start))
    steps, dwell_s = 48, 3.
    with output.open("w", newline="") as stream:
        writer = None
        for rule in ("greedy", "short", "selective", "spill", "offset"):
            env = STEMEnv(design, manual=start is not None, displacement=2, scenarios=panel,
                          preserve_si=fixed, monitor=PulseMonitor(), scan_order="raster",
                          max_steps=steps, max_dwell_s=dwell_s, electron_budget=1.6e10)
            tic = perf_counter()
            policy = controller(drawing, fixed, rule, dwell_s, steps)
            setup = perf_counter()-tic
            tic = perf_counter()
            for i in range(episodes):
                row = episode(env, policy, seed+i)
                a = env.audit()
                assert a["spectator_departed"] == bool(row["spectator_moved"])
                row.update(case=case, rule=rule, endpoint=int(a["endpoint_success"]),
                           panel=tuple(map(vars, panel)).index(a["scenario"]),
                           initial_mobile=next(iter(set(a["initial"])-set(fixed))))
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
            env.close()
            stream.flush()
            print(case, rule, "setup", round(setup, 3), "episodes", episodes,
                  "seconds", round(perf_counter()-tic, 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=cases(), required=True)
    parser.add_argument("--episodes", type=int, default=192)
    parser.add_argument("--seed", type=int, default=7719630)
    parser.add_argument("--output", type=Path, required=True)
    benchmark(**vars(parser.parse_args()))
