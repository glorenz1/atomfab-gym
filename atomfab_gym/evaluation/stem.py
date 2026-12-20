"""Paired, audit-only evaluation for the versioned STEM tasks."""

from collections import Counter
from dataclasses import asdict, replace
from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from atomfab_gym.environments.stem import STEMEnv
from atomfab_gym.environments.stem_tasks import STEM_PROTOCOL, STEM_SPLITS, STEM_TASKS, stem_config


def _summarize(rows):
    n = len(rows)
    damage = sum(r["damage"] is True for r in rows)
    unknown = sum(r["damage"] is None for r in rows)
    return dict(
        attempts=n, distinct_starts=len({tuple(r["initial"]) for r in rows}),
        completions=sum(r["success"] for r in rows),
        preserved=sum(r["success"] and not r["spectator_moved"] for r in rows),
        false_declarations=sum(r["reason"] == "declared" and not r["success"] for r in rows),
        known_damage=damage, unknown_damage=unknown,
        damage_bounds=[damage/n, (damage+unknown)/n],
        stops=dict(Counter(r["reason"] for r in rows)),
        totals={k: sum(r[k] for r in rows) for k in (
            "commands", "scans", "pulses", "rejected", "triggers", "total_electrons",
            "imaging_electrons", "elapsed_s", "beam_on_s", "censored_delivery", "post_loss_request")},
    )


def _trial(env, policy, seed, timings):
    start = perf_counter()
    obs, _ = env.reset(seed=seed)
    timings["simulation_s"] += perf_counter()-start
    digest = sha256()
    while True:
        # Include the public trajectory in the check without retaining large images.
        for key in sorted(obs):
            digest.update(np.asarray(obs[key]).tobytes())
        start = perf_counter()
        action = policy(obs)
        middle = perf_counter()
        obs, _, done, truncated, _ = env.step(action)
        timings["simulation_s"] += perf_counter()-middle
        timings["policy_s"] += middle-start
        if done or truncated:
            break
    audit = env.audit()
    records = audit["records"]
    digest.update(json.dumps(records, sort_keys=True, allow_nan=False).encode())
    spectator = set(audit["initial"]).intersection(audit["target"])
    last = records[-1]
    return dict(
        seed=seed, initial=list(audit["initial"]), final=audit["final"], reason=audit["reason"],
        success=bool(audit["success"]), damage=audit["damage"], truncated=truncated,
        spectator_moved=any(e["origin"] in spectator for r in records for e in r["events"]),
        protected_violation=bool(audit["protected_violation"]), commands=len(records),
        scans=sum(r["operation"] == env.SCAN and r["incident_electrons"] > 0 for r in records),
        pulses=sum(r["operation"] == env.PULSE and r["incident_electrons"] > 0 for r in records),
        rejected=sum(r["status"] in ("over budget", "scan required") for r in records),
        post_loss_request="missing_carbon" in audit and audit["reason"] in ("pulse after loss", "declared"),
        triggers=sum(r.get("trigger_s") is not None for r in records),
        censored_delivery=any(r.get("censored_delivery", False) for r in records),
        trajectory_sha256=digest.hexdigest(),
        **{k: last[k] for k in ("total_electrons", "imaging_electrons", "beam_on_s", "elapsed_s")},
    )


def evaluate_stem(policy_factory, task="single", *, split="test", repetitions=16, preview=False):
    """Run each release condition on identical reset seeds, returning a JSON-ready report.

    Supply factory(drawing) -> policy(observation). A new policy is constructed
    per trial. Use fixed independent randomness for a stochastic policy. No
    audit, future draw, seed, scenario, reward or receipt enters the callback.
    Invalid commands raise. Never drop an unsuccessful or uncertain attempt.
    """
    if task not in STEM_TASKS or type(repetitions) is not int or repetitions < 1:
        raise ValueError("Use a built-in task and positive repetitions per condition")
    cfg = stem_config(task, split=split, preview=preview)
    drawing = replace(cfg["design"], initial=None)
    scenarios = cfg.pop("scenarios")
    timings = dict(simulation_s=0., policy_s=0.)
    # Unique split/task streams. Share seeds between conditions and policies.
    seeds = np.random.SeedSequence([80231, STEM_SPLITS.index(split), STEM_TASKS.index(task)])
    seeds = seeds.generate_state(repetitions, dtype=np.uint64).tolist()
    rows, conditions = [], []
    for index, scenario in enumerate(scenarios):
        with STEMEnv(**cfg, scenarios=(scenario,)) as env:
            panel = [dict(condition=index, **_trial(env, policy_factory(drawing), seed, timings))
                     for seed in seeds]
        conditions.append(dict(index=index, scenario=asdict(scenario), summary=_summarize(panel)))
        rows.extend(panel)
    return dict(protocol=STEM_PROTOCOL, task=task, split=split, preview=preview,
                repetitions=repetitions, conditions=conditions, summary=_summarize(rows),
                episodes=rows, timings=timings)
