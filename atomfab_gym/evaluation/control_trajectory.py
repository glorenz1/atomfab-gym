"""Portable direct-control MD records. Forces are in eV/Å; velocities are in Å/fs."""

import json
from dataclasses import asdict
from .motion_trajectory import _write_record
from .provenance import MOTION_KINDS


def save_control_episode(env, prefix):
    if not env.frames:
        raise ValueError("Enable recording before reset")
    tr = env.transitions
    per_atom = ("unwrapped", "velocities", "forces", "control_forces")
    scalars = ("time_fs", "potential_eV", "kinetic_eV", "guiding_eV", "control_work_eV",
               "target_error_A", "bad_bonds", "buckling_A", "step_reward", "episode_reward",
               "steps", "phase", "event", "damage", "success")
    metadata = dict(
        seed=env.episode_context.get("seed"),
        mode=env.mode,
        motion_kind=MOTION_KINDS[env.mode],
        policy=env.episode_context.get("policy"),
        control=asdict(env.config),
        initial_sign=tr.config.initial_buckling_sign,
        pair_atom_ids=env.pair.tolist(),
        initial_site_of_atom=env.original.tolist(),
        target=env.target.as_dict(),
        units=dict(position="Å", velocity="Å/fs", force="eV/Å", energy="eV", time="fs", mass="amu"),
        external_work="integral of applied F dot unwrapped dx. The bath exchanges energy during the pulse.",
    )
    return _write_record(env, prefix, per_atom, scalars, {"metadata": json.dumps(metadata)},
                         command="action", extra=("guiding_forces", "target_shift_A"))
