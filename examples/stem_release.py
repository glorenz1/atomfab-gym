"""Reproduce the stem-2026.1 benchmark. No learning framework or hardware needed."""

import argparse
import json
from pathlib import Path

from atomfab_gym import stem_config
from atomfab_gym.agents.stem import image_controller
from atomfab_gym.environments.stem_tasks import STEM_SPLITS, STEM_TASKS
from atomfab_gym.evaluation.stem import evaluate_stem


def run(task, split, repetitions, preview):
    camera = stem_config(task, split=split, preview=preview)["camera"]

    def reference(drawing):
        return image_controller(drawing, register="sites", dwell_s=10., fwhm_A=1.42,
                                review="intact" if preview else "raster",
                                scan_duration_s=None if preview else camera.duration_s)

    result = evaluate_stem(reference, task, split=split, repetitions=repetitions, preview=preview)
    summary, times = result["summary"], result["timings"]
    speed = summary["totals"]["commands"]/times["simulation_s"]
    print(task, split, "preview" if preview else "raster",
          summary["completions"], "/", summary["attempts"], "completed,",
          summary["known_damage"], "damaged,", summary["unknown_damage"], "unknown,",
          round(speed, 1), "simulation commands/s")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=STEM_SPLITS, default="test")
    parser.add_argument("--task", choices=STEM_TASKS, action="append")
    parser.add_argument("--repetitions", type=int, default=16)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    reports = [run(task, args.split, args.repetitions, args.preview)
               for task in (args.task or STEM_TASKS)]
    args.output.write_text(json.dumps(reports, indent=2, allow_nan=False)+"\n", encoding="utf-8")
