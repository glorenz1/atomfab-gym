"""Paired tests of scan dose, image contrast and registration in STEM-v0."""

import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np

from atomfab_gym import STEMEnv, STEMScenario, StructureDesign
from atomfab_gym.agents.stem import image_controller
from atomfab_gym.physics.microscope import ADFCamera

if __package__:
    from .stem_benchmark import episode
else:
    from stem_benchmark import episode


# Same *static* contrast can arise from a broader incident probe or from
# additional blur in the imaging channel. Only the former changes scan hazards.
BLUR = float(np.sqrt(1.42**2 - 1.1**2))
SETTINGS = {
    # native pixels per side, bin, incident FWHM, extra blur FWHM, detected fraction
    "sharp": (512, 4, 1.1, 0., 1.),
    "blur": (512, 4, 1.1, BLUR, 1.),
    "noisy": (512, 4, 1.1, BLUR, .1),
    "broad": (512, 4, 1.42, 0., .1),
    "bin8": (512, 8, 1.1, BLUR, .1),
    "short": (128, 1, 1.1, BLUR, .1),
}


def apparent_travel(frame, height_A):
    """Return apparent travel in Å per frame and fast-axis magnification.

    Assume an isotropic lattice, constant velocity and a downward raster.
    Static shear also produces a nonzero result. Compare opposite scan
    directions before attributing any part of this estimate to drift.
    """
    x, y = np.array(frame.wavevectors).T
    x -= x.mean()
    y -= y.mean()
    a = (x @ y)/(x @ x)
    b = np.linalg.norm(y-a*x)/np.linalg.norm(x)
    scale = 2.13*np.linalg.norm(x)/np.sqrt(1.5)
    return height_A*scale*np.array([-a, 1-b]), scale


def instrument(task, mode):
    """One-hop tasks with a known registration branch and uncertain optics."""
    extra = (179,) if task == "pair" else ()
    design = StructureDesign(task, 12, 7, (180, *extra), initial=(181, *extra))
    n, size, width, blur, fraction = SETTINGS[mode]
    camera = ADFCamera(pixels=(n, n), pixel_dwell_s=15.9166666666667e-6,
                       current_pA=85.37, fwhm_A=width)
    panel = tuple(STEMScenario(
        interaction="nominal" if extra else None, pbe_projection=True, surround=True,
        field_scale=scale, rotation_deg=angle, offset_A=(.24, -.12),
        drift_A_s=(.006, .003), pointing_std_A=.15, settle_s=.15, blank_delay_s=.05,
        scan_blur_A=blur, scan_fraction=fraction)
        for scale, angle in [(1.14, 22.), (1.15, 24.), (1.17, 26.), (1.16, 28.)])
    env = STEMEnv(design, manual=True, camera=camera, scan_order="raster", raster_bin=size,
                  scenarios=panel, electron_budget=16e9, max_steps=16)
    drawing = StructureDesign(task, 12, 7, design.target)
    return env, image_controller(drawing, register="lattice")


def run(tasks, modes, seed, episodes, output):
    with output.open("w", newline="") as f:
        writer = None
        for task in tasks:
            for mode in modes:
                env, policy = instrument(task, mode)
                start = perf_counter()
                rows = []
                for k in range(episodes):
                    row = episode(env, policy, seed+k)
                    records = env.audit()["records"]
                    scans = [r for r in records if r["operation"] == env.SCAN]
                    rows.append(dict(task=task, mode=mode, **row, scans=len(scans),
                                     first_changed=int(bool(scans[0]["events"])),
                                     scan_changed=int(any(r["events"] for r in scans))))
                elapsed = perf_counter()-start
                env.close()
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                    writer.writeheader()
                writer.writerows(rows)
                f.flush()
                keys = ("success", "false_declaration", "damage", "unresolved",
                        "first_changed", "scan_changed", "spectator_moved", "scans", "pulses")
                totals = {key: sum(r[key] for r in rows) for key in keys}
                print(task, mode, episodes, totals, f"{elapsed:.3f} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["single", "pair"], action="append")
    parser.add_argument("--mode", choices=SETTINGS, action="append")
    parser.add_argument("--seed", type=int, default=927100)
    parser.add_argument("--episodes", type=int, default=32)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("Use a positive episode count")
    run(args.task or ["single", "pair"], args.mode or SETTINGS, args.seed, args.episodes, args.output)
