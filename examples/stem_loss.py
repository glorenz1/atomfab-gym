"""Pair image-only decisions after stochastic knock-on across two frozen image limits."""
import argparse
import csv
from dataclasses import replace
from pathlib import Path
from time import perf_counter

from atomfab_gym import PulseMonitor, STEMEnv, STEMScenario
from atomfab_gym.agents.stem import image_controller
from atomfab_gym.physics.microscope import ADFCamera

if __package__:
    from .stem_benchmark import ONE, PAIR, THREE, episode
else:
    from stem_benchmark import ONE, PAIR, THREE, episode


def benchmark(case, episodes, seed, output, raster=False, image_fwhm_A=1.1,
              guards=(None, "geometry", "contrast", "bond")):
    design = dict(single=ONE, pair=PAIR, triple=THREE, stress=PAIR)[case]
    base = STEMScenario(surround=True, blank_delay_s=.05, interaction="nominal")
    if case == "stress":
        base = replace(base, interaction="conservative", pbe_projection=True,
                       rotation_deg=14., field_scale=1.15, pointing_std_A=.15, offset_A=(.2, -.1))
    camera = ADFCamera(pixel_dwell_s=20e-6, fwhm_A=image_fwhm_A)
    order = "raster" if raster else "interleaved"
    with output.open("w", newline="") as stream:
        writer = None
        for mode in ("vacancy", "contracted"):
            for guard in guards:
                env = STEMEnv(design, manual=True, scenarios=(replace(base, loss_image=mode),),
                              camera=camera, scan_order=order,
                              monitor=PulseMonitor(), max_steps=32, max_dwell_s=3., electron_budget=1e10)
                policy = image_controller(replace(design, initial=None), register="lattice", review=guard)
                start = perf_counter()
                for i in range(episodes):
                    row = episode(env, policy, seed+i)
                    audit = env.audit()
                    loss = "missing_carbon" in audit
                    reason = row["reason"]
                    row.update(case=case, mode=mode, guard=guard or "none", loss=int(loss),
                               repulse=int(reason == "pulse after loss"),
                               false_after_loss=int(loss and reason == "declared"),
                               abstained_loss=int(loss and reason == "aborted"),
                               intact_abort=int(not loss and reason == "aborted"),
                               loss_timeout=int(loss and reason == "step limit"),
                               delivered_pulses=sum(r["operation"] == env.PULSE and r["delivered_s"] > 0
                                                    for r in audit["records"]))
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                env.close()
                stream.flush()
                print(case, mode, guard, episodes, round(perf_counter()-start, 2), "seconds", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", required=True, choices=["single", "pair", "triple", "stress"])
    p.add_argument("--episodes", type=int, default=192)
    p.add_argument("--seed", type=int, default=637410)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--raster", action="store_true")
    p.add_argument("--image-fwhm-A", type=float, default=1.1,
                   help="True detector FWHM in Å. The reference controller always assumes 1.1.")
    benchmark(**vars(p.parse_args()))
