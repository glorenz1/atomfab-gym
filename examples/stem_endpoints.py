"""Check predicted displacements and parity on recorded single-Si fields.

See docs/stem-endpoints.md for the conditioning, units and failure modes.
Neither drift convention nor the inferred endpoints are ground truth.
"""
import argparse
import csv
from dataclasses import replace
from collections import defaultdict
from pathlib import Path

import numpy as np

from atomfab_gym import STEMScenario
from atomfab_gym.environments.lattice import Lattice
from atomfab_gym.physics.registration import shell_phase, sublattice_change
from atomfab_gym.simulation.stem import OPEN, STEMResponse

if __package__:
    from .stem_calibration import load
else:
    from stem_calibration import load


def profiles():
    base = STEMScenario()
    core = (1.1, 3*base.fwhm_A)
    return {
        "effective": base,
        "projected": replace(base, pbe_projection=True),
        "halo": replace(base, core_halo_A=core),
        "combined": replace(base, pbe_projection=True, core_halo_A=core),
        "narrow": replace(base, pbe_projection=True, fwhm_A=1.1),
    }


def measure_step(first, last, beam, vectors, relative, odd, screen, radius):
    """Register before inspecting beam direction. Require parity and position to agree."""
    phase = first[screen]
    if phase is None:
        return None
    flip = sublattice_change(phase, last[screen])
    shift = None
    if first["shift"] is not None and last["shift"] is not None:
        shift = int(not np.array_equal(first["shift"], last["shift"]))
    # Canonicalize the three equivalent bonds without using the requested focus.
    rotation = np.exp(1j*np.angle(shell_phase(vectors)/phase)/3)
    scale = first["scale"]
    xy = complex(*(beam-first["center"]))*scale*rotation
    neighbors = np.flatnonzero(np.isclose(abs(relative), 1.42))
    aim = int(neighbors[np.argmin(abs(relative[neighbors]-xy))])
    step = complex(*(last["center"]-first["center"]))*scale*rotation

    def site(delta):
        distances = abs(relative-delta)
        idx = int(np.argmin(distances))
        if distances[idx] < radius and flip is not None and odd[idx] == flip:
            return idx
        return None

    # Sensitivity hypothesis only. The sign and 666-grid units are empirical.
    drift = last["drift"]
    corrected = None if drift is None else site(
        step + complex(*drift[::-1])*(30/666)*scale*rotation)
    raw = site(step)
    endpoint = raw if shift == 0 and raw == corrected else None
    return dict(group=first["group"], frame=first["index"], split=first["split"],
                shift=shift, flip=None if flip is None else int(flip),
                x_A=xy.real, y_A=xy.imag, aim=aim, raw=raw, adjusted=corrected,
                endpoint=endpoint)


def predictions(pairs, screen="lattice", radius=.71):
    lat = Lattice(8, 5, pbc=OPEN, bond=1.42)
    start = 90
    center = lat.positions[start, :2]
    offsets = lat.positions[:, :2]-center
    vectors = offsets[lat.neighbors[start]]
    odd = lat.hops[start] % 2 == 1
    relative = offsets @ np.array([1., 1j])
    models = {(name, rate or "fit"):
              STEMResponse(lat, replace(sc, exchange_reference=rate), 60., 90.)
              for name, sc in profiles().items()
              for rate in (None, "scan_raw", "scan_capped", "parked_timing")}
    for first, last, beam in pairs:
        row = measure_step(first, last, beam, vectors, relative, odd, screen, radius)
        if row is None:
            continue
        focus = center + [row["x_A"], row["y_A"]]
        aim = row["aim"]
        direction = np.conj(relative[aim])/1.42
        command = complex(row["x_A"], row["y_A"])*direction
        row.update(along=command.real, cross=command.imag)
        for (profile, rate), model in models.items():
            law = model.isolated_endpoint(start, focus, 5.)
            p = law["sites"]
            survive = p.sum()
            evidence = {key+"_mass": None if row[key] is None else p[row[key]]
                        for key in ("raw", "adjusted", "endpoint")}
            yield dict(**row, profile=profile, rate=rate, survive=survive, edge=law["edge"],
                       loss=law["knock_on"], odd=p[odd].sum(), stay=p[start], target=p[aim],
                       distant=p[lat.hops[start] > 1].sum(), **evidence)


def run(source, output, screen, radius):
    if not 0 < radius <= .71:
        raise ValueError("Use a positive radius no larger than half a bond")
    _, pairs = load(source)
    scores = defaultdict(list)
    outcomes = set()
    with output.open("w", newline="") as f:
        writer = None
        for row in predictions(pairs, screen, radius):
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            if row["endpoint"] is not None:
                outcomes.add((row["group"], row["frame"]))
                p = row["endpoint_mass"]/row["survive"]
                scores[row["profile"], row["rate"]].append(-np.log(p) if p else np.inf)
    print(len(outcomes), "endpoint proxies from", len(pairs), "pairs,", screen, "radius", radius, "Å")
    for (profile, rate), losses in scores.items():
        print(profile, rate, "intact-conditional nats per resolved endpoint", round(np.mean(losses), 5))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Directory of original MAADF ZIPs")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--screen", choices=["lattice", "joint", "raw"], default="lattice")
    parser.add_argument("--radius", type=float, default=.71)
    args = parser.parse_args()
    run(args.source, args.output, args.screen, args.radius)
