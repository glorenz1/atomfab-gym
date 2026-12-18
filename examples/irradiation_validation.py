"""Fixed-input simulator checks, no agent. Run with python examples/irradiation_validation.py."""
import argparse
from collections import Counter
from dataclasses import replace
from time import perf_counter

import numpy as np

from atomfab_gym import IrradiationEnv, StructureDesign
from atomfab_gym.environments.lattice import Lattice
from atomfab_gym.evaluation.beam_experiment import probability_summary
from atomfab_gym.physics.literature_rates import DFT, FIT, event_sections
from atomfab_gym.physics.probe import ScanningProbe

SEED = 971


def isolated(n):
    for energy in (55, 60):
        for thresholds in (FIT, DFT):
            print(energy, thresholds, "exchange and knock-on, barn", event_sections(energy, thresholds=thresholds)*1e8)
        env = IrradiationEnv(StructureDesign("one", 4, 3, (31,), initial=(32,)), manual=True, beam_keV=energy)
        counts = Counter()
        start = perf_counter()
        for i in range(n):
            env.reset(seed=SEED+i)
            *_, info = env.step(2)  # fixed first neighbor, three seconds
            counts[info["event"]] += 1
        print(energy, counts, "reset + step/s", n/(perf_counter()-start))


def impacts(n):
    from atomfab_gym.simulation.recoil import RecoilModel
    lat = Lattice(4, 3)
    probe = ScanningProbe()
    model = RecoilModel("tersoff", thermal_samples=4, seed=SEED)
    for sites, atom in (
        ((31,), 30), ((31, 32), 30), ((30, 32), 29), ((30, 32), 31),
        ((30, 31, 32), 29), ((4, 5, 6, 31, 32, 33), 3), (tuple(range(12)), 47)
    ):
        z = np.full(48, 6)
        z[list(sites)] = 14
        x = lat.positions.copy()
        x[z == 14, 2] += .15
        prepared = model.prepare(lat, z, x, 60., probe.min_angle_deg)
        focus = prepared.positions[atom]
        rates = prepared.hazards(probe, focus)
        results = []
        start = perf_counter()
        for i in range(n):
            _, hits = prepared.expose(probe, focus, .001, np.random.default_rng(SEED+i))
            results.append(hits[-1]["outcome"] if hits else "no retained collision")
        print(sites, "intact", prepared.structure.intact, "focus ID", atom, "s⁻¹", rates.sum(),
              "outcomes", Counter(results), "elapsed s", perf_counter()-start)
        if prepared.structure.intact:
            values = [None if v == "unresolved" else v == "exchange" for v in results]
            print("any exchange", probability_summary(values))
        if sites == (31, 32):
            bank = replace(model, bank_size=4).prepare(lat, z, x, 60., probe.min_angle_deg)
            for cycles in (n, 1000):
                t = perf_counter()
                for i in range(cycles):
                    bank.expose(probe, focus, .001, np.random.default_rng(SEED+i))
                print("bank", cycles, "dwells/s", cycles/(perf_counter()-t))


def impulses(potential):
    """Prescribed +z diagnostic at the 15 eV DFT example and zero control."""
    from atomfab_gym.simulation.recoil import RecoilModel
    from atomfab_gym.physics.units import FS
    from atomfab_gym.physics.geometry import masses

    lat = Lattice(4, 3, bond=1.42)
    z = np.full(48, 6)
    z[31] = 14
    x = lat.positions.copy()
    x[31, 2] += .15
    for dt in ((1.,) if potential == "gfn1-xtb" else (.5, .25)):
        model = RecoilModel(potential, dt_fs=dt, thermal_samples=1, temperature_K=0.)
        cell = model.prepare(lat, z, x, 60., 75.)
        print(potential, "peak force", cell.fmax, "Si height", cell.structure.height[31])
        energies = (0., 15.) if potential == "gfn1-xtb" else (0., 14.5, 15., 16.875, 19.75)
        for energy in energies:
            result = cell.prescribed(0, 32, [0., 0., np.sqrt(2*energy/masses(z)[32])/FS])
            print(dt, energy, {k: v for k, v in result.items() if k != "positions_A"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isolated", type=int, default=10000)
    parser.add_argument("--impacts", type=int, default=0, help="independent dwells per layout, requires [physics]")
    parser.add_argument("--impulses", choices=("tersoff", "erhart-albe", "gfn1-xtb"))
    args = parser.parse_args()
    if args.isolated:
        isolated(args.isolated)
    if args.impacts:
        impacts(args.impacts)
    if args.impulses:
        impulses(args.impulses)
