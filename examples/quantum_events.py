"""Inspect an offline collision library, or add GFN1-xTB trials on CPU.

Run with python examples/quantum_events.py. Refinement is opt-in and requires
tblite 0.8.0. Set OMP_NUM_THREADS=1 and OPENBLAS_NUM_THREADS=1 before running.
"""
import argparse
from importlib.resources import files
from pathlib import Path

import numpy as np

from atomfab_gym.physics.probe import ScanningProbe
from atomfab_gym.simulation.quantum_events import EventLibrary


def calculate(study, key, *, outcomes_only=False):
    """One fresh NVE trajectory and force-off verification, without a policy."""
    from importlib.metadata import version
    from ase import Atoms, units
    from ase.calculators.calculator import CalculationFailed
    from ase.md.verlet import VelocityVerlet
    from ase.optimize import LBFGS
    from tblite.ase import TBLite

    cfg, lat = study.protocol, study.lattice
    prefix = f"GFN1-xTB, tblite {version('tblite')}, 300 K electrons, ASE"
    if cfg["potential"] not in (prefix, prefix + ", restart at 160 fs"):
        raise ValueError("This worker only reproduces the archived GFN1-xTB protocol")
    phase, atom = key[:2]
    x, v = study.phases[phase]
    post = v.copy()
    post[atom] += study.draw(key)[2]
    a = Atoms(numbers=study.species, positions=x, masses=study.masses, cell=lat.box, pbc=lat.pbc)
    a.set_velocities(post/units.fs)
    def calculator():
        return TBLite(method="GFN1-xTB", electronic_temperature=300, verbosity=0, cache_api=False)

    a.calc = calculator()
    md = VelocityVerlet(a, cfg["dt_fs"]*units.fs)
    trace = dict(species=a.numbers, box=lat.box, pbc=lat.pbc, unwrapped=[], velocities=[],
                 forces=[], energy=[], time_fs=[])

    def capture():
        trace["unwrapped"].append(a.positions.copy())
        trace["velocities"].append(a.get_velocities()*units.fs)
        trace["forces"].append(a.get_forces())
        trace["energy"].append([a.get_potential_energy(), a.get_kinetic_energy()])
        trace["time_fs"].append(md.nsteps*cfg["dt_fs"])

    def relax(final):
        product = a.copy()
        product.calc = calculator()
        product.positions[:] = final
        LBFGS(product, logfile=None).run(fmax=.02, steps=150)
        return product.positions, product.get_forces()

    md.attach(capture)
    try:
        md.run(study.steps)
        result = study.verify(key, trace, relax, outcomes_only=outcomes_only)
        if result.get("reason") == "missing second window":
            if cfg["potential"].endswith("restart at 160 fs"):
                a.calc = calculator()
                trace["restart"] = a.get_forces(), a.get_potential_energy()
            md.run(study.steps)
            result = study.verify(key, trace, relax)
        return result
    except CalculationFailed as exc:
        return study.failure(key, str(exc))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", choices=["single", "pair", "pair_wide"], default="single")
    parser.add_argument("--method", choices=["xtb", "dftb"], default="xtb")
    parser.add_argument("--input", type=Path, help="Continue from a previous library")
    parser.add_argument("--refine", type=int, default=0, help="Number of new adaptive calculations")
    parser.add_argument("--outcomes-only", action="store_true",
                        help="Skip the second window only for guaranteed unresolved marks")
    parser.add_argument("--output", type=Path, help="New JSON archive for the augmented library")
    args = parser.parse_args()
    if args.refine < 0 or args.refine and (not args.output or args.output.exists()):
        parser.error("Refinement needs a nonnegative count and a new output path")
    if not args.input and args.geometry == "pair_wide" and args.method != "xtb":
        parser.error("Only GFN1-xTB has a 48 Å vacuum study")
    source = args.input or files("atomfab_gym.data").joinpath(f"recoil_80keV_{args.method}_{args.geometry}.json")
    bank = EventLibrary.load(source)
    probe = ScanningProbe()
    atom = int(np.flatnonzero(bank.structure.site == 32)[0])
    focus = bank.positions[atom]
    for _ in range(args.refine):
        _, key = bank.priorities(probe, focus)[0]
        result = calculate(bank.study, key, outcomes_only=args.outcomes_only)
        print(key, result["outcome"], result.get("reason", ""))
        bank = bank.extend([result])
        bank.save(args.output)
    print(bank.potential, bank.digest)
    print("Conditional, uncalibrated rates in 1/s, including all illuminated nuclei")
    if not bank.controls_passed:
        print("Diagnostic only. A missing or failed unforced control disables the event clock.")
    for event in ("exchange", "damage", "buckling inversion", "no change"):
        print(event, bank.bounds(bank.hazards(probe, focus), event))
    print("Next candidate (phase, atom, cell, replicate)", bank.priorities(probe, focus)[0][1])


if __name__ == "__main__":
    main()
