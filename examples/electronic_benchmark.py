"""Compare electronic models at identical nuclei. See docs/electronic-reliability.md.

These deliberately selected structures carry no scattering weights. The PBE
energies and gradients are numerical comparators, not experimental labels.
"""
from pathlib import Path

import numpy as np


def load_panel():
    with np.load(Path(__file__).with_name("electronic_reference.npz"), allow_pickle=False) as data:
        return dict(data)


def evaluate(panel, make_calculator, *, force_consistent=True):
    """Create a fresh ASE calculator per frame to avoid electronic restart history.

    Request the energy consistent with the forces. Use force_consistent=False
    only for providers whose ordinary energy already serves that purpose.
    """
    from ase import Atoms

    energies, forces = [], []
    for z, x, cell in zip(panel["numbers"], panel["positions_A"], panel["box_A"], strict=True):
        atoms = Atoms(numbers=z, positions=x, cell=cell, pbc=panel["pbc"])
        atoms.calc = make_calculator()
        forces.append(atoms.get_forces())
        energies.append(atoms.get_potential_energy(force_consistent=force_consistent))
    return np.asarray(energies), np.asarray(forces)


def compare(panel, energy_eV, forces_eV_A):
    """Return per-geometry errors, retaining signed energy and normal-force errors."""
    e, f = np.asarray(energy_eV, float), np.asarray(forces_eV_A, float)
    ref_e, ref_f = panel["reference_energy_eV"], panel["reference_forces_eV_A"]
    if e.shape != ref_e.shape or f.shape != ref_f.shape:
        raise ValueError("Require one energy and a full set of force vectors per geometry")
    if not np.isfinite(e).all() or not np.isfinite(f).all():
        raise ValueError("Nonfinite result. Do not silently omit failed geometries")
    # Energy zeros differ between methods and stoichiometries. Compare only
    # to the matched preparation, including for the two endpoint snapshots.
    start = {g: i for i, g in enumerate(panel["group"]) if panel["frame"][i] == 0}
    de = e - ref_e
    df = f - ref_f
    for i, group in enumerate(panel["group"]):
        carbon = df[i, panel["carbon"][i]]
        silicon = df[i, panel["numbers"][i] == 14]
        yield dict(
            name=str(panel["name"][i]),
            split=str(panel["split"][i]),
            gap_eV=None if i == start[group] else float(de[i] - de[start[group]]),
            carbon_eV_A=float(np.linalg.norm(carbon)),
            normal_eV_A=float(carbon[2]),
            silicon_eV_A=float(np.linalg.norm(silicon, axis=1).mean()),
            rms_eV_A=float(np.sqrt(np.mean(df[i] ** 2))),
        )


def mesh_errors(panel, mesh):
    """Compare direct PW forces with a change of sampling computed in DZP.

    For "gamma" start at Γ and predict 2×2. For "dense" start at 2×2
    and predict 4×4. All three terms refer to exactly the same nuclei.
    """
    if mesh not in ("gamma", "dense"):
        raise ValueError("Expected gamma or dense")
    idx = panel[mesh + "_index"]
    pw = panel["reference_forces_eV_A"][idx]
    dzp = panel["dzp_forces_eV_A"][idx]
    change_pw = panel[mesh + "_pw_forces_eV_A"] - pw
    change_dzp = panel[mesh + "_dzp_forces_eV_A"] - dzp
    # Reversing both differences leaves the RMS unchanged.
    errors = np.stack((change_pw, change_pw - change_dzp))
    return idx, np.sqrt(np.mean(errors ** 2, axis=(2, 3))).T


def fixed_mix(panel):
    """Fit one conservative energy combination on six isolated frames only.

    Diagnostic interpolation between two providers. Its weight is not an
    event probability. The two providers must both run on each geometry.
    """
    selected = (panel["split"] == "isolated") & np.isin(panel["frame"], [0, 42, 104])
    groups = panel["group"][selected]
    frame = panel["frame"][selected]

    def targets(model):
        gaps = panel[model + "_energy_eV"][selected].copy()
        for group in np.unique(groups):
            same = groups == group
            gaps[same] -= gaps[same & (frame == 0)].item()
        forces = panel[model + "_forces_eV_A"][selected]
        return np.concatenate((gaps / 0.5, forces.ravel()))

    baseline = targets("dftb")
    direction = targets("mpa") - baseline
    weight = np.clip(direction @ (targets("reference") - baseline) / (direction @ direction), 0, 1)

    def mix(field):
        return (1 - weight) * panel["dftb_" + field] + weight * panel["mpa_" + field]

    return float(weight), mix("energy_eV"), mix("forces_eV_A")


def main():
    panel = load_panel()
    weight, panel["mix_energy_eV"], panel["mix_forces_eV_A"] = fixed_mix(panel)
    print("Fixed nuclei. Reference", panel["reference"])
    print(f"Exploratory mix uses {weight:.4f} MPA. Isolated rows include training inputs.")
    print("Energy gap MAE in eV. Mean force errors in eV/Å. No event probabilities.")
    print("split        model        gaps   MAE  frames   C norm   Si norm   mean RMS")
    for split in ("isolated", "two_si", "endpoints"):
        for model in ("dzp", "gfn1", "dftb", "mp_small", "mpa", "mix"):
            rows = compare(panel, panel[model + "_energy_eV"], panel[model + "_forces_eV_A"])
            group = [r for r in rows if r["split"] == split]
            gaps = [abs(r["gap_eV"]) for r in group if r["gap_eV"] is not None]
            force = [np.mean([r[k + "_eV_A"] for r in group]) for k in ("carbon", "silicon", "rms")]
            print(f"{split:12} {model:10} {len(gaps):5} {np.mean(gaps):6.3f} {len(group):6}"
                  f" {force[0]:8.3f} {force[1]:9.3f} {force[2]:10.3f}")
    print("Mean PW sampling error before and after the DZP correction (eV/Å)")
    for mesh in ("gamma", "dense"):
        idx, errors = mesh_errors(panel, mesh)
        for split in np.unique(panel["split"][idx]):
            group = errors[panel["split"][idx] == split]
            before, after = group.mean(axis=0)
            print(f"{mesh:8} {split:12} {len(group):3} {before:.5f}  {after:.5f}")


if __name__ == "__main__":
    main()
