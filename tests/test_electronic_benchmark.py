"""Offline checks for the matched electronic panel, with no electronic solver."""
from pathlib import Path

import numpy as np
import pytest

from examples.electronic_benchmark import compare, evaluate, fixed_mix, load_panel, mesh_errors


def test_reference_panel_pairs_and_force_signs():
    data = load_panel()
    assert len(set(data["name"])) == 32
    assert set(data["group"][data["split"] == "isolated"]) == {"exchange", "damage"}
    assert data["positions_A"].shape == (32, 48, 3)
    assert np.all(data["numbers"][np.arange(32), data["carbon"]] == 6)
    for group in np.unique(data["group"]):
        same = data["group"] == group
        assert np.count_nonzero(data["frame"][same] == 0) == 1
        assert len(set(data["split"][same])) == 1
        for key in ("numbers", "box_A", "carbon"):
            assert np.all(data[key][same] == data[key][same][0])

    e = data["reference_energy_eV"].copy()
    f = data["reference_forces_eV_A"].copy()
    e += np.unique(data["group"], return_inverse=True)[1] * 100
    e[1] -= 0.5
    f[1, data["carbon"][1], 2] -= 3
    rows = list(compare(data, e, f))
    assert rows[0]["gap_eV"] is None
    assert rows[1]["gap_eV"] == pytest.approx(-0.5)
    assert rows[1]["normal_eV_A"] == pytest.approx(-3)
    assert rows[1]["carbon_eV_A"] == pytest.approx(3)
    assert rows[1]["silicon_eV_A"] == 0
    assert all(abs(r["gap_eV"] or 0) < 1e-10 for r in rows[2:])
    f[-1, 0, 0] = np.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        list(compare(data, e, f))


def test_mesh_transfer_on_matched_frames():
    data = load_panel()
    idx, errors = mesh_errors(data, "gamma")
    transfer = errors[data["split"][idx] != "isolated"]
    assert transfer.shape == (12, 2)
    np.testing.assert_allclose(transfer.mean(axis=0), [0.21885, 0.00538], atol=1e-5)
    idx, errors = mesh_errors(data, "dense")
    assert len(idx) == 4
    np.testing.assert_allclose(errors.mean(axis=0), [0.01981, 0.00233], atol=1e-5)


def test_mix_ignores_labels_outside_the_six_fitting_inputs():
    panel = load_panel()
    weight, e, f = fixed_mix(panel)
    assert weight == pytest.approx(0.5344441652642434)
    selected = {"exchange0", "exchange42", "exchange104", "damage0", "damage42", "damage104"}
    held_out = [n not in selected for n in panel["name"]]
    panel["reference_energy_eV"][held_out] = np.nan
    panel["reference_forces_eV_A"][held_out] = np.nan
    other, other_e, other_f = fixed_mix(panel)
    assert weight == other
    np.testing.assert_array_equal(e, other_e)
    np.testing.assert_array_equal(f, other_f)


def test_electronic_calculations_have_independent_starting_states():
    pytest.importorskip("ase")

    panel = load_panel()
    calls = iter(range(len(panel["name"])))

    class Provider:
        def __init__(self):
            self.index = next(calls)

        def get_forces(self, atoms):
            i = self.index
            np.testing.assert_array_equal(atoms.positions, panel["positions_A"][i])
            np.testing.assert_array_equal(atoms.numbers, panel["numbers"][i])
            np.testing.assert_array_equal(atoms.pbc, panel["pbc"])
            np.testing.assert_allclose(atoms.cell.lengths(), panel["box_A"][i])
            return panel["reference_forces_eV_A"][i]

        def get_potential_energy(self, atoms, force_consistent):
            assert force_consistent
            return panel["reference_energy_eV"][self.index]

    e, f = evaluate(panel, Provider)
    np.testing.assert_array_equal(e, panel["reference_energy_eV"])
    np.testing.assert_array_equal(f, panel["reference_forces_eV_A"])


def test_interaction_contrasts_match_the_exchanged_coordinates():
    path = Path(__file__).resolve().parents[1] / "examples" / "electronic_interactions.npz"
    with np.load(path, allow_pickle=False) as arrays:
        data = dict(arrays)
    assert np.all(data["time_fs"] == 64)
    np.testing.assert_array_equal(data["group"], ["iso"] * 4 + ["ring"] * 4)
    for start, carbon in [(0, 32), (4, 33)]:
        rows = slice(start, start + 4)
        np.testing.assert_array_equal(data["frame"][rows], np.arange(4))
        assert np.all(data["carbon"][rows] == carbon)
        assert np.all(data["numbers"][rows, carbon] == 6)
        archived, moved_carbon, moved_sheet, free = data["positions_A"][rows]
        assert np.linalg.norm(free[carbon] - archived[carbon]) > 0.1
        expected = archived.copy()
        expected[carbon] = free[carbon]
        np.testing.assert_array_equal(moved_carbon, expected)
        expected = free.copy()
        expected[carbon] = archived[carbon]
        np.testing.assert_array_equal(moved_sheet, expected)

    energy = data["reference_energy_eV"]
    weights = [1, -1, -1, 1]
    contrast = energy.reshape(2, 4) @ weights
    np.testing.assert_allclose(contrast, [-1.488395, 0.651636], atol=1e-6)
    shifted = energy + 7 * data["carbon_from_mix"] - 3 * data["sheet_from_mix"]
    np.testing.assert_allclose(shifted.reshape(2, 4) @ weights, contrast)
