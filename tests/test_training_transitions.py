import numpy as np
import pytest

from atomfab_gym.physics.geometry import masses
from atomfab_gym import StructureDesign, RunSettings
from atomfab_gym.environments.design import episode_target
from atomfab_gym.environments.lattice import Lattice
from atomfab_gym.simulation.training_transitions import ExchangeRates, Transitions, identify


def test_exclusive_outcomes_and_clash_check():
    rng = np.random.default_rng(21)
    rates = ExchangeRates((0,1,0), (1,0,0))
    assert [rates.draw(rng, i) for i in range(3)] == ["damage","exchange","miss"]
    with pytest.raises(ValueError):
        ExchangeRates((.9,1,1),(.2,0,0))
    lat = Lattice()
    bad = lat.positions.copy()
    bad[1] = bad[0]
    with pytest.raises(ValueError):
        identify(lat,bad)


def test_hybrid_atom_ids_masses_forces_and_short_md():
    lattice = Lattice()
    design = StructureDesign("one", 4, 3, (0,), initial=(1,))
    t = episode_target(design, RunSettings(), 9, manual=True)
    rng = np.random.default_rng(1)
    tr = Transitions(lattice, "hybrid")
    tr.reset(t, rng)
    si = 0
    c, = np.flatnonzero(tr.site_of_atom == t.sites[0])
    expected = tr.site_of_atom.copy()
    expected[[si,c]] = expected[[c,si]]
    tr.apply(si,t.sites[0],0,rng,ExchangeRates())
    assert tr.verify() and tr.last_relaxation_fs == 1.
    np.testing.assert_array_equal(tr.site_of_atom, expected)
    np.testing.assert_array_equal(tr.sim.state.mass[:,0], masses(tr.species))
    np.testing.assert_allclose(tr.forces,tr.sim.model.checked(tr.positions)[1],atol=1e-8)
    assert np.isfinite(tr.forces).all()
    assert not np.array_equal(tr.positions,lattice.positions[expected])
