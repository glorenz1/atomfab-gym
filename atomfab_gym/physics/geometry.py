from typing import NamedTuple

import numpy as np


def rotation(degrees):
    """Positive xy rotation is clockwise on a display with y increasing down."""
    a = np.deg2rad(degrees)
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


class Configuration(NamedTuple):
    positions: np.ndarray
    species: np.ndarray
    box: np.ndarray


def create_graphene(nx=6, ny=4, bond_length=1.42, vacuum=30.0):
    """Rectangular periodic cell. Vacuum denotes the full repeat distance in z (Å)."""
    if any(not isinstance(n, (int, np.integer)) or n < 1 for n in (nx, ny)):
        raise ValueError("nx and ny must be positive integers")
    if not np.isfinite([bond_length, vacuum]).all() or min(bond_length, vacuum) <= 0:
        raise ValueError("Cell lengths must be positive and finite")
    b = bond_length
    w, h = np.sqrt(3) * b, 3 * b
    basis = np.array([[0, 0], [0, b], [w / 2, 1.5*b], [w / 2, 2.5*b]])
    xy = np.concatenate([basis + [w*(i+0.25), h*j+b/4]
                         for i in range(nx) for j in range(ny)])
    return Configuration(np.column_stack([xy, np.full(len(xy), vacuum/2)]),
                         np.full(len(xy), 6, dtype=int), np.array([nx*w, ny*h, vacuum]))


def add_substitutional_si(positions, species, atom_index):
    """Return copies of positions and atomic numbers with selected C sites replaced."""
    z = np.array(species, copy=True)
    ids = np.atleast_1d(atom_index)
    if np.shape(positions) != (len(z), 3) or z.ndim != 1 or not np.isin(z, [6, 14]).all():
        raise ValueError("Expected matching positions and C/Si atomic numbers")
    if ids.ndim != 1 or ids.dtype.kind not in "iu" or np.any((ids < 0) | (ids >= len(z))):
        raise ValueError("Invalid substitution index")
    if len(np.unique(ids)) != len(ids) or np.any(z[ids] != 6):
        raise ValueError("Each selected site must be a distinct carbon atom")
    z[ids] = 14
    return np.array(positions, copy=True), z


def masses(species):
    if not np.isin(species, [6, 14]).all():
        raise ValueError("Only C and Si are supported")
    return np.where(np.asarray(species) == 6, 12.011, 28.085)


def bond_cutoff(bond, species, rows=slice(None)):
    """Existing graphene first-shell threshold in Å, optionally in row blocks."""
    threshold = bond * (1 + np.sqrt(3)) / 2
    if species is None:
        return threshold
    z = np.asarray(species)
    # ASE covalent radii (Å). The archived C/Si classifiers need only these two.
    if np.all((z == 6) | (z == 14)):
        radii = np.where(z == 6, .76, 1.11)
    else:
        from ase.data import covalent_radii
        radii = covalent_radii[z]
    return np.maximum(threshold, 1.10 * (radii[rows, None] + radii[None, :]))


def minimum_image(delta, box):
    return delta - box * np.rint(delta / box)
