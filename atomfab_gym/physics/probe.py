"""Spatial direct-beam model and moving-nucleus elastic collisions for irradiation."""
from dataclasses import dataclass

import numpy as np

from .beam_model import (ELECTRON_REST_EV, incident_electrons, FINE_STRUCTURE,
                         LIGHT_SPEED_A_FS, U_REST_EV)

HBAR_C_EV_A = 1973.269804
BOHR_A = 0.52917721


def beam_coordinates(displacement, axis, box, pbc):
    """Depth and transverse offset in the probe frame, choosing the local slab image."""
    axis = unit_axis(axis)
    offset = displacement
    if not pbc[2] and abs(axis[2]) > 1e-8:
        offset = displacement - (displacement[..., 2:3] / axis[2]) * axis
    delta = displacement - pbc * box * np.rint(offset / box)
    depth = delta @ axis
    return depth, delta - depth[..., None] * axis


def unit_axis(direction):
    axis = np.asarray(direction, dtype=float)
    norm = np.linalg.norm(axis)
    if axis.shape != (3,) or not np.isfinite(norm) or norm == 0:
        raise ValueError("A beam direction requires three finite components and nonzero length")
    return axis / norm


@dataclass(frozen=True)
class ScanningProbe:
    """Gaussian beam waist perpendicular to the optical axis, plus incoherent aperture loss."""
    current_pA: float = 35.0
    dwell_s_per_unit: float = 0.001
    fwhm_A: float = 1.1
    convergence_mrad: float = 30.
    min_angle_deg: float = 75.

    def __post_init__(self):
        scalars = (self.current_pA, self.dwell_s_per_unit, self.fwhm_A, self.convergence_mrad,
                   self.min_angle_deg)
        if not np.isfinite(scalars).all() or self.current_pA < 0 or min(self.dwell_s_per_unit, self.fwhm_A) <= 0:
            raise ValueError("Invalid current, dwell or probe width")
        if not 0 <= self.convergence_mrad < 1000 * np.pi / 2 or not 0 <= self.min_angle_deg <= 180:
            raise ValueError("Invalid convergence or scattering angle")

    def flux(self, positions, focus, axis, box, pbc, loss_cross_sections):
        """Return local electrons/(Å² s) and primary-beam transmission at each nucleus."""
        depth, transverse = beam_coordinates(positions - focus, axis, box, pbc)
        waist = self.fwhm_A / np.sqrt(8 * np.log(2))
        variance = waist**2 + (depth * np.tan(self.convergence_mrad / 1000))**2
        density = np.exp(-np.sum(transverse**2, axis=1) / (2 * variance)) / (2 * np.pi * variance)
        order = np.argsort(depth)
        upstream_count = np.searchsorted(depth[order], depth - 1e-8, side="left")
        opacity = np.r_[0., np.cumsum((density * loss_cross_sections)[order])]
        transmission = np.exp(-opacity[upstream_count])
        return incident_electrons(self.current_pA, 1.) * density * transmission, transmission


class ElasticCollisions:
    """Screened McKinley–Feshbach dσ/dΩ in the two-body center of momentum (Geant4 eqs. 108–117)."""
    def __init__(self, beam_keV, axis, mass_u, atomic_numbers, velocities_A_fs):
        self.axis = axis = unit_axis(axis)
        self.mass_eV = mass_u * U_REST_EV
        self.atom_beta = velocities_A_fs / LIGHT_SPEED_A_FS
        self.atom_gamma = 1 / np.sqrt(1 - np.sum(self.atom_beta**2, axis=1))
        self.electron_E = ELECTRON_REST_EV + beam_keV * 1000
        self.electron_p = np.sqrt(beam_keV * 1000 * (self.electron_E + ELECTRON_REST_EV))
        # Electron energy in the instantaneous rest frame of each target.
        rest_E = self.atom_gamma * (self.electron_E - self.electron_p * (self.atom_beta @ axis))
        rest_p = np.sqrt((rest_E - ELECTRON_REST_EV) * (rest_E + ELECTRON_REST_EV))
        invariant_mass = np.sqrt(self.mass_eV**2 + ELECTRON_REST_EV**2 + 2 * self.mass_eV * rest_E)
        self.cm_p = self.mass_eV * rest_p / invariant_mass
        beta = rest_p / rest_E
        self.beta2 = beta**2
        length = 0.88534 * BOHR_A / np.cbrt(atomic_numbers)
        self.screen = (HBAR_C_EV_A / (2 * self.cm_p * length))**2 * (
            1.13 + 3.76 * (FINE_STRUCTURE * atomic_numbers / beta)**2)
        self.a = np.pi * FINE_STRUCTURE * atomic_numbers * beta
        relative_flux = rest_p / (self.atom_gamma * self.electron_p)
        self.scale = np.pi * (atomic_numbers * FINE_STRUCTURE * HBAR_C_EV_A / (self.cm_p * beta))**2 * relative_flux

    def cross_section(self, xmin, *, atom=None):
        """Effective lab rate per unit electron fluence, integrated from sin²(θmin/2) to 1."""
        index = slice(None) if atom is None else atom
        s, a = self.screen[index], self.a[index]
        root = np.sqrt(xmin)
        i0 = (1 - xmin) / ((s + xmin) * (1 + s))
        i1 = np.log1p((1 - xmin) / (s + xmin)) - s * i0
        ih = (np.arctan2(np.sqrt(s) * (1-root), s + root) / np.sqrt(s)
              - 1 / (1 + s) + root / (s + xmin))
        return self.scale[index] * (i0 - (self.beta2[index] + a) * i1 + a * ih)

    def sample(self, rng, atom, xmin):
        """Draw a screened scattering angle, then boost the nuclear impulse to the lab."""
        x, phi = self.sample_angles(rng, atom, xmin)
        return self.impulse(atom, x, phi)

    def sample_angles(self, rng, atom, xmin):
        """Sample sin²(theta_CM/2) and azimuth using the same differential cross section."""
        s, a = self.screen[atom], self.a[atom]
        while True:
            inverse = 1/(1+s) + rng.random() * (1/(xmin+s) - 1/(1+s))
            x = np.clip(1/inverse - s, xmin, 1.)
            weight = 1 - self.beta2[atom] * x + a * np.sqrt(x) * (1 - np.sqrt(x))
            if rng.random() * (1 + a/4) <= weight:
                break
        return x, rng.uniform(0, 2*np.pi)

    def impulse(self, atom, x, phi):
        """Return Δv (Å/fs) from exact elastic CM kinematics in the nonrelativistic MD mass units."""
        mass = self.mass_eV[atom]
        atom_E = self.atom_gamma[atom] * mass
        incoming = self.electron_p * self.axis
        boost = (incoming + atom_E * self.atom_beta[atom]) / (self.electron_E + atom_E)
        gamma = 1 / np.sqrt(1 - boost @ boost)
        factor = gamma**2 / (gamma + 1)
        cm_in = incoming + (factor * (incoming @ boost) - gamma * self.electron_E) * boost
        normal = cm_in / np.linalg.norm(cm_in)
        basis = np.eye(3)[np.argmin(abs(normal))]
        transverse = np.cross(normal, basis)
        transverse /= np.linalg.norm(transverse)
        azimuth = transverse * np.cos(phi) + np.cross(normal, transverse) * np.sin(phi)
        q_cm = self.cm_p[atom] * (2*x*normal - 2*np.sqrt(x*(1-x))*azimuth)
        q_lab = q_cm + factor * (q_cm @ boost) * boost
        return q_lab / mass * LIGHT_SPEED_A_FS
