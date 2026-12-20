"""Large-angle elastic electron scattering at normal incidence. Lengths in Å."""
import numpy as np

ELECTRON_REST_EV = 510_998.95
U_REST_EV = 931_494_102.42
LIGHT_SPEED_A_FS = 2997.92458
ELECTRON_RADIUS_A = 2.81794032e-5
FINE_STRUCTURE = 1 / 137.035999

ELEMENTARY_CHARGE_C = 1.602176634e-19
GRAPHENE_AREA_PER_ATOM_A2 = 3 * np.sqrt(3) * 1.42**2 / 4


def incident_electrons(current_pA, dwell_s):
    """Expected incident electron count before spatial weighting or scattering."""
    return current_pA * 1e-12 * dwell_s / ELEMENTARY_CHARGE_C


def site_fluence_e_A2(current_pA=35.0, dwell_s=0.05, target_fraction=0.26,
                      site_area_A2=GRAPHENE_AREA_PER_ATOM_A2):
    """Mean fluence across one carbon site, assuming a stationary, centered probe.

    Current and target fraction follow Tripathi et al., doi:10.1021/acs.nanolett.8b02406.
    The 50 ms dwell is an RL control choice. Supply instrument-specific values as available.
    """
    if not np.isfinite([current_pA, dwell_s, target_fraction, site_area_A2]).all():
        raise ValueError("Expected finite probe settings")
    if min(current_pA, dwell_s) < 0 or not 0 <= target_fraction <= 1 or site_area_A2 <= 0:
        raise ValueError("Invalid current, dwell time, target fraction or site area")
    return incident_electrons(current_pA, dwell_s) * target_fraction / site_area_A2


def max_recoil_eV(beam_keV, mass_u):
    if not np.isfinite([beam_keV, mass_u]).all() or min(beam_keV, mass_u) <= 0:
        raise ValueError("Beam energy and target mass must be finite and positive")
    K = 1000 * beam_keV
    return 2 * K * (K + 2 * ELECTRON_REST_EV) / (mass_u * U_REST_EV)
