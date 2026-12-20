import numpy as np
import pytest
from scipy.integrate import quad

from atomfab_gym.physics.probe import ElasticCollisions, ScanningProbe
from atomfab_gym.physics.beam_model import site_fluence_e_A2, ELECTRON_REST_EV, LIGHT_SPEED_A_FS, U_REST_EV


def test_probe_footprint_tilt_depth_and_periodic_images():
    probe = ScanningProbe(fwhm_A=1.3)
    positions = np.array([[0., 0., 0.], [1., 0., 0.], [0., 0., 2.], [9., 0., 0.]])
    box = np.full(3, 10.)
    pbc = np.array([True, True, False])
    focus = np.zeros(3)
    axis = np.array([0., 0., 1.])
    flux, trans = probe.flux(positions, focus, axis, box, pbc, np.full(4, 0.2))
    assert flux[0] > flux[1] > 0
    assert flux[1] == pytest.approx(flux[3])
    assert trans[0] == trans[1] == trans[3] == 1 and 0 < trans[2] < 1
    tilted, _ = probe.flux(positions, focus, np.array([0.8,0.,0.6]), box, pbc, np.zeros(4))
    assert tilted[1] > flux[1]
    displaced, _ = probe.flux(positions, np.array([1.,0.,0.]), axis, box, pbc, np.zeros(4))
    assert displaced[1] > displaced[0]


def test_screened_rate_and_moving_target_conservation():
    axis = np.array([0.6, 0., 0.8])
    masses = np.array([12., 28.])
    velocities = np.array([[.03,-.01,.04], [-.02,.01,-.04]])
    kernel = ElasticCollisions(60, axis, masses, np.array([6,14]), velocities)
    for j in (0,1):
        s, a, b2 = kernel.screen[j], kernel.a[j], kernel.beta2[j]
        for lower in (0., .4, .95):
            integral = quad(lambda x: (1-b2*x+a*(np.sqrt(x)-x))/(s+x)**2, lower, 1)[0]
            assert kernel.cross_section(lower)[j] == pytest.approx(integral*kernel.scale[j], rel=1e-8)
        assert kernel.cross_section(1.)[j] == 0
        mass = masses[j]*U_REST_EV
        q = kernel.impulse(j,.8,.4) * mass/LIGHT_SPEED_A_FS
        p0 = kernel.atom_gamma[j]*mass*velocities[j]/LIGHT_SPEED_A_FS
        energy_gain = (2*p0@q + q@q)/(np.hypot(mass,np.linalg.norm(p0+q)) + kernel.atom_gamma[j]*mass)
        energy_loss = kernel.electron_E - np.hypot(ELECTRON_REST_EV,np.linalg.norm(kernel.electron_p*axis-q))
        assert energy_gain == pytest.approx(energy_loss,abs=1e-8)
    fixed = ElasticCollisions(60, axis, masses, np.array([6,14]), velocities*0)
    assert not np.array_equal(fixed.impulse(0,.8,.4),kernel.impulse(0,.8,.4))
    assert kernel.cross_section(.4)[1] > 0


def test_measured_dose_conversion():
    # One electron over a two-Å² area, with half the beam landing on that site.
    assert site_fluence_e_A2(1.602176634e-7, 1, 0.5, 2) == pytest.approx(0.25)
    assert site_fluence_e_A2(dwell_s=0.1) == 2 * site_fluence_e_A2(dwell_s=0.05)
    with pytest.raises(ValueError):
        site_fluence_e_A2(target_fraction=1.1)
