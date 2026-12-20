from dataclasses import replace
import numpy as np
import pytest
from atomfab_gym.physics import literature_rates as lr
from atomfab_gym.physics.beam_model import max_recoil_eV, ELEMENTARY_CHARGE_C
from atomfab_gym.physics.probe import ScanningProbe


@pytest.mark.parametrize("energy",[50,55,60,65])
def test_threshold_window_and_convergence(energy):
    raw=[lr.cross_section(energy,t) for t in lr.FIT]
    np.testing.assert_allclose(raw,[lr.cross_section(energy,t,order=128) for t in lr.FIT],rtol=1e-10)
    exclusive=lr.event_sections(energy)
    assert np.all(np.isfinite(exclusive)) and np.all(exclusive>0)
    assert exclusive.sum()==pytest.approx(raw[0],rel=1e-13,abs=0)
    assert lr.maximum_energy(energy,12.,0.)==pytest.approx(max_recoil_eV(energy,12.))
    assert lr.maximum_energy(energy,12.,800)>lr.maximum_energy(energy,12.,0.)
    assert lr.cross_section(energy,25.,variance=0.)==0
    assert lr.cross_section(energy,lr.FIT[0],mass_u=13.) < raw[0]
    assert lr.velocity_variance('classical')<lr.VZ2
    with pytest.raises(ValueError):lr.velocity_variance('phonon',13.)


def test_flux_integral_and_periodic_site_hazards():
    p=ScanningProbe(fwhm_A=lr.EFFECTIVE_FWHM_A);box=np.array([24,24,30])
    xy=np.arange(-12,12,.2);x,y=np.meshgrid(xy,xy)
    pos=np.column_stack((x.ravel(),y.ravel(),0*x.ravel()))
    axis=np.array([0.,0.,1.]);focus=np.zeros(3);pbc=np.array([True,True,False])
    f,_=p.flux(pos,focus,axis,box,pbc,np.zeros(len(pos)))
    assert f.sum()*.2**2==pytest.approx(p.current_pA*1e-12/ELEMENTARY_CHARGE_C,rel=1e-10)
    small=np.array([4.,4.,30.])
    xy=np.arange(-2,2,.05);x,y=np.meshgrid(xy,xy)
    samples=np.column_stack((x.ravel(),y.ravel(),0*x.ravel()))
    tiled=lr.normal_flux(p,samples,focus,small,pbc)
    assert tiled.sum()*.05**2==pytest.approx(p.current_pA*1e-12/ELEMENTARY_CHARGE_C,rel=1e-12)
    at=np.array([[0.,0,0],[1.4,0,0]])
    r=lr.site_hazards(p,at,focus,box,pbc,60)
    assert r[0,0]>r[1,0]>0
    np.testing.assert_allclose(r,lr.site_hazards(p,at,focus+[24,0,0],box,pbc,60))
    assert not lr.site_hazards(replace(p,current_pA=0),at,focus,box,pbc,60).any()
