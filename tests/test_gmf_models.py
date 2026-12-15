from __future__ import absolute_import, division, print_function
import numpy as np
import os
import gammaALPs
from numpy.testing import assert_allclose
from gammaALPs.bfields import gmf
import pytest


@pytest.fixture(scope='module')
def jansson_file(request, tmpdir_factory):
    path = tmpdir_factory.mktemp('tmp')

    outfile = os.path.join(path, "jansson_field_test.npy")
    url = 'https://raw.githubusercontent.com/me-manu/gammaALPs/master/data/jansson_field_test.npy'
    os.system('curl -o %s -OL %s' % (outfile, url))
    request.addfinalizer(lambda: path.remove(rec=1))

    return outfile


@pytest.fixture(scope='module')
def pshirkov_file(request, tmpdir_factory):
    path = tmpdir_factory.mktemp('tmp')

    outfile = os.path.join(path, "pshirkov_field_test.npy")
    url = 'https://raw.githubusercontent.com/me-manu/gammaALPs/master/data/pshirkov_field_test.npy'
    os.system('curl -o %s -OL %s' % (outfile, url))
    request.addfinalizer(lambda: path.remove(rec=1))

    return outfile


@pytest.fixture(scope='module')
def uf23_file(request, tmpdir_factory):
    path = tmpdir_factory.mktemp('tmp')

    outfile = os.path.join(path, "uf23_field_test.npy")
    # url = 'https://raw.githubusercontent.com/FriedL12/gammaALPs/gmf-unger-farrar/data/uf23_field_test.npy'
    url = 'https://raw.githubusercontent.com/me-manu/gammaALPs/master/data/uf23_field_test.npy'
    os.system('curl -o %s -OL %s' % (outfile, url))
    request.addfinalizer(lambda: path.remove(rec=1))

    return outfile


def test_jansson(jansson_file):

    # 3D coordinates for galacto centric coordinate sys
    x = np.linspace(-20., 20., 300)
    y = np.linspace(-20., 20., 300)
    z = np.linspace(-20., 20., 300)
    xx, yy, zz = np.meshgrid(x, y, z, indexing='ij')

    # rho and phi component
    rr = np.sqrt(xx ** 2. + yy ** 2.)  # rho component
    pp = np.arctan2(yy, xx)  # phi component

    # index for z = 0 plane
    idz = np.argmin(np.abs(z))

    # index for y = 0 plane
    idy = np.argmin(np.abs(y))

    jansson = gmf.GMF()

    # disk component
    Bdisk = np.zeros_like(rr[..., idz])
    for i, r in enumerate(rr[..., idz]):
        b = jansson.Bdisk(rho=r, phi=pp[:, i, idz], z=zz[:, i, idz])
        Bdisk[:, i] = b[1] * gmf.signum(b[0][1, :])

    # halo component
    Bhalo = np.zeros_like(xx[:, idy, :])
    for i, xi in enumerate(xx[:, idy, :]):
        b = jansson.Bhalo(rho=np.sqrt(xi ** 2. + y[idy] ** 2.),
                          z=zz[i, idy, :])
        Bhalo[:, i] = b[1]

    # X component
    BX = np.zeros_like(xx[:, idy, :])
    for i, xi in enumerate(xx[:, idy, :]):
        b = jansson.BX(rho=np.sqrt(xi ** 2. + y[idy] ** 2.),
                       z=zz[i, idy, :])
        BX[:, i] = b[1]

    # uncomment these lines if you need to regenerate the files
    #jansson_file = os.path.join(os.path.dirname(os.path.dirname(gammaALPs.__file__)),
    #                            "data/jansson_field_test.npy")
    #np.save(jansson_file,
    #        {"X": BX, "halo": Bhalo, "disk": Bdisk})

    compare_fields = np.load(jansson_file, allow_pickle=True).flat[0]

    assert_allclose(BX, compare_fields["X"], rtol=1e-6)
    assert_allclose(Bdisk, compare_fields["disk"], rtol=1e-6)
    assert_allclose(Bhalo, compare_fields["halo"], rtol=1e-6)


def test_pshirkov(pshirkov_file):

    # 3D coordinates for galacto centric coordinate sys
    x = np.linspace(-20., 20., 300)
    y = np.linspace(-20., 20., 300)
    z = np.linspace(-20., 20., 300)
    xx, yy, zz = np.meshgrid(x, y, z, indexing='ij')

    # rho and phi component
    rr = np.sqrt(xx ** 2. + yy ** 2.)  # rho component
    pp = np.arctan2(yy, xx)  # phi component

    # index for z = 0 plane
    idz = np.argmin(np.abs(z))

    # index for y = 0 plane
    idy = np.argmin(np.abs(y))

    pshirkov = gmf.GMFPshirkov(model='ASS')

    # disk component
    Bdisk = np.zeros_like(rr[..., idz])
    for i, r in enumerate(rr[..., idz]):
        b = pshirkov.Bdisk(rho=r, phi=pp[:, i, idz], z=zz[:, i, idz])
        Bdisk[:, i] = b[1] * gmf.signum(b[0][1, :])

    # halo component
    Bhalo = np.zeros_like(xx[:, idy, :])
    for i, xi in enumerate(xx[:, idy, :]):
        b = pshirkov.Bhalo(rho=np.sqrt(xi ** 2. + y[idy] ** 2.),
                          z=zz[i, idy, :])
        Bhalo[:, i] = b[1]

    # uncomment these lines if you need to regenerate the files
    #pshirkov_file = os.path.join(os.path.dirname(os.path.dirname(gammaALPs.__file__)),
                                 #"data/pshirkov_field_test.npy")
    #np.save(pshirkov_file,
            #{"halo": Bhalo, "disk": Bdisk})

    compare_fields = np.load(pshirkov_file, allow_pickle=True).flat[0]

    assert_allclose(Bdisk, compare_fields["disk"], rtol=1e-6)
    assert_allclose(Bhalo, compare_fields["halo"], rtol=1e-6)


def test_uf23(uf23_file):

    # 3D coordinates for galacto centric coordinate sys
    x = np.linspace(-20., 20., 300)
    y = np.linspace(-20., 20., 300)
    z = np.linspace(-20., 20., 300)
    xx, yy, zz = np.meshgrid(x, y, z, indexing='ij')

    # rho and phi component
    rr = np.sqrt(xx ** 2. + yy ** 2.)  # rho component
    pp = np.arctan2(yy, xx)  # phi component

    # index for z = 0 plane
    idz = np.argmin(np.abs(z))

    # index for y = 0 plane
    idy = np.argmin(np.abs(y))

    models = ['base', 'expX', 'neCL', 'twistX', 'nebCor', 'cre10', 'synCG', 'spur']
    uf23 = []
    for model in models:
        uf23.append(gmf.UF23(model=model))

    # disk component
    Bdisk = np.zeros((len(models), *rr[...,idz].shape))
    for k in range(len(models)):
        for i, r in enumerate(rr[..., idz]):
            b = uf23[k].Bdisk(rho=r, phi=pp[:, i, idz], z=zz[:, i, idz])
            Bdisk[k][:, i] = b[1] * gmf.signum(b[0][1, :])

    # halo component
    Bhalo = np.zeros((len(models), *xx[:, idy, :].shape))
    for k in range(len(models)):
        for i, xi in enumerate(xx[:, idy, :]):
            b = uf23[k].Bhalo(rho=np.sqrt(xi ** 2. + y[idy] ** 2.),
                              z=zz[i, idy, :])
            Bhalo[k][:, i] = b[1]

    # uncomment these lines if you need to regenerate the files
    #uf23_file = os.path.join(os.path.dirname(os.path.dirname(gammaALPs.__file__)),
                                 #"data/uf23_field_test.npy")
    #np.save(uf23_file,
            #{"halo": Bhalo, "disk": Bdisk})

    compare_fields = np.load(uf23_file, allow_pickle=True).flat[0]

    assert_allclose(Bdisk, compare_fields["disk"], rtol=1e-6)
    assert_allclose(Bhalo, compare_fields["halo"], rtol=1e-6)

def troitsky23_field(x, y, z, theta0):
    """
    Host-galaxy field of Troitsky (2023), Appendix A, in Cartesian coordinates (Bx, By, Bz) in muG,
    written independently of gmf.GMFPshirkovModified. The source is at x > 0 in this frame.
    """
    B0, B0H, B1, p = 4.39, 2.19, 2.19, np.radians(-6.)
    R, Rc, Rlim, z0, R0H, z0H, z11H, z12H, Rc1, a, LX = (4.165, 2.94, 9.8, 0.49, 3.92, 0.637,
                                                         0.1225, 0.196, 1.225, 0.065, 14.7)
    r, th = np.hypot(x, y), np.arctan2(y, x)
    b = B0 * R / (np.maximum(r, Rc) * np.cos(theta0))
    Bd = b * np.cos(th - np.log(np.maximum(r, Rc1) / R) / np.tan(p) + theta0) * np.exp(-np.abs(z) / z0)
    z1H = np.where(r < Rc, z11H, z12H)
    BH = np.sign(z) * B0H / (1. + ((np.abs(z) - z0H) / z1H) ** 2.) * r / R0H * np.exp(1. - r / R0H)
    outside = r ** 2. + z ** 2. > Rlim ** 2.
    Bd[outside] = 0.
    BH[outside] = 0.
    r1 = 1. / (1. + a * z ** 2.)
    BrX = 2. * a * r1 ** 3. * r * z * B1 * np.exp(-r1 * r / LX)
    BzX = r1 ** 2. * B1 * np.exp(-r1 * np.maximum(r, Rc1) / LX)
    Br = Bd * np.sin(p) + BrX
    Bt = Bd * np.cos(p) + BH
    return Br * np.cos(th) - Bt * np.sin(th), Br * np.sin(th) + Bt * np.cos(th), BzX


@pytest.mark.parametrize("l", [-90., 90.])
def test_pshirkov_modified_spiral_host(l):
    """Transverse field along the line of sight of the SpiralHost module vs. Troitsky (2023)"""
    from gammaALPs.core import Source, ALP, ModuleList
    theta0, x_src, z_src = np.radians(80.), 0.48, 0.44
    src = Source(z=0.151, l=l, b=0.)
    ml = ModuleList(ALP(m=100., g=6.), src, pin=np.diag((1., 1., 0.)) * 0.5, EGeV=np.array([1e4]))
    ml.add_propagation("SpiralHost", 0, model='pshirkov-modified', source=src, theta0=theta0,
                       Rsun=x_src, z_src=z_src, int_steps=200, rho_max=9.8, zmax=9.8)
    host = ml.modules["MixGMF"]
    # gammaALPs frame is rotated by 180 deg w.r.t. Troitsky's frame: y_paper = -s sin(l)
    y = -host.r * np.sin(np.radians(l))
    Bx, By, Bz = troitsky23_field(np.full_like(y, x_src), y, np.full_like(y, z_src), theta0)
    # basis vectors: e_l = -sign(l) e_x(paper), e_b = -e_z
    assert_allclose(host.B * np.cos(host.psi), np.sign(l) * Bx, atol=1e-10)
    assert_allclose(host.B * np.sin(host.psi), -Bz, atol=1e-10)
    assert host.EGeV[0] == pytest.approx(1e4 * 1.151)
