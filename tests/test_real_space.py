"""Tests of the real-space galaxy model on made-up halo tables (no emulator, no simulation).

    micromamba run -n cosemu python3 -m pytest -q        (from the repository root)
"""
import numpy as np
import pytest
from scipy.integrate import quad

import freyja
from freyja.halo_tables import HaloTables, RAW_MOMENTS, central_moments
from freyja.one_halo import nfw_pair_profile, nfw_profile

HOD = dict(logMcut=13.2, logM1=13.9, alpha=1.0, sigma=0.2, kappa=1.0)


def toy_cumulative(logm):
    """A smooth n(>= M) with a power law and an exponential cut, (Mpc/h)^-3."""
    m = 10.0 ** (np.asarray(logm, float) - 14.3)
    return 2.0e-5 * m**-0.9 * np.exp(-m)


def toy_tables(higher=True):
    edges = np.round(np.arange(12.5, 15.0 + 1e-9, 0.1), 6)
    r_edges = np.geomspace(0.1, 60.0, 41)
    r = np.sqrt(r_edges[1:] * r_edges[:-1])
    centre = 0.5 * (edges[1:] + edges[:-1])
    bias = 1.0 + 0.9 * (centre - 12.5)
    radius = 0.25 * 10.0 ** ((centre - 13.0) / 3.0)                               # a halo radius in Mpc/h
    xi_mm = (r / 5.0) ** -1.8
    xi = bias[:, None, None] * bias[None, :, None] * xi_mm[None, None, :]
    inside = r[None, None, :] < (radius[:, None, None] + radius[None, :, None])  # halo exclusion
    xi = np.where(inside, -1.0, xi)
    shape = xi.shape
    m10 = -250.0 * (r / 10.0) ** -0.5 * 0.5 * (bias[:, None, None] + bias[None, :, None]) * np.ones(shape)
    c20 = (300.0**2 * (1.0 + 2.0 / (1.0 + r / 3.0))) * np.ones(shape)
    c02 = 0.8 * c20
    moments = {"m10": m10, "c20": c20, "c02": c02}
    if higher:
        moments.update({"c30": -0.2 * c20**1.5, "c12": -0.1 * c20**1.5, "c40": 4.0 * c20**2, "c22": 1.2 * c20 * c02,
                        "c04": 3.5 * c02**2})
    moments = {k: np.where(inside, np.nan, v) for k, v in moments.items()}
    grid = np.round(np.linspace(edges[0], edges[-1], int(round((edges[-1] - edges[0]) / 0.005)) + 1), 6)
    n_e = toy_cumulative(edges)
    return HaloTables.from_mass_bins(r=r, r_edges=r_edges, mass_edges=edges, n_bin=n_e[:-1] - n_e[1:], xi_hh=xi,
                                     moments=moments, cumulative_logm=grid, cumulative_n=toy_cumulative(grid),
                                     cosmology={"Omega_m": 0.31, "h": 0.68}, gravity="toy", redshift=0.25, source="made up")


@pytest.fixture(scope="module")
def model():
    return freyja.GalaxyModel(toy_tables(), freyja.ZhengHOD(**HOD))


# ------------------------------------------------------------------ the closed forms
@pytest.mark.parametrize("c, R", [(4.0, 0.8), (9.5, 0.35)])
def test_pair_profile_against_a_double_integral(c, R):
    u = lambda x: float(nfw_profile(np.array([x]), [c], [R])[0, 0])                # noqa: E731

    def numeric(r):
        def inner(x):
            lo, hi = abs(x - r), min(R, x + r)
            return quad(lambda y: y * u(y), lo, hi, epsabs=0, epsrel=1e-11)[0] if hi > lo else 0.0
        points = sorted({p for p in (r, R - r, r - R) if 0 < p < R}) or None
        return 2 * np.pi / r * quad(lambda x: x * u(x) * inner(x), 0, R, points=points, epsabs=0, epsrel=1e-10, limit=200)[0]

    for fraction in (0.02, 0.5, 1.0, 1.6):
        r = fraction * R
        assert nfw_pair_profile(np.array([r]), [c], [R])[0, 0] == pytest.approx(numeric(r), rel=1e-8)


def test_pair_profile_limits():
    c, R = 6.0, 0.5
    r_s = R / c
    total = quad(lambda r: 4 * np.pi * r * r * nfw_pair_profile(np.array([r]), [c], [R])[0, 0], 0, 2 * R, points=[R],
                 epsrel=1e-11, limit=200)[0]
    assert total == pytest.approx(1.0, abs=1e-9)
    assert nfw_pair_profile(np.array([2.0 * R, 3.0 * R]), [c], [R]).max() == 0.0
    s = np.array([0.0, 1e-7, 1e-4, 1.999e-3, 2.001e-3, 0.0499, 0.0501]) * r_s
    values = nfw_pair_profile(s, [c], [R])[0]
    assert np.all(np.diff(values) < 0.0)                                           # falls smoothly through both switches
    assert values[3] / values[4] - 1.0 == pytest.approx(0.0, abs=1e-5)
    assert values[1] / values[0] - 1.0 == pytest.approx(0.0, abs=1e-6)


# ------------------------------------------------------------------ the galaxy model
def test_number_densities(model):
    res = model.real_space()
    assert model.n_g == pytest.approx(model.n_c + model.n_s)
    assert res.record["n_g_one_halo_cells_over_bins"] == pytest.approx(1.0, abs=2e-4)


def test_parts_add_up(model):
    res = model.real_space()
    ok = res.valid
    total = sum(res.xi_parts().values())
    assert np.allclose(total[ok], res.xi("gg")[ok], rtol=1e-10, atol=1e-12)
    assert np.allclose(res.pair_density("gg")[ok], model.n_g**2 * (1.0 + res.xi("gg")[ok]), rtol=1e-12)
    for pair in ("cc", "cs", "ss"):
        both = res.pair_density(pair, "1h") + res.pair_density(pair, "2h")
        assert np.allclose(both[ok], res.pair_density(pair)[ok], rtol=1e-12, atol=0.0)
    assert np.all(res.pair_density("cc", "1h") == 0.0)


def test_one_halo_against_annyun_quadrature(model):
    """annyun's own one-halo term integrates the satellite profile numerically and sums over other mass nodes."""
    from annyun import BinnedHaloModel
    plain = BinnedHaloModel(model.inputs, model.hod, cosmo=model.cosmo, profile=model.profile, dispersions=model._dispersions,
                            support_occupancy_tolerance=1.0, one_halo_quadrature_points=64)
    theirs = plain.galaxy_velocity_moments().one_halo
    ours = model.real_space().moments.one_halo
    for name in ("cs", "ss"):
        a, b = np.asarray(ours.channel(name).D), np.asarray(theirs.channel(name).D)
        use = b > 1e-6 * b.max()
        assert np.allclose(a[use], b[use], rtol=2e-3), name
        assert np.all(a[~use] <= 2e-6 * b.max())


def test_one_halo_velocities_are_gaussian(model):
    res = model.real_space()
    for pair, variance in (("cs", 30.0**2 + 250.0**2), ("ss", 2.0 * 250.0**2)):
        v = res.velocity(pair, "1h")
        have = res.pair_density(pair, "1h") > 0.0
        assert have.any()
        assert np.allclose(v["m10"][have], 0.0)
        for key, expected in (("c20", variance), ("c02", variance), ("c40", 3 * variance**2), ("c22", variance**2),
                              ("c04", 3 * variance**2), ("c30", 0.0), ("c12", 0.0)):
            assert np.allclose(v[key][have], expected, rtol=1e-10, atol=1e-6), (pair, key)


def test_dispersions_as_functions_of_mass():
    tables = toy_tables()
    hod = freyja.ZhengHOD(**HOD)
    fixed = freyja.GalaxyModel(tables, hod, sigma_c=30.0, sigma_s=250.0).real_space()
    same = freyja.GalaxyModel(tables, hod, sigma_c=lambda m: 30.0 + 0.0 * m, sigma_s=lambda m: 250.0 + 0.0 * m).real_space()
    ok = fixed.valid
    for key in ("m10", "c20", "c02", "c40"):
        assert np.allclose(fixed.velocity("gg")[key][ok], same.velocity("gg")[key][ok], rtol=1e-9)
    rising = freyja.GalaxyModel(tables, hod, sigma_s=lambda m: 250.0 * 10.0 ** ((m - 13.5) / 3.0)).real_space()
    v = rising.velocity("ss", "1h")["c20"]
    have = rising.pair_density("ss", "1h") > 0.0
    assert np.all(np.diff(v[have]) > 0.0)              # wider pairs live in more massive halos


def test_second_order_tables_only():
    res = freyja.GalaxyModel(toy_tables(higher=False), freyja.ZhengHOD(**HOD)).real_space()
    assert set(res.velocity("gg")) == {"m10", "c20", "c02"}
    assert np.all(np.isfinite(res.xi("gg")[res.valid]))


def test_a_custom_hod(model):
    """Any occupation works: here centrals only above a sharp mass, no satellites."""

    class Step(freyja.HOD):
        def N_c(self, logM):
            return (np.asarray(logM, float) >= 13.5).astype(float)

        def N_s(self, logM):
            return np.zeros_like(np.asarray(logM, float))

    res = freyja.GalaxyModel(toy_tables(), Step()).real_space()
    assert res.n_s == 0.0 and res.n_c == pytest.approx(float(toy_cumulative(13.5) - toy_cumulative(15.0)), rel=1e-3)
    assert np.all(res.pair_density("gg", "1h") == 0.0)


# ------------------------------------------------------------------ the tables
def test_save_and_load(tmp_path, model):
    path = tmp_path / "tables.npz"
    model.halos.save(path)
    back = HaloTables.load(path)
    assert np.array_equal(back.xi_hh, model.halos.xi_hh) and np.array_equal(back.status, model.halos.status)
    assert back.cosmology == model.halos.cosmology and back.gravity == "toy"
    again = freyja.GalaxyModel(back, freyja.ZhengHOD(**HOD)).real_space()
    assert np.array_equal(again.xi("gg"), model.real_space().xi("gg"), equal_nan=True)


def test_thresholds_to_mass_bins():
    """Uncorrelated samples that all move alike: every mass bin must return xi = 0 and the same moments."""
    lev = np.linspace(-3.0, -6.0, 13)
    edges = np.linspace(12.6, 14.4, 10)
    slope = (lev[-1] - lev[0]) / (15.0 - 12.5)
    lgn = lambda m: lev[0] + slope * (np.asarray(m, float) - 12.5)                # noqa: E731
    r_edges = np.geomspace(0.5, 50.0, 11)
    r = np.sqrt(r_edges[1:] * r_edges[:-1])
    pi, pj = np.triu_indices(lev.size)
    raw = {"m10": -100.0, "m20": 100.0**2 + 300.0**2, "m02": 280.0**2, "m30": -1.0e7, "m12": -8.0e6, "m40": 3.5e10,
           "m22": 9.0e9, "m04": 2.0e10}
    raw = {k: np.full((pi.size, r.size), v) for k, v in raw.items()}
    grid = np.linspace(edges[0], edges[-1], 361)
    tables = HaloTables.from_thresholds(lg_nbar=lev, pair_i=pi, pair_j=pj, raw_moments=raw,
                                        inside_r_min=np.zeros((pi.size, r.size), bool),
                                        pair_density=np.ones((lev.size, lev.size, r.size)), r=r, r_edges=r_edges,
                                        mass_edges=edges, n_edges=10.0 ** lgn(edges), cumulative_logm=grid,
                                        cumulative_n=10.0 ** lgn(grid), cosmology={"Omega_m": 0.3, "h": 0.7}, gravity="toy",
                                        redshift=0.0)
    assert np.all(tables.status == 0) and np.allclose(tables.xi_hh, 0.0, atol=1e-10)
    expected = central_moments({k: v[0, 0] for k, v in raw.items()})
    for key, value in expected.items():
        assert np.allclose(tables.moments[key], value, rtol=1e-8), key
    assert set(RAW_MOMENTS) == set(raw)
