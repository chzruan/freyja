"""Tests of the real-space galaxy model on made-up halo tables (no emulator, no simulation).

    micromamba run -n cosemu python3 -m pytest -q        (from the repository root)
"""
import pickle
from dataclasses import dataclass

import numpy as np
import pytest
from scipy.integrate import quad

import freyja
from freyja.halo_tables import HaloTables, RAW_MOMENTS, central_moments
from freyja.one_halo import mass_cells, nfw_pair_profile, nfw_profile

HOD = dict(logMcut=13.2, logM1=13.9, alpha=1.0, sigma=0.2, kappa=1.0)


def toy_cumulative(logm):
    """A smooth n(>= M) with a power law and an exponential cut, (Mpc/h)^-3."""
    m = 10.0 ** (np.asarray(logm, float) - 14.3)
    return 2.0e-5 * m**-0.9 * np.exp(-m)


def toy_arrays(higher=True):
    """Made-up statistics in mass bins, as the arguments of ``HaloTables.from_mass_bins``."""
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
    return dict(r=r, r_edges=r_edges, mass_edges=edges, n_bin=n_e[:-1] - n_e[1:], xi_hh=xi, moments=moments,
                cumulative_logm=grid, cumulative_n=toy_cumulative(grid), cosmology={"Omega_m": 0.31, "h": 0.68},
                gravity="toy", redshift=0.25, source="made up")


def toy_tables(higher=True):
    return HaloTables.from_mass_bins(**toy_arrays(higher))


class Step(freyja.HOD):
    """Centrals only, in every halo above 10^13.5 (an edge of the made-up mass bins); no satellites."""

    def N_c(self, logM):
        return (np.asarray(logM, float) >= 13.5).astype(float)

    def N_s(self, logM):
        return np.zeros_like(np.asarray(logM, float))


@dataclass(frozen=True)
class FrozenHOD(freyja.HOD):
    """An HOD whose attributes cannot be changed after it is made."""

    cut: float = 13.4

    def N_c(self, logM):
        return (np.asarray(logM, float) >= self.cut).astype(float)

    def N_s(self, logM):
        return 0.3 * self.N_c(logM) * 10.0 ** (np.asarray(logM, float) - 14.0)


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

    # r / r_s = c * fraction: the first two are in the range of the power series and of the extended precision
    for fraction in (0.00025, 0.0025, 0.02, 0.5, 1.0, 1.6):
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


def test_a_custom_hod():
    """Any occupation works. For centrals in every halo above a bin edge, xi_cc is the plain pair-weighted sum of the
    tables over the bins above it: a check of the two-halo sum and of the normalisation by n_c^2."""
    tables = toy_tables()
    res = freyja.GalaxyModel(tables, Step()).real_space()
    assert res.n_s == 0.0 and res.n_c == pytest.approx(float(toy_cumulative(13.5) - toy_cumulative(15.0)), rel=1e-3)
    assert np.all(res.pair_density("gg", "1h") == 0.0)
    use = tables.mass_edges[:-1] >= 13.5 - 1e-9
    n = tables.n_bin[use]
    expected = np.einsum("i,j,ijr->r", n, n, 1.0 + tables.xi_hh[np.ix_(use, use)]) / n.sum() ** 2 - 1.0
    assert np.allclose(res.xi("cc")[res.valid], expected[res.valid], rtol=1e-9)
    assert np.allclose(res.xi("gg")[res.valid], expected[res.valid], rtol=1e-9)


def test_pair_type_normalisations(model):
    """xi_gg is the mix of the pair types with the fractions of centrals and satellites; this fixes the n_c^2,
    2 n_c n_s and n_s^2 that the pair types are divided by."""
    res = model.real_space()
    ok = res.valid
    f_c, f_s = res.n_c / res.n_g, res.n_s / res.n_g
    mix = f_c**2 * res.xi("cc") + 2.0 * f_c * f_s * res.xi("cs") + f_s**2 * res.xi("ss")
    assert np.allclose(mix[ok], res.xi("gg")[ok], rtol=1e-10, atol=1e-12)
    for pair in ("cc", "cs", "ss"):
        assert np.allclose((res.xi(pair, "1h") + res.xi(pair, "2h"))[ok], res.xi(pair)[ok], rtol=1e-10, atol=1e-12)
    far = ok & (res.r > 30.0)                                # far apart every pair type is weakly correlated
    for pair in ("cc", "cs", "ss"):
        assert np.all(np.abs(res.xi(pair)[far]) < 0.5), pair


def test_one_halo_velocities_with_dispersions_that_depend_on_mass():
    """The variance of one-halo pairs at a separation is the average over the halos that hold such pairs."""
    sigma_c = lambda m: 20.0 + 15.0 * (np.asarray(m, float) - 12.5)                        # noqa: E731
    sigma_s = lambda m: 250.0 * 10.0 ** ((np.asarray(m, float) - 13.5) / 3.0)             # noqa: E731
    model = freyja.GalaxyModel(toy_tables(), freyja.ZhengHOD(**HOD), sigma_c=sigma_c, sigma_s=sigma_s)
    res = model.real_space()
    edges, density = mass_cells(model.inputs.cumulative_n, 12.5, 15.0)
    logm = 0.5 * (edges[1:] + edges[:-1])
    c, R = model.profile.c_and_R(logm, 0.25, model.cosmo)
    occupation = freyja.ZhengHOD(**HOD)
    weight = (density * occupation.N_s(logm) ** 2)[:, None] * nfw_pair_profile(res.r, c, R)
    variance = (2.0 * sigma_s(logm) ** 2)[:, None]
    have = res.valid & (weight.sum(axis=0) > 0.0)
    assert have.sum() > 10
    weight, v = weight[:, have], res.velocity("ss", "1h")
    assert np.allclose(v["c20"][have], (weight * variance).sum(axis=0) / weight.sum(axis=0), rtol=1e-10)
    assert np.allclose(v["c40"][have], 3.0 * (weight * variance**2).sum(axis=0) / weight.sum(axis=0), rtol=1e-10)
    assert np.allclose(v["c22"][have], (weight * variance**2).sum(axis=0) / weight.sum(axis=0), rtol=1e-10)
    # central-satellite pairs at the smallest separation: every halo with satellites is larger than it
    i = int(np.flatnonzero(res.valid)[0])
    w_cs = density * occupation.N_s(logm) * nfw_profile(res.r[i:i + 1], c, R)[:, 0]
    expected = np.sum(w_cs * (sigma_c(logm) ** 2 + sigma_s(logm) ** 2)) / np.sum(w_cs)
    assert res.velocity("cs", "1h")["c20"][i] == pytest.approx(expected, rel=1e-6)


def test_velocity_bias_with_one_dispersion_per_halo():
    """One dispersion sigma_h per halo, lognormal about a median: the second moments use alpha^2 <sigma_h^2>, the fourth
    moments of the one-halo pairs also <sigma_h^4> / <sigma_h^2>^2; the two-halo pairs use the mean variances."""
    from annyun import HaloDispersionVelocityBias
    median = lambda m: 170.0 * 10.0 ** ((np.asarray(m, float) - 13.0) / 3.0)                # noqa: E731
    scatter = lambda m: 0.05 + 0.03 * (np.asarray(m, float) - 12.5)                         # noqa: E731
    mean_square = lambda m: median(m) ** 2 * np.exp(2.0 * scatter(m) ** 2)                  # noqa: E731
    alpha_c = 0.2
    alpha_s = lambda m: 0.8 + 0.1 * (np.asarray(m, float) - 13.5)                          # noqa: E731
    tables, hod = toy_tables(), freyja.ZhengHOD(**HOD)
    bias = HaloDispersionVelocityBias(sigma_median=median, scatter=scatter, alpha_c=alpha_c, alpha_s=alpha_s)
    model = freyja.GalaxyModel(tables, hod, velocity_bias=bias)
    res = model.real_space()
    plain = freyja.GalaxyModel(tables, hod, sigma_c=lambda m: alpha_c * np.sqrt(mean_square(m)),
                               sigma_s=lambda m: alpha_s(m) * np.sqrt(mean_square(m))).real_space()
    ok = res.valid
    for pair in ("cc", "cs", "ss"):                    # the same second moments, and the same two-halo pairs throughout
        for key in ("m10", "c20", "c02"):
            assert np.allclose(res.velocity(pair)[key][ok], plain.velocity(pair)[key][ok], rtol=1e-10, equal_nan=True)
        for key in ("c40", "c22", "c04"):
            a, b = res.velocity(pair, "2h")[key][ok], plain.velocity(pair, "2h")[key][ok]
            assert np.allclose(a, b, rtol=1e-10, equal_nan=True)
    # one-halo satellite pairs: the average over the halos that hold such pairs, with the spread of sigma_h
    edges, density = mass_cells(model.inputs.cumulative_n, 12.5, 15.0)
    logm = 0.5 * (edges[1:] + edges[:-1])
    c, R = model.profile.c_and_R(logm, 0.25, model.cosmo)
    weight = (density * hod.N_s(logm) ** 2)[:, None] * nfw_pair_profile(res.r, c, R)
    variance = (2.0 * alpha_s(logm) ** 2 * mean_square(logm))[:, None]
    ratio = np.exp(4.0 * scatter(logm) ** 2)[:, None]
    have = ok & (weight.sum(axis=0) > 0.0)
    assert have.sum() > 10
    weight, v = weight[:, have], res.velocity("ss", "1h")
    assert np.allclose(v["c20"][have], (weight * variance).sum(axis=0) / weight.sum(axis=0), rtol=1e-10)
    assert np.allclose(v["c40"][have], 3.0 * (weight * variance**2 * ratio).sum(axis=0) / weight.sum(axis=0), rtol=1e-10)
    assert np.allclose(v["c22"][have], (weight * variance**2 * ratio).sum(axis=0) / weight.sum(axis=0), rtol=1e-10)
    assert np.all(v["c40"][have] > plain.velocity("ss", "1h")["c40"][have])
    # one-halo central-satellite pairs at the smallest separation (every halo with satellites is larger than it)
    i = int(np.flatnonzero(ok)[0])
    w_cs = density * hod.N_s(logm) * nfw_profile(res.r[i:i + 1], c, R)[:, 0]
    var_cs = (alpha_c**2 + alpha_s(logm) ** 2) * mean_square(logm)
    v = res.velocity("cs", "1h")
    assert v["c20"][i] == pytest.approx(np.sum(w_cs * var_cs) / np.sum(w_cs), rel=1e-6)
    assert v["c40"][i] == pytest.approx(3.0 * np.sum(w_cs * var_cs**2 * ratio[:, 0]) / np.sum(w_cs), rel=1e-6)
    assert v["c22"][i] == pytest.approx(np.sum(w_cs * var_cs**2 * ratio[:, 0]) / np.sum(w_cs), rel=1e-6)
    # with the radial shape as well: the spread of sigma_h and the places of the satellites multiply
    from freyja.one_halo import jeans_pair_factors
    shaped = HaloDispersionVelocityBias(sigma_median=median, scatter=scatter, alpha_c=alpha_c, alpha_s=alpha_s,
                                        radial_shape="jeans")
    both = freyja.GalaxyModel(tables, hod, velocity_bias=shaped).real_space()       # the scheme's own radial shape is used
    factors = jeans_pair_factors(res.r, c, R)
    full = (density * hod.N_s(logm) ** 2)[:, None] * nfw_pair_profile(res.r, c, R)
    v = both.velocity("ss", "1h")
    assert np.allclose(v["c20"][have], (full * variance * factors["ss2"]).sum(axis=0)[have] / full.sum(axis=0)[have], rtol=1e-10)
    assert np.allclose(v["c40"][have], 3.0 * (full * variance**2 * ratio * factors["ss4"]).sum(axis=0)[have]
                       / full.sum(axis=0)[have], rtol=1e-10)
    var_cs_shaped = (alpha_c**2 + alpha_s(logm) ** 2 * factors["cs2"][:, i]) * mean_square(logm)
    assert both.velocity("cs", "1h")["c40"][i] == pytest.approx(
        3.0 * np.sum(w_cs * var_cs_shaped**2 * ratio[:, 0]) / np.sum(w_cs), rel=1e-6)
    # one or the other
    with pytest.raises(ValueError, match="either velocity_bias or sigma_c and sigma_s"):
        freyja.GalaxyModel(tables, hod, velocity_bias=bias, sigma_s=300.0)
    with pytest.raises(TypeError, match="velocity_bias needs a method"):
        freyja.GalaxyModel(tables, hod, velocity_bias=object())
    with pytest.raises(ValueError, match="at least one"):
        from freyja.one_halo import OneHaloTerms
        OneHaloTerms(edges, density, hod, model.profile, model.cosmo, 0.25, 30.0, 250.0, fourth_moment_ratio=0.9)


@pytest.mark.parametrize("eta", [1.0, 0.5])
def test_jeans_pair_factors_against_random_pairs(eta):
    """Satellites drawn from the profile, each with the Jeans shape of its place: averages over random pairs at a
    separation against the convolution integrals."""
    from annyun._nfw_sampler import sample_nfw_radius
    from annyun.jeans import jeans_shape_sq as shape_of
    from freyja.one_halo import jeans_pair_factors as factors_of
    c, R, n = 6.0 * eta, 1.0, 3_000_000                  # c: the satellites' concentration; the halo's is 6
    rng = np.random.default_rng(17)
    jeans_shape_sq = lambda x, conc: shape_of(x, conc / eta, eta)                              # noqa: E731
    jeans_pair_factors = lambda r, conc, radius: factors_of(r, conc, radius, eta=eta)         # noqa: E731

    def satellites():
        radius = sample_nfw_radius(rng.uniform(size=n), np.full(n, c), np.full(n, R))
        mu, phi = rng.uniform(-1.0, 1.0, n), rng.uniform(0.0, 2.0 * np.pi, n)
        sin = np.sqrt(1.0 - mu * mu)
        return radius, np.column_stack([radius * sin * np.cos(phi), radius * sin * np.sin(phi), radius * mu])

    r1, p1 = satellites()
    r2, p2 = satellites()
    separation = np.linalg.norm(p1 - p2, axis=1)
    s1, s2 = jeans_shape_sq(r1, c), jeans_shape_sq(r2, c)
    assert np.mean(s1) == pytest.approx(1.0, abs=2e-3)               # unit mean square over the satellites
    for lo, hi in ((0.10, 0.12), (0.30, 0.33), (0.60, 0.64), (1.00, 1.05), (1.50, 1.56)):
        use = (separation >= lo) & (separation < hi)
        assert use.sum() > 5_000
        factors = jeans_pair_factors(np.array([np.sqrt(lo * hi)]), [c], [R])
        assert np.mean(s1[use]) == pytest.approx(factors["ss2"][0, 0], rel=0.015)
        assert np.mean((0.5 * (s1[use] + s2[use])) ** 2) == pytest.approx(factors["ss4"][0, 0], rel=0.03)
    # the two ways of writing Lambda_2 agree, and the factors are one where there are no pairs
    far = jeans_pair_factors(np.array([0.5, 1.2, 2.5]), [c], [R])
    assert far["cs2"][0, 0] == pytest.approx(float(jeans_shape_sq(np.array([0.5]), c)[0]))
    assert far["ss2"][0, 2] == 1.0 and far["ss4"][0, 2] == 1.0
    # central-satellite pairs beyond the halo radius: the shape at the radius (used by the mass cell that straddles r)
    assert far["cs2"][0, 1] == pytest.approx(float(jeans_shape_sq(np.array([1.0]), c)[0]))


@pytest.mark.parametrize("c, eta", [(6.0, 1.0), (10.0, 1.0), (4.0, 0.5)])
def test_jeans_pair_factors_against_quadrature(c, eta):
    """The same convolutions by Gauss-Legendre quadrature in pieces (c: the satellites' concentration)."""
    from annyun.jeans import jeans_shape_sq
    from freyja.one_halo import jeans_pair_factors
    nodes, weights = np.polynomial.legendre.leggauss(96)
    shape = lambda x: jeans_shape_sq(np.maximum(x, 1e-9), c / eta, eta)                       # noqa: E731
    density = lambda x: 1.0 / (x * (1.0 + c * x) ** 2)                                        # u up to a constant # noqa: E731

    def integral(function, lo, hi):                    # over [lo, hi], arrays of limits allowed (last axis: the nodes)
        lo, hi = np.asarray(lo, float)[..., None], np.asarray(hi, float)[..., None]
        x = 0.5 * (hi + lo) + 0.5 * (hi - lo) * nodes
        return np.sum(0.5 * (hi - lo) * weights * function(x), axis=-1)

    def over_pairs(first, second, s):                  # int x u first(x) [int t u second(t) dt over the reachable t] dx
        def outer(x):
            lo, hi = np.abs(x - s), np.minimum(x + s, 1.0)
            inner = np.where(hi > lo, integral(lambda t: t * density(t) * second(t), lo, np.maximum(hi, lo)), 0.0)
            return x * density(x) * first(x) * inner
        cuts = np.unique(np.clip([0.0, s, 1.0 - s, abs(1.0 - s), 1.0], 0.0, 1.0))             # kinks of the outer integrand
        pieces = [(a, b) for a, b in zip(cuts[:-1], cuts[1:]) if b > a]
        return sum(integral(outer, a, b) for a, b in pieces)

    one = lambda x: np.ones_like(x)                                                           # noqa: E731
    for s in (0.02, 0.3, 0.9, 1.4, 1.9):
        lam = over_pairs(one, one, s)
        ss2 = over_pairs(shape, one, s) / lam
        ss4 = 0.5 * (over_pairs(lambda x: shape(x) ** 2, one, s) + over_pairs(shape, shape, s)) / lam
        found = jeans_pair_factors(np.array([s]), [c], [1.0], eta=eta)
        assert found["ss2"][0, 0] == pytest.approx(float(ss2), rel=5e-4)
        assert found["ss4"][0, 0] == pytest.approx(float(ss4), rel=5e-4)


def test_fourth_moments_with_one_dispersion_per_halo_by_drawing():
    """Velocities drawn as the mock catalogues draw them: with one lognormal dispersion per halo, the fourth moment of a
    pair's relative velocity is 3 <V>^2 times exp(4 s^2), and the mixed moment of two components <V>^2 times the same."""
    from annyun import HaloDispersionVelocityBias
    scatter, alpha_c, alpha_s, n = 0.3, 0.2, 0.9, 2_000_000
    bias = HaloDispersionVelocityBias(sigma_median=lambda m: 200.0 + 0.0 * np.asarray(m, float), scatter=scatter,
                                      alpha_c=alpha_c, alpha_s=alpha_s)
    rng = np.random.default_rng(3)
    drawn = bias.sample(logM=np.full(n, 14.0), rng=rng)
    central = drawn.sigma_c[:, None] * rng.normal(size=(n, 2))
    first, second = (drawn.sigma_s[:, None] * rng.normal(size=(n, 2)) for _ in range(2))
    mean_square = float(bias.mean_square_dispersion(logM=np.array([14.0]))[0])
    ratio = float(bias.fourth_moment_ratio(logM=np.array([14.0]))[0])
    assert ratio == pytest.approx(np.exp(4.0 * scatter**2))
    for relative, variance in ((first - central, (alpha_c**2 + alpha_s**2) * mean_square),
                               (first - second, 2.0 * alpha_s**2 * mean_square)):
        assert np.mean(relative[:, 0] ** 2) == pytest.approx(variance, rel=0.01)
        assert np.mean(relative[:, 0] ** 4) == pytest.approx(3.0 * variance**2 * ratio, rel=0.03)
        assert np.mean(relative[:, 0] ** 2 * relative[:, 1] ** 2) == pytest.approx(variance**2 * ratio, rel=0.03)


def test_velocity_bias_of_the_emulators_holds_the_ends_and_orders_the_cosmology():
    """``emulators.velocity_bias`` with a stand-in for the suite of emulators (none is loaded)."""
    from freyja import emulators

    class StandIn:
        theta_keys = ("Omega_m", "h", "n_s", "S_8", "logf_R0")

        def __init__(self):
            self.calls = []

        def load(self, label, gravity, redshift):
            return self

        def predict_mass(self, label, gravity, redshift, theta, masses, extrapolate, quantity):
            self.calls.append((label, gravity, tuple(theta), extrapolate, quantity, np.array(masses, float)))
            return 100.0 + 10.0 * np.asarray(masses, float) if quantity == "sigma_1d" else 0.01 * np.asarray(masses, float)

    reg = StandIn()
    cosmology = {"h": 0.68, "S_8": 0.83, "logf_R0": -5.0, "Omega_m": 0.31, "n_s": 0.97}
    bias = emulators.velocity_bias(cosmology, gravity="fRn1", alpha_s=lambda m: 0.9 + 0.0 * m, registry=reg)
    masses = np.array([12.0, 12.4, 14.0, 15.45, 16.0])
    drawn = bias.mean_square_dispersion(logM=masses)
    held = np.clip(masses, 12.4, 15.45)
    assert np.allclose(drawn, (100.0 + 10.0 * held) ** 2 * np.exp(2.0 * (0.01 * held) ** 2))
    assert all(call[2] == (0.31, 0.68, 0.97, 0.83, -5.0) and call[3] == "high" for call in reg.calls)
    assert all(call[5].min() >= 12.4 and call[5].max() <= 15.45 for call in reg.calls)
    assert {call[4] for call in reg.calls} == {"sigma_1d", "scatter"}
    in_order = emulators.velocity_bias([0.31, 0.68, 0.97, 0.83, -5.0], gravity="fRn1", registry=reg)
    assert np.allclose(in_order.mean_square_dispersion(logM=masses), drawn)
    with pytest.raises(ValueError, match="needs the 5 values"):
        emulators.velocity_bias([0.31, 0.68, 0.97, 0.83], gravity="fRn1", registry=reg)


def test_radial_shape_of_the_satellite_dispersion():
    """radial_shape="jeans" changes the velocity moments of the one-halo pairs and nothing else."""
    from freyja.one_halo import jeans_pair_factors
    tables, hod = toy_tables(), freyja.ZhengHOD(**HOD)
    flat = freyja.GalaxyModel(tables, hod).real_space()
    model = freyja.GalaxyModel(tables, hod, radial_shape="jeans")
    res = model.real_space()
    ok = res.valid
    for pair in ("cc", "cs", "ss"):
        assert np.allclose(res.pair_density(pair)[ok], flat.pair_density(pair)[ok], rtol=1e-12)
        for key in ("m10", "c20", "c02", "c40"):
            assert np.allclose(res.velocity(pair, "2h")[key][ok], flat.velocity(pair, "2h")[key][ok], rtol=1e-12, equal_nan=True)
    edges, density = mass_cells(model.inputs.cumulative_n, 12.5, 15.0)
    logm = 0.5 * (edges[1:] + edges[:-1])
    c, R = model.profile.c_and_R(logm, 0.25, model.cosmo)
    factors = jeans_pair_factors(res.r, c, R)
    weight = (density * hod.N_s(logm) ** 2)[:, None] * nfw_pair_profile(res.r, c, R)
    have = ok & (weight.sum(axis=0) > 0.0)
    variance = 2.0 * 250.0**2
    v = res.velocity("ss", "1h")
    assert np.allclose(v["c20"][have], variance * (weight * factors["ss2"]).sum(axis=0)[have] / weight.sum(axis=0)[have], rtol=1e-10)
    assert np.allclose(v["c40"][have], 3.0 * variance**2 * (weight * factors["ss4"]).sum(axis=0)[have] / weight.sum(axis=0)[have],
                       rtol=1e-10)
    assert np.all(np.abs(v["c20"][have] / variance - 1.0) < 0.5) and np.any(np.abs(v["c20"][have] / variance - 1.0) > 0.02)
    # central-satellite pairs at the smallest separation: every halo with satellites is larger than it
    i = int(np.flatnonzero(ok)[0])
    w_cs = density * hod.N_s(logm) * nfw_profile(res.r[i:i + 1], c, R)[:, 0]
    expected = np.sum(w_cs * (30.0**2 + 250.0**2 * factors["cs2"][:, i])) / np.sum(w_cs)
    assert res.velocity("cs", "1h")["c20"][i] == pytest.approx(expected, rel=1e-6)
    with pytest.raises(ValueError, match='None or "jeans"'):
        freyja.GalaxyModel(tables, hod, radial_shape="other")


def test_cells_without_a_value_contribute_nothing():
    """A pair of mass bins without a value at a separation counts as holding no pairs there, and the result says so."""
    kw = toy_arrays()
    k = int(np.argmin(np.abs(kw["r"] - 10.0)))
    lost = np.zeros(kw["xi_hh"].shape, bool)
    lost[7, :, k] = lost[:, 7, k] = True                                       # one mass bin, with every partner
    hod = freyja.ZhengHOD(**HOD)
    gap = freyja.GalaxyModel(HaloTables.from_mass_bins(**{**kw, "xi_hh": np.where(lost, np.nan, kw["xi_hh"])}), hod).real_space()
    none = freyja.GalaxyModel(HaloTables.from_mass_bins(**{**kw, "xi_hh": np.where(lost, -1.0, kw["xi_hh"])}), hod).real_space()
    full = freyja.GalaxyModel(toy_tables(), hod).real_space()
    assert "cells-without-value-left-out" in gap.flags and full.flags == () and none.flags == ()
    assert gap.valid[k] and gap.record["cells_without_value"] == lost.shape[0]
    for pair in ("gg", "cc", "cs", "ss"):
        assert np.array_equal(gap.pair_density(pair), none.pair_density(pair))
        assert np.array_equal(gap.velocity(pair)["c20"], none.velocity(pair)["c20"], equal_nan=True)
    bound = gap.left_out["no_value_bound"]
    assert np.all(np.delete(bound, k) == 0.0) and np.all(full.left_out["no_value_bound"] == 0.0)
    true_share = 1.0 - gap.pair_density("gg")[k] / full.pair_density("gg")[k]
    assert 0.0 < true_share <= bound[k] < 1.0
    assert np.array_equal(np.delete(gap.xi("gg"), k), np.delete(full.xi("gg"), k), equal_nan=True)


def test_pair_types_with_a_negative_variance_contribute_nothing():
    """Where a two-halo pair type comes out with a negative fourth moment, it is left out at that separation; nothing
    with a negative variance is returned, and everything else is untouched. Here the halo tables have a negative c40 at
    one separation: the central-central pairs inherit it, while the satellites' own velocities keep the fourth moments
    of the other pair types positive."""
    kw = toy_arrays()
    k = int(np.argmin(np.abs(kw["r"] - 6.0)))
    moments = {key: value.copy() for key, value in kw["moments"].items()}
    moments["c40"][:, :, k] = -0.5 * np.abs(moments["c40"][:, :, k])
    hod = freyja.ZhengHOD(**HOD)
    res = freyja.GalaxyModel(HaloTables.from_mass_bins(**{**kw, "moments": moments}), hod).real_space()
    full = freyja.GalaxyModel(toy_tables(), hod).real_space()
    assert res.flags == ("pairs-with-negative-variance-left-out",) and res.valid[k]
    left = res.record["negative_variance_left_out"]
    assert len(left) == 1 and left[0]["pair_type"] == "cc" and left[0]["r"] == res.r[k] and left[0]["moment"] == "c40"
    share = res.left_out["negative_variance"]
    assert share[k] == pytest.approx(full.pair_density("cc", "2h")[k] / full.pair_density("gg")[k], rel=1e-12)
    assert left[0]["share_of_all_pairs"] == pytest.approx(share[k]) and 0.0 < share[k] < 1.0
    assert np.all(np.delete(share, k) == 0.0) and np.all(full.left_out["negative_variance"] == 0.0)
    assert res.pair_density("cc", "2h")[k] == 0.0 and res.pair_density("cc")[k] == 0.0
    assert np.isnan(res.velocity("cc")["m10"][k]) and np.isnan(res.velocity("cc", "2h")["c40"][k])
    assert res.pair_density("gg")[k] == pytest.approx(full.pair_density("gg")[k] - full.pair_density("cc", "2h")[k], rel=1e-12)
    for pair in ("cs", "ss"):                                   # the other pair types keep their pairs
        assert res.pair_density(pair)[k] == full.pair_density(pair)[k]
    for pair in ("gg", "cc", "cs", "ss"):
        assert np.array_equal(np.delete(res.pair_density(pair), k), np.delete(full.pair_density(pair), k))
        for term in ("all", "1h", "2h"):
            v = res.velocity(pair, term)
            for key in ("c20", "c02", "c40", "c22", "c04"):
                assert np.all(v[key][np.isfinite(v[key])] >= 0.0), (pair, term, key)
    pickle.dumps(res)


def test_an_hod_the_model_cannot_represent_is_refused():
    """A wide central step: halos with several satellites and, too often, no central."""
    tables = toy_tables()
    freyja.GalaxyModel(tables, freyja.ZhengHOD(logMcut=13.2, logM1=13.9, alpha=1.0, sigma=0.4))
    with pytest.raises(freyja.HODNotRealisable, match="central"):
        freyja.GalaxyModel(tables, freyja.ZhengHOD(logMcut=13.2, logM1=13.9, alpha=1.0, sigma=0.8))
    assert issubclass(freyja.HODNotRealisable, ValueError)

    class OwnMoments(freyja.ZhengHOD):                          # satellites Poisson among the halos that have a central
        def NsNs_minus_1(self, logM):
            return self.N_s(logM) ** 2 / self.N_c(logM)

    res = freyja.GalaxyModel(tables, OwnMoments(logMcut=13.2, logM1=13.9, alpha=1.0, sigma=0.8)).real_space()
    assert np.all(np.isfinite(res.xi("gg")[res.valid]))


class OtherProfile(freyja.NFWProfile.__mro__[1]):
    """A profile that is not an ``annyun.NFWProfile`` (it only happens to return the NFW shapes)."""

    def __init__(self):
        self._nfw = freyja.NFWProfile("duffy08", "200m")

    def c_and_R(self, logM, z, cosmo):
        return self._nfw.c_and_R(logM, z, cosmo)

    def u_r(self, r, logM, z, cosmo):
        return self._nfw.u_r(r, logM, z, cosmo)

    def u_k(self, k, logM, z, cosmo):
        return self._nfw.u_k(k, logM, z, cosmo)


def test_one_halo_by_fast_fourier_transform(model):
    """The satellite-satellite term from u(k | M)^2 by a fast transform against the closed form; and a profile without a
    closed form."""
    tables, hod = toy_tables(), freyja.ZhengHOD(**HOD)
    closed = model.real_space()
    fourier = freyja.GalaxyModel(tables, hod, one_halo_convolution="fourier").real_space()
    a, b = fourier.pair_density("ss", "1h"), closed.pair_density("ss", "1h")
    use = b > 1e-4 * b.max()
    assert use.sum() > 10 and np.allclose(a[use], b[use], rtol=3e-4)
    assert np.array_equal(fourier.pair_density("cs", "1h"), closed.pair_density("cs", "1h"))       # not a convolution
    assert np.array_equal(fourier.pair_density("gg", "2h"), closed.pair_density("gg", "2h"))
    ok = closed.valid
    assert np.allclose(fourier.xi("gg")[ok], closed.xi("gg")[ok], rtol=3e-4)
    with pytest.raises(TypeError, match="fourier"):
        freyja.GalaxyModel(tables, hod, profile=OtherProfile())
    other = freyja.GalaxyModel(tables, hod, profile=OtherProfile(), one_halo_convolution="fourier").real_space()
    assert np.array_equal(other.pair_density("ss", "1h"), a)
    c, d = other.pair_density("cs", "1h"), closed.pair_density("cs", "1h")
    use = d > 1e-3 * d.max()
    assert np.allclose(c[use], d[use], rtol=1e-2)             # without the weight for the cell at the edge of the profile


def test_moments_about_zero(model):
    """The moments about zero and the central moments of one pair type describe the same velocities."""
    res = model.real_space()
    for pair, term in (("gg", "all"), ("cs", "2h"), ("ss", "1h")):
        z, c = res.velocity(pair, term, about_zero=True), res.velocity(pair, term)
        assert set(z) == {"m10", "m20", "m02", "m30", "m12", "m40", "m22", "m04"}
        have = np.isfinite(z["m10"])
        expected = central_moments(z)
        for key in c:
            assert np.allclose(c[key][have], expected[key][have], rtol=1e-9, atol=1e-6 * np.nanmax(np.abs(c[key]))), (pair, term, key)


def test_model_can_be_sent_to_worker_processes(model):
    copy = pickle.loads(pickle.dumps(model))
    assert np.array_equal(copy.real_space().xi("gg"), model.real_space().xi("gg"), equal_nan=True)
    pickle.dumps(model.real_space())


def test_an_hod_that_cannot_be_changed_is_accepted():
    res = freyja.GalaxyModel(toy_tables(), FrozenHOD()).real_space()
    assert res.n_s > 0.0 and np.all(np.isfinite(res.xi("gg")[res.valid]))


def test_pair_profile_at_very_low_concentration():
    """Concentrations below the limit of the power series (r_s larger than 500 halo radii)."""
    assert nfw_pair_profile(np.array([1.2]), [0.0015], [1.0])[0, 0] == pytest.approx(4.242434e-02, rel=1e-6)
    assert nfw_pair_profile(np.array([1.5]), [0.001], [1.0])[0, 0] == pytest.approx(1.325408e-02, rel=1e-6)


# ------------------------------------------------------------------ the tables
def test_save_and_load(tmp_path, model):
    path = tmp_path / "tables.npz"
    model.halos.save(path)
    back = HaloTables.load(path)
    assert np.array_equal(back.xi_hh, model.halos.xi_hh) and np.array_equal(back.status, model.halos.status)
    assert back.cosmology == model.halos.cosmology and back.gravity == "toy"
    again = freyja.GalaxyModel(back, freyja.ZhengHOD(**HOD)).real_space()
    assert np.array_equal(again.xi("gg"), model.real_space().xi("gg"), equal_nan=True)


def test_from_mass_bins_labels_the_cells():
    kw = toy_arrays()
    r = kw["r"]
    xi = kw["xi_hh"].copy()
    no_pairs = xi == -1.0
    i, j, k = 3, 5, int(np.argmin(np.abs(r - 10.0)))                          # a cell with pairs, at a trusted separation
    assert not no_pairs[i, j, k]
    xi[i, j, k] = xi[j, i, k] = np.nan
    tables = HaloTables.from_mass_bins(**{**kw, "xi_hh": xi}, r_min=0.5, r_max=40.0)
    trusted = (r >= 0.5) & (r <= 40.0)
    assert np.all(tables.status[:, :, ~trusted] == 3) and (~trusted).sum() > 0
    assert np.all(tables.status[:, :, trusted][no_pairs[:, :, trusted]] == 1)
    assert tables.status[i, j, k] == 2 and tables.status[j, i, k] == 2
    assert (tables.status == 0).sum() == (trusted[None, None, :] & ~no_pairs).sum() - 2
    # a status given by the caller is checked, not repaired
    good = toy_tables().status
    assert np.array_equal(HaloTables.from_mass_bins(**kw, status=good).xi_hh, toy_tables().xi_hh)
    with pytest.raises(ValueError, match="not finite"):
        HaloTables.from_mass_bins(**{**kw, "xi_hh": xi}, status=good)
    with pytest.raises(ValueError, match="not both"):
        HaloTables.from_mass_bins(**kw, status=good, r_min=0.5)
    with pytest.raises(ValueError, match="status must"):
        HaloTables.from_mass_bins(**kw, status=np.where(good == 0, 7, good))


def test_thresholds_to_mass_bins_known_answer():
    """Samples above thresholds built by summing known mass-bin statistics (clustering and velocities that depend on
    both masses and on the separation, and close massive pairs excluded): the conversion must return those statistics."""
    B = 6                                                       # six mass bins and the tail above the last edge
    cells = np.arange(B + 1)
    n_cell = 3.0e-4 * 0.45**cells
    r_edges = np.geomspace(0.6, 50.0, 13)
    r = np.sqrt(r_edges[1:] * r_edges[:-1])
    bias = 1.0 + 0.5 * cells
    radius = 0.3 * 1.5**cells
    a, b = cells[:, None, None], cells[None, :, None]
    empty = r[None, None, :] < radius[:, None, None] + radius[None, :, None]
    one_plus_xi = np.where(empty, 0.0, 1.0 + (bias[a] * bias[b]) * (r / 5.0)[None, None, :] ** -1.8)
    shape = one_plus_xi.shape
    c = {"m10": -200.0 * (1.0 + 0.1 * (a + b)) * (r / 10.0) ** -0.5, "c20": 300.0**2 * (1.0 + 0.2 * (a + b)) * np.ones(shape),
         "c02": 250.0**2 * (1.0 + 0.15 * (a + b)) * np.ones(shape), "c30": -2.0e6 * (1.0 + a * b) * np.ones(shape),
         "c12": -1.0e6 * (1.0 + 0.3 * (a + b)) * np.ones(shape), "c40": 4.0 * (300.0**2 * (1.0 + 0.2 * (a + b))) ** 2 * np.ones(shape),
         "c22": 1.3 * 300.0**2 * 250.0**2 * (1.0 + 0.1 * (a + b)) * np.ones(shape),
         "c04": 3.6 * (250.0**2 * (1.0 + 0.15 * (a + b))) ** 2 * np.ones(shape)}
    m10, m20, m02 = c["m10"], c["c20"] + c["m10"] ** 2, c["c02"]
    m30 = c["c30"] + 3.0 * m10 * c["c20"] + m10**3
    m12 = c["c12"] + m10 * m02
    raw_cell = {"m10": m10, "m20": m20, "m02": m02, "m30": m30, "m12": m12,
                "m40": c["c40"] + 4.0 * m10 * m30 - 6.0 * m10**2 * m20 + 3.0 * m10**4,
                "m22": c["c22"] + 2.0 * m10 * m12 - m10**2 * m02, "m04": c["c04"]}
    pairs = n_cell[:, None, None] * n_cell[None, :, None] * one_plus_xi

    def above(x):                                              # sums over all cells at or above each threshold pair
        return np.cumsum(np.cumsum(x[::-1, ::-1], axis=0), axis=1)[::-1, ::-1]

    n_above = np.cumsum(n_cell[::-1])[::-1]
    N = above(pairs)
    pi, pj = np.triu_indices(B + 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        raw = {k: (above(pairs * v) / N)[pi, pj] for k, v in raw_cell.items()}
    edges = 13.0 + 0.2 * cells
    grid = np.linspace(edges[0], edges[-1], 241)
    tables = HaloTables.from_thresholds(
        lg_nbar=np.log10(n_above), pair_i=pi, pair_j=pj, raw_moments=raw, inside_r_min=(N == 0.0)[pi, pj],
        pair_density=N / (n_above[:, None, None] * n_above[None, :, None]), r=r, r_edges=r_edges, mass_edges=edges,
        n_edges=n_above, cumulative_logm=grid, cumulative_n=10.0 ** np.interp(grid, edges, np.log10(n_above)),
        cosmology={"Omega_m": 0.3, "h": 0.7}, gravity="toy", redshift=0.0)
    inner = empty[:B, :B]
    assert inner.sum() > 20 and (~inner).sum() > 200
    assert np.array_equal(tables.status == 1, inner) and np.array_equal(tables.status == 0, ~inner)
    assert np.allclose(tables.n_bin, n_cell[:B], rtol=1e-12)
    assert np.allclose(tables.xi_hh[~inner], (one_plus_xi[:B, :B] - 1.0)[~inner], rtol=1e-10)
    for key, value in c.items():
        assert np.allclose(tables.moments[key][~inner], np.broadcast_to(value, shape)[:B, :B][~inner], rtol=1e-9), key


def test_mass_edges_of_the_emulator_tables():
    """The choice of mass bins, with a stand-in for the mass function (no emulator is loaded)."""
    from freyja import emulators

    class StandIn:                                              # lg n(>= M) = -2.95 - 1.6 (lg M - 12.5)
        def n_greater_than(self, logm):
            return 10.0 ** (-2.95 - 1.6 * (np.asarray(logm, float) - 12.5))

        def mass_at(self, lgn):
            if lgn > -2.95:
                raise ValueError("abundance outside the served HMF range")
            return 12.5 + (-2.95 - lgn) / 1.6

    lev = np.linspace(-2.9046, -5.542, 28)                      # the densest sample is denser than n(>= 10^12.5)
    edges, samples, record = emulators.edges_and_samples(StandIn(), lev, 12.5, None, 0.05)
    assert record["M_densest_sample"] is None and record["bins_below_the_densest_sample"] == 0
    assert edges[0] == 12.5 and edges[-1] == emulators.LOGM_TAIL and np.all(np.diff(edges) > 0.0)
    assert samples.size > lev.size and samples[-1] == emulators.LGN_EXT and np.all(np.diff(samples) < 0.0)
    closed, same, _ = emulators.edges_and_samples(StandIn(), lev, 12.5, 14.0, 0.1)
    assert np.allclose(closed, np.linspace(12.5, 14.0, 16)) and same is not None and same.size == lev.size
    for kwargs in ({"logm_min": 14.2, "logm_max": None, "dlgm": 0.05}, {"logm_min": 12.5, "logm_max": 14.0, "dlgm": 0.4},
                   {"logm_min": 12.5, "logm_max": None, "dlgm": 0.0}, {"logm_min": 12.5, "logm_max": 14.3, "dlgm": 0.05}):
        with pytest.raises(ValueError):
            emulators.edges_and_samples(StandIn(), lev, kwargs["logm_min"], kwargs["logm_max"], kwargs["dlgm"])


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


def test_dense_end_of_the_mass_bins():
    """Beyond the densest sample the interpolation continues its straight lines: exact for ln(1 + xi) and moments that
    are linear in lg n; a mark on a node with weight is seen even where that weight is negative."""
    from freyja.halo_tables import bilinear, interp_pair_density
    lev = np.array([-3.0, -3.1, -3.25, -3.4])
    slope = 0.7
    q = np.exp(slope * (lev[:, None] + lev[None, :]))[:, :, None] * np.ones(3)
    x1, x2 = np.array([-2.9, -2.95, -3.05, -2.9]), np.array([-2.9, -3.3, -3.2, -3.4])
    assert np.allclose(interp_pair_density(q, lev, x1, x2), np.exp(slope * (x1 + x2))[:, None], rtol=1e-12)
    cube = (2.0 * lev[:, None] - 3.0 * lev[None, :])[:, :, None] * np.ones(3)
    assert np.allclose(bilinear(cube, lev, x1, x2), (2.0 * x1 - 3.0 * x2)[:, None], rtol=1e-12)
    held = np.clip(x1, None, lev[0]), np.clip(x2, None, lev[0])                 # the rule until 2026-12-07
    assert not np.allclose(interp_pair_density(q, lev, *held)[0], np.exp(slope * (x1 + x2))[0], rtol=1e-3)
    mask = np.zeros((4, 4, 3))
    mask[1, 2] = 1.0                                                              # the node next to the densest one
    at = np.array([-2.9]), np.array([-3.2])
    assert np.all(bilinear(mask, lev, *at) < 0.0) and np.all(bilinear(mask, lev, *at, touched=True) > 0.0)


def test_dense_end_through_the_mass_bins():
    """The whole conversion with ln(1 + xi) linear in lg n: with the dense end continued every bin is exact, the lowest
    one included (its lower edge is denser than the densest sample); reading the densest sample makes that bin wrong."""
    lev = np.linspace(-3.0, -6.0, 13)
    edges = np.linspace(12.44, 14.4, 11)                                          # the first edge: 0.072 dex beyond lev[0]
    slope_m = (lev[-1] - lev[0]) / (15.0 - 12.5)
    lgn = lambda m: lev[0] + slope_m * (np.asarray(m, float) - 12.5)              # noqa: E731
    c = -0.5                                                                      # ln(1 + xi) = c (lg n_1 + lg n_2) + const
    r_edges = np.geomspace(0.5, 50.0, 6)
    r = np.sqrt(r_edges[1:] * r_edges[:-1])
    pi, pj = np.triu_indices(lev.size)
    q = np.exp(c * (lev[:, None] + lev[None, :]) - 2.0)[:, :, None] * np.ones(r.size)
    raw = {"m10": -100.0, "m20": 100.0**2 + 300.0**2, "m02": 280.0**2, "m30": -1.0e7, "m12": -8.0e6, "m40": 3.5e10,
           "m22": 9.0e9, "m04": 2.0e10}
    raw = {k: np.full((pi.size, r.size), v) for k, v in raw.items()}
    grid = np.linspace(edges[0], edges[-1], 361)
    n_e = 10.0 ** lgn(edges)
    f = n_e * np.exp(c * lgn(edges) - 1.0)                                        # n (1 + xi)^(1/2) at the edges
    exact = (f[:-1] - f[1:])[:, None] * (f[:-1] - f[1:])[None, :] / ((n_e[:-1] - n_e[1:])[:, None] * (n_e[:-1] - n_e[1:])[None, :])
    made = {}
    for rule in ("extrapolate", "hold"):
        made[rule] = HaloTables.from_thresholds(
            lg_nbar=lev, pair_i=pi, pair_j=pj, raw_moments=raw, inside_r_min=np.zeros((pi.size, r.size), bool), pair_density=q,
            r=r, r_edges=r_edges, mass_edges=edges, n_edges=n_e, cumulative_logm=grid, cumulative_n=10.0 ** lgn(grid),
            cosmology={"Omega_m": 0.3, "h": 0.7}, gravity="toy", redshift=0.0, dense_end=rule)
        assert made[rule].record["dense_end"] == rule and abs(made[rule].record["dense_end_gap_dex"] - 0.072) < 1e-9
    assert np.allclose(1.0 + made["extrapolate"].xi_hh, exact[:, :, None], rtol=1e-9)
    assert np.allclose(1.0 + made["hold"].xi_hh[1:, 1:], exact[1:, 1:, None], rtol=1e-9)          # the other bins: the same
    assert not np.allclose(1.0 + made["hold"].xi_hh[0, 1:], exact[0, 1:, None], rtol=1e-3)
    assert np.allclose(made["extrapolate"].moments["m10"], -100.0, rtol=1e-8)
