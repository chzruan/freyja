"""The one-halo terms of the galaxy model in real space, in closed form.

Pairs of galaxies inside one halo of mass M, for satellites that follow a truncated NFW profile u(r | M) (unit integral):

  central-satellite     D_cs(r) = sum_i n_i <N_c N_s>_i u(r | M_i)                  (each ordered type once: cs and sc)
  satellite-satellite   D_ss(r) = sum_i n_i <N_s (N_s - 1)>_i lambda(r | M_i)

with lambda(r | M) = int d^3x u(x) u(|x - r|), the profile convolved with itself, written out below. D is a pair density in
(Mpc/h)^-6: 1 + xi_gg is the sum of all pair densities over n_g^2. The sum over mass runs over narrow cells of the mass
function (0.005 dex by default), each halo at its own mass. The profile u ends sharply at the halo radius, so at a
separation r only the halos larger than r count: the cell in which the halo radius crosses r enters with the fraction of
its width that lies above the crossing (without this the central-satellite sum changes by 1e-3 with the width of the cells).

Velocities: inside one halo the bulk velocity of the host cancels, and each galaxy keeps its own Gaussian velocity about the
host, with dispersion sigma_c (central) or sigma_s (satellite) per component. The relative velocity of a pair is then Gaussian
with zero mean and variance sigma_c^2 + sigma_s^2 (central-satellite) or 2 sigma_s^2 (satellite-satellite) per component, the
same along and across the separation, so all its moments are known: m10 = 0, c20 = c02 = <var>, c30 = c12 = 0,
c40 = c04 = 3 <var^2>, c22 = <var^2>, the averages being over the pairs at that separation.

For the NFW profile no numerical integral over the profile is taken: lambda is written out below. The usual route,
lambda as the Fourier transform of u(k | M)^2 by a fast (FFTLog) transform, is here too (``fourier_pair_profile``,
``OneHaloTerms(..., convolution="fourier")``): it serves profiles without a closed form, and as a check of the closed form.
"""
from __future__ import annotations

import numpy as np

__all__ = ["nfw_profile", "nfw_pair_profile", "fourier_pair_profile", "jeans_pair_factors", "mass_cells", "OneHaloTerms"]


def _mu(c):
    return np.log1p(c) - c / (1.0 + c)


def _columns(c, R):
    c = np.atleast_1d(np.asarray(c, float))
    R = np.atleast_1d(np.asarray(R, float))
    if c.shape != R.shape or c.ndim != 1:
        raise ValueError("the concentrations and the halo radii must be one-dimensional arrays of one length")
    if np.any(~np.isfinite(c)) or np.any(c <= 0.0) or np.any(~np.isfinite(R)) or np.any(R <= 0.0):
        raise ValueError("the concentrations and the halo radii must be positive")
    return c[:, None], R[:, None]


def nfw_profile(r, c, R, truncate: bool = True):
    """u(r | c, R) of the NFW profile cut at the halo radius R, with unit integral over the halo. Shape [n_halo, n_r];
    zero at r = 0 (the centre is a set of zero measure) and beyond R. r and R in the same unit. With ``truncate=False``
    the same expression is returned beyond R too (used with a separate weight for the edge)."""
    c, R = _columns(c, R)
    r = np.asarray(r, float)[None, :]
    r_s = R / c
    x = r / r_s
    inside = (r > 0.0) & ((r <= R) | (not truncate))
    out = np.zeros(np.broadcast(x, c).shape)
    np.divide(1.0, 4.0 * np.pi * r_s**3 * _mu(c) * x * (1.0 + x) ** 2, out=out, where=inside)
    return out


def _pair_integral(s, c):
    """I(s) = int dx (1 + x)^-2 [1 / (1 + |x - s|) - 1 / (1 + min(c, x + s))] over the x in [0, c] with |x - s| <= c, by
    partial fractions. s = r / r_s; the result is zero for s >= 2 c. Arrays of one shape; any floating type."""
    one = s.dtype.type(1.0)
    out = np.zeros_like(s)
    near = (s > 0.0) & (s <= c)
    far = (s > c) & (s < 2.0 * c)
    if np.any(near):
        t, k = s[near], c[near]
        log_part = np.log1p(t) + np.log1p(-t / (one + k))            # ln(1 + s) + ln(1 + c - s) - ln(1 + c)
        out[near] = (2.0 * np.log1p(t) / (t + 2.0) ** 2 + t / ((t + 2.0) * (one + t))
                     + 2.0 * log_part / t**2
                     + (one / (one + k) - one / (one + t) - one + one / (one + k - t)) / t
                     - (one / (one + k - t) - one / (one + k)) / (one + k))
    if np.any(far):
        t, k = s[far], c[far]
        out[far] = (2.0 * np.log((one + k) / (one + t - k)) / (t + 2.0) ** 2
                    + (one / (one + t - k) - one / (one + k)) * (one / (t + 2.0) - one / (one + k)))
    return out


#: below this s = r / r_s the pair integral is read from its power series (the next term is of relative size s^4)
_SERIES_BELOW = 2.0e-3


def _pair_integral_series(s, c):
    """I(s) to fourth order in s, for s <= c."""
    p = 1.0 + c
    a1 = 2.0 * c * (c**2 + 3.0 * c + 3.0) / (3.0 * p**3)
    a2 = -(2.0 * c**4 + 8.0 * c**3 + 12.0 * c**2 + 8.0 * c + 3.0) / (2.0 * p**4)
    a3 = 2.0 * (8.0 * c**5 + 40.0 * c**4 + 80.0 * c**3 + 80.0 * c**2 + 40.0 * c + 5.0) / (15.0 * p**5)
    a4 = -(3.0 * c**6 + 18.0 * c**5 + 45.0 * c**4 + 60.0 * c**3 + 45.0 * c**2 + 18.0 * c + 4.0) / (3.0 * p**6)
    return s * (a1 + s * (a2 + s * (a3 + s * a4)))


def nfw_pair_profile(r, c, R):
    """lambda(r | c, R) = int d^3x u(x) u(|x - r|) for the truncated NFW profile, in closed form. Shape [n_halo, n_r].

    With s = r / r_s, mu(c) = ln(1 + c) - c / (1 + c):  lambda = I(s) / (8 pi r_s^3 mu^2 s), where

      0 < s <= c:   I = 2 ln(1 + s) / (s + 2)^2 + s / ((s + 2)(1 + s)) + 2 ln[(1 + s)(1 + c - s) / (1 + c)] / s^2
                        + [1 / (1 + c) - 1 / (1 + s) - 1 + 1 / (1 + c - s)] / s - [1 / (1 + c - s) - 1 / (1 + c)] / (1 + c)
      c < s < 2 c:  I = 2 ln[(1 + c) / (1 + s - c)] / (s + 2)^2 + [1 / (1 + s - c) - 1 / (1 + c)] [1 / (s + 2) - 1 / (1 + c)]

    and lambda = 0 for r >= 2 R (two points inside one halo are never further apart). It has unit integral over space, is
    positive, and at r = 0 equals (1 - (1 + c)^-3) / (12 pi r_s^3 mu^2). Terms in 1 / s cancel at small s, so separations
    below 0.05 r_s are evaluated in extended precision and those below 0.002 r_s (and inside the first branch) from the
    power series of I.
    """
    c, R = _columns(c, R)
    r = np.asarray(r, float)[None, :]
    if np.any(r < 0.0):
        raise ValueError("separations must not be negative")
    r_s = R / c
    s, cc = np.broadcast_arrays(r / r_s, c)
    s, cc = s.copy(), cc.copy()
    integral = _pair_integral(s, cc)
    tiny = (s > 0.0) & (s < _SERIES_BELOW) & (s <= cc)
    small = (s > 0.0) & (s < 0.05) & ~tiny
    if np.any(small):
        integral[small] = _pair_integral(s[small].astype(np.longdouble), cc[small].astype(np.longdouble)).astype(float)
    if np.any(tiny):
        integral[tiny] = _pair_integral_series(s[tiny], cc[tiny])
    norm = 8.0 * np.pi * r_s**3 * _mu(c) ** 2
    out = np.zeros(s.shape)
    np.divide(integral, norm * s, out=out, where=s > 0.0)
    at_zero = np.broadcast_to((1.0 - (1.0 + c) ** -3) / (12.0 * np.pi * r_s**3 * _mu(c) ** 2), s.shape)
    return np.where(s == 0.0, at_zero, np.maximum(out, 0.0))


def fourier_pair_profile(r, profile, logm, redshift, cosmo, k_range=(1.0e-4, 1.0e5), n_k=8192):
    """lambda(r | M) of any ``annyun.Profile`` through its Fourier transform:

        lambda(r | M) = (1 / 2 pi^2) int k^2 u(k | M)^2 j_0(k r) dk

    by one fast transform (FFTLog, mcfit) on ``n_k`` log-spaced wavenumbers per halo mass, read at the separations r by
    interpolation in ln r. Set to zero beyond twice the halo radius, where it vanishes exactly and the transform leaves
    ringing; small negative values of the ringing inside are set to zero. Shape [n_halo, n_r]. For the NFW profile it
    agrees with ``nfw_pair_profile`` to 4e-5 wherever lambda is above 1e-3 of its central value (measured for halos of
    10^12.6 to 10^15.3); the closed form is exact."""
    from annyun.ft import pk2xi_along_axis
    r = np.asarray(r, float)
    logm = np.atleast_1d(np.asarray(logm, float))
    k = np.geomspace(float(k_range[0]), float(k_range[1]), int(n_k))
    u_k = np.asarray(profile.u_k(k, logm, float(redshift), cosmo), float)
    r_t, lam = pk2xi_along_axis(k, u_k**2, axis=-1)
    r_t, lam = np.asarray(r_t, float), np.asarray(lam, float)
    if r.size and (r[r > 0.0].min(initial=np.inf) < r_t[0] or r.max() > r_t[-1]):
        raise ValueError(f"separations outside the range of the transform ({r_t[0]:.3g} to {r_t[-1]:.3g}); widen k_range")
    radius = np.asarray(profile.c_and_R(logm, float(redshift), cosmo)[1], float)
    out = np.empty((logm.size, r.size))
    with np.errstate(divide="ignore"):
        ln_r = np.log(r)
    for i in range(logm.size):
        out[i] = np.interp(ln_r, np.log(r_t), lam[i])
    return np.where(r[None, :] < 2.0 * radius[:, None], np.maximum(out, 0.0), 0.0)


def jeans_pair_factors(r, c, R, eta: float = 1.0, n_x: int = 800):
    """Satellites whose velocity dispersion follows the Jeans shape of their halo, sigma_s(x) = sigma_s S(x / R)
    (``annyun.jeans.jeans_shape_sq``: isotropic orbits, unit mean square over the satellites of a halo): the factors that
    the place of the satellites puts on the velocity moments of the one-halo pairs at separation r. Shapes [n_halo, n_r].

        "cs2"   S^2(r / R): the central-satellite pair's satellite sits at r;
        "ss2"   Lambda_2 / lambda, the mean of S^2 over one member of the satellite pairs at separation r
                (lambda = u * u, Lambda_2 = (u S^2) * u); the pair's variance is 2 sigma_s^2 times this;
        "ss4"   (Lambda_4 + Lambda_22) / (2 lambda), with Lambda_4 = (u S^4) * u and Lambda_22 = (u S^2) * (u S^2): the
                mean of ((S_1^2 + S_2^2) / 2)^2 over the pairs; the mean square of the pair's variance is
                (2 sigma_s^2)^2 times this.

    All are one where S = 1. The convolutions are integrals over the place x of one satellite with the integral over the
    other one closed (for Lambda_22 tabulated), on ``n_x`` points; only their ratios to lambda, computed in the same way,
    are returned, so the closed form of lambda stays the pair density. Where a halo has no satellite pairs (r >= 2 R)
    "ss2" and "ss4" are one. "cs2" at r >= R is the shape at the halo radius, S^2(1): the one-halo sum over mass cells
    needs it in the cell whose radii straddle r (its centre can have R < r while its upper part still holds pairs).

    ``c`` is the concentration of the satellites' profile and ``eta`` its ratio to the halo's own (1: the satellites
    follow the mass); the Jeans shape is that of satellites of concentration ``c`` in a halo of concentration ``c / eta``."""
    from annyun.jeans import jeans_shape_sq
    r = np.asarray(r, float)
    c, R = _columns(c, R)
    c, R = c[:, 0], R[:, 0]
    x = (np.arange(int(n_x)) + 0.5) / int(n_x)                    # places of the first satellite, in units of R
    edges = np.arange(int(n_x) + 1) / int(n_x)
    out = {k: np.ones((c.size, r.size)) for k in ("cs2", "ss2", "ss4")}
    for i in range(c.size):
        a, s = c[i], r / R[i]
        shape2 = jeans_shape_sq(x, a / eta, eta)
        weight = 1.0 / (1.0 + a * x) ** 2                         # x u(x) up to a constant
        tabulated = np.concatenate([[0.0], np.cumsum(shape2 * weight)]) / x.size      # int_0^y S^2 t u dt at the edges
        lo, hi = np.abs(x[None, :] - s[:, None]), np.minimum(x[None, :] + s[:, None], 1.0)
        reach = hi > lo                                           # the second satellite can sit at separation s
        plain = np.where(reach, (1.0 / (1.0 + a * lo) - 1.0 / (1.0 + a * hi)) / a, 0.0)                # int t u dt
        shaped = np.where(reach, np.interp(hi, edges, tabulated) - np.interp(lo, edges, tabulated), 0.0)
        lam = (weight * plain).sum(axis=1)
        have = lam > 0.0
        lam = np.where(have, lam, 1.0)
        out["ss2"][i] = np.where(have, (weight * shape2 * plain).sum(axis=1) / lam, 1.0)
        both = (weight * shape2**2 * plain).sum(axis=1) + (weight * shape2 * shaped).sum(axis=1)
        out["ss4"][i] = np.where(have, 0.5 * both / lam, 1.0)
        out["cs2"][i] = jeans_shape_sq(np.clip(s, 1e-6, 1.0), a / eta, eta)
    return out


def mass_cells(cumulative, logm_min: float, logm_max: float, step: float = 0.005):
    """(cell edges in log10 M, abundance of each cell) from a cumulative mass function with ``n_greater_than(log10 M)``:
    cells of ``step`` dex between the two masses."""
    n_cells = int(np.ceil((float(logm_max) - float(logm_min)) / float(step) - 1e-9))
    if n_cells < 1:
        raise ValueError("the mass range of the one-halo sum is empty")
    edges = np.linspace(float(logm_min), float(logm_max), n_cells + 1)
    n_greater = np.asarray(cumulative.n_greater_than(edges), float)
    return edges, np.maximum(n_greater[:-1] - n_greater[1:], 0.0)


def _dispersion(value, logm, name):
    """A velocity dispersion in km/s per component, given as a number or as a function of log10 M, on the mass cells."""
    sigma = np.asarray(value(logm) if callable(value) else value, float)
    sigma = np.broadcast_to(sigma, logm.shape).astype(float)
    if np.any(~np.isfinite(sigma)) or np.any(sigma < 0.0):
        raise ValueError(f"{name} must be finite and not negative")
    return sigma


class OneHaloTerms:
    """The one-halo pair densities and velocity-moment sums of one HOD, summed over the mass cells.

    mass_edges, density   edges (log10 M, increasing) and abundances of the mass cells (see ``mass_cells``); every
                    function of mass is read at the cell centres;
    hod             an ``annyun.HOD``: N_c, N_s, and the pair moments NcNs = <N_c N_s>, NsNs_minus_1 = <N_s (N_s - 1)>;
    profile         an ``annyun.NFWProfile`` for the closed forms (it supplies the concentration and the halo radius);
                    any ``annyun.Profile`` with ``convolution="fourier"``;
    convolution     "closed": lambda of the NFW profile as written out above; "fourier": lambda from u(k | M)^2 by a fast
                    transform (any profile). The central-satellite term is the profile itself in both cases; for a
                    profile that is not NFW it is read from the profile's own u_r, without the weight for the cell in
                    which the halo radius crosses the separation;
    cosmo, redshift what the profile needs to turn a mass into a radius and a concentration;
    sigma_c, sigma_s  the galaxies' own velocity dispersions per component in km/s, numbers or functions of log10 M:
                    the root of the mean variance over the halos of that mass;
    fourth_moment_ratio   <s^2> / <s>^2 of that variance s over the halos of one mass, a number or a function of log10 M.
                    One (default) when every halo of a mass has the same dispersions. When the central and the satellites
                    of a halo move with alpha times ONE dispersion sigma_h drawn per halo, s is proportional to sigma_h^2
                    for both pair types and the ratio is <sigma_h^4> / <sigma_h^2>^2: it raises the fourth moments of the
                    one-halo pairs and leaves the second moments alone.
    radial_shape    None (default): a satellite's dispersion does not depend on its place in the halo. "jeans": it is
                    sigma_s times the Jeans shape S(x / R) of the halo (``jeans_pair_factors``); sigma_s is then the
                    root of the mean variance over the satellites of the halo, as before. NFW profile only.
    """

    def __init__(self, mass_edges, density, hod, profile, cosmo, redshift, sigma_c, sigma_s, convolution="closed",
                 fourth_moment_ratio=1.0, radial_shape=None):
        from annyun import NFWProfile
        if convolution not in ("closed", "fourier"):
            raise ValueError('convolution must be "closed" or "fourier"')
        self._nfw = isinstance(profile, NFWProfile)
        if convolution == "closed" and not self._nfw:
            raise TypeError('the closed-form one-halo terms are written for annyun.NFWProfile only; for another profile '
                            'use convolution="fourier"')
        self.convolution, self.profile, self.cosmo, self.redshift = convolution, profile, cosmo, float(redshift)
        self.mass_edges = np.atleast_1d(np.asarray(mass_edges, float))
        self.density = np.atleast_1d(np.asarray(density, float))
        if self.mass_edges.ndim != 1 or self.mass_edges.size != self.density.size + 1 or np.any(np.diff(self.mass_edges) <= 0.0):
            raise ValueError("the mass cells need increasing edges, one more than their abundances")
        self.logm = 0.5 * (self.mass_edges[1:] + self.mass_edges[:-1])
        if np.any(~np.isfinite(self.density)) or np.any(self.density < 0.0):
            raise ValueError("the abundances of the mass cells must be finite and not negative")
        c, R = profile.c_and_R(self.logm, float(redshift), cosmo)
        self.concentration, self.radius = np.asarray(c, float), np.asarray(R, float)
        self._log_radius_edges = np.log(np.asarray(profile.c_and_R(self.mass_edges, float(redshift), cosmo)[1], float))
        if np.any(np.diff(self._log_radius_edges) <= 0.0):
            raise ValueError("the halo radius must grow with mass")
        self.N_c = np.asarray(hod.N_c(self.logm), float)
        self.N_s = np.asarray(hod.N_s(self.logm), float)
        self.n_c = float(np.sum(self.density * self.N_c))
        self.n_s = float(np.sum(self.density * self.N_s))
        self.n_g = self.n_c + self.n_s
        sig_c = _dispersion(sigma_c, self.logm, "sigma_c")
        sig_s = _dispersion(sigma_s, self.logm, "sigma_s")
        #: pair weight of each mass cell and the variance of the relative velocity per component, by pair type
        self.weight = {"cs": self.density * np.asarray(hod.NcNs(self.logm), float),
                       "ss": self.density * np.asarray(hod.NsNs_minus_1(self.logm), float)}
        self.pair_variance = {"cs": sig_c**2 + sig_s**2, "ss": 2.0 * sig_s**2}
        if radial_shape not in (None, "jeans"):
            raise ValueError('radial_shape must be None or "jeans"')
        if radial_shape is not None and not self._nfw:
            raise TypeError("the Jeans shape of the satellites' dispersion is written for annyun.NFWProfile only")
        self.radial_shape = radial_shape
        self._variances = (sig_c**2, sig_s**2)
        self._shape_factors: dict = {}
        ratio = np.asarray(fourth_moment_ratio(self.logm) if callable(fourth_moment_ratio) else fourth_moment_ratio, float)
        self.fourth_moment_ratio = np.broadcast_to(ratio, self.logm.shape).astype(float)
        if np.any(~np.isfinite(self.fourth_moment_ratio)) or np.any(self.fourth_moment_ratio < 1.0 - 1e-12):
            raise ValueError("fourth_moment_ratio is <s^2> / <s>^2 of a variance: finite and at least one")

    def kernel(self, pair: str, r):
        """Per mass cell [n_cell, n_r]: for "cs" u(r | M_i) times the fraction of the cell whose halos are larger than r;
        for "ss" lambda(r | M_i), which falls to zero smoothly at twice the halo radius and needs no such weight. Only
        cells that carry pairs are evaluated."""
        r = np.asarray(r, float)
        out = np.zeros((self.logm.size, r.size))
        use = self.weight[pair] > 0.0
        if not np.any(use):
            return out
        if pair == "ss":
            if self.convolution == "fourier":
                out[use] = fourier_pair_profile(r, self.profile, self.logm[use], self.redshift, self.cosmo)
            else:
                out[use] = nfw_pair_profile(r, self.concentration[use], self.radius[use])
            return out
        if not self._nfw:
            out[use] = np.asarray(self.profile.u_r(r, self.logm[use], self.redshift, self.cosmo), float)
            return out
        lo, hi = self._log_radius_edges[:-1][use, None], self._log_radius_edges[1:][use, None]
        with np.errstate(divide="ignore"):
            larger = np.clip((hi - np.log(r)[None, :]) / (hi - lo), 0.0, 1.0)
        out[use] = larger * nfw_profile(r, self.concentration[use], self.radius[use], truncate=False)
        return out

    def sums(self, pair: str, r):
        """(D, J20, J22) at the separations r for "cs" (one ordered type; the same holds for sc) or "ss": the pair density
        and its sums weighted by the pair variance and by its square, in (Mpc/h)^-6 (km/s)^n."""
        if pair not in self.weight:
            raise ValueError('pair must be "cs" or "ss"')
        base = self.weight[pair][:, None] * self.kernel(pair, r)
        ratio = self.fourth_moment_ratio[:, None]
        if self.radial_shape is None:
            variance = self.pair_variance[pair][:, None]
            return base.sum(axis=0), (base * variance).sum(axis=0), (base * variance**2 * ratio).sum(axis=0)
        factors = self.shape_factors(r)
        if pair == "cs":
            variance = self._variances[0][:, None] + self._variances[1][:, None] * factors["cs2"]
            return base.sum(axis=0), (base * variance).sum(axis=0), (base * variance**2 * ratio).sum(axis=0)
        variance = self.pair_variance["ss"][:, None]
        return (base.sum(axis=0), (base * variance * factors["ss2"]).sum(axis=0),
                (base * variance**2 * ratio * factors["ss4"]).sum(axis=0))

    def shape_factors(self, r):
        """``jeans_pair_factors`` on the mass cells that hold satellites (one elsewhere), kept for the last separations."""
        r = np.asarray(r, float)
        key = r.tobytes()
        if key not in self._shape_factors:
            use = (self.weight["cs"] > 0.0) | (self.weight["ss"] > 0.0)
            factors = {k: np.ones((self.logm.size, r.size)) for k in ("cs2", "ss2", "ss4")}
            if np.any(use):
                found = jeans_pair_factors(r, self.concentration[use], self.radius[use],
                                           eta=float(getattr(self.profile, "concentration_bias", 1.0)))
                for k in factors:
                    factors[k][use] = found[k]
            self._shape_factors = {key: factors}
        return self._shape_factors[key]

    def xi(self, r, n_g: float | None = None):
        """The two one-halo parts of xi_gg: {"1h_cs": 2 D_cs / n_g^2, "1h_ss": D_ss / n_g^2}."""
        n_g = self.n_g if n_g is None else float(n_g)
        return {"1h_cs": 2.0 * self.sums("cs", r)[0] / n_g**2, "1h_ss": self.sums("ss", r)[0] / n_g**2}
