"""The galaxy model in real space: an HOD applied to halo tables.

    model = GalaxyModel(halos, hod)             # halos: HaloTables; hod: an annyun.HOD, e.g. ZhengHOD(...)
    model.n_c, model.n_s, model.n_g             # number densities of centrals, satellites, all galaxies, (Mpc/h)^-3
    res = model.real_space()
    res.xi("gg"), res.xi("cs", "2h"), ...       # correlation function of a pair type, all pairs or one- / two-halo pairs
    res.xi_parts()                              # the five parts that add up to xi_gg
    res.velocity("ss"), ...                     # m10, c20, c02, c30, c12, c40, c22, c04 of a pair type

Who does what:
  two-halo pairs   annyun (``BinnedHaloModel``): the occupation of every mass bin, weighted by the mass function inside
                   the bin, times the tables of each pair of bins; a galaxy's velocity is its host's plus its own Gaussian
                   velocity; satellites sit at their host centres unless ``profile_geometry`` says otherwise;
  one-halo pairs   the closed forms of ``freyja.one_halo`` (annyun's own one-halo term, which integrates the satellite
                   profile numerically, is not used);
  totals           annyun's algebra: pair densities and the sums of every moment are added, then normalised, so the
                   moments of a combined sample contain the differences between the means of its parts.

What contributes nothing (decisions of 2026-12-05), each reported in ``res.flags`` and ``res.left_out``:
  cells without a value   a pair of mass bins that has no value at a separation is left out of the two-halo sums there;
  negative variance       where the two-halo pairs of one type (cc, cs, sc or ss) come out, at a separation, with a negative
                          c20, c02, c40, c22 or c04, these pairs are left out at that separation: of that type, of the
                          combined types and of all galaxies. (The rule acts on the summed pair type, not on the cells of
                          the halo tables: many cells of mass-bin tables made by differencing have a slightly negative
                          moment, they hold a third to two thirds of the two-halo pairs below 3 Mpc/h, and their noise
                          cancels in the sums.)
An HOD that the model cannot represent stops with ``HODNotRealisable``.

Pair types: "cc" central-central, "cs" central-satellite (both orders together), "ss" satellite-satellite, "gg" all.
"""
from __future__ import annotations

import dataclasses
import warnings
from dataclasses import dataclass, field

import numpy as np
from annyun import HOD, BinnedHaloModel, NFWProfile, PerBinVelocityDispersions
from annyun.velocity import (CallableGalaxyVelocityDispersions, OrderedPairVelocityMoments,
                             combine_one_two_halo_channels, isotropic_gaussian_pair_densities, moments_from_densities)

from .halo_tables import MOMENTS, RAW_MOMENTS, HaloTables
from .one_halo import OneHaloTerms, mass_cells

__all__ = ["GalaxyModel", "RealSpaceResult", "HODNotRealisable", "SIGMA_C_KMS", "SIGMA_S_KMS"]

if not hasattr(BinnedHaloModel, "_one_halo_channels"):       # the one place where freyja replaces a part of annyun
    raise ImportError("this annyun has no BinnedHaloModel._one_halo_channels; freyja replaces that method")

#: the galaxies' own velocity dispersions per component in the project's HOD catalogues (km/s)
SIGMA_C_KMS, SIGMA_S_KMS = 30.0, 250.0
PAIR_TYPES = ("gg", "cc", "cs", "ss")
TERMS = ("all", "1h", "2h")
_HIGHER = ("J30", "J12", "J40", "J22", "J04")
_VARIANCES = ("c20", "c02", "c40", "c22", "c04")


class HODNotRealisable(ValueError):
    """The HOD has halos with satellites that too often have no central.

    With the default pair moments of ``annyun.HOD`` (a satellite needs a central, satellites are Poisson) the chance of at
    least one satellite, 1 - exp(-N_s), cannot exceed N_c. A wide central step breaks this at high mass, where N_s is
    several and N_c is still below one. The mock catalogues of this project are drawn under the same rule and refuse such
    an HOD too, so the model stops instead of answering for a galaxy sample that cannot be drawn. A likelihood should
    treat this error as a point outside the prior. An HOD with other statistics states them itself by overriding
    ``NcNs`` and ``NsNs_minus_1``; it is then not checked."""


class _BinnedModel(BinnedHaloModel):
    """annyun's mass-bin model with its one-halo term replaced by the closed forms."""

    one_halo_terms: OneHaloTerms | None = None

    def _one_halo_channels(self):
        r = self.inputs.tables.r
        higher = self.inputs.tables.has_higher_order
        terms = self.one_halo_terms

        def channel(name, pair):
            if pair is None or terms is None:
                D = J20 = J22 = np.zeros(r.size)
            else:
                D, J20, J22 = (x * self.r_valid for x in terms.sums(pair, r))
            g = isotropic_gaussian_pair_densities(D, J20, J22 if higher else None)
            return moments_from_densities(D, g["J10"], g["J20"], g["J02"], **{k: g[k] for k in _HIGHER if k in g},
                                          tolerance=self.tolerance, allow_signed_density=True, r=r, pair_channel=name,
                                          halo_term="1h", assumptions=self._assumptions())

        return OrderedPairVelocityMoments(cc=channel("cc", None), cs=channel("cs", "cs"), sc=channel("sc", "cs"),
                                          ss=channel("ss", "ss"))


class _TolerantHOD(HOD):
    """The user's HOD, unchanged, with its consistency check (a halo with a satellite has a central) applied at
    ``tolerance`` at least. Without an upper mass cut N_c of a wide central step stays below one by up to about 1e-6
    where N_s is 20 or more, which annyun's check at 1e-12 would refuse. Every occupation is read from the user's HOD."""

    def __init__(self, hod, tolerance):
        self.hod = hod
        self.tolerance = float(tolerance)

    def N_c(self, logM):
        return self.hod.N_c(logM)

    def N_s(self, logM):
        return self.hod.N_s(logM)

    def NcNs(self, logM):
        return self.hod.NcNs(logM) if hasattr(self.hod, "NcNs") else self.hod.N_s(logM)

    def NsNs_minus_1(self, logM):
        return self.hod.NsNs_minus_1(logM) if hasattr(self.hod, "NsNs_minus_1") else self.hod.N_s(logM) ** 2

    def uses_default_pair_moments(self):
        check = getattr(self.hod, "uses_default_pair_moments", None)
        return bool(check()) if callable(check) else False

    def check_realizable(self, logM, *, N_c=None, N_s=None, tolerance=1e-12):
        check = getattr(self.hod, "check_realizable", None)
        if callable(check):
            check(logM, N_c=N_c, N_s=N_s, tolerance=max(float(tolerance), self.tolerance))


@dataclass(frozen=True)
class RealSpaceResult:
    """Real-space statistics of the galaxies and of their pair types."""

    r: np.ndarray                     # separations of the halo tables, Mpc/h
    valid: np.ndarray                 # separations at which the model has halo values
    n_c: float
    n_s: float
    n_g: float
    moments: object                   # annyun.GalaxyVelocityMomentsResult: every pair density and moment sum
    flags: tuple = ()
    record: dict = field(default_factory=dict)
    #: per separation, the share of all galaxy pairs that contributes nothing: "no_value_bound" (an upper bound for the
    #: cells of the halo tables without a value) and "negative_variance" (two-halo pair types left out, see the module text)
    left_out: dict = field(default_factory=dict)

    def _norm(self, pair):
        return {"gg": self.n_g**2, "cc": self.n_c**2, "cs": 2.0 * self.n_c * self.n_s, "ss": self.n_s**2}[pair]

    def pairs(self, pair: str = "gg", term: str = "all"):
        """annyun's record of one pair type (pair density D, the sums J.., the moments m.., c..)."""
        if pair not in PAIR_TYPES or term not in TERMS:
            raise ValueError(f"pair must be one of {PAIR_TYPES} and term one of {TERMS}")
        m = self.moments
        tol = m.numerical_tolerance
        source = {"all": m.channels, "1h": m.one_halo, "2h": m.two_halo}[term]
        if pair == "gg":
            return m.total if term == "all" else source.total(tolerance=tol, allow_signed_density=term == "1h")
        if pair == "cs":
            return source.combined_cs_sc(tolerance=tol, allow_signed_density=term == "1h")
        return source.channel(pair)

    def pair_density(self, pair: str = "gg", term: str = "all"):
        """D(r) in (Mpc/h)^-6: the density of ordered pairs of that type per unit volume of separation."""
        return np.asarray(self.pairs(pair, term).D, float)

    def xi(self, pair: str = "gg", term: str = "all"):
        """The correlation function of a pair type: D / (n_a n_b) - 1 for all pairs or the two-halo pairs, D / (n_a n_b)
        for the one-halo pairs (n_a n_b: n_g^2, n_c^2, 2 n_c n_s for cs and sc together, n_s^2). NaN where the model has
        no halo values."""
        with np.errstate(invalid="ignore", divide="ignore"):
            out = self.pair_density(pair, term) / self._norm(pair) - (0.0 if term == "1h" else 1.0)
        return np.where(self.valid, out, np.nan)

    def xi_parts(self):
        """The five parts of xi_gg, which add up to it: one-halo cs and ss, and the two-halo pair types with their share
        of the uncorrelated pairs removed (f_c^2, 2 f_c f_s, f_s^2)."""
        f_c, f_s = self.n_c / self.n_g, self.n_s / self.n_g
        d = lambda pair, term: self.pair_density(pair, term) / self.n_g**2          # noqa: E731
        parts = {"1h_cs": d("cs", "1h"), "1h_ss": d("ss", "1h"), "2h_cc": d("cc", "2h") - f_c**2,
                 "2h_cs": d("cs", "2h") - 2.0 * f_c * f_s, "2h_ss": d("ss", "2h") - f_s**2}
        return {k: np.where(self.valid, v, np.nan) for k, v in parts.items()}

    def velocity(self, pair: str = "gg", term: str = "all", about_zero: bool = False):
        """The pairwise velocity moments of a pair type in (km/s)^n, first to fourth order (those the halo tables carry):
        m10 and the central moments c20, c02, c30, c12, c40, c22, c04, or with ``about_zero`` the moments about zero
        m10, m20, m02, m30, m12, m40, m22, m04 (v_r along the separation, v_t one component across it). NaN where there
        are no pairs."""
        p = self.pairs(pair, term)
        names = RAW_MOMENTS if about_zero else MOMENTS
        return {k: np.asarray(getattr(p, k), float) for k in names if getattr(p, k) is not None}


class GalaxyModel:
    """An HOD applied to halo tables.

    halos       ``HaloTables``;
    hod         an ``annyun.HOD``: mean occupations N_c(log10 M), N_s(log10 M), and the pair moments <N_c N_s>,
                <N_s (N_s - 1)> (by default N_s and N_s^2: a satellite needs a central, Poisson satellites);
    sigma_c, sigma_s   the galaxies' own velocity dispersions per component in km/s: numbers or functions of log10 M;
    velocity_bias   instead of sigma_c and sigma_s: the scheme with one dispersion per halo, an
                ``annyun.HaloDispersionVelocityBias`` (``freyja.emulators.velocity_bias`` builds it on the released
                emulator of the halo dispersion). Every halo has one dispersion sigma_h, drawn about a median that depends
                on mass; its central moves with alpha_c sigma_h and its satellites with alpha_s sigma_h. The second moments
                use alpha^2 <sigma_h^2>; the fourth moments of the one-halo pairs also carry <sigma_h^4> / <sigma_h^2>^2.
                For the two-halo pairs each galaxy's own velocity is still a Gaussian with the mean variance of its host
                mass: their fourth moments miss the factor exp(4 s^2) on each galaxy's own fourth moment (one per cent
                of that part for a scatter s = 0.05 in ln sigma_h; about 0.1 per cent of the whole fourth moment of
                two-halo pairs at a few Mpc/h for the emulator's scatter);
    radial_shape   None (default) or "jeans": the satellites' dispersion follows the Jeans shape of their halo against
                the distance from its centre (``freyja.one_halo.jeans_pair_factors``), with the same mean over the halo's
                satellites. Only the one-halo pairs are changed. For the two-halo pairs every satellite keeps a Gaussian
                velocity with the mean variance, which leaves out two things: the factor <S^4> on each satellite's own
                fourth moment (the mean of the fourth power of the shape over a halo's satellites: 1.01 to 1.08 for
                concentrations 4 to 15, more for less concentrated satellites), and, with satellites placed in their
                halos, the link between a satellite's place and its dispersion. The second moments of two-halo pairs
                are exact with satellites at their host centres. A ``velocity_bias`` with its own ``radial_shape``
                sets it, and ``radial_shape=None`` here does not switch that off. A profile with
                ``concentration_bias`` (satellites more or less concentrated than their halo) is used with the halo's
                own concentration for the shape;
    profile     the satellite profile, ``annyun.NFWProfile("duffy08", "200m")`` by default;
    profile_geometry   "host_center" (two-halo satellites at their host centres) or "convolved_fourth_order" (annyun);
    mass_step   width in dex of the mass cells of the one-halo sum;
    one_halo_convolution   "closed": the satellite profile convolved with itself as written out for NFW (default);
                "fourier": the same from u(k | M)^2 by a fast transform, for any profile (``freyja.one_halo``);
    floor_occupation_limit   the largest N_c + N_s allowed at the lowest mass of the tables. The tables start at a mass
                floor (10^12.5 for the emulators); an HOD that puts galaxies below it loses them WITHOUT a message as
                long as it has at most this many galaxies per halo at the floor (default 1; above it the model stops).
                Read ``occupation_at_floor``: it should be much smaller than one.
    """

    def __init__(self, halos: HaloTables, hod, *, sigma_c=SIGMA_C_KMS, sigma_s=SIGMA_S_KMS, velocity_bias=None,
                 radial_shape=None, profile=None,
                 profile_geometry="host_center", mass_step=0.005, one_halo_convolution="closed", quadrature_points=64,
                 floor_occupation_limit=1.0,
                 unsupported_cells="drop-with-budget", realizable_tolerance=1.0e-5):
        from astropy.cosmology import FlatLambdaCDM
        if not isinstance(halos, HaloTables):
            raise TypeError("halos must be a freyja.HaloTables")
        self.halos = halos
        self.hod = _TolerantHOD(hod, realizable_tolerance)
        self.profile = NFWProfile("duffy08", "200m") if profile is None else profile
        self.cosmo = FlatLambdaCDM(H0=100.0 * float(halos.cosmology["h"]), Om0=float(halos.cosmology["Omega_m"]))
        self.inputs = halos.annyun_inputs()
        self._settings = {"profile_geometry": profile_geometry, "quadrature_points": int(quadrature_points),
                          "support_occupancy_tolerance": float(floor_occupation_limit),
                          "unsupported_cells": unsupported_cells}
        fourth_moment_ratio = 1.0
        self.velocity_bias = velocity_bias
        if velocity_bias is not None:
            if (sigma_c, sigma_s) != (SIGMA_C_KMS, SIGMA_S_KMS):
                raise ValueError("give either velocity_bias or sigma_c and sigma_s, not both")
            for name in ("evaluate", "fourth_moment_ratio"):
                if not callable(getattr(velocity_bias, name, None)):
                    raise TypeError(f"velocity_bias needs a method {name}(logM=...), as annyun.HaloDispersionVelocityBias")

            def on_masses(method, field=None):
                def function(logm):
                    masses = np.asarray(logm, float)
                    values = method(logM=masses.ravel())
                    return np.asarray(values if field is None else getattr(values, field), float).reshape(masses.shape)
                return function

            variance_c = on_masses(velocity_bias.evaluate, "sigma_c_sq")
            variance_s = on_masses(velocity_bias.evaluate, "sigma_s_sq")
            sigma_c, sigma_s = (lambda logm: np.sqrt(variance_c(logm))), (lambda logm: np.sqrt(variance_s(logm)))
            fourth_moment_ratio = on_masses(velocity_bias.fourth_moment_ratio)
            if radial_shape is None:                      # the scheme's own choice, unless the caller makes one
                radial_shape = getattr(velocity_bias, "radial_shape", None)
        if callable(sigma_c) or callable(sigma_s):
            square = lambda f: (lambda logm: np.broadcast_to(np.asarray(f(logm) if callable(f) else f, float) ** 2,  # noqa: E731
                                                              np.shape(logm)).copy())
            self._dispersions = CallableGalaxyVelocityDispersions(sigma_c_sq=square(sigma_c), sigma_s_sq=square(sigma_s))
        else:
            B = halos.n_bins
            self._dispersions = PerBinVelocityDispersions(sigma_c_sq=np.full(B, float(sigma_c) ** 2),
                                                          sigma_s_sq=np.full(B, float(sigma_s) ** 2))
        cells, density = mass_cells(self.inputs.cumulative_n, halos.mass_edges[0], halos.mass_edges[-1], mass_step)
        self.one_halo = OneHaloTerms(cells, density, self.hod, self.profile, self.cosmo, halos.redshift, sigma_c, sigma_s,
                                     convolution=one_halo_convolution, fourth_moment_ratio=fourth_moment_ratio,
                                     radial_shape=radial_shape)
        self.flags: list[str] = []
        try:
            self.annyun = self._binned(None)
        except ValueError as exc:
            if "cannot realize" in str(exc):
                raise HODNotRealisable(f"{exc}. With the default pair moments a halo with a satellite must have a "
                                       "central; narrow the central step or give the HOD its own NcNs and NsNs_minus_1"
                                       ) from exc
            raise
        self.n_c, self.n_s, self.n_g = (float(x) for x in self.annyun.number_densities())
        floor = float(halos.mass_edges[0])
        self.occupation_at_floor = float(self.hod.N_c(floor)) + float(self.hod.N_s(floor))
        self._result: RealSpaceResult | None = None

    def _binned(self, tolerance):
        extra = {} if tolerance is None else {"tolerance": float(tolerance)}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = _BinnedModel(self.inputs, self.hod, cosmo=self.cosmo, profile=self.profile,
                                 dispersions=self._dispersions, occupation_weighting="cumulative-quadrature",
                                 **self._settings, **extra)
        model.one_halo_terms = self.one_halo
        return model

    def real_space(self) -> RealSpaceResult:
        """Number densities, correlation functions and pairwise velocity moments of all pair types."""
        if self._result is not None:
            return self._result
        r = np.asarray(self.halos.r, float)
        valid = np.asarray(self.annyun.r_valid, bool).copy()
        record = {"n_g_one_halo_cells_over_bins": self.one_halo.n_g / self.n_g,
                  "occupation_at_floor": self.occupation_at_floor, "one_halo_mass_cells": int(self.one_halo.logm.size)}
        budget_model = self.annyun
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                moments = self.annyun.galaxy_velocity_moments()
                ill_share = np.zeros(r.size)
            except ValueError as exc:
                if "negative variance" not in str(exc):
                    raise
                budget_model = self._binned(1.0)        # annyun's sums with its sign check off; the check is redone below
                moments, ill_share, left = self._without_negative_variance(budget_model.galaxy_velocity_moments(), exc)
                record["negative_variance_left_out"] = left
                self.flags.append("pairs-with-negative-variance-left-out")
            # cells of the tables without a value at a separation the model answers for
            lost = (self.halos.status == 2) | (self.halos.status == 3)
            no_value = np.zeros(r.size)
            if np.any(lost[:, :, valid]):
                no_value = np.where(valid, np.asarray(budget_model.error_budget().dropped_pair_fraction, float), 0.0)
                if np.any(no_value > 0.0):
                    self.flags.append("cells-without-value-left-out")
                    upper = np.triu(np.ones(lost.shape[:2], bool))[:, :, None]           # each pair of bins once
                    record["cells_without_value"] = int((lost & upper)[:, :, valid].sum())
                    record["largest_no_value_bound"] = float(no_value.max())
        self._result = RealSpaceResult(r=r, valid=valid, n_c=self.n_c, n_s=self.n_s, n_g=self.n_g, moments=moments,
                                       flags=tuple(self.flags), record=record,
                                       left_out={"no_value_bound": no_value, "negative_variance": ill_share})
        return self._result

    def _without_negative_variance(self, loose, cause):
        """annyun's result computed with its sign check off -> the result with every two-halo pair type left out where
        its variance or one of its fourth moments is negative beyond annyun's tolerance, checked again at that tolerance.
        Returns (result, share of all pairs left out per separation, list of what was left out)."""
        tol = float(self.annyun.tolerance)
        r = np.asarray(self.halos.r, float)
        before = np.asarray(loose.total.D, float)
        removed = np.zeros(r.size)
        left, channels = [], {}
        for name in ("cc", "cs", "sc", "ss"):
            ch = loose.two_halo.channel(name)
            has = np.asarray(ch.valid, bool)
            ill = np.zeros(r.size, bool)
            for key in _VARIANCES:
                values = getattr(ch, key)
                if values is None or not has.any():
                    continue
                values = np.asarray(values, float)
                limit = -tol * max(1.0, float(np.max(np.abs(values[has]))))          # annyun's own limit
                found = has & (values < limit)
                for i in np.flatnonzero(found & ~ill):
                    left.append({"pair_type": name, "r": float(r[i]), "moment": key, "value": float(values[i]),
                                 "share_of_all_pairs": float(ch.D[i] / before[i])})
                ill |= found
            removed += np.where(ill, np.asarray(ch.D, float), 0.0)
            sums = {k: np.where(ill, 0.0, np.asarray(getattr(ch, k), float)) for k in ("D", "J10", "J20", "J02", *_HIGHER)
                    if getattr(ch, k) is not None}
            channels[name] = moments_from_densities(sums.pop("D"), sums.pop("J10"), sums.pop("J20"), sums.pop("J02"), **sums,
                                                    tolerance=tol, r=r, pair_channel=name, halo_term="2h",
                                                    assumptions=ch.assumptions)
        if not left:
            raise cause               # the sign check failed somewhere else than in a two-halo pair type
        two_halo = OrderedPairVelocityMoments(**channels)
        combined, total = combine_one_two_halo_channels(loose.one_halo, two_halo, tolerance=tol)
        result = dataclasses.replace(loose, two_halo=two_halo, channels=combined, total=total, numerical_tolerance=tol)
        with np.errstate(invalid="ignore", divide="ignore"):
            share = np.where(before > 0.0, removed / before, 0.0)
        return result, share, left
