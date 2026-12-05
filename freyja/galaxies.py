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

Pair types: "cc" central-central, "cs" central-satellite (both orders together), "ss" satellite-satellite, "gg" all.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
from annyun import HOD, BinnedHaloModel, NFWProfile, PerBinVelocityDispersions
from annyun.velocity import (CallableGalaxyVelocityDispersions, OrderedPairVelocityMoments,
                             isotropic_gaussian_pair_densities, moments_from_densities)

from .halo_tables import MOMENTS, HaloTables
from .one_halo import OneHaloTerms, mass_cells

__all__ = ["GalaxyModel", "RealSpaceResult", "SIGMA_C_KMS", "SIGMA_S_KMS"]

if not hasattr(BinnedHaloModel, "_one_halo_channels"):       # the one place where freyja replaces a part of annyun
    raise ImportError("this annyun has no BinnedHaloModel._one_halo_channels; freyja replaces that method")

#: the galaxies' own velocity dispersions per component in the project's HOD catalogues (km/s)
SIGMA_C_KMS, SIGMA_S_KMS = 30.0, 250.0
PAIR_TYPES = ("gg", "cc", "cs", "ss")
TERMS = ("all", "1h", "2h")
_HIGHER = ("J30", "J12", "J40", "J22", "J04")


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

    def velocity(self, pair: str = "gg", term: str = "all"):
        """The pairwise velocity moments of a pair type in (km/s)^n: m10 and the central moments (those the halo tables
        carry). NaN where there are no pairs."""
        p = self.pairs(pair, term)
        return {k: np.asarray(getattr(p, k), float) for k in MOMENTS if getattr(p, k) is not None}


class GalaxyModel:
    """An HOD applied to halo tables.

    halos       ``HaloTables``;
    hod         an ``annyun.HOD``: mean occupations N_c(log10 M), N_s(log10 M), and the pair moments <N_c N_s>,
                <N_s (N_s - 1)> (by default N_s and N_s^2: a satellite needs a central, Poisson satellites);
    sigma_c, sigma_s   the galaxies' own velocity dispersions per component in km/s: numbers or functions of log10 M;
    profile     the satellite profile, ``annyun.NFWProfile("duffy08", "200m")`` by default;
    profile_geometry   "host_center" (two-halo satellites at their host centres) or "convolved_fourth_order" (annyun);
    mass_step   width in dex of the mass cells of the one-halo sum;
    floor_occupation_limit   the largest N_c + N_s allowed at the lowest mass of the tables. The tables start at a mass
                floor (10^12.5 for the emulators); an HOD that puts galaxies below it loses them WITHOUT a message as
                long as it has at most this many galaxies per halo at the floor (default 1; above it the model stops).
                Read ``occupation_at_floor``: it should be much smaller than one.
    """

    def __init__(self, halos: HaloTables, hod, *, sigma_c=SIGMA_C_KMS, sigma_s=SIGMA_S_KMS, profile=None,
                 profile_geometry="host_center", mass_step=0.005, quadrature_points=64, floor_occupation_limit=1.0,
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
        if callable(sigma_c) or callable(sigma_s):
            square = lambda f: (lambda logm: np.broadcast_to(np.asarray(f(logm) if callable(f) else f, float) ** 2,  # noqa: E731
                                                              np.shape(logm)).copy())
            self._dispersions = CallableGalaxyVelocityDispersions(sigma_c_sq=square(sigma_c), sigma_s_sq=square(sigma_s))
        else:
            B = halos.n_bins
            self._dispersions = PerBinVelocityDispersions(sigma_c_sq=np.full(B, float(sigma_c) ** 2),
                                                          sigma_s_sq=np.full(B, float(sigma_s) ** 2))
        cells, density = mass_cells(self.inputs.cumulative_n, halos.mass_edges[0], halos.mass_edges[-1], mass_step)
        self.one_halo = OneHaloTerms(cells, density, self.hod, self.profile, self.cosmo, halos.redshift, sigma_c, sigma_s)
        self.flags: list[str] = []
        self.annyun = self._binned(None)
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
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                moments = self.annyun.galaxy_velocity_moments()
            except ValueError as exc:      # a cell of the tables with a slightly negative central fourth moment
                if "negative variance" not in str(exc):
                    raise
                self.flags.append("annyun-sign-check-loosened")
                self.annyun = self._binned(1.0)
                moments = self.annyun.galaxy_velocity_moments()
        record = {"n_g_one_halo_cells_over_bins": self.one_halo.n_g / self.n_g,
                  "occupation_at_floor": self.occupation_at_floor, "one_halo_mass_cells": int(self.one_halo.logm.size)}
        self._result = RealSpaceResult(r=np.asarray(self.halos.r, float), valid=np.asarray(self.annyun.r_valid, bool).copy(),
                                       n_c=self.n_c, n_s=self.n_s, n_g=self.n_g, moments=moments, flags=tuple(self.flags),
                                       record=record)
        return self._result
