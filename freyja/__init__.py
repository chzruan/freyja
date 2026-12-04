"""freyja: galaxy clustering in redshift space from halo statistics, an HOD and the streaming model.

This version holds the real-space galaxy model: number densities, correlation functions and pairwise velocity moments of
the galaxy pair types. ``freyja.emulators`` (halo tables from the haloemu emulators) is imported on request only, because
it loads JAX.
"""
from annyun import HOD, NFWProfile, ZhengHOD

from .galaxies import GalaxyModel, RealSpaceResult
from .halo_tables import MOMENTS, HaloTables
from .one_halo import OneHaloTerms, mass_cells, nfw_pair_profile, nfw_profile

__version__ = "0.2.0"

__all__ = ["HOD", "ZhengHOD", "NFWProfile", "GalaxyModel", "RealSpaceResult", "HaloTables", "MOMENTS", "OneHaloTerms",
           "mass_cells", "nfw_profile", "nfw_pair_profile"]
