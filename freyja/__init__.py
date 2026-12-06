"""freyja: galaxy clustering in redshift space from halo statistics, an HOD and the streaming model.

This version holds the real-space galaxy model: number densities, correlation functions and pairwise velocity moments of
the galaxy pair types. ``freyja.emulators`` (halo tables from the haloemu emulators) is imported on request only, because
it loads the emulators.

``import freyja`` loads JAX (through mcfit, the Fourier-transform library annyun imports). JAX is told here to run on the CPU unless the
environment variable JAX_PLATFORMS is already set; set it before the import to use another device.
"""
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

from annyun import HOD, NFWProfile, ZhengHOD  # noqa: E402

from .galaxies import GalaxyModel, HODNotRealisable, RealSpaceResult  # noqa: E402
from .halo_tables import MOMENTS, HaloTables  # noqa: E402
from .one_halo import OneHaloTerms, fourier_pair_profile, mass_cells, nfw_pair_profile, nfw_profile  # noqa: E402

__version__ = "0.2.0"

__all__ = ["HOD", "ZhengHOD", "NFWProfile", "GalaxyModel", "RealSpaceResult", "HODNotRealisable", "HaloTables", "MOMENTS",
           "OneHaloTerms", "mass_cells", "nfw_profile", "nfw_pair_profile", "fourier_pair_profile"]
