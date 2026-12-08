"""Halo tables from the released haloemu emulators (the only module of freyja that imports haloemu).

At one cosmology:
  mass function   ``hmf``, continued to 10^15.3 on request, then its ratio to Tinker et al. (2008) held to 10^15.48;
  samples         the trained density-threshold samples and, without an upper mass cut, samples at 0.05-dex mass edges
                  beyond the trained edge down to lg n = -7.38;
  velocities      m10, m20, m02, m30, m12, m40, m22, m04 of all pairs of samples on the 59 shells, from one call of
                  ``vel_nbar_pt_m40_m22_m04`` (it returns the lower moments it is built on);
  clustering      1 + xi_hh of all pairs of samples from ``xi_hh_nbar_pt``: by default POINT values at the shell centres,
                  which is what an integral over separation (the streaming model) reads; with ``pair_density="shell"`` the
                  r^2-weighted average over each of the 59 shells, which is what counts of pairs in shells measure (use it
                  to compare with catalogues). The velocity moments are the emulators' shell averages in both cases;
  mass bins       ``HaloTables.from_thresholds``.

Mass bins: 0.05 dex from ``logm_min`` (12.5: no mass function is served below). Without ``logm_max`` the bins run up to the
mass of the sample at lg n = -7.38 (10^15 at the fiducial cosmologies; the emulators' continuation, tested to lg n = -6.031
only), followed by one open bin to 10^15.48 that carries the moments and clustering of that sample. Mass edges below the
mass of the densest trained sample (lg n = -2.905; 10^12.53-12.59 at the fiducial cosmologies) continue ln(1 + xi_hh) and
the velocity moments along straight lines in lg n through the two densest samples (``dense_end="extrapolate"``, since
2026-12-07; tested at the three fiducial cosmologies, where the edge at 10^12.5 lies 0.03-0.10 dex in lg n beyond the
densest sample; over the training cosmologies it lies up to 0.31 dex beyond, and a test with the densest samples left
out gives there 1 + xi_hh within 1.1 per cent, the mean infall 2-5.5 per cent too weak and the dispersions 2-5.5 per
cent low at 3-10 Mpc/h for the continued bins; ``halo_tables`` warns beyond ``DENSE_END_TESTED`` = 0.1 dex). With
``logm_max`` the bins stop there; it must not exceed the trained edge.

This is the halo side of the redshift-space f(R) recovery tests of 2026-11-29 (halobias,
analysis/fr_recovery_rsd_fullmass_20261129_v1/fm_halo.py), with the gravity model and the redshift as arguments; those
tests read the densest sample below its mass, which is ``dense_end="hold"`` here.

"""
from __future__ import annotations

import time
import warnings

import numpy as np

from .halo_tables import RAW_MOMENTS, HaloTables

__all__ = ["halo_tables", "velocity_bias", "MassFunction"]

VELOCITY_LABEL = "vel_nbar_pt_m40_m22_m04"
LOGM_CONT, LOGM_BOUND = 15.3, 15.5
LOGM_TAIL = 15.48        # upper edge of the open bin (the mass function's last mass with halos)
LGN_EXT = -7.38          # sparsest sample the velocity emulators serve
LGN_TESTED = -6.031      # sparsest sample their continuation was tested at
EXT_MIN_WIDTH = 0.025    # an edge closer than this to the trained edge or to the last sample is dropped
R_FLOOR, R_CEILING = 0.5, 154.0
DENSE_END_TESTED = 0.1    # dex in lg n beyond the densest sample up to which the continued dense end was tested
CMF_STEP = 0.005         # step of the tabulated n(>= M) in dex
REDSHIFTS = (0.25,)      # the redshifts at which all three emulators are released
DISPERSION_LABEL = "halo_dispersion"
DISPERSION_LOGM = (12.4, 15.45)   # the emulator's masses with its continuation at the top; held at these values outside


class MassFunction:
    """n(>= M): the released hmf, continued to 10^15.3 on request, then its ratio to Tinker et al. (2008) held to 10^15.48."""

    def __init__(self, reg, gravity, redshift, theta):
        from haloemu.properties import hmf_reference
        self.ref = hmf_reference
        self.art = reg.load("hmf", gravity, redshift)
        meta = self.art.meta
        if meta.get("default_cleaning") != "strict" or meta.get("default_route") != "strict":
            raise RuntimeError("expected the current strict hmf")
        keys = list(self.art.theta_keys)
        if keys[:4] != ["Omega_m", "h", "n_s", "S_8"]:
            raise RuntimeError(f"unexpected parameter order of hmf: {keys}")
        self.reg, self.gravity, self.redshift = reg, gravity, float(redshift)
        self.th = np.asarray(theta, float)[:len(keys)]
        self.th4 = self.th[:4]
        n_cont = self._served([LOGM_CONT])[0]
        self.held = n_cont / self.ref.reference_at(self.th4, self.redshift, [LOGM_CONT], 15.2)[0]

    def _served(self, m):
        return np.asarray(self.reg.predict_mass("hmf", self.gravity, self.redshift, self.th, np.asarray(m, float),
                                                extrapolate=True), float).reshape(-1)

    def n_greater_than(self, logM):
        m = np.atleast_1d(np.asarray(logM, float))
        out = np.full(m.size, np.nan)
        a = m <= LOGM_CONT + 1e-12
        b = (m > LOGM_CONT + 1e-12) & (m < LOGM_BOUND - 1e-9)
        if a.any():
            out[a] = self._served(m[a])
        if b.any():
            out[b] = self.held * self.ref.reference_at(self.th4, self.redshift, np.minimum(m[b], LOGM_TAIL), 15.2)
        out[m >= LOGM_BOUND - 1e-9] = 0.0
        if np.isnan(out).any():
            raise ValueError("mass outside the support of the mass function")
        return out.reshape(np.shape(np.asarray(logM, float)))

    def mass_at(self, lgn):
        return float(np.asarray(self.art.mass_from_abundance(self.th, 10.0 ** np.asarray([lgn], float), extrapolate=True),
                                float).reshape(-1)[0])


def edges_and_samples(mf, lev, logm_min, logm_max, dlgm):
    """(mass edges, lg n of the samples: the trained ones and, without an upper mass cut, the new ones; record)."""
    lev = np.asarray(lev, float)
    if not dlgm > 0.0:
        raise ValueError("the bin width dlgm must be positive")
    m_top = mf.mass_at(lev[-1])
    try:                       # for the record only; where n(>= logm_min) is below the densest sample's density the mass
        m_dense = mf.mass_at(lev[0])            # function is not served down to that sample
    except ValueError:
        m_dense = None
    rec = {"logm_min": float(logm_min), "logm_max": None if logm_max is None else float(logm_max), "dlgm": float(dlgm),
           "M_densest_sample": m_dense, "M_trained_edge": m_top}
    if logm_max is not None:
        if logm_max > m_top + 1e-9:
            raise ValueError(f"the bins end at {logm_max}, above the trained edge {m_top:.3f} of this cosmology")
        n = int(round((logm_max - logm_min) / dlgm))
        if n < 1 or abs(n * dlgm - (logm_max - logm_min)) > 1e-6:
            raise ValueError(f"the mass range {logm_min}-{logm_max} is not a whole number of bins of {dlgm} dex")
        return np.round(np.linspace(logm_min, logm_max, n + 1), 6), lev, rec
    if logm_min > m_top - 0.5 * dlgm:
        raise ValueError(f"logm_min = {logm_min} leaves no bin below the trained edge {m_top:.3f} of this cosmology")
    m_ext = mf.mass_at(LGN_EXT)
    base = np.round(np.arange(logm_min, m_top - 0.5 * dlgm, dlgm), 6)
    grid = np.round(np.arange(logm_min, m_ext, dlgm), 6)
    extra = np.array([float(x) for x in grid if x - m_top >= EXT_MIN_WIDTH and m_ext - x >= EXT_MIN_WIDTH] + [m_ext])
    lgn_new = np.log10(mf.n_greater_than(extra))
    if not (abs(lgn_new[-1] - LGN_EXT) < 1e-4 and np.all(np.diff(lgn_new) < 0) and lgn_new[0] < lev[-1]):
        raise RuntimeError(f"the continued samples are not ordered: {lgn_new}")
    lgn_new[-1] = LGN_EXT
    edges = np.concatenate([base, [m_top], extra, [LOGM_TAIL]])
    if np.any(np.diff(edges) <= 0):
        raise RuntimeError(f"the mass edges are not increasing: {edges}")
    rec.update({"M_last_sample": m_ext, "lg_n_new": lgn_new.tolist(), "mass_new": extra.tolist(),
                "bins_below_the_densest_sample": 0 if m_dense is None else int(np.sum(edges[1:] <= m_dense + 1e-9))})
    return edges, np.concatenate([lev, lgn_new]), rec


def threshold_inputs(reg, gravity, redshift, theta, req, shell_average=False, no_variance="keep", continuation=None):
    """The eight moments [n_pair, 59], the minimum-separation mask, the grid, and 1 + xi_hh [n, n, 59] at the shell centres
    or (``shell_average``) averaged over each shell with weight r^2 (16 Gauss-Legendre radii per shell, as haloemu's
    mass-bin conversion of the velocity moments).

    ``no_variance``: for some pairs of samples (nearly all with a continued sample) m20 - m10^2 or m02 is not positive at
    a few separations; haloemu's ``vel_nbar_pt_c20`` and ``vel_nbar_pt_c02`` give no value there. "keep" uses the moments
    as they come; "missing" gives these cells no velocity moments, so that every mass bin built on one has no value.

    ``continuation``: haloemu's rule for the samples beyond the trained edge; None leaves haloemu's default, which since
    haloemu's release of 2026-12-08 is the measured continuation of xi and c20 ("measured"); "rule" asks for the one served
    until then."""
    more = {} if continuation is None else {"continuation": continuation}
    req = [float(x) for x in req]
    p = reg.predict(VELOCITY_LABEL, gravity, redshift, list(theta), lg_nbar=req, **more)
    G = {"edges": np.asarray(p["r_edges"], float), "r": np.asarray(p["r"], float), "lgn": np.asarray(p["lg_nbar"], float),
         "pi": np.asarray(p["pair_i"]), "pj": np.asarray(p["pair_j"])}
    if not np.allclose(G["lgn"], req, atol=3e-3) or G["edges"].size != 60:
        raise RuntimeError("the velocity emulator did not return the samples asked for on the 59 shells")
    M = {k: np.asarray(p[k], float) for k in RAW_MOMENTS}
    inside = np.asarray(p["inside_r_min"], bool)
    with np.errstate(invalid="ignore"):
        bad = ~inside & np.isfinite(M["m10"]) & (~(M["m20"] - M["m10"] ** 2 > 0.0) | ~(M["m02"] > 0.0))
    if no_variance == "missing":
        M = {k: np.where(bad, np.nan, v) for k, v in M.items()}
    xi_art = reg.load("xi_hh_nbar_pt", gravity, redshift)
    if shell_average:
        from haloemu.properties import vel_massbin as VM
        rq, wq = VM.shell_quadrature(G["edges"], VM.QUAD_POINTS)
        xr = xi_art.predict(list(theta), r=rq.ravel(), lg_nbar=req, **more)
    else:
        xr = xi_art.predict(list(theta), r=G["r"], lg_nbar=req, **more)
    if not np.allclose(np.asarray(xr["lg_nbar"], float), G["lgn"], atol=3e-3):
        raise RuntimeError("the xi samples are not the velocity emulator's")
    q = 1.0 + (VM.shell_average(np.asarray(xr["xi_hh"], float), wq) if shell_average else np.asarray(xr["xi_hh"], float))
    if q.shape != (len(req), len(req), G["r"].size) or not np.all(np.isfinite(q)):
        raise RuntimeError("xi_hh_nbar_pt returned an incomplete cube")
    rec = {k: int(np.asarray(p[k], bool).sum()) for k in ("inside_r_min", "not_covered", "held", "clipped", "held_edge",
                                                         "extrapolated", "beyond_validated", "c40_not_positive",
                                                         "c22_not_positive") if k in p}
    rec.update({"no_variance": no_variance, "sample_pair_cells_without_variance": int(bad.sum()),
                "continuation": p.get("continuation", "rule") if continuation is not None else "haloemu's default",
                "xi_not_ok_pairs": int((~np.asarray(xr["ok"], bool)).sum()), "min_pair_density": float(q.min()),
                "b1E_xi_over_velocity_max_abs_minus_1": float(np.max(np.abs(np.asarray(xr["b1E"], float)
                                                                            / np.asarray(p["b1E"], float) - 1.0)))})
    return M, inside, G, q, rec


def halo_tables(cosmology, *, gravity="fRn1", redshift=0.25, logm_min=12.5, logm_max=None, dlgm=0.05, pair_density="point",
                dense_end="extrapolate", no_variance="keep", continuation=None, registry=None):
    """``HaloTables`` at one cosmology from the released emulators.

    cosmology   a dictionary with Omega_m, h, n_s, S_8 (S_8 = sigma_8 sqrt(Omega_m / 0.3)) and, for "fRn1", logf_R0; or the
                values in the emulators' order (Omega_m, h, n_s, S_8[, logf_R0]);
    gravity     "LCDM" or "fRn1";  redshift: 0.25 exactly (the redshift of the released velocity emulators);
    pair_density  "point": 1 + xi_hh at the shell centres (for integrals over separation); "shell": its average over each
                shell (for comparisons with pair counts in shells);
    dense_end   mass edges below the mass of the densest trained sample: "extrapolate" (default since 2026-12-07)
                continues ln(1 + xi_hh) and the velocity moments along straight lines in lg n through the two densest
                samples; "hold" reads the densest sample (the rule until then; the lightest bins then cluster 2.5 to 6.4
                per cent too strongly with haloes of 10^13.5-14 at 3-5 Mpc/h, validation/table_options.md);
    no_variance   pairs of samples whose second moments give no positive variance at a separation (haloemu's own c20 and
                c02 have no value there): "keep" (default) uses the moments as they come; "missing" leaves every mass bin
                built on such a cell without a value there. NOT recommended: the galaxy model then leaves out up to 16 to
                32 per cent of the pairs at 1-5 Mpc/h and its central-satellite c20 at 3-5 Mpc/h comes out 2 to 16 per
                cent low (validation/table_options.md); kept so that the test can be repeated.
    continuation  haloemu's rule for the samples beyond its trained edge (haloes above about 10^14.4): None for haloemu's
                default, which since haloemu's release of 2026-12-08 is "measured": the continuation of xi and c20 measured
                in the fiducial boxes (with it the tables agree with pairs of haloes counted in the boxes to 0-5 per cent
                from 3 Mpc/h in every mass class; validation/massive_host_halo_pairs_measured.md). "rule": the continuation
                served until then (the tables' 1 + xi 20-25 per cent high for haloes above 10^15;
                validation/massive_host_halo_pairs.md, made with it on 2026-12-07).
    """
    import haloemu
    t0 = time.time()
    if pair_density not in ("point", "shell"):
        raise ValueError('pair_density must be "point" or "shell"')
    if no_variance not in ("keep", "missing"):
        raise ValueError('no_variance must be "keep" or "missing"')
    if dense_end not in ("hold", "extrapolate"):
        raise ValueError('dense_end must be "hold" or "extrapolate"')
    if not any(abs(float(redshift) - z) < 1e-12 for z in REDSHIFTS):
        raise ValueError(f"the emulators are released at redshift {REDSHIFTS} only, not {redshift}")
    reg = haloemu.get_registry() if registry is None else registry
    keys = list(reg.load("hmf", gravity, redshift).theta_keys)
    if isinstance(cosmology, dict):
        theta = [float(cosmology[k]) for k in keys]
    else:
        theta = [float(x) for x in cosmology]
        if len(theta) != len(keys):
            raise ValueError(f"{gravity} needs the {len(keys)} values {keys}")
    mf = MassFunction(reg, gravity, redshift, theta)
    lev = np.asarray(reg.predict("vel_nbar_pt_m10", gravity, redshift, theta)["lg_nbar"], float)
    edges, req, rec = edges_and_samples(mf, lev, float(logm_min), logm_max, float(dlgm))
    M, inside, G, q, trec = threshold_inputs(reg, gravity, redshift, theta, req, shell_average=pair_density == "shell",
                                             no_variance=no_variance, continuation=continuation)
    hi = LOGM_TAIL if logm_max is None else float(logm_max)
    grid = np.round(np.linspace(logm_min, hi, int(round((hi - logm_min) / CMF_STEP)) + 1), 6)
    record = {**rec, "thresholds": trec, "theta": theta, "theta_keys": keys, "haloemu": getattr(haloemu, "__version__", "?")}
    tables = HaloTables.from_thresholds(
        lg_nbar=G["lgn"], pair_i=G["pi"], pair_j=G["pj"], raw_moments=M, inside_r_min=inside, pair_density=q, r=G["r"],
        r_edges=G["edges"], mass_edges=edges, n_edges=mf.n_greater_than(edges), cumulative_logm=grid,
        cumulative_n=mf.n_greater_than(grid), cosmology=dict(zip(keys, theta)), gravity=gravity, redshift=redshift,
        r_floor=R_FLOOR, r_ceiling=R_CEILING, record=record, dense_end=dense_end, mass_convention="MG-GLAM Mtot",
        r_convention=("grid59 shells: 1 + xi_hh averaged over each shell with weight r^2, shell averages of the velocity moments"
                      if pair_density == "shell" else
                      "grid59 shell centres: point values of 1 + xi_hh, shell averages of the velocity moments"),
        source=f"haloemu emulators hmf, xi_hh_nbar_pt, {VELOCITY_LABEL} ({gravity}, z = {redshift})")
    gap = float(tables.record["dense_end_gap_dex"])
    tables.record["dense_end_beyond_tested"] = bool(dense_end == "extrapolate" and gap > DENSE_END_TESTED)
    if tables.record["dense_end_beyond_tested"]:
        warnings.warn(f"the lowest mass edge lies {gap:.2f} dex in lg n beyond the densest trained sample; the continued "
                      f"dense end was tested to {DENSE_END_TESTED} dex (at 0.3 dex the mean infall of the lightest bins "
                      "comes out 2-5 per cent too weak)", stacklevel=2)
    tables.record["seconds"] = round(time.time() - t0, 1)
    return tables


def velocity_bias(cosmology, *, gravity="fRn1", redshift=0.25, alpha_c=0.14, alpha_s=0.9, registry=None):
    """The velocity scheme with one dispersion per halo, on the released emulator of the halo dispersion.

    Every halo has one internal velocity dispersion sigma_h, lognormal about the emulator's median with the emulator's
    scatter (the scatter within a 0.1-dex bin of mass, as it is); its central moves about the halo with alpha_c sigma_h
    and its satellites with alpha_s sigma_h per component. Returns an ``annyun.HaloDispersionVelocityBias`` for
    ``GalaxyModel(..., velocity_bias=...)``; the same object draws the velocities of mock galaxies in
    ``annyun.populate_hod``.

    cosmology, gravity, redshift   as in ``halo_tables``;
    alpha_c, alpha_s   the velocity bias of centrals and satellites: free parameters, numbers or functions of log10 M
                (defaults 0.14 and 0.9).
    Masses: the emulator from 10^12.4 to 10^15.0 and its continuation to 10^15.45; outside that range the value at the
    nearer end is held. The dispersions are those of the training simulations.
    """
    import haloemu
    from annyun import HaloDispersionVelocityBias
    if not any(abs(float(redshift) - z) < 1e-12 for z in REDSHIFTS):
        raise ValueError(f"the emulators are released at redshift {REDSHIFTS} only, not {redshift}")
    reg = haloemu.get_registry() if registry is None else registry
    keys = list(reg.load(DISPERSION_LABEL, gravity, redshift).theta_keys)
    if isinstance(cosmology, dict):
        theta = [float(cosmology[k]) for k in keys]
    else:
        theta = [float(x) for x in cosmology]
        if len(theta) != len(keys):
            raise ValueError(f"{gravity} needs the {len(keys)} values {keys}")

    def emulated(quantity):
        def function(logm):
            masses = np.clip(np.asarray(logm, float), *DISPERSION_LOGM)
            return reg.predict_mass(DISPERSION_LABEL, gravity, redshift, theta, masses, extrapolate="high", quantity=quantity)
        return function

    return HaloDispersionVelocityBias(sigma_median=emulated("sigma_1d"), scatter=emulated("scatter"), alpha_c=alpha_c,
                                      alpha_s=alpha_s)
