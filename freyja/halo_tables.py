"""Halo statistics in mass bins: what the galaxy model reads, whatever their source (emulators or simulations).

A ``HaloTables`` holds, for B mass bins and R separations:

  mass_edges [B + 1]        log10(M / (Msun/h)), increasing
  n_bin [B]                 abundance of each mass bin, (Mpc/h)^-3
  cumulative_logm, cumulative_n   n(>= M) on a fine mass grid that covers the bins
  r [R], r_edges [R + 1]    separations in Mpc/h
  xi_hh [B, B, R]           halo correlation function of every pair of mass bins
  moments[name] [B, B, R]   pairwise velocity moments of every pair of bins in (km/s)^n: m10 (mean radial velocity; infall
                            is negative), c20, c02 (dispersion along and across the separation, one component across),
                            and optionally all five of c30, c12, c40, c22, c04 (central moments)
  status [B, B, R]          0 the cell has values; 1 the cell holds no pairs (halo exclusion); 2 no value; 3 outside the
                            trusted separations

Three ways to make one:
  ``HaloTables.from_mass_bins``    statistics already in mass bins (for example measured in simulation boxes);
  ``HaloTables.from_thresholds``   statistics of samples above mass (density) thresholds, converted to mass bins here;
  ``freyja.emulators.halo_tables`` the released haloemu emulators (it calls ``from_thresholds``).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

__all__ = ["MOMENTS", "RAW_MOMENTS", "HaloTables", "central_moments"]

MOMENTS = ("m10", "c20", "c02", "c30", "c12", "c40", "c22", "c04")
RAW_MOMENTS = ("m10", "m20", "m02", "m30", "m12", "m40", "m22", "m04")
VALID, EXCLUDED, MISSING, TRIMMED = 0, 1, 2, 3            # annyun.CellStatus
#: c20, c02 written into cells that carry no pairs (never read by the sums)
VARIANCE_FILL = 300.0**2


def central_moments(m: dict) -> dict:
    """The eight moments about zero -> m10 and the central moments (c04 = m04: the mean across the separation is zero)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        m10, c20 = m["m10"], m["m20"] - m["m10"] ** 2
        return {"m10": m10, "c20": c20, "c02": m["m02"],
                "c30": m["m30"] - 3.0 * m10 * c20 - m10**3, "c12": m["m12"] - m10 * m["m02"],
                "c40": m["m40"] - 4.0 * m10 * m["m30"] + 6.0 * m10**2 * m["m20"] - 3.0 * m10**4,
                "c22": m["m22"] - 2.0 * m10 * m["m12"] + m10**2 * m["m02"], "c04": m["m04"]}


# ---------------------------------------------------------------------------------------------- thresholds -> mass bins
def _bracket(nodes, x):
    """For nodes of lg n (strictly decreasing): index of the sparser and of the denser neighbour, weight of the denser.
    A coordinate sparser than the sparsest node reads that node; one denser than the densest node gets a weight above
    one (the straight line through the two densest nodes, continued). Callers that want the densest node there clip the
    coordinate first."""
    asc = np.asarray(nodes, float)[::-1]
    j = np.clip(np.searchsorted(asc, x, side="right") - 1, 0, asc.size - 2)
    t = np.clip((x - asc[j]) / (asc[j + 1] - asc[j]), 0.0, None)
    lo = asc.size - 1 - j
    return lo, lo - 1, t


def bilinear(cube, nodes, x1, x2, touched=False):
    """Bilinear interpolation of cube [n_node, n_node, n_r] (nodes: lg n, strictly decreasing) at paired coordinates; beyond
    the densest node the same formula continues the straight lines (weights outside 0-1). ``touched``: the weights are
    taken by size, so that the result is positive wherever a node with weight holds a nonzero value (for masks)."""
    s1, d1, t1 = _bracket(nodes, np.asarray(x1, float))
    s2, d2, t2 = _bracket(nodes, np.asarray(x2, float))
    vals = np.stack([cube[s1, s2], cube[d1, s2], cube[s1, d2], cube[d1, d2]])
    w = np.stack([(1 - t1) * (1 - t2), t1 * (1 - t2), (1 - t1) * t2, t1 * t2])[:, :, None]
    if touched:
        w = np.abs(w)
    return np.sum(np.where(w != 0, w * vals, 0.0), axis=0)


def interp_pair_density(q_cube, nodes, x1, x2):
    """The pair density q = 1 + xi at paired density coordinates: bilinear in ln q where the four surrounding nodes are all
    positive, bilinear in q otherwise; at a node the node's value; a NaN corner that carries weight gives NaN. The rule of
    ``haloemu.properties.xi_hh_massbin.interp_pair_density``, copied so that the conversion needs no emulator code; a
    coordinate denser than the densest node continues the same lines (in ln q where the nodes are positive)."""
    q_cube = np.asarray(q_cube, float)
    s1, d1, t1 = _bracket(nodes, np.asarray(x1, float))
    s2, d2, t2 = _bracket(nodes, np.asarray(x2, float))
    values = np.stack([q_cube[s1, s2], q_cube[d1, s2], q_cube[s1, d2], q_cube[d1, d2]])
    weights = np.stack([(1 - t1) * (1 - t2), t1 * (1 - t2), (1 - t1) * t2, t1 * t2])[:, :, None]
    linear = np.sum(np.where(weights != 0, weights * values, 0.0), axis=0)
    positive = np.all((values > 0.0) | (weights == 0.0), axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        logq = np.sum(np.where(weights != 0, weights * np.log(np.where(values > 0, values, 1.0)), 0.0), axis=0)
    at_node = np.sum(weights != 0, axis=0) == 1          # one node carries all the weight
    q = np.where(positive & ~at_node, np.exp(logq), linear)
    used_nan = np.any(np.isnan(values) & (weights != 0), axis=0)
    return np.where(used_nan, np.nan, q)


def mixed(cube):
    """The four-corner mixed difference over edges (increasing mass) of a pair-sum cube [n_edge, n_edge, n_r], symmetrised."""
    g = cube[:-1, :-1] - cube[1:, :-1] - cube[:-1, 1:] + cube[1:, 1:]
    return 0.5 * (g + np.swapaxes(g, 0, 1))


def cube_of(pairs_val, pi, pj, n_level):
    """Values per pair of samples [n_pair, n_r] -> symmetric cube [n_level, n_level, n_r]."""
    out = np.full((n_level, n_level, pairs_val.shape[1]), np.nan)
    out[pi, pj] = pairs_val
    out[pj, pi] = pairs_val
    return out


def _massbin_tables(raw, q, lev, pi, pj, n_e, zero, dense_end="hold"):
    """q and the central moments of every pair of mass bins [B, B, n_r]: the four-corner difference of the pair sums
    N = n n (1 + xi), N m10, ..., N m04, bilinear in (lg n_1, lg n_2) to the mass edges. ``zero`` marks the threshold cells
    that count as zero pairs (a sample pair inside its minimum separation). ``dense_end``: a mass edge denser than the
    densest sample reads that sample ("hold") or continues the lines through the two densest samples ("extrapolate")."""
    x_i = np.clip(np.log10(n_e), lev[-1], lev[0] if dense_end == "hold" else None)
    E = n_e.size
    e1, e2 = np.meshgrid(np.arange(E), np.arange(E), indexing="ij")
    x1, x2 = x_i[e1.ravel()], x_i[e2.ravel()]
    F0 = (n_e[:, None] * n_e[None, :])[:, :, None] * interp_pair_density(q, lev, x1, x2).reshape(E, E, -1)
    touched = bilinear(np.nan_to_num(cube_of(np.asarray(zero, float), pi, pj, lev.size), nan=0.0), lev, x1, x2, touched=True) > 0.0
    F0 = np.where(touched.reshape(F0.shape), 0.0, F0)
    G0 = mixed(F0)
    n_bin = n_e[:-1] - n_e[1:]
    S = {}
    with np.errstate(invalid="ignore", divide="ignore"):
        for k in RAW_MOMENTS:
            cube = cube_of(np.where(zero, 0.0, raw[k]), pi, pj, lev.size)
            S[k] = mixed(F0 * bilinear(cube, lev, x1, x2).reshape(E, E, -1)) / G0
        tab = {"q": G0 / (n_bin[:, None, None] * n_bin[None, :, None]), **central_moments(S)}
    return tab, n_bin, x_i


def _classify(empty_rule, empty_other, lev, pi, pj, x_i, tab):
    """Mass-bin cells that hold no pairs because all four corners are inside their minimum separation (rule), those empty
    for another reason (other), those without pairs, and those where the rule acts and pairs are kept (acts)."""
    E = x_i.size
    e1, e2 = np.meshgrid(np.arange(E), np.arange(E), indexing="ij")
    x1, x2 = x_i[e1.ravel()], x_i[e2.ravel()]

    def bins(mask, every=False):
        C = bilinear(np.nan_to_num(cube_of(np.asarray(mask, float), pi, pj, lev.size), nan=0.0), lev, x1, x2,
                     touched=True).reshape(E, E, -1) > 0.0
        b = (C[:-1, :-1] & C[1:, :-1] & C[:-1, 1:] & C[1:, 1:]) if every else (C[:-1, :-1] | C[1:, :-1] | C[:-1, 1:] | C[1:, 1:])
        return b | np.swapaxes(b, 0, 1)

    touched = bins(empty_rule)
    rule = bins(empty_rule, every=True)
    other = bins(empty_other) & ~rule
    nopairs = ~(np.asarray(tab["q"], float) > 0.0)
    empty = np.any([~np.isfinite(tab[k]) for k in ("m10", "c20", "c02")], axis=0)
    left = empty & ~(rule | other | nopairs)
    if left.any():
        raise RuntimeError(f"{int(left.sum())} empty mass-bin cells are not explained by the threshold cells")
    return rule, other, nopairs, touched & ~rule


def _plain(obj):
    """A record made of numpy numbers and arrays -> plain Python, for json."""
    if isinstance(obj, dict):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


# ---------------------------------------------------------------------------------------------- the container
@dataclass(frozen=True)
class HaloTables:
    r: np.ndarray
    r_edges: np.ndarray
    mass_edges: np.ndarray
    n_bin: np.ndarray
    xi_hh: np.ndarray
    status: np.ndarray
    moments: dict
    cumulative_logm: np.ndarray
    cumulative_n: np.ndarray
    cosmology: dict                 # at least Omega_m and h (the profile of the satellites needs them)
    gravity: str
    redshift: float
    mass_convention: str = "not stated"
    r_convention: str = "not stated"
    source: str = "not stated"
    record: dict = field(default_factory=dict)

    def __post_init__(self):
        for name in ("r", "r_edges", "mass_edges", "n_bin", "xi_hh", "cumulative_logm", "cumulative_n"):
            object.__setattr__(self, name, np.asarray(getattr(self, name), float))
        object.__setattr__(self, "status", np.asarray(self.status).astype(np.int64))
        object.__setattr__(self, "moments", {k: np.asarray(v, float) for k, v in self.moments.items()})
        object.__setattr__(self, "redshift", float(self.redshift))
        B, R = self.mass_edges.size - 1, self.r.size
        if B < 1 or np.any(np.diff(self.mass_edges) <= 0.0):
            raise ValueError("the mass edges must be increasing")
        if self.r_edges.shape != (R + 1,) or self.n_bin.shape != (B,):
            raise ValueError("r_edges or n_bin does not match the separations and the mass bins")
        names = tuple(self.moments)
        if set(names) not in (set(MOMENTS[:3]), set(MOMENTS)):
            raise ValueError("the velocity moments must be m10, c20, c02, or all eight of " + ", ".join(MOMENTS))
        for name, array in (("xi_hh", self.xi_hh), ("status", self.status), *self.moments.items()):
            if array.shape != (B, B, R):
                raise ValueError(f"{name} has shape {array.shape}, expected {(B, B, R)}")
        for key in ("Omega_m", "h"):
            if key not in self.cosmology:
                raise ValueError(f"the cosmology must give {key}")

    @property
    def n_bins(self) -> int:
        return int(self.mass_edges.size - 1)

    # ------------------------------------------------------------------ makers
    @classmethod
    def from_mass_bins(cls, *, r, r_edges, mass_edges, n_bin, xi_hh, moments, cumulative_logm, cumulative_n, cosmology,
                       gravity, redshift, status=None, r_min=None, r_max=None, **labels):
        """Statistics already in mass bins, for example measured in simulation boxes.

        ``moments``: m10, c20, c02 (and optionally the five higher central moments) of every pair of bins, pair-weighted
        averages over the pairs of the cell. Without ``status`` it is set here: a cell with xi_hh = -1 holds no pairs; a
        cell with a value that is not finite has no value; separations outside [r_min, r_max] are not trusted. A
        ``status`` given by the caller is taken as it is (r_min and r_max must then be left out), and a cell it labels 0
        must hold finite values."""
        r = np.asarray(r, float)
        xi = np.array(xi_hh, float)
        moments = {k: np.array(v, float) for k, v in moments.items()}
        if status is None:
            finite = np.isfinite(xi) & np.logical_and.reduce([np.isfinite(v) for v in moments.values()])
            status = np.where(finite, VALID, MISSING)
            status[np.isfinite(xi) & (xi <= -1.0 + 1e-9)] = EXCLUDED
            outside = np.zeros(r.size, bool)
            if r_min is not None:
                outside |= r < float(r_min)
            if r_max is not None:
                outside |= r > float(r_max)
            status[:, :, outside] = TRIMMED
        else:
            if r_min is not None or r_max is not None:
                raise ValueError("give either status or r_min / r_max, not both: a given status already says which "
                                 "separations are trusted")
            given = np.asarray(status)
            if given.shape != xi.shape or not np.all(np.isin(given, (VALID, EXCLUDED, MISSING, TRIMMED))):
                raise ValueError(f"status must have shape {xi.shape} and hold only 0 (values), 1 (no pairs), 2 (no value), "
                                 "3 (separation not trusted)")
            finite = np.isfinite(xi) & np.logical_and.reduce([np.isfinite(v) for v in moments.values()])
            bad = (given == VALID) & ~finite
            if bad.any():
                raise ValueError(f"{int(bad.sum())} cells labelled 0 (has values) hold a value that is not finite")
        status = np.asarray(status).astype(np.int64)
        valid = status == VALID
        xi = np.where(status == EXCLUDED, -1.0, np.where(np.isfinite(xi), xi, 0.0))
        for k in moments:
            fill = VARIANCE_FILL if k in ("c20", "c02") else 0.0
            moments[k] = np.where(valid & np.isfinite(moments[k]), moments[k], fill)
        return cls(r=r, r_edges=r_edges, mass_edges=mass_edges, n_bin=n_bin, xi_hh=xi, status=status, moments=moments,
                   cumulative_logm=cumulative_logm, cumulative_n=cumulative_n, cosmology=dict(cosmology), gravity=gravity,
                   redshift=redshift, **labels)

    @classmethod
    def from_thresholds(cls, *, lg_nbar, pair_i, pair_j, raw_moments, inside_r_min, pair_density, r, r_edges, mass_edges,
                        n_edges, cumulative_logm, cumulative_n, cosmology, gravity, redshift, r_floor=0.5, r_ceiling=154.0,
                        record=None, dense_end="extrapolate", **labels):
        """Statistics of samples above thresholds (cumulative samples, densest first), converted to mass bins.

        lg_nbar [n]          lg of the number density of the samples, strictly decreasing;
        pair_i, pair_j       the two samples of each tabulated pair;
        raw_moments          m10, m20, m02, m30, m12, m40, m22, m04 about zero, [n_pair, R];
        inside_r_min         [n_pair, R] True where the pair of samples is inside its minimum pair separation: such a cell
                             counts as zero pairs (the corner rule);
        pair_density         1 + xi_hh of every pair of samples [n, n, R];
        mass_edges, n_edges  the edges of the mass bins and n(>= M) at them.

        The pair sums N = n n (1 + xi) and N m are interpolated bilinearly in (lg n_1, lg n_2) to the mass edges and
        differenced over the four corners of each pair of bins; an edge sparser than the sparsest sample reads that
        sample; an edge denser than the densest sample continues the straight lines in lg n through the two densest
        samples (``dense_end="extrapolate"``, the default since 2026-12-07: ln(1 + xi) and the moments) or reads the
        densest sample (``dense_end="hold"``, the rule until then: it makes the lightest bins too strongly clustered)."""
        if dense_end not in ("hold", "extrapolate"):
            raise ValueError('dense_end must be "hold" or "extrapolate"')
        lev = np.asarray(lg_nbar, float)
        pi, pj = np.asarray(pair_i), np.asarray(pair_j)
        raw = {k: np.asarray(raw_moments[k], float) for k in RAW_MOMENTS}
        inside = np.asarray(inside_r_min, bool)
        q = np.asarray(pair_density, float)
        r = np.asarray(r, float)
        edges = np.asarray(mass_edges, float)
        n_e = np.asarray(n_edges, float)
        if np.any(np.diff(lev) >= 0.0):
            raise ValueError("the samples must be ordered densest first")
        if q.shape != (lev.size, lev.size, r.size) or not np.all(np.isfinite(q)):
            raise ValueError("the pair density must be a complete cube [n_sample, n_sample, n_r]")
        empty = np.any([~np.isfinite(raw[k]) for k in RAW_MOMENTS], axis=0)
        tab, n_bin, x_i = _massbin_tables(raw, q, lev, pi, pj, n_e, empty & inside, dense_end)
        rule, other, nopairs, acts = _classify(empty & inside, empty & ~inside, lev, pi, pj, x_i, tab)
        xi = np.asarray(tab["q"], float) - 1.0
        supported = (r >= r_floor) & (r <= r_ceiling) & np.all(np.isfinite(xi), axis=(0, 1))
        sup = supported[None, None, :]
        status = np.full(xi.shape, VALID, dtype=np.int64)
        status[:, :, ~supported] = TRIMMED
        excl = (rule & sup) | ((xi <= -1.0 + 1e-9) & sup)
        status[excl] = EXCLUDED
        status[other & sup & ~excl] = MISSING
        valid = status == VALID
        if (~np.isfinite(tab["m10"]) & valid).any():
            raise RuntimeError("a mass-bin cell with pairs has no m10")
        moments = {}
        for k in MOMENTS:
            fill = VARIANCE_FILL if k in ("c20", "c02") else 0.0
            moments[k] = np.where(valid & np.isfinite(tab[k]), tab[k], fill)
        iu = np.triu_indices(xi.shape[0])
        with np.errstate(invalid="ignore"):
            counts = {"bins": int(edges.size - 1), "samples": int(lev.size), "cells_valid": int(valid[iu].sum()),
                      "dense_end": dense_end,
                      "dense_end_gap_dex": float(max(np.log10(n_e[0]) - lev[0], 0.0)),
                      "cells_no_pairs_all_corners_inside": int((rule & sup)[iu].sum()),
                      "cells_corner_rule_acts": int((acts & valid)[iu].sum()),
                      "cells_missing": int((other & sup & ~excl)[iu].sum()),
                      "cells_c20_or_c02_not_positive": int(((~(tab["c20"] > 0) | ~(tab["c02"] > 0)) & valid)[iu].sum()),
                      "cells_c40_negative": int(((tab["c40"] < 0) & valid)[iu].sum()),
                      "cells_c22_negative": int(((tab["c22"] < 0) & valid)[iu].sum()),
                      "first_supported_r": float(r[supported][0])}
        return cls(r=r, r_edges=r_edges, mass_edges=edges, n_bin=n_bin,
                   xi_hh=np.where(excl, -1.0, np.where(np.isfinite(xi), xi, 0.0)), status=status, moments=moments,
                   cumulative_logm=cumulative_logm, cumulative_n=cumulative_n, cosmology=dict(cosmology), gravity=gravity,
                   redshift=redshift, record={**(record or {}), **counts}, **labels)

    # ------------------------------------------------------------------ the form annyun reads
    def annyun_inputs(self):
        """``annyun.BinnedHaloInputs`` of these tables."""
        from annyun import MassBinning
        from annyun.binned import BinnedCoverage, BinnedHaloInputs, BinnedHaloPairTables, TabulatedCumulativeMassFunction
        supported = ~np.all(self.status == TRIMMED, axis=(0, 1))
        if not supported.any():
            raise ValueError("no separation of the tables is trusted")
        tables = BinnedHaloPairTables(r=self.r, r_edges=self.r_edges, xi_hh=self.xi_hh, status=self.status, **self.moments,
                                      r_convention=self.r_convention)
        cmf = TabulatedCumulativeMassFunction(logM=self.cumulative_logm, n_greater=self.cumulative_n)
        cov = BinnedCoverage(logM_min=float(self.mass_edges[0]), logM_max=float(self.mass_edges[-1]),
                             r_min=float(self.r[supported][0]), r_max=float(self.r[supported][-1]), gravity=self.gravity,
                             redshift=self.redshift, flags=())
        return BinnedHaloInputs(binning=MassBinning(edges=self.mass_edges, mass_convention=self.mass_convention),
                                n_bin=self.n_bin, tables=tables, coverage=cov, velocity_unit="km/s", cumulative_n=cmf,
                                provenance={"source": self.source}, n_bin_consistency_rtol=1.0e-3)

    # ------------------------------------------------------------------ files
    def save(self, path):
        """One compressed .npz file."""
        meta = {"cosmology": self.cosmology, "gravity": self.gravity, "redshift": self.redshift,
                "mass_convention": self.mass_convention, "r_convention": self.r_convention, "source": self.source,
                "record": self.record}
        np.savez_compressed(Path(path), r=self.r, r_edges=self.r_edges, mass_edges=self.mass_edges, n_bin=self.n_bin,
                            xi_hh=self.xi_hh, status=self.status, cumulative_logm=self.cumulative_logm,
                            cumulative_n=self.cumulative_n, meta=json.dumps(_plain(meta)),
                            **{f"moment_{k}": v for k, v in self.moments.items()})

    @classmethod
    def load(cls, path):
        with np.load(Path(path), allow_pickle=False) as f:
            meta = json.loads(str(f["meta"]))
            moments = {k[len("moment_"):]: f[k] for k in f.files if k.startswith("moment_")}
            return cls(r=f["r"], r_edges=f["r_edges"], mass_edges=f["mass_edges"], n_bin=f["n_bin"], xi_hh=f["xi_hh"],
                       status=f["status"], moments=moments, cumulative_logm=f["cumulative_logm"],
                       cumulative_n=f["cumulative_n"], **meta)
