#!/usr/bin/env python3
"""freyja's real-space galaxy model against the scripts of the redshift-space f(R) recovery tests of 2026-11-29
(halobias, analysis/fr_recovery_rsd_fullmass_20261129_v1), at the truth of one target (F5 or F6).

  1. the halo tables: ``freyja.emulators.halo_tables`` against that folder's ``fm_halo.build`` (must be the same arrays);
  2. the number densities and the two-halo pair types against that folder's galaxy step (annyun, must be the same);
  3. the one-halo terms in closed form against annyun's numerical one-halo term, and against the closed form in Fourier
     space of that folder (``fm_streaming.OneHaloAnalytic``, shell averages, real space), the latter also with its
     k range extended from 400 to 1600 and 6400 h/Mpc;
  4. n_g against the stored theory at the truth (data/truth_<suite>_full.npz);
  5. the first design cosmology of the tests (row 0 of data/design.npz, 16 HODs), where annyun's sign check stops for some
     HODs: the tests went on with the check switched off, freyja leaves the pair type out where its variance is negative.

  JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 nice -n 19 micromamba run -n cosemu python3 validation/compare_with_mcmc_tests.py --suite F5
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import halobias_paths  # noqa: E402

CAMPAIGN = halobias_paths.analysis() / "fr_recovery_rsd_fullmass_20261129_v1"
sys.path.insert(0, str(REPO))
sys.path.insert(1, str(CAMPAIGN))


def largest(a, b, mask=None):
    a, b = np.asarray(a, float), np.asarray(b, float)
    mask = np.isfinite(a) & np.isfinite(b) if mask is None else mask
    with np.errstate(invalid="ignore", divide="ignore"):
        rel = np.abs(a / b - 1.0)[mask & (b != 0.0)]
    return float(rel.max()) if rel.size else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=("F5", "F6"), default="F5")
    a = ap.parse_args()

    import haloemu
    import fm_contract as F
    import fm_eval as E
    import fm_halo as H
    import fm_streaming as S
    import freyja
    from freyja import emulators

    vector = F.truth_vector(a.suite)
    theta, hod = F.theta5(vector), F.hod_dict(vector)
    reg = haloemu.get_registry()
    print(f"target {a.suite}: theta (Omega_m, h, n_s, S_8, logf_R0) = {theta}; HOD = {hod}")

    # ---- 1. the halo tables
    t0 = time.time()
    # the recovery tests read the densest sample below its mass (dense_end="hold", freyja's rule until 2026-12-07)
    tables = emulators.halo_tables(theta, gravity=F.GRAVITY, redshift=F.REDSHIFT, dense_end="hold", registry=reg)
    t1 = time.time()
    old = H.build(reg, theta, "full")
    print(f"\n1. halo tables: freyja {t1 - t0:.0f} s (the campaign script after it took {time.time() - t1:.0f} s, but it reuses the emulator "
          f"predictions haloemu keeps in memory: no comparison of speed);\n   {tables.n_bins} mass bins {tables.mass_edges[0]:.2f}-{tables.mass_edges[-1]:.2f}, {tables.r.size} separations "
          f"{tables.r[0]:.2f}-{tables.r[-1]:.1f} Mpc/h")
    same = {"r": np.array_equal(tables.r, old["r"]), "r_edges": np.array_equal(tables.r_edges, old["r_edges"]),
            "mass grid of n(>M)": np.array_equal(tables.cumulative_logm, old["cmf_logm"]),
            "mass_edges": np.array_equal(tables.mass_edges, old["mass_edges"]), "n_bin": np.array_equal(tables.n_bin, old["n_bin"]),
            "status": np.array_equal(tables.status, old["status"]), "xi_hh": np.array_equal(tables.xi_hh, old["xi_hh"]),
            "cumulative n": np.array_equal(tables.cumulative_n, old["cmf_n"]),
            **{k: np.array_equal(tables.moments[k], old[k]) for k in F.MOMENTS}}
    print("   the same arrays, bit for bit: " + ", ".join(f"{k} {'yes' if v else 'NO'}" for k, v in same.items()))
    counts = {k: tables.record[k] for k in ("cells_valid", "cells_no_pairs_all_corners_inside", "cells_missing", "first_supported_r")}
    print(f"   cells: {counts}")

    # ---- 2. number densities and two-halo pair types
    t0 = time.time()
    model = freyja.GalaxyModel(tables, freyja.ZhengHOD(**hod), sigma_c=F.SIGMA_C_KMS, sigma_s=F.SIGMA_S_KMS)
    res = model.real_space()
    t_new = time.time() - t0
    t0 = time.time()
    freyja.GalaxyModel(tables, freyja.ZhengHOD(**{**hod, "logM1": hod["logM1"] + 0.05}), sigma_c=F.SIGMA_C_KMS,
                       sigma_s=F.SIGMA_S_KMS).real_space()
    t_next = time.time() - t0
    t0 = time.time()
    plain = E.galaxy_model(E.annyun_inputs(old, "full"), theta, hod, "full")
    ref = plain.galaxy_velocity_moments()
    t_old = time.time() - t0
    print(f"\n2. galaxy step: freyja {t_new:.2f} s for the first HOD of the session and {t_next:.2f} s for the next one; "
          f"campaign script (annyun with its numerical one-halo term) {t_old:.1f} s\n"
          "   (both sides use the same annyun routine for the number densities and the two-halo pairs: the lines below "
          "test the settings freyja passes to it)")
    print(f"   n_c, n_s, n_g: freyja {model.n_c:.6e} {model.n_s:.6e} {model.n_g:.6e}; campaign {ref.n_c:.6e} {ref.n_s:.6e} {ref.n_g:.6e}; "
          f"same: {(model.n_c, model.n_s, model.n_g) == (ref.n_c, ref.n_s, ref.n_g)}")
    for name in ("cc", "cs", "sc", "ss"):
        x, y = res.moments.two_halo.channel(name), ref.two_halo.channel(name)
        ok = all(np.array_equal(np.asarray(getattr(x, k)), np.asarray(getattr(y, k)), equal_nan=True) for k in ("D", *F.MOMENTS))
        print(f"   two-halo {name}: pair density and the eight moments the same, bit for bit: {'yes' if ok else 'NO'}")
    print(f"   flags: {res.flags}; n_g of the one-halo mass cells over n_g of the bins - 1: {res.record['n_g_one_halo_cells_over_bins'] - 1:+.2e}")

    # ---- 3. one-halo terms
    r, valid = res.r, res.valid
    print("\n3. one-halo terms: closed form (freyja) against annyun's numerical integral, pair density D(r)")
    print("     r [Mpc/h]   D_cs closed    ratio-1     D_ss closed    ratio-1    xi_gg closed  xi_gg annyun  ratio-1")
    xi_new = res.xi("gg")
    xi_old = np.where(valid, np.asarray(ref.total.D) / ref.n_g**2 - 1.0, np.nan)
    for i in np.flatnonzero(valid & (r < 4.0)):
        row = [r[i]]
        for name in ("cs", "ss"):
            x, y = float(res.moments.one_halo.channel(name).D[i]), float(ref.one_halo.channel(name).D[i])
            row += [x, x / y - 1.0 if y > 0 else np.nan]
        print("     {:8.3f}   {:.5e}  {:+.2e}    {:.5e}  {:+.2e}    {:.5e}  {:.5e}  {:+.2e}".format(*row, xi_new[i], xi_old[i], xi_new[i] / xi_old[i] - 1.0))
    print(f"   largest |xi_gg closed / xi_gg annyun - 1| over all separations with values: {largest(xi_new, xi_old, valid):.2e}")
    for key in ("m10", "c20", "c02", "c40"):
        print(f"   largest |{key} closed / annyun - 1| of all pairs: {largest(res.velocity('gg')[key], getattr(ref.total, key), valid):.2e}")

    # the same sums through Fourier space (the campaign's closed form), as averages over shells
    from annyun import NFWProfile
    from liulu.physics.cosmology import Cosmology
    cosmo = Cosmology(Om0=float(theta[0]), H0=100.0 * float(theta[1]), z=F.REDSHIFT)
    logm, density = S.one_halo_cells("own-mass", model.inputs.cumulative_n, tables.mass_edges)
    fourier = S.OneHaloAnalytic(cosmo, F.REDSHIFT, E.zheng_hod(hod), NFWProfile(*F.PROFILE), logm, density, F.SIGMA_C_KMS, F.SIGMA_S_KMS)
    edges = np.geomspace(0.1, 4.0, 13)
    x, w = np.polynomial.legendre.leggauss(64)

    def shell_average(name):
        """Average over each shell of the closed-form one-halo part of xi_gg (D / n_g^2; cs and sc together)."""
        out = np.empty(edges.size - 1)
        for i in range(edges.size - 1):
            s = 0.5 * (edges[i + 1] + edges[i]) + 0.5 * (edges[i + 1] - edges[i]) * x
            d = model.one_halo.sums(name, s)[0] * (2.0 if name == "cs" else 1.0) / model.one_halo.n_g**2
            out[i] = 3.0 * np.sum(0.5 * (edges[i + 1] - edges[i]) * w * s**2 * d) / (edges[i + 1] ** 3 - edges[i] ** 3)
        return out

    real = {name: shell_average(name) for name in ("cs", "ss")}
    four = {name: fourier.shell_multipoles(key, edges, redshift_space=False)[0] for name, key in (("cs", "cs_sc"), ("ss", "ss"))}
    print("\n   closed form in real space against the campaign's closed form in Fourier space, shell averages of D / n_g^2")
    print("     shell [Mpc/h]      1h cs real    ratio-1     1h ss real    ratio-1")
    for i in range(edges.size - 1):
        print("     {:6.3f}-{:6.3f}     {:.5e}  {:+.2e}    {:.5e}  {:+.2e}".format(
            edges[i], edges[i + 1], real["cs"][i], real["cs"][i] / four["cs"][i] - 1.0, real["ss"][i], real["ss"][i] / four["ss"][i] - 1.0))
    inner = edges[1:] < 1.6
    print(f"   the {int(inner.sum())} shells below 1.6 Mpc/h, largest |real / Fourier - 1|: ss {np.abs(real['ss'] / four['ss'] - 1)[inner].max():.1e}; "
          "cs with the Fourier form's k range ending at")
    standard = S.K_PIECES
    for k_max in (400.0, 1600.0, 6400.0):
        S.K_PIECES = (*standard[:-1], (k_max, standard[-1][1]))
        wide = S.OneHaloAnalytic(cosmo, F.REDSHIFT, E.zheng_hod(hod), NFWProfile(*F.PROFILE), logm, density, F.SIGMA_C_KMS, F.SIGMA_S_KMS)
        ratio = real["cs"] / wide.shell_multipoles("cs_sc", edges, redshift_space=False)[0] - 1.0
        print(f"     {k_max:6.0f} h/Mpc{' (the tests)' if k_max == 400.0 else '':12s}: {np.abs(ratio)[inner].max():.1e}"
              f"   (innermost shell {ratio[0]:+.1e}, the other {int(inner.sum()) - 1}: {np.abs(ratio)[inner][1:].max():.1e})")
    S.K_PIECES = standard

    # ---- 4. the stored theory at the truth
    stored = CAMPAIGN / "data" / f"truth_{a.suite}_full.npz"
    if stored.exists():
        with np.load(stored) as f:
            ng = float(f["n_g"])
        print(f"\n4. n_g: freyja {model.n_g:.8e}, stored theory at the truth {ng:.8e}, ratio - 1 = {model.n_g / ng - 1:+.2e}")
    # ---- 5. a design cosmology where annyun's sign check stops
    import json
    import warnings
    design = np.load(F.DATA / "design.npz")["theta"]
    with np.load(CAMPAIGN / "shards" / "rows_0000-0007.npz", allow_pickle=True) as f:
        stored = [bool(x) for x in json.loads(str(f["record_json"][0]))["flags"]]
    tables0 = emulators.halo_tables(F.theta5(design[0, 0]), gravity=F.GRAVITY, redshift=F.REDSHIFT, dense_end="hold", registry=reg)
    print(f"\n5. design row 0 (theta = {np.round(F.theta5(design[0, 0]), 4).tolist()}), its 16 HODs")
    print("   HOD  tests' flag   freyja: left out (pair type, r [Mpc/h], moment, share of all pairs there)        "
          "xi_gg / xi_gg of the tests - 1 there   largest change elsewhere")
    agree = 0
    for k in range(design.shape[1]):
        hod_k = F.hod_dict(design[0, k])
        m = freyja.GalaxyModel(tables0, freyja.ZhengHOD(**hod_k), sigma_c=F.SIGMA_C_KMS, sigma_s=F.SIGMA_S_KMS)
        out = m.real_space()
        flagged = "pairs-with-negative-variance-left-out" in out.flags
        agree += flagged == stored[k]
        if not flagged:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            loose = m._binned(1.0).galaxy_velocity_moments()                 # what the tests used
        xi_tests = np.asarray(loose.total.D) / loose.n_g**2 - 1.0
        hit = out.left_out["negative_variance"] > 0.0
        left = "; ".join(f"{x['pair_type']} {x['r']:.3f} {x['moment']} {x['share_of_all_pairs']:.2e}" for x in out.record["negative_variance_left_out"])
        there = ", ".join(f"{v:+.2e}" for v in (out.xi("gg") / xi_tests - 1.0)[hit])
        print(f"   {k:3d}  {'yes' if stored[k] else 'no ':3s}          {left:70s}  {there:24s}  {largest(out.xi('gg'), xi_tests, out.valid & ~hit):.1e}")
    print(f"   the same HODs are concerned as in the tests' record: {agree} of {design.shape[1]}")

    print(f"\n   central fraction {model.n_c / model.n_g:.4f}; xi_gg at {r[valid][0]:.2f} Mpc/h = {xi_new[valid][0]:.4e}; "
          f"parts there: " + ", ".join(f"{k} {v[valid][0]:.3e}" for k, v in res.xi_parts().items()))


if __name__ == "__main__":
    main()
