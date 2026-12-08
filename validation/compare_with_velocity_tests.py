#!/usr/bin/env python3
"""freyja's galaxy pairwise-velocity moments (first to fourth order) against the galaxy velocity tests of halobias and
against the HOD catalogues those tests used.

  record      halobias analysis/hod_velocity_corner_rule_20261129_v1/fourth/data/halomodel_<suite>[_lgMmax14p0].npz: the
              tests' model by pair type, with the two-halo satellites at their host centres and with their offsets;
  catalogues  halobias analysis/hod_velocity_m10_grid59_20261123_v1/data/boxes_<gravity>_imodel<i>[_lgMmax14p0].npz: pair
              counts and sums of v_r^i v_t^j per box (boxes 6-100) and pair type.

Two host selections, as in the tests: all hosts (mass bins from 10^12.6 continued to the sample at lg n = -7.38 and one open
bin; the tests' line "extrap7") and hosts below 10^14 (the line "emulator" of the files ..._lgMmax14p0). The model here:
freyja.emulators.halo_tables(..., logm_min=12.6, pair_density="shell") and freyja.GalaxyModel with the tests' HOD; satellite
offsets through annyun's profile_geometry="convolved_fourth_order" (the tests used their own transform-based corrections).

  JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 nice -n 19 micromamba run -n cosemu python3 validation/compare_with_velocity_tests.py --suite F5
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

import halobias_paths  # noqa: E402  (beside this script)

HALOBIAS = halobias_paths.analysis()
RECORD = HALOBIAS / "hod_velocity_corner_rule_20261129_v1" / "fourth" / "data"
CATALOGUES = HALOBIAS / "hod_velocity_m10_grid59_20261123_v1" / "data"
SUITES = {"LCDM": ("LCDM", 0), "F5": ("fRn1", 0), "F6": ("fRn1", -1)}
HOD = dict(logMcut=13.2, logM1=13.9, alpha=1.0, sigma=0.2, kappa=1.0)
TYPES = ("gg", "cc", "cs", "ss")
BANDS = (("0.5-1", 0.5, 1.0), ("1-3", 1.0, 3.0), ("3-5", 3.0, 5.0), ("5-20", 5.0, 20.0), ("20-60", 20.0, 60.0),
         ("60-120", 60.0, 120.0))
ZERO = ("m10", "m20", "m02", "m30", "m12", "m40", "m22", "m04")
SHOWN = ("m10", "c20", "c02", "m30", "m12", "m40", "m22", "m04", "c40", "c22")


def central(m):
    with np.errstate(invalid="ignore", divide="ignore"):
        m10, c20 = m["m10"], m["m20"] - m["m10"] ** 2
        return {**m, "c20": c20, "c02": m["m02"], "c30": m["m30"] - 3.0 * m10 * c20 - m10**3, "c12": m["m12"] - m10 * m["m02"],
                "c40": m["m40"] - 4.0 * m10 * m["m30"] + 6.0 * m10**2 * m["m20"] - 3.0 * m10**4,
                "c22": m["m22"] - 2.0 * m10 * m["m12"] + m10**2 * m["m02"], "c04": m["m04"]}


def catalogue(gravity, imodel, tag):
    """The catalogue's moments by pair type, pooled over boxes 6-100."""
    z = np.load(CATALOGUES / f"boxes_{gravity}_imodel{imodel}{tag}.npz", allow_pickle=True)
    assert list(z["ibox"]) == list(range(6, 101))
    out = {}
    for t in TYPES:
        n = z[f"{t}__pair_count"].astype(float).sum(0)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[t] = central({k: z[f"{t}__raw_sum_{k}"].astype(float).sum(0) / n for k in ZERO})
        out[t]["pairs"] = n
    return out, np.asarray(z["r_edges"][0], float), float(np.asarray(z["box_size"]).ravel()[0])


def band_median(ratio, r, lo, hi):
    use = (r >= lo) & (r < hi) & np.isfinite(ratio)
    return float(np.median(np.abs(ratio[use]))) if use.any() else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=tuple(SUITES), default="F5")
    a = ap.parse_args()

    import haloemu
    import freyja
    from freyja import emulators

    gravity, imodel = SUITES[a.suite]
    reg = haloemu.get_registry()
    for tag, logm_max, line, name in (("", None, "extrap7", "all hosts"), ("_lgMmax14p0", 14.0, "emulator", "hosts below 10^14")):
        z = np.load(RECORD / f"halomodel_{a.suite}{tag}.npz", allow_pickle=True)
        theta = json.loads(str(z["record_json"]))["theta"]
        t0 = time.time()
        tables = emulators.halo_tables(theta, gravity=gravity, redshift=0.25, logm_min=12.6, logm_max=logm_max,
                                       pair_density="shell", registry=reg)
        r = tables.r
        cat, cat_edges, box = catalogue(gravity, imodel, tag)
        assert np.allclose(cat_edges, tables.r_edges) and np.allclose(z["r"], r)
        edges_same = tables.mass_edges.shape == z[f"{line}__mass_edges"].shape and np.allclose(tables.mass_edges, z[f"{line}__mass_edges"], atol=2e-6)
        print(f"\n===== {a.suite}, {name} (the tests' line '{line}'); halo tables {time.time() - t0:.0f} s; {tables.n_bins} mass bins, "
              f"the same mass edges as the tests: {'yes' if edges_same else 'NO'}")
        for geometry, suffix, label in (("host_center", "", "two-halo satellites at their host centres"),
                                        ("convolved_fourth_order", "_off", "with the satellites' offsets")):
            t0 = time.time()
            model = freyja.GalaxyModel(tables, freyja.ZhengHOD(**HOD), profile_geometry=geometry)
            res = model.real_space()
            seconds = time.time() - t0
            mine = {t: {**res.velocity(t), **res.velocity(t, about_zero=True)} for t in TYPES}
            print(f"\n--- {label}: freyja {seconds:.1f} s; flags {res.flags}; n_g = {model.n_g:.6e}")
            # the number of pairs (the correlation function by pair type): the catalogues count every pair once, the
            # model's pair density counts both orders
            volume = 4.0 * np.pi / 3.0 * np.diff(tables.r_edges**3)
            line_pairs = []
            for t in TYPES:
                expected = 0.5 * res.pair_density(t) * volume * box**3 * 95.0
                with np.errstate(invalid="ignore", divide="ignore"):
                    ratio = expected / cat[t]["pairs"] - 1.0
                line_pairs.append(f"{t} " + " / ".join(f"{100 * band_median(ratio, r, lo, hi):.2f}" for _, lo, hi in BANDS))
            print("    pair counts, median |model / catalogue - 1| in per cent, bands " + ", ".join(b[0] for b in BANDS) + " Mpc/h:")
            for text in line_pairs:
                print("       " + text)
            print("    moments of all galaxy pairs (gg): median |model / catalogue - 1| in per cent, written  tests | freyja ;"
                  "  then the largest |freyja / tests - 1| over the shells where the tests have a value")
            print("    moment   " + "   ".join(f"{b[0]:>13s}" for b in BANDS) + "     freyja against the tests: gg       cc       cs       ss")
            overall = {t: 0.0 for t in TYPES}
            for k in SHOWN:
                stored = np.asarray(z[f"{line}__gg__{k}{suffix}"], float)
                cells = []
                for _, lo, hi in BANDS:
                    with np.errstate(invalid="ignore", divide="ignore"):
                        s_ = 100 * band_median(stored / cat["gg"][k] - 1.0, r, lo, hi)
                        m_ = 100 * band_median(np.where(np.isfinite(stored), mine["gg"][k], np.nan) / cat["gg"][k] - 1.0, r, lo, hi)
                    cells.append(f"{s_:6.2f}|{m_:6.2f}")
                diffs = []
                for t in TYPES:
                    st = np.asarray(z[f"{line}__{t}__{k}{suffix}"], float)
                    ok = np.isfinite(st) & np.isfinite(mine[t][k]) & (st != 0.0)
                    diffs.append(float(np.max(np.abs(mine[t][k][ok] / st[ok] - 1.0))) if ok.any() else np.nan)
                    overall[t] = max(overall[t], diffs[-1])
                print(f"    {k:6s}   " + "   ".join(cells) + "                         " + "  ".join(f"{d:.1e}" for d in diffs))
            print(f"    SUMMARY {a.suite} | {name} | {label} | largest |freyja / tests - 1| over the ten moments: "
                  + ", ".join(f"{t} {v:.1e}" for t, v in overall.items()))
            if geometry == "host_center":
                # where the largest differences from the tests sit (all galaxy pairs)
                for k in ("m10", "c20", "m40"):
                    st = np.asarray(z[f"{line}__gg__{k}"], float)
                    ok = np.isfinite(st) & np.isfinite(mine["gg"][k])
                    d = np.where(ok, np.abs(mine["gg"][k] / st - 1.0), 0.0)
                    worst = np.argsort(d)[-3:][::-1]
                    print(f"    largest differences of gg {k} from the tests: " + ", ".join(f"{d[i]:.1e} at {r[i]:.2f} Mpc/h" for i in worst))


if __name__ == "__main__":
    main()
