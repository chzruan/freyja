#!/usr/bin/env python3
"""Two options of the halo tables, tested against the simulations: what each does to pairs of haloes and to the galaxy model.

  dense_end="extrapolate"   mass edges below the mass of the densest trained sample continue ln(1 + xi_hh) and the velocity
                            moments along straight lines in lg n through the two densest samples ("hold": they read the
                            densest sample, the rule until 2026-12-07);
  no_variance="missing"     pairs of samples whose second moments give no positive variance at a separation (haloemu's own
                            c20, c02 have no value there) give no velocity moments, so every mass bin built on such a cell
                            has no value and the galaxy model leaves its pairs out ("keep": the moments as they come).

Variants: base (hold, keep: the tables as they were before 2026-12-07; checked on that day to be the earlier tables bit
for bit in the three suites), dense (extrapolate, keep: the default since), novar (hold, missing), both.
Outcome: the dense end continued is the default; "missing" is not used (it leaves out too many pairs).

Against pairs of haloes (halobias analysis/halo_tables_massive_hosts_20261207_v1, boxes 6-100):
  the control class 10^13.5-14.0 with the lightest partners (10^12.5-13.0) and with all partners: 1 + xi with the numbers
  of haloes taken out, m10 and c20; the classes above 10^14.7: c20, and the share of their shells that keep a value.
Against the HOD catalogues with one dispersion per halo (the base velocity scheme): pair counts, m10, c20, c02 of
central-central, central-satellite and satellite-satellite pairs, and the largest share of pairs the model leaves out.

One suite and variant per run (the tables and the model's curves are kept in validation/data), then the report:

  JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 nice -n 19 micromamba run -n cosemu python3 validation/compare_table_options.py \\
      --suite LCDM --variant dense
  ... python3 validation/compare_table_options.py --report          (writes validation/table_options.md)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compare_halo_pairs_massive_hosts as H  # noqa: E402
import plot_velocity_moments as P  # noqa: E402

VARIANTS = {"base": {"dense_end": "hold", "no_variance": "keep"}, "dense": {"dense_end": "extrapolate", "no_variance": "keep"},
            "novar": {"dense_end": "hold", "no_variance": "missing"}, "both": {"dense_end": "extrapolate", "no_variance": "missing"}}
NAME = {"base": "as before", "dense": "dense end continued", "novar": "no variance: no value", "both": "both"}
GEOMETRY = "convolved_fourth_order"
BANDS = (("0.5-1", 0.5, 1.0), ("1-3", 1.0, 3.0), ("3-5", 3.0, 5.0), ("5-10", 5.0, 10.0), ("10-20", 10.0, 20.0),
         ("20-60", 20.0, 61.0))
TYPES = ("cc", "cs", "ss")
BOX = 1024.0


def files(suite, variant):
    return (HERE / "data" / f"halo_tables_{suite}_shell_{variant}.npz", HERE / "data" / f"table_options_{suite}_{variant}.npz")


def compute(suite, variant):
    import haloemu
    import freyja
    from freyja import emulators
    gravity, imodel = P.SUITES[suite]
    theta = json.loads((H.MEASURED / "class_edges.json").read_text())[suite]["theta"]
    reg = haloemu.get_registry()
    tables = emulators.halo_tables(theta, gravity=gravity, redshift=0.25, logm_min=12.5, pair_density="shell", registry=reg,
                                   **VARIANTS[variant])
    path_t, path_m = files(suite, variant)
    path_t.parent.mkdir(exist_ok=True)
    tables.save(path_t)
    bias = emulators.velocity_bias(theta, gravity=gravity, redshift=0.25, alpha_c=P.ALPHA_C, alpha_s=P.ALPHA_S, registry=reg)
    model = freyja.GalaxyModel(tables, freyja.ZhengHOD(**P.HOD), profile_geometry=GEOMETRY, velocity_bias=bias)
    res = model.real_space()
    save = {"r": res.r, "valid": res.valid, "flags": np.array(json.dumps(list(res.flags))),
            "record": np.array(json.dumps({k: v for k, v in tables.record.items() if k != "thresholds"} | {
                "thresholds": tables.record["thresholds"], "model": {k: v for k, v in res.record.items() if np.ndim(v) == 0}},
                default=float)),
            "no_value_bound": res.left_out["no_value_bound"], "negative_variance": res.left_out["negative_variance"],
            "status_missing": np.array([(tables.status == 2).sum()])}
    for t in TYPES:
        v = res.velocity(t, "all")
        save[f"{t}__pair_density"] = res.pair_density(t, "all")
        for k in ("m10", "c20", "c02"):
            save[f"{t}__{k}"] = v[k]
    np.savez(path_m, **save)
    print(f"{suite} {variant}: flags {list(res.flags)}; cells without a value {int((tables.status == 2).sum())}; "
          f"largest share of pairs left out {float(np.max(res.left_out['no_value_bound'])):.4f}; written {path_m.name}")


def halo_rows(suite, lines):
    """The halo-pair cells that the options can change, per variant."""
    from freyja.halo_tables import HaloTables
    gravity, imodel = P.SUITES[suite]
    with np.load(H.MEASURED / f"halo_pairs_{gravity}_imodel{imodel}.npz", allow_pickle=False) as f:
        z = {k: f[k] for k in f.files}
    n_r = z["r_edges"].size - 1
    shell = 4.0 / 3.0 * np.pi * (z["r_edges"][1:] ** 3 - z["r_edges"][:-1] ** 3)
    volume = float(z["box_size"]) ** 3
    counted = z["pair_count"].astype(float)
    nbox, nb, na = counted.shape[:3]
    big_e, par_e = z["massive_edges"], z["partner_edges"]
    inside = np.array([[par_e[i] <= big_e[b] and big_e[b + 1] <= par_e[i + 1] for i in range(na)] for b in range(nb)])
    products = z["n_massive"][:, :, None].astype(float) * z["n_partner"][:, None, :] - np.where(inside[None], z["n_massive"][:, :, None], 0.0)
    sums = {k: z[f"raw_sum_{k}"].astype(float) for k in ("m10", "m20", "m02")}
    bands = [b for b in BANDS if b[1] >= 1.0]
    lines += ["### Pairs of haloes", "",
              "Model / simulation - 1 in per cent (in brackets: the difference over the leave-one-box-out error); "
              "\"kept\": the share of the band's shells in which every cell of the class has a value.", "",
              "| quantity | variant | " + " | ".join(b[0] for b in bands) + " |", "|---|---|" + "---|" * len(bands)]
    cases = [("1 + xi, 13.5-14.0 with 12.5-13.0", [0], [0], "q"), ("1 + xi, 13.5-14.0 with all partners", [0], list(range(na)), "q"),
             ("m10, 13.5-14.0 with 12.5-13.0", [0], [0], "m10"), ("c20, 13.5-14.0 with 12.5-13.0", [0], [0], "c20"),
             ("c20, 13.5-14.0 with all partners", [0], list(range(na)), "c20"),
             ("c20, 14.7-14.85 with all partners", [4], list(range(na)), "c20"),
             ("c20, 14.85-last with all partners", [5], list(range(na)), "c20"),
             ("c20, above last with all partners", [6], list(range(na)), "c20"),
             ("pair counts, above last with all partners", [6], list(range(na)), "n")]
    for label, bs, parts, what in cases:
        for variant in VARIANTS:
            path_t, _ = files(suite, variant)
            if not path_t.exists():
                continue
            tables = HaloTables.load(path_t)
            r = tables.r[:n_r]
            big_bins, par_bins = H.bins_of(big_e, tables.mass_edges), H.bins_of(par_e, tables.mass_edges)
            dens = np.zeros((len(bs), len(parts), n_r))
            usable = np.zeros((len(bs), len(parts), n_r), bool)
            msum = {k: np.zeros((len(bs), len(parts), n_r)) for k in sums}
            for x, b in enumerate(bs):
                for y, i in enumerate(parts):
                    dens[x, y], usable[x, y], s = H.model_class(tables, big_bins[b], par_bins[i], n_r)
                    for k in msum:
                        msum[k][x, y] = s[k]
            n_big = sum(tables.n_bin[big_bins[b]].sum() for b in bs) * volume
            n_par = sum(tables.n_bin[par_bins[i]].sum() for i in parts) * volume
            ok = np.all(usable, axis=(0, 1))
            cells = []
            for _, lo, hi in bands:
                band = (r >= lo) & (r < hi)
                use = band & ok
                kept = "" if use.sum() == band.sum() else f" [kept {use.sum()}/{band.sum()}]"
                if not use.any():
                    cells.append("-" + kept)
                    continue
                per_box = counted[:, bs][:, :, parts][:, :, :, use].sum((1, 2, 3))
                sim = per_box.sum()
                model = nbox * (dens[:, :, use] * volume * shell[use]).sum()
                if what == "n":
                    cells.append(H.cell(model, sim, (sim - per_box) * nbox / (nbox - 1.0)) + kept)
                elif what == "q":
                    prod = products[:, bs][:, :, parts].sum((1, 2))
                    cells.append(H.cell(model / (nbox * n_big * n_par), sim / prod.sum(), (sim - per_box) / (prod.sum() - prod)) + kept)
                else:
                    w = counted[:, bs][:, :, parts].sum((0, 1, 2))[use]                  # the simulations' pairs per shell
                    with np.errstate(invalid="ignore", divide="ignore"):
                        per_shell = {k: msum[k].sum((0, 1))[use] / dens.sum((0, 1))[use] for k in msum}
                    mod = H.central2(w.sum(), {k: np.sum(w * per_shell[k]) for k in per_shell})[what]
                    tot = {k: v[:, bs][:, :, parts][:, :, :, use].sum((1, 2, 3)) for k, v in sums.items()}
                    here = H.central2(sim, {k: v.sum() for k, v in tot.items()})[what]
                    left = H.central2(sim - per_box, {k: v.sum() - v for k, v in tot.items()})[what]
                    cells.append(H.cell(float(mod), float(here), left) + kept)
            lines.append(f"| {label} | {NAME[variant]} | " + " | ".join(cells) + " |")
    lines.append("")


def galaxy_rows(suite, lines):
    gravity, imodel = P.SUITES[suite]
    cat = P.catalogue(gravity, imodel, "sigmah")
    z = np.load(P.SCHEMES["sigmah"][0] / f"boxes_{gravity}_imodel{imodel}.npz", allow_pickle=True)
    edges = cat["r_edges"]
    shell = 4.0 / 3.0 * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    lines += ["### Galaxy model against the HOD catalogues (one dispersion per halo)", "",
              "Pair counts: model / catalogue - 1 in per cent over the band. Moments: median over the band's shells of "
              "model / catalogue - 1 in per cent, in brackets the rms of (model - catalogue) / error. Last rows: the "
              "largest share of pairs the model leaves out in the band (per cent of all galaxy pairs).", "",
              "| pairs | quantity | variant | " + " | ".join(b[0] for b in BANDS) + " |", "|---|---|---|" + "---|" * len(BANDS)]
    loaded = {v: np.load(files(suite, v)[1]) for v in VARIANTS if files(suite, v)[1].exists()}
    for t in TYPES:
        for what in ("pairs", "m10", "c20", "c02"):
            for variant, d in loaded.items():
                r, valid = d["r"], d["valid"].astype(bool)
                cells = []
                for _, lo, hi in BANDS:
                    use = valid & (r >= lo) & (r < hi)
                    if what == "pairs":
                        counted = z[f"{t}__pair_count"].astype(float)
                        expected = counted.shape[0] * BOX**3 * d[f"{t}__pair_density"] * shell / 2.0
                        cells.append(f"{100.0 * (expected[use].sum() / counted.sum(0)[use].sum() - 1.0):+.2f}" if use.any() else "-")
                        continue
                    y, e, m = cat[f"{t}__{what}"], cat[f"{t}__err_{what}"], d[f"{t}__{what}"]
                    use &= np.isfinite(y) & np.isfinite(m) & (e > 0) & (cat[f"{t}__pairs"] > 0)
                    if not use.any():
                        cells.append("-")
                        continue
                    ratio, pull = m[use] / y[use] - 1.0, (m[use] - y[use]) / e[use]
                    cells.append(f"{100.0 * np.median(ratio):+.2f} ({np.sqrt(np.mean(pull**2)):.1f})")
                lines.append(f"| {P.TYPE_NAME[t]} | {what} | {NAME[variant]} | " + " | ".join(cells) + " |")
    for variant, d in loaded.items():
        r = d["r"]
        cells = [f"{100.0 * np.max(d['no_value_bound'][(r >= lo) & (r < hi)]):.2f}" for _, lo, hi in BANDS]
        lines.append(f"| all | share left out | {NAME[variant]} | " + " | ".join(cells) + " |")
    lines.append("")
    for variant, d in loaded.items():
        rec = json.loads(str(d["record"]))
        lines.append(f"- {NAME[variant]}: cells of the tables without a value {int(d['status_missing'][0])}; sample-pair cells "
                     f"without a positive variance {rec['thresholds'].get('sample_pair_cells_without_variance')}; gap in lg n "
                     f"below the densest sample {rec.get('dense_end_gap_dex', float('nan')):.3f} dex; model flags {json.loads(str(d['flags']))}.")
    lines.append("")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=tuple(P.SUITES))
    ap.add_argument("--variant", choices=tuple(VARIANTS))
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if not a.report:
        if not (a.suite and a.variant):
            raise SystemExit("give --suite and --variant, or --report")
        compute(a.suite, a.variant)
        return
    lines = ["# Two options of the halo tables against the simulations", "",
             "Variants: \"as before\" (edges below the densest trained sample read that sample; all velocity moments used as "
             "they come: the tables until 2026-12-07); \"dense end continued\" (those edges continue the lines in lg n "
             "through the two densest samples: the default since); \"no variance: no value\" (pairs of samples without a "
             "positive variance give no velocity moments: not used); \"both\".", ""]
    for suite in P.SUITES:
        if not any(files(suite, v)[1].exists() for v in VARIANTS):
            continue
        lines += [f"## {suite}", ""]
        halo_rows(suite, lines)
        galaxy_rows(suite, lines)
    out = HERE / "table_options.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("written", out)


if __name__ == "__main__":
    main()
