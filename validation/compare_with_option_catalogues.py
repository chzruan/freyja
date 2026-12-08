#!/usr/bin/env python3
"""freyja against the catalogues with the options of the velocity scheme, and the split of the central-satellite pairs by
the mass of the satellite's host.

Catalogues: halobias analysis/hod_velocity_sigmah_catalogues_20261206_v1 (boxes 6-100).
  options (LCDM; central-satellite and satellite-satellite pairs):
    A      a satellite's dispersion follows the Jeans shape of its halo        GalaxyModel(..., radial_shape="jeans")
    B      alpha_s = 0.9 + 0.1 (log10 M - 13.5)                                velocity_bias(alpha_s=function)
    C      satellites of half the halo's concentration (eta = 0.5)             profile=NFWProfile(concentration_bias=0.5)
    A+C    both
  split (LCDM, F5, F6; base scheme): central-satellite pairs with the satellites in six classes of their host's mass; the
    model with the same classes (an HOD whose satellites live in that class only).

For the options two comparisons are written, per pair type and band of separation:
  direct     model / catalogue - 1 of each moment (and of the pair counts);
  to base    (option / base) of the model over (option / base) of the catalogues, minus one. The base catalogues hold the
             same haloes (and, for A and B, the same galaxies at the same places), so what the model gets wrong in the halo
             tables cancels, and so does most of the catalogues' noise: this isolates what the option does.
Errors: leaving out one box at a time (the same box of both catalogue sets for the ratio).

Writes validation/option_comparison.md and validation/satellite_host_split.md.

  JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 nice -n 19 micromamba run -n cosemu python3 validation/compare_with_option_catalogues.py
      [--only options|split] [--boxes 6]      (--boxes: a first look on box files that are not packed yet; no errors then)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import plot_velocity_moments as P  # noqa: E402

CATALOGUES = P.SCHEMES["sigmah"][0]
BANDS = (("0.5-1", 0.5, 1.0), ("1-3", 1.0, 3.0), ("3-5", 3.0, 5.0), ("5-10", 5.0, 10.0), ("10-20", 10.0, 20.0))
OPTIONS = {"A": ("_jeans", "Jeans shape against radius"), "B": ("_slope0p1", "alpha_s rising 0.1 per dex"),
           "C": ("_eta0p5", "satellite concentration 0.5 of the halo's"), "A+C": ("_jeans_eta0p5", "both A and C")}
SPLIT_TAG = "_cs_by_sathost"
TYPE_NAME = {"cs": "central-satellite", "ss": "satellite-satellite"}
MOMENTS = ("c20", "c02", "m40", "m22", "m04")
GEOMETRY = "convolved_fourth_order"
BOX = 1024.0
SLOPE, PIVOT, ETA = 0.1, 13.5, 0.5


def load_boxes(gravity, imodel, tag, boxes=None):
    """{key: array [n_box, ...]} from the packed file, or from the box files of ``boxes`` while nothing is packed."""
    pack = CATALOGUES / f"boxes_{gravity}_imodel{imodel}{tag}.npz"
    if pack.exists():
        with np.load(pack, allow_pickle=False) as z:
            keep = np.ones(z["ibox"].size, bool) if boxes is None else np.isin(z["ibox"], boxes)
            return {k: z[k][keep] for k in z.files}
    if boxes is None:
        raise SystemExit(f"{pack.name} is not there (pack the box files, or give --boxes)")
    rows = []
    for b in boxes:
        with np.load(CATALOGUES / f"hod_velocity_sigmah_{gravity}_imodel{imodel}_box{b:03d}{tag}.npz", allow_pickle=False) as z:
            rows.append({k: z[k].copy() for k in z.files})
    out = {k: np.stack([r[k] for r in rows]) for k in rows[0] if rows[0][k].dtype.kind != "U"}
    out["ibox"] = np.array(list(boxes))
    return out


def pooled(z, prefix):
    """Moments about zero and central ones of a pair type pooled over the boxes, and the same leaving out each box in turn
    ([n_box, n_r]); the pair counts [n_box, n_r]."""
    n = z[f"{prefix}__pair_count"].astype(float)
    sums = {k: z[f"{prefix}__raw_sum_{k}"].astype(float) for k in P.ZERO}
    with np.errstate(invalid="ignore", divide="ignore"):
        whole = P.central({k: v.sum(0) / n.sum(0) for k, v in sums.items()})
        left = P.central({k: (v.sum(0) - v) / (n.sum(0) - n) for k, v in sums.items()}) if n.shape[0] > 1 else None
    return whole, left, n


def jackknife(left):
    nb = left.shape[0]
    return np.sqrt((nb - 1.0) / nb * np.sum((left - left.mean(0)) ** 2, axis=0))


def cell(model, data, err, use):
    """Median of model / data - 1 in per cent with its sign, and the rms of (model - data) / error where there is one."""
    use = use & np.isfinite(model) & np.isfinite(data) & (data != 0.0)
    if not use.any():
        return "-"
    text = f"{100.0 * np.median(model[use] / data[use] - 1.0):+.2f}"
    if err is not None and np.all(err[use] > 0):
        text += f" ({np.sqrt(np.mean(((model[use] - data[use]) / err[use]) ** 2)):.1f})"
    return text


CONTINUATION = None      # haloemu's rule beyond the trained edge (--continuation; None: haloemu's default)
ONLY_SUITES = None       # --suites (the split only)


def rule_tag():
    """The suffix of the files written: none for the rule haloemu served until 2026-12-08 ("rule": the files without a
    suffix were made with it on 2026-12-07), "_measured" for the measured continuation (haloemu's default since)."""
    from haloemu.properties.pt_backbone import continuation_measured as CM
    name = CM.check(CONTINUATION)
    return "" if name == "rule" else "_" + name


def tables_and_bias(suite, reg):
    import freyja  # noqa: F401
    from freyja import emulators
    gravity, _ = P.SUITES[suite]
    theta = json.loads(str(np.load(P.RECORD / f"halomodel_{suite}.npz", allow_pickle=True)["record_json"]))["theta"]
    tables = emulators.halo_tables(theta, gravity=gravity, redshift=0.25, logm_min=12.5, pair_density="shell",
                                   continuation=CONTINUATION, registry=reg)
    return tables, lambda **kw: emulators.velocity_bias(theta, gravity=gravity, redshift=0.25, registry=reg, **kw)


def model_moments(res, t):
    v = {**res.velocity(t), **res.velocity(t, about_zero=True)}
    return {k: np.where(res.valid, v[k], np.nan) for k in v}


def option_results(reg):
    """The model (LCDM) with the base scheme and with each option: ({name: result of real_space()}, the halo tables)."""
    import freyja
    tables, bias = tables_and_bias("LCDM", reg)
    hod = freyja.ZhengHOD(**P.HOD)
    wide = freyja.NFWProfile("duffy08", "200m", concentration_bias=ETA)
    rising = lambda m: P.ALPHA_S + SLOPE * (np.asarray(m, float) - PIVOT)                    # noqa: E731
    kwargs = {"base": dict(velocity_bias=bias()), "A": dict(velocity_bias=bias(), radial_shape="jeans"),
              "B": dict(velocity_bias=bias(alpha_s=rising)), "C": dict(velocity_bias=bias(), profile=wide),
              "A+C": dict(velocity_bias=bias(), radial_shape="jeans", profile=wide)}
    return {k: freyja.GalaxyModel(tables, hod, profile_geometry=GEOMETRY, **kw).real_space() for k, kw in kwargs.items()}, tables


def options(boxes, reg):
    results, tables = option_results(reg)
    r, edges = tables.r, tables.r_edges
    shell = 4.0 / 3.0 * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    base = load_boxes("LCDM", 0, "", boxes)
    lines = ["# freyja against the catalogues with the options of the velocity scheme (LCDM)", "",
             "Cells: median over the shells of the band, in per cent with its sign; in brackets the rms of the difference "
             "over the catalogues' error (leaving out one box). \"direct\": model / catalogue - 1. \"to base\": "
             "(option / base) of the model over (option / base) of the catalogues, minus one; what the halo tables get "
             "wrong cancels in it.", ""]
    for name, (tag, text) in OPTIONS.items():
        z = load_boxes("LCDM", 0, tag, boxes)
        if not np.array_equal(z["ibox"], base["ibox"]):
            raise SystemExit(f"option {name}: its boxes are not those of the base catalogues")
        lines += [f"## {name}: {text}", "", f"Boxes: {z['ibox'].size}.", "",
                  "| pairs | quantity | comparison | " + " | ".join(b[0] for b in BANDS) + " |", "|---|---|---|" + "---|" * len(BANDS)]
        for t in ("cs", "ss"):
            whole, left, n = pooled(z, t)
            whole0, left0, n0 = pooled(base, t)
            model, model0 = model_moments(results[name], t), model_moments(results["base"], t)
            ok = results[name].valid & results["base"].valid
            # pair counts (they change with option C only)
            expected = n.shape[0] * BOX**3 * results[name].pair_density(t) * shell / 2.0
            count_err = np.sqrt(n.shape[0]) * n.std(0, ddof=1) if n.shape[0] > 1 else None
            cells = [cell(expected, n.sum(0), count_err, ok & (r >= lo) & (r < hi)) for _, lo, hi in BANDS]
            lines.append(f"| {TYPE_NAME[t]} | pair counts | direct | " + " | ".join(cells) + " |")
            for k in MOMENTS:
                err = None if left is None else jackknife(left[k])
                cells = [cell(model[k], whole[k], err, ok & (r >= lo) & (r < hi)) for _, lo, hi in BANDS]
                lines.append(f"| {TYPE_NAME[t]} | {k} | direct | " + " | ".join(cells) + " |")
                with np.errstate(invalid="ignore", divide="ignore"):
                    ratio_model, ratio_data = model[k] / model0[k], whole[k] / whole0[k]
                    err = None if left is None else jackknife(left[k] / left0[k])
                cells = [cell(ratio_model, ratio_data, err, ok & (r >= lo) & (r < hi)) for _, lo, hi in BANDS]
                lines.append(f"| {TYPE_NAME[t]} | {k} | to base | " + " | ".join(cells) + " |")
            # the size of the option's effect in the catalogues, for scale
            with np.errstate(invalid="ignore", divide="ignore"):
                effect = whole["c20"] / whole0["c20"] - 1.0
            cells = [f"{100.0 * np.median(effect[ok & (r >= lo) & (r < hi)]):+.1f}" if (ok & (r >= lo) & (r < hi)).any() else "-"
                     for _, lo, hi in BANDS]
            lines.append(f"| {TYPE_NAME[t]} | c20, option / base - 1 in the catalogues | size of the effect | " + " | ".join(cells) + " |")
        lines.append("")
    out = HERE / f"option_comparison{rule_tag()}.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("written", out)


def split(boxes, reg):
    import freyja
    from freyja.galaxies import RealSpaceResult

    class InClass(freyja.ZhengHOD):
        """The catalogues' HOD with satellites only in hosts of one class of mass (the centrals are untouched)."""
        lo, hi = -np.inf, np.inf

        def N_s(self, logM):
            logM = np.asarray(logM, float)
            return super().N_s(logM) * ((logM >= self.lo) & (logM < self.hi))

    lines = ["# Central-satellite pairs by the mass of the satellite's host: model against catalogues", "",
             "Base scheme. Per class of the satellite's host mass: its share of the catalogues' central-satellite pairs "
             "in the band; then model / catalogue - 1 of the pair counts in per cent (in brackets: over the catalogues' "
             "error, from the scatter between boxes); then the same for the dispersion along the separation (c20). "
             "\"adds to all pairs\": the class's excess of pairs as a share of all central-satellite pairs of the band, "
             "in per cent; the classes add up to the row \"all\". Then the number of satellites of each class, and what the "
             "pair counts by class do to the mean over the pairs of the satellite's own variance (to set against "
             "validation/own_variance_test.md).", ""]
    notes = []
    for suite, (gravity, imodel) in P.SUITES.items():
        if ONLY_SUITES is not None and suite not in ONLY_SUITES:
            continue
        z = load_boxes(gravity, imodel, SPLIT_TAG, boxes)
        class_edges = np.asarray(z["sat_host_edges"][0], float)
        tables, bias = tables_and_bias(suite, reg)
        r, edges = tables.r, tables.r_edges
        shell = 4.0 / 3.0 * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
        nb = z["ibox"].size
        total = z["cs__pair_count"].astype(float)
        lines += [f"## {suite}", "", f"Boxes: {nb}.", ""]
        rows = {name: [] for name in ("share", "counts", "adds", "c20")}
        model_total, valid = 0.0, None
        numbers, per_class = [], []
        rec = tables.record
        lines += [f"Sparsest sample of the halo emulators' training: haloes above 10^{rec['M_trained_edge']:.3f}; the tables "
                  f"continue with samples above 10^{', '.join(f'{m:.2f}' for m in rec.get('mass_new', []))} "
                  "(the emulators' continuation in mass).", ""]
        for k, (lo, hi) in enumerate(zip(class_edges[:-1], class_edges[1:])):
            hod = InClass(**P.HOD)
            hod.lo, hod.hi = float(lo), float(hi)
            label = f"{lo:g}-{hi:g}" if np.isfinite(hi) else f"above {lo:g}"
            whole, left, n = pooled(z, f"cs_h{k}")
            model = freyja.GalaxyModel(tables, hod, velocity_bias=bias(), profile_geometry=GEOMETRY)
            try:
                res = model.real_space()
                c20 = np.where(res.valid, res.velocity("cs")["c20"], np.nan)
            except ValueError as error:
                # annyun stops on a negative fourth moment of a pair type. The pair counts do not depend on the velocities:
                # they are taken from the same sums with that sign check off, and no dispersion is given for the class.
                loose = model._binned(1.0).galaxy_velocity_moments()
                res = RealSpaceResult(r=r, valid=np.asarray(model.annyun.r_valid, bool).copy(), n_c=model.n_c, n_s=model.n_s,
                                      n_g=model.n_g, moments=loose, flags=("sign check off",), record={}, left_out={})
                c20 = np.full(r.size, np.nan)
                notes.append(f"{suite}, hosts {label}: the model's fourth moments fail their sign check ({error}); pair "
                             "counts from the same sums with the check off, no dispersion given.")
            expected = nb * BOX**3 * res.pair_density("cs") * shell / 2.0
            model_total = model_total + np.where(res.valid, expected, 0.0)
            valid = res.valid if valid is None else valid & res.valid
            count_err = np.sqrt(nb) * n.std(0, ddof=1) if nb > 1 else None
            # satellites of the class: their number (model over catalogue) and their own variance per component (catalogue)
            n_sat = float(z["sat_host_n_satellites"][:, k].sum())
            own = float(z[f"cs_h{k}__sat_sum_residual2"].sum()) / (3.0 * n_sat)
            numbers.append(f"| {label} | {n_sat / nb:.0f} | {100.0 * (res.n_s * nb * BOX**3 / n_sat - 1.0):+.2f} | "
                           f"{np.sqrt(own):.0f} |")
            per_class.append((own, n.sum(0), np.where(res.valid, expected, 0.0)))
            err = None if left is None else jackknife(left["c20"])
            cells = {name: [] for name in rows}
            for _, a, b in BANDS:
                use = res.valid & (r >= a) & (r < b)
                if not use.any():
                    for name in rows:
                        cells[name].append("-")
                    continue
                counted, modelled = n.sum(0)[use].sum(), expected[use].sum()
                sigma = None if count_err is None else np.sqrt(np.sum(count_err[use] ** 2))
                cells["share"].append(f"{100.0 * counted / total.sum(0)[use].sum():.1f}")
                cells["counts"].append(f"{100.0 * (modelled / counted - 1.0):+.2f}" + ("" if sigma is None else f" ({(modelled - counted) / sigma:+.1f})"))
                cells["adds"].append(f"{100.0 * (modelled - counted) / total.sum(0)[use].sum():+.3f}")
                cells["c20"].append(cell(c20, whole["c20"], err, use) if np.isfinite(c20[use]).any() else "not given")
            for name in rows:
                rows[name].append(f"| {label} | " + " | ".join(cells[name]) + " |")
        cells = []
        for _, a, b in BANDS:
            use = (valid if valid is not None else np.zeros(r.size, bool)) & (r >= a) & (r < b)
            cells.append(f"{100.0 * (model_total[use].sum() / total.sum(0)[use].sum() - 1.0):+.3f}" if use.any() else "-")
        rows["adds"].append("| all | " + " | ".join(cells) + " |")
        # the mean over the pairs of the satellite's own variance, with the model's and with the catalogues' pair counts
        cells = []
        for _, a, b in BANDS:
            use = (valid if valid is not None else np.zeros(r.size, bool)) & (r >= a) & (r < b)
            if not use.any():
                cells.append("-")
                continue
            cat = sum(v * c[use].sum() for v, c, _ in per_class) / sum(c[use].sum() for _, c, _ in per_class)
            mod = sum(v * m[use].sum() for v, _, m in per_class) / sum(m[use].sum() for _, _, m in per_class)
            cells.append(f"{100.0 * (mod / cat - 1.0):+.2f}")
        own_row = "| satellites' own variance over the pairs, from the pair counts by class | " + " | ".join(cells) + " |"
        head = "| satellite's host, log10 M | " + " | ".join(b[0] for b in BANDS) + " |\n|---|" + "---|" * len(BANDS)
        for name, title in (("share", "Share of the catalogues' central-satellite pairs [per cent]"),
                            ("counts", "Pair counts, model / catalogue - 1 [per cent]"),
                            ("adds", "Adds to all pairs [per cent of all central-satellite pairs]"),
                            ("c20", "Dispersion along the separation (c20), model / catalogue - 1 [per cent]")):
            lines += [f"**{title}**", "", head, *rows[name], ""]
        lines += ["**Satellites per class: number per box, model / catalogue - 1 [per cent], root of their own variance per "
                  "component in the catalogues [km/s]**", "", "| satellite's host, log10 M | satellites per box | model / catalogue - 1 | "
                  "own dispersion |", "|---|---|---|---|", *numbers, "",
                  "**What the pair counts by class do to the own variance [per cent]** (each class with the own variance of "
                  "its satellites in the catalogues; model's pair counts against the catalogues' pair counts)", "",
                  "| | " + " | ".join(b[0] for b in BANDS) + " |", "|---|" + "---|" * len(BANDS), own_row, ""]
    if notes:
        lines += ["## Notes", "", *[f"- {note}" for note in notes], ""]
    out = HERE / f"satellite_host_split{rule_tag()}.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("written", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=("options", "split"))
    ap.add_argument("--boxes", default=None, help="for example 6 or 6,25: box files that are not packed yet")
    ap.add_argument("--continuation", default=None, choices=("rule", "measured"),
                    help="haloemu's rule beyond the trained edge (default: haloemu's own); the tables are then written with this tag")
    ap.add_argument("--suites", default=None, help="the split for these suites only, e.g. LCDM or LCDM,F6")
    a = ap.parse_args()
    global CONTINUATION, ONLY_SUITES
    CONTINUATION, ONLY_SUITES = a.continuation, (None if a.suites is None else a.suites.split(","))
    boxes = None if a.boxes is None else [int(b) for b in a.boxes.split(",")]
    import haloemu
    reg = haloemu.get_registry()
    if a.only != "split":
        options(boxes, reg)
    if a.only != "options":
        split(boxes, reg)


if __name__ == "__main__":
    main()
