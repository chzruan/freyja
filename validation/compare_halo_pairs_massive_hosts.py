#!/usr/bin/env python3
"""freyja's halo tables against pairs of haloes counted in the simulation boxes, by mass class: the direct test of the
tables above the sparsest sample the halo emulators were trained on (no galaxies, no HOD).

  simulations   halobias analysis/halo_tables_massive_hosts_20261207_v1 (boxes 6-100 of LCDM, F5, F6): ordered pairs of a
                massive halo with a partner halo and the sums of their velocity differences, in seven classes of the massive
                halo's mass (from 10^13.5; the first two lie in the trained range and are the control) and five classes of
                the partner's mass (from 10^12.5), on the first 42 shells of grid59 (0.5-60.9 Mpc/h);
  model         freyja.emulators.halo_tables(..., logm_min=12.5, pair_density="shell") summed over the same classes (the
                classes are unions of the tables' mass bins): the number of haloes, the pair counts n n (1 + xi_hh), and the
                velocity moments weighted with the pair counts.

Written per suite (validation/massive_host_halo_pairs.md), in bands of separation:
  numbers        haloes per box in each class, model / simulation - 1;
  pair counts    model / simulation - 1, with all partners and by partner class;
  1 + xi alone   the same with the numbers of haloes taken out (the model's pair counts over its own numbers, the counted
                 pairs over the counted numbers): with all partners, with partners of 10^13.0-14.0, by partner class;
  xi alone       xi instead of 1 + xi (partners of 10^13.0-14.0): shows an error of the bias at large separations;
  cumulative     the classes summed back to samples above a mass (partners above 10^13.0): the emulator's continued
                 samples themselves, without the differences that make the mass bins;
  velocities     m10, c20, c02 of the pairs with all partners: model / simulation - 1, both pooled over the band with the
                 simulations' pair counts as weights.
Errors: leaving out one box at a time; in brackets the difference in units of that error.

  JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 nice -n 19 micromamba run -n cosemu python3 validation/compare_halo_pairs_massive_hosts.py
      [--first-look]     (the k-d tree counts of a few boxes, classes above the trained edge, no velocities)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import plot_velocity_moments as P  # noqa: E402

MEASURED = P.HALOBIAS / "halo_tables_massive_hosts_20261207_v1" / "data"
BANDS = (("1-3", 1.0, 3.0), ("3-5", 3.0, 5.0), ("5-10", 5.0, 10.0), ("10-20", 10.0, 20.0), ("20-60", 20.0, 61.0))
MOMENTS = ("m10", "c20", "c02")
VALID, EXCLUDED = 0, 1


def rule_tag(continuation):
    """The suffix of the files made with haloemu's rule beyond the trained edge: none for the rule served until 2026-12-08
    ("rule", with which the files without a suffix were made on 2026-12-07), "_measured" for the measured continuation
    (haloemu's default since, also when ``continuation`` is None)."""
    from haloemu.properties.pt_backbone import continuation_measured as CM
    name = CM.check(continuation)
    return "" if name == "rule" else "_" + name


def tables_of(suite, theta, gravity, remake=False, continuation=None):
    """The halo tables of the suite (kept in validation/data; made again with --remake). ``continuation``: haloemu's rule
    beyond the trained edge (None: its default, "measured" since 2026-12-08; "rule": the earlier one)."""
    from freyja import emulators
    from freyja.halo_tables import HaloTables
    path = HERE / "data" / f"halo_tables_{suite}_shell{rule_tag(continuation)}.npz"
    if path.exists() and not remake:
        return HaloTables.load(path)
    import haloemu
    tables = emulators.halo_tables(theta, gravity=gravity, redshift=0.25, logm_min=12.5, pair_density="shell",
                                   continuation=continuation, registry=haloemu.get_registry())
    path.parent.mkdir(exist_ok=True)
    tables.save(path)
    return tables


def bins_of(class_edges, table_edges):
    """For every class the indices of the tables' mass bins it is made of."""
    out = []
    for lo, hi in zip(class_edges[:-1], class_edges[1:]):
        i0 = int(np.argmin(np.abs(table_edges - lo)))
        i1 = table_edges.size - 1 if not np.isfinite(hi) else int(np.argmin(np.abs(table_edges - hi)))
        if abs(table_edges[i0] - lo) > 1e-9 or (np.isfinite(hi) and abs(table_edges[i1] - hi) > 1e-9):
            raise RuntimeError(f"the class {lo}-{hi} is not a union of the tables' mass bins")
        out.append(np.arange(i0, i1))
    return out


def to_zero(c):
    """m10 and the central second moments -> the moments about zero m10, m20, m02."""
    return {"m10": c["m10"], "m20": c["c20"] + c["m10"] ** 2, "m02": c["c02"]}


def model_class(tables, bb, aa, n_r):
    """Pair density [(Mpc/h)^-6] of a massive class with a partner class per shell, whether every cell is usable, and the
    pair-weighted moments about zero."""
    n = tables.n_bin
    ix = np.ix_(bb, aa)
    st = tables.status[ix][:, :, :n_r]
    w = n[bb][:, None, None] * n[aa][None, :, None] * (1.0 + tables.xi_hh[ix][:, :, :n_r])
    w = np.where(st == VALID, w, 0.0)
    usable = np.all((st == VALID) | (st == EXCLUDED), axis=(0, 1))
    zero = to_zero({k: tables.moments[k][ix][:, :, :n_r] for k in MOMENTS})
    sums = {k: np.sum(w * v, axis=(0, 1)) for k, v in zero.items()}
    return w.sum((0, 1)), usable, sums


def central2(pairs, sums):
    with np.errstate(invalid="ignore", divide="ignore"):
        m10 = sums["m10"] / pairs
        return {"m10": m10, "c20": sums["m20"] / pairs - m10**2, "c02": sums["m02"] / pairs}


def jackknife(values):
    """Error of a pooled statistic from its values with one box left out, [n_box, ...]."""
    nb = values.shape[0]
    return np.sqrt((nb - 1.0) / nb * np.sum((values - values.mean(0)) ** 2, axis=0))


def cell(model, sim, left):
    """'model / sim - 1 in per cent (difference over the leave-one-out error)'."""
    if not (np.isfinite(model) and np.isfinite(sim)) or sim == 0.0:
        return "-"
    err = jackknife(left) if left is not None and left.shape[0] > 1 else np.nan
    pull = f" ({abs(model - sim) / err:.1f})" if np.isfinite(err) and err > 0 else ""
    return f"{100.0 * (model / sim - 1.0):+.1f}{pull}"


def name_of(lo, hi):
    return f"above {lo:.2f}" if not np.isfinite(hi) else f"{lo:.2f}-{hi:.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--first-look", nargs="?", const="firstlook", default=None, metavar="STEM",
                    help="read the first-look files (STEM: firstlook, or firstlook_from0 for all classes)")
    ap.add_argument("--remake", action="store_true", help="make the halo tables again")
    ap.add_argument("--suites", default=",".join(P.SUITES))
    ap.add_argument("--continuation", default=None, choices=("rule", "measured"),
                    help="haloemu's rule beyond the trained edge (default: haloemu's own default)")
    a = ap.parse_args()
    classes = json.loads((MEASURED / "class_edges.json").read_text())
    stem = a.first_look or "halo_pairs"
    lines = ["# Halo tables against pairs of haloes counted in the boxes, by mass class", "",
             "Model: freyja's halo tables summed over the classes. Simulations: pairs of haloes counted in the boxes. Cells: "
             "model / simulation - 1 in per cent and, in brackets, the difference in units of the error from leaving out "
             "one box at a time. The first two massive classes lie inside the masses the halo emulators were trained on "
             "(the control); the others lie above the sparsest trained sample, where the tables are the emulators' "
             "continuation in mass.", ""]
    for suite in a.suites.split(","):
        gravity, imodel = P.SUITES[suite]
        path = MEASURED / f"{stem}_{gravity}_imodel{imodel}.npz"
        if not path.exists():
            lines += [f"## {suite}", "", f"{path.name} is not there.", ""]
            continue
        with np.load(path, allow_pickle=False) as f:
            z = {k: f[k] for k in f.files}
        cls = classes[suite]
        tables = tables_of(suite, cls["theta"], gravity, a.remake, a.continuation)
        n_r = z["r_edges"].size - 1
        if not np.allclose(tables.r_edges[:n_r + 1], z["r_edges"]):
            raise RuntimeError("the shells of the measurement are not the tables'")
        r = tables.r[:n_r]
        shell = 4.0 / 3.0 * np.pi * (z["r_edges"][1:] ** 3 - z["r_edges"][:-1] ** 3)
        box = float(z["box_size"])
        volume = box**3
        big_e, par_e = z["massive_edges"], z["partner_edges"]
        big_bins, par_bins = bins_of(big_e, tables.mass_edges), bins_of(par_e, tables.mass_edges)
        nbox, nb, na = z["ibox"].size, len(big_bins), len(par_bins)
        counted = z["pair_count"].astype(float)                                      # [box, b, a, r]
        have = np.all(counted >= 0, axis=(0, 2, 3))                                  # massive classes that were counted
        n_big, n_par = z["n_massive"].astype(float), z["n_partner"].astype(float)
        # a massive class lies inside one partner class or outside it: its haloes are then no partners of themselves
        inside = np.array([[par_e[i] <= big_e[b] and big_e[b + 1] <= par_e[i + 1] for i in range(na)] for b in range(nb)])
        products = n_big[:, :, None] * n_par[:, None, :] - np.where(inside[None], n_big[:, :, None], 0.0)   # [box, b, a]
        model_n_big = np.array([tables.n_bin[bb].sum() for bb in big_bins]) * volume
        model_n_par = np.array([tables.n_bin[aa].sum() for aa in par_bins]) * volume
        rec = tables.record
        lines += [f"## {suite}", "",
                  f"{nbox} boxes ({int(z['ibox'][0])}-{int(z['ibox'][-1])}). Sparsest trained sample: haloes above "
                  f"10^{rec['M_trained_edge']:.3f}; last continued sample: above 10^{rec['M_last_sample']:.3f}.", "",
                  "### Haloes per box", "", "| class (log10 M) | simulation | model | model / simulation - 1 [%] |", "|---|---|---|---|"]
        for b in range(nb):
            lines.append(f"| massive {name_of(big_e[b], big_e[b + 1])} | {n_big[:, b].mean():.1f} | {model_n_big[b]:.1f} | "
                         f"{cell(model_n_big[b], n_big[:, b].mean(), (n_big[:, b].sum() - n_big[:, b]) / (nbox - 1.0))} |")
        for i in range(na):
            lines.append(f"| partner {name_of(par_e[i], par_e[i + 1])} | {n_par[:, i].mean():.1f} | {model_n_par[i]:.1f} | "
                         f"{cell(model_n_par[i], n_par[:, i].mean(), (n_par[:, i].sum() - n_par[:, i]) / (nbox - 1.0))} |")
        lines.append("")
        # the model per pair of classes
        dens = np.zeros((nb, na, n_r))
        usable = np.zeros((nb, na, n_r), bool)
        msum = {k: np.zeros((nb, na, n_r)) for k in ("m10", "m20", "m02")}
        for b in range(nb):
            for i in range(na):
                dens[b, i], usable[b, i], s = model_class(tables, big_bins[b], par_bins[i], n_r)
                for k in msum:
                    msum[k][b, i] = s[k]
        expected = dens * volume * shell                                              # ordered pairs per box
        head = "| " + " | ".join(x[0] for x in BANDS) + " |"
        rule = "---|" * len(BANDS)

        def counts_row(bs, parts):
            """Pair counts, 1 + xi alone and xi alone of the massive classes ``bs`` (one index or a list: their union)
            with the partner classes ``parts``, per band."""
            bs = [int(bs)] if np.ndim(bs) == 0 else list(bs)
            c_cells, q_cells, x_cells = [], [], []
            for _, lo, hi in BANDS:
                use = (r >= lo) & (r < hi) & np.all(usable[bs][:, parts], axis=(0, 1))
                if not use.any():
                    c_cells.append("-"), q_cells.append("-"), x_cells.append("-")
                    continue
                per_box = counted[:, bs][:, :, parts][:, :, :, use].sum((1, 2, 3))      # [box]
                model = nbox * expected[bs][:, parts][:, :, use].sum()
                sim = per_box.sum()
                c_cells.append(cell(model, sim, (sim - per_box) * nbox / (nbox - 1.0) if nbox > 1 else None))
                # numbers taken out: pairs over the product of the numbers, on both sides
                prod_box = products[:, bs][:, :, parts].sum((1, 2))
                model_prod = nbox * model_n_big[bs].sum() * model_n_par[parts].sum()
                left = (sim - per_box) / (prod_box.sum() - prod_box) if nbox > 1 else None
                q_cells.append(cell(model / model_prod, sim / prod_box.sum(), left))
                # xi alone: 1 + xi is the pairs over those of an unclustered sample of the same numbers in the band
                rr = shell[use].sum() / volume
                x_cells.append(cell(model / model_prod / rr - 1.0, sim / prod_box.sum() / rr - 1.0,
                                    None if left is None else left / rr - 1.0))
            return c_cells, q_cells, x_cells

        every = list(range(na))
        middle = [i for i in range(na) if par_e[i] >= 13.0 - 1e-9 and par_e[i + 1] <= 14.0 + 1e-9]
        heavy = [i for i in range(na) if par_e[i] >= 13.0 - 1e-9]
        rows_c, rows_q = [], []
        for b in np.flatnonzero(have):
            c_cells, q_cells, _ = counts_row(b, every)
            rows_c.append(f"| {name_of(big_e[b], big_e[b + 1])} | " + " | ".join(c_cells) + " |")
            rows_q.append(f"| {name_of(big_e[b], big_e[b + 1])} | " + " | ".join(q_cells) + " |")
        cumulative = [k for k in range(nb) if have[k:].all() and big_e[k] >= rec["M_trained_edge"] - 1e-9]
        lines += ["### Pair counts with all partners (haloes above 10^12.5)", "", "| massive class | " + head[2:], "|---|" + rule,
                  *rows_c, "", "### 1 + xi alone (numbers of haloes taken out), all partners", "",
                  "| massive class | " + head[2:], "|---|" + rule, *rows_q, "",
                  "### 1 + xi alone, partners of 10^13.0-14.0 (where the centrals of the test's HOD live)", "",
                  "| massive class | " + head[2:], "|---|" + rule,
                  *[f"| {name_of(big_e[b], big_e[b + 1])} | " + " | ".join(counts_row(b, middle)[1]) + " |" for b in np.flatnonzero(have)],
                  "", "### xi alone, partners of 10^13.0-14.0", "",
                  "xi instead of 1 + xi: beyond 10 Mpc/h, where xi is small, this is what shows an error of the bias.", "",
                  "| massive class | " + head[2:], "|---|" + rule,
                  *[f"| {name_of(big_e[b], big_e[b + 1])} | " + " | ".join(counts_row(b, middle)[2]) + " |" for b in np.flatnonzero(have)],
                  "", "### Cumulative samples: all haloes above a mass, with partners above 10^13.0", "",
                  "The classes summed back to samples above a mass. In the sum the differences between neighbouring samples "
                  "that make the tables' mass bins cancel on the massive side, so each row tests one continued sample of the "
                  "emulator itself (the first row: the sparsest trained sample). First 1 + xi alone, then xi alone.", "",
                  "| massive sample | quantity | " + head[2:], "|---|---|" + rule]
        for k in cumulative:
            _, q_cells, x_cells = counts_row(list(range(k, nb)), heavy)
            lines.append(f"| above {big_e[k]:.2f} | 1 + xi | " + " | ".join(q_cells) + " |")
            lines.append(f"| above {big_e[k]:.2f} | xi | " + " | ".join(x_cells) + " |")
        lines += ["", "### 1 + xi alone, by partner class", "", "| massive class | partner class | " + head[2:], "|---|---|" + rule]
        for b in np.flatnonzero(have):
            for i in range(na):
                lines.append(f"| {name_of(big_e[b], big_e[b + 1])} | {name_of(par_e[i], par_e[i + 1])} | "
                             + " | ".join(counts_row(b, [i])[1]) + " |")
        lines.append("")
        if "raw_sum_m10" in z:
            lines += ["### Velocities of the pairs with all partners", "",
                      "m10: mean velocity difference along the separation; c20, c02: its variance along and across. In the "
                      "last column the simulations' root of c20 at 5-10 Mpc/h.", "",
                      "| massive class | moment | " + head[2:-1] + r"| sqrt(c20) at 5-10 [km/s] |", "|---|---|" + rule + "---|"]
            sums = {k: z[f"raw_sum_{k}"].astype(float).sum(2) for k in ("m10", "m20", "m02")}     # [box, b, r], all partners
            pairs = counted.sum(2)                                                                 # [box, b, r]
            for b in np.flatnonzero(have):
                ok_shell = np.all(usable[b], axis=0)
                weights = pairs[:, b].sum(0)                                                       # the simulations' pairs per shell
                with np.errstate(invalid="ignore", divide="ignore"):
                    per_shell = {k: msum[k][b].sum(0) / dens[b].sum(0) for k in msum}              # the model's moments about zero
                scale = "-"
                for m in MOMENTS:
                    cells = []
                    for name, lo, hi in BANDS:
                        use = (r >= lo) & (r < hi) & ok_shell & (weights > 0)
                        if not use.any():
                            cells.append("-")
                            continue
                        w = weights[use]
                        model = central2(w.sum(), {k: np.sum(w * per_shell[k][use]) for k in per_shell})[m]
                        tot = {k: sums[k][:, b][:, use].sum(1) for k in sums}                      # [box]
                        n_box = pairs[:, b][:, use].sum(1)
                        sim = central2(n_box.sum(), {k: v.sum() for k, v in tot.items()})[m]
                        left = central2(n_box.sum() - n_box, {k: v.sum() - v for k, v in tot.items()})[m] if nbox > 1 else None
                        cells.append(cell(float(model), float(sim), left))
                        if m == "c20" and name == "5-10":
                            scale = f"{np.sqrt(sim):.0f}"
                    lines.append(f"| {name_of(big_e[b], big_e[b + 1])} | {m} | " + " | ".join(cells) + f" | {scale if m == 'c20' else ''} |")
            lines.append("")
    tag = rule_tag(a.continuation)
    out = HERE / (f"massive_host_halo_pairs_{a.first_look}.md" if a.first_look else f"massive_host_halo_pairs{tag}.md")
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("written", out)


if __name__ == "__main__":
    main()
