#!/usr/bin/env python3
"""Figures: the eight pairwise velocity moments about zero (m10, m20, m02, m30, m12, m40, m22, m04) of the HOD galaxies,
catalogues against the model, for the scheme with one velocity dispersion per halo.

  base scheme   one figure per moment, for LCDM, F5 and F6 and the pair types central-central, central-satellite and
                satellite-satellite: plot_velocity_moments.py with --scheme sigmah, figs/velocity_<moment>_fiducials_sigmah.pdf;
  options       one figure per moment, LCDM: columns the base scheme and the options A (Jeans shape of the satellites'
                dispersion against radius), B (alpha_s rising 0.1 per dex of host mass), C (satellites half as concentrated
                as their halo) and A + C; rows central-satellite and satellite-satellite pairs (central-central pairs are
                not changed by the options): figs/velocity_<moment>_options.pdf. Points: the catalogues of each option
                (95 boxes, errors by leaving out one box); lines: the model with the same option; thin grey line: the
                model of the base scheme, to show what the option changes; lower strips: model / data - 1 in per cent.

Halo tables: haloemu's default continuation above the trained masses (the measured one). Table of the differences:
raw_moments.md (and data/raw_moments.json). The models and pooled catalogues are kept in validation/data/ (not in git);
--remake computes them again.

  JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 nice -n 19 micromamba run -n cosemu python3 validation/plot_raw_moments.py
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compare_with_option_catalogues as OC  # noqa: E402
import plot_velocity_moments as P  # noqa: E402

GEOMETRY = "convolved_fourth_order"
COLUMNS = ("base", "A", "B", "C", "A+C")
TITLE = {"base": "base scheme", "A": "A: Jeans shape", "B": r"B: $\alpha_{\rm s}$ rising with host mass",
         "C": r"C: concentration $\times\,0.5$", "A+C": "A + C"}
ROWS = ("cs", "ss")
BANDS = (("0.5-1", 0.5, 1.0), ("1-3", 1.0, 3.0), ("3-5", 3.0, 5.0), ("5-20", 5.0, 20.0), ("20-60", 20.0, 60.0))


def option_data(remake):
    """{column__type__data|err|all|1h|2h__moment, column__type__pairs, column__valid, r} for LCDM; kept in data/."""
    path = P.DATA / f"velocity_moments_options_LCDM{P.rule_tag()}.npz"
    if path.exists() and not remake:
        return dict(np.load(path, allow_pickle=False))
    import haloemu
    results, tables = OC.option_results(haloemu.get_registry())
    base = OC.load_boxes("LCDM", 0, "")
    save = {"r": tables.r}
    for name in COLUMNS:
        z = base if name == "base" else OC.load_boxes("LCDM", 0, OC.OPTIONS[name][0])
        if not np.array_equal(z["ibox"], base["ibox"]):
            raise SystemExit(f"option {name}: its boxes are not those of the base catalogues")
        res = results[name]
        save[f"{name}__valid"] = res.valid
        for t in ROWS:
            whole, left, n = OC.pooled(z, t)
            save[f"{name}__{t}__pairs"] = n.sum(0)
            for k in P.ZERO:
                save[f"{name}__{t}__data__{k}"] = whole[k]
                save[f"{name}__{t}__err__{k}"] = OC.jackknife(left[k])
            for term in P.TERMS:
                v = res.velocity(t, term, about_zero=True)
                for k in P.ZERO:
                    save[f"{name}__{t}__{term}__{k}"] = v[k]
                save[f"{name}__{t}__{term}__pair_density"] = res.pair_density(t, term)
    P.DATA.mkdir(exist_ok=True)
    np.savez_compressed(path, **save)
    print("computed", path)
    return save


def option_figure(moment, d):
    """Draws figs/velocity_<moment>_options.pdf; returns {(column, pair type): {band: median |model / data - 1| [%]}}."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import house_style as HS
    HS.use_house_style(usetex=True)
    plt.rcParams.update({"axes.labelsize": P.AXIS_LABEL, "xtick.labelsize": P.TICK_LABEL, "ytick.labelsize": P.TICK_LABEL,
                         "legend.fontsize": P.LEGEND})
    symbol, order = P.LABEL[moment]
    limit, tolerance = P.RESIDUAL_DEFAULT
    unit = r"{\rm km\,s^{-1}}" if order == 1 else rf"({{\rm km\,s^{{-1}}}})^{order}"
    power = "" if order == 1 else rf"10^{{{3 * (order - 1)}}}\,"
    scale = 10.0 ** (3 * (order - 1))
    colours = {"all": HS.PALETTE[0], "2h": HS.PALETTE[1], "1h": HS.PALETTE[3]}
    styles, widths = {"all": "-", "2h": "--", "1h": ":"}, {"all": 1.8, "2h": 1.5, "1h": 2.4}
    names = {"all": "model: one-halo + two-halo", "2h": "model: two-halo pairs", "1h": "model: one-halo pairs"}
    r = d["r"]
    fig = plt.figure(figsize=(18.0, 8.6))
    outer = fig.add_gridspec(len(ROWS), len(COLUMNS), hspace=0.10, wspace=0.045)
    summary, handles, labels = {}, None, None
    for i, t in enumerate(ROWS):
        row_main, row_res, reach = [], [], []
        base_total = np.where(d["base__valid"].astype(bool), d[f"base__{t}__all__{moment}"], np.nan)
        for j, name in enumerate(COLUMNS):
            valid = d[f"{name}__valid"].astype(bool)
            inner = outer[i, j].subgridspec(2, 1, height_ratios=(3.0, 1.35), hspace=0.0)
            ax = fig.add_subplot(inner[0], sharey=row_main[0] if row_main else None)
            ar = fig.add_subplot(inner[1], sharex=ax, sharey=row_res[0] if row_res else None)
            row_main.append(ax)
            row_res.append(ar)
            y, e = d[f"{name}__{t}__data__{moment}"], d[f"{name}__{t}__err__{moment}"]
            have = np.isfinite(y) & (d[f"{name}__{t}__pairs"] > 0)
            with np.errstate(invalid="ignore", divide="ignore"):
                share = d[f"{name}__{t}__1h__pair_density"] / d[f"{name}__{t}__all__pair_density"]
            if name != "base":
                ax.plot(r, base_total / scale, "-", color="0.6", lw=1.1, label="model of the base scheme", zorder=1)
            for term in ("2h", "1h", "all"):
                m = np.where(valid, d[f"{name}__{t}__{term}__{moment}"], np.nan)
                if term == "1h":
                    m = np.where(share >= 0.01, m, np.nan)
                ax.plot(r, m / scale, styles[term], color=colours[term], lw=widths[term], label=names[term], zorder=3 if term == "all" else 2)
            ax.errorbar(r[have], y[have] / scale, e[have] / scale, **HS.data_errorbar_style("k"), label="HOD catalogues")
            total = np.where(valid, d[f"{name}__{t}__all__{moment}"], np.nan)
            reach += [np.nanmin(y[have]) / scale, np.nanmax(y[have]) / scale, np.nanmin(total) / scale, np.nanmax(total) / scale]
            with np.errstate(invalid="ignore", divide="ignore"):
                ratio = 100.0 * (total / y - 1.0)
                error = 100.0 * np.abs(e / y)
            steady = have & np.isfinite(ratio) & (error < 5.0)
            HS.style_residual_axis(ar, band=(-tolerance, tolerance), ylim=(-limit, limit))
            ar.plot(r[steady], ratio[steady], "-", color=colours["all"], lw=1.2, zorder=3)
            ar.errorbar(r[steady], ratio[steady], error[steady], **HS.data_errorbar_style(colours["all"], marker_size=2.6))
            ar.set_yticks((-4, 0, 4))
            ax.set_xscale("log")
            ax.set_xlim(0.5, 155.0)
            ax.tick_params(labelbottom=False)
            ax.text(0.965, 0.06, P.TYPE_NAME[t], transform=ax.transAxes, ha="right", va="bottom", fontsize=P.NOTE)
            if i == 0:
                ax.set_title(TITLE[name], fontsize=P.AXIS_LABEL - 2.0, pad=8)
            if j == 0:
                ax.set_ylabel(rf"${symbol}\ [{power}{unit}]$")
                ar.set_ylabel("model/data\n" + r"$-\,1$ [\%]", fontsize=P.TICK_LABEL, linespacing=1.15)
            else:
                ax.tick_params(labelleft=False)
                ar.tick_params(labelleft=False)
            if i == len(ROWS) - 1:
                ar.set_xlabel(r"$r\ [h^{-1}{\rm Mpc}]$")
            else:
                ar.tick_params(labelbottom=False)
            if j == 1 and handles is None:
                handles, labels = ax.get_legend_handles_labels()
            for band, lo, hi in BANDS:
                use = have & (r >= lo) & (r < hi) & np.isfinite(ratio)
                summary.setdefault((name, t), {})[band] = float(np.median(np.abs(ratio[use]))) if use.any() else float("nan")
        lo_y, hi_y = min(reach), max(reach)
        row_main[0].set_ylim(lo_y - 0.20 * (hi_y - lo_y), hi_y + 0.04 * (hi_y - lo_y))
    fig.align_ylabels()
    want = ("HOD catalogues", names["all"], names["2h"], names["1h"], "model of the base scheme")
    fig.legend([handles[labels.index(x)] for x in want], want, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.93),
               columnspacing=2.2, handlelength=2.4, handletextpad=0.6)
    out = P.FIGS / f"velocity_{moment}_options.pdf"
    HS.save_figure(fig, out)
    plt.close(fig)
    print("written", out)
    return summary


def main():
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-config")
    ap = argparse.ArgumentParser()
    ap.add_argument("--remake", action="store_true", help="compute the models and pool the catalogues again")
    ap.add_argument("--only", choices=("base", "options"))
    a = ap.parse_args()
    names = [b[0] for b in BANDS]
    record = {"bands_Mpc_h": names, "base": {}, "options": {}}
    lines = ["# The pairwise velocity moments about zero: model against catalogues", "",
             "Scheme with one velocity dispersion per halo (alpha_c = 0.14, alpha_s = 0.9); two-halo satellites at their places "
             "in the halo; halo tables with haloemu's measured continuation above the trained masses. Cells: median over the "
             "shells of a band (Mpc/h) of |model / catalogue - 1| in per cent. Figures: `figs/velocity_<moment>_fiducials_sigmah.pdf` "
             "(base scheme) and `figs/velocity_<moment>_options.pdf` (options, LCDM). Written by `plot_raw_moments.py`.", ""]
    if a.only != "options":
        lines += ["## Base scheme, three models", ""]
        for k, moment in enumerate(P.ZERO):
            s = P.figure(moment, GEOMETRY, a.remake and k == 0, "sigmah")
            record["base"][moment] = {f"{suite} {t}": [row[b] for b in names] for (suite, t), row in s.items()}
            lines += [f"**{moment}**", "", "| model | pairs | " + " | ".join(names) + " |", "|---|---|" + "---|" * len(names)]
            lines += [f"| {suite} | {P.TYPE_NAME[t]} | " + " | ".join(f"{row[b]:.2f}" for b in names) + " |"
                      for (suite, t), row in sorted(s.items(), key=lambda kv: (list(P.SUITES).index(kv[0][0]), P.SHOWN.index(kv[0][1])))]
            lines.append("")
    if a.only != "base":
        d = option_data(a.remake)
        lines += ["## Options, LCDM", ""]
        for moment in P.ZERO:
            s = option_figure(moment, d)
            record["options"][moment] = {f"{name} {t}": [row[b] for b in names] for (name, t), row in s.items()}
            lines += [f"**{moment}**", "", "| scheme | pairs | " + " | ".join(names) + " |", "|---|---|" + "---|" * len(names)]
            lines += [f"| {name} | {P.TYPE_NAME[t]} | " + " | ".join(f"{s[(name, t)][b]:.2f}" for b in names) + " |"
                      for name in COLUMNS for t in ROWS]
            lines.append("")
    if a.only is None:
        (HERE / "raw_moments.md").write_text("\n".join(lines) + "\n")
        (P.DATA / "raw_moments.json").write_text(json.dumps(record, indent=1))
        print("written", HERE / "raw_moments.md")


if __name__ == "__main__":
    main()
