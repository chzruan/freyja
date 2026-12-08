#!/usr/bin/env python3
"""Figures: a pairwise velocity moment of the HOD galaxies, catalogues against the model with its one-halo and two-halo
terms, for the three fiducials (LCDM, F5, F6) and the three pair types central-central, central-satellite and
satellite-satellite. All galaxy pairs together are not drawn: the streaming model is applied to the three pair types
separately, and their redshift-space monopoles and quadrupoles are added afterwards.

  data    the HOD catalogues of the galaxy velocity tests (halobias analysis/hod_velocity_m10_grid59_20261123_v1, boxes
          6-100, all hosts from 10^12.6), pooled; errors by leaving out one box at a time;
  lower strips  model / data - 1 in per cent with the data's error bars. Range +-6 per cent with a grey band of +-1 per
          cent; for c30 and c12 +-30 and +-5, for c40 and c22 +-15 and +-2. A ratio is not drawn where the data's own
          error exceeds 5 per cent (half the range for the wider strips): the moment is then close to zero;
  model   freyja: halo tables from the emulators (logm_min = 12.6, pair density averaged over the shells), the tests' HOD,
          the two-halo satellites at their places in the halo (annyun's profile_geometry="convolved_fourth_order"; with
          --host-centre at their host centres). Lines: all pairs, the two-halo pairs alone (from the halo tables), the
          one-halo pairs alone (analytic; drawn where at least one pair in a hundred of the type is a one-halo pair).

With --scheme sigmah the data are the catalogues with one velocity dispersion per halo (halobias
analysis/hod_velocity_sigmah_catalogues_20261206_v1: sigma_h drawn per halo from the emulator of the halo dispersion,
centrals 0.14 sigma_h, satellites 0.9 sigma_h, all hosts from 10^12.4) and the model is freyja with
``velocity_bias=freyja.emulators.velocity_bias(...)`` and halo tables from 10^12.5 (no mass function is served below;
the catalogues' hosts between 10^12.4 and 10^12.5 hold about 40 centrals per box). The default, --scheme fixed, is the
earlier scheme (30 km/s for every central, 250 km/s for every satellite, hosts from 10^12.6).

The model and the pooled catalogues are computed once per fiducial and kept in validation/data/ (not in git); --remake
computes them again. The halo tables above the emulators' trained masses follow haloemu's default continuation (the
measured one); --continuation rule asks for the earlier rule, with which the kept files without "_measured" in their
names were made.

  JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 nice -n 19 micromamba run -n cosemu python3 validation/plot_velocity_moments.py --moment m10
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))            # house_style.py and chz-paper.mplstyle (the house plotting style) sit beside this script
import halobias_paths  # noqa: E402

DATA, FIGS = HERE / "data", HERE / "figs"
HALOBIAS = halobias_paths.analysis()
RECORD = HALOBIAS / "hod_velocity_corner_rule_20261129_v1" / "fourth" / "data"       # for the cosmologies only
#: scheme -> (folder of the catalogues, lower mass of the halo tables, tag of the stored arrays and figures)
SCHEMES = {"fixed": (HALOBIAS / "hod_velocity_m10_grid59_20261123_v1" / "data", 12.6, ""),
           "sigmah": (HALOBIAS / "hod_velocity_sigmah_catalogues_20261206_v1" / "data", 12.5, "_sigmah")}
ALPHA_C, ALPHA_S = 0.14, 0.9            # the velocity bias of the sigmah catalogues
SUITES = {"LCDM": ("LCDM", 0), "F5": ("fRn1", 0), "F6": ("fRn1", -1)}
SUITE_NAME = {"LCDM": r"$\Lambda$CDM", "F5": "F5", "F6": "F6"}
HOD = dict(logMcut=13.2, logM1=13.9, alpha=1.0, sigma=0.2, kappa=1.0)
TYPES = ("gg", "cc", "cs", "ss")
TYPE_NAME = {"gg": "all pairs", "cc": "central-central", "cs": "central-satellite", "ss": "satellite-satellite"}
SHOWN = ("cc", "cs", "ss")              # the pair types drawn (the stored arrays also hold "gg")
TERMS = ("all", "1h", "2h")
ZERO = ("m10", "m20", "m02", "m30", "m12", "m40", "m22", "m04")
CENTRAL = ("c20", "c02", "c30", "c12", "c40", "c22", "c04")
LABEL = {"m10": (r"m_{10}", 1), "m20": (r"m_{20}", 2), "m02": (r"m_{02}", 2), "c20": (r"c_{20}", 2), "c02": (r"c_{02}", 2),
         "m30": (r"m_{30}", 3), "m12": (r"m_{12}", 3), "c30": (r"c_{30}", 3), "c12": (r"c_{12}", 3), "m40": (r"m_{40}", 4),
         "m22": (r"m_{22}", 4), "m04": (r"m_{04}", 4), "c40": (r"c_{40}", 4), "c22": (r"c_{22}", 4), "c04": (r"c_{04}", 4)}


def central(m):
    with np.errstate(invalid="ignore", divide="ignore"):
        m10, c20 = m["m10"], m["m20"] - m["m10"] ** 2
        return {**m, "c20": c20, "c02": m["m02"], "c30": m["m30"] - 3.0 * m10 * c20 - m10**3, "c12": m["m12"] - m10 * m["m02"],
                "c40": m["m40"] - 4.0 * m10 * m["m30"] + 6.0 * m10**2 * m["m20"] - 3.0 * m10**4,
                "c22": m["m22"] - 2.0 * m10 * m["m12"] + m10**2 * m["m02"], "c04": m["m04"]}


def catalogue(gravity, imodel, scheme="fixed"):
    """{type__moment, type__err_moment} pooled over boxes 6-100, with delete-one-box errors."""
    z = np.load(SCHEMES[scheme][0] / f"boxes_{gravity}_imodel{imodel}.npz", allow_pickle=True)
    assert list(z["ibox"]) == list(range(6, 101))
    out = {"r_edges": np.asarray(z["r_edges"][0], float)}
    for t in TYPES:
        n = z[f"{t}__pair_count"].astype(float)
        sums = {k: z[f"{t}__raw_sum_{k}"].astype(float) for k in ZERO}
        with np.errstate(invalid="ignore", divide="ignore"):
            pooled = central({k: v.sum(0) / n.sum(0) for k, v in sums.items()})
            left = [central({k: (v.sum(0) - v[i]) / (n.sum(0) - n[i]) for k, v in sums.items()}) for i in range(n.shape[0])]
        nb = n.shape[0]
        for k in ZERO + CENTRAL:
            stack = np.array([x[k] for x in left])
            out[f"{t}__{k}"] = pooled[k]
            out[f"{t}__err_{k}"] = np.sqrt((nb - 1.0) / nb * np.sum((stack - stack.mean(0)) ** 2, axis=0))
        out[f"{t}__pairs"] = n.sum(0)
    return out


def rule_tag(continuation=None):
    """The suffix of the kept files: none for haloemu's earlier continuation ("rule"), "_measured" for the measured one (its
    default, also when ``continuation`` is None)."""
    from haloemu.properties.pt_backbone import continuation_measured as CM
    name = CM.check(continuation)
    return "" if name == "rule" else "_" + name


def compute(suite, geometry, scheme="fixed", continuation=None):
    import haloemu
    import freyja
    from freyja import emulators
    gravity, imodel = SUITES[suite]
    reg = haloemu.get_registry()
    theta = json.loads(str(np.load(RECORD / f"halomodel_{suite}.npz", allow_pickle=True)["record_json"]))["theta"]
    tables = emulators.halo_tables(theta, gravity=gravity, redshift=0.25, logm_min=SCHEMES[scheme][1], pair_density="shell",
                                   continuation=continuation, registry=reg)
    velocities = {}
    if scheme == "sigmah":
        velocities["velocity_bias"] = emulators.velocity_bias(theta, gravity=gravity, redshift=0.25, alpha_c=ALPHA_C,
                                                              alpha_s=ALPHA_S, registry=reg)
    model = freyja.GalaxyModel(tables, freyja.ZhengHOD(**HOD), profile_geometry=geometry, **velocities)
    res = model.real_space()
    cat = catalogue(gravity, imodel, scheme)
    assert np.allclose(cat["r_edges"], tables.r_edges)
    save = {"r": res.r, "r_edges": tables.r_edges, "valid": res.valid, "n_g": model.n_g, "n_c": model.n_c, "n_s": model.n_s,
            "flags": np.array(json.dumps(list(res.flags))), "theta": np.array(json.dumps(theta)), **{f"data__{k}": v for k, v in cat.items()}}
    for t in TYPES:
        for term in TERMS:
            v = {**res.velocity(t, term), **res.velocity(t, term, about_zero=True)}
            for k, x in v.items():
                save[f"model__{t}__{term}__{k}"] = x
            save[f"model__{t}__{term}__pair_density"] = res.pair_density(t, term)
    return save


def load(suite, geometry, remake, scheme="fixed", continuation=None):
    path = DATA / f"velocity_moments_{suite}_{geometry}{SCHEMES[scheme][2]}{rule_tag(continuation)}.npz"
    if remake or not path.exists():
        DATA.mkdir(exist_ok=True)
        np.savez_compressed(path, **compute(suite, geometry, scheme, continuation))
        print("computed", path)
    return dict(np.load(path, allow_pickle=False))


#: sizes for a figure printed at the full MNRAS width (7.0 in): drawn 12.6 in wide, so a font of f points prints at 0.56 f
FIGSIZE = (12.6, 12.2)
AXIS_LABEL, TICK_LABEL, LEGEND, NOTE = 17.0, 13.0, 13.5, 13.5
#: per cent: (range of the residual strips, half-width of their grey band). The central third and fourth moments are small
#: differences of the moments about zero and agree less well, so their strips are wider.
RESIDUAL = {"c30": (30.0, 5.0), "c12": (30.0, 5.0), "c40": (15.0, 2.0), "c22": (15.0, 2.0)}
RESIDUAL_DEFAULT = (6.0, 1.0)


def figure(moment, geometry, remake, scheme="fixed", continuation=None):
    """Draws the figure; returns {(suite, pair type): {band: median |model / data - 1| in per cent}}."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import house_style as HS
    HS.use_house_style(usetex=True)
    plt.rcParams.update({"axes.labelsize": AXIS_LABEL, "xtick.labelsize": TICK_LABEL, "ytick.labelsize": TICK_LABEL,
                         "legend.fontsize": LEGEND})
    symbol, order = LABEL[moment]
    limit, tolerance = RESIDUAL.get(moment, RESIDUAL_DEFAULT)
    unstable = max(5.0, 0.5 * limit)                # a ratio is not drawn where the data's own error exceeds this (per cent)
    tick = {6.0: 4, 15.0: 10, 30.0: 20}[limit]
    unit = r"{\rm km\,s^{-1}}" if order == 1 else rf"({{\rm km\,s^{{-1}}}})^{order}"
    power = "" if order == 1 else rf"10^{{{3 * (order - 1)}}}\,"
    scale = 10.0 ** (3 * (order - 1))                                   # (km/s)^n shown in units of 10^(3(n-1))
    colours = {"all": HS.PALETTE[0], "2h": HS.PALETTE[1], "1h": HS.PALETTE[3]}
    styles = {"all": "-", "2h": "--", "1h": ":"}
    widths = {"all": 1.8, "2h": 1.5, "1h": 2.4}
    names = {"all": "model: one-halo + two-halo", "2h": "model: two-halo pairs (halo tables)", "1h": "model: one-halo pairs (analytic)"}
    data = {suite: load(suite, geometry, remake, scheme, continuation) for suite in SUITES}
    fig = plt.figure(figsize=FIGSIZE)
    outer = fig.add_gridspec(len(SHOWN), len(SUITES), hspace=0.11, wspace=0.045)
    summary, handles, labels = {}, None, None
    for i, t in enumerate(SHOWN):
        row_main, row_res, reach = [], [], []
        for j, suite in enumerate(SUITES):
            d = data[suite]
            r, valid = d["r"], d["valid"].astype(bool)
            inner = outer[i, j].subgridspec(2, 1, height_ratios=(3.0, 1.35), hspace=0.0)
            ax = fig.add_subplot(inner[0], sharey=row_main[0] if row_main else None)
            ar = fig.add_subplot(inner[1], sharex=ax, sharey=row_res[0] if row_res else None)
            row_main.append(ax)
            row_res.append(ar)
            y, e = d[f"data__{t}__{moment}"], d[f"data__{t}__err_{moment}"]
            have = np.isfinite(y) & (d[f"data__{t}__pairs"] > 0)
            with np.errstate(invalid="ignore", divide="ignore"):
                one_halo_share = d[f"model__{t}__1h__pair_density"] / d[f"model__{t}__all__pair_density"]
            for term in ("2h", "1h", "all"):
                m = np.where(valid, d[f"model__{t}__{term}__{moment}"], np.nan)
                if term == "1h":            # drawn where at least one pair in a hundred is a one-halo pair
                    m = np.where(one_halo_share >= 0.01, m, np.nan)
                ax.plot(r, m / scale, styles[term], color=colours[term], lw=widths[term], label=names[term], zorder=3 if term == "all" else 2)
            ax.errorbar(r[have], y[have] / scale, e[have] / scale, **HS.data_errorbar_style("k"), label="HOD catalogues")
            total = np.where(valid, d[f"model__{t}__all__{moment}"], np.nan)
            reach += [np.nanmin(y[have]) / scale, np.nanmax(y[have]) / scale, np.nanmin(total) / scale, np.nanmax(total) / scale]
            with np.errstate(invalid="ignore", divide="ignore"):
                ratio = 100.0 * (total / y - 1.0)
                error = 100.0 * np.abs(e / y)
            steady = have & np.isfinite(ratio) & (error < unstable)
            HS.style_residual_axis(ar, band=(-tolerance, tolerance), ylim=(-limit, limit))
            ar.plot(r[steady], ratio[steady], "-", color=colours["all"], lw=1.2, zorder=3)
            ar.errorbar(r[steady], ratio[steady], error[steady], **HS.data_errorbar_style(colours["all"], marker_size=2.6))
            ar.set_yticks((-tick, 0, tick))
            ax.set_xscale("log")
            ax.set_xlim(0.5, 155.0)
            ax.tick_params(labelbottom=False)
            ax.text(0.965, 0.06, TYPE_NAME[t], transform=ax.transAxes, ha="right", va="bottom", fontsize=NOTE)
            if i == 0:
                ax.set_title(SUITE_NAME[suite], fontsize=AXIS_LABEL, pad=8)
            if j == 0:
                ax.set_ylabel(rf"${symbol}\ [{power}{unit}]$")
                ar.set_ylabel("model/data\n" + r"$-\,1$ [\%]", fontsize=TICK_LABEL, linespacing=1.15)
            else:
                ax.tick_params(labelleft=False)
                ar.tick_params(labelleft=False)
            if i == len(SHOWN) - 1:
                ar.set_xlabel(r"$r\ [h^{-1}{\rm Mpc}]$")
            else:
                ar.tick_params(labelbottom=False)
            if handles is None:
                handles, labels = ax.get_legend_handles_labels()
            for name, lo, hi in (("0.5-1", 0.5, 1.0), ("1-3", 1.0, 3.0), ("3-5", 3.0, 5.0), ("5-20", 5.0, 20.0), ("20-60", 20.0, 60.0)):
                use = have & (r >= lo) & (r < hi) & np.isfinite(ratio)
                summary.setdefault((suite, t), {})[name] = float(np.median(np.abs(ratio[use]))) if use.any() else np.nan
        lo_y, hi_y = min(reach), max(reach)        # the range of the data and of the full model: the one-halo and two-halo
        # lines alone may leave the panel; then room for the pair type's name under the curves
        row_main[0].set_ylim(lo_y - 0.20 * (hi_y - lo_y), hi_y + 0.04 * (hi_y - lo_y))
    fig.align_ylabels()
    order_ = [labels.index(x) for x in ("HOD catalogues", names["all"], names["2h"], names["1h"])]
    fig.legend([handles[k] for k in order_], [labels[k] for k in order_], loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.925),
               columnspacing=3.0, handlelength=2.6, handletextpad=0.7, labelspacing=0.45)
    out = FIGS / f"velocity_{moment}_fiducials{SCHEMES[scheme][2]}{'_host_centre' if geometry == 'host_center' else ''}.pdf"
    HS.save_figure(fig, out)
    plt.close(fig)
    print("written", out)
    print(f"median |model / data - 1| of {moment} in per cent (bands in Mpc/h)")
    print("  suite type   " + "  ".join(f"{b:>6s}" for b in ("0.5-1", "1-3", "3-5", "5-20", "20-60")))
    for (suite, t), row in sorted(summary.items(), key=lambda kv: (list(SUITES).index(kv[0][0]), SHOWN.index(kv[0][1]))):
        print(f"  {suite:5s} {t}    " + "  ".join(f"{v:6.2f}" for v in row.values()))
    return summary


def main():
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-config")
    ap = argparse.ArgumentParser()
    ap.add_argument("--moment", choices=tuple(LABEL), default="m10")
    ap.add_argument("--host-centre", action="store_true", help="two-halo satellites at their host centres")
    ap.add_argument("--remake", action="store_true", help="compute the model and pool the catalogues again")
    ap.add_argument("--scheme", choices=tuple(SCHEMES), default="fixed",
                    help="fixed: 30 and 250 km/s for every halo; sigmah: one dispersion per halo from the emulator")
    ap.add_argument("--continuation", default=None, choices=("rule", "measured"),
                    help="haloemu's rule for the halo tables above the trained masses (default: haloemu's own, the measured one)")
    a = ap.parse_args()
    figure(a.moment, "host_center" if a.host_centre else "convolved_fourth_order", a.remake, a.scheme, a.continuation)


if __name__ == "__main__":
    main()
