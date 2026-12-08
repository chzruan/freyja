#!/usr/bin/env python3
"""Figure: what the options of the velocity scheme do to the pairwise velocity dispersion of central-satellite and
satellite-satellite pairs (model only, LCDM fiducial, the HOD of the catalogues).

  earlier scheme   30 km/s for every central, 250 km/s for every satellite;
  base             one dispersion sigma_h per halo from the emulator of the halo dispersion, centrals 0.14 sigma_h,
                   satellites 0.9 sigma_h;
  A                base, with the satellites' dispersion following the Jeans shape of their halo against radius;
  B                base, with alpha_s = 0.9 + 0.1 log10(M / 10^13.5);
  A + C            A, with satellites of concentration eta times the halo's (eta = 0.5 and 2).

Drawn: the root of c20 (the dispersion of the velocity difference along the separation) of all pairs of the type, one-halo
and two-halo together, and its ratio to the base scheme. These are the model's curves, not a comparison; the comparison
with the catalogues of A, B and C is validation/compare_with_option_catalogues.py. The satellite concentration needs an annyun whose NFWProfile has ``concentration_bias``.

  JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 nice -n 19 micromamba run -n cosemu python3 validation/plot_velocity_options.py
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import halobias_paths  # noqa: E402

FIGS = HERE / "figs"
RECORD = halobias_paths.analysis() / "hod_velocity_corner_rule_20261129_v1" / "fourth" / "data"
HOD = dict(logMcut=13.2, logM1=13.9, alpha=1.0, sigma=0.2, kappa=1.0)
TYPE_NAME = {"cs": "central-satellite", "ss": "satellite-satellite"}


def curves():
    import haloemu
    import freyja
    from freyja import emulators
    reg = haloemu.get_registry()
    theta = json.loads(str(np.load(RECORD / "halomodel_LCDM.npz", allow_pickle=True)["record_json"]))["theta"]
    tables = emulators.halo_tables(theta, gravity="LCDM", redshift=0.25, logm_min=12.5, pair_density="shell", registry=reg)
    hod = freyja.ZhengHOD(**HOD)
    bias = lambda **kw: emulators.velocity_bias(theta, gravity="LCDM", registry=reg, **kw)            # noqa: E731
    models = {"earlier scheme (30, 250 km/s)": freyja.GalaxyModel(tables, hod),
              "base: one dispersion per halo": freyja.GalaxyModel(tables, hod, velocity_bias=bias()),
              "A: Jeans shape against radius": freyja.GalaxyModel(tables, hod, velocity_bias=bias(), radial_shape="jeans"),
              r"B: $\alpha_{\rm s}$ rising 0.1 per dex": freyja.GalaxyModel(
                  tables, hod, velocity_bias=bias(alpha_s=lambda m: 0.9 + 0.1 * (np.asarray(m, float) - 13.5)))}
    try:
        for eta in (0.5, 2.0):
            profile = freyja.NFWProfile("duffy08", "200m", concentration_bias=eta)
            models[rf"A + C: $\eta = {eta:g}$"] = freyja.GalaxyModel(tables, hod, velocity_bias=bias(), radial_shape="jeans",
                                                                      profile=profile)
    except TypeError:
        print("this annyun has no NFWProfile(concentration_bias=...): the curves with eta are left out")
    out = {}
    for name, model in models.items():
        res = model.real_space()
        out[name] = {t: {"c20": np.where(res.valid, res.velocity(t)["c20"], np.nan),
                         "share": res.pair_density(t, "1h") / res.pair_density(t)} for t in TYPE_NAME}
    return tables.r, out


def main():
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-config")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import house_style as HS
    HS.use_house_style(usetex=True)
    r, data = curves()
    base = "base: one dispersion per halo"
    colours = dict(zip(data, ("0.55", "k", HS.PALETTE[0], HS.PALETTE[2], HS.PALETTE[3], HS.PALETTE[1])))
    styles = dict(zip(data, (":", "-", "-", "--", "-.", "-.")))
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 6.6), sharex=True, gridspec_kw={"height_ratios": (3.0, 1.4), "hspace": 0.0,
                                                                                  "wspace": 0.22})
    use = (r >= 0.5) & (r <= 8.0)
    print("root of c20 [km/s] at r =", np.round(r[use][::3], 2))
    for j, t in enumerate(TYPE_NAME):
        top, low = axes[0, j], axes[1, j]
        for name, d in data.items():
            top.plot(r[use], np.sqrt(d[t]["c20"][use]), styles[name], color=colours[name], lw=1.8, label=name)
            if name != "earlier scheme (30, 250 km/s)":
                low.plot(r[use], 100.0 * (np.sqrt(d[t]["c20"][use] / data[base][t]["c20"][use]) - 1.0), styles[name],
                         color=colours[name], lw=1.6)
            print(f"  {t} {name:40s}", np.round(np.sqrt(d[t]["c20"][use][::3]), 0))
        print(f"  {t} share of one-halo pairs (base)             ", np.round(data[base][t]["share"][use][::3], 2))
        top.set_xscale("log")
        top.set_ylabel(r"$\sqrt{c_{20}}\ [{\rm km\,s^{-1}}]$")
        top.text(0.04, 0.92, TYPE_NAME[t], transform=top.transAxes, va="top")
        low.axhline(0.0, color="k", lw=0.8)
        low.set_ylim(-14.0, 14.0)
        low.set_ylabel(r"to base [\%]")
        low.set_xlabel(r"$r\ [h^{-1}{\rm Mpc}]$")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=11.0, bbox_to_anchor=(0.5, 1.0), columnspacing=2.0)
    fig.subplots_adjust(top=0.86, left=0.08, right=0.985, bottom=0.1)
    FIGS.mkdir(exist_ok=True)
    out = FIGS / "velocity_options_preview.pdf"
    fig.savefig(out)
    print("written", out)


if __name__ == "__main__":
    main()
