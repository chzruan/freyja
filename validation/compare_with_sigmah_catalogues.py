#!/usr/bin/env python3
"""freyja's galaxy pairwise-velocity moments against the HOD catalogues with one velocity dispersion per halo.

  catalogues  halobias analysis/hod_velocity_sigmah_catalogues_20261206_v1 (boxes 6-100 of LCDM, F5, F6): every halo has one
              dispersion sigma_h drawn from the emulator of the halo dispersion; centrals move with 0.14 sigma_h, satellites
              with 0.9 sigma_h; all hosts from 10^12.4;
  model       freyja.emulators.halo_tables(..., logm_min=12.5, pair_density="shell") and
              freyja.GalaxyModel(..., velocity_bias=freyja.emulators.velocity_bias(...)) with the catalogues' HOD.

Uses the arrays that validation/plot_velocity_moments.py --scheme sigmah computes and keeps (validation/data/); they are
computed here if they are missing. Writes validation/sigmah_comparison[_host_centre].md: for every pair type and moment,
the median of model / catalogue - 1 in per cent with its sign, the median of its size, and the rms of
(model - catalogue) / error in bands of separation, and the share of one-halo pairs in each band. The catalogue's errors
come from leaving out one box at a time; the emulators' own errors are not in them. For a model without any error the
median size would be 0.67 times the catalogue's relative error.

  JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 nice -n 19 micromamba run -n cosemu python3 validation/compare_with_sigmah_catalogues.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import plot_velocity_moments as P  # noqa: E402

BANDS = (("0.5-1", 0.5, 1.0), ("1-3", 1.0, 3.0), ("3-5", 3.0, 5.0), ("5-20", 5.0, 20.0), ("20-60", 20.0, 60.0),
         ("60-120", 60.0, 120.0))
TYPES = ("cc", "cs", "ss")
MOMENTS = ("m10", "c20", "c02", "m30", "m12", "c30", "c12", "m40", "m22", "m04", "c40", "c22", "c04")
TYPE_NAME = {"cc": "central-central", "cs": "central-satellite", "ss": "satellite-satellite"}


def band_numbers(d, t, k):
    """Per band: median of model / data - 1 and of its size [per cent], rms of (model - data) / error, number of shells."""
    r, valid = d["r"], d["valid"].astype(bool)
    y, e = d[f"data__{t}__{k}"], d[f"data__{t}__err_{k}"]
    m = np.where(valid, d[f"model__{t}__all__{k}"], np.nan)
    have = np.isfinite(y) & np.isfinite(m) & (d[f"data__{t}__pairs"] > 0) & (e > 0)
    out = []
    for _, lo, hi in BANDS:
        use = have & (r >= lo) & (r < hi)
        if not use.any():
            out.append((np.nan, np.nan, np.nan, 0))
            continue
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = m[use] / y[use] - 1.0
            pull = (m[use] - y[use]) / e[use]
        out.append((100.0 * float(np.median(ratio)), 100.0 * float(np.median(np.abs(ratio))),
                    float(np.sqrt(np.mean(pull**2))), int(use.sum())))
    return out


def one_halo_share(d, t):
    r = d["r"]
    with np.errstate(invalid="ignore", divide="ignore"):
        share = d[f"model__{t}__1h__pair_density"] / d[f"model__{t}__all__pair_density"]
    return [float(np.nanmean(share[(r >= lo) & (r < hi)])) for _, lo, hi in BANDS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host-centre", action="store_true", help="two-halo satellites at their host centres")
    ap.add_argument("--remake", action="store_true")
    a = ap.parse_args()
    geometry = "host_center" if a.host_centre else "convolved_fourth_order"
    lines = ["# freyja against the catalogues with one velocity dispersion per halo", "",
             f"Two-halo satellites: {'at their host centres' if a.host_centre else 'at their places in the halo'}. "
             "Catalogues: boxes 6-100, errors by leaving out one box. Each cell: median of model / catalogue - 1 in per "
             "cent with its sign, then the median of its size, then in brackets the rms of (model - catalogue) / error. "
             "The central third moments c30 and c12 are small differences of the moments about zero and change sign near "
             "3 Mpc/h (central-satellite): their ratios are large there.", ""]
    for suite in P.SUITES:
        d = P.load(suite, geometry, a.remake, "sigmah")
        lines += [f"## {suite}", "", f"Model: n_c = {float(d['n_c']):.5e}, n_s = {float(d['n_s']):.5e} (Mpc/h)^-3; flags {str(d['flags'])}.", ""]
        for t in TYPES:
            share = one_halo_share(d, t)
            lines += [f"### {TYPE_NAME[t]}", "", "| moment | " + " | ".join(b[0] for b in BANDS) + " |", "|---|" + "---|" * len(BANDS),
                      "| share of one-halo pairs | " + " | ".join(f"{s:.2f}" for s in share) + " |"]
            for k in MOMENTS:
                cells = [("-" if n == 0 else f"{signed:+.2f}, {med:.2f} ({rms:.1f})") for signed, med, rms, n in band_numbers(d, t, k)]
                lines.append(f"| {k} | " + " | ".join(cells) + " |")
            lines.append("")
    out = HERE / f"sigmah_comparison{'_host_centre' if a.host_centre else ''}.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("written", out)


if __name__ == "__main__":
    main()
