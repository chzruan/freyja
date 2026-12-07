#!/usr/bin/env python3
"""Where does the model differ from the catalogues with one dispersion per halo: in the haloes' velocities, or in the
galaxies' own velocities averaged over the pairs?

The catalogues of the two velocity schemes (fixed 30 and 250 km/s; one dispersion sigma_h per halo) have the same
galaxies at the same places in the same haloes for hosts from 10^12.6 (the new ones add about 40 centrals per box in
hosts of 10^12.4-12.6). The second moment about zero of a pair type is the haloes' part plus the mean over the pairs of
the two galaxies' own variances, so

    own(r) = m20_new(r) - m20_old(r) + own_old,      own_old = 30^2 + 250^2 (central-satellite), 2 * 250^2 (satellite pairs)

is the pair-weighted mean of the own variance in the new scheme, with the haloes' part removed exactly in the catalogues
(same haloes) and in the model (same halo tables; the earlier model starts at 10^12.6, the new one at 10^12.5). A
difference between model and catalogues in ``own`` is a difference in how the pairs at that separation are spread over
host masses, since the own variance of a galaxy depends on nothing else. The same is done across the separation (m02).

Also written: the model's pair counts against the catalogues' (both schemes).

Reads the stored arrays of validation/plot_velocity_moments.py (both schemes, convolved geometry) and the catalogues'
box files; writes validation/own_variance_test.md.

  JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 nice -n 19 micromamba run -n cosemu python3 validation/own_variance_test.py
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import plot_velocity_moments as P  # noqa: E402

BANDS = (("0.5-1", 0.5, 1.0), ("1-3", 1.0, 3.0), ("3-5", 3.0, 5.0), ("5-10", 5.0, 10.0), ("10-20", 10.0, 20.0))
OWN_OLD = {"cs": 30.0**2 + 250.0**2, "ss": 2.0 * 250.0**2}
TYPE_NAME = {"cc": "central-central", "cs": "central-satellite", "ss": "satellite-satellite"}
GEOMETRY = "convolved_fourth_order"
BOX = 1024.0


def boxes(scheme, gravity, imodel):
    z = np.load(P.SCHEMES[scheme][0] / f"boxes_{gravity}_imodel{imodel}.npz", allow_pickle=True)
    assert list(z["ibox"]) == list(range(6, 101))
    return z


def own_of_catalogues(new, old, t, k):
    """own(r) pooled over the boxes, and its error from leaving out one box of both sets at a time."""
    n1, n0 = new[f"{t}__pair_count"].astype(float), old[f"{t}__pair_count"].astype(float)
    s1, s0 = new[f"{t}__raw_sum_{k}"].astype(float), old[f"{t}__raw_sum_{k}"].astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        pooled = s1.sum(0) / n1.sum(0) - s0.sum(0) / n0.sum(0) + OWN_OLD[t]
        left = (s1.sum(0) - s1) / (n1.sum(0) - n1) - (s0.sum(0) - s0) / (n0.sum(0) - n0) + OWN_OLD[t]
    nb = n1.shape[0]
    return pooled, np.sqrt((nb - 1.0) / nb * np.sum((left - left.mean(0)) ** 2, axis=0))


def main():
    lines = ["# The galaxies' own variance over the pairs: model against catalogues", "",
             "own(r) = m20_new - m20_old + own_old (and the same with m02): the mean over the pairs at separation r of the two "
             "galaxies' own variances in the scheme with one dispersion per halo; the haloes' velocities cancel. Cells: "
             "median over the shells of the band of model / catalogue - 1 in per cent (with its sign), then in brackets the "
             "rms of (model - catalogue) / error. Errors: leaving out one box (of both catalogue sets together). "
             "Pair counts: model / catalogue - 1 in per cent, summed over the band; the counting error of the catalogues "
             "is below 0.1 per cent beyond 1 Mpc/h.", ""]
    for suite, (gravity, imodel) in P.SUITES.items():
        d_new, d_old = P.load(suite, GEOMETRY, False, "sigmah"), P.load(suite, GEOMETRY, False, "fixed")
        z_new, z_old = boxes("sigmah", gravity, imodel), boxes("fixed", gravity, imodel)
        r, edges = d_new["r"], d_new["r_edges"]
        valid = d_new["valid"].astype(bool) & d_old["valid"].astype(bool)
        shell = 4.0 / 3.0 * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
        lines += [f"## {suite}", ""]
        lines += ["| pairs | quantity | " + " | ".join(b[0] for b in BANDS) + " |", "|---|---|" + "---|" * len(BANDS)]
        for t in ("cs", "ss"):
            for k, name in (("m20", "own variance along"), ("m02", "own variance across")):
                cat, err = own_of_catalogues(z_new, z_old, t, k)
                model = d_new[f"model__{t}__all__{k}"] - d_old[f"model__{t}__all__{k}"] + OWN_OLD[t]
                cells = []
                for _, lo, hi in BANDS:
                    use = valid & (r >= lo) & (r < hi) & np.isfinite(cat) & (err > 0)
                    if not use.any():
                        cells.append("-")
                        continue
                    ratio, pull = model[use] / cat[use] - 1.0, (model[use] - cat[use]) / err[use]
                    cells.append(f"{100.0 * np.median(ratio):+.2f} ({np.sqrt(np.mean(pull**2)):.1f})")
                lines.append(f"| {TYPE_NAME[t]} | {name} | " + " | ".join(cells) + " |")
            # the mean own variance of the catalogue's pairs, for scale
            cat, _ = own_of_catalogues(z_new, z_old, t, "m20")
            cells = []
            for _, lo, hi in BANDS:
                use = valid & (r >= lo) & (r < hi) & np.isfinite(cat)
                cells.append(f"{np.sqrt(np.median(cat[use])):.0f}" if use.any() else "-")
            lines.append(f"| {TYPE_NAME[t]} | root of the catalogues' own variance [km/s] | " + " | ".join(cells) + " |")
        for scheme, d, z in (("one dispersion per halo", d_new, z_new), ("fixed dispersions", d_old, z_old)):
            for t in ("cc", "cs", "ss"):
                counted = z[f"{t}__pair_count"].astype(float)
                expected = counted.shape[0] * BOX**3 * d[f"model__{t}__all__pair_density"] * shell / 2.0
                cells = []
                for _, lo, hi in BANDS:
                    use = d["valid"].astype(bool) & (r >= lo) & (r < hi)
                    cells.append(f"{100.0 * (expected[use].sum() / counted.sum(0)[use].sum() - 1.0):+.2f}" if use.any() else "-")
                lines.append(f"| {TYPE_NAME[t]} | pair counts, {scheme} | " + " | ".join(cells) + " |")
        lines.append("")
    out = HERE / "own_variance_test.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("written", out)


if __name__ == "__main__":
    main()
