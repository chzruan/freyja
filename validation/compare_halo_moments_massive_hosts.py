#!/usr/bin/env python3
"""The haloes' own velocity moments about zero in the halo tables against pairs of haloes counted in the boxes, by mass
class: the mean velocity m10, the second moment m20 and the fourth moment m40 along the separation, for pairs of a massive
class with all partners (haloes above 10^12.5).

A companion of compare_halo_pairs_massive_hosts.py (which gives the pair counts, m10 and the central c20, c02): the galaxy
model's moments about zero are sums of these over the classes, so a class whose m20 or m40 is off shows up there. Tables
with haloemu's earlier continuation above the trained masses ("rule") and with the measured one (its default), which
replaces xi and c20 only: m10, the third and the fourth moments keep the earlier rule in both.

Writes validation/halo_moments_massive_hosts.md.

  JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 nice -n 19 micromamba run -n cosemu python3 validation/compare_halo_moments_massive_hosts.py
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compare_halo_pairs_massive_hosts as C  # noqa: E402
import plot_velocity_moments as P  # noqa: E402

BANDS = (("3-5", 3.0, 5.0), ("5-10", 5.0, 10.0), ("10-20", 10.0, 20.0), ("20-60", 20.0, 60.0))
MOMENTS = ("m10", "m20", "m40")


def about_zero(moments):
    m10, c20, c30, c40 = (moments[k] for k in ("m10", "c20", "c30", "c40"))
    return {"m10": m10, "m20": c20 + m10**2, "m40": c40 + 4.0 * m10 * c30 + 6.0 * m10**2 * c20 + m10**4}


def main():
    classes = json.loads((C.MEASURED / "class_edges.json").read_text())
    lines = ["# The haloes' velocity moments about zero in the halo tables against the boxes, by mass class", "",
             "Pairs of a massive class with all partners (haloes above 10^12.5). Cells: model / simulation - 1 in per cent, both "
             "pooled over the band with the simulations' pair counts, and in brackets the difference in units of the error "
             "from leaving out one box. The first two classes lie inside the masses the halo emulators were trained on. "
             "m10: mean velocity along the separation (a negative cell is an infall that is too weak); m20, m40: second and "
             "fourth moment about zero along the separation.", ""]
    for suite in P.SUITES:
        gravity, imodel = P.SUITES[suite]
        with np.load(C.MEASURED / f"halo_pairs_{gravity}_imodel{imodel}.npz", allow_pickle=False) as f:
            z = {k: f[k] for k in f.files}
        n_r = z["r_edges"].size - 1
        for rule, text in (("rule", "the earlier rule"), (None, "the measured continuation")):
            tables = C.tables_of(suite, classes[suite]["theta"], gravity, False, rule)
            r = tables.r[:n_r]
            big_e, par_e = z["massive_edges"], z["partner_edges"]
            big, partners = C.bins_of(big_e, tables.mass_edges), np.concatenate(C.bins_of(par_e, tables.mass_edges))
            zero = about_zero(tables.moments)
            lines += [f"## {suite}, tables with {text}", "", "| massive class | moment | " + " | ".join(b[0] for b in BANDS) + " |",
                      "|---|---|" + "---|" * len(BANDS)]
            for b, bb in enumerate(big):
                pairs = z["pair_count"].astype(float)[:, b].sum(1)                  # [box, r]
                if not np.all(pairs >= 0):
                    continue
                ix = np.ix_(bb, partners)
                ok = tables.status[ix][:, :, :n_r] == C.VALID
                w = np.where(ok, tables.n_bin[bb][:, None, None] * tables.n_bin[partners][None, :, None]
                             * (1.0 + tables.xi_hh[ix][:, :, :n_r]), 0.0)
                for k in MOMENTS:
                    with np.errstate(invalid="ignore", divide="ignore"):
                        model = np.sum(w * np.where(ok, zero[k][ix][:, :, :n_r], 0.0), axis=(0, 1)) / w.sum((0, 1))
                    sums = z[f"raw_sum_{k}"].astype(float)[:, b].sum(1)              # [box, r]
                    cells = []
                    for _, lo, hi in BANDS:
                        u = (r >= lo) & (r < hi) & np.isfinite(model) & (pairs.sum(0) > 0)
                        if not u.any():
                            cells.append("-")
                            continue
                        weight = pairs.sum(0)[u]
                        sim, mod = sums.sum(0)[u].sum() / weight.sum(), np.sum(model[u] * weight) / weight.sum()
                        left = (sums.sum(0)[u].sum() - sums[:, u].sum(1)) / (weight.sum() - pairs[:, u].sum(1))
                        err = np.sqrt((left.size - 1.0) / left.size * np.sum((left - left.mean()) ** 2))
                        cells.append(f"{100.0 * (mod / sim - 1.0):+.1f} ({abs(mod - sim) / err:.1f})")
                    lines.append(f"| {C.name_of(big_e[b], big_e[b + 1])} | {k} | " + " | ".join(cells) + " |")
            lines.append("")
    out = HERE / "halo_moments_massive_hosts.md"
    out.write_text("\n".join(lines) + "\n")
    print("written", out)


if __name__ == "__main__":
    main()
