# Scripts of the figures of the earlier papers

Copied on 8 December 2026 from the folder `paper_figs/` of the old freyja repository (last commit `dab6563` of
5 August 2026; MIT licence, Copyright (c) 2024 Cheng-Zong Ruan). That repository was at this GitHub address until
December 2026, when the new package replaced it; its history is no longer on GitHub, and the author keeps a copy.
The old freyja package itself is not here: the package `freyja` of this repository is a new one with the same name.
Which paper and which figure number each script belongs to is not written down in the old repository; it should be
added here.

The files are unchanged, with one exception. `halo_beta_normalized_plots.py` and `halo_vm_plots.py` are the versions
of 26 June 2026 (commit `7875d94`), not the rewritten ones of 5 August 2026 (commits `e566f68`, `dab6563`): the
rewritten scripts read data files with other contents, which were never stored, and stop on the stored ones; the
earlier versions read the stored files and make the stored figures. The rewritten versions are in the author's copy
of the old repository.

## What runs today (checked on 8 December 2026, from this folder, with the stored data only)

| script | figure | runs | needs |
|---|---|---|---|
| `bias_tinker_extrapolation.py` | `figs/bias_tinker_ext.pdf` | yes; same as the stored figure | colossus, h5py; `data/xi_hh_fiducial_bias_data_z0.25.hdf5` |
| `plot_xiS024.py` | `figs/xiS024_z0.25.pdf` | yes; same as the stored figure | h5py; `data/xiSgcs_GR_LOWZ_z0.25.hdf5`, `data/theory_xiSgcs_GR_LOWZ_z0.25.hdf5` |
| `cosmo_params.py` | `figs/cosmoparams_fR.pdf` (no stored copy) | yes | pandas, seaborn; `wide_sample_first_64.txt` |
| `halo_beta_normalized_plots.py` | `figs/halo_beta_normalized_fixed_imodel_m2scan.pdf`, `..._fixed_masses_cosmoscan.pdf` | yes; the curves are those of the stored figures, the label of one vertical axis differs | `data/halo_beta_normalized_*.npz` |
| `halo_vm_plots.py` | `figs/halo_vm_m10_m10_fixed_imodel_m2scan.pdf`, `..._fixed_masses_cosmoscan.pdf` (m10 by default; data for eight moments are stored) | yes | `data/halo_vm_<moment>_*.npz` |
| `halo_beta_normalized_data.py`, `halo_vm_data.py` | make the `.npz` files above | no | the old freyja package and its trained emulators; measurements on COSMA (one path is written into `halo_vm_data.py`) |
| `hmf_gp.py` | `figs/cHMF_comparison_z0.25.pdf` (stored) | no | the old freyja package |
| `matter_pk_emulator.py` | `figs/matter_pk_emulator_test.pdf` (stored) | no | the old freyja package |
| `build_xi_hh_data.py`, `plot_xi_hh_massrange.py` | `xi_hh_massrange_data_vs_emulator.pdf` (no stored copy) | no | the data file `xi_hh_massrange_data.npz` was never stored; building it needs halocat and an emulator that haloemu no longer holds (its git tag `v0.2.0` does) |

Run a script from this folder, for example `python3 plot_xiS024.py`. The scripts write their figures into `figs/`,
over the stored copies.
