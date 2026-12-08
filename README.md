<p align="center">
  <img src="freyja_logo.png" alt="freyja logo" width="260">
</p>

# freyja

Galaxy clustering in redshift space from halo statistics, an HOD and the halo
streaming model.

Given the statistics of dark-matter haloes (their abundance, their correlation
function and the moments of their pairwise velocities, in bins of halo mass)
and a halo occupation distribution (HOD), freyja returns the number densities
of the galaxies, and the correlation function and pairwise velocity moments of
every type of galaxy pair. The halo statistics come from the emulators of
[haloemu](https://github.com/chzruan/haloemu) or from your own measurements.

## What is here

| part | state |
|---|---|
| the galaxy model in real space: number densities, correlation function by pair type | here |
| pairwise velocity moments of first to fourth order, about zero or central, one-halo and two-halo terms apart | here |
| galaxy velocities from one velocity dispersion per halo, with three options for the satellites | here |
| the streaming model (redshift space), the likelihood and the samplers | not here yet |

The scripts of the figures of the earlier papers, with their stored data, are
in `paper_figs/` (see `paper_figs/README.md` for which of them still run).

## Install

```bash
pip install -e .          # from the folder of this repository
```

Needs numpy, scipy, astropy and [annyun](https://github.com/chzruan/annyun);
`freyja.emulators` also needs haloemu and its emulator files.

## Quick start

```python
import freyja
from freyja import emulators            # loads haloemu and its emulators; only this module does

# 1. halo statistics in mass bins, here from the released emulators
#    (12-15 s for the first cosmology of a session, 8-11 s for each further one)
halos = emulators.halo_tables({"Omega_m": 0.3089, "h": 0.6774, "n_s": 0.9667, "S_8": 0.827914,
                               "logf_R0": -5.0}, gravity="fRn1", redshift=0.25)
halos.save("halos_F5.npz")              # freyja.HaloTables.load reads it back, without the emulators

# 2. an HOD and the galaxies' own velocity dispersions (km/s per component)
hod = freyja.ZhengHOD(logMcut=13.2, logM1=13.9, alpha=1.0, sigma=0.2)
model = freyja.GalaxyModel(halos, hod, sigma_c=30.0, sigma_s=250.0)      # 1 s for the first HOD, 0.07 s for the next

# 3. results
model.n_c, model.n_s, model.n_g         # (Mpc/h)^-3
res = model.real_space()
res.r, res.valid                        # separations of the tables, and where the model has values
res.xi("gg")                            # correlation function of all galaxies
res.xi("cs"), res.xi("ss", "1h")        # of a pair type; of its one-halo ("1h") or two-halo ("2h") pairs
res.xi_parts()                          # 1h_cs, 1h_ss, 2h_cc, 2h_cs, 2h_ss: they add up to xi_gg
res.velocity("gg")                      # m10, c20, c02, c30, c12, c40, c22, c04 in (km/s)^n
res.velocity("cc", "2h")
res.flags, res.left_out                 # what contributed nothing, if anything (see below)
```

Pair types: `cc` central-central, `cs` central-satellite (both orders
together), `ss` satellite-satellite, `gg` all galaxies. Velocities: `m10` is
the mean radial velocity of a pair (infall is negative), `c20` and `c02` the
dispersions along and across the separation (one component across), the rest
are central moments.

**Your own HOD.** Any subclass of `freyja.HOD` (it is `annyun.HOD`) with
`N_c(logM)` and `N_s(logM)`; override `NcNs` and `NsNs_minus_1` if satellites
are not Poisson or do not need a central. `sigma_c` and `sigma_s` may be
functions of log10 M.

**Halo statistics from simulations.** `freyja.HaloTables.from_mass_bins` takes
statistics measured in mass bins (abundances, n(>M), xi_hh and the velocity
moments of every pair of bins); `freyja.HaloTables.from_thresholds` takes
statistics of samples above mass thresholds and converts them to mass bins.
No code that measures them in a simulation is here yet.

## Pairwise velocity moments

```python
halos = emulators.halo_tables(cosmology, gravity="fRn1", logm_min=12.6, pair_density="shell")
model = freyja.GalaxyModel(halos, hod, profile_geometry="convolved_fourth_order")
res = model.real_space()
res.velocity("gg")                      # m10 and the central moments c20, c02, c30, c12, c40, c22, c04
res.velocity("gg", about_zero=True)     # m10, m20, m02, m30, m12, m40, m22, m04
res.velocity("cs", "1h")                # one-halo pairs only: analytic
res.velocity("cs", "2h")                # two-halo pairs only: from the halo tables
```

- **One-halo terms** are analytic: the satellite profile for central-satellite
  pairs, the profile convolved with itself for satellite-satellite pairs, and
  Gaussian relative velocities. For NFW the convolution is written out in
  closed form (default). The usual route, the Fourier transform of
  u(k | M)^2 by a fast (FFTLog) transform, is there as
  `one_halo_convolution="fourier"`: it serves any `annyun.Profile`, and
  agrees with the closed form to 4e-5.
- **Two-halo terms** come from the halo tables (emulators or measurements):
  xi_hh and the eight halo moments of every pair of mass bins, weighted with
  the HOD; each galaxy adds its own Gaussian velocity.
- **Satellites in the two-halo term** sit at their host centres by default
  (`profile_geometry="host_center"`, as in the recovery tests). With
  `"convolved_fourth_order"` annyun places them in their halos: the pair of
  hosts is read at its own separation and the velocities are turned into the
  direction of the galaxy pair. This matters inside a few Mpc/h
  (`validation/README.md`, section 1).
- **`pair_density="shell"`** weights with 1 + xi_hh averaged over each shell,
  which is what pair counts in shells measure; the default `"point"` is for
  integrals over separation (the streaming model).

Cost per HOD: 1.0-1.2 s with the satellites at their host centres (first HOD
of a session), 5.5 s with the satellites at their places in the halo for all
hosts, 1.4 s for hosts below 10^14.

## One velocity dispersion per halo

```python
bias = emulators.velocity_bias(cosmology, gravity="fRn1", alpha_c=0.14, alpha_s=0.9)
model = freyja.GalaxyModel(halos, hod, velocity_bias=bias)        # instead of sigma_c, sigma_s
```

- **The scheme.** Each halo has one dispersion sigma_h, lognormal about the
  median of the released emulator `halo_dispersion` with its scatter; the
  central moves about the halo with alpha_c sigma_h and the satellites with
  alpha_s sigma_h per component. alpha_c and alpha_s are free (numbers or
  functions of log10 M; defaults 0.14 and 0.9). `bias` is an
  `annyun.HaloDispersionVelocityBias`, the object that also draws the
  velocities of mock galaxies in `annyun.populate_hod`.
- **In the model.** The second moments use alpha^2 <sigma_h^2> at each host
  mass. The fourth moments of the one-halo pairs also carry
  <sigma_h^4> / <sigma_h^2>^2. For the two-halo pairs each galaxy's own
  velocity is a Gaussian with the mean variance of its host mass; the same
  factor on each galaxy's own fourth moment (0.6 to 0.9 per cent of that part
  for the scatter of 0.040 to 0.048 at the satellites' host masses, about 0.1
  per cent of the whole fourth moment at a few Mpc/h) is not included.
- **Masses.** The emulator covers 10^12.4 to 10^15 and is continued to
  10^15.45; the value is held outside. The dispersions are those of the
  training simulations.

Three options for the satellites:

- `GalaxyModel(..., radial_shape="jeans")`: a satellite's dispersion is
  alpha_s sigma_h times the Jeans shape of its halo at its distance from the
  centre (`annyun.jeans`: isotropic orbits, unit mean square over the halo's
  satellites). Central-satellite pairs read the shape at their separation;
  satellite pairs need convolutions of the profile weighted with the shape
  (`freyja.one_halo.jeans_pair_factors`, by direct integration, checked
  against quadrature to 5e-4, and against three million random pairs). Only
  the one-halo pairs change: in the two-halo pairs each satellite keeps a
  Gaussian velocity with the mean variance, which leaves out the factor
  <S^4> on its own fourth moment (1.01 to 1.08 for concentrations 4 to 15)
  and, with satellites placed in their halos, the link between a satellite's
  place and its dispersion.
- A profile with `concentration_bias` (satellites of eta times the halo's
  concentration; needs an annyun that has it): the profile and its
  convolution use the satellites' concentration, the Jeans shape the halo's.
- alpha_s as a function of host mass: pass a function to
  `emulators.velocity_bias`.
- `validation/plot_velocity_options.py` draws what each option does to the
  pair dispersions of the model (`validation/figs/velocity_options_preview.pdf`).

A model built with `velocity_bias` holds functions and cannot be sent to
worker processes as it is; build it inside each worker.

## What is computed, and by whom

| part | how |
|---|---|
| halo tables | `freyja/emulators.py`: haloemu's `hmf`, `xi_hh_nbar_pt` and `vel_nbar_pt_m40_m22_m04` for density-threshold samples, converted to 0.05-dex mass bins from 10^12.5 with no upper mass cut (`freyja/halo_tables.py`) |
| number densities, two-halo pairs | [annyun](https://github.com/chzruan/annyun) (`BinnedHaloModel`): the HOD averaged over each mass bin with the mass function, times the tables of each pair of bins; satellites at their host centres by default |
| one-halo pairs | closed forms, `freyja/one_halo.py`: the NFW profile for central-satellite pairs, the NFW profile convolved with itself (written out, no numerical integral) for satellite-satellite pairs, Gaussian relative velocities; summed over 0.005-dex mass cells |
| totals | annyun's algebra: pair densities and moment sums are added, then normalised |

freyja replaces one internal method of annyun (`BinnedHaloModel._one_halo_channels`)
to put the closed forms in the place of annyun's numerical one-halo term. If
annyun renames it, `import freyja` stops with a message.

## How well it agrees with simulations

The model was compared with mock galaxy catalogues made in 95 simulation boxes
of each of three models (LCDM and the f(R) models F5 and F6) at z = 0.25, and
its halo tables with pairs of haloes counted in the same boxes. The full
record, with every table, is `validation/README.md`. In short (median of
|model / catalogue - 1| over the shells of a band, in per cent):

| quantity | 1-3 Mpc/h | 3-5 | 5-20 | 20-60 |
|---|---|---|---|---|
| pair counts of all galaxies (F5) | 0.89 | 0.19 | 0.31 | 0.28 |
| mean pair velocity m10 (three models) | 0.6-1.0 | 0.4-0.8 | 0.2-0.3 | 0.3-0.6 |
| dispersion along the separation c20 | 0.3-0.6 | 0.5-0.7 | 0.1-0.5 | 0.04-0.2 |
| third moment m30 | 1.4-1.5 | 0.5-1.7 | 0.2-0.4 | 0.4-0.5 |
| fourth moment m40 | 1.1-1.6 | 0.7-1.3 | 0.4-0.7 | 0.2-0.5 |

Inside 1 Mpc/h the mean velocity is off by 4 to 5 per cent and the third
moment by 3 to 7. These numbers are for all galaxy pairs, hosts of all
masses, satellites at their places in the halo and fixed velocity dispersions
of the galaxies; they do not include the errors of the emulators at
cosmologies other than the three tested.

With one velocity dispersion per halo the satellite-satellite pairs agree
with the catalogues within three standard errors at all separations. The
dispersions of central-satellite pairs came out 0.3 to 2.3 per cent high at
1-20 Mpc/h. The cause was the halo tables for haloes above the masses the
emulators were trained on (about 10^14.4): with haloemu's measured
continuation, which `halo_tables` now takes by default, the tables agree
with pairs of haloes counted in the boxes within 5 per cent from 3 Mpc/h in
every mass class, and the part of the excess that comes from the pair counts
falls from 0.9-2.4 per cent to 0.3 or less at 3-10 Mpc/h. The comparison of the
velocity moments with the new tables shows the even moments low at 5-20
Mpc/h (see Limits).

## Limits

- The emulators give halo statistics at z = 0.25 only, for hosts from 10^12.5; an
  HOD that puts galaxies in lighter halos loses them without a message
  (read `model.occupation_at_floor`; it should be much smaller than one).
- `import freyja` loads JAX (through annyun) and tells it to run on the CPU
  unless the environment variable `JAX_PLATFORMS` is already set.
- The tables start at 0.53 Mpc/h and end at 150.6 Mpc/h.
- Above the trained mass range (haloes above about 10^14.4) the tables use
  the emulators' continuation: a measured one for xi and c20 (tested from
  3 Mpc/h, for samples up to haloes above 10^15 and 0.25 <= Omega_m <= 0.35; pairs of two
  such haloes come out 10 to 17 per cent low in xi), an older rule for the
  mean infall and the other moments (tested to 10^14.6 only); and one open
  bin up to 10^15.48. `continuation="rule"` in `halo_tables` gives the older
  rule for all quantities.
- The fourth moments of galaxy pairs about zero come out 2 to 5 per cent low
  at 5-20 Mpc/h, and the second moments 0.4 to 1.4 per cent low: the halo
  tables' fourth moment of haloes above 10^14.85 is 3 to 18 per cent low, and
  the infall around these haloes 2 to 9 per cent too weak in LCDM and F5
  (`validation/README.md`, section 2). This is left as it is.
- Mass edges below the densest trained sample continue the tables along
  straight lines in the logarithm of the number density
  (`dense_end="extrapolate"`); `halo_tables` warns when that reaches beyond
  0.1 dex. `dense_end="hold"` reads the densest sample instead.
- The closed forms are for the truncated NFW profile.
- The model's galaxy correlation function is 0.5-1 per cent low below
  3 Mpc/h against the HOD catalogues.

## What contributes nothing

Both cases are reported: a note in `res.flags`, and in `res.left_out` the
share of all galaxy pairs concerned at each separation.

**Cells of the halo tables without a value.** A pair of mass bins without a
value at a separation is left out of the two-halo sums there
(`cells-without-value-left-out`; `res.left_out["no_value_bound"]` is annyun's
upper bound on the share of pairs lost). The emulator tables had no such cell
in any case run; tables made from simulation measurements may have them.

**Pairs with a negative variance.** Where the two-halo pairs of one type (cc,
cs, sc or ss) come out, at a separation, with a negative c20, c02, c40, c22
or c04, those pairs are left out there: from that pair type and from all
galaxies (`pairs-with-negative-variance-left-out`;
`res.left_out["negative_variance"]`; what was left out is listed in
`res.record["negative_variance_left_out"]`). The rule is applied to the
summed pair type and not to the cells of the halo tables, whose noise cancels
in the sums. Side effect to keep in mind: for a given cosmology the rule
switches on and off with the HOD, so xi_gg at one small separation can jump
by up to about 1.6 per cent between neighbouring HODs.

**An HOD the model cannot represent** stops with `freyja.HODNotRealisable`
(a `ValueError`). With the default pair moments a halo with a satellite must
have a central, which a wide central step cannot give at high mass (with
logMcut 13.2, logM1 13.9, alpha 1: sigma 0.40 is accepted, 0.45 is not). A
likelihood should treat the error as a point outside the prior. An HOD with
other statistics overrides `NcNs` and `NsNs_minus_1`.

## Tests

```bash
python -m pytest -q tests        # 36 tests on made-up tables, about 20 s
```

The scripts in `validation/` compare the model with mock catalogues and with
measurements in simulation boxes that are not public. They find that data
folder from the place haloemu is installed from, or from the environment
variable `HALOBIAS_ANALYSIS` (`validation/halobias_paths.py`); without the
data they stop with a message. The package and its tests do not need them.

## Licence

MIT (`LICENSE`).
