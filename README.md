<p align="center">
  <img src="freyja_logo.png" alt="freyja logo" width="260">
</p>

# freyja

Galaxy clustering in redshift space from halo statistics, an HOD and the halo
streaming model. This repository restarts freyja on the pipeline of the
redshift-space f(R) recovery tests of 2026-11-29 (halobias,
`analysis/fr_recovery_rsd_fullmass_20261129_v1`). The pipeline is moved here
step by step.

**Step 1 (2026-12-04): the galaxy model in real space.** Given halo statistics
and an HOD, freyja returns the number densities of the galaxies, and the
correlation function and pairwise velocity moments of every galaxy pair type.

**Step 2 (2026-12-05): the galaxy velocity moments of the galaxy velocity
tests.** The moments of first to fourth order, about zero or central, with
the one-halo and two-halo terms apart, with the two-halo satellites at their
host centres or at their places in the halo, and for pair counts in shells;
checked against the tests' stored model and against the HOD catalogues
(section "Pairwise velocity moments" below).

**The velocity scheme with one dispersion per halo (2026-12-06/07, branch
`halo-dispersion-velocity-bias`).** Every halo has one internal velocity
dispersion, drawn about a median from the emulator of the halo dispersion;
its central moves with alpha_c and its satellites with alpha_s times it
(`velocity_bias=`). Compared with catalogues made with this scheme (section
"One velocity dispersion per halo" below). Three options are written and
compared with catalogues too: the satellites' dispersion against their
distance from the halo centre (`radial_shape="jeans"`), alpha_s as a function
of host mass, and satellites more or less concentrated than their halo.

The streaming model, the likelihood and the samplers are not here yet.

The scripts of the figures of the earlier papers, with their stored data,
are in `paper_figs/` (copied from the old freyja repository; see
`paper_figs/README.md` for which of them still run).

## Use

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

## Pairwise velocity moments (step 2)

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
  direction of the galaxy pair. This matters inside a few Mpc/h (table below).
- **`pair_density="shell"`** weights with 1 + xi_hh averaged over each shell,
  which is what pair counts in shells measure; the default `"point"` is for
  integrals over separation (the streaming model).

Checked with `validation/compare_with_velocity_tests.py` (2026-12-05) against
the galaxy velocity tests of halobias
(`analysis/hod_velocity_corner_rule_20261129_v1/fourth`) and their HOD
catalogues (boxes 6-100), for LCDM, F5 and F6, all hosts from 10^12.6 and
hosts below 10^14:

| freyja against the tests' stored model, largest difference over ten moments (m10, c20, c02, m30, m12, m40, m22, m04, c40, c22) and all shells | all hosts | hosts below 10^14 |
|---|---|---|
| central-central (two-halo only), satellites at host centres | 6e-9 to 4e-8 | 6e-9 to 4e-8 |
| satellite-satellite, satellites at host centres | 3e-5 | 3e-5 |
| central-satellite, satellites at host centres | 8e-4 | 3.6e-3 |
| all galaxy pairs, satellites at host centres | 2.8e-4 | 1.3e-3 |
| all galaxy pairs, with the satellites' offsets (annyun's method here, the tests' own transform-based corrections there) | 1.6e-2 to 2.4e-2 | 2.5e-2 to 2.7e-2 |

With the satellites at their host centres the only difference is the one-halo
term (closed form here, annyun's numerical one in the tests; largest at
1.06 Mpc/h, where the radius of the heaviest halos ends the central-satellite
profile). The two treatments of the offsets differ by a few per cent in
single shells and agree with the catalogues about equally well:

Median |model / catalogue - 1| in per cent, all galaxy pairs, all hosts, with
the satellites' offsets, written `tests | freyja`:

| moment | suite | 0.5-1 Mpc/h | 1-3 | 3-5 | 5-20 | 20-60 |
|---|---|---|---|---|---|---|
| m10 | LCDM | 5.24 \| 5.35 | 0.97 \| 0.92 | 0.71 \| 0.78 | 0.16 \| 0.17 | 0.30 \| 0.29 |
| m10 | F5 | 4.24 \| 3.93 | 0.78 \| 0.64 | 0.31 \| 0.37 | 0.37 \| 0.34 | 0.58 \| 0.57 |
| m10 | F6 | 5.59 \| 4.86 | 1.07 \| 1.01 | 0.66 \| 0.72 | 0.14 \| 0.16 | 0.32 \| 0.31 |
| c20 | LCDM | 0.21 \| 0.16 | 0.55 \| 0.38 | 0.54 \| 0.54 | 0.14 \| 0.11 | 0.12 \| 0.12 |
| c20 | F5 | 0.34 \| 0.33 | 0.80 \| 0.59 | 0.84 \| 0.74 | 0.35 \| 0.33 | 0.04 \| 0.04 |
| c20 | F6 | 0.25 \| 0.25 | 0.40 \| 0.34 | 0.75 \| 0.74 | 0.51 \| 0.50 | 0.21 \| 0.21 |
| m30 | LCDM | 8.12 \| 7.38 | 2.07 \| 1.53 | 1.53 \| 1.72 | 0.19 \| 0.22 | 0.43 \| 0.42 |
| m30 | F5 | 3.33 \| 2.57 | 1.80 \| 1.40 | 0.48 \| 0.49 | 0.48 \| 0.44 | 0.42 \| 0.42 |
| m30 | F6 | 6.18 \| 4.92 | 2.05 \| 1.54 | 1.21 \| 1.38 | 0.22 \| 0.16 | 0.55 \| 0.54 |
| m40 | LCDM | 0.22 \| 0.18 | 1.69 \| 1.58 | 1.03 \| 1.29 | 0.39 \| 0.36 | 0.25 \| 0.23 |
| m40 | F5 | 0.48 \| 0.45 | 1.13 \| 1.07 | 0.67 \| 0.68 | 0.74 \| 0.66 | 0.55 \| 0.53 |
| m40 | F6 | 0.46 \| 0.38 | 1.60 \| 1.58 | 0.50 \| 0.65 | 0.66 \| 0.59 | 0.53 \| 0.53 |

What the offsets do (F5, all hosts, median |model / catalogue - 1| of m10 in
per cent): 46 at 0.5-1 Mpc/h and 5.1 at 1-3 Mpc/h with the satellites at their
host centres, 3.9 and 0.64 with the offsets.

The script also compares the number of pairs of every pair type with the
model's pair density (the real-space correlation function by pair type). F5,
all hosts, with offsets, median |model / catalogue - 1| in per cent in the
bands 0.5-1, 1-3, 3-5, 5-20, 20-60 Mpc/h: gg 0.11, 0.89, 0.19, 0.31, 0.28;
cc 7.5, 0.38, 0.03, 0.18, 0.26; cs 0.14, 1.18, 0.34, 0.39, 0.28; ss 0.08,
0.81, 0.29, 0.43, 0.35. (Central-central pairs inside 1 Mpc/h are the few
pairs at the edge of halo exclusion.)

Cost per HOD: 1.0-1.2 s with the satellites at their host centres (first HOD
of a session), 5.5 s with the offsets for all hosts, 1.4 s for hosts below
10^14.

Figures of each moment, catalogues against the model with its one-halo and
two-halo terms, for the three fiducials and the pair types cc, cs and ss:
`validation/plot_velocity_moments.py --moment m10` (also m20, m02, c20, c02,
...) writes `validation/figs/velocity_<moment>_fiducials.pdf`. The pair types
are drawn separately, and all galaxy pairs together are not, because the
streaming model is applied to each pair type on its own.

Not moved from the tests: their own transform-based offset corrections
(annyun's are used instead), the line built on measured halo moments, the
training models as targets, and the figures.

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

Checked with `validation/compare_with_sigmah_catalogues.py` (2026-12-07)
against the catalogues of halobias
`analysis/hod_velocity_sigmah_catalogues_20261206_v1` (LCDM, F5, F6, boxes
6-100, all hosts from 10^12.4, alpha_c = 0.14, alpha_s = 0.9); halo tables
from 10^12.5, two-halo satellites at their places in the halo. Median over
the shells of a band of model / catalogue - 1 in per cent, with its sign, as
a range over the three suites; in brackets the rms of
(model - catalogue) / error (full tables: `validation/sigmah_comparison.md`;
the errors are those of the catalogues, from leaving out one box):

| pairs | moment | 0.5-1 Mpc/h | 1-3 | 3-5 | 5-20 | 20-60 |
|---|---|---|---|---|---|---|
| satellite-satellite | c20 | +0.2 to +0.3 (0.7-1.1) | +0.3 to +0.4 (0.9-1.3) | -0.6 to +0.2 (0.7-0.9) | -0.1 to +0.6 (1.0-1.8) | 0.0 to +0.1 (0.6-0.8) |
| satellite-satellite | c02 | 0.0 to +0.3 (0.7-1.2) | +0.3 to +0.5 (1.2-1.6) | -0.1 to +1.0 (0.8-2.5) | +0.3 to +0.8 (1.0-2.7) | +0.1 to +0.2 (0.7-1.2) |
| satellite-satellite | m40 | -0.1 to +0.6 (0.3-1.0) | +0.7 to +1.3 (0.8-1.3) | -1.2 to +0.9 (0.7-0.9) | -1.6 to -1.0 (1.3-1.8) | -0.7 to -0.6 (1.3-1.9) |
| central-satellite | m10 | -5.2 to -1.3 (0.8-1.2) | +0.6 to +1.2 (3.9-6.2) | +0.4 to +1.1 (4.1-8.8) | -0.5 to 0.0 (2.0-4.7) | -0.7 to -0.3 (1.5-3.6) |
| central-satellite | c20 | -0.1 to 0.0 (0.8) | +0.3 to +0.6 (2.5-3.1) | +0.7 to +1.5 (3.4-5.4) | +0.2 to +0.9 (1.4-4.0) | 0.0 (0.3-0.5) |
| central-satellite | c02 | 0.0 to +0.3 (1.4-1.6) | +0.8 to +1.4 (4.9-6.2) | +1.6 to +2.3 (8.7-9.6) | +0.6 to +1.1 (4.3-6.7) | 0.0 to +0.1 (0.8-1.5) |
| central-satellite | m30 | -1.7 to +10.6 (0.6-1.3) | +3.0 to +5.4 (6.2-9.0) | +1.6 to +4.2 (4.6-10.2) | -0.9 to +0.4 (1.9-2.7) | -1.0 to -0.7 (1.8-2.7) |
| central-satellite | m40 | -0.4 to +0.5 (0.6-0.8) | +4.1 to +5.8 (6.2-7.8) | +1.8 to +4.0 (3.5-5.7) | -0.8 to +0.5 (0.9-1.9) | -0.9 to -0.7 (1.8-2.5) |
| central-central | c20 | -9.9 to +1.6 (1.6-11.0) | -2.6 to -0.2 (6.1-12.7) | -0.3 to +1.3 (3.9-6.1) | -0.1 to 0.0 (0.9-2.0) | -0.2 to 0.0 (0.3-1.2) |

What agrees and what does not:

- **One-halo pairs (0.5-1 Mpc/h)** agree within about one standard error of
  the catalogues in the second and fourth moments of central-satellite and
  satellite-satellite pairs. That is the level of the catalogues' own noise:
  the comparison cannot confirm the 0.7 per cent factor exp(4 s^2) by itself
  (a direct draw in the tests does).
- **Satellite-satellite pairs** agree within three standard errors at all
  separations, mostly within two.
- **Central-satellite pairs at 1-20 Mpc/h do not agree**: the dispersions
  are 0.3 to 2.3 per cent high, the third and fourth moments about zero 2 to
  6 per cent high at 1-5 Mpc/h, 3 to 10 standard errors. The central third
  moments (c30, c12), small differences of the moments about zero, are off by
  4 to 14 per cent at 3-5 Mpc/h and by more at 1-3 Mpc/h, where they change
  sign. With the fixed dispersions of the earlier scheme the same pairs gave
  c20 -1.3 to -0.2 per cent, c02 +0.4 to +0.9 and m40 +0.1 to +2.8 at 1-5
  Mpc/h: part was there before, and the new scheme adds to it.
- **Already there with the fixed dispersions, unchanged**: the
  central-satellite mean velocity (+0.4 to +1.2 per cent at 1-5 Mpc/h) and
  the central-central dispersion along the separation at 1-3 Mpc/h (1.6 to
  2.9 per cent in size; in F5 9.9 per cent at 0.5-1 Mpc/h). Neither depends
  on the galaxies' own velocities.

**Where the central-satellite excess comes from**
(`validation/own_variance_test.py`, table `validation/own_variance_test.md`).
The catalogues of the two velocity schemes hold the same galaxies in the
same haloes, so the difference of their second moments about zero is the
galaxies' own variance averaged over the pairs at each separation, with the
haloes' velocities removed exactly; likewise for the two models. Model over
catalogue minus one for that own variance, in per cent (range over the three
suites, along and across the separation), with the standard errors in
brackets, and the same for the pair counts:

| pairs | quantity | 0.5-1 Mpc/h | 1-3 | 3-5 | 5-10 | 10-20 |
|---|---|---|---|---|---|---|
| central-satellite | own variance | 0.0 to +0.3 (0.6-1.6) | +1.0 to +1.3 (2.9-4.7) | +1.5 to +2.5 (4.5-9.1) | +0.8 to +1.8 (4.2-8.9) | +0.4 to +0.9 (3.5-6.0) |
| satellite-satellite | own variance | 0.0 to +0.3 (0.7-1.2) | +0.3 to +0.5 (1.0-1.6) | -0.4 to +0.8 (0.6-2.5) | +0.7 to +1.8 (1.6-3.7) | +0.3 to +0.5 (1.0-2.1) |
| central-satellite | pair counts | -0.3 to -0.2 | -0.7 to -0.4 | +0.3 to +0.9 | +0.3 to +0.7 | +0.3 to +0.4 |
| satellite-satellite | pair counts | -0.1 to +0.2 | -0.8 to -0.4 | +0.3 to +1.2 | +0.2 to +1.1 | +0.3 to +0.5 |

So the excess is in the galaxies' own part: at 1-20 Mpc/h the model gives
the central-satellite pairs satellites that sit, on average, in more massive
(hotter) hosts than in the catalogues. The haloes' own velocity moments are
not the cause.

**Where it comes from** (`validation/compare_with_option_catalogues.py
--only split`, table `validation/satellite_host_split.md`). The catalogues'
central-satellite pairs were counted again in six classes of the mass of the
satellite's host (95 boxes, three suites), and the model was run with
satellites in one class at a time. Pair counts, model over catalogue minus
one in per cent (range over the three suites):

| satellite's host, log10 M | share of the pairs at 3-5 Mpc/h (LCDM) | 1-3 Mpc/h | 3-5 | 5-10 | 10-20 | number of satellites |
|---|---|---|---|---|---|---|
| 12.4-13.5 | 6.9 | -0.9 to -0.1 | -0.2 to +0.1 | -0.2 to +0.1 | -0.2 to 0.0 | -0.1 |
| 13.5-14.0 | 37.2 | -0.3 to +0.4 | +0.2 to +0.5 | +0.1 to +0.6 | +0.2 to +0.4 | +0.1 to +0.2 |
| 14.0-14.4 | 32.0 | -1.4 to -0.8 | -0.3 to +0.2 | -0.2 to +0.3 | 0.0 to +0.3 | +0.1 to +0.2 |
| 14.4-14.7 | 15.6 | -6.6 to -3.9 | -3.3 to -2.4 | -2.4 to -1.4 | -1.2 to -0.7 | -0.5 to -0.2 |
| 14.7-15.0 | 6.8 | +5.3 to +8.8 | +6.1 to +9.3 | +5.0 to +7.6 | +3.1 to +3.9 | +0.5 to +0.9 |
| above 15.0 | 1.6 | +15 to +18 | +23 to +28 | +14 to +21 | +9 to +12 | +0.7 to +2.4 |

The differences in the three upper classes are 6 to 49 standard errors of
the catalogues. The model has too many pairs of a central with a satellite
in a host above 10^14.7 and too few with hosts of 10^14.4-14.7; the number
of satellites in each class agrees to 1 per cent (2.4 above 10^15), so it is
the clustering of these hosts with the centrals' haloes, not their
abundance. Weighting each class with the own variance of its satellites in
the catalogues (own dispersions 222, 313, 456, 614, 783, 1007 km/s per
component in LCDM), the model's pair counts by class raise the own variance
over the pairs by the amount found above:

| suite | | 1-3 Mpc/h | 3-5 | 5-10 | 10-20 |
|---|---|---|---|---|---|
| LCDM | from the pair counts by class | +1.07 | +2.35 | +1.87 | +0.89 |
| LCDM | own variance test (along, across) | +1.22, +1.23 | +2.08, +2.48 | +1.72, +1.83 | +0.81, +0.87 |
| F5 | from the pair counts by class | +1.06 | +1.36 | +0.90 | +0.49 |
| F5 | own variance test (along, across) | +1.19, +0.98 | +1.54, +1.66 | +0.87, +0.75 | +0.41, +0.55 |
| F6 | from the pair counts by class | +1.12 | +2.10 | +1.45 | +0.78 |
| F6 | own variance test (along, across) | +1.20, +1.30 | +2.39, +2.26 | +1.45, +1.36 | +0.82, +0.75 |

So the central-satellite excess of the model is its pair counts by host
mass, not the velocity scheme. All three classes that are off lie above the
sparsest sample the halo emulators were trained on (haloes above 10^14.40
in LCDM and F6, 10^14.43 in F5); there the halo tables are the emulators'
continuation in mass. That continuation accounts for the excess in sign
and size, class by class: pairs of haloes counted in the same boxes by mass
class, without galaxies (`validation/compare_halo_pairs_massive_hosts.py`,
tables in `validation/massive_host_halo_pairs.md`; not carried through the
galaxy model), show the tables' 1 + xi_hh of haloes above 10^15 with haloes
of 10^13-14 high by 20 to 25 per cent at 3-5 Mpc/h, of 10^14.85-15 by 8 to
12, of 10^14.7-14.85 by 2 to 5, and low by about 5 just above the trained
edge, in the three suites. With these partners the tables agree inside the
trained masses to 0.4 per cent beyond 3 Mpc/h (0.7 in one cell). Summed
back to samples above a mass, the sparsest trained sample is right to 0.4
to 1.9 per cent and every continued sample is too strongly clustered (the
class just above the edge is low only as the difference of the two); at
20-60 Mpc/h xi_hh of haloes above 10^15 is 12 to 15 per cent too high, so
the continued bias is too high. The conversion to mass bins and the mass
function are not the source (an independent review compared the summed
tables with `xi_hh_nbar_pt` asked for the same samples: equal to 0.01 per
cent). The tables' variance of the pair velocity along the separation is
unreliable above 10^14.7 (negative at 3-5 Mpc/h above 10^15 in LCDM and
above 10^14.85 in F6): there m20 - m10^2 of the two continued emulators
(the mean infall on one side, the second moments on the other) is not
positive, haloemu's own c20 has no value, and the tables use the moments
all the same. The lightest
bins (10^12.5-13.0) were 2.5 to 6.4 per cent too strongly clustered with
haloes of 10^13.5-14.0 at 3-5 Mpc/h, because mass edges below the densest
trained sample read that sample. Since 7 December 2026 these edges
continue ln(1 + xi_hh) and the velocity moments along straight lines in
lg n through the two densest samples (`dense_end="extrapolate"`, the
default of `halo_tables`): the difference is then 0.1 to 0.4 per cent at
3-5 Mpc/h (0.8 per cent at 1-3 Mpc/h in F6), and the galaxy model of these
tests changes by at most 0.04 per cent in its pair counts, so the
comparisons recorded before that day stand (`validation/table_options.md`;
`dense_end="hold"` gives the earlier tables bit for bit, and the tables of
the recovery tests are those). How far the line is continued matters: at
the three fiducial cosmologies the lowest edge lies 0.03 to 0.10 dex in
lg n beyond the densest sample; over the training cosmologies it reaches
0.27 (LCDM) and 0.31 dex (f(R)). A test with the densest samples left out
(the review of 7 December 2026) gives, for the continued bins at 0.27-0.28
dex, 1 + xi_hh within 1.1 per cent, the mean infall 2 to 5.5 per cent too
weak and the dispersions 2 to 5.5 per cent low at 3-10 Mpc/h; reading the
densest sample instead gives +15 to +24 per cent in 1 + xi_hh and the
infall there. `halo_tables` warns beyond 0.1 dex. Giving no value to the cells without a positive
variance was tried and is not used: the galaxy model then leaves out 16 to
32 per cent of the pairs at 1-5 Mpc/h and its central-satellite c20 comes
out 2 to 16 per cent low at 3-5 Mpc/h. The continuation above the trained
edge is unchanged. In the class above 10^15 the dispersion of the
two-halo pairs is off as well (c20 low by 4 to 25 per cent at 3-5 Mpc/h),
and in F6 the model's fourth moments of the class 10^14.7-15 fail their
sign check (pair counts are given for it, no dispersion).

**Since haloemu's release of 2026-12-08 the continuation above the trained
edge is a measured one** for xi and c20 (the emulator at the trained edge
times a ratio measured in the 95 fiducial LCDM boxes; halobias
`analysis/threshold_continuation_measured_20261207_v1/`), and `halo_tables`
takes it by default; `continuation="rule"` gives the tables described above.
With it (`validation/massive_host_halo_pairs_measured.md`,
`validation/satellite_host_split_measured.md`; the files without the suffix
are the earlier rule's, made on 2026-12-07):

| | earlier rule | measured continuation |
|---|---|---|
| tables' 1 + xi_hh with haloes of 10^13-14, by mass class above the edge, 3-5 Mpc/h (three suites) | -6 to +25 % | -5 to 0 % |
| the same at 1-3 Mpc/h | -14 to +54 % | -10 to +20 % |
| central-satellite own-variance excess from the pair counts by class, 3-5 Mpc/h: LCDM, F5, F6 | +2.35, +1.36, +2.10 % | +0.24, -0.26, +0.02 % |
| the same at 5-10 Mpc/h | +1.87, +0.90, +1.45 % | +0.32, -0.27, -0.05 % |

The F6 class whose fourth moments failed their sign check passes. Not an
independent test at the 1-3 per cent level: the LCDM boxes are those the
ratio was fitted on, and F5 and F6 share their initial conditions. In F5,
haloes above 10^14.85 are still 1 to 5 per cent low at 3-10 Mpc/h. At
1-3 Mpc/h the total central-satellite pair count is slightly lower than
before (LCDM -0.82 against -0.55 per cent), because the old excess around
massive hosts cancelled a deficit of the sparsest trained sample itself.
Pairs of two haloes above the trained edge come out 10 to 17 per cent low
in xi at 5-20 Mpc/h.

Figures:
`validation/plot_velocity_moments.py --scheme sigmah --moment c20` (also
c02, m10, m40, m22, m04, c40, c22) writes
`validation/figs/velocity_<moment>_fiducials_sigmah.pdf`.

**Options against catalogues** (LCDM, 95 boxes each;
`validation/compare_with_option_catalogues.py --only options`, table
`validation/option_comparison.md`). The comparison is "to base": the change
from the base scheme in the model over the same change in the catalogues,
minus one, so that what the halo tables get wrong cancels. In per cent, with
the rms of the difference over the catalogues' error in brackets:

| option | pairs | change of c20 in the catalogues, 0.5-1 / 1-3 / 3-5 Mpc/h | c20 to base, 0.5-1 | 1-3 | 3-5 | 5-10 | 10-20 | fourth moments to base, 1-20 |
|---|---|---|---|---|---|---|---|---|
| A: Jeans shape | central-satellite | -4.7 / -3.6 / 0.0 | +0.12 (4.0) | -0.36 (11.2) | -0.01 (1.4) | +0.01 (0.8) | 0.00 (1.0) | -0.5 to -1.3 (5-17) |
| A | satellite-satellite | +5.2 / -3.4 / -2.0 | +0.06 (1.8) | -0.11 (2.8) | +0.06 (1.3) | 0.00 (1.1) | +0.01 (1.0) | -0.1 to -0.8 (1-7) |
| B: alpha_s rising 0.1 per dex | central-satellite | +16.8 / +16.4 / +14.6 | +0.02 (1.1) | +0.34 (8.9) | +0.44 (15.7) | +0.35 (13.8) | +0.18 (9.1) | 0.0 to +0.7 (1-5) |
| B | satellite-satellite | +24.5 / +27.8 / +20.9 | +0.05 (1.1) | +0.06 (1.3) | +0.10 (1.9) | +0.34 (7.1) | +0.10 (2.6) | -0.5 to +0.4 (0.4-1.8) |
| C: satellite concentration 0.5 | central-satellite | -5.7 / +0.6 / -0.2 | +0.03 (0.5) | 0.00 (1.6) | +0.04 (0.8) | 0.00 (0.7) | -0.01 (1.2) | -0.6 to +0.2 (0.6-1.5) |
| C | satellite-satellite | -6.9 / -4.2 / +5.4 | +0.07 (1.1) | -0.05 (0.9) | -0.10 (1.4) | -0.03 (1.6) | 0.00 (0.9) | -0.3 to +0.3 (0.4-1.6) |
| A + C | central-satellite | -10.0 / -1.6 / -0.2 | +0.24 (0.7) | -0.48 (2.7) | 0.00 (0.8) | 0.00 (0.8) | 0.00 (0.9) | -0.7 to -2.3 (2-17) |
| A + C | satellite-satellite | 0.0 / -5.7 / +1.8 | +0.08 (1.1) | -0.06 (0.8) | +0.01 (1.3) | -0.04 (1.1) | +0.02 (0.5) | 0.0 to -1.1 (0.8-6) |

- The model follows every option's change of the pair dispersions to 0.5 per
  cent or better, where the options change them by up to 28 per cent.
- A: at 1-3 Mpc/h the model's change of the central-satellite dispersion is
  larger than the catalogues' by a tenth (11 standard errors); not looked
  into. The fourth moments with A are low by 0.5 to 1.3 per cent (2.3 with
  A + C): the two-halo pairs leave out the factor <S^4> on a satellite's own
  fourth moment, as stated below.
- B: the central-satellite dispersion is 0.2 to 0.4 per cent too high at
  1-20 Mpc/h. It has the sign and the run with separation of the pair counts
  by host mass above: B gives the satellites of massive hosts more weight.
- C: within the errors everywhere.
- The direct comparison (model over catalogue) of each option keeps the
  differences of the base scheme; it is in the table file.

How the options are built:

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
  pair dispersions of the model (`figs/velocity_options_preview.pdf`).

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

## Checks

`micromamba run -n cosemu python3 -m pytest -q` (25 tests on made-up tables,
8 s), and `validation/compare_with_mcmc_tests.py` against the scripts of the
recovery tests at the truth of F5 and F6 (run on 2026-12-04; every number of
the table is printed by that script or by the tests unless a source is named):

| quantity | result |
|---|---|
| halo tables (separations, edges, abundances, n(>M), xi_hh, eight moments, cell labels) | the same arrays, bit for bit (two codes on the same emulator output) |
| n_c, n_s, n_g; two-halo pair density and moments of cc, cs, sc, ss | the same, bit for bit (both sides call annyun: a test of the settings passed to it) |
| n_g against the stored theory at the truth | the same (F5 4.000454e-4, F6 3.609681e-4) |
| NFW profile convolved with itself, closed form against a double integral | within 1e-8 in the tests, down to 0.001 r_s; within 1e-10 of a Fourier-space integral for concentrations 1 to 30 and separations up to 1.95 halo radii (independent review, 2026-12-04) |
| threshold samples to mass bins, against a made-up case with a known answer | within 1e-9 (tests) |
| one-halo satellite-satellite sum against the recovery tests' closed form in Fourier space (shell averages, 12 shells 0.1-4 Mpc/h) | within 7e-6 |
| one-halo central-satellite sum against the same Fourier form (shell averages, 9 shells 0.1-1.6 Mpc/h) | with the tests' k range (to 400 h/Mpc): 4.6e-3 (F5), 4.7e-3 (F6) in the innermost shell 0.10-0.14 Mpc/h, 1.9e-3 in the other eight; with k to 1600: 1.7e-4, 1.8e-4; with k to 6400: 7.6e-6, 7.7e-6. The Fourier form converges to the closed form |
| xi_gg against annyun's numerical one-halo term | within 2.9e-4 (F5), 2.8e-4 (F6) |
| galaxy step | 1.0 s for the first HOD of a session, 0.07 s for the next (2.5 s with annyun's numerical one-halo term) |

The 2.9e-4 is annyun's numerical term, not the closed form: the
central-satellite sum over mass has a sharp edge where the halo radius equals
the separation, which freyja treats exactly (its xi_gg changes by 2e-5 between
0.005-dex and 0.0002-dex cells) and annyun's 64 nodes per bin do not (its
central-satellite pair density is 1e-3 to 2e-3 off at 1-2 Mpc/h).

So the recovery tests' one-halo central-satellite term, taken in real space, is up to 0.5 per cent off in shells
below 1.6 Mpc/h (0.2 per cent above 0.14 Mpc/h) because its k range ends at 400 h/Mpc. Its effect in redshift space, where the velocity
dispersion damps large k, has not been measured; to be looked at when the streaming step moves here.

## Limits

- The emulators give halo statistics at z = 0.25 only, for hosts from 10^12.5; an
  HOD that puts galaxies in lighter halos loses them without a message
  (read `model.occupation_at_floor`; it should be much smaller than one).
- `import freyja` loads JAX (through annyun) and tells it to run on the CPU
  unless the environment variable `JAX_PLATFORMS` is already set.
- The tables start at 0.53 Mpc/h and end at 150.6 Mpc/h.
- Above the trained mass range the tables use the emulators' continuation:
  since 2026-12-08 the measured one for xi and c20 (tested from 3 Mpc/h down
  to lg n = -7.38, haloes above 10^15, for 0.25 <= Omega_m <= 0.35), the
  earlier one for the mean infall and the other moments (tested to
  lg n = -6.03 only); and one open bin up to 10^15.48.
- The closed forms are for the truncated NFW profile.
- Inherited from the recovery tests, not changed here: the model's xi_0 is
  0.5-1 per cent low below 3 Mpc/h against the HOD catalogues.

## What contributes nothing (decisions of 2026-12-05)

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
`res.record["negative_variance_left_out"]`). The recovery tests went on with
annyun's sign check switched off instead; their record shows this for 505 of
4480 HOD points of the F5 / F6 design (11 per cent) and 2396 of 8960 of the
three model designs (27 per cent).

| case checked (design row 0 of the tests, 16 HODs; `validation/compare_with_mcmc_tests.py`) | result |
|---|---|
| HODs concerned | 11, the same 11 as in the tests' record |
| what is left out | central-central two-halo pairs at 0.668 Mpc/h (negative c40), 0.3 to 1.6 per cent of all pairs there |
| xi_gg against the tests' way | lower by the same 0.3 to 1.6 per cent at 0.668 Mpc/h; no change at any other separation |

The rule is applied to the summed pair type and not to the cells of the
halo tables. Tables made by differencing threshold samples have many cells
with a slightly negative moment (F5 truth, tables of before 7 December 2026:
2983 of 68959 with c20 or c02 not positive, 6743 with negative c40), whose
noise cancels in the sums. Those
cells hold 35 to 65 per cent of the two-halo pairs between 0.5 and 3 Mpc/h,
17 per cent at 5.3 Mpc/h and 4 per cent at 10.6 Mpc/h; leaving them out would
lower xi_gg by 24 per cent at 5.3 Mpc/h and 9 per cent at 10.6 Mpc/h
(measured at the F5 truth, 2026-12-05).

Side effect to keep in mind: for a given cosmology the rule switches on and
off with the HOD, so xi_gg at that one small separation jumps by up to about
1.6 per cent between neighbouring HODs.

**An HOD the model cannot represent** stops with `freyja.HODNotRealisable`
(a `ValueError`). With the default pair moments a halo with a satellite must
have a central, which a wide central step cannot give at high mass (on the F5
tables with logMcut 13.2, logM1 13.9, alpha 1: sigma 0.40 is accepted, 0.45
is not; the recovery tests' prior ends at 0.28). The project's mock
catalogues are drawn under the same rule, so the pair moments are not
changed here; a likelihood should treat the error as a point outside the
prior. An HOD with other statistics overrides `NcNs` and `NsNs_minus_1`.

## Install

```bash
pip install -e .          # from the folder of this repository
```

Licence: MIT (`LICENSE`).

The scripts in `validation/` compare the model with mock catalogues and with
measurements in simulation boxes that are kept in the folder `analysis/` of
the halobias repository and are not public. They find that folder from the
place haloemu is installed from, or from the environment variable
`HALOBIAS_ANALYSIS` (`validation/halobias_paths.py`); without the data they
stop with a message. The package itself and its tests do not need them.

Needs numpy, scipy, astropy and annyun; `freyja.emulators` needs haloemu
(the halobias repository).
