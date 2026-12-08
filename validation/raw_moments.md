# The pairwise velocity moments about zero: model against catalogues

Scheme with one velocity dispersion per halo (alpha_c = 0.14, alpha_s = 0.9); two-halo satellites at their places in the halo; halo tables with haloemu's measured continuation above the trained masses. Cells: median over the shells of a band (Mpc/h) of |model / catalogue - 1| in per cent. Figures: `figs/velocity_<moment>_fiducials_sigmah.pdf` (base scheme) and `figs/velocity_<moment>_options.pdf` (options, LCDM). Written by `plot_raw_moments.py`.

## Base scheme, three models

**m10**

| model | pairs | 0.5-1 | 1-3 | 3-5 | 5-20 | 20-60 |
|---|---|---|---|---|---|---|
| LCDM | central-central | 0.74 | 0.09 | 0.09 | 0.08 | 0.21 |
| LCDM | central-satellite | 9.92 | 0.74 | 0.29 | 0.30 | 0.35 |
| LCDM | satellite-satellite | 35.61 | 2.69 | 0.74 | 0.91 | 0.56 |
| F5 | central-central | 1.18 | 0.16 | 0.10 | 0.11 | 0.23 |
| F5 | central-satellite | 7.94 | 0.55 | 0.23 | 0.73 | 0.75 |
| F5 | satellite-satellite | 31.81 | 1.92 | 0.74 | 1.16 | 1.11 |
| F6 | central-central | 1.37 | 0.14 | 0.04 | 0.16 | 0.13 |
| F6 | central-satellite | 4.49 | 0.96 | 0.46 | 0.19 | 0.47 |
| F6 | satellite-satellite | 26.67 | 1.63 | 0.27 | 0.54 | 0.59 |

**m20**

| model | pairs | 0.5-1 | 1-3 | 3-5 | 5-20 | 20-60 |
|---|---|---|---|---|---|---|
| LCDM | central-central | 1.39 | 0.62 | 0.59 | 0.11 | 0.11 |
| LCDM | central-satellite | 0.21 | 0.76 | 0.52 | 0.37 | 0.11 |
| LCDM | satellite-satellite | 0.23 | 0.82 | 0.70 | 0.68 | 0.16 |
| F5 | central-central | 9.27 | 1.01 | 0.20 | 0.12 | 0.04 |
| F5 | central-satellite | 0.14 | 0.47 | 0.50 | 0.97 | 0.10 |
| F5 | satellite-satellite | 0.32 | 0.39 | 0.54 | 1.22 | 0.14 |
| F6 | central-central | 1.27 | 0.54 | 0.21 | 0.15 | 0.20 |
| F6 | central-satellite | 0.19 | 1.18 | 0.70 | 0.35 | 0.09 |
| F6 | satellite-satellite | 0.29 | 0.87 | 0.50 | 0.66 | 0.08 |

**m02**

| model | pairs | 0.5-1 | 1-3 | 3-5 | 5-20 | 20-60 |
|---|---|---|---|---|---|---|
| LCDM | central-central | 4.37 | 0.96 | 0.44 | 0.09 | 0.07 |
| LCDM | central-satellite | 0.19 | 0.92 | 0.36 | 0.09 | 0.02 |
| LCDM | satellite-satellite | 0.16 | 0.59 | 0.34 | 0.22 | 0.04 |
| F5 | central-central | 6.82 | 1.64 | 0.61 | 0.12 | 0.09 |
| F5 | central-satellite | 0.35 | 0.35 | 0.24 | 0.17 | 0.05 |
| F5 | satellite-satellite | 0.24 | 0.47 | 0.17 | 0.30 | 0.07 |
| F6 | central-central | 4.98 | 1.98 | 0.58 | 0.51 | 0.12 |
| F6 | central-satellite | 0.30 | 1.05 | 0.18 | 0.11 | 0.03 |
| F6 | satellite-satellite | 0.38 | 0.55 | 1.02 | 0.64 | 0.08 |

**m30**

| model | pairs | 0.5-1 | 1-3 | 3-5 | 5-20 | 20-60 |
|---|---|---|---|---|---|---|
| LCDM | central-central | 2.76 | 0.46 | 0.41 | 0.53 | 0.31 |
| LCDM | central-satellite | 5.16 | 2.37 | 1.04 | 1.09 | 0.97 |
| LCDM | satellite-satellite | 59.22 | 3.62 | 2.05 | 2.53 | 1.22 |
| F5 | central-central | 8.81 | 1.04 | 0.15 | 0.41 | 0.33 |
| F5 | central-satellite | 6.35 | 1.69 | 0.89 | 2.19 | 1.20 |
| F5 | satellite-satellite | 98.04 | 3.47 | 1.85 | 2.94 | 1.54 |
| F6 | central-central | 0.90 | 0.39 | 0.15 | 0.33 | 0.46 |
| F6 | central-satellite | 26.19 | 3.50 | 0.95 | 1.04 | 1.05 |
| F6 | satellite-satellite | 48.16 | 3.87 | 1.35 | 1.98 | 1.35 |

**m12**

| model | pairs | 0.5-1 | 1-3 | 3-5 | 5-20 | 20-60 |
|---|---|---|---|---|---|---|
| LCDM | central-central | 1.85 | 0.70 | 0.67 | 0.32 | 0.19 |
| LCDM | central-satellite | 16.10 | 3.73 | 0.94 | 0.94 | 0.92 |
| LCDM | satellite-satellite | 64.61 | 5.10 | 2.40 | 2.20 | 1.25 |
| F5 | central-central | 6.87 | 1.39 | 0.61 | 0.14 | 0.12 |
| F5 | central-satellite | 9.15 | 2.35 | 0.51 | 2.04 | 1.10 |
| F5 | satellite-satellite | 125.87 | 4.57 | 1.69 | 2.75 | 1.45 |
| F6 | central-central | 2.51 | 0.74 | 0.51 | 0.27 | 0.23 |
| F6 | central-satellite | 27.15 | 3.70 | 1.13 | 0.65 | 1.21 |
| F6 | satellite-satellite | 65.48 | 9.43 | 1.45 | 1.65 | 1.45 |

**m40**

| model | pairs | 0.5-1 | 1-3 | 3-5 | 5-20 | 20-60 |
|---|---|---|---|---|---|---|
| LCDM | central-central | 1.49 | 0.97 | 0.51 | 0.67 | 0.13 |
| LCDM | central-satellite | 0.81 | 3.96 | 1.63 | 2.00 | 0.85 |
| LCDM | satellite-satellite | 0.45 | 1.87 | 2.56 | 3.37 | 0.95 |
| F5 | central-central | 5.21 | 0.66 | 1.23 | 0.58 | 0.53 |
| F5 | central-satellite | 0.49 | 2.66 | 2.09 | 3.48 | 0.90 |
| F5 | satellite-satellite | 1.07 | 0.89 | 2.85 | 4.09 | 0.89 |
| F6 | central-central | 3.82 | 0.96 | 0.07 | 0.66 | 0.42 |
| F6 | central-satellite | 0.79 | 5.20 | 1.19 | 2.16 | 0.83 |
| F6 | satellite-satellite | 0.33 | 1.65 | 0.91 | 2.78 | 0.83 |

**m22**

| model | pairs | 0.5-1 | 1-3 | 3-5 | 5-20 | 20-60 |
|---|---|---|---|---|---|---|
| LCDM | central-central | 7.11 | 1.13 | 1.11 | 1.02 | 0.09 |
| LCDM | central-satellite | 0.95 | 4.07 | 1.91 | 1.81 | 0.76 |
| LCDM | satellite-satellite | 0.79 | 1.48 | 2.67 | 2.88 | 0.76 |
| F5 | central-central | 2.59 | 1.40 | 1.01 | 0.98 | 0.32 |
| F5 | central-satellite | 0.41 | 3.01 | 1.24 | 2.84 | 0.78 |
| F5 | satellite-satellite | 0.48 | 0.83 | 2.25 | 3.23 | 0.77 |
| F6 | central-central | 3.90 | 1.07 | 1.16 | 0.73 | 0.34 |
| F6 | central-satellite | 1.54 | 4.50 | 0.73 | 1.71 | 0.88 |
| F6 | satellite-satellite | 0.60 | 0.87 | 1.47 | 2.73 | 0.93 |

**m04**

| model | pairs | 0.5-1 | 1-3 | 3-5 | 5-20 | 20-60 |
|---|---|---|---|---|---|---|
| LCDM | central-central | 10.86 | 2.60 | 1.10 | 0.97 | 0.06 |
| LCDM | central-satellite | 1.00 | 2.56 | 0.69 | 0.91 | 0.58 |
| LCDM | satellite-satellite | 0.73 | 0.89 | 1.47 | 1.63 | 0.52 |
| F5 | central-central | 9.96 | 2.49 | 1.75 | 1.58 | 0.42 |
| F5 | central-satellite | 0.98 | 1.75 | 1.46 | 1.54 | 0.74 |
| F5 | satellite-satellite | 1.18 | 1.08 | 1.84 | 1.40 | 0.71 |
| F6 | central-central | 9.55 | 1.74 | 0.97 | 0.93 | 0.20 |
| F6 | central-satellite | 0.27 | 3.08 | 1.72 | 1.65 | 0.73 |
| F6 | satellite-satellite | 0.93 | 0.54 | 4.28 | 2.78 | 0.77 |

## Options, LCDM

**m10**

| scheme | pairs | 0.5-1 | 1-3 | 3-5 | 5-20 | 20-60 |
|---|---|---|---|---|---|---|
| base | central-satellite | 9.92 | 0.74 | 0.29 | 0.30 | 0.35 |
| base | satellite-satellite | 35.61 | 2.69 | 0.74 | 0.91 | 0.56 |
| A | central-satellite | 9.23 | 0.74 | 0.29 | 0.30 | 0.35 |
| A | satellite-satellite | 37.37 | 2.44 | 0.76 | 0.92 | 0.56 |
| B | central-satellite | 10.38 | 0.73 | 0.29 | 0.30 | 0.35 |
| B | satellite-satellite | 39.06 | 2.71 | 0.76 | 0.91 | 0.55 |
| C | central-satellite | 7.73 | 0.76 | 0.25 | 0.30 | 0.35 |
| C | satellite-satellite | 11.85 | 1.77 | 0.77 | 0.89 | 0.56 |
| A+C | central-satellite | 6.94 | 0.76 | 0.25 | 0.30 | 0.35 |
| A+C | satellite-satellite | 12.02 | 1.87 | 0.79 | 0.91 | 0.57 |

**m20**

| scheme | pairs | 0.5-1 | 1-3 | 3-5 | 5-20 | 20-60 |
|---|---|---|---|---|---|---|
| base | central-satellite | 0.21 | 0.76 | 0.52 | 0.37 | 0.11 |
| base | satellite-satellite | 0.23 | 0.82 | 0.70 | 0.68 | 0.16 |
| A | central-satellite | 0.20 | 0.52 | 0.51 | 0.37 | 0.12 |
| A | satellite-satellite | 0.26 | 0.71 | 0.69 | 0.66 | 0.17 |
| B | central-satellite | 0.19 | 0.85 | 0.52 | 0.32 | 0.08 |
| B | satellite-satellite | 0.28 | 0.87 | 0.62 | 0.62 | 0.12 |
| C | central-satellite | 0.05 | 0.61 | 0.45 | 0.38 | 0.11 |
| C | satellite-satellite | 0.11 | 0.70 | 0.73 | 0.70 | 0.16 |
| A+C | central-satellite | 0.14 | 0.40 | 0.43 | 0.37 | 0.11 |
| A+C | satellite-satellite | 0.12 | 0.58 | 0.71 | 0.68 | 0.17 |

**m02**

| scheme | pairs | 0.5-1 | 1-3 | 3-5 | 5-20 | 20-60 |
|---|---|---|---|---|---|---|
| base | central-satellite | 0.19 | 0.92 | 0.36 | 0.09 | 0.02 |
| base | satellite-satellite | 0.16 | 0.59 | 0.34 | 0.22 | 0.04 |
| A | central-satellite | 0.26 | 0.62 | 0.37 | 0.09 | 0.01 |
| A | satellite-satellite | 0.19 | 0.59 | 0.37 | 0.20 | 0.04 |
| B | central-satellite | 0.20 | 0.97 | 0.37 | 0.09 | 0.03 |
| B | satellite-satellite | 0.19 | 0.62 | 0.45 | 0.28 | 0.05 |
| C | central-satellite | 0.17 | 0.81 | 0.37 | 0.09 | 0.02 |
| C | satellite-satellite | 0.27 | 0.70 | 0.33 | 0.29 | 0.04 |
| A+C | central-satellite | 0.21 | 0.63 | 0.38 | 0.08 | 0.01 |
| A+C | satellite-satellite | 0.35 | 0.62 | 0.26 | 0.21 | 0.04 |

**m30**

| scheme | pairs | 0.5-1 | 1-3 | 3-5 | 5-20 | 20-60 |
|---|---|---|---|---|---|---|
| base | central-satellite | 5.16 | 2.37 | 1.04 | 1.09 | 0.97 |
| base | satellite-satellite | 59.22 | 3.62 | 2.05 | 2.53 | 1.22 |
| A | central-satellite | 9.22 | 1.74 | 0.91 | 1.10 | 1.00 |
| A | satellite-satellite | 72.05 | 3.27 | 1.97 | 2.55 | 1.28 |
| B | central-satellite | 7.87 | 2.79 | 1.15 | 1.28 | 1.11 |
| B | satellite-satellite | 67.36 | 3.90 | 2.30 | 2.79 | 1.34 |
| C | central-satellite | 9.02 | 2.24 | 0.99 | 1.08 | 0.97 |
| C | satellite-satellite | 92.45 | 4.36 | 1.89 | 2.45 | 1.22 |
| A+C | central-satellite | 5.67 | 1.27 | 0.78 | 1.10 | 1.00 |
| A+C | satellite-satellite | 84.55 | 2.87 | 2.06 | 2.46 | 1.30 |

**m12**

| scheme | pairs | 0.5-1 | 1-3 | 3-5 | 5-20 | 20-60 |
|---|---|---|---|---|---|---|
| base | central-satellite | 16.10 | 3.73 | 0.94 | 0.94 | 0.92 |
| base | satellite-satellite | 64.61 | 5.10 | 2.40 | 2.20 | 1.25 |
| A | central-satellite | 17.37 | 2.95 | 0.87 | 0.97 | 0.94 |
| A | satellite-satellite | 65.96 | 3.66 | 2.76 | 2.21 | 1.24 |
| B | central-satellite | 21.80 | 4.29 | 1.07 | 1.19 | 1.09 |
| B | satellite-satellite | 72.94 | 5.45 | 2.62 | 2.55 | 1.40 |
| C | central-satellite | 15.96 | 3.48 | 1.07 | 0.95 | 0.91 |
| C | satellite-satellite | 52.29 | 3.88 | 1.73 | 2.22 | 1.24 |
| A+C | central-satellite | 22.46 | 2.29 | 0.78 | 0.98 | 0.93 |
| A+C | satellite-satellite | 58.00 | 1.97 | 2.13 | 2.18 | 1.24 |

**m40**

| scheme | pairs | 0.5-1 | 1-3 | 3-5 | 5-20 | 20-60 |
|---|---|---|---|---|---|---|
| base | central-satellite | 0.81 | 3.96 | 1.63 | 2.00 | 0.85 |
| base | satellite-satellite | 0.45 | 1.87 | 2.56 | 3.37 | 0.95 |
| A | central-satellite | 0.81 | 2.70 | 1.09 | 2.49 | 1.54 |
| A | satellite-satellite | 0.38 | 1.40 | 3.35 | 3.69 | 1.58 |
| B | central-satellite | 0.85 | 4.34 | 1.70 | 2.39 | 1.01 |
| B | satellite-satellite | 0.57 | 1.40 | 3.26 | 3.69 | 1.05 |
| C | central-satellite | 0.42 | 3.22 | 1.82 | 2.03 | 0.85 |
| C | satellite-satellite | 0.44 | 1.94 | 2.52 | 3.26 | 0.96 |
| A+C | central-satellite | 1.07 | 2.01 | 1.07 | 2.76 | 1.88 |
| A+C | satellite-satellite | 0.49 | 1.54 | 3.41 | 3.93 | 1.88 |

**m22**

| scheme | pairs | 0.5-1 | 1-3 | 3-5 | 5-20 | 20-60 |
|---|---|---|---|---|---|---|
| base | central-satellite | 0.95 | 4.07 | 1.91 | 1.81 | 0.76 |
| base | satellite-satellite | 0.79 | 1.48 | 2.67 | 2.88 | 0.76 |
| A | central-satellite | 1.54 | 3.03 | 1.28 | 2.47 | 1.56 |
| A | satellite-satellite | 0.79 | 1.35 | 3.40 | 3.46 | 1.45 |
| B | central-satellite | 1.21 | 4.34 | 2.10 | 2.17 | 0.97 |
| B | satellite-satellite | 0.80 | 1.39 | 3.19 | 3.15 | 0.93 |
| C | central-satellite | 0.45 | 3.64 | 1.71 | 1.81 | 0.76 |
| C | satellite-satellite | 0.80 | 1.64 | 2.84 | 2.91 | 0.77 |
| A+C | central-satellite | 1.17 | 2.37 | 1.01 | 2.80 | 1.95 |
| A+C | satellite-satellite | 0.74 | 1.53 | 3.75 | 3.88 | 1.79 |

**m04**

| scheme | pairs | 0.5-1 | 1-3 | 3-5 | 5-20 | 20-60 |
|---|---|---|---|---|---|---|
| base | central-satellite | 1.00 | 2.56 | 0.69 | 0.91 | 0.58 |
| base | satellite-satellite | 0.73 | 0.89 | 1.47 | 1.63 | 0.52 |
| A | central-satellite | 1.65 | 2.23 | 1.11 | 2.01 | 1.57 |
| A | satellite-satellite | 0.69 | 0.79 | 2.15 | 2.45 | 1.28 |
| B | central-satellite | 1.05 | 2.62 | 0.80 | 1.39 | 0.89 |
| B | satellite-satellite | 0.76 | 0.84 | 1.71 | 2.03 | 0.75 |
| C | central-satellite | 1.21 | 2.45 | 0.81 | 0.91 | 0.58 |
| C | satellite-satellite | 0.82 | 0.80 | 1.31 | 1.81 | 0.50 |
| A+C | central-satellite | 1.76 | 1.99 | 1.43 | 2.56 | 2.03 |
| A+C | satellite-satellite | 1.17 | 0.74 | 2.05 | 2.96 | 1.68 |

