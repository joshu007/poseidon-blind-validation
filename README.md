# Calibrated blind validation of prestack inversion — Poseidon 3D

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25765545.svg)](https://doi.org/10.5281/zenodo.25765545)

Code for the paper:

> J. A. Teruya, "A Calibrated Blind-Validation Protocol for Prestack Inversion, With Application to AVO, Demonstrated on the Open Poseidon 3D Survey," submitted to *IEEE Transactions on Geoscience and Remote Sensing*.

The scripts reproduce every result of the paper and its supplementary material from public data only: the Poseidon 3D angle stacks (TGS, Registry of Open Data on AWS, CC BY 4.0) and the well data of Poseidon-1, Poseidon-2, Kronos-1 and Boreas-1 (NOPIMS, Australia).

No data are included in this repository. Inline comments and some file names are in Spanish.

## Requirements

Python 3.10. Install the packages with

```bash
pip install -r requirements.txt
```

The full workflow runs on a laptop (it was developed on a virtual machine with 2 cores and 3 GB of memory). The area inversion of 441 261 traces takes about 45 s.

## Data

**Seismic.** `descargar_poseidon.py` reads only the sub-volumes needed directly from the public MDIO store (`s3://tgs-opendata-poseidon`, no account required) and writes them as SEG-Y:

```bash
python descargar_poseidon.py --geometria                                  # grid, CRS and map
python descargar_poseidon.py --mitad 30 --tmin 1500 --tmax 5000           # 61 x 61-trace cubes around the wells in pozos_poseidon.csv
python descargar_poseidon.py --area 2380,3210,2170,2700 --tmin 2800 --tmax 3500   # inverted area
```

**Wells.** Download the NOPIMS items listed in `pozos/catalogo_nopims.csv` (links included) and unzip them into `pozos/<well>/logs` (LAS files) and `pozos/<well>/otros` (VSP listings, reports and surveys). `inversion/datos_pozos.py` documents the exact files read for each well. The Poseidon-1 checkshots and formation tops used in the paper, transcribed from the well completion report, are included in `pozos/Poseidon-1/`.

## Workflow

Run each script from its own folder, in this order. Scripts ending in `_en` make the English figures of the paper.

| Step | Folder / script | Paper |
|---|---|---|
| 1. Location map | `fig2_location_en.py` | Fig. 2 |
| 2. Single-well tie of Poseidon-1 | `amarre_poseidon1/` | Fig. S1 |
| 3. Blind multi-well tie | `amarre_multipozo/` | Table II, Fig. S5 |
| 4. Well-cube inversion (load wells, angles, blind inversion, control, volumes) | `inversion/paso1`–`paso4`, `datos_pozos.py` | Fig. S7, Table S2 |
| 5. Area inversion (convert, structure, horizons, inversion, SEG-Y output, figures) | `inversion_area/a0`–`a7` | Table III, Figs. S2, S6, S8 |
| 6. Validation protocol: leave-one-out horizons, matched nulls, rings, maximum over variants, posterior diagnostics, Monte Carlo calibration | `revision/r0`–`r17` (Monte Carlo: `r10*`) | Tables III, S3, S5, S7; Fig. 4 |
| LFM-shift test (shift applied on the full trace before the window is cut; supersedes the `np.roll` loop in `r1`) | `revision/r1c_lfm_shift_corregido.py` | Results, LFM-shift paragraph |
| 7. AVO and Gassmann substitution | `avo/avo1`–`avo5` | Table IV, Figs. 9, S3; Table S4 |
| 8. Additional tests: fault-guided surface, rock-physics priors, fluid detectability, machine learning | `extension/f1`–`f6` | Table S8 |
| 9. Supplementary figures | `manuscrito/figs_supp/` | Figs. S2, S6 |

## Main settings

Nominal stack angles 15/25/35°; LFM from logs smoothed with a 120 ms boxcar; prior correlation length 12 ms; inversion window 2.900–3.448 s; null traces 0.6–3 km from the blind well (300 for ties and AVO, 2000 for the area test). All settings are listed in Table S1 of the supplementary material.

## License and citation

Code: MIT License (see `LICENSE`). The Poseidon 3D data are distributed by TGS under CC BY 4.0, courtesy of ConocoPhillips and Geoscience Australia; the well data are available from NOPIMS. If you use this code, please cite the paper and the archived version of this repository (see `CITATION.cff`).

Contact: Jorge A. Teruya, IEE-USP, jteruya@usp.br, ORCID 0000-0003-3537-040X.
