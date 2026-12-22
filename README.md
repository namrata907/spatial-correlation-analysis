# spatial-correlation-analysis
Cosmology using Gravitational Waves - Reading Project - Dec 2026

Studying the clustering of point distributions with correlation functions and power spectra.

## Contents

| File | Description |
|---|---|
| `ex0_cross_corr_1d.ipynb` | Cross-correlation in 1D bins |
| `ex0_cross_corr_2d.ipynb` | Cross-correlation in 2D bins |
| `cross_corr.py` | Functions for notebooks above|
| `ex1_correlation_2d.ipynb` | Correlation function of normal and Thomas distributions |
| `ex2_noise_effects.ipynb` | Effect of noise on clustering statistics |
| `clustering_2d.py` | Functions for notebook ex2 |
| `ex3_lognormal_3d.ipynb` | Correlation function and power spectrum of a lognormal mock |
| `clustering_3d.py` | Functions for notebook ex3 |


## Requirements

Python 3 with `numpy`, `scipy`, `matplotlib`, `numba` and `jupyter`:

```bash
pip install numpy scipy matplotlib numba jupyter
```

Notebook ex3 also needs `nbodykit`, which may require a separate
environment with an older Python version.
See the [nbodykit documentation](https://nbodykit.readthedocs.io).

## Usage

```bash
jupyter notebook
```

Keep the `.py` files in the same folder as the notebooks.
