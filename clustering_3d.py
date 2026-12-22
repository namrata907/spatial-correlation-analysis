import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree

rng = np.random.default_rng(42)

def _density(data, r, L):
    """Density of neighbours around each point in spherical shells, excluding
    the point itself, in a periodic box of side L.
    Returns shape (n_shells, n_points)."""
        
    tree = cKDTree(data, boxsize=L)

    counts = np.stack([
        tree.query_ball_point(data, radius, return_length=True, workers=-1) - 1
        for radius in r
    ])

    shell_counts = np.diff(counts, axis=0)
    shell_vols = (4 / 3) * np.pi * np.diff(r**3)

    return shell_counts / shell_vols[:, None]

def _cross_density(centers, others, r, L):
    """Density of points from 'others' in spherical shells around each point
    in 'centers' (used for DR), in a periodic box of side L.
    Returns shape (n_shells, n_centers)."""

    tree = cKDTree(others, boxsize=L)

    # no "-1": a center is never in the other set
    counts = np.stack([tree.query_ball_point(centers, radius, return_length=True, workers=-1) for radius in r])  

    shell_counts = np.diff(counts, axis=0)
    shell_vols = (4 / 3) * np.pi * np.diff(r**3)

    return shell_counts / shell_vols[:, None]

def xi3d(data, r, a=0.0, b=1.0):
    """Estimate the 3D two-point correlation function using a random catalogue
    of the same size as the data. b is also used as the periodic box size.
    Returns shell midpoints, the natural estimator (DD/RR - 1) and the
    Landy-Szalay estimator."""

    data = np.asarray(data)
    r = np.asarray(r)

    n = len(data)
    nr = n

    r_mid = (r[:-1] + r[1:]) / 2

    DD = _density(data, r, b)
    data_rnd = rng.uniform(a, b, size=(nr, 3))
    RR = _density(data_rnd, r, b)
    DR = _cross_density(data, data_rnd, r, b)      # data centers, random neighbors

    # normalize each by the number of neighbors available to it
    dd = DD.mean(axis=1) / (n - 1)
    rr = RR.mean(axis=1) / (nr - 1)
    dr = DR.mean(axis=1) / nr

    natural = dd / rr - 1                        
    ls = (dd - 2 * dr + rr) / rr                 # Landy-Szalay estimator
    return r_mid, natural, ls

def power_spectrum_3d(data, n_grid=128, L=1.0):
    """Estimate P(k) by gridding the points, taking the 3D FFT of the density
    contrast, averaging in spherical shells of |k| and subtracting shot noise
    (L^3 / N)."""

    N = len(data)

    H, _ = np.histogramdd(data, bins=n_grid, range=[[0, L]] * 3)
    delta = (H / H.mean() - 1).astype(np.float32)     
    del H

    dk = np.fft.fftn(delta)
    power = (L**3 / n_grid**6) * np.abs(dk)**2
    del dk

    k1d = 2 * np.pi * np.fft.fftfreq(n_grid, d=L / n_grid)
    kx, ky, kz = np.meshgrid(k1d, k1d, k1d, indexing="ij", sparse=True)  
    kmag = np.sqrt(kx**2 + ky**2 + kz**2)

    kedges = np.arange(2*np.pi/L, np.pi*n_grid/L, 2*np.pi/L)
    idx = np.digitize(kmag.ravel(), kedges)
    Pk = np.array([power.ravel()[idx == i].mean() for i in range(1, len(kedges))])
    kmid = 0.5 * (kedges[1:] + kedges[:-1])

    Pk = Pk - L**3 / N
    return kmid, Pk