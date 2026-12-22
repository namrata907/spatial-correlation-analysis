import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree

rng = np.random.default_rng(42)

def _density(data, r):
    """Density of neighbours around each point in rings of increasing radius,
    excluding the point itself. Returns shape (n_rings, n_points)."""

    tree = cKDTree(data)

    counts = np.stack([tree.query_ball_point(data, radius, return_length=True) - 1 for radius in r])

    ring_counts = np.diff(counts, axis=0)
    ring_areas = np.pi * np.diff(r**2)

    return ring_counts / ring_areas[:, None]

def _cross_density(centers, others, r):
    """Density of points from 'others' in rings around each point in 'centers'
    (used for DR). Returns shape (n_rings, n_centers)."""   

    tree = cKDTree(others)

    # no "-1": a center is never in the other set
    counts = np.stack([tree.query_ball_point(centers, radius, return_length=True) for radius in r])  

    ring_counts = np.diff(counts, axis=0)
    ring_areas = np.pi * np.diff(r**2)
    return ring_counts / ring_areas[:, None]


def xi2d(data, r, a=0.0, b=1.0):
    """Estimate the 2D two-point correlation function using a random catalogue
    5 times the data size. Returns ring midpoints, the natural estimator
    (DD/RR - 1) and the Landy-Szalay estimator."""
        
    data = np.asarray(data)
    r = np.asarray(r)

    n = len(data)
    nr = 5 * n

    r_mid = (r[:-1] + r[1:]) / 2

    DD = _density(data, r)
    data_rnd = rng.uniform(a, b, size=(nr, 2))
    RR = _density(data_rnd, r)
    DR = _cross_density(data, data_rnd, r)      # data centers, random neighbors

    # normalize each by the number of neighbors available to it
    dd = DD.mean(axis=1) / (n - 1)
    rr = RR.mean(axis=1) / (nr - 1)
    dr = DR.mean(axis=1) / nr

    natural = dd / rr - 1                        
    ls = (dd - 2 * dr + rr) / rr                 # Landy-Szalay estimator
    return r_mid, natural, ls


def thomas(n_pts,kappa=50, mu=40, sigma=0.02, a=0.0, b= 1.0):
    """Generate n_pts clustered points (Thomas process): Poisson-distributed
    parents, each with a Poisson number of children scattered around it with
    Gaussian spread sigma. Only children inside the square are kept."""

    pad = 4 * sigma

    while True:
        n_par = rng.poisson(kappa * (1 + 2 * pad) ** 2)
        par = rng.uniform(-pad, 1 + pad, (n_par, 2))
        kids = np.repeat(par, rng.poisson(mu, n_par), axis=0)
        kids += rng.normal(0, sigma, kids.shape)

        kids = kids[np.all((kids >= a) & (kids <= b), axis=1)]

        if len(kids) >= n_pts:
            chosen = rng.choice(len(kids), size=n_pts, replace=False)
            return kids[chosen]


def power_spectrum_2d(data, n_grid=128, L=1.0):
    """Estimate P(k) by gridding the points, taking the FFT of the density
    contrast, averaging in shells of |k| and subtracting shot noise."""

    N = len(data)

    H, _, _ = np.histogram2d(data[:, 0], data[:, 1], bins=n_grid, range=[[0, L], [0, L]])
    delta = H / H.mean() - 1

    dk = np.fft.fft2(delta)
    power = (L**2 / n_grid**4) * np.abs(dk)**2

    k1d = 2 * np.pi * np.fft.fftfreq(n_grid, d=L / n_grid)
    kx, ky = np.meshgrid(k1d, k1d, indexing="ij")
    kmag = np.sqrt(kx**2 + ky**2)

    kedges = np.arange(2*np.pi/L, np.pi*n_grid/L, 2*np.pi/L)   # up to Nyquist
    idx = np.digitize(kmag.ravel(), kedges)
    Pk = np.array([power.ravel()[idx == i].mean() for i in range(1, len(kedges))])
    kmid = 0.5 * (kedges[1:] + kedges[:-1])

    Pk = Pk - L**2 / N

    return kmid, Pk

