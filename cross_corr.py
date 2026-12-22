"""
Definitions
-----------
n       : number of points in each dataset (data_A and every random data_i)
n_data  : number of random datasets data_i cross-correlated with data_B
data_B  : reference points
k       : number of bins per axis (dim=1 -> k bins, dim=2 -> k*k bins)

Per bin, the quantity computed is the mean of 1/d^2 between the points of the
dataset that fall in that bin and the points of data_B (zero-distance pairs,
e.g. a B point that was sampled from A, are skipped).
"""
import numpy as np
import matplotlib.pyplot as plt
from numba import njit, prange

def _make_ranges(data, dim, ranges):
    """Return length-4 bounds; ranges may be flat or grouped by axis."""
    r = np.zeros(2 * dim)
    if dim not in (1, 2):
        raise ValueError(f"dim must be 1 or 2, got {dim}")
    if dim == 1:
        r[0], r[1] = ranges if ranges is not None else [data[:, 0].min(), data[:, 0].max()]
        if not (r[1] > r[0]):
            raise ValueError("x range has zero or negative width")
    elif dim == 2:
        if ranges is None:
            r[0], r[1] = data[:, 0].min(), data[:, 0].max()
            r[2], r[3] = data[:, 1].min(), data[:, 1].max()
        else:
            r[0], r[1] = ranges[0][:]
            r[2], r[3] = ranges[1][:]
        if not (r[1] > r[0]):
            raise ValueError("x range has zero or negative width")
        if not (r[3] > r[2]):
            raise ValueError("y range has zero or negative width")
    return r


def spatial_bins(data, dim, k=10, ranges=None):
    """Split data into k (dim=1) or k x k (dim=2) spatial bins.
    Returns (bins, x_edges) for dim=1, or (bins, x_edges, y_edges) for dim=2."""
    data = np.asarray(data, dtype=float)
    if dim not in (1, 2):
        raise ValueError(f"dim must be 1 or 2, got {dim}")
    if dim == 1:
        xmin, xmax = _make_ranges(data, dim, ranges)
        x_edges = np.linspace(xmin, xmax, k + 1)
        x_idx = np.clip(np.digitize(data[:, 0], x_edges) - 1, 0, k - 1)
        return [data[x_idx == i] for i in range(k)], x_edges
    elif dim == 2:
        xmin, xmax, ymin, ymax = _make_ranges(data, dim, ranges)
        x_edges = np.linspace(xmin, xmax, k + 1)
        y_edges = np.linspace(ymin, ymax, k + 1)
        x_idx = np.clip(np.digitize(data[:, 0], x_edges) - 1, 0, k - 1)
        y_idx = np.clip(np.digitize(data[:, 1], y_edges) - 1, 0, k - 1)
        bins = [[data[(x_idx == i) & (y_idx == j)] for j in range(k)] for i in range(k)]
        return bins, x_edges, y_edges
    raise ValueError(f"dim must be 1 or 2, got {dim}")


def plot_bins(data, x_edges, y_edges, dim, title=None, alpha=0.5):
    """Scatter plot of data with bin edges drawn."""
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(data[:, 0], data[:, 1], s=10, alpha=alpha)
    for x in x_edges:
        ax.axvline(x=x, color="grey", linestyle="--", alpha=0.5)
    if dim == 2:
        for y in y_edges:
            ax.axhline(y=y, color="grey", linestyle="--", alpha=0.5)
    ax.set_xlabel("x-coordinate")
    ax.set_ylabel("y-coordinate")
    if title:
        ax.set_title(title)
    plt.tight_layout()
    plt.show()


# =====================================================================
# Numba kernels (internal)
# =====================================================================
@njit(cache=True, inline="always",fastmath=True)
def _idx(v, lo, hi, k):
    """Bin index of v; same as clip(digitize(v, linspace(lo, hi, k+1)) - 1, 0, k-1)."""
    i = int(np.floor((v - lo) / (hi - lo) * k))
    if i < 0:
        return 0
    if i > k - 1:
        return k - 1
    return i


@njit(cache=True, inline="always",fastmath=True)
def _add_point(x, y, data_B, k, dim, r, S, C):
    """Add the 1/d^2 weights of one point against all of data_B into its bin."""
    b = _idx(x, r[0], r[1], k)
    if dim == 2:
        b = b * k + _idx(y, r[2], r[3], k)       # flat index of cell (i, j)
    for m in range(data_B.shape[0]):
        dx = x - data_B[m, 0]
        dy = y - data_B[m, 1]
        d2 = dx * dx + dy * dy
        if d2 > 0.0:                              # skip self-pairs
            S[b] += 1.0 / d2
            C[b] += 1.0


@njit(cache=True,fastmath=True)
def _real(data, data_B, k, dim, r):
    """Per-bin mean weight of one concrete dataset against data_B."""
    nb = k if dim == 1 else k * k
    S = np.zeros(nb)
    C = np.zeros(nb)
    for n in range(data.shape[0]):
        _add_point(data[n, 0], data[n, 1], data_B, k, dim, r, S, C)
    out = np.full(nb, np.nan)
    for b in range(nb):
        if C[b] > 0:
            out[b] = S[b] / C[b]
    return out


@njit(parallel=True, cache=True,fastmath=True)
def _baseline(n_data, n, data_B, k, dim, r, seed):
    """
    Per-bin mean weight for n_data random uniform datasets of n points each.
    Points are generated on the fly and never stored. Returns (nb, n_data).
    """
    nb = k if dim == 1 else k * k
    out = np.full((nb, n_data), np.nan)
    for j in prange(n_data):                      # datasets are independent
        np.random.seed(seed + j)                  # reproducible for any thread count
        S = np.zeros(nb)
        C = np.zeros(nb)
        for _ in range(n):
            x = r[0] + (r[1] - r[0]) * np.random.random()
            y = r[2] + (r[3] - r[2]) * np.random.random()
            _add_point(x, y, data_B, k, dim, r, S, C)
        for b in range(nb):
            if C[b] > 0:
                out[b, j] = S[b] / C[b]
    return out


# =====================================================================
# Public API
# =====================================================================


def cross_data_corr(n_data, data_A, data_B, dim, k=10, ranges=None, seed=42):
    """
    Cross-correlation of data_A with data_B, relative to n_data random datasets.

    n_data : number of random uniform datasets (each has n = len(data_A) points)
    data_A : RAW (n, 2) array (not pre-binned)
    data_B : (len_B, 2) reference points
    dim    : 1 (bin in x) or 2 (bin in x and y)
    k      : bins per axis
    ranges : (xmin, xmax) or ((xmin, xmax),) for dim=1;
             (xmin, xmax, ymin, ymax) or ((xmin, xmax), (ymin, ymax)) for dim=2;
             default is the extent of data_A (used for BOTH data_A and the random sets)
    seed   : base seed for the random datasets

    Returns net_w, sig_w, w_iB_mean   (shape (k,) or (k, k)):
        net_w     = (data_A weight) - (mean random weight)
        sig_w     = std of random weights / sqrt(n_data)
        w_iB_mean = mean random weight
    """
    if dim not in (1, 2):
        raise ValueError(f"dim must be 1 or 2, got {dim}")
    data_A = np.ascontiguousarray(data_A, dtype=np.float64)
    data_B = np.ascontiguousarray(data_B, dtype=np.float64)
    n = len(data_A)
    r = _make_ranges(data_A, dim, ranges)

    AB_pt = _real(data_A, data_B, k, dim, r)
    iB_pt = _baseline(n_data, n, data_B, k, dim, r, seed)

    w_iB_mean = np.nanmean(iB_pt, axis=1)
    net_w = AB_pt - w_iB_mean
    sig_w = np.nanstd(iB_pt, axis=1, ddof=1) / np.sqrt(n_data)

    if dim == 2:
        net_w, sig_w, w_iB_mean = (a.reshape(k, k) for a in (net_w, sig_w, w_iB_mean))
    return net_w, sig_w, w_iB_mean


def generate_B(bin_data, dim, mu=0.0, sig=1.0, rng=None):
    """
    One noisy reference point per non-empty bin: a random point is picked from
    the bin and Gaussian noise (mean mu, std sig) is added to each coordinate.
    bin_data : output of spatial_bins (list of arrays for dim=1, nested list for dim=2)
    rng      : NumPy generator; pass one for reproducible results
    Returns  : (m, 2) array, m = number of non-empty bins.
               Points may fall outside the data range.
    """
    rng = rng if rng is not None else np.random.default_rng()
    if dim == 1:
        cells = bin_data
    elif dim == 2:
        cells = [cell for row in bin_data for cell in row]   # flatten i*k + j order
    else:
        raise ValueError(f"dim must be 1 or 2, got {dim}")

    nonempty = [cell for cell in cells if len(cell) > 0]
    if not nonempty:
        return np.empty((0, 2))

    lengths = np.fromiter((len(cell) for cell in nonempty), dtype=np.intp, count=len(nonempty))
    offsets = np.cumsum(lengths) - lengths
    points = np.concatenate(nonempty, axis=0)
    selected = points[offsets + rng.integers(lengths)]
    return selected + rng.normal(mu, sig, size=selected.shape)