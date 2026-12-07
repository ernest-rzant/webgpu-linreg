"""Mismo generador de datos que src/data.js (hash mulberry32 + Box-Muller)."""
import numpy as np

NOISE_STD = 0.1
M32 = np.uint32(0xFFFFFFFF)


def hash32(seed, k):
    k = np.asarray(k, dtype=np.uint64)
    a = ((np.uint64(seed) + (k + 1) * np.uint64(0x6D2B79F5)) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    with np.errstate(over="ignore"):
        t = (a ^ (a >> np.uint32(15))) * (a | np.uint32(1))
        t = t ^ (t + (t ^ (t >> np.uint32(7))) * (t | np.uint32(61)))
        return t ^ (t >> np.uint32(14))


def normal_at(seed, k):
    k = np.asarray(k, dtype=np.uint64)
    u1 = (hash32(seed, 2 * k).astype(np.float64) + 1) / 4294967296.0
    u2 = hash32(seed, 2 * k + 1).astype(np.float64) / 4294967296.0
    return np.sqrt(-2 * np.log(u1)) * np.cos(2 * np.pi * u2)


def make_dataset(n, d, seed=42):
    """Devuelve Xt (d+1, n) float32, y (n,) float32 y theta_true."""
    d1 = d + 1
    theta_true = normal_at(seed + 1, np.arange(d1))
    Xt = np.empty((d1, n), dtype=np.float32)
    Xt[0] = 1.0
    for j in range(1, d1):
        Xt[j] = normal_at(seed, (j - 1) * n + np.arange(n)).astype(np.float32)
    noise = normal_at(seed, d * n + np.arange(n))
    y = (theta_true @ Xt.astype(np.float64) + NOISE_STD * noise).astype(np.float32)
    return Xt, y, theta_true


def evaluate(Xt, y, theta):
    """MSE y R² en float64 (mismo evaluador que el navegador)."""
    p = np.asarray(theta, dtype=np.float64) @ Xt.astype(np.float64)
    e = p - y.astype(np.float64)
    sse = float(e @ e)
    yy = y.astype(np.float64)
    sst = float(((yy - yy.mean()) ** 2).sum())
    return sse / len(y), 1 - sse / sst
