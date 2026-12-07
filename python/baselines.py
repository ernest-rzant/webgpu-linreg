"""Baselines en Python: NumPy, TensorFlow (CPU) y PyTorch (opcional).
Mismos datos, mismas fórmulas y mismo evaluador que el navegador.

Uso:  python baselines.py --n 1000 10000 100000 1000000 --d 2 10 50 100
"""
import argparse, csv, statistics, sys, time
import numpy as np
from data import make_dataset, evaluate

COLS = ["impl", "n", "d", "epochs", "init_ms", "transfer_ms", "fit_ms",
        "ms_per_epoch", "mse", "r2", "error"]


def ms(t0):
    return (time.perf_counter() - t0) * 1000


# Cada implementación recibe Xt (d1, n) float32, y (n,) float32 y devuelve
# (init_ms, transfer_ms, fit(epochs, alpha) -> (ms, theta)).

def numpy_impl(Xt, y):
    n = Xt.shape[1]

    def fit(epochs, alpha):
        theta = np.zeros(Xt.shape[0], dtype=np.float32)
        t0 = time.perf_counter()
        for _ in range(epochs):
            r = theta @ Xt - y
            theta = theta - (alpha / n) * (Xt @ r)
        return ms(t0), theta

    return 0.0, 0.0, fit


def tf_impl(Xt, y):
    t0 = time.perf_counter()
    import tensorflow as tf
    import_ms = ms(t0)

    t0 = time.perf_counter()
    Xt_t = tf.constant(Xt)
    y_t = tf.constant(y)[None, :]
    transfer = ms(t0)
    n = Xt.shape[1]

    @tf.function
    def run(epochs, alpha):
        theta = tf.zeros([1, Xt.shape[0]], dtype=tf.float32)
        for _ in tf.range(epochs):
            r = tf.matmul(theta, Xt_t) - y_t
            theta = theta - (alpha / n) * tf.matmul(r, Xt_t, transpose_b=True)
        return theta

    t0 = time.perf_counter()
    run(tf.constant(1), tf.constant(0.1, tf.float32)).numpy()  # traza y compila
    init = import_ms + ms(t0)

    def fit(epochs, alpha):
        t0 = time.perf_counter()
        theta = run(tf.constant(epochs), tf.constant(alpha, tf.float32)).numpy()
        return ms(t0), theta[0]

    return init, transfer, fit


def torch_impl(Xt, y):
    t0 = time.perf_counter()
    import torch
    init = ms(t0)
    t0 = time.perf_counter()
    Xt_t, y_t = torch.from_numpy(Xt), torch.from_numpy(y)
    transfer = ms(t0)
    n = Xt.shape[1]

    def fit(epochs, alpha):
        theta = torch.zeros(Xt.shape[0])
        t0 = time.perf_counter()
        for _ in range(epochs):
            r = theta @ Xt_t - y_t
            theta = theta - (alpha / n) * (Xt_t @ r)
        return ms(t0), theta.numpy()

    return init, transfer, fit


IMPLS = {"numpy-cpu": numpy_impl, "tf-cpu": tf_impl, "torch-cpu": torch_impl}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, nargs="+", default=[1000, 10000, 100000, 1000000])
    ap.add_argument("--d", type=int, nargs="+", default=[2, 10, 50, 100])
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--impls", nargs="+", default=list(IMPLS), choices=list(IMPLS))
    ap.add_argument("--out", default="../results/python_results.csv")
    a = ap.parse_args()

    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        for n in a.n:
            for d in a.d:
                Xt, y, _ = make_dataset(n, d)
                for name in a.impls:
                    row = {"impl": name, "n": n, "d": d, "epochs": a.epochs}
                    try:
                        init, transfer, fit = IMPLS[name](Xt, y)
                        fit(min(5, a.epochs), a.alpha)  # calentamiento
                        times = []
                        for _ in range(a.reps):
                            t, theta = fit(a.epochs, a.alpha)
                            times.append(t)
                        mse, r2 = evaluate(Xt, y, theta)
                        med = statistics.median(times)
                        row.update(init_ms=init, transfer_ms=transfer, fit_ms=med,
                                   ms_per_epoch=med / a.epochs, mse=mse, r2=r2)
                    except Exception as e:  # p. ej. paquete no instalado o sin memoria
                        row["error"] = str(e)[:120].replace(",", ";")
                    w.writerow(row); f.flush()
                    print(row, flush=True)


if __name__ == "__main__":
    main()
