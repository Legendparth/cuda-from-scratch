#!/usr/bin/env python3
"""Timed NumPy baseline: the algorithm of Neural_Network_5.py from
github.com/Legendparth/Basic_Neural_network_from_scratch, unchanged in maths:
784-10-10-10 (ReLU, ReLU, softmax), weights rand - 0.5, zero biases, full-batch gradient
descent, output gradient 2 * (p - y), lr 0.1, 500 iterations, Kaggle train.csv shuffled with
the first 1000 rows held out.

Changes, for benchmarking only: a fixed seed, per-iteration timing, no plotting, prints every
50 iterations, appends to results/mlp_numpy.csv. Compare with: ./build/mlp --numpy-compat

Usage: python3 scripts/numpy_baseline.py [data/train.csv] [iterations]
"""
import csv
import pathlib
import platform
import sys
import time

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
path = sys.argv[1] if len(sys.argv) > 1 else ROOT / "data" / "train.csv"
iters = int(sys.argv[2]) if len(sys.argv) > 2 else 500
np.random.seed(42)

data = np.array(pd.read_csv(path))
m, n = data.shape
np.random.shuffle(data)
data_test, data_train = data[0:1000].T, data[1000:m].T
X_test, y_test = data_test[1:n] / 255.0, data_test[0]
X_train, y_train = data_train[1:n] / 255.0, data_train[0]

sizes = [784, 10, 10, 10]
W = [np.random.rand(sizes[i + 1], sizes[i]) - 0.5 for i in range(3)]
b = [np.zeros((sizes[i + 1], 1)) for i in range(3)]


def forward(X):
    Z, A = [], [X]
    for i in range(3):
        z = W[i] @ A[-1] + b[i]
        if i < 2:
            a = np.maximum(z, 0)
        else:
            z_ = z - np.max(z, axis=0, keepdims=True)
            a = np.exp(z_) / np.sum(np.exp(z_), axis=0, keepdims=True)
        Z.append(z)
        A.append(a)
    return Z, A


def step(X, Y, lr):
    mm = Y.size
    Z, A = forward(X)
    dZ = 2 * (A[3] - np.eye(10)[Y].T)
    for i in range(2, -1, -1):
        dW = 1 / mm * dZ @ A[i].T
        db = np.mean(dZ, axis=1).reshape(-1, 1)
        if i > 0:
            dZ_prev = (W[i].T @ dZ) * (Z[i - 1] > 0)
        W[i] -= lr * dW
        b[i] -= lr * db
        if i > 0:
            dZ = dZ_prev
    return A[3]


times = []
for it in range(1, iters + 1):
    t0 = time.perf_counter()
    out = step(X_train, y_train, 0.1)
    times.append(time.perf_counter() - t0)
    if it == 1 or it % 50 == 0 or it == iters:
        tr = np.mean(np.argmax(out, 0) == y_train)
        te = np.mean(np.argmax(forward(X_test)[1][3], 0) == y_test)
        print(f"iter  {it:4d}  time {1e3 * times[-1]:8.3f} ms  train_acc {100 * tr:.2f}%  test_acc {100 * te:.2f}%")

total = sum(times)
print(f"total training time {total:.3f} s, mean {1e3 * total / iters:.3f} ms per iteration")
print(f"NumPy {np.__version__}, {platform.processor() or platform.machine()}")
out_csv = ROOT / "results" / "mlp_numpy.csv"
new = not out_csv.exists()
with open(out_csv, "a", newline="") as f:
    w = csv.writer(f)
    if new:
        w.writerow(["impl", "iterations", "total_s", "mean_ms_per_iter", "test_acc_pct"])
    w.writerow(["numpy", iters, f"{total:.4f}", f"{1e3 * total / iters:.4f}", f"{100 * te:.2f}"])
