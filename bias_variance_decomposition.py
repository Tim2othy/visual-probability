import random
import matplotlib.pyplot as plt
import numpy as np


def error():
    return 5 * random.uniform(-1.0, 1.0)


def get_y(x):
    epsilon = error()
    return f(x) + epsilon


def f(x):
    return  0.2 * x**2 - 2 * x + 0.5/x


def knn_predict(x_train, y_train, x_query, k=5):
    dists = np.abs(x_train - x_query)
    idx = np.argsort(dists)[:k]
    return np.mean(y_train[idx])


def plot(n=100, k=5):
    xs = np.array([random.uniform(0.1, 10) for _ in range(n)])
    ys = np.array([get_y(x) for x in xs])

    x_line = np.linspace(0.1, 10, 300)
    y_true = np.array([f(x) for x in x_line])

    # Quadratic regression
    coeffs = np.polyfit(xs, ys, 2)
    y_quad = np.polyval(coeffs, x_line)

    # Nearest neighbour estimator
    y_knn = np.array([knn_predict(xs, ys, x, k=k) for x in x_line])

    err_quad = y_quad - y_true
    err_knn = y_knn - y_true

    mse_quad = np.mean(err_quad ** 2)
    mse_knn = np.mean(err_knn ** 2)

    _, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 8), sharex=True)

    ax1.scatter(xs, ys, alpha=0.5, s=20, label="Samples")
    ax1.plot(x_line, y_true, color="black", linewidth=2, label="True f(x)")
    ax1.plot(x_line, y_quad, color="blue", label=f"Quadratic regression (MSE={mse_quad:.3f})")
    ax1.plot(x_line, y_knn, color="green", label=f"KNN k={k} (MSE={mse_knn:.3f})")
    ax1.set_ylabel("y")
    ax1.legend()

    ax2.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax2.plot(x_line, err_quad, color="blue", label=f"Quad error (MSE={mse_quad:.3f})")
    ax2.plot(x_line, err_knn, color="green", label=f"KNN error (MSE={mse_knn:.3f})")
    ax2.set_xlabel("x")
    ax2.set_ylabel("Error vs true f(x)")
    ax2.legend()

    plt.tight_layout()
    plt.show()



plot()
num_samples = 100
