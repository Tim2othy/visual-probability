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

    _, ax1 = plt.subplots(1, 1, figsize=(8, 8), sharex=True)

    ax1.scatter(xs, ys, alpha=0.5, s=20, label="Samples")
    ax1.plot(x_line, y_true, color="black", linewidth=2, label="True f(x)")
    ax1.plot(x_line, y_quad, color="blue", label=f"Quadratic regression (MSE={mse_quad:.3f})")
    ax1.plot(x_line, y_knn, color="green", label=f"KNN k={k} (MSE={mse_knn:.3f})")
    ax1.set_ylabel("y")
    ax1.legend()


    plt.tight_layout()
    plt.show()



def decomposition(B=200, n=100, k=5):
    # Irreducible noise variance: Var[Uniform(-5, 5)]
    noise = (10 ** 2) / 12

    x_line = np.linspace(0.1, 10, 300)
    y_true = np.array([f(x) for x in x_line])

    # Collect predictions from B independent datasets → shape (B, 300)
    preds_quad = np.zeros((B, len(x_line)))
    preds_knn  = np.zeros((B, len(x_line)))

    xs, ys = np.array([]), np.array([])
    for b in range(B):
        xs = np.array([random.uniform(0.1, 10) for _ in range(n)])
        ys = np.array([get_y(x) for x in xs])

        coeffs = np.polyfit(xs, ys, 2)
        preds_quad[b] = np.polyval(coeffs, x_line)
        preds_knn[b]  = np.array([knn_predict(xs, ys, x, k=k) for x in x_line])

    stats = {}
    for name, preds in [("Quadratic", preds_quad), ("KNN", preds_knn)]:
        mean_pred = preds.mean(axis=0)
        bias_sq   = (mean_pred - y_true) ** 2
        variance  = preds.var(axis=0)
        stats[name] = {
            "bias_sq":  bias_sq.mean(),
            "variance": variance.mean(),
            "mse":      ((preds - y_true) ** 2).mean(),
        }

    _, ax1 = plt.subplots(1, 1, figsize=(9, 6))

    # Use the last dataset for the scatter visual
    ax1.scatter(xs, ys, alpha=0.5, s=20, label="Samples (one dataset)")
    ax1.plot(x_line, y_true, color="black", linewidth=2, label="True f(x)")
    ax1.plot(x_line, preds_quad[-1], color="blue",  label="Quadratic regression")
    ax1.plot(x_line, preds_knn[-1],  color="green", label=f"KNN (k={k})")
    ax1.set_ylabel("y")
    ax1.legend(loc="upper right")

    for i, (name, color) in enumerate([("Quadratic", "blue"), ("KNN", "green")]):
        s = stats[name]
        text = (
            f"{name}\n"
            f"Bias²     = {s['bias_sq']:.4f}\n"
            f"Variance = {s['variance']:.4f}\n"
            f"Sum        = {s['bias_sq'] + s['variance']:.4f}\n"
            f"MSE        = {s['mse']:.4f}\n"
            f"Noise σ²  = {noise:.4f}"
        )
        ax1.text(
            0.02, 0.97 - i * 0.32, text,
            transform=ax1.transAxes, verticalalignment="top",
            fontsize=8, family="monospace",
            bbox=dict(boxstyle="round", facecolor=color, alpha=0.15),
        )

    plt.tight_layout()
    plt.show()


decomposition()
