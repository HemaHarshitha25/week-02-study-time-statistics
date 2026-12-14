"""Reproduction of Sheet 3: Hands-On Code Walkthrough.

This script reproduces the original Sheet 3 walkthrough scripts
(`lesson.py`, `statistics_workshop.py`, and `learn_one_weight.py`) and
checks the guided-practice calculations (2.1-2.8) using the exact sample
inputs and code structure provided in the lesson material.
"""

import numpy as np


def run_lesson_py() -> None:
    """Reproduce `lesson.py` and compare stable (0.1) vs unstable (1.1) rates."""
    print("=== Sheet 3: lesson.py ===")
    x = np.array([2, 4, 6])
    print("Array:", x, "dtype:", x.dtype, "shape:", x.shape)
    print("Mean:", x.mean(), "Variance:", x.var())
    print("Dot:", np.dot([2, 3], [4, 5]))
    print("Correlation:", np.corrcoef(x, x * 2)[0, 1])

    print("\nGradient descent on L(w) = w^2 with rate = 0.1:")
    w = 3.0
    for step in range(5):
        w -= 0.1 * 2 * w
        print(step, round(w, 3), round(w * w, 3))

    print("\nComparison with unstable rate = 1.1:")
    w_unstable = 3.0
    for step in range(5):
        w_unstable -= 1.1 * 2 * w_unstable
        print(step, round(w_unstable, 3), round(w_unstable * w_unstable, 3))


def run_statistics_workshop_py() -> None:
    """Reproduce `statistics_workshop.py` from Sheet 3."""
    print("\n=== Sheet 3: statistics_workshop.py ===")
    hours = np.array([1, 2, 3, 4, 5], dtype=float)
    scores = np.array([40, 52, 63, 72, 88], dtype=float)
    print("Mean:", hours.mean())
    print("Median:", np.median(hours))
    print("Population variance:", hours.var())
    print("Sample variance:", hours.var(ddof=1))
    print("Covariance:", np.cov(hours, scores, ddof=0)[0, 1])
    print("Correlation:", np.corrcoef(hours, scores)[0, 1])

    with_outlier = hours.copy()
    with_outlier[-1] = 25
    print("Outlier mean:", with_outlier.mean())
    print("Outlier median:", np.median(with_outlier))


def run_learn_one_weight_py() -> None:
    """Reproduce `learn_one_weight.py` and compare rates 0.01, 0.05, and 0.3."""
    print("\n=== Sheet 3: learn_one_weight.py ===")
    x = np.array([1.0, 2.0, 3.0])
    y = np.array([2.0, 4.0, 6.0])

    print("Primary run (rate = 0.05):")
    w = 0.0
    rate = 0.05
    for step in range(12):
        residual = w * x - y
        loss = np.mean(residual ** 2)
        gradient = 2 * np.mean(x * residual)
        print(step, round(w, 4), round(loss, 4))
        w -= rate * gradient
    print("Learned weight:", round(w, 4))

    print("\nRate comparison (rates 0.01, 0.05, 0.3, resetting w = 0.0):")
    for test_rate in (0.01, 0.05, 0.3):
        w_run = 0.0
        losses = []
        for _ in range(12):
            residual = w_run * x - y
            losses.append(round(float(np.mean(residual ** 2)), 4))
            gradient = 2 * np.mean(x * residual)
            w_run -= test_rate * gradient
        print(
            f"rate={test_rate}: final_w={round(w_run, 4)}, "
            f"first_loss={losses[0]}, last_loss={losses[-1]}"
        )


def run_guided_practice_checks() -> None:
    """Verify Guided Practice 2.1-2.8 from Sheet 3."""
    print("\n=== Sheet 3: Guided Practice 2.1-2.8 Checks ===")

    # 2.1 Weighted score
    x_vec = np.array([2, 5, 1], dtype=float)
    w_vec = np.array([3, 0.5, -2], dtype=float)
    bias = 4.0
    score = float(np.dot(x_vec, w_vec) + bias)
    x_mod = np.array([2, 5, 3], dtype=float)
    score_mod = float(np.dot(x_mod, w_vec) + bias)
    print(f"2.1 Weighted score: {score} | Modified third feature=3: {score_mod}")

    # 2.2 Matrix product
    mat_a = np.array([[1, 2], [0, 3]])
    mat_b = np.array([[4, 1], [2, 5]])
    print(f"2.2 AB:\n{mat_a @ mat_b}\nBA:\n{mat_b @ mat_a}")

    # 2.3 Conditional probability
    p_joint = 8 / 80
    p_cond = 8 / 20
    p_cond_mod = 8 / 32
    print(
        f"2.3 P(mobile and failed)={p_joint}, "
        f"P(failed|mobile)={p_cond}, Modified={p_cond_mod}"
    )

    # 2.4 Sampling and inference
    noon_rt = np.array([100, 110, 120, 130, 140], dtype=float)
    with_peak_rt = np.append(noon_rt, 300.0)
    print(f"2.4 Noon mean={noon_rt.mean()} ms | With peak 300={with_peak_rt.mean()} ms")

    # 2.5 Measure spread by hand
    vals = np.array([3, 3, 9, 9], dtype=float)
    vals_plus_10 = vals + 10
    print(
        f"2.5 Mean={vals.mean()}, PopVar={vals.var(ddof=0)}, "
        f"SampleVar={vals.var(ddof=1)}, PopSD={vals.std(ddof=0)} | "
        f"+10 Mean={vals_plus_10.mean()}, PopVar={vals_plus_10.var(ddof=0)}"
    )

    # 2.6 Nonlinear association
    x_nl = np.array([-2, -1, 0, 1, 2], dtype=float)
    y_nl = x_nl ** 2
    y_lin = 3 * x_nl
    print(
        f"2.6 Corr(x, x^2)={np.corrcoef(x_nl, y_nl)[0, 1]:.4f}, "
        f"Corr(x, 3x)={np.corrcoef(x_nl, y_lin)[0, 1]:.4f}"
    )

    # 2.7 Approximate a derivative
    def f(val: float) -> float:
        return val ** 3

    fd_001 = (f(2.01) - f(2.0)) / 0.01
    fd_01 = (f(2.1) - f(2.0)) / 0.1
    exact_deriv = 3 * (2.0 ** 2)
    print(
        f"2.7 Finite diff h=0.01: {fd_001:.4f}, "
        f"h=0.1: {fd_01:.4f}, Exact 3w^2: {exact_deriv:.4f}"
    )

    # 2.8 Track loss across updates
    w_gp = 8.0
    vals_025 = []
    for _ in range(3):
        w_gp -= 0.25 * 2 * w_gp
        vals_025.append((w_gp, w_gp ** 2))
    w_osc = 8.0
    vals_10 = []
    for _ in range(3):
        w_osc -= 1.0 * 2 * w_osc
        vals_10.append((w_osc, w_osc ** 2))
    print(f"2.8 rate=0.25 (w, loss): {vals_025} | rate=1.0: {vals_10}")


def main() -> None:
    """Run all Sheet 3 walkthrough sections."""
    run_lesson_py()
    run_statistics_workshop_py()
    run_learn_one_weight_py()
    run_guided_practice_checks()


if __name__ == "__main__":
    main()
