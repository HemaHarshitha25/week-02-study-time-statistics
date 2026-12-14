"""Week 02 Practical Assignment: Study-Time Statistics & Gradient Descent.

Implements descriptive statistics, dot product verification, covariance and
safe Pearson correlation (handling zero standard deviation), outlier analysis,
manual linear regression gradient descent comparison (lr=0.01 vs lr=0.1),
visualizations, and automated verification tests (TC01-TC06).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


STUDY_HOURS = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0], dtype=float)
QUIZ_MARKS = np.array([42.0, 48.0, 55.0, 62.0, 68.0, 74.0, 81.0, 88.0], dtype=float)

DOT_VEC_A = np.array([2.0, 3.0, 4.0], dtype=float)
DOT_VEC_B = np.array([5.0, 6.0, 7.0], dtype=float)
CONSTANT_VECTOR = np.array([5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0], dtype=float)

INITIAL_WEIGHT = 0.0
INITIAL_BIAS = 0.0
GD_ITERATIONS = 500
LEARNING_RATES = (0.01, 0.1)


@dataclass(frozen=True)
class DescriptiveStats:
    """Container for descriptive statistics of a 1D numeric array."""

    count: int
    mean: float
    median: float
    pop_variance: float
    sample_variance: float
    pop_std: float
    sample_std: float


@dataclass(frozen=True)
class GradientDescentResult:
    """Container for a single gradient descent training run."""

    learning_rate: float
    initial_w: float
    initial_b: float
    final_w: float
    final_b: float
    initial_loss: float
    final_loss: float
    loss_history: List[float]
    first_step_dw: float
    first_step_db: float
    first_step_w: float
    first_step_b: float


@dataclass(frozen=True)
class TestResult:
    """Structured record for a single verification test case."""

    test_id: str
    input_summary: str
    expected: str
    actual: str
    passed: bool


def compute_descriptive_stats(values: np.ndarray) -> DescriptiveStats:
    """Compute descriptive statistics distinguishing ddof=0 and ddof=1."""
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1 or arr.size < 2:
        raise ValueError("Input must be a 1D array with at least 2 observations.")
    return DescriptiveStats(
        count=int(arr.size),
        mean=float(np.mean(arr)),
        median=float(np.median(arr)),
        pop_variance=float(np.var(arr, ddof=0)),
        sample_variance=float(np.var(arr, ddof=1)),
        pop_std=float(np.std(arr, ddof=0)),
        sample_std=float(np.std(arr, ddof=1)),
    )


def compute_dot_product_details(
    vec_a: np.ndarray, vec_b: np.ndarray
) -> Tuple[float, List[float], str]:
    """Compute dot product via NumPy and build human-readable step breakdown."""
    a = np.asarray(vec_a, dtype=float)
    b = np.asarray(vec_b, dtype=float)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("Dot product requires two 1D vectors of equal length.")
    products = [float(x * y) for x, y in zip(a, b)]
    terms = [f"({x:g} * {y:g})" for x, y in zip(a, b)]
    products_str = " + ".join(f"{p:g}" for p in products)
    dot_value = float(np.dot(a, b))
    steps = f"{' + '.join(terms)} = {products_str} = {dot_value:g}"
    return dot_value, products, steps


def safe_pearson_correlation(
    x: np.ndarray, y: np.ndarray, tol: float = 1e-12
) -> Tuple[Optional[float], str]:
    """Calculate Pearson correlation without crashing on zero-variance inputs."""
    arr_x = np.asarray(x, dtype=float)
    arr_y = np.asarray(y, dtype=float)
    if arr_x.shape != arr_y.shape or arr_x.ndim != 1:
        raise ValueError("Correlation requires two 1D arrays of equal length.")
    std_x = float(np.std(arr_x, ddof=0))
    std_y = float(np.std(arr_y, ddof=0))
    if std_x <= tol or std_y <= tol:
        return (
            None,
            "Undefined (zero standard deviation in at least one input vector)",
        )
    corr = float(np.corrcoef(arr_x, arr_y)[0, 1])
    return corr, "Defined"


def run_gradient_descent(
    x: np.ndarray,
    y: np.ndarray,
    learning_rate: float,
    iterations: int = GD_ITERATIONS,
    initial_w: float = INITIAL_WEIGHT,
    initial_b: float = INITIAL_BIAS,
) -> GradientDescentResult:
    """Fit y_pred = w * x + b using batch gradient descent and MSE loss."""
    arr_x = np.asarray(x, dtype=float)
    arr_y = np.asarray(y, dtype=float)
    w = float(initial_w)
    b = float(initial_b)
    loss_history: List[float] = []

    first_dw = 0.0
    first_db = 0.0
    first_w = w
    first_b = b

    for step in range(iterations):
        y_pred = w * arr_x + b
        error = y_pred - arr_y
        loss = float(np.mean(error ** 2))
        loss_history.append(loss)

        dw = float(2.0 * np.mean(error * arr_x))
        db = float(2.0 * np.mean(error))

        w -= learning_rate * dw
        b -= learning_rate * db

        if step == 0:
            first_dw = dw
            first_db = db
            first_w = w
            first_b = b

    return GradientDescentResult(
        learning_rate=learning_rate,
        initial_w=float(initial_w),
        initial_b=float(initial_b),
        final_w=w,
        final_b=b,
        initial_loss=loss_history[0],
        final_loss=loss_history[-1],
        loss_history=loss_history,
        first_step_dw=first_dw,
        first_step_db=first_db,
        first_step_w=first_w,
        first_step_b=first_b,
    )


def format_stats_block(label: str, stats: DescriptiveStats) -> str:
    """Format DescriptiveStats into a multi-line readable block."""
    return "\n".join(
        [
            f"[{label}] (n = {stats.count})",
            f"  Mean                           : {stats.mean:.6f}",
            f"  Median                         : {stats.median:.6f}",
            f"  Population Variance (ddof=0)   : {stats.pop_variance:.6f}",
            f"  Sample Variance (ddof=1)       : {stats.sample_variance:.6f}",
            f"  Population Std Dev (ddof=0)    : {stats.pop_std:.6f}",
            f"  Sample Std Dev (ddof=1)        : {stats.sample_std:.6f}",
        ]
    )


def build_normal_statistics_report(
    hours_stats: DescriptiveStats,
    marks_stats: DescriptiveStats,
    dot_steps: str,
    dot_val: float,
    cov_pop_matrix: np.ndarray,
    cov_sample_matrix: np.ndarray,
    corr_val: Optional[float],
    corr_status: str,
    const_corr_val: Optional[float],
    const_corr_status: str,
) -> str:
    """Build text report for Tasks 1, 2, and 3."""
    lines = [
        "======================================================================",
        "WEEK 02 - NORMAL DATASET DESCRIPTIVE STATISTICS, DOT PRODUCT & CORRELATION",
        "======================================================================",
        "",
        "Dataset (8 fictional, self-created observations):",
        f"  study_hours = {STUDY_HOURS.tolist()}",
        f"  quiz_marks  = {QUIZ_MARKS.tolist()}",
        "",
        "--- TASK 1: DESCRIPTIVE STATISTICS ---",
        "Convention Note:",
        "  - Population variance / std dev use ddof=0 (denominator n).",
        "  - Sample variance / std dev use ddof=1 (denominator n - 1).",
        "",
        format_stats_block("Study Hours", hours_stats),
        "",
        format_stats_block("Quiz Marks", marks_stats),
        "",
        "--- TASK 2: DOT PRODUCT ---",
        f"  Vector A: {DOT_VEC_A.tolist()}",
        f"  Vector B: {DOT_VEC_B.tolist()}",
        f"  Step-by-step calculation: {dot_steps}",
        f"  NumPy np.dot(A, B) result: {dot_val:.6f}",
        f"  Manual verification match: {math.isclose(dot_val, sum(DOT_VEC_A * DOT_VEC_B))}",
        "",
        "--- TASK 3: COVARIANCE AND PEARSON CORRELATION ---",
        f"  Population Covariance (ddof=0): {cov_pop_matrix[0, 1]:.6f}",
        "  Population Covariance Matrix (ddof=0):",
        np.array2string(cov_pop_matrix, precision=6, suppress_small=False),
        "",
        f"  Sample Covariance (ddof=1)    : {cov_sample_matrix[0, 1]:.6f}",
        "  Sample Covariance Matrix (ddof=1):",
        np.array2string(cov_sample_matrix, precision=6, suppress_small=False),
        "",
        f"  Pearson Correlation (r)       : {corr_val:.6f} ({corr_status})"
        if corr_val is not None
        else f"  Pearson Correlation (r)       : {corr_status}",
        "  Relationship Interpretation:",
        "    In this synthetic dataset, study_hours and quiz_marks show a very strong",
        "    positive linear association (r close to +1). Higher study hours tend to",
        "    co-occur with higher quiz marks in these observations.",
        "    IMPORTANT: Correlation measures linear association only and does NOT",
        "    establish causation.",
        "",
        "  Zero-Variance Edge Case Check (Constant Vector):",
        f"    constant_vector = {CONSTANT_VECTOR.tolist()}",
        f"    Population Std Dev: {np.std(CONSTANT_VECTOR, ddof=0):.6f}",
        f"    Correlation result: {const_corr_val} | Status: {const_corr_status}",
    ]
    return "\n".join(lines) + "\n"


def build_outlier_comparison_report(
    orig_hours: np.ndarray,
    outlier_hours: np.ndarray,
    orig_stats: DescriptiveStats,
    outlier_stats: DescriptiveStats,
) -> str:
    """Build text report for Task 4 (Outlier Analysis)."""
    mean_diff = outlier_stats.mean - orig_stats.mean
    median_diff = outlier_stats.median - orig_stats.median
    pop_var_ratio = outlier_stats.pop_variance / orig_stats.pop_variance
    pop_std_ratio = outlier_stats.pop_std / orig_stats.pop_std

    lines = [
        "======================================================================",
        "WEEK 02 - OUTLIER ANALYSIS (REPLACING 5.0 WITH 25.0)",
        "======================================================================",
        "",
        f"Original study_hours : {orig_hours.tolist()}",
        f"Modified study_hours : {outlier_hours.tolist()}",
        "",
        format_stats_block("Original Study Hours", orig_stats),
        "",
        format_stats_block("Modified Study Hours (Outlier = 25.0)", outlier_stats),
        "",
        "--- COMPARISON & INTERPRETATION ---",
        f"  Mean change               : {orig_stats.mean:.6f} -> {outlier_stats.mean:.6f} "
        f"(+{mean_diff:.6f})",
        f"  Median change             : {orig_stats.median:.6f} -> {outlier_stats.median:.6f} "
        f"(change = {median_diff:.6f})",
        f"  Population Variance change: {orig_stats.pop_variance:.6f} -> "
        f"{outlier_stats.pop_variance:.6f} ({pop_var_ratio:.2f}x)",
        f"  Population Std Dev change : {orig_stats.pop_std:.6f} -> "
        f"{outlier_stats.pop_std:.6f} ({pop_std_ratio:.2f}x)",
        "",
        "Explanation:",
        "  1. Mean is sensitive to extreme values because every value enters the sum.",
        "     Increasing one observation by +20 hours raises the mean by 20/8 = 2.5 hours.",
        "  2. Variance and standard deviation depend on SQUARED deviations from the mean.",
        "     Squaring the large deviation of 25.0 inflates variance dramatically.",
        "  3. Median depends only on the middle rank(s) (average of 4th and 5th values,",
        "     2.5 and 3.0), so replacing the largest element does not move the median.",
        "  4. Domain check: 25.0 daily study hours is physically impossible (a day has",
        "     24 hours), indicating either a data-entry error or a unit mismatch.",
    ]
    return "\n".join(lines) + "\n"


def build_gradient_descent_report(
    res_001: GradientDescentResult, res_01: GradientDescentResult
) -> str:
    """Build text report for Task 5 (Gradient Descent comparison)."""
    lines = [
        "======================================================================",
        "WEEK 02 - GRADIENT DESCENT LINEAR REGRESSION COMPARISON",
        "======================================================================",
        "",
        "Model: y_pred = w * x + b",
        "Loss : MSE = mean((y - y_pred) ** 2)",
        f"Shared setup: initial_w={INITIAL_WEIGHT}, initial_b={INITIAL_BIAS}, "
        f"iterations={GD_ITERATIONS}, n={len(STUDY_HOURS)}",
        "",
    ]

    for res in (res_001, res_01):
        lines.extend(
            [
                f"--- Learning Rate = {res.learning_rate} ---",
                f"  Initial Loss (iter 0) : {res.initial_loss:.6f}",
                f"  Final Weight (w)      : {res.final_w:.6f}",
                f"  Final Bias (b)        : {res.final_b:.6f}",
                f"  Final Loss            : {res.final_loss:.6f}",
                f"  Step 0 Gradients      : dw={res.first_step_dw:.6f}, db={res.first_step_db:.6f}",
                f"  After Step 0 Update   : w={res.first_step_w:.6f}, b={res.first_step_b:.6f}",
                "  Sample Loss Trajectory (iteration: loss):",
            ]
        )
        checkpoints = sorted({0, 1, 2, 5, 10, 50, 100, 250, GD_ITERATIONS - 1})
        for idx in checkpoints:
            lines.append(f"    iter {idx:3d}: {res.loss_history[idx]:.6f}")
        lines.append("")

    lines.extend(
        [
            "--- CONVERGENCE & STABILITY COMPARISON ---",
            "  1. Learning rate = 0.01 converges smoothly: MSE drops monotonically from",
            f"     {res_001.initial_loss:.6f} to {res_001.final_loss:.6f}, learning",
            f"     w={res_001.final_w:.6f} and b={res_001.final_b:.6f}.",
            "  2. Learning rate = 0.1 is UNSTABLE (divergent) on unscaled study_hours:",
            f"     MSE grows from {res_01.initial_loss:.6f} to {res_01.final_loss:.6e}.",
            "  3. Why: For this 2-parameter MSE quadratic surface, the maximum Hessian",
            "     eigenvalue is ~20.635, giving a theoretical stability ceiling of",
            "     lr_max = 2 / lambda_max ≈ 0.0969. Because 0.1 > 0.0969, each step",
            "     overshoots the minimum with growing oscillation.",
            "  4. Conclusion: Learning rate 0.01 performs strictly better on this dataset.",
        ]
    )
    return "\n".join(lines) + "\n"


def plot_outlier_comparison(
    orig_stats: DescriptiveStats,
    outlier_stats: DescriptiveStats,
    output_path: Path,
) -> None:
    """Generate comparison chart for original vs outlier study-hours statistics."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Left panel: Mean, Median, Population Std Dev, Sample Std Dev
    labels_left = ["Mean", "Median", "Pop Std\n(ddof=0)", "Sample Std\n(ddof=1)"]
    orig_left = [
        orig_stats.mean,
        orig_stats.median,
        orig_stats.pop_std,
        orig_stats.sample_std,
    ]
    out_left = [
        outlier_stats.mean,
        outlier_stats.median,
        outlier_stats.pop_std,
        outlier_stats.sample_std,
    ]

    x_pos = np.arange(len(labels_left))
    width = 0.35
    bars1 = axes[0].bar(x_pos - width / 2, orig_left, width, label="Original (max=5.0)", color="#2b6cb0")
    bars2 = axes[0].bar(x_pos + width / 2, out_left, width, label="With Outlier (max=25.0)", color="#dd6b20")
    axes[0].set_title("Location & Standard Deviation Comparison")
    axes[0].set_ylabel("Study Hours")
    axes[0].set_ylim(0, max(out_left) * 1.22)
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(labels_left)
    axes[0].legend(loc="upper left")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    for bar in list(bars1) + list(bars2):
        h = bar.get_height()
        axes[0].annotate(
            f"{h:.2f}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    # Right panel: Population Variance vs Sample Variance
    labels_right = ["Pop Variance\n(ddof=0)", "Sample Variance\n(ddof=1)"]
    orig_right = [orig_stats.pop_variance, orig_stats.sample_variance]
    out_right = [outlier_stats.pop_variance, outlier_stats.sample_variance]

    x_pos_r = np.arange(len(labels_right))
    bars3 = axes[1].bar(x_pos_r - width / 2, orig_right, width, label="Original (max=5.0)", color="#2b6cb0")
    bars4 = axes[1].bar(x_pos_r + width / 2, out_right, width, label="With Outlier (max=25.0)", color="#dd6b20")
    axes[1].set_title("Variance Comparison (Squared Hours)")
    axes[1].set_ylabel("Variance (hours^2)")
    axes[1].set_ylim(0, max(out_right) * 1.22)
    axes[1].set_xticks(x_pos_r)
    axes[1].set_xticklabels(labels_right)
    axes[1].legend(loc="upper left")
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    for bar in list(bars3) + list(bars4):
        h = bar.get_height()
        axes[1].annotate(
            f"{h:.2f}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    fig.suptitle("Study Hours: Original vs Outlier (5.0 -> 25.0)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_gradient_descent_loss(
    res_001: GradientDescentResult,
    res_01: GradientDescentResult,
    output_path: Path,
) -> None:
    """Plot MSE loss vs iteration for lr=0.01 (converging) and lr=0.1 (diverging)."""
    iterations = np.arange(len(res_001.loss_history))
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(iterations, res_001.loss_history, color="#2f855a", linewidth=2)
    axes[0].set_title("Learning Rate = 0.01 (Converges Smoothly)")
    axes[0].set_xlabel("Iteration")
    axes[0].set_ylabel("MSE Loss")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].annotate(
        f"Final Loss: {res_001.final_loss:.2f}",
        xy=(iterations[-1], res_001.final_loss),
        xytext=(iterations[-1] * 0.45, res_001.initial_loss * 0.45),
        arrowprops={"arrowstyle": "->", "color": "#2f855a"},
        fontsize=9,
    )

    axes[1].plot(iterations, res_01.loss_history, color="#c53030", linewidth=2)
    axes[1].set_yscale("log")
    axes[1].set_title("Learning Rate = 0.1 (Diverges / Unstable, Log Scale)")
    axes[1].set_xlabel("Iteration")
    axes[1].set_ylabel("MSE Loss (log scale)")
    axes[1].grid(True, which="both", linestyle="--", alpha=0.4)
    axes[1].annotate(
        f"Final Loss: {res_01.final_loss:.2e}",
        xy=(iterations[-1], res_01.final_loss),
        xytext=(iterations[-1] * 0.25, res_01.final_loss * 1e-6),
        arrowprops={"arrowstyle": "->", "color": "#c53030"},
        fontsize=9,
    )

    fig.suptitle("Gradient Descent Loss vs Iteration (w0=0, b0=0)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def run_verification_tests(
    orig_stats: DescriptiveStats,
    outlier_stats: DescriptiveStats,
    dot_val: float,
    res_001: GradientDescentResult,
    res_01: GradientDescentResult,
) -> List[TestResult]:
    """Execute TC01-TC06 with independent manual calculations and tolerances."""
    tol = 1e-9
    results: List[TestResult] = []

    # TC01: Normal dataset descriptive statistics (manual reference formulas)
    n = len(STUDY_HOURS)
    manual_mean = sum(STUDY_HOURS) / n
    sorted_h = sorted(STUDY_HOURS)
    manual_median = 0.5 * (sorted_h[n // 2 - 1] + sorted_h[n // 2])
    sq_devs = [(v - manual_mean) ** 2 for v in STUDY_HOURS]
    manual_pop_var = sum(sq_devs) / n
    manual_sample_var = sum(sq_devs) / (n - 1)
    manual_pop_std = math.sqrt(manual_pop_var)
    manual_sample_std = math.sqrt(manual_sample_var)

    tc01_pass = all(
        [
            math.isclose(orig_stats.mean, manual_mean, rel_tol=0.0, abs_tol=tol),
            math.isclose(orig_stats.median, manual_median, rel_tol=0.0, abs_tol=tol),
            math.isclose(orig_stats.pop_variance, manual_pop_var, rel_tol=0.0, abs_tol=tol),
            math.isclose(orig_stats.sample_variance, manual_sample_var, rel_tol=0.0, abs_tol=tol),
            math.isclose(orig_stats.pop_std, manual_pop_std, rel_tol=0.0, abs_tol=tol),
            math.isclose(orig_stats.sample_std, manual_sample_std, rel_tol=0.0, abs_tol=tol),
        ]
    )
    results.append(
        TestResult(
            test_id="TC01",
            input_summary=f"study_hours={STUDY_HOURS.tolist()}",
            expected=(
                f"mean={manual_mean:.4f}, median={manual_median:.4f}, "
                f"pop_var={manual_pop_var:.6f}, sample_var={manual_sample_var:.6f}, "
                f"pop_std={manual_pop_std:.6f}, sample_std={manual_sample_std:.6f}"
            ),
            actual=(
                f"mean={orig_stats.mean:.4f}, median={orig_stats.median:.4f}, "
                f"pop_var={orig_stats.pop_variance:.6f}, sample_var={orig_stats.sample_variance:.6f}, "
                f"pop_std={orig_stats.pop_std:.6f}, sample_std={orig_stats.sample_std:.6f}"
            ),
            passed=tc01_pass,
        )
    )

    # TC02: Outlier dataset mean & variance increase while median stays unchanged
    expected_out_mean = (sum(STUDY_HOURS) - 5.0 + 25.0) / n
    outlier_arr = STUDY_HOURS.copy()
    outlier_arr[-1] = 25.0
    expected_out_var = sum((v - expected_out_mean) ** 2 for v in outlier_arr) / n
    tc02_pass = (
        math.isclose(outlier_stats.mean, expected_out_mean, rel_tol=0.0, abs_tol=tol)
        and math.isclose(outlier_stats.pop_variance, expected_out_var, rel_tol=0.0, abs_tol=tol)
        and outlier_stats.mean > orig_stats.mean
        and outlier_stats.pop_variance > orig_stats.pop_variance
        and math.isclose(outlier_stats.median, orig_stats.median, rel_tol=0.0, abs_tol=tol)
    )
    results.append(
        TestResult(
            test_id="TC02",
            input_summary=f"outlier_hours={outlier_arr.tolist()}",
            expected=(
                f"mean={expected_out_mean:.4f} (> {orig_stats.mean:.4f}), "
                f"pop_var={expected_out_var:.6f} (> {orig_stats.pop_variance:.6f}), "
                f"median={orig_stats.median:.4f} (unchanged)"
            ),
            actual=(
                f"mean={outlier_stats.mean:.4f}, "
                f"pop_var={outlier_stats.pop_variance:.6f}, "
                f"median={outlier_stats.median:.4f}"
            ),
            passed=tc02_pass,
        )
    )

    # TC03: Constant vector boundary case
    const_std = float(np.std(CONSTANT_VECTOR, ddof=0))
    const_corr, const_status = safe_pearson_correlation(CONSTANT_VECTOR, QUIZ_MARKS)
    tc03_pass = math.isclose(const_std, 0.0, abs_tol=tol) and (const_corr is None)
    results.append(
        TestResult(
            test_id="TC03",
            input_summary=f"constant_vector={CONSTANT_VECTOR.tolist()} vs quiz_marks",
            expected="pop_std=0.0, correlation=None (Undefined, no crash)",
            actual=f"pop_std={const_std:.6f}, correlation={const_corr} ({const_status})",
            passed=tc03_pass,
        )
    )

    # TC04: Dot product manual verification
    manual_dot = float(sum(a * b for a, b in zip(DOT_VEC_A, DOT_VEC_B)))
    tc04_pass = math.isclose(dot_val, manual_dot, rel_tol=0.0, abs_tol=tol)
    results.append(
        TestResult(
            test_id="TC04",
            input_summary=f"A={DOT_VEC_A.tolist()}, B={DOT_VEC_B.tolist()}",
            expected=f"{manual_dot:.6f}",
            actual=f"{dot_val:.6f}",
            passed=tc04_pass,
        )
    )

    # TC05: Gradient descent first gradient update verified manually (w0=0, b0=0, lr=0.01)
    # y_pred = 0 -> error = -quiz_marks
    expected_dw = float((2.0 / n) * sum((-y_i) * x_i for x_i, y_i in zip(STUDY_HOURS, QUIZ_MARKS)))
    expected_db = float((2.0 / n) * sum(-y_i for y_i in QUIZ_MARKS))
    expected_w1 = INITIAL_WEIGHT - 0.01 * expected_dw
    expected_b1 = INITIAL_BIAS - 0.01 * expected_db
    tc05_pass = all(
        [
            math.isclose(res_001.first_step_dw, expected_dw, rel_tol=0.0, abs_tol=tol),
            math.isclose(res_001.first_step_db, expected_db, rel_tol=0.0, abs_tol=tol),
            math.isclose(res_001.first_step_w, expected_w1, rel_tol=0.0, abs_tol=tol),
            math.isclose(res_001.first_step_b, expected_b1, rel_tol=0.0, abs_tol=tol),
        ]
    )
    results.append(
        TestResult(
            test_id="TC05",
            input_summary="w0=0.0, b0=0.0, lr=0.01 on (study_hours, quiz_marks)",
            expected=(
                f"dw={expected_dw:.6f}, db={expected_db:.6f}, "
                f"w1={expected_w1:.6f}, b1={expected_b1:.6f}"
            ),
            actual=(
                f"dw={res_001.first_step_dw:.6f}, db={res_001.first_step_db:.6f}, "
                f"w1={res_001.first_step_w:.6f}, b1={res_001.first_step_b:.6f}"
            ),
            passed=tc05_pass,
        )
    )

    # TC06: Loss comparison across learning rates 0.01 vs 0.1
    lr001_converged = res_001.final_loss < res_001.initial_loss and all(
        res_001.loss_history[i + 1] <= res_001.loss_history[i] + 1e-12
        for i in range(len(res_001.loss_history) - 1)
    )
    lr01_diverged = res_01.final_loss > res_01.initial_loss and math.isfinite(res_01.final_loss)
    tc06_pass = lr001_converged and lr01_diverged and (res_001.final_loss < res_01.final_loss)
    results.append(
        TestResult(
            test_id="TC06",
            input_summary=f"lr=0.01 vs lr=0.1 over {GD_ITERATIONS} iterations (w0=0, b0=0)",
            expected="lr=0.01 monotonically decreases loss; lr=0.1 diverges (final_loss > initial_loss)",
            actual=(
                f"lr=0.01: {res_001.initial_loss:.4f} -> {res_001.final_loss:.4f}; "
                f"lr=0.1: {res_01.initial_loss:.4f} -> {res_01.final_loss:.4e}"
            ),
            passed=tc06_pass,
        )
    )

    return results


def build_test_report(test_results: List[TestResult]) -> str:
    """Format TC01-TC06 results into a structured test report."""
    passed_count = sum(1 for t in test_results if t.passed)
    lines = [
        "======================================================================",
        "WEEK 02 - AUTOMATED TEST REPORT (TC01-TC06)",
        "======================================================================",
        f"Summary: {passed_count}/{len(test_results)} tests PASSED",
        "",
    ]
    for t in test_results:
        status = "PASS" if t.passed else "FAIL"
        lines.extend(
            [
                f"Test Case ID   : {t.test_id}",
                f"Input          : {t.input_summary}",
                f"Expected Result: {t.expected}",
                f"Actual Result  : {t.actual}",
                f"Status         : {status}",
                "-" * 70,
            ]
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    """Execute all assignment tasks, generate outputs/plots, and run tests."""
    base_dir = Path(__file__).resolve().parent
    outputs_dir = base_dir / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)

    # Task 1: Descriptive Statistics
    hours_stats = compute_descriptive_stats(STUDY_HOURS)
    marks_stats = compute_descriptive_stats(QUIZ_MARKS)

    # Task 2: Dot Product
    dot_val, _, dot_steps = compute_dot_product_details(DOT_VEC_A, DOT_VEC_B)

    # Task 3: Covariance and Correlation (+ constant vector boundary check)
    cov_pop_matrix = np.cov(STUDY_HOURS, QUIZ_MARKS, ddof=0)
    cov_sample_matrix = np.cov(STUDY_HOURS, QUIZ_MARKS, ddof=1)
    corr_val, corr_status = safe_pearson_correlation(STUDY_HOURS, QUIZ_MARKS)
    const_corr_val, const_corr_status = safe_pearson_correlation(CONSTANT_VECTOR, QUIZ_MARKS)

    normal_report = build_normal_statistics_report(
        hours_stats=hours_stats,
        marks_stats=marks_stats,
        dot_steps=dot_steps,
        dot_val=dot_val,
        cov_pop_matrix=cov_pop_matrix,
        cov_sample_matrix=cov_sample_matrix,
        corr_val=corr_val,
        corr_status=corr_status,
        const_corr_val=const_corr_val,
        const_corr_status=const_corr_status,
    )
    (outputs_dir / "normal_statistics.txt").write_text(normal_report, encoding="utf-8")

    # Task 4: Outlier Analysis
    outlier_hours = STUDY_HOURS.copy()
    outlier_hours[-1] = 25.0
    outlier_stats = compute_descriptive_stats(outlier_hours)
    outlier_report = build_outlier_comparison_report(
        orig_hours=STUDY_HOURS,
        outlier_hours=outlier_hours,
        orig_stats=hours_stats,
        outlier_stats=outlier_stats,
    )
    (outputs_dir / "outlier_comparison.txt").write_text(outlier_report, encoding="utf-8")
    plot_outlier_comparison(
        orig_stats=hours_stats,
        outlier_stats=outlier_stats,
        output_path=outputs_dir / "statistics_comparison.png",
    )

    # Task 5: Gradient Descent
    gd_results: Dict[float, GradientDescentResult] = {
        lr: run_gradient_descent(STUDY_HOURS, QUIZ_MARKS, learning_rate=lr)
        for lr in LEARNING_RATES
    }
    res_001 = gd_results[0.01]
    res_01 = gd_results[0.1]
    gd_report = build_gradient_descent_report(res_001=res_001, res_01=res_01)
    (outputs_dir / "gradient_descent_results.txt").write_text(gd_report, encoding="utf-8")
    plot_gradient_descent_loss(
        res_001=res_001,
        res_01=res_01,
        output_path=outputs_dir / "gradient_descent_loss.png",
    )

    # Section 4: Tests TC01-TC06
    test_results = run_verification_tests(
        orig_stats=hours_stats,
        outlier_stats=outlier_stats,
        dot_val=dot_val,
        res_001=res_001,
        res_01=res_01,
    )
    test_report = build_test_report(test_results)
    (outputs_dir / "test_report.txt").write_text(test_report, encoding="utf-8")

    print(normal_report)
    print(outlier_report)
    print(gd_report)
    print(test_report)

    if not all(t.passed for t in test_results):
        raise SystemExit("One or more verification tests failed.")


if __name__ == "__main__":
    main()
