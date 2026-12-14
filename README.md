# Week 02 Practical Assignment: Study-Time Statistics & Gradient Descent

## 1. Project Title
**Mathematics & Statistics for Machine Learning: Study-Time Statistics (`week-02-study-time-statistics`)**

---

## 2. Objective
Implement and verify foundational statistical and optimization techniques in Python using NumPy and Matplotlib:
- Reproduce the Sheet 3 Hands-On Code Walkthrough (`walkthrough.py`) separately from the independent assignment (`study_time_statistics.py`).
- Compute descriptive statistics while explicitly distinguishing population (`ddof=0`) and sample (`ddof=1`) conventions.
- Verify vector dot products manually and programmatically.
- Compute covariance matrices and Pearson correlation safely, including handling zero-variance boundary cases.
- Analyze how a single extreme outlier distorts mean and variance relative to the median.
- Implement linear regression gradient descent from scratch (`y_pred = wx + b`) and compare convergence stability at learning rates `0.01` and `0.1`.
- Verify all calculations with automated tests (`TC01`–`TC06`) and export reproducible reports and plots.

---

## 3. Problem Statement
Machine learning models rely on descriptive statistics to understand feature distributions, linear algebra operations such as dot products to compute predictions, covariance and correlation to assess linear relationships, and iterative optimization (gradient descent) to learn parameters from data. Small changes in statistical conventions (such as `ddof=0` vs `ddof=1`), extreme outliers, zero-variance features, or poorly tuned learning rates can cause misinterpretation or training divergence. This project demonstrates and verifies each of these behaviors on a controlled study-time dataset.

---

## 4. Dataset Description
The primary dataset pairs eight daily study-hour values with corresponding quiz marks:

- `study_hours`: `[1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]` ($n = 8$)
- `quiz_marks`: `[42.0, 48.0, 55.0, 62.0, 68.0, 74.0, 81.0, 88.0]` ($n = 8$)

For the outlier experiment (Task 4), the last observation (`5.0`) in `study_hours` is replaced with `25.0`:
- `outlier_hours`: `[1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 25.0]` ($n = 8$)

For boundary testing (TC03), a constant vector of length 8 is used:
- `constant_vector`: `[5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0]`

---

## 5. Data Provenance
- **Source:** All primary observations (`study_hours` and `quiz_marks`) are **fictional, self-created synthetic observations** specified in the Week 02 assignment brief. They do not come from real students or external surveys.
- **Walkthrough Data:** `walkthrough.py` uses the exact sample inputs provided in **Sheet 3: Hands-On Code Walkthrough** (`lesson.py`, `statistics_workshop.py`, `learn_one_weight.py`, and Guided Practice 2.1–2.8).

---

## 6. Technologies Used
- **Python** (tested on Python 3.13.9; compatible with Python 3.11+)
- **NumPy** (`2.3.5` tested, `>=1.24.0` required) for vectorized numerical and statistical computation
- **Matplotlib** (`3.10.6` tested, `>=3.7.0` required) for comparison bar charts and loss-vs-iteration plots

---

## 7. Folder Structure
```text
week-02-study-time-statistics/
│
├── study_time_statistics.py       # Independent assignment implementation + TC01-TC06
├── walkthrough.py                 # Sheet 3 Hands-On Code Walkthrough reproduction
├── README.md                      # Project documentation and verified results
├── requirements.txt               # Minimal dependencies (numpy, matplotlib)
│
├── outputs/
│   ├── normal_statistics.txt      # Tasks 1, 2, 3 & zero-variance check output
│   ├── outlier_comparison.txt     # Task 4 original vs outlier comparison
│   ├── gradient_descent_results.txt # Task 5 lr=0.01 vs lr=0.1 comparison
│   ├── test_report.txt            # Automated verification report (TC01-TC06)
│   ├── statistics_comparison.png  # Outlier vs original comparison chart
│   └── gradient_descent_loss.png  # MSE loss vs iteration plot
│
└── screenshots/                   # Reserved for GUI/terminal screenshots (.gitkeep)
```

---

## 8. Installation Instructions
1. Open a terminal inside `week-02-study-time-statistics`.
2. Create and activate a virtual environment:
   - **Windows (PowerShell / CMD):**
     ```powershell
     python -m venv .venv
     .venv\Scripts\activate
     ```
   - **macOS / Linux:**
     ```bash
     python -m venv .venv
     source .venv/bin/activate
     ```
3. Install the required packages:
   ```bash
   python -m pip install -r requirements.txt
   ```

---

## 9. Execution Instructions
Run the Sheet 3 walkthrough reproduction:
```bash
python walkthrough.py
```

Run the independent Week 02 assignment (generates all reports in `outputs/`, plots, and runs `TC01`–`TC06`):
```bash
python study_time_statistics.py
```

---

## 10. Explanation of Calculations & Variance Convention
- **Variance Convention (Explicitly Stated):**
  - **Population Variance (`ddof=0`)** divides the sum of squared deviations by $n$:
    $$\sigma^2 = \frac{1}{n} \sum_{i=1}^{n} (x_i - \bar{x})^2$$
  - **Sample Variance (`ddof=1`)** uses Bessel's correction and divides by $n - 1$:
    $$s^2 = \frac{1}{n - 1} \sum_{i=1}^{n} (x_i - \bar{x})^2$$
  - Population and sample standard deviations are $\sigma = \sqrt{\sigma^2}$ and $s = \sqrt{s^2}$, respectively.
- **Dot Product:** For vectors $\mathbf{a}, \mathbf{b} \in \mathbb{R}^d$, $\mathbf{a} \cdot \mathbf{b} = \sum_{i=1}^{d} a_i b_i$.
- **Covariance & Pearson Correlation:** Covariance measures joint linear co-variation; Pearson $r = \frac{\text{Cov}(X, Y)}{\sigma_X \sigma_Y}$ normalizes covariance to $[-1, 1]$. When either vector has zero standard deviation (a constant vector), $\sigma = 0$, so Pearson $r$ is undefined and handled gracefully without division-by-zero errors.
- **Gradient Descent (Linear Regression):**
  - Model: $\hat{y}_i = w x_i + b$
  - Loss: $\text{MSE} = \frac{1}{n} \sum_{i=1}^{n} (w x_i + b - y_i)^2$
  - Gradients:
    $$\frac{\partial L}{\partial w} = \frac{2}{n} \sum_{i=1}^{n} x_i (w x_i + b - y_i), \qquad \frac{\partial L}{\partial b} = \frac{2}{n} \sum_{i=1}^{n} (w x_i + b - y_i)$$
  - Parameter updates: $w \leftarrow w - \eta \frac{\partial L}{\partial w}$, $b \leftarrow b - \eta \frac{\partial L}{\partial b}$.

---

## 11. Actual Numerical Results

### Task 1: Descriptive Statistics (`n = 8`)
| Metric | `study_hours` | `quiz_marks` |
| --- | ---: | ---: |
| Mean | `2.812500` | `64.750000` |
| Median | `2.750000` | `65.000000` |
| Population Variance (`ddof=0`) | `1.558594` | `225.187500` |
| Sample Variance (`ddof=1`) | `1.781250` | `257.357143` |
| Population Std Dev (`ddof=0`) | `1.248437` | `15.006249` |
| Sample Std Dev (`ddof=1`) | `1.334635` | `16.042355` |

### Task 2: Dot Product Verification
- `Vector A = [2.0, 3.0, 4.0]`, `Vector B = [5.0, 6.0, 7.0]`
- Step-by-step: `(2 * 5) + (3 * 6) + (4 * 7) = 10 + 18 + 28 = 56`
- `np.dot(A, B) = 56.000000` (exact match with manual calculation)

### Task 3: Covariance & Pearson Correlation
- **Population Covariance (`ddof=0`):** `18.640625`
  - Matrix: `[[1.558594, 18.640625], [18.640625, 225.187500]]`
- **Sample Covariance (`ddof=1`):** `21.303571`
  - Matrix: `[[1.781250, 21.303571], [21.303571, 257.357143]]`
- **Pearson Correlation (`r`):** `0.994997`
  - **What it indicates:** In these synthetic observations, `study_hours` and `quiz_marks` exhibit a very strong positive linear association ($r \approx 0.995$), meaning higher study hours co-occur with higher quiz marks. **Correlation does not establish causation.**
- **Constant Vector Boundary Check (`[5, 5, 5, 5, 5, 5, 5, 5]`):**
  - Population Std Dev = `0.000000`
  - Pearson Correlation = `None` (`Undefined (zero standard deviation in at least one input vector)`), handled cleanly without crashing.

---

## 12. Outlier Interpretation (Task 4)
Replacing `5.0` with `25.0` in `study_hours` produces the following changes (visualized in [statistics_comparison.png](outputs/statistics_comparison.png)):

| Metric | Original (`max=5.0`) | Modified (`max=25.0`) | Change |
| --- | ---: | ---: | --- |
| Mean | `2.812500` | `5.312500` | `+2.500000` |
| Median | `2.750000` | `2.750000` | `0.000000` (unchanged) |
| Population Variance (`ddof=0`) | `1.558594` | `56.246094` | `36.09x` larger |
| Sample Variance (`ddof=1`) | `1.781250` | `64.281250` | `36.09x` larger |
| Population Std Dev (`ddof=0`) | `1.248437` | `7.499740` | `6.01x` larger |
| Sample Std Dev (`ddof=1`) | `1.334635` | `8.017559` | `6.01x` larger |

**Key Observations:**
1. **Mean shifts linearly:** Adding `+20` hours to one of 8 observations raises the mean by $20 / 8 = 2.5$ hours.
2. **Variance explodes quadratically:** Because variance squares deviations from the mean, the single `25.0` value increases population variance by more than $36\times$ (and standard deviation by $6\times$).
3. **Median stays invariant:** The median is the average of the 4th and 5th sorted observations (`2.5` and `3.0`), so modifying the largest observation leaves the median untouched at `2.75`.
4. **Data contract check:** `25.0` daily study hours is impossible in a 24-hour day, signaling a likely data-entry error or unit mismatch (e.g., weekly instead of daily hours).

---

## 13. Gradient Descent Comparison (Task 5)
Both runs start from identical parameters (`w0 = 0.0`, `b0 = 0.0`) on `(study_hours, quiz_marks)` for `500` iterations (visualized in [gradient_descent_loss.png](outputs/gradient_descent_loss.png)):

| Learning Rate | Initial Loss | Final `w` | Final `b` | Final Loss | Behavior |
| --- | ---: | ---: | ---: | ---: | --- |
| `0.01` | `4417.750000` | `13.635814` | `25.560551` | `7.359394` | Converges smoothly and monotonically |
| `0.1` | `4417.750000` | `-465633517897550.500000` | `-140549247447944.046875` | `2.157912e+30` | **Unstable (diverges exponentially)** |

**Why `0.01` performs better than `0.1`:**
- On unscaled `study_hours`, the Hessian of the 2-parameter MSE objective has maximum eigenvalue $\lambda_{\max} \approx 20.635$, which sets a strict gradient-descent stability limit of $\eta_{\max} = 2 / \lambda_{\max} \approx 0.0969$.
- Learning rate `0.01` lies well below `0.0969`, so loss decreases monotonically (`4417.75 -> 7.36`).
- Learning rate `0.1` exceeds `0.0969`, so every update overshoots the valley and amplifies error exponentially (`4417.75 -> 2.16e+30`).

---

## 14. Test Results (`TC01`–`TC06`)
All six automated tests in [test_report.txt](outputs/test_report.txt) executed and passed (`6/6 PASS`):

| Test ID | Scope | Expected | Actual | Status |
| --- | --- | --- | --- | --- |
| `TC01` | Normal dataset descriptive stats | Match manual formulas (`tol=1e-9`) | Exact match (`mean=2.8125`, `pop_var=1.558594`, etc.) | **PASS** |
| `TC02` | Outlier effect (`5.0 -> 25.0`) | Mean & variance increase; median stays `2.75` | `mean=5.3125`, `pop_var=56.246094`, `median=2.7500` | **PASS** |
| `TC03` | Constant vector `[5]*8` | `pop_std=0.0`, correlation `None` (no crash) | `pop_std=0.000000`, `correlation=None` | **PASS** |
| `TC04` | Dot product verification | Manual sum `56.000000` | `56.000000` | **PASS** |
| `TC05` | First GD step manual check | `dw=-401.5`, `db=-129.5`, `w1=4.015`, `b1=1.295` | Exact match (`dw=-401.500000`, `db=-129.500000`, `w1=4.015000`, `b1=1.295000`) | **PASS** |
| `TC06` | Loss trajectory (`0.01` vs `0.1`) | `0.01` monotonic decrease; `0.1` diverges | `0.01`: `4417.75 -> 7.3594`; `0.1`: `4417.75 -> 2.1579e+30` | **PASS** |

---

## 15. Limitations
1. **Tiny synthetic sample (`n = 8`):** Results only describe these eight synthetic observations and cannot be generalized to real student populations.
2. **Correlation is not causation:** A high Pearson $r$ (`0.994997`) indicates linear co-variation in this small synthetic dataset, not a causal effect of study hours on quiz scores.
3. **Unscaled features in gradient descent:** Because `study_hours` is unstandardized, the optimal learning rate range is narrow ($\eta < 0.0969$), and `0.01` converges slowly along the bias direction (`500` iterations reaches `MSE = 7.36` rather than the OLS minimum). Feature scaling or more iterations would speed convergence.
4. **Screenshots note:** Genuine runtime text outputs and generated PNG plots are saved under `outputs/`. No fake desktop screenshots were generated; `screenshots/` is preserved in the repository structure for optional user-captured IDE/terminal screenshots.
