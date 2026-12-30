"""
Beer-Lambert Calibration Curve & Residual Analysis (Synthetic Demo Data)
----------------------------------------------------------------------
Demonstrates weighted/ordinary linear regression, R^2, residual diagnostics,
LOD/LOQ estimation, and propagated concentration uncertainty for UV-Vis data.
"""

import numpy as np
from scipy import stats


def fit_beer_lambert(concentrations_mg_l: np.ndarray, absorbances: np.ndarray) -> dict:
    """Fit A = slope * C + intercept and compute calibration diagnostics."""
    c = np.asarray(concentrations_mg_l, dtype=float)
    a = np.asarray(absorbances, dtype=float)

    if c.ndim != 1 or a.ndim != 1 or len(c) != len(a) or len(c) < 3:
        raise ValueError("Provide matching 1D arrays of at least 3 calibration points.")

    result = stats.linregress(c, a)
    slope = float(result.slope)
    intercept = float(result.intercept)
    r_value = float(result.rvalue)
    r_squared = r_value**2

    predicted = slope * c + intercept
    residuals = a - predicted

    n = len(c)
    dof = n - 2
    s_yx = float(np.sqrt(np.sum(residuals**2) / dof))  # Standard error of regression

    # ICH Q2(R1)-style LOD and LOQ estimates from calibration curve
    lod = 3.3 * s_yx / slope
    loq = 10.0 * s_yx / slope

    return {
        "slope": slope,
        "intercept": intercept,
        "r_squared": r_squared,
        "std_err_regression": s_yx,
        "lod_mg_l": lod,
        "loq_mg_l": loq,
        "residuals": residuals,
    }


def predict_concentration(absorbance_sample: float, fit: dict, c_cal: np.ndarray, a_cal: np.ndarray) -> tuple[float, float]:
    """Estimate sample concentration and approximate 1-sigma uncertainty (calibration inverse)."""
    slope = fit["slope"]
    intercept = fit["intercept"]
    s_yx = fit["std_err_regression"]

    c_est = (absorbance_sample - intercept) / slope

    n = len(c_cal)
    c_mean = np.mean(c_cal)
    s_cc = np.sum((c_cal - c_mean) ** 2)

    # Propagated standard error for a single unknown measurement
    se_c = (s_yx / slope) * np.sqrt(1.0 / n + ((absorbance_sample - np.mean(a_cal)) ** 2) / (slope**2 * s_cc))
    return float(c_est), float(se_c)


def main() -> None:
    rng = np.random.default_rng(42)

    # Synthetic calibration standards (mg/L) and UV-Vis absorbances
    c_standards = np.array([1.0, 2.0, 5.0, 10.0, 15.0, 20.0])
    true_slope = 0.042
    true_intercept = 0.008
    noise = rng.normal(loc=0.0, scale=0.004, size=len(c_standards))
    absorbances = true_slope * c_standards + true_intercept + noise

    fit = fit_beer_lambert(c_standards, absorbances)

    print("=== Beer-Lambert Calibration Summary (Synthetic Data) ===")
    print(f"Slope (apparent absorptivity): {fit['slope']:.5f} L/mg")
    print(f"Intercept:                     {fit['intercept']:.5f}")
    print(f"R^2:                           {fit['r_squared']:.6f}")
    print(f"Residual std err (s_y/x):      {fit['std_err_regression']:.5f}")
    print(f"Estimated LOD:                 {fit['lod_mg_l']:.3f} mg/L")
    print(f"Estimated LOQ:                 {fit['loq_mg_l']:.3f} mg/L")

    print("\nResiduals (A_obs - A_pred):")
    for c_val, res in zip(c_standards, fit["residuals"]):
        print(f"  C = {c_val:5.1f} mg/L -> residual = {res:+.5f}")

    # Example unknown sample check
    sample_abs = 0.430
    c_hat, c_unc = predict_concentration(sample_abs, fit, c_standards, absorbances)
    print(f"\nUnknown sample (A = {sample_abs:.3f}): {c_hat:.2f} +/- {c_unc:.2f} mg/L (1-sigma)")


if __name__ == "__main__":
    main()
