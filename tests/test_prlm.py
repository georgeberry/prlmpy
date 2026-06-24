"""Tests for prlmpy — mirrors the R package's test-prlm.R plus ridge-equivalence and
weighted checks. Run: uv run --with statsmodels --with pytest pytest tests/ -q
"""
import numpy as np
import pandas as pd
import pytest

from prlmpy import prlm, prlm_fit


def _manual_prlm_coef(X, y, weights=None):
    """The exact augmented-OLS the R test reconstructs by hand."""
    n, p = X.shape
    beta0, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta0
    sigma = np.sqrt((resid @ resid) / (n - rank))
    X_aug = np.vstack([X, sigma * np.eye(p)])
    y_aug = np.concatenate([y, np.zeros(p)])
    if weights is None:
        beta, _, _, _ = np.linalg.lstsq(X_aug, y_aug, rcond=None)
    else:
        w = np.concatenate([weights, np.ones(p)])
        W = np.sqrt(w)[:, None]
        beta, _, _, _ = np.linalg.lstsq(X_aug * W, y_aug * np.sqrt(w), rcond=None)
    return beta, sigma


def test_matches_manual_augmented_ols():
    # mirrors test_that("prlm matches manual augmented lm ...")
    rng = np.random.default_rng(1)
    n = 100
    df = pd.DataFrame({"x": rng.normal(size=n), "y": rng.normal(size=n)})
    fit = prlm("y ~ x", df)

    X = np.column_stack([np.ones(n), df["x"].to_numpy()])
    y = df["y"].to_numpy()
    beta_manual, sigma = _manual_prlm_coef(X, y)

    # 1. coefficients match
    assert np.allclose(np.asarray(fit.params), beta_manual, atol=1e-8)
    # 2. fitted on original rows match X @ beta
    assert np.allclose(fit.fitted_original, X @ beta_manual, atol=1e-8)
    # 3. residuals on original rows match
    assert np.allclose(fit.resid_original, y - X @ beta_manual, atol=1e-8)
    # sigma / lambda exposed correctly
    assert abs(fit.sigma - sigma) < 1e-12
    assert abs(fit.lam - sigma ** 2) < 1e-12


def test_equals_ridge_lambda_sigma_squared():
    """prlm is exactly ridge with lambda = sigma^2 on EVERY coef (intercept too)."""
    rng = np.random.default_rng(7)
    n, k = 200, 4
    Xraw = rng.normal(size=(n, k))
    y = Xraw @ np.array([1.5, -2.0, 0.0, 0.7]) + rng.normal(size=n)
    fit = prlm_fit(Xraw, y, add_intercept=True)

    X = np.column_stack([np.ones(n), Xraw])
    sigma = fit.sigma
    lam = sigma ** 2
    beta_ridge = np.linalg.solve(X.T @ X + lam * np.eye(k + 1), X.T @ y)
    assert np.allclose(np.asarray(fit.params), beta_ridge, atol=1e-8)


def test_weighted_matches_manual():
    rng = np.random.default_rng(3)
    n = 150
    x = rng.normal(size=n)
    y = 1.0 + 0.8 * x + rng.normal(size=n)
    w = rng.uniform(0.2, 3.0, size=n)
    df = pd.DataFrame({"x": x, "y": y})
    fit = prlm("y ~ x", df, weights=w)

    X = np.column_stack([np.ones(n), x])
    beta_manual, _ = _manual_prlm_coef(X, y, weights=w)
    assert np.allclose(np.asarray(fit.params), beta_manual, atol=1e-8)


def test_shrinks_toward_zero_vs_ols():
    """Every |coef| should shrink relative to plain OLS (weak N(0,1) prior)."""
    rng = np.random.default_rng(11)
    n, k = 80, 5
    X = rng.normal(size=(n, k))
    y = X @ np.array([3.0, -1.0, 2.0, 0.0, 1.0]) + rng.normal(size=n)
    ols, _, _, _ = np.linalg.lstsq(np.column_stack([np.ones(n), X]), y, rcond=None)
    fit = prlm_fit(X, y, add_intercept=True)
    reg = np.asarray(fit.params)
    # non-intercept coefs strictly shrink in magnitude
    assert np.all(np.abs(reg[1:]) <= np.abs(ols[1:]) + 1e-9)
    assert np.any(np.abs(reg[1:]) < np.abs(ols[1:]) - 1e-6)


def test_inference_available():
    rng = np.random.default_rng(5)
    n = 120
    df = pd.DataFrame({"x": rng.normal(size=n)})
    df["y"] = 0.5 + 1.2 * df["x"] + rng.normal(size=n)
    fit = prlm("y ~ x", df)
    # statsmodels inference delegates through the wrapper
    assert hasattr(fit, "bse") and hasattr(fit, "tvalues") and hasattr(fit, "pvalues")
    assert 0.0 <= fit.rsquared <= 1.0
    assert fit.pvalues["x"] < 1e-6  # strong true effect
    assert fit.summary() is not None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
