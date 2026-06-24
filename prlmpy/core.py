"""prlmpy — Pseudo-observation Regularized LM (exact Python port of the R package
`prlm`, https://github.com/georgeberry/prlm).

Fit OLS while adding `p` pseudo-observations that regularize every coefficient toward
zero, scaled so the implied prior is ~ N(0, 1) on each coefficient.

Method (Gelman et al., *Bayesian Data Analysis* 3e, §14.8 "Including Numerical Prior
Information"): fit plain OLS to get the regression standard error

    sigma = sqrt( SSR / df_residual )          # df_residual = n - rank(X)

then augment the system with `sigma * I_p` rows under X and `p` zeros under y:

    X_aug = [[ X       ],      y_aug = [[ y      ],
             [ sigma*I ]]               [ 0_p    ]]

and refit OLS (or WLS). This is exactly ridge regression with penalty lambda = sigma**2
on EVERY coefficient (the identity is the full p x p, so the intercept is shrunk too),
which corresponds to a beta ~ N(0, 1) prior. The insight: one pseudo-observation per
coefficient is a *weak* prior — if a coefficient doesn't survive a single pseudo-obs,
be skeptical of it.

Faithful detail preserved from the R source: `sigma` is computed from the UNWEIGHTED
OLS fit even when `weights` are supplied; the weights are applied only to the final
augmented fit (the pseudo-rows get weight 1).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm


def _sigma_unweighted(X: np.ndarray, y: np.ndarray) -> tuple[float, int]:
    """Regression standard error from the UNWEIGHTED OLS fit: sqrt(SSR / (n - rank)).
    Matches R `prlm`, which calls `lm.fit(x, y)` (no weights) to get sigma."""
    beta, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    df_resid = X.shape[0] - rank
    if df_resid <= 0:
        raise ValueError(f"non-positive residual df ({df_resid}); n must exceed rank(X)")
    return float(np.sqrt(float(resid @ resid) / df_resid)), int(rank)


class PrlmResults:
    """Thin wrapper over the statsmodels ``RegressionResults`` fit on the pseudo-
    augmented system. Delegates every statsmodels attribute/method (``params``,
    ``bse``, ``tvalues``, ``pvalues``, ``rsquared``, ``conf_int()``, ``summary()``,
    ``predict()`` ...) and adds prlm-specific extras.

    Note: statsmodels inference (SE/t/p, R^2) is computed on the AUGMENTED system
    (n + p rows) — exactly as R's `prlm` returns an `lm` object fit on the augmented
    data. Use ``fitted_original`` / ``resid_original`` for the original n rows only.
    """

    def __init__(self, res, sigma: float, n_original: int, X_original: np.ndarray, y_original: np.ndarray):
        self._res = res
        self.sigma = float(sigma)
        self.lam = float(sigma ** 2)          # equivalent ridge penalty (lambda = sigma^2)
        self.n_original = int(n_original)
        self._X = X_original
        self._y = y_original

    def __getattr__(self, name):              # delegate everything else to statsmodels
        return getattr(self._res, name)

    @property
    def fitted_original(self) -> np.ndarray:
        return self._X @ np.asarray(self._res.params)

    @property
    def resid_original(self) -> np.ndarray:
        return self._y - self.fitted_original

    @property
    def statsmodels_results(self):
        return self._res

    def __repr__(self) -> str:
        return f"<PrlmResults sigma={self.sigma:.6g} lam={self.lam:.6g} n_original={self.n_original}>"


def prlm_fit(X, y, weights=None, names=None, add_intercept: bool = True) -> PrlmResults:
    """Matrix interface. Fit prlm on a design matrix `X` (n x k) and response `y`.

    Parameters
    ----------
    X : array-like (n, k) or (n,)
    y : array-like (n,)
    weights : array-like (n,), optional — weighted least squares on the data rows
        (pseudo-rows always get weight 1). `sigma` is still computed unweighted.
    names : list[str], optional — column names for the (pre-intercept) columns of X.
    add_intercept : bool, default True — prepend an intercept column (like `lm`'s
        default). Set False if `X` already contains an intercept column.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    y = np.asarray(y, dtype=float).ravel()
    if X.shape[0] != y.shape[0]:
        raise ValueError(f"X has {X.shape[0]} rows but y has {y.shape[0]}")

    if add_intercept:
        X = np.column_stack([np.ones(X.shape[0]), X])
        names = (["Intercept"] + list(names)) if names is not None else None

    n, p = X.shape
    sigma, _ = _sigma_unweighted(X, y)

    X_aug = np.vstack([X, sigma * np.eye(p)])
    y_aug = np.concatenate([y, np.zeros(p)])
    w_aug = None
    if weights is not None:
        w = np.asarray(weights, dtype=float).ravel()
        if w.shape[0] != n:
            raise ValueError(f"weights has {w.shape[0]} entries but X has {n} rows")
        w_aug = np.concatenate([w, np.ones(p)])

    if names is None:
        cols = (["Intercept"] + [f"x{i}" for i in range(1, p)]) if add_intercept else [f"x{i}" for i in range(p)]
    else:
        cols = list(names)
    Xa = pd.DataFrame(X_aug, columns=cols)

    model = sm.OLS(y_aug, Xa) if w_aug is None else sm.WLS(y_aug, Xa, weights=w_aug)
    return PrlmResults(model.fit(), sigma=sigma, n_original=n, X_original=X, y_original=y)


def prlm(formula: str, data: pd.DataFrame, weights=None) -> PrlmResults:
    """Formula interface, mirroring R's ``prlm(y ~ x, data)``.

    Uses patsy to build the design matrix (intercept included by default, exactly
    like R/`lm`). Factor/categorical handling follows patsy's treatment contrasts.
    """
    from patsy import dmatrices

    y_df, X_df = dmatrices(formula, data, return_type="dataframe")
    yv = np.asarray(y_df).ravel()
    Xv = np.asarray(X_df)
    # patsy already includes the Intercept column → do not add another.
    return prlm_fit(Xv, yv, weights=weights, names=list(X_df.columns), add_intercept=False)
