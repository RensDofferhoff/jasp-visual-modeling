"""Linear Mixed Model adapter delegating profiled REML/ML Cholesky fitting & Satterthwaite df to `jasp_stats.lmm`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

import jasp
from jasp_stats.lmm import RandomEffectBlock, fit_lmm as _core_fit_lmm


@dataclass
class RandomBlock:
    group_name: str
    group_levels: list[str]
    group_idx: np.ndarray  # (n_obs,) ints in 0..n_groups-1
    term_labels: list[str]  # length q (e.g. ["Intercept", "time"])
    z_rows: np.ndarray  # (n_obs, q)

    @property
    def n_groups(self) -> int:
        return len(self.group_levels)

    @property
    def q(self) -> int:
        return int(self.z_rows.shape[1])


@dataclass
class LmmResult:
    beta: np.ndarray
    se: np.ndarray
    t_val: np.ndarray
    df_satt: np.ndarray
    p_val: np.ndarray
    ci_lo: np.ndarray
    ci_hi: np.ndarray
    vcov: np.ndarray
    sigma: float
    sigma2: float
    theta: np.ndarray
    psi: np.ndarray  # (q, q) covariance matrix for primary random block
    ranef_b: np.ndarray  # (n_groups, q) BLUPs
    fitted_cond: np.ndarray
    fitted_marg: np.ndarray
    residuals: np.ndarray
    reml_crit: float
    loglik: float
    aic: float
    bic: float
    icc_null: float
    r2_marginal: float
    r2_conditional: float
    keep_cols: list[int]
    n_obs: int
    n_groups: int
    is_singular: bool
    converged: bool
    messages: list[str]


def fit_lmm(
    X_full: np.ndarray,
    y: np.ndarray,
    block: RandomBlock,
    *,
    reml: bool = True,
    keep_cols: Sequence[int] | None = None,
) -> LmmResult:
    """Fit a single-grouping-factor Linear Mixed Model via `jasp_stats.lmm.fit_lmm`."""
    n_obs = len(y)
    keep_list = list(range(X_full.shape[1])) if keep_cols is None else list(keep_cols)
    X = X_full[:, keep_list] if keep_list else np.empty((n_obs, 0), dtype=np.float64)
    p = X.shape[1]
    jg = block.n_groups
    q = block.q

    if jg < 2:
        raise ValueError("Random grouping variable must have at least 2 distinct clusters.")
    if n_obs <= p + 1:
        raise ValueError("Insufficient observations relative to fixed-effect parameters.")

    re_blk = RandomEffectBlock(
        group_name=block.group_name,
        group_levels=list(block.group_levels),
        group_idx=block.group_idx,
        z_rows=block.z_rows,
        term_names=list(block.term_labels),
        correlated=True,
    )
    res = _core_fit_lmm(
        X,
        y,
        re_blk,
        reml=reml,
        compute_satterthwaite=True,
        check_identifiability=False,
        polish=True,
        check_cancelled=jasp.check_cancelled,
    )

    eff_keep = [keep_list[int(i)] for i in res.keep_cols.tolist()]
    psi = np.asarray(res.var_corr[0]["cov_matrix"], dtype=np.float64)
    b_mat = np.asarray(res.ranef[0]["estimates"], dtype=np.float64)

    messages = list(res.messages)
    if res.is_singular:
        messages.append(
            "Boundary (singular) fit: one or more random-effect variance components are near zero or perfectly correlated."
        )
    if not res.converged:
        messages.append(
            "REML/ML optimizer did not strictly satisfy gradient tolerances; results are best iterate."
        )

    # Exact scale-invariant ICC from intercept-only null random-intercept model: theta0^2 / (theta0^2 + 1)
    if p == 1 and q == 1 and np.allclose(X[:, 0], 1.0) and np.allclose(block.z_rows[:, 0], 1.0):
        th0 = float(res.theta[0]) if len(res.theta) > 0 else 0.0
    else:
        null_blk = RandomEffectBlock(
            group_name=block.group_name,
            group_levels=list(block.group_levels),
            group_idx=block.group_idx,
            z_rows=np.ones((n_obs, 1), dtype=np.float64),
            term_names=["Intercept"],
            correlated=True,
        )
        null_res = _core_fit_lmm(
            np.ones((n_obs, 1), dtype=np.float64),
            y,
            null_blk,
            reml=True,
            compute_satterthwaite=False,
            check_identifiability=False,
            polish=True,
            check_cancelled=jasp.check_cancelled,
        )
        th0 = float(null_res.theta[0]) if len(null_res.theta) > 0 else 0.0
    icc_null = (th0 * th0) / (th0 * th0 + 1.0) if (th0 * th0 + 1.0) > 0.0 else 0.0

    return LmmResult(
        beta=res.beta,
        se=res.se,
        t_val=res.t_val,
        df_satt=res.df_satt,
        p_val=res.p_val,
        ci_lo=res.ci_lo,
        ci_hi=res.ci_hi,
        vcov=res.vcov,
        sigma=res.sigma,
        sigma2=res.sigma2,
        theta=res.theta,
        psi=psi,
        ranef_b=b_mat,
        fitted_cond=res.fitted,
        fitted_marg=res.fitted_marginal,
        residuals=res.residuals,
        reml_crit=res.deviance_or_reml,
        loglik=res.loglik,
        aic=res.aic,
        bic=res.bic,
        icc_null=float(icc_null),
        r2_marginal=res.r2_marginal,
        r2_conditional=res.r2_conditional,
        keep_cols=eff_keep,
        n_obs=res.n_obs,
        n_groups=jg,
        is_singular=res.is_singular,
        converged=res.converged,
        messages=messages,
    )
