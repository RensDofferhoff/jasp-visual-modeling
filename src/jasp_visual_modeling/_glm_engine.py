"""Pure NumPy/SciPy damped IRLS GLM solver for Normal, Logistic, Poisson, NegBin, and Gamma."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Literal

import numpy as np
from scipy import optimize, special, stats as sp_stats

import jasp

GlmFamily = Literal["Normal", "Logistic", "Poisson", "negativebinomial", "Gamma"]


def normalize_glm_family(raw: str) -> GlmFamily:
    s = (raw or "Normal").strip().lower().replace(" ", "").replace("_", "")
    if s in ("normal", "gaussian"):
        return "Normal"
    if s in ("logistic", "binomial", "bernoulli"):
        return "Logistic"
    if s == "poisson":
        return "Poisson"
    if s in ("negativebinomial", "negbin", "nb"):
        return "negativebinomial"
    if s == "gamma":
        return "Gamma"
    raise ValueError(f"Unsupported GLM family '{raw}'.")


def default_link_for_family(family: GlmFamily) -> str:
    return {
        "Normal": "identity",
        "Logistic": "logit",
        "Poisson": "log",
        "negativebinomial": "log",
        "Gamma": "inverse",
    }[family]


@dataclass
class GlmResult:
    family: GlmFamily
    link: str
    beta: np.ndarray  # length p (full design columns; NaN for aliased)
    se: np.ndarray
    stat: np.ndarray
    p_val: np.ndarray
    ci_lo: np.ndarray
    ci_hi: np.ndarray
    vcov: np.ndarray  # (rank, rank)
    keep_idx: list[int]
    rank: int
    n_obs: int
    df_resid: int
    df_null: int
    null_deviance: float
    deviance: float
    dispersion: float
    theta: float | None  # Negative Binomial size/dispersion parameter
    theta_se: float | None
    loglik: float
    aic: float
    bic: float
    r2_like: float  # R^2 for Normal, McFadden pseudo-R^2 otherwise
    stat_label: str  # "t" or "z"
    fitted: np.ndarray
    linear_pred: np.ndarray
    res_raw: np.ndarray
    res_dev: np.ndarray
    res_pear: np.ndarray
    converged: bool
    messages: list[str]


def link_inv(link: str, eta: np.ndarray) -> np.ndarray:
    if link == "identity":
        return eta
    if link == "logit":
        return special.expit(np.clip(eta, -30.0, 30.0))
    if link == "log":
        return np.exp(np.clip(eta, -30.0, 30.0))
    if link == "inverse":
        safe = np.where(np.abs(eta) > 1e-12, eta, np.where(eta >= 0.0, 1e-12, -1e-12))
        return 1.0 / safe
    raise ValueError(f"Unsupported link '{link}'")


def _link_fun(link: str, mu: np.ndarray) -> np.ndarray:
    if link == "identity":
        return mu
    if link == "logit":
        mc = np.clip(mu, 1e-15, 1.0 - 1e-15)
        return np.log(mc / (1.0 - mc))
    if link == "log":
        return np.log(np.maximum(mu, 1e-15))
    if link == "inverse":
        return 1.0 / np.where(np.abs(mu) > 1e-15, mu, 1e-15)
    raise ValueError(f"Unsupported link '{link}'")


def _dmu_deta(link: str, mu: np.ndarray) -> np.ndarray:
    if link == "identity":
        return np.ones_like(mu)
    if link == "logit":
        return np.maximum(mu * (1.0 - mu), 1e-15)
    if link == "log":
        return np.maximum(mu, 1e-15)
    if link == "inverse":
        return -(mu * mu)
    raise ValueError(f"Unsupported link '{link}'")


def _family_var(family: GlmFamily, mu: np.ndarray, theta: float = 1.0) -> np.ndarray:
    if family == "Normal":
        return np.ones_like(mu)
    if family == "Logistic":
        return np.maximum(mu * (1.0 - mu), 1e-15)
    if family == "Poisson":
        return np.maximum(mu, 1e-15)
    if family == "negativebinomial":
        mc = np.maximum(mu, 1e-15)
        return mc + (mc * mc) / max(theta, 1e-12)
    if family == "Gamma":
        return np.maximum(mu * mu, 1e-15)
    raise ValueError(f"Unsupported family '{family}'")


def _dev_resids(family: GlmFamily, y: np.ndarray, mu: np.ndarray, theta: float = 1.0) -> np.ndarray:
    if family == "Normal":
        return (y - mu) ** 2
    if family == "Logistic":
        mc = np.clip(mu, 1e-15, 1.0 - 1e-15)
        t1 = np.where(y > 0.0, y * np.log(np.maximum(y, 1e-15) / mc), 0.0)
        t0 = np.where(y < 1.0, (1.0 - y) * np.log(np.maximum(1.0 - y, 1e-15) / (1.0 - mc)), 0.0)
        return 2.0 * (t1 + t0)
    if family == "Poisson":
        mc = np.maximum(mu, 1e-15)
        t = np.where(y > 0.0, y * np.log(np.maximum(y, 1e-15) / mc), 0.0)
        return 2.0 * np.maximum(t - (y - mc), 0.0)
    if family == "negativebinomial":
        mc = np.maximum(mu, 1e-15)
        th = max(theta, 1e-12)
        t1 = np.where(y > 0.0, y * np.log(np.maximum(y, 1e-15) / mc), 0.0)
        t2 = (y + th) * np.log((y + th) / (mc + th))
        return 2.0 * np.maximum(t1 - t2, 0.0)
    if family == "Gamma":
        mc = np.maximum(mu, 1e-15)
        yc = np.maximum(y, 1e-15)
        return 2.0 * np.maximum(-np.log(yc / mc) + (yc - mc) / mc, 0.0)
    raise ValueError(f"Unsupported family '{family}'")


def _valid_eta(family: GlmFamily, link: str, eta: np.ndarray) -> bool:
    if not np.all(np.isfinite(eta)):
        return False
    if family == "Gamma" and link == "inverse":
        return bool(np.all(eta > 0.0))
    return True


def _valid_mu(family: GlmFamily, mu: np.ndarray) -> bool:
    if not np.all(np.isfinite(mu)):
        return False
    if family == "Logistic":
        return bool(np.all((mu > 0.0) & (mu < 1.0)))
    if family in ("Poisson", "negativebinomial", "Gamma"):
        return bool(np.all(mu > 0.0))
    return True


def _nb_loglik(y: np.ndarray, mu: np.ndarray, theta: float) -> float:
    th = max(theta, 1e-12)
    mc = np.maximum(mu, 1e-15)
    return float(
        np.sum(
            special.gammaln(y + th)
            - special.gammaln(th)
            - special.gammaln(y + 1.0)
            + th * math.log(th)
            + y * np.log(mc)
            - (y + th) * np.log(mc + th)
        )
    )


def _glm_loglik_aic_bic(
    family: GlmFamily,
    y: np.ndarray,
    mu: np.ndarray,
    dev: float,
    rank: int,
    n_obs: int,
    theta: float | None = None,
) -> tuple[float, float, float]:
    if family == "Normal":
        ll = 0.5 * (-n_obs * (math.log(2.0 * math.pi) + 1.0 - math.log(max(n_obs, 1)) + math.log(max(dev, 1e-300))))
        k_ll = rank + 1
    elif family == "Logistic":
        mc = np.clip(mu, 1e-15, 1.0 - 1e-15)
        ll = float(np.sum(y * np.log(mc) + (1.0 - y) * np.log(1.0 - mc)))
        k_ll = rank
    elif family == "Poisson":
        mc = np.maximum(mu, 1e-15)
        ll = float(np.sum(y * np.log(mc) - mc - special.gammaln(y + 1.0)))
        k_ll = rank
    elif family == "negativebinomial":
        assert theta is not None
        ll = _nb_loglik(y, mu, theta)
        k_ll = rank + 1
    elif family == "Gamma":
        disp_mle = max(dev / max(n_obs, 1), 1e-12)
        a = 1.0 / disp_mle
        ll = float(np.sum(sp_stats.gamma.logpdf(np.maximum(y, 1e-15), a=a, scale=np.maximum(mu, 1e-15) * disp_mle)))
        k_ll = rank + 1
    else:
        return math.nan, math.nan, math.nan
    aic = -2.0 * ll + 2.0 * k_ll
    bic = -2.0 * ll + math.log(max(n_obs, 1)) * k_ll
    return float(ll), float(aic), float(bic)


def _irls_core(
    Xa: np.ndarray,
    y: np.ndarray,
    family: GlmFamily,
    link: str,
    *,
    theta: float = 1.0,
    max_iter: int = 50,
    tol: float = 1e-9,
    start_beta: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, bool, np.ndarray]:
    n, rank = Xa.shape
    if rank > 0:
        col_norms = np.linalg.norm(Xa, axis=0) / math.sqrt(max(n, 1))
        col_scales = np.where((col_norms > 1e4) | ((col_norms > 0.0) & (col_norms < 1e-4)), col_norms, 1.0)
        Xs = Xa / col_scales[None, :]
    else:
        col_scales = np.ones(0, dtype=np.float64)
        Xs = Xa

    if family == "Normal" and link == "identity":
        y_abs_max = float(np.max(np.abs(y))) if y.size > 0 else 0.0
        y_scale = y_abs_max if (math.isfinite(y_abs_max) and (y_abs_max > 1e4 or (0.0 < y_abs_max < 1e-4))) else 1.0
        ys = y / y_scale
        Q_n, R_n = np.linalg.qr(Xs, mode="reduced")
        beta_s = np.linalg.solve(R_n, Q_n.T @ ys) if rank > 0 else np.zeros(0, dtype=np.float64)
        eta_s = Xs @ beta_s if rank > 0 else np.zeros(n, dtype=np.float64)
        try:
            R_inv = np.linalg.inv(R_n)
            xtwx_inv_s = R_inv @ R_inv.T
        except np.linalg.LinAlgError:
            xtwx_inv_s = np.linalg.pinv(Xs.T @ Xs)
        beta = beta_s * (y_scale / col_scales) if rank > 0 else beta_s
        eta = eta_s * y_scale
        mu = eta
        dev_final = float(np.sum((ys - eta_s) ** 2)) * (y_scale * y_scale)
        inv_c = 1.0 / col_scales if rank > 0 else np.ones(0, dtype=np.float64)
        xtwx_inv = xtwx_inv_s * np.outer(inv_c, inv_c) if rank > 0 else xtwx_inv_s
        return beta, eta, mu, dev_final, True, xtwx_inv

    start_beta_s = start_beta * col_scales if (start_beta is not None and rank > 0) else start_beta
    if family == "Logistic":
        mu = (y + 0.5) / 2.0
    elif family in ("Poisson", "negativebinomial"):
        mu = y + 0.1
    elif family == "Gamma":
        mu = np.maximum(y, 1e-4)
    else:
        mu = y.copy()

    use_start = False
    if start_beta_s is not None and rank > 0:
        eta_t = Xs @ start_beta_s
        if _valid_eta(family, link, eta_t):
            mu_t = link_inv(link, eta_t)
            if _valid_mu(family, mu_t):
                beta = start_beta_s.copy()
                eta = eta_t
                mu = mu_t
                use_start = True

    if not use_start:
        eta = _link_fun(link, mu)
        if not _valid_eta(family, link, eta) or not _valid_mu(family, link_inv(link, eta)):
            mu_fb = np.full(n, max(float(np.mean(y)), 1e-4), dtype=np.float64)
            eta = _link_fun(link, mu_fb)
            mu = link_inv(link, eta)
        beta = np.zeros(rank, dtype=np.float64)

    dev_old = float(np.sum(_dev_resids(family, y, mu, theta=theta)))
    converged = False
    for it in range(max_iter):
        jasp.check_cancelled()
        v_mu = _family_var(family, mu, theta=theta)
        dmu = _dmu_deta(link, mu)
        wt = np.maximum((dmu * dmu) / v_mu, 1e-14)
        z = eta + (y - mu) / dmu
        sq_w = np.sqrt(wt)
        try:
            beta_new, *_ = np.linalg.lstsq(Xs * sq_w[:, None], z * sq_w, rcond=None)
        except np.linalg.LinAlgError:
            break

        step = beta_new - beta
        scale = 1.0
        accepted = False
        rel = math.inf
        for _ in range(25):
            cand = beta + scale * step
            eta_c = Xs @ cand
            if _valid_eta(family, link, eta_c):
                mu_c = link_inv(link, eta_c)
                if _valid_mu(family, mu_c):
                    dev_c = float(np.sum(_dev_resids(family, y, mu_c, theta=theta)))
                    if math.isfinite(dev_c) and (
                        (it == 0 and not use_start)
                        or dev_c <= dev_old + 1e-6
                        or float(np.max(np.abs(scale * step))) < tol
                    ):
                        beta = cand
                        eta = eta_c
                        mu = mu_c
                        rel = abs(dev_c - dev_old) / (0.1 + abs(dev_c))
                        dev_old = dev_c
                        accepted = True
                        break
            scale *= 0.5
        if not accepted:
            break
        if scale == 1.0 and rel < tol:
            converged = True
            break

    eta = Xs @ beta
    mu = link_inv(link, eta)
    v_mu = _family_var(family, mu, theta=theta)
    dmu = _dmu_deta(link, mu)
    wt = np.maximum((dmu * dmu) / v_mu, 1e-14)
    _, R = np.linalg.qr(Xs * np.sqrt(wt)[:, None], mode="reduced")
    try:
        R_inv = np.linalg.inv(R)
        xtwx_inv_s = R_inv @ R_inv.T
    except np.linalg.LinAlgError:
        xtwx_inv_s = np.linalg.pinv((Xs.T * wt) @ Xs)
    beta_orig = beta / col_scales if rank > 0 else beta
    inv_c = 1.0 / col_scales if rank > 0 else np.ones(0, dtype=np.float64)
    xtwx_inv = xtwx_inv_s * np.outer(inv_c, inv_c) if rank > 0 else xtwx_inv_s
    dev_final = float(np.sum(_dev_resids(family, y, mu, theta=theta)))
    return beta_orig, eta, mu, dev_final, converged, xtwx_inv


def _estimate_nb_theta(y: np.ndarray, mu: np.ndarray) -> tuple[float, float]:
    """MLE of NB size parameter `theta` and Fisher-information SE via `scipy.optimize.minimize_scalar`."""
    res = optimize.minimize_scalar(
        lambda log_th: -_nb_loglik(y, mu, math.exp(float(log_th))),
        bounds=(math.log(1e-3), math.log(1e5)),
        method="bounded",
    )
    th = float(math.exp(res.x))
    # Observed Fisher info for theta: sum_i (psi_1(th) - psi_1(y_i + th) - 1/th + 2/(mu_i+th) - (y_i+th)/(mu_i+th)^2)
    mc = np.maximum(mu, 1e-15)
    info = float(
        np.sum(
            special.polygamma(1, th)
            - special.polygamma(1, y + th)
            - 1.0 / th
            + 2.0 / (mc + th)
            - (y + th) / ((mc + th) ** 2)
        )
    )
    se_th = 1.0 / math.sqrt(info) if info > 1e-12 else math.nan
    return th, se_th


def fit_glm(
    X: np.ndarray,
    y: np.ndarray,
    family: GlmFamily,
    *,
    link: str | None = None,
    keep_idx: list[int] | None = None,
) -> GlmResult:
    """Fit a GLM matching R `stats::glm` / `MASS::glm.nb`."""
    n, p = X.shape
    messages: list[str] = []
    if family == "Logistic":
        if not np.all((y >= 0.0) & (y <= 1.0)):
            raise ValueError("Logistic regression requires a binary (0/1) or two-level categorical outcome.")
    elif family in ("Poisson", "negativebinomial"):
        if not np.all(y >= 0.0):
            raise ValueError(f"{family} GLM requires non-negative outcome values.")
    elif family == "Gamma":
        if not np.all(y > 0.0):
            raise ValueError("Gamma GLM requires strictly positive outcome values.")

    if link is None:
        link = default_link_for_family(family)

    if keep_idx is None:
        if p > 0:
            from ._common import qr_independent_cols

            keep_idx = qr_independent_cols(X, tol=1e-7)
            if not keep_idx:
                keep_idx = [0]
        else:
            keep_idx = []
    rank = len(keep_idx)
    Xa = X[:, keep_idx] if rank > 0 else np.empty((n, 0), dtype=np.float64)

    theta_est: float | None = None
    theta_se: float | None = None

    if family == "negativebinomial":
        # Initialize from Poisson fit, then alternate IRLS & MLE theta (matching MASS::glm.nb)
        b_pois, _, mu_pois, _, _, _ = _irls_core(Xa, y, "Poisson", "log")
        theta_cur, theta_se_cur = _estimate_nb_theta(y, mu_pois)
        beta_a = b_pois
        converged = False
        for _outer in range(25):
            jasp.check_cancelled()
            beta_new, eta, mu, dev_final, conv_in, xtwx_inv = _irls_core(
                Xa, y, "negativebinomial", "log", theta=theta_cur, start_beta=beta_a
            )
            theta_new, theta_se_new = _estimate_nb_theta(y, mu)
            rel_th = abs(theta_new - theta_cur) / max(1.0, theta_cur)
            rel_b = float(np.max(np.abs(beta_new - beta_a))) if rank > 0 else 0.0
            beta_a = beta_new
            theta_cur = theta_new
            theta_se_cur = theta_se_new
            if conv_in and rel_th < 1e-6 and rel_b < 1e-6:
                converged = True
                break
        theta_est = theta_cur
        theta_se = theta_se_cur
    else:
        beta_a, eta, mu, dev_final, converged, xtwx_inv = _irls_core(Xa, y, family, link)
        # Safe fallback for Gamma inverse link if initial linear predictor crosses zero
        if family == "Gamma" and link == "inverse" and (not converged or not np.all(np.isfinite(mu)) or not np.all(mu > 0.0)):
            b_log, eta_log, mu_log, dev_log, conv_log, xtwx_log = _irls_core(Xa, y, "Gamma", "log")
            if conv_log and np.all(np.isfinite(mu_log)) and np.all(mu_log > 0.0):
                link = "log"
                beta_a, eta, mu, dev_final, converged, xtwx_inv = b_log, eta_log, mu_log, dev_log, conv_log, xtwx_log
                messages.append("Inverse link did not remain strictly positive; automatically fell back to log link.")

    if not converged:
        messages.append("IRLS did not strictly reach convergence tolerance; showing best iterate.")

    # Null model (intercept-only) deviance and log-likelihood
    th_arg = theta_est if theta_est is not None else 1.0
    if family == "Normal":
        mu_null = np.full(n, float(np.mean(y)), dtype=np.float64)
    else:
        mu_null = np.full(n, max(float(np.mean(y)), 1e-12), dtype=np.float64)
        if family == "Logistic":
            mu_null = np.clip(mu_null, 1e-15, 1.0 - 1e-15)
    null_dev = float(np.sum(_dev_resids(family, y, mu_null, theta=th_arg)))
    ll_null, _, _ = _glm_loglik_aic_bic(family, y, mu_null, null_dev, 1, n, theta=theta_est)
    ll_full, aic, bic = _glm_loglik_aic_bic(family, y, mu, dev_final, rank, n, theta=theta_est)

    v_mu = _family_var(family, mu, theta=th_arg)
    res_pear = (y - mu) / np.sqrt(v_mu)
    d_i = _dev_resids(family, y, mu, theta=th_arg)
    res_dev = np.sign(y - mu) * np.sqrt(np.maximum(d_i, 0.0))
    res_raw = y - mu

    df_r = n - rank
    df_null = max(n - 1, 0)
    est_disp = family in ("Normal", "Gamma")
    disp = float(np.sum(res_pear * res_pear) / df_r) if (est_disp and df_r > 0) else 1.0
    vcov_a = disp * xtwx_inv

    beta = np.full(p, math.nan, dtype=np.float64)
    se = np.full(p, math.nan, dtype=np.float64)
    stat_v = np.full(p, math.nan, dtype=np.float64)
    p_val = np.full(p, math.nan, dtype=np.float64)
    ci_lo = np.full(p, math.nan, dtype=np.float64)
    ci_hi = np.full(p, math.nan, dtype=np.float64)

    stat_label = "t" if est_disp else "z"
    crit_v = float(sp_stats.t.ppf(0.975, df=max(df_r, 1))) if est_disp else float(sp_stats.norm.ppf(0.975))

    for loc, orig in enumerate(keep_idx):
        b_j = float(beta_a[loc])
        s_j = math.sqrt(max(float(vcov_a[loc, loc]), 0.0))
        t_j = b_j / s_j if (math.isfinite(s_j) and s_j > 0.0) else math.nan
        if math.isfinite(t_j):
            pv = (
                float(2.0 * sp_stats.t.sf(abs(t_j), df=max(df_r, 1)))
                if est_disp
                else float(2.0 * sp_stats.norm.sf(abs(t_j)))
            )
        else:
            pv = math.nan
        beta[orig] = b_j
        se[orig] = s_j
        stat_v[orig] = t_j
        p_val[orig] = pv
        ci_lo[orig] = b_j - crit_v * s_j
        ci_hi[orig] = b_j + crit_v * s_j

    if family == "Normal":
        r2_like = 1.0 - dev_final / null_dev if null_dev > 0.0 else 0.0
    else:
        r2_like = 1.0 - (ll_full / ll_null) if (math.isfinite(ll_null) and abs(ll_null) > 1e-12) else math.nan

    return GlmResult(
        family=family,
        link=link,
        beta=beta,
        se=se,
        stat=stat_v,
        p_val=p_val,
        ci_lo=ci_lo,
        ci_hi=ci_hi,
        vcov=vcov_a,
        keep_idx=keep_idx,
        rank=rank,
        n_obs=n,
        df_resid=df_r,
        df_null=df_null,
        null_deviance=null_dev,
        deviance=dev_final,
        dispersion=disp,
        theta=theta_est,
        theta_se=theta_se,
        loglik=ll_full,
        aic=aic,
        bic=bic,
        r2_like=float(r2_like) if math.isfinite(r2_like) else math.nan,
        stat_label=stat_label,
        fitted=mu,
        linear_pred=eta,
        res_raw=res_raw,
        res_dev=res_dev,
        res_pear=res_pear,
        converged=converged,
        messages=messages,
    )
