"""GLM solver adapter delegating Normal, Logistic, Poisson, and Gamma IRLS to `jasp_stats.glm`
(plus MASS::glm.nb Negative Binomial outer-loop theta MLE).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import numpy as np
from scipy import optimize, special, stats as sp_stats

import jasp
from jasp_stats.design import qr_independent_cols
from jasp_stats.glm import (
    deviance_resid,
    dmu_deta,
    fit_glm_irls,
    link_fun,
    link_inv as _core_link_inv,
    variance_fun,
)

GlmFamily = Literal["Normal", "Logistic", "Poisson", "negativebinomial", "Gamma"]

_CORE_FAMILY_MAP: dict[str, str] = {
    "Normal": "gaussian",
    "Logistic": "binomial",
    "Poisson": "poisson",
    "Gamma": "gamma",
}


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


def link_inv(link: str, eta: np.ndarray) -> np.ndarray:
    return np.asarray(_core_link_inv(link, eta), dtype=np.float64)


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


# ── Negative Binomial (`MASS::glm.nb`) Extension ─────────────────────────────


def _nb_dev_resids(y: np.ndarray, mu: np.ndarray, theta: float) -> np.ndarray:
    mc = np.maximum(mu, 1e-15)
    th = max(theta, 1e-12)
    t1 = np.where(y > 0.0, y * np.log(np.maximum(y, 1e-15) / mc), 0.0)
    t2 = (y + th) * np.log((y + th) / (mc + th))
    return 2.0 * np.maximum(t1 - t2, 0.0)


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


def _estimate_nb_theta(y: np.ndarray, mu: np.ndarray) -> tuple[float, float]:
    """MLE of NB size parameter `theta` and Fisher-information SE via `scipy.optimize.minimize_scalar`."""
    res = optimize.minimize_scalar(
        lambda log_th: -_nb_loglik(y, mu, math.exp(float(log_th))),
        bounds=(math.log(1e-3), math.log(1e5)),
        method="bounded",
    )
    th = float(math.exp(res.x))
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


def _irls_nb(
    Xa: np.ndarray,
    y: np.ndarray,
    theta: float,
    *,
    start_beta: np.ndarray | None = None,
    max_iter: int = 50,
    tol: float = 1e-9,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, bool, np.ndarray]:
    n, rank = Xa.shape
    if rank > 0:
        col_norms = np.linalg.norm(Xa, axis=0) / math.sqrt(max(n, 1))
        col_scales = np.where((col_norms > 1e4) | ((col_norms > 0.0) & (col_norms < 1e-4)), col_norms, 1.0)
        Xs = Xa / col_scales[None, :]
    else:
        col_scales = np.ones(0, dtype=np.float64)
        Xs = Xa

    start_beta_s = start_beta * col_scales if (start_beta is not None and rank > 0) else start_beta
    use_start = False
    if start_beta_s is not None and rank > 0:
        eta_t = Xs @ start_beta_s
        if bool(np.all(np.isfinite(eta_t))):
            mu_t = link_inv("log", eta_t)
            if bool(np.all(np.isfinite(mu_t))) and bool(np.all(mu_t > 0.0)):
                beta = start_beta_s.copy()
                eta = eta_t
                mu = mu_t
                use_start = True

    if not use_start:
        mu = y + 0.1
        eta = np.asarray(link_fun("log", mu), dtype=np.float64)
        beta = np.zeros(rank, dtype=np.float64)

    dev_old = float(np.sum(_nb_dev_resids(y, mu, theta)))
    converged = False
    th = max(theta, 1e-12)
    for it in range(max_iter):
        jasp.check_cancelled()
        mc = np.maximum(mu, 1e-15)
        v_mu = mc + (mc * mc) / th
        dmu = np.asarray(dmu_deta("log", eta, mu), dtype=np.float64)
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
            if bool(np.all(np.isfinite(eta_c))):
                mu_c = link_inv("log", eta_c)
                if bool(np.all(np.isfinite(mu_c))) and bool(np.all(mu_c > 0.0)):
                    dev_c = float(np.sum(_nb_dev_resids(y, mu_c, theta)))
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
    mu = link_inv("log", eta)
    mc = np.maximum(mu, 1e-15)
    v_mu = mc + (mc * mc) / th
    dmu = np.asarray(dmu_deta("log", eta, mu), dtype=np.float64)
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
    dev_final = float(np.sum(_nb_dev_resids(y, mu, theta)))
    return beta_orig, eta, mu, dev_final, converged, xtwx_inv


def _assemble_coef_stats(
    p: int,
    keep_idx: list[int],
    beta_a: np.ndarray,
    vcov_a: np.ndarray,
    df_r: int,
    est_disp: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    beta = np.full(p, math.nan, dtype=np.float64)
    se = np.full(p, math.nan, dtype=np.float64)
    stat_v = np.full(p, math.nan, dtype=np.float64)
    p_val = np.full(p, math.nan, dtype=np.float64)
    ci_lo = np.full(p, math.nan, dtype=np.float64)
    ci_hi = np.full(p, math.nan, dtype=np.float64)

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
    return beta, se, stat_v, p_val, ci_lo, ci_hi


def fit_glm(
    X: np.ndarray,
    y: np.ndarray,
    family: GlmFamily,
    *,
    link: str | None = None,
    keep_idx: list[int] | None = None,
) -> GlmResult:
    """Fit a GLM matching R `stats::glm` (via `jasp_stats.glm.fit_glm_irls`) / `MASS::glm.nb`."""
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
            keep_idx = qr_independent_cols(X, tol=1e-7)
            if not keep_idx:
                keep_idx = [0]
        else:
            keep_idx = []
    rank = len(keep_idx)
    Xa = X[:, keep_idx] if rank > 0 else np.empty((n, 0), dtype=np.float64)

    if family == "negativebinomial":
        pois_init = fit_glm_irls(
            Xa, y, family="poisson", link="log", check_cancelled=jasp.check_cancelled
        )
        b_pois = pois_init.coef if rank > 0 else np.zeros(0, dtype=np.float64)
        theta_cur, theta_se_cur = _estimate_nb_theta(y, pois_init.fitted)
        beta_a = np.where(np.isfinite(b_pois), b_pois, 0.0)
        converged = False
        eta = pois_init.eta
        mu = pois_init.fitted
        dev_final = float(np.sum(_nb_dev_resids(y, mu, theta_cur)))
        xtwx_inv = np.zeros((rank, rank), dtype=np.float64)
        for _outer in range(25):
            jasp.check_cancelled()
            beta_new, eta, mu, dev_final, conv_in, xtwx_inv = _irls_nb(
                Xa, y, theta_cur, start_beta=beta_a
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

        if not converged:
            messages.append("IRLS did not strictly reach convergence tolerance; showing best iterate.")

        mu_null = np.full(n, max(float(np.mean(y)), 1e-12), dtype=np.float64)
        # Match R MASS::glm.nb: null.deviance uses full-model theta_cur, whereas McFadden R^2
        # compares logLik(fit) against logLik(MASS::glm.nb(y ~ 1)) with its own refitted theta_null.
        null_dev = float(np.sum(_nb_dev_resids(y, mu_null, theta_cur)))
        theta_null, _ = _estimate_nb_theta(y, mu_null)
        ll_null = _nb_loglik(y, mu_null, theta_null)
        ll_full = _nb_loglik(y, mu, theta_cur)
        k_ll = rank + 1
        aic = -2.0 * ll_full + 2.0 * k_ll
        bic = -2.0 * ll_full + math.log(max(n, 1)) * k_ll

        mc = np.maximum(mu, 1e-15)
        v_mu = mc + (mc * mc) / max(theta_cur, 1e-12)
        res_raw = y - mu
        res_pear = res_raw / np.sqrt(v_mu)
        d_i = _nb_dev_resids(y, mu, theta_cur)
        res_dev = np.sign(res_raw) * np.sqrt(np.maximum(d_i, 0.0))

        df_r = n - rank
        df_null = max(n - 1, 0)
        beta, se, stat_v, p_val, ci_lo, ci_hi = _assemble_coef_stats(
            p, keep_idx, beta_a, xtwx_inv, df_r, est_disp=False
        )
        r2_like = 1.0 - (ll_full / ll_null) if (math.isfinite(ll_null) and abs(ll_null) > 1e-12) else math.nan

        return GlmResult(
            family=family,
            link="log",
            beta=beta,
            se=se,
            stat=stat_v,
            p_val=p_val,
            ci_lo=ci_lo,
            ci_hi=ci_hi,
            vcov=xtwx_inv,
            keep_idx=keep_idx,
            rank=rank,
            n_obs=n,
            df_resid=df_r,
            df_null=df_null,
            null_deviance=null_dev,
            deviance=dev_final,
            dispersion=1.0,
            theta=theta_cur,
            theta_se=theta_se_cur,
            loglik=ll_full,
            aic=aic,
            bic=bic,
            r2_like=float(r2_like) if math.isfinite(r2_like) else math.nan,
            stat_label="z",
            fitted=mu,
            linear_pred=eta,
            res_raw=res_raw,
            res_dev=res_dev,
            res_pear=res_pear,
            converged=converged,
            messages=messages,
        )

    # Delegate Normal / Logistic / Poisson / Gamma directly to `jasp_stats.glm.fit_glm_irls`
    fam_core = _CORE_FAMILY_MAP[family]
    irls = fit_glm_irls(
        Xa,
        y,
        family=fam_core,
        link=link,
        check_cancelled=jasp.check_cancelled,
    )
    if (
        family == "Gamma"
        and link == "inverse"
        and (not irls.converged or not bool(np.all(np.isfinite(irls.fitted))) or not bool(np.all(irls.fitted > 0.0)))
    ):
        irls_log = fit_glm_irls(
            Xa,
            y,
            family="gamma",
            link="log",
            check_cancelled=jasp.check_cancelled,
        )
        if irls_log.converged and bool(np.all(np.isfinite(irls_log.fitted))) and bool(np.all(irls_log.fitted > 0.0)):
            link = "log"
            irls = irls_log
            messages.append("Inverse link did not remain strictly positive; automatically fell back to log link.")

    if not irls.converged:
        messages.append("IRLS did not strictly reach convergence tolerance; showing best iterate.")

    sub_keep = irls.keep_idx if irls.keep_idx is not None else list(range(rank))
    eff_keep = [keep_idx[i] for i in sub_keep]
    eff_rank = len(eff_keep)
    beta_a = irls.coef[sub_keep] if eff_rank > 0 else np.empty(0, dtype=np.float64)
    vcov_a = irls.cov[np.ix_(sub_keep, sub_keep)] if eff_rank > 0 else np.empty((0, 0), dtype=np.float64)

    est_disp = family in ("Normal", "Gamma")
    df_r = n - eff_rank
    df_null = max(n - 1, 0)
    beta, se, stat_v, p_val, ci_lo, ci_hi = _assemble_coef_stats(
        p, eff_keep, beta_a, vcov_a, df_r, est_disp=est_disp
    )

    mu = irls.fitted
    res_raw = y - mu
    v_mu = np.asarray(variance_fun(fam_core, mu), dtype=np.float64)
    res_pear = res_raw / np.sqrt(v_mu)
    res_dev = deviance_resid(fam_core, y, mu)

    if family == "Normal":
        r2_like = 1.0 - irls.deviance / irls.null_deviance if irls.null_deviance > 0.0 else 0.0
    else:
        null_fit = fit_glm_irls(
            np.ones((n, 1), dtype=np.float64),
            y,
            family=fam_core,
            link=link,
            check_cancelled=jasp.check_cancelled,
        )
        ll_null = null_fit.loglik
        r2_like = 1.0 - (irls.loglik / ll_null) if (math.isfinite(ll_null) and abs(ll_null) > 1e-12) else math.nan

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
        keep_idx=eff_keep,
        rank=eff_rank,
        n_obs=n,
        df_resid=df_r,
        df_null=df_null,
        null_deviance=irls.null_deviance,
        deviance=irls.deviance,
        dispersion=irls.dispersion,
        theta=None,
        theta_se=None,
        loglik=irls.loglik,
        aic=irls.aic,
        bic=irls.bic,
        r2_like=float(r2_like) if math.isfinite(r2_like) else math.nan,
        stat_label="t" if est_disp else "z",
        fitted=mu,
        linear_pred=irls.eta,
        res_raw=res_raw,
        res_dev=res_dev,
        res_pear=res_pear,
        converged=irls.converged,
        messages=messages,
    )
