"""Pure NumPy/SciPy Bates `lme4` profiled REML/ML Cholesky Linear Mixed Model solver."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np
from scipy import linalg, optimize, sparse, stats as sp_stats

import jasp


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


def _unpack_lower_tri(theta: np.ndarray, q: int) -> np.ndarray:
    T = np.zeros((q, q), dtype=np.float64)
    pos = 0
    for c in range(q):
        for r in range(c, q):
            T[r, c] = float(theta[pos])
            pos += 1
    return T


def _theta_bounds_and_init(q: int) -> tuple[np.ndarray, list[tuple[float | None, float | None]], list[int]]:
    init: list[float] = []
    bounds: list[tuple[float | None, float | None]] = []
    diag_idx: list[int] = []
    idx = 0
    for c in range(q):
        for r in range(c, q):
            if r == c:
                init.append(1.0)
                bounds.append((0.0, None))
                diag_idx.append(idx)
            else:
                init.append(0.0)
                bounds.append((None, None))
            idx += 1
    return np.array(init, dtype=np.float64), bounds, diag_idx


def _safe_cho_upper(mat: np.ndarray) -> np.ndarray:
    try:
        Rx, _ = linalg.cho_factor(mat, lower=False, check_finite=False)
        return Rx
    except linalg.LinAlgError:
        sym = 0.5 * (mat + mat.T)
        p = sym.shape[0]
        eig_min = float(np.min(np.linalg.eigvalsh(sym)))
        diag_max = float(np.max(np.abs(np.diag(sym)))) if p > 0 else 1.0
        jitter = max(1e-12, (-eig_min if eig_min < 0.0 else 0.0) + 1e-10 * max(1.0, abs(eig_min), diag_max))
        eye = np.eye(p, dtype=np.float64)
        for _ in range(8):
            try:
                Rx, _ = linalg.cho_factor(sym + jitter * eye, lower=False, check_finite=False)
                return Rx
            except linalg.LinAlgError:
                jitter *= 10.0
        w, v = np.linalg.eigh(sym)
        w = np.maximum(w, max(1e-12, 1e-14 * float(np.max(np.abs(w))) if len(w) else 1.0))
        _, r = np.linalg.qr((v * np.sqrt(w)).T, mode="reduced")
        signs = np.where(np.diag(r) >= 0.0, 1.0, -1.0)[:, None]
        return r * signs


def _build_group_sufficient(
    X: np.ndarray,
    y: np.ndarray,
    block: RandomBlock,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Precompute per-group cross-products for O(J * q^3) single-grouping profiled evaluation."""
    jg = block.n_groups
    q = block.q
    p = X.shape[1]
    g_zz = np.zeros((jg, q, q), dtype=np.float64)
    g_zx = np.zeros((jg, q, p), dtype=np.float64)
    g_zy = np.zeros((jg, q), dtype=np.float64)
    z = block.z_rows
    g_idx = block.group_idx
    for j in range(jg):
        mask = g_idx == j
        zj = z[mask]
        g_zz[j] = zj.T @ zj
        if p > 0:
            g_zx[j] = zj.T @ X[mask]
        g_zy[j] = zj.T @ y[mask]
    return g_zz, g_zx, g_zy, X.T @ X, X.T @ y, float(np.dot(y, y))


def _eval_profiled(
    theta: np.ndarray,
    n_obs: int,
    p: int,
    jg: int,
    q: int,
    g_zz: np.ndarray,
    g_zx: np.ndarray,
    g_zy: np.ndarray,
    G_xx: np.ndarray,
    g_xy: np.ndarray,
    yty: float,
    *,
    reml: bool,
    need_details: bool = False,
) -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
    """Return `(crit, sigma, beta, u_mat(jg,q), vcov_unscaled)` matching `lme4::lmer` exactly."""
    T = _unpack_lower_tri(theta, q)
    if q == 1:
        t0 = T[0, 0]
        c_diag = (t0 * t0) * g_zz[:, 0, 0] + 1.0
        l_diag = np.sqrt(c_diag)
        log_det_L = float(np.sum(np.log(l_diag)))
        cu = (t0 * g_zy[:, 0]) / l_diag
        R_zx = (t0 * g_zx[:, 0, :]) / l_diag[:, None]
        cu_sq = float(np.dot(cu, cu))
        if p > 0:
            xtx_proj = G_xx - R_zx.T @ R_zx
            rhs = g_xy - R_zx.T @ cu
            Rx = _safe_cho_upper(xtx_proj)
            log_det_Rx = float(np.sum(np.log(np.diag(Rx))))
            beta = linalg.cho_solve((Rx, False), rhs, check_finite=False)
            rx_b_sq = float(np.dot(beta, rhs))
        else:
            Rx = np.empty((0, 0), dtype=np.float64)
            log_det_Rx = 0.0
            beta = np.empty(0, dtype=np.float64)
            rx_b_sq = 0.0
        pwrss = max(yty - cu_sq - rx_b_sq, 1e-300)
        df_r = max(n_obs - p, 1) if reml else max(n_obs, 1)
        sigma = math.sqrt(pwrss / df_r)
        crit = (
            2.0 * log_det_L + 2.0 * log_det_Rx + df_r * (1.0 + math.log(2.0 * math.pi * pwrss / df_r))
            if reml
            else 2.0 * log_det_L + n_obs * (1.0 + math.log(2.0 * math.pi * pwrss / n_obs))
        )
        if not need_details:
            return crit, sigma, beta, np.empty((0, 0)), np.empty((0, 0))
        rhs_u = cu - (R_zx @ beta if p > 0 else 0.0)
        u_mat = (rhs_u / l_diag)[:, None]
        vcov_u = linalg.cho_solve((Rx, False), np.eye(p), check_finite=False) if p > 0 else np.empty((0, 0))
        return crit, sigma, beta, u_mat, vcov_u

    # General correlated random slopes: C_j = T^T (Z_j^T Z_j) T + I_q
    c_blk = np.einsum("ki,jkl,lm->jim", T, g_zz, T)
    c_blk[:, np.arange(q), np.arange(q)] += 1.0
    try:
        L_blk = np.linalg.cholesky(c_blk)
    except np.linalg.LinAlgError:
        L_blk = np.zeros_like(c_blk)
        for j in range(jg):
            sym_j = 0.5 * (c_blk[j] + c_blk[j].T)
            w, v = np.linalg.eigh(sym_j)
            w = np.maximum(w, max(1.0, 1e-14 * float(np.max(np.abs(w))) if len(w) else 1.0))
            _, r_j = np.linalg.qr((v * np.sqrt(w)).T, mode="reduced")
            signs = np.where(np.diag(r_j) >= 0.0, 1.0, -1.0)[:, None]
            L_blk[j] = (r_j * signs).T
    log_det_L = float(np.sum(np.log(np.diagonal(L_blk, axis1=1, axis2=2))))
    lt_gzy = np.einsum("ba,jb->ja", T, g_zy)
    lt_Gzx = np.einsum("ba,jbp->jap", T, g_zx)
    cu = np.linalg.solve(L_blk, lt_gzy[:, :, None])[:, :, 0]
    R_zx = np.linalg.solve(L_blk, lt_Gzx).reshape(jg * q, p)
    cu_sq = float(np.sum(cu * cu))
    if p > 0:
        xtx_proj = G_xx - R_zx.T @ R_zx
        rhs = g_xy - R_zx.T @ cu.ravel()
        Rx = _safe_cho_upper(xtx_proj)
        log_det_Rx = float(np.sum(np.log(np.diag(Rx))))
        beta = linalg.cho_solve((Rx, False), rhs, check_finite=False)
        rx_b_sq = float(np.dot(beta, rhs))
    else:
        Rx = np.empty((0, 0), dtype=np.float64)
        log_det_Rx = 0.0
        beta = np.empty(0, dtype=np.float64)
        rx_b_sq = 0.0
    pwrss = max(yty - cu_sq - rx_b_sq, 1e-300)
    df_r = max(n_obs - p, 1) if reml else max(n_obs, 1)
    sigma = math.sqrt(pwrss / df_r)
    crit = (
        2.0 * log_det_L + 2.0 * log_det_Rx + df_r * (1.0 + math.log(2.0 * math.pi * pwrss / df_r))
        if reml
        else 2.0 * log_det_L + n_obs * (1.0 + math.log(2.0 * math.pi * pwrss / n_obs))
    )
    if not need_details:
        return crit, sigma, beta, np.empty((0, 0)), np.empty((0, 0))
    rhs_u = cu.ravel() - (R_zx @ beta if p > 0 else 0.0)
    rhs_u_blk = rhs_u.reshape(jg, q, 1)
    u_mat = np.linalg.solve(np.swapaxes(L_blk, 1, 2), rhs_u_blk)[:, :, 0]
    vcov_u = linalg.cho_solve((Rx, False), np.eye(p), check_finite=False) if p > 0 else np.empty((0, 0))
    return crit, sigma, beta, u_mat, vcov_u


def _optimize_lmm(
    n_obs: int,
    p: int,
    jg: int,
    q: int,
    g_zz: np.ndarray,
    g_zx: np.ndarray,
    g_zy: np.ndarray,
    G_xx: np.ndarray,
    g_xy: np.ndarray,
    yty: float,
    *,
    reml: bool,
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray, np.ndarray, float, bool]:
    init, bounds, diag_idx = _theta_bounds_and_init(q)

    def _obj(th: np.ndarray) -> float:
        jasp.check_cancelled()
        try:
            crit, *_ = _eval_profiled(th, n_obs, p, jg, q, g_zz, g_zx, g_zy, G_xx, g_xy, yty, reml=reml)
            return crit if math.isfinite(crit) else 1e30
        except Exception:
            return 1e30

    # Pick clean starting radial scale across [0.1, 0.5, 1.0, 2.5]
    best_x0 = init.copy()
    best_v = math.inf
    for sc in (0.1, 0.5, 1.0, 2.5):
        cand = init.copy()
        cand[diag_idx] = sc
        v = _obj(cand)
        if v < best_v:
            best_v = v
            best_x0 = cand

    starts = [best_x0]
    if q == 1:
        starts.append(np.array([0.0], dtype=np.float64))
    else:
        starts.append(init.copy())

    th_best = best_x0.copy()
    crit_best = math.inf
    converged = False
    for st in starts:
        res = optimize.minimize(
            _obj,
            st,
            method="L-BFGS-B",
            bounds=bounds,
            options={"ftol": 1e-12, "gtol": 1e-8, "maxiter": 300},
        )
        tc = res.x.copy()
        tc[diag_idx] = np.maximum(0.0, tc[diag_idx])
        fc = _obj(tc)
        if fc < crit_best:
            crit_best = fc
            th_best = tc
            converged = bool(res.success)

    crit, sigma, beta, u_mat, vcov_u = _eval_profiled(
        th_best, n_obs, p, jg, q, g_zz, g_zx, g_zy, G_xx, g_xy, yty, reml=reml, need_details=True
    )
    return th_best, sigma, beta, u_mat, vcov_u, crit, converged


def _satterthwaite_dfs(
    theta_hat: np.ndarray,
    sigma_hat: float,
    vcov_hat: np.ndarray,
    n_obs: int,
    p: int,
    jg: int,
    q: int,
    g_zz: np.ndarray,
    g_zx: np.ndarray,
    g_zy: np.ndarray,
    G_xx: np.ndarray,
    g_xy: np.ndarray,
    yty: float,
    *,
    reml: bool,
) -> np.ndarray:
    """Compute Satterthwaite denominator df matching `lmerTest` via full `(theta, log_sigma)` Hessian."""
    if p == 0:
        return np.empty(0, dtype=np.float64)
    df_fallback = np.full(p, max(1.0, float(n_obs - p)), dtype=np.float64)
    n_th = len(theta_hat)
    phi_hat = np.concatenate([theta_hat, [math.log(max(sigma_hat, 1e-12))]])
    k = len(phi_hat)

    # Identify active (interior) variance parameters to avoid boundary singularities
    _, _, diag_idx = _theta_bounds_and_init(q)
    active = [True] * k
    for d in diag_idx:
        if theta_hat[d] <= 1e-5:
            active[d] = False
    act_idx = [i for i, ok in enumerate(active) if ok]
    if len(act_idx) == 0:
        return df_fallback

    def _reml_full(phi: np.ndarray) -> float:
        th = phi[:n_th]
        log_s = float(phi[n_th])
        s2 = math.exp(2.0 * log_s)
        T = _unpack_lower_tri(th, q)
        if q == 1:
            t0 = T[0, 0]
            c_diag = (t0 * t0) * g_zz[:, 0, 0] + 1.0
            if np.any(c_diag <= 0.0):
                return 1e30
            l_diag = np.sqrt(c_diag)
            log_det_L = float(np.sum(np.log(l_diag)))
            cu = (t0 * g_zy[:, 0]) / l_diag
            R_zx = (t0 * g_zx[:, 0, :]) / l_diag[:, None]
            cu_sq = float(np.dot(cu, cu))
        else:
            c_blk = np.einsum("ki,jkl,lm->jim", T, g_zz, T)
            c_blk[:, np.arange(q), np.arange(q)] += 1.0
            try:
                L_blk = np.linalg.cholesky(c_blk)
            except np.linalg.LinAlgError:
                return 1e30
            log_det_L = float(np.sum(np.log(np.diagonal(L_blk, axis1=1, axis2=2))))
            lt_gzy = np.einsum("ba,jb->ja", T, g_zy)
            lt_Gzx = np.einsum("ba,jbp->jap", T, g_zx)
            cu = np.linalg.solve(L_blk, lt_gzy[:, :, None])[:, :, 0]
            R_zx = np.linalg.solve(L_blk, lt_Gzx).reshape(jg * q, p)
            cu_sq = float(np.sum(cu * cu))
        xtx_proj = G_xx - R_zx.T @ R_zx
        rhs = g_xy - R_zx.T @ cu.ravel()
        Rx = _safe_cho_upper(xtx_proj)
        log_det_Rx = float(np.sum(np.log(np.diag(Rx))))
        beta = linalg.cho_solve((Rx, False), rhs, check_finite=False)
        pwrss = max(yty - cu_sq - float(np.dot(beta, rhs)), 1e-300)
        df_r = max(n_obs - p, 1) if reml else max(n_obs, 1)
        return (
            2.0 * log_det_L + 2.0 * log_det_Rx + df_r * math.log(2.0 * math.pi * s2) + pwrss / s2
            if reml
            else 2.0 * log_det_L + n_obs * math.log(2.0 * math.pi * s2) + pwrss / s2
        )

    def _var_diag(phi: np.ndarray) -> np.ndarray:
        th = phi[:n_th]
        s2 = math.exp(2.0 * float(phi[n_th]))
        T = _unpack_lower_tri(th, q)
        if q == 1:
            t0 = T[0, 0]
            c_diag = (t0 * t0) * g_zz[:, 0, 0] + 1.0
            l_diag = np.sqrt(c_diag)
            R_zx = (t0 * g_zx[:, 0, :]) / l_diag[:, None]
        else:
            c_blk = np.einsum("ki,jkl,lm->jim", T, g_zz, T)
            c_blk[:, np.arange(q), np.arange(q)] += 1.0
            L_blk = np.linalg.cholesky(c_blk)
            lt_Gzx = np.einsum("ba,jbp->jap", T, g_zx)
            R_zx = np.linalg.solve(L_blk, lt_Gzx).reshape(jg * q, p)
        xtx_proj = G_xx - R_zx.T @ R_zx
        Rx = _safe_cho_upper(xtx_proj)
        vc = s2 * linalg.cho_solve((Rx, False), np.eye(p), check_finite=False)
        return np.diag(vc)

    # Central finite-difference Hessian of REML (-2 logLik) on active coordinates
    ka = len(act_idx)
    H = np.zeros((ka, ka), dtype=np.float64)
    eps_vec = np.array([1e-4 * max(1.0, abs(phi_hat[i])) for i in act_idx], dtype=np.float64)
    f0 = _reml_full(phi_hat)
    for a_i, idx_i in enumerate(act_idx):
        ei = np.zeros(k, dtype=np.float64)
        ei[idx_i] = eps_vec[a_i]
        fp = _reml_full(phi_hat + ei)
        fm = _reml_full(phi_hat - ei)
        H[a_i, a_i] = (fp - 2.0 * f0 + fm) / (eps_vec[a_i] ** 2)
        for a_j in range(a_i + 1, ka):
            idx_j = act_idx[a_j]
            ej = np.zeros(k, dtype=np.float64)
            ej[idx_j] = eps_vec[a_j]
            fpp = _reml_full(phi_hat + ei + ej)
            fpm = _reml_full(phi_hat + ei - ej)
            fmp = _reml_full(phi_hat - ei + ej)
            fmm = _reml_full(phi_hat - ei - ej)
            val = (fpp - fpm - fmp + fmm) / (4.0 * eps_vec[a_i] * eps_vec[a_j])
            H[a_i, a_j] = val
            H[a_j, a_i] = val

    # Observed Fisher info of log-likelihood is 0.5 * H of (-2 * log-likelihood)
    info = 0.5 * H
    try:
        cov_phi = np.linalg.pinv(info)
    except np.linalg.LinAlgError:
        return df_fallback

    # Gradient of diag(vcov) w.r.t. active phi
    grad_v = np.zeros((p, ka), dtype=np.float64)
    for a_i, idx_i in enumerate(act_idx):
        ei = np.zeros(k, dtype=np.float64)
        ei[idx_i] = eps_vec[a_i]
        try:
            vp = _var_diag(phi_hat + ei)
            vm = _var_diag(phi_hat - ei)
            grad_v[:, a_i] = (vp - vm) / (2.0 * eps_vec[a_i])
        except Exception:
            return df_fallback

    dfs = np.empty(p, dtype=np.float64)
    v_diag = np.diag(vcov_hat)
    for j in range(p):
        denom = float(grad_v[j] @ cov_phi @ grad_v[j])
        if denom > 1e-18 and v_diag[j] > 0.0:
            df_j = (2.0 * (v_diag[j] ** 2)) / denom
            dfs[j] = float(np.clip(df_j, 1.0, max(1.0, float(n_obs - 1))))
        else:
            dfs[j] = df_fallback[j]
    return dfs


def fit_lmm(
    X_full: np.ndarray,
    y: np.ndarray,
    block: RandomBlock,
    *,
    reml: bool = True,
    keep_cols: Sequence[int] | None = None,
) -> LmmResult:
    """Fit a single-grouping-factor Linear Mixed Model via profiled REML or ML."""
    n_obs = len(y)
    if keep_cols is None:
        keep_cols = list(range(X_full.shape[1]))
    keep_list = list(keep_cols)
    X = X_full[:, keep_list] if keep_list else np.empty((n_obs, 0), dtype=np.float64)
    p = X.shape[1]
    jg = block.n_groups
    q = block.q
    messages: list[str] = []

    if jg < 2:
        raise ValueError("Random grouping variable must have at least 2 distinct clusters.")
    if n_obs <= p + 1:
        raise ValueError("Insufficient observations relative to fixed-effect parameters.")

    # Scale extreme response / predictor magnitudes so REML & Satterthwaite Hessian stay O(1)
    y_abs_max = float(np.max(np.abs(y))) if y.size > 0 else 0.0
    y_scale = y_abs_max if (math.isfinite(y_abs_max) and (y_abs_max > 1e4 or (0.0 < y_abs_max < 1e-4))) else 1.0
    y_s = y / y_scale

    if p > 0:
        col_rms = np.linalg.norm(X, axis=0) / math.sqrt(max(n_obs, 1))
        x_scales = np.where((col_rms > 1e4) | ((col_rms > 0.0) & (col_rms < 1e-4)), col_rms, 1.0)
        X_s = X / x_scales[None, :]
    else:
        x_scales = np.ones(0, dtype=np.float64)
        X_s = X

    g_zz, g_zx, g_zy, G_xx, g_xy, yty = _build_group_sufficient(X_s, y_s, block)
    theta_hat, sigma_s, beta_s, u_mat_s, vcov_u_s, crit_s, converged = _optimize_lmm(
        n_obs, p, jg, q, g_zz, g_zx, g_zy, G_xx, g_xy, yty, reml=reml
    )

    T = _unpack_lower_tri(theta_hat, q)
    sigma2_s = sigma_s * sigma_s
    psi_s = sigma2_s * (T @ T.T)
    sigma_hat = sigma_s * y_scale
    sigma2 = sigma_hat * sigma_hat
    psi = psi_s * (y_scale * y_scale)
    b_mat_s = u_mat_s @ T.T
    b_mat = b_mat_s * y_scale  # (jg, q) BLUPs in original y-scale

    # Check singularity (in scale-invariant psi_s / theta_hat coordinates)
    _, _, diag_idx = _theta_bounds_and_init(q)
    is_singular = any(theta_hat[d] <= 1e-5 for d in diag_idx)
    if not is_singular and q > 1:
        sds_s = np.sqrt(np.maximum(np.diag(psi_s), 0.0))
        if np.all(sds_s > 1e-12):
            corr = psi_s / np.outer(sds_s, sds_s)
            off = corr[~np.eye(q, dtype=bool)]
            if np.any(np.abs(off) > 0.9999):
                is_singular = True
    if is_singular:
        messages.append("Boundary (singular) fit: one or more random-effect variance components are near zero or perfectly correlated.")
    if not converged:
        messages.append("REML/ML optimizer did not strictly satisfy gradient tolerances; results are best iterate.")

    vcov_s = sigma2_s * vcov_u_s if p > 0 else np.empty((0, 0), dtype=np.float64)
    se_s = np.sqrt(np.maximum(np.diag(vcov_s), 0.0)) if p > 0 else np.empty(0, dtype=np.float64)
    t_val = np.where(se_s > 0.0, beta_s / se_s, np.nan) if p > 0 else np.empty(0, dtype=np.float64)
    df_satt = _satterthwaite_dfs(
        theta_hat, sigma_s, vcov_s, n_obs, p, jg, q, g_zz, g_zx, g_zy, G_xx, g_xy, yty, reml=reml
    )
    p_val = np.array(
        [float(2.0 * sp_stats.t.sf(abs(t), df=d)) if math.isfinite(t) else math.nan for t, d in zip(t_val, df_satt)],
        dtype=np.float64,
    )
    t_crit = np.array([float(sp_stats.t.ppf(0.975, df=d)) for d in df_satt], dtype=np.float64) if p > 0 else np.empty(0)

    if p > 0:
        scale_vec = y_scale / x_scales
        beta_hat = beta_s * scale_vec
        se = se_s * scale_vec
        vcov = vcov_s * np.outer(scale_vec, scale_vec)
    else:
        beta_hat = beta_s
        se = se_s
        vcov = vcov_s
    ci_lo = beta_hat - t_crit * se if p > 0 else np.empty(0)
    ci_hi = beta_hat + t_crit * se if p > 0 else np.empty(0)

    fitted_marg_s = X_s @ beta_s if p > 0 else np.zeros(n_obs, dtype=np.float64)
    ran_contrib_s = np.sum(block.z_rows * b_mat_s[block.group_idx], axis=1)
    fitted_cond_s = fitted_marg_s + ran_contrib_s
    fitted_marg = fitted_marg_s * y_scale
    fitted_cond = fitted_cond_s * y_scale
    residuals = y - fitted_cond

    # Exact Jacobian adjustment for crit = -2 logLik in original y / X units
    df_crit = max(n_obs - p, 1) if reml else max(n_obs, 1)
    crit = crit_s + 2.0 * df_crit * math.log(y_scale)
    if reml and p > 0:
        crit += 2.0 * float(np.sum(np.log(x_scales)))

    # Log-likelihood, AIC, BIC (standard REML/ML count k = p + n_theta + 1)
    loglik = -0.5 * crit
    n_params = p + len(theta_hat) + 1
    aic = crit + 2.0 * n_params
    bic = crit + math.log(max(n_obs, 1)) * n_params

    # Exact ICC from intercept-only null random-intercept model (scale-invariant in y_s)
    null_block = RandomBlock(
        group_name=block.group_name,
        group_levels=block.group_levels,
        group_idx=block.group_idx,
        term_labels=["Intercept"],
        z_rows=np.ones((n_obs, 1), dtype=np.float64),
    )
    if p == 1 and q == 1 and np.allclose(X[:, 0], 1.0) and np.allclose(block.z_rows[:, 0], 1.0):
        tau0_sq = float(psi_s[0, 0])
        icc_null = tau0_sq / (tau0_sq + sigma2_s) if (tau0_sq + sigma2_s) > 0.0 else 0.0
    else:
        gzz0, gzx0, gzy0, gxx0, gxy0, yty0 = _build_group_sufficient(
            np.ones((n_obs, 1), dtype=np.float64), y_s, null_block
        )
        th0, sig0, *_ = _optimize_lmm(n_obs, 1, jg, 1, gzz0, gzx0, gzy0, gxx0, gxy0, yty0, reml=True)
        sig0_sq = sig0 * sig0
        tau0_sq = (float(th0[0]) ** 2) * sig0_sq
        icc_null = tau0_sq / (tau0_sq + sig0_sq) if (tau0_sq + sig0_sq) > 0.0 else 0.0

    # Nakagawa & Schielzeth (2013) marginal & conditional R² (computed in unit y_s scale)
    var_f = float(np.var(fitted_marg_s, ddof=0)) if p > 0 else 0.0
    var_r = float(np.mean(np.sum((block.z_rows @ psi_s) * block.z_rows, axis=1)))
    denom_r2 = var_f + var_r + sigma2_s
    r2_marg = var_f / denom_r2 if denom_r2 > 0.0 else 0.0
    r2_cond = (var_f + var_r) / denom_r2 if denom_r2 > 0.0 else 0.0

    return LmmResult(
        beta=beta_hat,
        se=se,
        t_val=t_val,
        df_satt=df_satt,
        p_val=p_val,
        ci_lo=ci_lo,
        ci_hi=ci_hi,
        vcov=vcov,
        sigma=sigma_hat,
        sigma2=sigma2,
        theta=theta_hat,
        psi=psi,
        ranef_b=b_mat,
        fitted_cond=fitted_cond,
        fitted_marg=fitted_marg,
        residuals=residuals,
        reml_crit=crit,
        loglik=loglik,
        aic=aic,
        bic=bic,
        icc_null=icc_null,
        r2_marginal=r2_marg,
        r2_conditional=r2_cond,
        keep_cols=keep_list,
        n_obs=n_obs,
        n_groups=jg,
        is_singular=is_singular,
        converged=converged,
        messages=messages,
    )
