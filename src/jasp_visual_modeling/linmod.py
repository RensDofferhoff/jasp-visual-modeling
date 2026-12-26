"""Linear Modeling analysis (`linmod`) — port of Classic `jaspVisualModeling::linmod`."""

from __future__ import annotations

import itertools
import math
from typing import Any, Literal

import altair as alt
import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from scipy import stats as sp_stats

import jasp

from ._common import (
    DesignSpec,
    build_design_matrix,
    build_diagnostics_triptych,
    build_univariate_grid,
    coerce_float,
    coerce_int,
    coerce_single_str,
    coerce_str_list,
    eval_design_rows,
    extract_complete_df,
    extract_qml_types,
    fit_smoother_1d,
    is_numeric_column,
    parse_interaction_terms,
    qr_independent_cols,
    unwrap_jasp_float,
)
from .flexplot import render_flexplot_chart


class LinmodOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    dependent: str = jasp.Var(min_numeric_levels=2)
    dependent_types: list[str] = Field(default_factory=list, alias="dependent.types")
    variables: list[str] = Field(default_factory=list)
    variables_types: list[str] = Field(default_factory=list, alias="variables.types")
    interactions: Any = Field(default_factory=list)
    polynoms: Any = Field(default_factory=list)

    linetype: Literal["Regression", "Quadratic", "Cubic"] = "Regression"

    # Plot toggles
    model: bool = True
    univariate: bool = False
    residuals: bool = False
    avp: bool = False

    # Estimation toggles
    modinf: bool = True
    means: bool = True
    diff: bool = True
    sl: bool = True
    ci: bool = True
    pval: bool = False

    # Plot controls
    alpha: float = Field(default=0.4, ge=0.0, le=1.0)
    jitx: float = Field(default=0.1, ge=0.0, le=0.5)
    jity: float = Field(default=0.0, ge=0.0, le=0.5)
    theme: str = "JASP"
    bw: bool = False
    ghost: bool = True
    plot_width: int = Field(default=480, ge=100, le=2400, alias="plotWidth")
    plot_height: int = Field(default=320, ge=100, le=2400, alias="plotHeight")

    @model_validator(mode="before")
    @classmethod
    def _coerce_qml(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = unwrap_jasp_float(dict(data))
        for key, tkey in (("dependent", "dependent.types"), ("variables", "variables.types")):
            if key in out and tkey not in out and tkey.replace(".", "_") not in out:
                t = extract_qml_types(out[key])
                if t:
                    out[tkey] = t
        if "linetype" in out and isinstance(out["linetype"], str):
            norm = {"regression": "Regression", "lm": "Regression", "linear": "Regression", "quadratic": "Quadratic", "cubic": "Cubic"}
            out["linetype"] = norm.get(out["linetype"].strip().lower(), out["linetype"])
        return out

    @field_validator("dependent", "theme", mode="before")
    @classmethod
    def _v_str(cls, v: Any) -> str:
        return coerce_single_str(v)

    @field_validator("variables", "dependent_types", "variables_types", mode="before")
    @classmethod
    def _v_list(cls, v: Any) -> list[str]:
        return coerce_str_list(v)

    @field_validator("alpha", mode="before")
    @classmethod
    def _v_alpha(cls, v: Any) -> float:
        return max(0.0, min(1.0, coerce_float(v, 0.4)))

    @field_validator("jitx", "jity", mode="before")
    @classmethod
    def _v_jit(cls, v: Any) -> float:
        return max(0.0, min(0.5, coerce_float(v, 0.0)))

    @field_validator("plot_width", "plot_height", mode="before")
    @classmethod
    def _v_dim(cls, v: Any) -> int:
        return max(100, coerce_int(v, 480))


def _fit_ols(X: np.ndarray, y: np.ndarray, keep_cols: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, int]:
    """Return `(beta_full, vcov_kept, resid, rss, sigma2, df_resid)` for scale-safe OLS."""
    n, p = X.shape
    rank = len(keep_cols)
    Xa = X[:, keep_cols]
    col_norms = np.linalg.norm(Xa, axis=0) / math.sqrt(max(n, 1))
    col_scales = np.where((col_norms > 1e4) | ((col_norms > 0.0) & (col_norms < 1e-4)), col_norms, 1.0)
    y_abs_max = float(np.max(np.abs(y))) if y.size > 0 else 0.0
    y_scale = y_abs_max if (math.isfinite(y_abs_max) and (y_abs_max > 1e4 or (0.0 < y_abs_max < 1e-4))) else 1.0

    Xs = Xa / col_scales[None, :]
    ys = y / y_scale
    Q, R = np.linalg.qr(Xs, mode="reduced")
    beta_s = np.linalg.solve(R, Q.T @ ys)
    fitted_s = Xs @ beta_s
    resid_s = ys - fitted_s
    rss_s = float(np.dot(resid_s, resid_s))
    df_r = n - rank
    sigma2_s = rss_s / df_r if df_r > 0 else math.nan
    try:
        R_inv = np.linalg.inv(R)
        xtx_inv_s = R_inv @ R_inv.T
    except np.linalg.LinAlgError:
        xtx_inv_s = np.linalg.pinv(Xs.T @ Xs)
    beta_a = beta_s * (y_scale / col_scales)
    resid = resid_s * y_scale
    y_scale2 = y_scale * y_scale
    rss = rss_s * y_scale2
    sigma2 = sigma2_s * y_scale2 if math.isfinite(sigma2_s) else math.nan
    if math.isfinite(sigma2_s):
        scale_vec = y_scale / col_scales
        vcov_kept = sigma2_s * (xtx_inv_s * np.outer(scale_vec, scale_vec))
    else:
        vcov_kept = np.full((rank, rank), math.nan)
    beta_full = np.full(p, math.nan, dtype=np.float64)
    for loc, orig in enumerate(keep_cols):
        beta_full[orig] = float(beta_a[loc])
    return beta_full, vcov_kept, resid, rss, sigma2, df_r


def _ols_bic_aic(rss: float, n: int, rank: int) -> tuple[float, float]:
    k = rank + 1
    ll = -0.5 * n * (math.log(2.0 * math.pi) + 1.0 - math.log(max(n, 1)) + math.log(max(rss, 1e-300)))
    return float(-2.0 * ll + 2.0 * k), float(-2.0 * ll + math.log(max(n, 1)) * k)


def _compute_emm_and_diffs(
    design: DesignSpec,
    beta_full: np.ndarray,
    vcov_kept: np.ndarray,
    keep_cols: list[int],
    sigma: float,
    df_resid: int,
    cat_vars: list[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compute model-based estimated marginal means and pairwise differences + Cohen's d."""
    if not cat_vars or df_resid <= 0 or not math.isfinite(sigma):
        return [], []
    keep_pos = {orig: loc for loc, orig in enumerate(keep_cols)}
    beta_kept = beta_full[keep_cols]
    t_crit = float(sp_stats.t.ppf(0.975, df=df_resid))

    def _grid_for_var(target_var: str, target_level: str) -> np.ndarray:
        other_cats = [v for v in cat_vars if v != target_var]
        combos = list(itertools.product(*[design.var_levels[v] for v in other_cats])) if other_cats else [()]
        rows: list[dict[str, Any]] = []
        for combo in combos:
            r: dict[str, Any] = {v: design.var_means[v] for v, is_n in design.var_is_num.items() if is_n}
            r[target_var] = target_level
            for oc, lv in zip(other_cats, combo):
                r[oc] = lv
            rows.append(r)
        X_g = eval_design_rows(design, rows)
        return np.mean(X_g[:, keep_cols], axis=0)

    means_rows: list[dict[str, Any]] = []
    diff_rows: list[dict[str, Any]] = []
    for cv in cat_vars:
        disp = design.display_map[cv]
        lvls = design.var_levels[cv]
        if len(lvls) < 2:
            continue
        l_vecs: dict[str, np.ndarray] = {}
        for lv in lvls:
            lv_vec = _grid_for_var(cv, lv)
            l_vecs[lv] = lv_vec
            est = float(np.dot(lv_vec, beta_kept))
            var_e = float(lv_vec @ vcov_kept @ lv_vec)
            se_e = math.sqrt(max(var_e, 0.0))
            means_rows.append(
                {
                    "var": disp,
                    "level": lv,
                    "mean": est,
                    "se": se_e,
                    "lower": est - t_crit * se_e,
                    "upper": est + t_crit * se_e,
                }
            )
        for a, b in itertools.combinations(lvls, 2):
            c_vec = l_vecs[b] - l_vecs[a]
            d_est = float(np.dot(c_vec, beta_kept))
            d_se = math.sqrt(max(float(c_vec @ vcov_kept @ c_vec), 0.0))
            t_d = d_est / d_se if (math.isfinite(d_se) and d_se > 0.0) else math.nan
            p_d = float(2.0 * sp_stats.t.sf(abs(t_d), df=df_resid)) if math.isfinite(t_d) else math.nan
            cohen_d = d_est / sigma if (math.isfinite(sigma) and sigma > 0.0) else math.nan
            diff_rows.append(
                {
                    "var": disp,
                    "comparison": f"{b} - {a}",
                    "diff": d_est,
                    "se": d_se,
                    "lower": d_est - t_crit * d_se,
                    "upper": d_est + t_crit * d_se,
                    "cohen_d": cohen_d,
                    "t": t_d,
                    "p": p_d,
                }
            )
    _ = keep_pos
    return means_rows, diff_rows


@jasp.step(cache="auto")
def fit_linmod_step(
    sub: jasp.DatasetView,
    dependent: str,
    dep_type_decl: str,
    variables: tuple[str, ...],
    var_types_decl: tuple[str, ...],
    interactions_json: str,
    polynoms_json: str,
    linetype: Literal["Regression", "Quadratic", "Cubic"],
) -> dict[str, Any]:
    """Fit OLS linear model with term-level semi-partial R², EMMs, pairwise diffs, and AVP vectors."""
    import json

    used_cols = list(dict.fromkeys([dependent] + list(variables)))
    df, rids = extract_complete_df(sub, used_cols)
    if df.height < 3:
        return {"error": "At least 3 complete observations are required for Linear Modeling."}

    y = df.get_column(dependent).cast(pl.Float64, strict=False).to_numpy()
    if not np.all(np.isfinite(y)):
        return {"error": "Dependent variable must be numeric with finite observations."}

    dep_disp = sub.display_name(dependent)
    raw_int = json.loads(interactions_json) if interactions_json else []
    raw_poly = json.loads(polynoms_json) if polynoms_json else []
    parsed_terms = parse_interaction_terms(raw_int, variables, flag_key="polynoms", parallel_flags=raw_poly)
    poly_deg = {"Regression": 1, "Quadratic": 2, "Cubic": 3}[linetype]

    design = build_design_matrix(
        df, sub, variables, var_types_decl, parsed_terms, include_intercept=True, poly_degree=poly_deg
    )
    n, p = design.X.shape
    keep_cols = qr_independent_cols(design.X)
    if not keep_cols:
        return {"error": "Model design matrix has zero rank."}
    rank = len(keep_cols)
    if n <= rank:
        return {"error": f"Insufficient observations (N={n}) for {rank} model parameters."}

    beta_full, vcov_kept, resid, rss, sigma2, df_r = _fit_ols(design.X, y, keep_cols)
    sigma = math.sqrt(max(sigma2, 0.0))
    fitted = y - resid
    y_bar = float(np.mean(y))
    tss = float(np.sum((y - y_bar) ** 2))
    r2 = 1.0 - rss / tss if tss > 0.0 else 0.0
    adj_r2 = 1.0 - (1.0 - r2) * ((n - 1) / max(df_r, 1)) if rank > 1 else r2
    df_model = rank - 1
    if df_model > 0 and rss > 0.0:
        f_stat = ((tss - rss) / df_model) / (rss / df_r)
        f_pval = float(sp_stats.f.sf(f_stat, df_model, df_r))
    else:
        f_stat, f_pval = math.nan, math.nan
    aic, bic = _ols_bic_aic(rss, n, rank)
    t_crit = float(sp_stats.t.ppf(0.975, df=df_r))

    # Slopes / Intercepts table rows
    slopes_rows: list[dict[str, Any]] = []
    keep_pos = {orig: loc for loc, orig in enumerate(keep_cols)}
    for j, cs in enumerate(design.col_specs):
        if j not in keep_pos:
            slopes_rows.append(
                {"term": cs.col_label, "val": math.nan, "se": math.nan, "lower": math.nan, "upper": math.nan, "t": math.nan, "p": math.nan, "aliased": True}
            )
            continue
        loc = keep_pos[j]
        est = float(beta_full[j])
        se_j = math.sqrt(max(float(vcov_kept[loc, loc]), 0.0))
        t_j = est / se_j if (math.isfinite(se_j) and se_j > 0.0) else math.nan
        p_j = float(2.0 * sp_stats.t.sf(abs(t_j), df=df_r)) if math.isfinite(t_j) else math.nan
        slopes_rows.append(
            {
                "term": cs.col_label,
                "val": est,
                "se": se_j,
                "lower": est - t_crit * se_j,
                "upper": est + t_crit * se_j,
                "t": t_j,
                "p": p_j,
                "aliased": False,
            }
        )

    # Term-level drop-one nested model comparison (Type III SS / semi-partial R² / ΔAIC / ΔBIC)
    term_rows: list[dict[str, Any]] = []
    for tspec in design.terms:
        drop_set = set(tspec.col_indices)
        kept_red = [c for c in keep_cols if c not in drop_set]
        if len(kept_red) == rank:
            continue
        _, _, _, rss_red, _, _ = _fit_ols(design.X, y, kept_red)
        ss_term = max(0.0, rss_red - rss)
        df_t = rank - len(kept_red)
        semi_r2 = ss_term / tss if tss > 0.0 else 0.0
        f_t = (ss_term / df_t) / sigma2 if (df_t > 0 and math.isfinite(sigma2) and sigma2 > 0.0) else math.nan
        p_t = float(sp_stats.f.sf(f_t, df_t, df_r)) if math.isfinite(f_t) else math.nan
        aic_red, bic_red = _ols_bic_aic(rss_red, n, len(kept_red))
        term_rows.append(
            {
                "term": tspec.label,
                "df": df_t,
                "ss": ss_term,
                "semi_r2": semi_r2,
                "f": f_t,
                "p": p_t,
                "delta_aic": aic_red - aic,
                "delta_bic": bic_red - bic,
            }
        )

    cat_vars = [v for v in variables if not design.var_is_num[v] and len(design.var_levels[v]) >= 2]
    means_rows, diff_rows = _compute_emm_and_diffs(design, beta_full, vcov_kept, keep_cols, sigma, df_r, cat_vars)

    # Added Variable Plot (AVP): residualize y on all terms NOT involving the last variable
    avp_data: dict[str, Any] | None = None
    if len(variables) >= 2:
        last_var = variables[-1]
        other_cols = [j for j, cs in enumerate(design.col_specs) if last_var not in cs.components]
        kept_other = [c for c in keep_cols if c in set(other_cols)]
        if kept_other:
            _, _, y_res_other, _, _, _ = _fit_ols(design.X, y, kept_other)
        else:
            y_res_other = y - y_bar
        y_avp = y_res_other + y_bar  # Retain original scale of outcome (per linmod.md)
        last_is_num = design.var_is_num[last_var]
        if last_is_num:
            x_last = df.get_column(last_var).cast(pl.Float64, strict=False).to_numpy()
            avp_data = {
                "x_is_num": True,
                "x_label": design.display_map[last_var],
                "y_label": f"{dep_disp} (adjusted)",
                "x": x_last.tolist(),
                "y": y_avp.tolist(),
                "row_ids": rids,
            }
        else:
            x_last_s = [str(v) for v in df.get_column(last_var).cast(pl.String).to_list()]
            avp_data = {
                "x_is_num": False,
                "x_label": design.display_map[last_var],
                "y_label": f"{dep_disp} (adjusted)",
                "x": x_last_s,
                "levels": design.var_levels[last_var],
                "y": y_avp.tolist(),
                "row_ids": rids,
            }

    return {
        "n": n,
        "rank": rank,
        "df_model": df_model,
        "df_resid": df_r,
        "r2": r2,
        "adj_r2": adj_r2,
        "rmse": sigma,
        "f_stat": f_stat,
        "f_pval": f_pval,
        "aic": aic,
        "bic": bic,
        "dep_label": dep_disp,
        "slopes": slopes_rows,
        "terms": term_rows,
        "means": means_rows,
        "diffs": diff_rows,
        "fitted": fitted.tolist(),
        "resid": resid.tolist(),
        "avp": avp_data,
        "has_aliasing": rank < p,
    }


@jasp.step(cache="auto")
def build_linmod_plots_step(
    sub: jasp.DatasetView,
    dependent: str,
    dep_type_decl: str,
    variables: tuple[str, ...],
    var_types_decl: tuple[str, ...],
    linetype: Literal["Regression", "Quadratic", "Cubic"],
    show_model: bool,
    show_univariate: bool,
    show_residuals: bool,
    show_avp: bool,
    fitted_list: list[float],
    resid_list: list[float],
    avp_data: dict[str, Any] | None,
    alpha: float,
    jitx: float,
    jity: float,
    bw: bool,
    ghost: bool,
    width: int,
    height: int,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if show_model:
        plot_vars = variables[:2]
        plot_vtypes = var_types_decl[: len(plot_vars)]
        panel_vars = variables[2:4]
        panel_vtypes = var_types_decl[2 : 2 + len(panel_vars)]
        mp = render_flexplot_chart(
            sub,
            dependent,
            dep_type_decl,
            plot_vars,
            plot_vtypes,
            panel_vars,
            panel_vtypes,
            alpha=alpha,
            jitx=jitx,
            jity=jity,
            confidence=False,
            fit_type=linetype,
            intervals="Quartiles",
            palette="GGplot Default",
            bw=bw,
            ghost=ghost if panel_vars else False,
            width=width,
            height=height,
        )
        if "chart" in mp:
            out["model"] = mp
            if len(variables) > 4:
                out["model_note"] = "Showing the first 4 independent variables in the model plot."

    if show_univariate:
        all_cols = list(dict.fromkeys([dependent] + list(variables)))
        all_types = [dep_type_decl] + list(var_types_decl)
        df, _ = extract_complete_df(sub, all_cols)
        if df.height > 0:
            ch, uw, uh = build_univariate_grid(df, sub, all_cols, all_types, width=width, height=height)
            out["univariate"] = {"chart": ch, "width": uw, "height": uh}

    if show_residuals and fitted_list and resid_list:
        ch, rw, rh = build_diagnostics_triptych(
            np.asarray(fitted_list, dtype=np.float64),
            np.asarray(resid_list, dtype=np.float64),
            alpha=alpha,
            bw=bw,
            width=width,
            height=height,
        )
        out["diagnostics"] = {"chart": ch, "width": rw, "height": rh}

    if show_avp and avp_data is not None:
        if avp_data["x_is_num"]:
            x_arr = np.asarray(avp_data["x"], dtype=np.float64)
            y_arr = np.asarray(avp_data["y"], dtype=np.float64)
            df_avp = pl.DataFrame(
                {"_row_id": avp_data["row_ids"], "x": x_arr.tolist(), "y": y_arr.tolist()}
            )
            sel = alt.selection_point(name="jasp_select", fields=["_row_id"], toggle=True)
            layers: list[alt.Chart] = [
                alt.Chart(df_avp)
                .mark_circle(size=42, color="#333333" if not bw else "#222222", clip=True)
                .encode(
                    x=alt.X("x:Q", title=avp_data["x_label"], scale=alt.Scale(zero=False)),
                    y=alt.Y("y:Q", title=avp_data["y_label"], scale=alt.Scale(zero=False)),
                    opacity=alt.when(sel).then(alt.value(max(0.15, alpha))).otherwise(alt.value(max(0.05, alpha * 0.25))),
                    tooltip=[
                        alt.Tooltip("_row_id:Q", title="Row"),
                        alt.Tooltip("x:Q", format=".3f", title=avp_data["x_label"]),
                        alt.Tooltip("y:Q", format=".3f", title=avp_data["y_label"]),
                    ],
                )
                .add_params(sel)
            ]
            sm = fit_smoother_1d(x_arr, y_arr, method={"Regression": "lm", "Quadratic": "quadratic", "Cubic": "cubic"}[linetype])
            if sm is not None:
                xg, yh, _, _ = sm
                layers.append(
                    alt.Chart(pl.DataFrame({"x": xg.tolist(), "y": yh.tolist()}))
                    .mark_line(strokeWidth=2.2, color="#1F5A9C" if not bw else "#111111", clip=True)
                    .encode(
                        x=alt.X("x:Q", title=avp_data["x_label"], scale=alt.Scale(zero=False)),
                        y=alt.Y("y:Q", title=avp_data["y_label"], scale=alt.Scale(zero=False)),
                    )
                )
            out["avp"] = {"chart": alt.layer(*layers).properties(width=width, height=height), "width": width, "height": height}
        else:
            df_avp = pl.DataFrame({"x": avp_data["x"], "y": avp_data["y"]})
            lvls = avp_data["levels"]
            sum_rows = []
            for lv in lvls:
                ys = np.array([yv for xv, yv in zip(avp_data["x"], avp_data["y"]) if xv == lv], dtype=np.float64)
                if len(ys) > 0:
                    mu = float(np.mean(ys))
                    sd = float(np.std(ys, ddof=1)) if len(ys) > 1 else 0.0
                    se = sd / math.sqrt(len(ys)) if len(ys) > 0 else 0.0
                    sum_rows.append({"x": lv, "mean": mu, "lo": mu - 1.96 * se, "hi": mu + 1.96 * se})
            sdf = pl.DataFrame(sum_rows)
            ch_avp = (
                alt.Chart(sdf)
                .mark_rule(strokeWidth=2.2, clip=True)
                .encode(
                    x=alt.X("x:N", title=avp_data["x_label"], sort=lvls),
                    y=alt.Y("lo:Q", title=avp_data["y_label"], scale=alt.Scale(zero=False)),
                    y2="hi:Q",
                )
                + alt.Chart(sdf)
                .mark_point(filled=True, size=90, color="#1F5A9C" if not bw else "#111111", clip=True)
                .encode(
                    x=alt.X("x:N", title=avp_data["x_label"], sort=lvls),
                    y=alt.Y("mean:Q", title=avp_data["y_label"], scale=alt.Scale(zero=False)),
                    tooltip=[
                        alt.Tooltip("x:N", title=avp_data["x_label"]),
                        alt.Tooltip("mean:Q", format=".3f", title="Adjusted Mean"),
                    ],
                )
            ).properties(width=width, height=height)
            out["avp"] = {"chart": ch_avp, "width": width, "height": height}
    return out


@jasp.analysis("linmod")
def run_linmod(data: jasp.Dataset, opts: LinmodOptions) -> jasp.Report:
    """NEO Python port of `jaspVisualModeling::linmod`."""
    import json

    report = jasp.Report()
    if not opts.dependent:
        report.callout("linmod_empty", "Assign a Dependent Variable to run Linear Modeling.", level="info", title="Linear Modeling")
        return report

    variables = tuple(dict.fromkeys(opts.variables))
    proj_cols = list(dict.fromkeys([opts.dependent] + list(variables)))
    sub = data.select(proj_cols)
    dep_decl = opts.dependent_types[0] if opts.dependent_types else ""
    var_types = tuple(opts.variables_types[: len(variables)])

    fit = fit_linmod_step(
        sub,
        opts.dependent,
        dep_decl,
        variables,
        var_types,
        json.dumps(opts.interactions, default=str),
        json.dumps(opts.polynoms, default=str),
        opts.linetype,
    )
    if "error" in fit:
        report.callout("linmod_err", fit["error"], level="warning", title="Linear Modeling")
        return report

    # Tables
    if opts.modinf:
        sum_cols = [
            ("n", "N", "int"),
            ("r2", "R²", "number"),
            ("adj_r2", "Adjusted R²", "number"),
            ("rmse", "RMSE", "number"),
            ("f_stat", "F", "number"),
            ("df_model", "df1", "int"),
            ("df_resid", "df2", "int"),
        ]
        if opts.pval:
            sum_cols.append(("f_pval", "p", "pvalue"))
        sum_cols.extend([("aic", "AIC", "number"), ("bic", "BIC", "number")])
        row_s: dict[str, Any] = {
            "n": fit["n"],
            "r2": fit["r2"],
            "adj_r2": fit["adj_r2"],
            "rmse": fit["rmse"],
            "f_stat": fit["f_stat"],
            "df_model": fit["df_model"],
            "df_resid": fit["df_resid"],
            "aic": fit["aic"],
            "bic": fit["bic"],
        }
        if opts.pval:
            row_s["f_pval"] = fit["f_pval"]
        report.table(
            "linmod_table_model",
            "Model Summary",
            columns=[jasp.TableColumn(key=k, label=t, type=tp) for k, t, tp in sum_cols],
            rows=[row_s],
        )

        if fit["terms"]:
            term_cols = [
                ("term", "Term", "string"),
                ("df", "df", "int"),
                ("ss", "SS", "number"),
                ("semi_r2", "Semi-partial R²", "number"),
                ("f", "F", "number"),
            ]
            if opts.pval:
                term_cols.append(("p", "p", "pvalue"))
            term_cols.extend([("delta_aic", "ΔAIC", "number"), ("delta_bic", "ΔBIC", "number")])
            report.table(
                "linmod_table_terms",
                "Model Comparisons (Drop-One Terms)",
                columns=[jasp.TableColumn(key=k, label=t, type=tp) for k, t, tp in term_cols],
                rows=[{k: tr[k] for k, _, _ in term_cols} for tr in fit["terms"]],
                footnotes=[
                    jasp.Footnote(
                        id="linmod_terms_fn_0",
                        text="ΔAIC and ΔBIC show change when each term is removed (positive favors keeping the term).",
                    )
                ],
            )

    if opts.sl and fit["slopes"]:
        sl_cols = [("term", "Term", "string"), ("val", "Estimate", "number"), ("se", "SE", "number")]
        if opts.ci:
            sl_cols.extend([("lower", "95% CI Lower", "number"), ("upper", "95% CI Upper", "number")])
        sl_cols.append(("t", "t", "number"))
        if opts.pval:
            sl_cols.append(("p", "p", "pvalue"))
        sl_fns = (
            [
                jasp.Footnote(
                    id="linmod_slopes_fn_0",
                    text="One or more linearly dependent terms were aliased and omitted from estimation.",
                )
            ]
            if fit.get("has_aliasing")
            else []
        )
        report.table(
            "linmod_table_slopes",
            "Parameter Estimates (Slopes & Intercept)",
            columns=[jasp.TableColumn(key=k, label=t, type=tp) for k, t, tp in sl_cols],
            rows=[{k: sr[k] for k, _, _ in sl_cols} for sr in fit["slopes"]],
            footnotes=sl_fns,
        )

    if opts.means and fit["means"]:
        m_cols = [("var", "Variable", "string"), ("level", "Level", "string"), ("mean", "Mean", "number"), ("se", "SE", "number")]
        if opts.ci:
            m_cols.extend([("lower", "95% CI Lower", "number"), ("upper", "95% CI Upper", "number")])
        report.table(
            "linmod_table_means",
            "Estimated Marginal Means",
            columns=[jasp.TableColumn(key=k, label=t, type=tp) for k, t, tp in m_cols],
            rows=[{k: mr[k] for k, _, _ in m_cols} for mr in fit["means"]],
        )

    if opts.diff and fit["diffs"]:
        d_cols = [("var", "Variable", "string"), ("comparison", "Comparison", "string"), ("diff", "Difference", "number")]
        if opts.ci:
            d_cols.extend([("lower", "95% CI Lower", "number"), ("upper", "95% CI Upper", "number")])
        d_cols.extend([("cohen_d", "Cohen's d", "number"), ("t", "t", "number")])
        if opts.pval:
            d_cols.append(("p", "p", "pvalue"))
        report.table(
            "linmod_table_diff",
            "Pairwise Mean Differences",
            columns=[jasp.TableColumn(key=k, label=t, type=tp) for k, t, tp in d_cols],
            rows=[{k: dr[k] for k, _, _ in d_cols} for dr in fit["diffs"]],
        )

    # Plots
    plots = build_linmod_plots_step(
        sub,
        opts.dependent,
        dep_decl,
        variables,
        var_types,
        opts.linetype,
        opts.model,
        opts.univariate,
        opts.residuals,
        opts.avp,
        fit["fitted"],
        fit["resid"],
        fit["avp"],
        opts.alpha,
        opts.jitx,
        opts.jity,
        opts.bw,
        opts.ghost,
        opts.plot_width,
        opts.plot_height,
    )
    if "model" in plots:
        report.plot(
            "linmod_model_plot",
            "Model Plot",
            plots["model"]["chart"],
            caption=plots.get("model_note"),
            width=plots["model"]["width"],
            height=plots["model"]["height"],
        )
    if "univariate" in plots:
        report.plot(
            "linmod_univariate_plot",
            "Univariate Distributions",
            plots["univariate"]["chart"],
            width=plots["univariate"]["width"],
            height=plots["univariate"]["height"],
        )
    if "diagnostics" in plots:
        report.plot(
            "linmod_diagnostics_plot",
            "Residual Diagnostics",
            plots["diagnostics"]["chart"],
            width=plots["diagnostics"]["width"],
            height=plots["diagnostics"]["height"],
        )
    if "avp" in plots:
        report.plot(
            "linmod_avp_plot",
            "Added Variable Plot",
            plots["avp"]["chart"],
            caption="Outcome residualized on all preceding terms with the grand mean restored.",
            width=plots["avp"]["width"],
            height=plots["avp"]["height"],
        )
    return report
