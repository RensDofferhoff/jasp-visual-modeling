"""Generalized Linear Modeling analysis (`glinmod`) — port of Classic `jaspVisualModeling::glinmod`."""

from __future__ import annotations

import json
import math
from typing import Any, Literal

import altair as alt
import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

import jasp

from ._common import (
    bin_continuous,
    build_design_matrix,
    build_univariate_grid,
    coerce_float,
    coerce_int,
    coerce_single_str,
    coerce_str_list,
    extract_complete_df,
    extract_qml_types,
    is_numeric_column,
    ordered_levels_for_col,
    parse_interaction_terms,
    unwrap_jasp_float,
)
from ._glm_engine import (
    GlmFamily,
    fit_glm,
    link_inv,
    normalize_glm_family,
)
from .flexplot import render_flexplot_chart


class GlinmodOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    dependent: str = ""
    dependent_types: list[str] = Field(default_factory=list, alias="dependent.types")
    variables: list[str] = Field(default_factory=list)
    variables_types: list[str] = Field(default_factory=list, alias="variables.types")
    family: GlmFamily = "Normal"
    link: str = ""
    interactions: Any = Field(default_factory=list)

    # Displays
    model: bool = True
    univariates: bool = False
    ests: bool = True

    # Plot controls
    alpha: float = Field(default=0.4, ge=0.0, le=1.0)
    jitx: float = Field(default=0.0, ge=0.0, le=0.5)
    jity: float = Field(default=0.0, ge=0.0, le=0.5)
    theme: str = "JASP"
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
        if "family" in out and isinstance(out["family"], str):
            try:
                out["family"] = normalize_glm_family(out["family"])
            except ValueError:
                pass
        return out

    @field_validator("dependent", "theme", "link", mode="before")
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


def _prepare_glm_response(
    df: pl.DataFrame,
    sub: jasp.DatasetView,
    dependent: str,
    dep_type_decl: str,
    family: GlmFamily,
) -> tuple[np.ndarray, str | None, str | None]:
    """Extract numeric outcome `y` (converting 2-level factor to 0/1 for Logistic using JASP level order)."""
    s = df.get_column(dependent)
    if family == "Logistic" and not is_numeric_column(s, dep_type_decl):
        lvls = ordered_levels_for_col(sub, dependent)
        raw_s = [str(v) for v in s.cast(pl.String).to_list()]
        present = [lv for lv in lvls if lv in set(raw_s)]
        if len(present) != 2:
            return np.empty(0), f"Logistic GLM requires a binary outcome with exactly 2 levels (found {len(present)}).", None
        y = np.array([1.0 if v == present[1] else 0.0 for v in raw_s], dtype=np.float64)
        return y, None, f"Modeling P({sub.display_name(dependent)} = {present[1]}) vs. reference '{present[0]}'."

    if not is_numeric_column(s, dep_type_decl):
        # Allow numeric-looking strings for Logistic if they are only 0/1, else error
        return np.empty(0), f"Family '{family}' requires a numeric Dependent Variable.", None
    y = s.cast(pl.Float64, strict=False).to_numpy()
    if family == "Logistic":
        uniq = np.unique(y[np.isfinite(y)])
        if len(uniq) == 2 and not (np.allclose(uniq, [0.0, 1.0])):
            y = (y == uniq[1]).astype(np.float64)
            return y, None, f"Recoded binary outcome: {uniq[0]:g} → 0 (reference), {uniq[1]:g} → 1."
    return y, None, None


@jasp.step(cache="auto")
def fit_glinmod_step(
    sub: jasp.DatasetView,
    dependent: str,
    dep_type_decl: str,
    variables: tuple[str, ...],
    var_types_decl: tuple[str, ...],
    family: GlmFamily,
    link_override: str,
    interactions_json: str,
) -> dict[str, Any]:
    """Fit Generalized Linear Model via damped IRLS (Gaussian, Logistic, Poisson, NegBin, Gamma)."""
    used_cols = list(dict.fromkeys([dependent] + list(variables)))
    df, rids = extract_complete_df(sub, used_cols)
    if df.height < 3:
        return {"error": "At least 3 complete observations are required for Generalized Linear Modeling."}

    y, y_err, y_note = _prepare_glm_response(df, sub, dependent, dep_type_decl, family)
    if y_err is not None:
        return {"error": y_err}

    raw_int = json.loads(interactions_json) if interactions_json else []
    parsed_terms = parse_interaction_terms(raw_int, variables)
    design = build_design_matrix(df, sub, variables, var_types_decl, parsed_terms, include_intercept=True, poly_degree=1)

    req_link = link_override.strip().lower() if link_override and link_override.strip().lower() in ("identity", "logit", "log", "inverse") else None
    try:
        res = fit_glm(design.X, y, family, link=req_link)
    except ValueError as exc:
        return {"error": str(exc)}

    est_rows: list[dict[str, Any]] = []
    use_exp = family in ("Logistic", "Poisson", "negativebinomial")
    for j, cs in enumerate(design.col_specs):
        b = float(res.beta[j])
        row: dict[str, Any] = {
            "term": cs.col_label,
            "estimate": b,
            "se": float(res.se[j]),
            "stat": float(res.stat[j]),
            "p": float(res.p_val[j]),
            "lower": float(res.ci_lo[j]),
            "upper": float(res.ci_hi[j]),
        }
        if use_exp:
            row["exp_est"] = float(math.exp(max(-30.0, min(30.0, b)))) if math.isfinite(b) else math.nan
        est_rows.append(row)

    messages = list(res.messages)
    if y_note:
        messages.append(y_note)

    return {
        "family": res.family,
        "link": res.link,
        "stat_label": res.stat_label,
        "use_exp": use_exp,
        "n_obs": res.n_obs,
        "null_deviance": res.null_deviance,
        "deviance": res.deviance,
        "df_null": res.df_null,
        "df_resid": res.df_resid,
        "dispersion": res.dispersion,
        "theta": res.theta,
        "theta_se": res.theta_se,
        "loglik": res.loglik,
        "aic": res.aic,
        "bic": res.bic,
        "r2_like": res.r2_like,
        "est_rows": est_rows,
        "messages": messages,
        "beta": [float(x) if math.isfinite(x) else 0.0 for x in res.beta.tolist()],
        "x_factors": [cs.factors for cs in design.col_specs],
        "var_is_num": dict(design.var_is_num),
        "var_levels": {k: list(v) for k, v in design.var_levels.items()},
        "var_means": dict(design.var_means),
        "y_vals": y.tolist(),
        "row_ids": rids,
    }


def _compute_glm_curves(
    sub: jasp.DatasetView,
    dependent: str,
    dep_type_decl: str,
    variables: tuple[str, ...],
    var_types_decl: tuple[str, ...],
    fit: dict[str, Any],
) -> dict[tuple[str, str, str], tuple[np.ndarray, np.ndarray]] | None:
    """Compute exact GLM response-scale curves per `(row_panel, col_panel, grp)` for Flexplot overlay."""
    if not variables:
        return None
    x_var = variables[0]
    if not fit["var_is_num"].get(x_var, False):
        return None

    used_cols = list(dict.fromkeys([dependent] + list(variables)))
    df, _ = extract_complete_df(sub, used_cols)
    if df.height == 0:
        return None

    x_all = df.get_column(x_var).cast(pl.Float64, strict=False).to_numpy()
    x_min, x_max = float(np.min(x_all)), float(np.max(x_all))
    if x_max <= x_min:
        return None
    x_grid = np.linspace(x_min, x_max, 80)

    def _bin_or_lvls(col_name: str, decl_t: str) -> tuple[list[str], dict[str, Any]]:
        s = df.get_column(col_name)
        if is_numeric_column(s, decl_t):
            vals = s.cast(pl.Float64, strict=False).to_numpy()
            b_vals, b_lvls = bin_continuous(vals, n_bins=3)
            # Representative value = median of observations in each bin
            reps: dict[str, Any] = {}
            for bl in b_lvls:
                sub_v = np.array([v for v, bv in zip(vals.tolist(), b_vals) if bv == bl], dtype=np.float64)
                reps[bl] = float(np.median(sub_v)) if len(sub_v) > 0 else float(np.mean(vals))
            return b_lvls, reps
        lvls = fit["var_levels"].get(col_name, ordered_levels_for_col(sub, col_name))
        return lvls, {lv: lv for lv in lvls}

    grp_var = variables[1] if len(variables) >= 2 else ""
    col_var = variables[2] if len(variables) >= 3 else ""
    row_var = variables[3] if len(variables) >= 4 else ""

    grp_lvls, grp_reps = _bin_or_lvls(grp_var, var_types_decl[1] if len(var_types_decl) > 1 else "") if grp_var else (["__all__"], {"__all__": None})
    col_lvls, col_reps = _bin_or_lvls(col_var, var_types_decl[2] if len(var_types_decl) > 2 else "") if col_var else (["__all__"], {"__all__": None})
    row_lvls, row_reps = _bin_or_lvls(row_var, var_types_decl[3] if len(var_types_decl) > 3 else "") if row_var else (["__all__"], {"__all__": None})

    base_row: dict[str, Any] = {}
    for v in variables:
        if fit["var_is_num"].get(v, False):
            base_row[v] = fit["var_means"][v]
        else:
            base_row[v] = fit["var_levels"][v][0]

    beta = np.asarray(fit["beta"], dtype=np.float64)
    x_factors = fit["x_factors"]
    link = fit["link"]
    _ = dep_type_decl

    curves: dict[tuple[str, str, str], tuple[np.ndarray, np.ndarray]] = {}
    for rl in row_lvls:
        for cl in col_lvls:
            for gl in grp_lvls:
                rows = []
                for xv in x_grid.tolist():
                    r = dict(base_row)
                    r[x_var] = xv
                    if grp_var:
                        r[grp_var] = grp_reps[gl]
                    if col_var:
                        r[col_var] = col_reps[cl]
                    if row_var:
                        r[row_var] = row_reps[rl]
                    rows.append(r)
                mat = np.ones((len(rows), len(x_factors)), dtype=np.float64)
                for j, facs in enumerate(x_factors):
                    if not facs:
                        continue
                    col = np.ones(len(rows), dtype=np.float64)
                    for v_name, kind, val in facs:
                        if kind == "__num__":
                            col *= np.array([float(r[v_name]) for r in rows], dtype=np.float64) ** int(val)
                        else:
                            tgt = str(val)
                            col *= np.array([1.0 if str(r[v_name]) == tgt else 0.0 for r in rows], dtype=np.float64)
                    mat[:, j] = col
                eta = mat @ beta
                mu = link_inv(link, eta)
                curves[(rl, cl, gl)] = (x_grid, mu)
    return curves


@jasp.analysis("glinmod")
def run_glinmod(data: jasp.Dataset, opts: GlinmodOptions) -> jasp.Report:
    """NEO Python port of `jaspVisualModeling::glinmod`."""
    report = jasp.Report()
    if not opts.dependent:
        report.callout(
            "glinmod_empty",
            "Assign a Dependent Variable to run Generalized Linear Modeling.",
            level="info",
            title="Generalized Linear Modeling",
        )
        return report

    variables = tuple(dict.fromkeys(opts.variables))
    proj_cols = list(dict.fromkeys([opts.dependent] + list(variables)))
    sub = data.select(proj_cols)
    dep_decl = opts.dependent_types[0] if opts.dependent_types else ""
    var_types = tuple(opts.variables_types[: len(variables)])

    fit = fit_glinmod_step(
        sub,
        opts.dependent,
        dep_decl,
        variables,
        var_types,
        opts.family,
        opts.link,
        json.dumps(opts.interactions, default=str),
    )
    if "error" in fit:
        report.callout("glinmod_err", fit["error"], level="warning", title="Generalized Linear Modeling")
        return report

    # Model summary table
    sum_cols = [
        ("family", "Family", "string"),
        ("link", "Link", "string"),
        ("n_obs", "N", "int"),
        ("null_deviance", "Null Deviance", "number"),
        ("deviance", "Residual Deviance", "number"),
        ("df_resid", "df", "int"),
        ("r2_like", "R²" if fit["family"] == "Normal" else "McFadden R²", "number"),
        ("aic", "AIC", "number"),
        ("bic", "BIC", "number"),
    ]
    if fit["theta"] is not None:
        sum_cols.append(("theta", "NB θ", "number"))
    elif fit["family"] in ("Normal", "Gamma"):
        sum_cols.append(("dispersion", "Dispersion", "number"))
    sum_fns = [
        jasp.Footnote(id=f"glinmod_sum_fn_{i}", text=msg)
        for i, msg in enumerate(fit["messages"])
    ]
    report.table(
        "glinmod_table_summary",
        "GLM Model Summary",
        columns=[jasp.TableColumn(key=k, label=t, type=tp) for k, t, tp in sum_cols],
        rows=[{k: fit[k] for k, _, _ in sum_cols}],
        footnotes=sum_fns,
    )

    if opts.ests and fit["est_rows"]:
        est_cols = [
            ("term", "Term", "string"),
            ("estimate", "Estimate", "number"),
            ("se", "SE", "number"),
            ("stat", fit["stat_label"], "number"),
            ("p", "p", "pvalue"),
            ("lower", "95% CI Lower", "number"),
            ("upper", "95% CI Upper", "number"),
        ]
        if fit["use_exp"]:
            exp_lbl = "Odds Ratio" if fit["family"] == "Logistic" else "Rate Ratio"
            est_cols.append(("exp_est", exp_lbl, "number"))
        report.table(
            "glinmod_table_ests",
            f"Parameter Estimates ({fit['link']} link)",
            columns=[jasp.TableColumn(key=k, label=t, type=tp) for k, t, tp in est_cols],
            rows=[{k: er[k] for k, _, _ in est_cols} for er in fit["est_rows"]],
            footnotes=[
                jasp.Footnote(
                    id="glinmod_est_fn_0",
                    text=f"Estimates are on the {fit['link']} link scale.",
                )
            ],
        )

    if opts.model:
        df_dep, _ = extract_complete_df(sub, proj_cols)
        dep_is_num_orig = (
            is_numeric_column(df_dep.get_column(opts.dependent), dep_decl) if df_dep.height > 0 else True
        )
        if opts.family == "Logistic" and not dep_is_num_orig and df_dep.height > 0:
            # Categorical 2-level Logistic DV: plot 0/1 observations + exact predicted logistic curve
            y_bin = np.asarray(fit["y_vals"], dtype=np.float64)
            y_title = f"P({sub.display_name(opts.dependent)})"
            if variables and fit["var_is_num"].get(variables[0], False):
                xv = variables[0]
                x_arr = df_dep.get_column(xv).cast(pl.Float64, strict=False).to_numpy()
                curves = _compute_glm_curves(sub, opts.dependent, dep_decl, variables, var_types, fit)
                layers: list[alt.Chart] = [
                    alt.Chart(pl.DataFrame({"_row_id": fit["row_ids"], "x": x_arr.tolist(), "y": y_bin.tolist()}))
                    .mark_circle(size=42, opacity=max(0.15, opts.alpha), color="#333333", clip=True)
                    .encode(
                        x=alt.X("x:Q", title=sub.display_name(xv), scale=alt.Scale(zero=False)),
                        y=alt.Y("y:Q", title=y_title, scale=alt.Scale(domain=[-0.05, 1.05])),
                        tooltip=[
                            alt.Tooltip("_row_id:Q", title="Row"),
                            alt.Tooltip("x:Q", format=".3f", title=sub.display_name(xv)),
                            alt.Tooltip("y:Q", format=".1f", title="Outcome (0/1)"),
                        ],
                    )
                ]
                if curves:
                    first_k = next(iter(curves))
                    xg, yg = curves[first_k]
                    layers.append(
                        alt.Chart(pl.DataFrame({"x": xg.tolist(), "y": yg.tolist()}))
                        .mark_line(strokeWidth=2.3, color="#1F5A9C", clip=True)
                        .encode(
                            x=alt.X("x:Q", title=sub.display_name(xv), scale=alt.Scale(zero=False)),
                            y=alt.Y("y:Q", title=y_title, scale=alt.Scale(domain=[-0.05, 1.05])),
                        )
                    )
                report.plot(
                    "glinmod_model_plot",
                    "GLM Model Plot",
                    alt.layer(*layers).properties(width=opts.plot_width, height=opts.plot_height),
                    caption=f"Curves show {fit['family']} GLM predicted probabilities ({fit['link']} link).",
                    width=opts.plot_width,
                    height=opts.plot_height,
                )
            else:
                mp = render_flexplot_chart(
                    sub,
                    opts.dependent,
                    dep_decl,
                    variables[:2],
                    var_types[: min(2, len(variables))],
                    variables[2:4],
                    var_types[2 : min(4, len(variables))],
                    alpha=opts.alpha,
                    jitx=opts.jitx,
                    jity=opts.jity,
                    fit_type="None",
                    width=opts.plot_width,
                    height=opts.plot_height,
                )
                if "chart" in mp:
                    report.plot("glinmod_model_plot", "GLM Model Plot", mp["chart"], width=mp["width"], height=mp["height"])
        else:
            curves = _compute_glm_curves(sub, opts.dependent, dep_decl, variables, var_types, fit)
            plot_vars = variables[:2]
            plot_vtypes = var_types[: len(plot_vars)]
            panel_vars = variables[2:4]
            panel_vtypes = var_types[2 : 2 + len(panel_vars)]
            mp = render_flexplot_chart(
                sub,
                opts.dependent,
                dep_decl,
                plot_vars,
                plot_vtypes,
                panel_vars,
                panel_vtypes,
                alpha=opts.alpha,
                jitx=opts.jitx,
                jity=opts.jity,
                confidence=False,
                fit_type="None",
                intervals="Standard errors",
                palette="GGplot Default",
                bw=False,
                ghost=opts.ghost if panel_vars else False,
                width=opts.plot_width,
                height=opts.plot_height,
                override_smooth_curves=curves,
            )
            if "chart" in mp:
                report.plot(
                    "glinmod_model_plot",
                    "GLM Model Plot",
                    mp["chart"],
                    caption=f"Curves show {fit['family']} GLM predicted values on the response scale ({fit['link']} link).",
                    width=mp["width"],
                    height=mp["height"],
                )

    if opts.univariates:
        all_cols = list(dict.fromkeys([opts.dependent] + list(variables)))
        all_types = [dep_decl] + list(var_types)
        df_u, _ = extract_complete_df(sub, all_cols)
        if df_u.height > 0:
            ch_u, uw, uh = build_univariate_grid(df_u, sub, all_cols, all_types, width=opts.plot_width, height=opts.plot_height)
            report.plot("glinmod_univariate_plot", "Univariate Distributions", ch_u, width=uw, height=uh)

    return report
