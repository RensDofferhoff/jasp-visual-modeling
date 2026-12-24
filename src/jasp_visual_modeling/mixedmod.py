"""Mixed Modeling analysis (`mixedmod`) — port of Classic `jaspVisualModeling::mixedmod`."""

from __future__ import annotations

import json
import math
from typing import Any

import altair as alt
import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

import jasp

from ._common import (
    beeswarm_offsets,
    build_design_matrix,
    build_diagnostics_triptych,
    build_label_expr,
    build_univariate_grid,
    coerce_float,
    coerce_int,
    coerce_single_str,
    coerce_str_list,
    discrete_color_scale,
    eval_design_rows,
    extract_complete_df,
    extract_qml_types,
    is_numeric_column,
    ordered_levels_for_col,
    parse_interaction_terms,
    qr_independent_cols,
    unwrap_jasp_float,
)
from ._lmm_engine import RandomBlock, fit_lmm


class MixedmodOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    dependent: str = jasp.Var(min_numeric_levels=2)
    dependent_types: list[str] = Field(default_factory=list, alias="dependent.types")
    variables: list[str] = Field(default_factory=list)
    variables_types: list[str] = Field(default_factory=list, alias="variables.types")
    rvariables: str = ""
    rvariables_types: list[str] = Field(default_factory=list, alias="rvariables.types")
    interactions: Any = Field(default_factory=list)
    randeff2: Any = Field(default_factory=list)

    # Plots & estimation toggles
    model: bool = True
    univariates: bool = True
    residuals: bool = False
    fixeff: bool = True
    randeff: bool = False

    # Plot controls
    alpha: float = Field(default=0.4, ge=0.0, le=1.0)
    jitx: float = Field(default=0.1, ge=0.0, le=0.5)
    jity: float = Field(default=0.0, ge=0.0, le=0.5)
    theme: str = "JASP"
    nsamp: int = Field(default=3, ge=1, le=20)
    plot_width: int = Field(default=480, ge=100, le=2400, alias="plotWidth")
    plot_height: int = Field(default=320, ge=100, le=2400, alias="plotHeight")

    @model_validator(mode="before")
    @classmethod
    def _coerce_qml(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = unwrap_jasp_float(dict(data))
        for key, tkey in (
            ("dependent", "dependent.types"),
            ("variables", "variables.types"),
            ("rvariables", "rvariables.types"),
        ):
            if key in out and tkey not in out and tkey.replace(".", "_") not in out:
                t = extract_qml_types(out[key])
                if t:
                    out[tkey] = t
        return out

    @field_validator("dependent", "rvariables", "theme", mode="before")
    @classmethod
    def _v_str(cls, v: Any) -> str:
        return coerce_single_str(v)

    @field_validator("variables", "dependent_types", "variables_types", "rvariables_types", mode="before")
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

    @field_validator("nsamp", mode="before")
    @classmethod
    def _v_nsamp(cls, v: Any) -> int:
        return max(1, min(20, coerce_int(v, 3)))

    @field_validator("plot_width", "plot_height", mode="before")
    @classmethod
    def _v_dim(cls, v: Any) -> int:
        return max(100, coerce_int(v, 480))


@jasp.step(cache="auto")
def fit_mixedmod_step(
    sub: jasp.DatasetView,
    dependent: str,
    dep_type_decl: str,
    variables: tuple[str, ...],
    var_types_decl: tuple[str, ...],
    rvar: str,
    interactions_json: str,
    randeff2_json: str,
) -> dict[str, Any]:
    """Fit single-grouping Linear Mixed Model via profiled REML matching `lme4::lmer`."""
    _ = dep_type_decl
    used_cols = list(dict.fromkeys([dependent, rvar] + list(variables)))
    df, rids = extract_complete_df(sub, used_cols)
    if df.height < 4:
        return {"error": "At least 4 complete observations are required for Mixed Modeling."}

    y = df.get_column(dependent).cast(pl.Float64, strict=False).to_numpy()
    if not np.all(np.isfinite(y)):
        return {"error": "Dependent variable must be numeric with finite observations."}

    # Cluster grouping levels preserving JASP factor order
    all_clusters = ordered_levels_for_col(sub, rvar)
    cluster_raw = [str(v) for v in df.get_column(rvar).cast(pl.String).to_list()]
    present_set = set(cluster_raw)
    cluster_levels = [lv for lv in all_clusters if lv in present_set]
    for cv in cluster_raw:
        if cv not in cluster_levels:
            cluster_levels.append(cv)
    if len(cluster_levels) < 2:
        return {"error": f"Random variable '{sub.display_name(rvar)}' must have at least 2 distinct clusters."}
    c_to_i = {lv: i for i, lv in enumerate(cluster_levels)}
    group_idx = np.array([c_to_i[v] for v in cluster_raw], dtype=np.int64)

    raw_int = json.loads(interactions_json) if interactions_json else []
    raw_re = json.loads(randeff2_json) if randeff2_json else []
    parsed_terms = parse_interaction_terms(raw_int, variables, flag_key="randeff2", parallel_flags=raw_re)

    fixed_design = build_design_matrix(df, sub, variables, var_types_decl, parsed_terms, include_intercept=True, poly_degree=1)
    keep_cols = qr_independent_cols(fixed_design.X)
    if not keep_cols:
        return {"error": "Fixed-effects design matrix has zero rank."}

    # Build random-effects matrix Z: always includes random intercept + any terms with randeff2=True
    re_terms = [t for t in parsed_terms if t.flag]
    z_cols = [np.ones(df.height, dtype=np.float64)]
    z_labels = ["Intercept"]
    z_col_specs: list[Any] = [fixed_design.col_specs[0]]
    if re_terms:
        re_design = build_design_matrix(df, sub, variables, var_types_decl, re_terms, include_intercept=False, poly_degree=1)
        for j, cs in enumerate(re_design.col_specs):
            # Ensure we don't duplicate intercept or introduce rank-deficient Z columns
            if re_design.X.shape[0] > 0 and float(np.std(re_design.X[:, j])) > 1e-12:
                z_cols.append(re_design.X[:, j])
                z_labels.append(cs.col_label)
                z_col_specs.append(cs)
    Z_mat = np.column_stack(z_cols)
    # Keep random design well-conditioned when there are many random slopes vs obs
    if Z_mat.shape[1] > 1:
        z_keep = qr_independent_cols(Z_mat)
        Z_mat = Z_mat[:, z_keep]
        z_labels = [z_labels[k] for k in z_keep]
        z_col_specs = [z_col_specs[k] for k in z_keep]

    block = RandomBlock(
        group_name=sub.display_name(rvar),
        group_levels=cluster_levels,
        group_idx=group_idx,
        term_labels=z_labels,
        z_rows=Z_mat,
    )

    try:
        res = fit_lmm(fixed_design.X, y, block, reml=True, keep_cols=keep_cols)
    except ValueError as exc:
        return {"error": str(exc)}

    fix_rows: list[dict[str, Any]] = []
    for loc, orig in enumerate(res.keep_cols):
        fix_rows.append(
            {
                "term": fixed_design.col_specs[orig].col_label,
                "estimate": float(res.beta[loc]),
                "se": float(res.se[loc]),
                "df": float(res.df_satt[loc]),
                "t": float(res.t_val[loc]),
                "p": float(res.p_val[loc]),
                "lower": float(res.ci_lo[loc]),
                "upper": float(res.ci_hi[loc]),
            }
        )

    ran_rows: list[dict[str, Any]] = []
    q = block.q
    sds = np.sqrt(np.maximum(np.diag(res.psi), 0.0))
    for k in range(q):
        corr_str = ""
        if k > 0 and sds[k] > 1e-12 and sds[0] > 1e-12:
            corr_val = float(np.clip(res.psi[k, 0] / (sds[k] * sds[0]), -1.0, 1.0))
            corr_str = f"{corr_val:.3f}"
        ran_rows.append(
            {
                "group": block.group_name if k == 0 else "",
                "term": block.term_labels[k],
                "variance": float(res.psi[k, k]),
                "sd": float(sds[k]),
                "corr": corr_str,
            }
        )
    ran_rows.append({"group": "Residual", "term": "", "variance": float(res.sigma2), "sd": float(res.sigma), "corr": ""})

    # Precompute prediction table metadata for sampled cluster trajectories in plot step
    # Store compact serializable arrays (fixed_beta, ranef_b, col_specs metadata)
    return {
        "n_obs": res.n_obs,
        "n_groups": res.n_groups,
        "icc": float(res.icc_null),
        "r2_marg": float(res.r2_marginal),
        "r2_cond": float(res.r2_conditional),
        "sigma2": float(res.sigma2),
        "intercept_var": float(res.psi[0, 0]),
        "aic": float(res.aic),
        "bic": float(res.bic),
        "loglik": float(res.loglik),
        "reml_crit": float(res.reml_crit),
        "is_singular": bool(res.is_singular),
        "messages": list(res.messages),
        "fix_rows": fix_rows,
        "ran_rows": ran_rows,
        "fitted_cond": res.fitted_cond.tolist(),
        "fitted_marg": res.fitted_marg.tolist(),
        "resid": res.residuals.tolist(),
        "beta": res.beta.tolist(),
        "keep_cols": list(res.keep_cols),
        "ranef_b": res.ranef_b.tolist(),
        "cluster_levels": cluster_levels,
        "row_ids": rids,
        "z_labels": z_labels,
        "z_factors": [cs.factors for cs in z_col_specs],
        "x_factors": [cs.factors for cs in fixed_design.col_specs],
        "var_is_num": dict(fixed_design.var_is_num),
        "var_levels": {k: list(v) for k, v in fixed_design.var_levels.items()},
        "var_means": dict(fixed_design.var_means),
    }


def _eval_factors(factors_list: list[Any], rows: list[dict[str, Any]]) -> np.ndarray:
    m = len(rows)
    p = len(factors_list)
    mat = np.ones((m, p), dtype=np.float64)
    for j, facs in enumerate(factors_list):
        if not facs:
            continue
        col = np.ones(m, dtype=np.float64)
        for v_name, kind, val in facs:
            if kind == "__num__":
                pwr = int(val)
                col *= np.array([float(r[v_name]) for r in rows], dtype=np.float64) ** pwr
            else:
                tgt = str(val)
                col *= np.array([1.0 if str(r[v_name]) == tgt else 0.0 for r in rows], dtype=np.float64)
        mat[:, j] = col
    return mat


def _build_mixed_model_plot(
    sub: jasp.DatasetView,
    dependent: str,
    variables: tuple[str, ...],
    var_types_decl: tuple[str, ...],
    rvar: str,
    fit: dict[str, Any],
    *,
    nsamp: int,
    alpha: float,
    jitx: float,
    jity: float,
    width: int,
    height: int,
) -> tuple[alt.TopLevelMixin, int, int]:
    used_cols = list(dict.fromkeys([dependent, rvar] + list(variables)))
    df, rids = extract_complete_df(sub, used_cols)
    y_all = df.get_column(dependent).cast(pl.Float64, strict=False).to_numpy()
    clusters_all = [str(v) for v in df.get_column(rvar).cast(pl.String).to_list()]
    y_label = sub.display_name(dependent)
    r_label = sub.display_name(rvar)

    # Deterministically select `nsamp` representative clusters (evenly spaced across factor order)
    all_lvls = fit["cluster_levels"]
    if len(all_lvls) <= nsamp:
        sel_clusters = list(all_lvls)
    else:
        idxs = np.linspace(0, len(all_lvls) - 1, nsamp).round().astype(int).tolist()
        sel_clusters = list(dict.fromkeys(all_lvls[i] for i in idxs))

    c_to_i = {lv: i for i, lv in enumerate(all_lvls)}
    beta = np.asarray(fit["beta"], dtype=np.float64)
    keep_cols = fit["keep_cols"]
    ranef_b = np.asarray(fit["ranef_b"], dtype=np.float64)
    x_factors = fit["x_factors"]
    z_factors = fit["z_factors"]
    var_is_num = fit["var_is_num"]
    var_levels = fit["var_levels"]
    var_means = fit["var_means"]
    c_scale = discrete_color_scale(sel_clusters, "GGplot Default")
    rng = np.random.default_rng(42)

    # If no fixed predictor, show cluster-level caterpillar / beeswarm of observations vs cluster BLUPs
    if not variables:
        y_span = float(np.ptp(y_all)) if float(np.ptp(y_all)) > 0 else 1.0
        sel_idx = [i for i, cv in enumerate(clusters_all) if cv in set(sel_clusters)]
        pt_rows = []
        for i in sel_idx:
            ci = sel_clusters.index(clusters_all[i])
            jy = float(rng.uniform(-jity * 0.08 * y_span, jity * 0.08 * y_span)) if jity > 0 else 0.0
            jx = float(rng.uniform(-min(0.25, jitx), min(0.25, jitx))) if jitx > 0 else 0.0
            pt_rows.append({"_row_id": rids[i], "x": ci + jx, "y": float(y_all[i] + jy), "cluster": clusters_all[i]})
        blup_rows = [
            {"x": float(ci), "y": float(beta[0] + ranef_b[c_to_i[cl], 0]), "cluster": cl}
            for ci, cl in enumerate(sel_clusters)
        ]
        x_axis = alt.Axis(values=list(range(len(sel_clusters))), labelExpr=build_label_expr(sel_clusters), grid=False, title=r_label)
        x_scale = alt.Scale(domain=[-0.5, len(sel_clusters) - 0.5])
        ch = (
            alt.Chart(pl.DataFrame(pt_rows))
            .mark_circle(size=42, opacity=max(0.15, alpha), clip=True)
            .encode(
                x=alt.X("x:Q", axis=x_axis, scale=x_scale, title=r_label),
                y=alt.Y("y:Q", title=y_label, scale=alt.Scale(zero=False)),
                color=alt.Color("cluster:N", title=r_label, sort=sel_clusters, scale=c_scale, legend=alt.Legend(title=r_label)),
                tooltip=[alt.Tooltip("_row_id:Q", title="Row"), alt.Tooltip("cluster:N", title=r_label), alt.Tooltip("y:Q", format=".3f", title=y_label)],
            )
            + alt.Chart(pl.DataFrame({"y": [float(beta[0])]}))
            .mark_rule(strokeDash=[5, 4], strokeWidth=2.0, color="#111111")
            .encode(y=alt.Y("y:Q", title=y_label))
            + alt.Chart(pl.DataFrame(blup_rows))
            .mark_point(filled=True, size=95, clip=True)
            .encode(
                x=alt.X("x:Q", axis=x_axis, scale=x_scale, title=r_label),
                y=alt.Y("y:Q", title=y_label, scale=alt.Scale(zero=False)),
                color=alt.Color("cluster:N", title=r_label, sort=sel_clusters, scale=c_scale, legend=alt.Legend(title=r_label)),
                tooltip=[alt.Tooltip("cluster:N", title=r_label), alt.Tooltip("y:Q", format=".3f", title="Cluster Mean (BLUP)")],
            )
        ).resolve_scale(color="shared").resolve_legend(color="shared").properties(width=width, height=height)
        return ch, width, height

    x_var = variables[0]
    x_is_num = var_is_num[x_var]
    x_label = sub.display_name(x_var)
    sel_set = set(sel_clusters)
    sel_idx = [i for i, cv in enumerate(clusters_all) if cv in sel_set]
    y_span = float(np.ptp(y_all)) if float(np.ptp(y_all)) > 0 else 1.0

    # Template row for other variables held constant (means for numeric, first level for factor)
    base_row: dict[str, Any] = {}
    for v in variables:
        if var_is_num[v]:
            base_row[v] = var_means[v]
        else:
            base_row[v] = var_levels[v][0]

    if x_is_num:
        x_all = df.get_column(x_var).cast(pl.Float64, strict=False).to_numpy()
        x_min, x_max = float(np.min(x_all)), float(np.max(x_all))
        x_span = x_max - x_min if x_max > x_min else 1.0
        x_grid = np.linspace(x_min, x_max, 60)
        grid_rows = [{**base_row, x_var: float(xv)} for xv in x_grid.tolist()]
        Xg = _eval_factors(x_factors, grid_rows)[:, keep_cols]
        Zg = _eval_factors(z_factors, grid_rows)
        y_pop = Xg @ beta

        line_rows: list[dict[str, Any]] = []
        for cl in sel_clusters:
            yc = y_pop + Zg @ ranef_b[c_to_i[cl]]
            for xv, yv in zip(x_grid.tolist(), yc.tolist()):
                line_rows.append({"x": xv, "y": yv, "cluster": cl})

        pt_rows = []
        for i in sel_idx:
            jx = float(rng.uniform(-jitx * 0.08 * x_span, jitx * 0.08 * x_span)) if jitx > 0 else 0.0
            jy = float(rng.uniform(-jity * 0.08 * y_span, jity * 0.08 * y_span)) if jity > 0 else 0.0
            pt_rows.append(
                {
                    "_row_id": rids[i],
                    "x": float(x_all[i] + jx),
                    "y": float(y_all[i] + jy),
                    "raw_x": float(x_all[i]),
                    "raw_y": float(y_all[i]),
                    "cluster": clusters_all[i],
                }
            )
        pop_df = pl.DataFrame({"x": x_grid.tolist(), "y": y_pop.tolist()})
        x_scale = alt.Scale(domain=[x_min - 0.05 * x_span, x_max + 0.05 * x_span], zero=False)
        ch = (
            alt.Chart(pl.DataFrame(pt_rows))
            .mark_circle(size=40, opacity=max(0.15, alpha), clip=True)
            .encode(
                x=alt.X("x:Q", title=x_label, scale=x_scale),
                y=alt.Y("y:Q", title=y_label, scale=alt.Scale(zero=False)),
                color=alt.Color("cluster:N", title=r_label, sort=sel_clusters, scale=c_scale, legend=alt.Legend(title=r_label)),
                tooltip=[
                    alt.Tooltip("_row_id:Q", title="Row"),
                    alt.Tooltip("cluster:N", title=r_label),
                    alt.Tooltip("raw_x:Q", format=".3f", title=x_label),
                    alt.Tooltip("raw_y:Q", format=".3f", title=y_label),
                ],
            )
            + alt.Chart(pl.DataFrame(line_rows))
            .mark_line(strokeDash=[5, 3], strokeWidth=1.8, opacity=0.9, clip=True)
            .encode(
                x=alt.X("x:Q", title=x_label, scale=x_scale),
                y=alt.Y("y:Q", title=y_label, scale=alt.Scale(zero=False)),
                color=alt.Color("cluster:N", title=r_label, sort=sel_clusters, scale=c_scale, legend=alt.Legend(title=r_label)),
            )
            + alt.Chart(pop_df)
            .mark_line(strokeWidth=2.8, color="#111111", clip=True)
            .encode(
                x=alt.X("x:Q", title=x_label, scale=x_scale),
                y=alt.Y("y:Q", title=y_label, scale=alt.Scale(zero=False)),
            )
        ).resolve_scale(color="shared").resolve_legend(color="shared").properties(width=width, height=height)
        return ch, width, height

    # Categorical primary predictor
    x_lvls = var_levels[x_var]
    x_vals = [str(v) for v in df.get_column(x_var).cast(pl.String).to_list()]
    grid_rows = [{**base_row, x_var: xl} for xl in x_lvls]
    Xg = _eval_factors(x_factors, grid_rows)[:, keep_cols]
    Zg = _eval_factors(z_factors, grid_rows)
    y_pop = Xg @ beta

    line_rows = []
    for cl in sel_clusters:
        yc = y_pop + Zg @ ranef_b[c_to_i[cl]]
        for xi, yv in enumerate(yc.tolist()):
            line_rows.append({"x_pos": float(xi), "x_idx": xi, "y": yv, "cluster": cl})

    pt_rows = []
    for xi, xl in enumerate(x_lvls):
        cell_i = [i for i in sel_idx if x_vals[i] == xl]
        if not cell_i:
            continue
        jx = beeswarm_offsets(y_all[cell_i], min(0.28, jitx), rng)
        for loc_k, row_k in enumerate(cell_i):
            jy = float(rng.uniform(-jity * 0.08 * y_span, jity * 0.08 * y_span)) if jity > 0 else 0.0
            pt_rows.append(
                {"_row_id": rids[row_k], "x_pos": float(xi) + float(jx[loc_k]), "y": float(y_all[row_k] + jy), "cluster": clusters_all[row_k]}
            )
    x_axis = alt.Axis(values=list(range(len(x_lvls))), labelExpr=build_label_expr(x_lvls), grid=False, title=x_label)
    x_scale = alt.Scale(domain=[-0.5, len(x_lvls) - 0.5])
    pop_df = pl.DataFrame({"x_pos": [float(i) for i in range(len(x_lvls))], "x_idx": list(range(len(x_lvls))), "y": y_pop.tolist()})
    ch = (
        alt.Chart(pl.DataFrame(pt_rows))
        .mark_circle(size=40, opacity=max(0.15, alpha), clip=True)
        .encode(
            x=alt.X("x_pos:Q", axis=x_axis, scale=x_scale, title=x_label),
            y=alt.Y("y:Q", title=y_label, scale=alt.Scale(zero=False)),
            color=alt.Color("cluster:N", title=r_label, sort=sel_clusters, scale=c_scale, legend=alt.Legend(title=r_label)),
            tooltip=[alt.Tooltip("_row_id:Q", title="Row"), alt.Tooltip("cluster:N", title=r_label), alt.Tooltip("y:Q", format=".3f", title=y_label)],
        )
        + alt.Chart(pl.DataFrame(line_rows))
        .mark_line(strokeDash=[5, 3], strokeWidth=1.8, opacity=0.9, clip=True)
        .encode(
            x=alt.X("x_pos:Q", axis=x_axis, scale=x_scale, title=x_label),
            y=alt.Y("y:Q", title=y_label, scale=alt.Scale(zero=False)),
            color=alt.Color("cluster:N", title=r_label, sort=sel_clusters, scale=c_scale, legend=alt.Legend(title=r_label)),
            order=alt.Order("x_idx:Q"),
        )
        + alt.Chart(pop_df)
        .mark_line(strokeWidth=2.8, color="#111111", clip=True)
        .encode(
            x=alt.X("x_pos:Q", axis=x_axis, scale=x_scale, title=x_label),
            y=alt.Y("y:Q", title=y_label, scale=alt.Scale(zero=False)),
            order=alt.Order("x_idx:Q"),
        )
    ).resolve_scale(color="shared").resolve_legend(color="shared").properties(width=width, height=height)
    return ch, width, height


@jasp.analysis("mixedmod")
def run_mixedmod(data: jasp.Dataset, opts: MixedmodOptions) -> jasp.Report:
    """NEO Python port of `jaspVisualModeling::mixedmod`."""
    report = jasp.Report()
    if not opts.dependent or not opts.rvariables:
        report.callout(
            "mixedmod_empty",
            "Assign a Dependent Variable and a Random (clustering) Variable to run Mixed Modeling.",
            level="info",
            title="Mixed Modeling",
        )
        return report

    variables = tuple(v for v in dict.fromkeys(opts.variables) if v != opts.rvariables)
    proj_cols = list(dict.fromkeys([opts.dependent, opts.rvariables] + list(variables)))
    sub = data.select(proj_cols)
    dep_decl = opts.dependent_types[0] if opts.dependent_types else ""
    var_types = tuple(opts.variables_types[: len(variables)])

    fit = fit_mixedmod_step(
        sub,
        opts.dependent,
        dep_decl,
        variables,
        var_types,
        opts.rvariables,
        json.dumps(opts.interactions, default=str),
        json.dumps(opts.randeff2, default=str),
    )
    if "error" in fit:
        report.callout("mixedmod_err", fit["error"], level="warning", title="Mixed Modeling")
        return report

    # Model Summary & ICC table
    icc_fns = [
        jasp.Footnote(id=f"mixedmod_icc_fn_{i}", text=msg)
        for i, msg in enumerate(fit["messages"])
    ]
    report.table(
        "mixedmod_icc",
        "Model Summary & ICC",
        columns=[
            jasp.TableColumn(key="n_obs", label="N", type="int"),
            jasp.TableColumn(key="n_groups", label="Clusters", type="int"),
            jasp.TableColumn(key="icc", label="ICC", type="number"),
            jasp.TableColumn(key="r2_marg", label="Marginal R²", type="number"),
            jasp.TableColumn(key="r2_cond", label="Conditional R²", type="number"),
            jasp.TableColumn(key="aic", label="AIC", type="number"),
            jasp.TableColumn(key="bic", label="BIC", type="number"),
            jasp.TableColumn(key="loglik", label="Log-Lik", type="number"),
        ],
        rows=[
            {
                "n_obs": fit["n_obs"],
                "n_groups": fit["n_groups"],
                "icc": fit["icc"],
                "r2_marg": fit["r2_marg"],
                "r2_cond": fit["r2_cond"],
                "aic": fit["aic"],
                "bic": fit["bic"],
                "loglik": fit["loglik"],
            }
        ],
        footnotes=icc_fns,
    )

    if opts.fixeff:
        report.table(
            "mixedmod_table_fixeff",
            "Fixed Effects",
            columns=[
                jasp.TableColumn(key="term", label="Term", type="string"),
                jasp.TableColumn(key="estimate", label="Estimate", type="number"),
                jasp.TableColumn(key="se", label="SE", type="number"),
                jasp.TableColumn(key="df", label="df", type="number"),
                jasp.TableColumn(key="t", label="t", type="number"),
                jasp.TableColumn(key="p", label="p", type="pvalue"),
                jasp.TableColumn(key="lower", label="95% CI Lower", type="number"),
                jasp.TableColumn(key="upper", label="95% CI Upper", type="number"),
            ],
            rows=list(fit["fix_rows"]),
            footnotes=[
                jasp.Footnote(
                    id="mixedmod_fe_fn_0",
                    text="Denominator degrees of freedom computed using Satterthwaite approximation (REML).",
                )
            ],
        )

    if opts.randeff:
        report.table(
            "mixedmod_table_randeff",
            "Random Effects Variance Components",
            columns=[
                jasp.TableColumn(key="group", label="Group", type="string"),
                jasp.TableColumn(key="term", label="Term", type="string"),
                jasp.TableColumn(key="variance", label="Variance", type="number"),
                jasp.TableColumn(key="sd", label="SD", type="number"),
                jasp.TableColumn(key="corr", label="Corr", type="string"),
            ],
            rows=list(fit["ran_rows"]),
        )

    if opts.model:
        ch_m, mw, mh = _build_mixed_model_plot(
            sub,
            opts.dependent,
            variables,
            var_types,
            opts.rvariables,
            fit,
            nsamp=opts.nsamp,
            alpha=opts.alpha,
            jitx=opts.jitx,
            jity=opts.jity,
            width=opts.plot_width,
            height=opts.plot_height,
        )
        report.plot(
            "mixedmod_model_plot",
            "Mixed Model Plot",
            ch_m,
            caption=f"Solid black line shows population-average fixed effect; dashed colored lines show {min(opts.nsamp, fit['n_groups'])} sampled cluster trajectories.",
            width=mw,
            height=mh,
        )

    if opts.univariates:
        all_cols = list(dict.fromkeys([opts.dependent] + list(variables) + [opts.rvariables]))
        all_types = [dep_decl] + list(var_types) + ["nominal"]
        df_u, _ = extract_complete_df(sub, all_cols)
        if df_u.height > 0:
            ch_u, uw, uh = build_univariate_grid(df_u, sub, all_cols, all_types, width=opts.plot_width, height=opts.plot_height)
            report.plot("mixedmod_univariate_plot", "Univariate Distributions", ch_u, width=uw, height=uh)

    if opts.residuals:
        ch_d, dw, dh = build_diagnostics_triptych(
            np.asarray(fit["fitted_cond"], dtype=np.float64),
            np.asarray(fit["resid"], dtype=np.float64),
            alpha=opts.alpha,
            width=opts.plot_width,
            height=opts.plot_height,
        )
        report.plot("mixedmod_diagnostics_plot", "Residual Diagnostics", ch_d, width=dw, height=dh)

    return report
