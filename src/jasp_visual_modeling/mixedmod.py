"""Mixed Modeling analysis (`mixedmod`) — port of Classic `jaspVisualModeling::mixedmod`."""

from __future__ import annotations

import json
import math
from typing import Any

import altair as alt
import numpy as np
import polars as pl
from pydantic import Field, field_validator

import jasp
from jasp.time import is_numeric_column

from ._common import (
    beeswarm_offsets,
    bin_continuous,
    build_design_matrix,
    build_diagnostics_triptych,
    build_label_expr,
    build_univariate_grid,
    discrete_color_scale,
    eval_design_rows,
    extract_complete_df,
    ordered_levels_for_col,
    parse_interaction_terms,
    qr_independent_cols,
)
from ._lmm_engine import RandomBlock, fit_lmm


class MixedmodOptions(jasp.OptionsModel):
    dependent: jasp.QmlVar = jasp.Var(min_numeric_levels=2)
    dependent_types: jasp.QmlVars = Field(default_factory=list, alias="dependent.types")
    variables: jasp.QmlVars = Field(default_factory=list)
    variables_types: jasp.QmlVars = Field(default_factory=list, alias="variables.types")
    rvariables: jasp.QmlVar = ""
    rvariables_types: jasp.QmlVars = Field(default_factory=list, alias="rvariables.types")
    interactions: Any = Field(default_factory=list)
    randeff2: Any = Field(default_factory=list)

    # Plots & estimation toggles
    model: jasp.QmlBool = True
    univariates: jasp.QmlBool = True
    residuals: jasp.QmlBool = False
    fixeff: jasp.QmlBool = True
    randeff: jasp.QmlBool = False

    # Plot controls
    alpha: jasp.QmlFloat = Field(default=0.4, ge=0.0, le=1.0)
    jitx: jasp.QmlFloat = Field(default=0.1, ge=0.0, le=0.5)
    jity: jasp.QmlFloat = Field(default=0.0, ge=0.0, le=0.5)
    theme: jasp.QmlStr = "JASP"
    nsamp: jasp.QmlInt = Field(default=3, ge=1, le=20)
    plot_width: jasp.QmlInt = Field(default=480, ge=100, le=2400)
    plot_height: jasp.QmlInt = Field(default=320, ge=100, le=2400)

    @field_validator("alpha", mode="before")
    @classmethod
    def _v_alpha(cls, v: Any) -> float:
        return max(0.0, min(1.0, jasp.qml.coerce_float(v, 0.4)))

    @field_validator("jitx", "jity", mode="before")
    @classmethod
    def _v_jit(cls, v: Any) -> float:
        return max(0.0, min(0.5, jasp.qml.coerce_float(v, 0.0)))

    @field_validator("nsamp", mode="before")
    @classmethod
    def _v_nsamp(cls, v: Any) -> int:
        return max(1, min(20, jasp.qml.coerce_int(v, 3)))

    @field_validator("plot_width", "plot_height", mode="before")
    @classmethod
    def _v_dim(cls, v: Any) -> int:
        return max(100, jasp.qml.coerce_int(v, 480))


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


def _select_stratified_clusters(
    all_lvls: list[str],
    clusters_all: list[str],
    panel_keys: list[tuple[str, str]],
    ordered_panel_keys: list[tuple[str, str]],
    nsamp: int,
) -> list[str]:
    """Deterministically select `nsamp` clusters preserving factor order and ensuring panel coverage."""
    n_samp_eff = max(1, min(int(nsamp), len(all_lvls)))
    if len(all_lvls) <= n_samp_eff:
        return list(all_lvls)

    def _even_pick(pool: list[str], k: int) -> list[str]:
        if len(pool) <= k:
            return list(pool)
        if k == 1:
            return [pool[0]]
        idxs = np.linspace(0, len(pool) - 1, k).round().astype(int).tolist()
        return list(dict.fromkeys(pool[i] for i in idxs))

    base_sel = _even_pick(all_lvls, n_samp_eff)
    if len(ordered_panel_keys) <= 1:
        return base_sel

    # Gather clusters present in each non-empty panel (in canonical factor order)
    panel_clusters: list[list[str]] = []
    for pk in ordered_panel_keys:
        present = {clusters_all[i] for i, k in enumerate(panel_keys) if k == pk}
        if present:
            panel_clusters.append([cl for cl in all_lvls if cl in present])

    if not panel_clusters:
        return base_sel

    # If evenly spaced selection already covers every non-empty panel, keep it
    base_set = set(base_sel)
    if all(any(cl in base_set for cl in pc) for pc in panel_clusters):
        return base_sel

    # Stratified pass across panels (e.g. clusters nested within a panel factor)
    per_panel = max(1, n_samp_eff // len(panel_clusters))
    picked: list[str] = []
    picked_set: set[str] = set()
    for pc in panel_clusters:
        unseen = [cl for cl in pc if cl not in picked_set]
        cand = unseen if unseen else pc
        for cl in _even_pick(cand, per_panel):
            if cl not in picked_set:
                picked.append(cl)
                picked_set.add(cl)
    if len(picked) < n_samp_eff:
        rem = [cl for cl in all_lvls if cl not in picked_set]
        for cl in _even_pick(rem, n_samp_eff - len(picked)):
            if cl not in picked_set:
                picked.append(cl)
                picked_set.add(cl)
    return [cl for cl in all_lvls if cl in picked_set][:n_samp_eff]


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
    _ = var_types_decl
    used_cols = list(dict.fromkeys([dependent, rvar] + list(variables)))
    df, rids = extract_complete_df(sub, used_cols)
    y_all = df.get_column(dependent).cast(pl.Float64, strict=False).to_numpy()
    clusters_all = [str(v) for v in df.get_column(rvar).cast(pl.String).to_list()]
    y_label = sub.display_name(dependent)
    r_label = sub.display_name(rvar)

    all_lvls = fit["cluster_levels"]
    c_to_i = {lv: i for i, lv in enumerate(all_lvls)}
    beta = np.asarray(fit["beta"], dtype=np.float64)
    keep_cols = fit["keep_cols"]
    ranef_b = np.asarray(fit["ranef_b"], dtype=np.float64)
    x_factors = fit["x_factors"]
    z_factors = fit["z_factors"]
    var_is_num = fit["var_is_num"]
    var_levels = fit["var_levels"]
    var_means = fit["var_means"]
    rng = np.random.default_rng(42)

    # Case A: If no fixed predictor, show cluster-level caterpillar / beeswarm of observations vs cluster BLUPs
    if not variables:
        sel_clusters = _select_stratified_clusters(
            all_lvls, clusters_all, [("__all__", "__all__")] * len(clusters_all), [("__all__", "__all__")], nsamp
        )
        c_scale = discrete_color_scale(sel_clusters, "GGplot Default")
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

    # Classic Flexplot `make_formula_mixed` slot assignment:
    # v1 -> x-axis, rvar -> color/dashed lines, v2 -> column panels, v3 -> row panels
    x_var = variables[0]
    col_var = variables[1] if len(variables) >= 2 else ""
    row_var = variables[2] if len(variables) >= 3 else ""
    x_is_num = var_is_num[x_var]
    x_label = sub.display_name(x_var)
    col_title = sub.display_name(col_var) if col_var else ""
    row_title = sub.display_name(row_var) if row_var else ""

    def _panel_info(var_name: str) -> tuple[list[str], list[str], dict[str, Any]]:
        if not var_name:
            return ["__all__"] * df.height, ["__all__"], {"__all__": None}
        if var_is_num[var_name]:
            arr = df.get_column(var_name).cast(pl.Float64, strict=False).to_numpy()
            vals, labels = bin_continuous(arr, n_bins=3)
            reps: dict[str, Any] = {}
            for lbl in labels:
                in_b = arr[[v == lbl for v in vals]]
                reps[lbl] = float(np.mean(in_b)) if len(in_b) > 0 else float(var_means[var_name])
            return vals, labels, reps
        vals = [str(v) for v in df.get_column(var_name).cast(pl.String).to_list()]
        labels = list(var_levels[var_name])
        return vals, labels, {lbl: lbl for lbl in labels}

    col_vals, col_levels, col_reps = _panel_info(col_var)
    row_vals, row_levels, row_reps = _panel_info(row_var)
    multi_panel = (len(col_levels) > 1) or (len(row_levels) > 1)
    ordered_pkeys = [(rl, cl) for rl in row_levels for cl in col_levels]
    row_pkeys = list(zip(row_vals, col_vals))

    sel_clusters = _select_stratified_clusters(all_lvls, clusters_all, row_pkeys, ordered_pkeys, nsamp)
    sel_set = set(sel_clusters)
    c_scale = discrete_color_scale(sel_clusters, "GGplot Default")
    c_enc = alt.Color("cluster:N", title=r_label, sort=sel_clusters, scale=c_scale, legend=alt.Legend(title=r_label))

    # Template row for variables held constant (means for numeric, modal/first level for factor)
    base_row: dict[str, Any] = {}
    for v in variables:
        if var_is_num[v]:
            base_row[v] = var_means[v]
        else:
            base_row[v] = var_levels[v][0]

    y_min = float(np.min(y_all))
    y_max = float(np.max(y_all))
    y_span = y_max - y_min if y_max > y_min else 1.0
    y_scale = alt.Scale(domain=[y_min - 0.08 * y_span, y_max + 0.08 * y_span], zero=False)

    cell_w = int(width) if not multi_panel else max(220, min(320, int(width // max(1, len(col_levels)))))
    cell_h = int(height) if not multi_panel else max(200, min(320, int(height // max(1, len(row_levels)))))

    def _panel_title(cl: str, rl: str) -> str:
        parts: list[str] = []
        if col_var:
            parts.append(f"{col_title}: {cl}")
        if row_var:
            parts.append(f"{row_title}: {rl}")
        return " | ".join(parts)

    def _panel_base(cl: str, rl: str) -> dict[str, Any]:
        pb = dict(base_row)
        if col_var:
            pb[col_var] = col_reps[cl]
        if row_var:
            pb[row_var] = row_reps[rl]
        return pb

    if x_is_num:
        x_all = df.get_column(x_var).cast(pl.Float64, strict=False).to_numpy()
        x_min, x_max = float(np.min(x_all)), float(np.max(x_all))
        x_span = x_max - x_min if x_max > x_min else 1.0
        x_grid_global = np.linspace(x_min, x_max, 60)
        x_scale = alt.Scale(domain=[x_min - 0.05 * x_span, x_max + 0.05 * x_span], zero=False)

        vrows: list[alt.TopLevelMixin] = []
        for rl in row_levels:
            hcells: list[alt.TopLevelMixin] = []
            for cl in col_levels:
                idx_p_all = [i for i in range(df.height) if row_vals[i] == rl and col_vals[i] == cl]
                idx_p_sel = [i for i in idx_p_all if clusters_all[i] in sel_set]
                active_clusters = (
                    [c for c in sel_clusters if any(clusters_all[i] == c for i in idx_p_sel)]
                    if multi_panel
                    else list(sel_clusters)
                )
                if not active_clusters:
                    active_clusters = list(sel_clusters)

                if len(idx_p_all) >= 2:
                    xp_lo, xp_hi = float(np.min(x_all[idx_p_all])), float(np.max(x_all[idx_p_all]))
                    x_grid_p = np.linspace(xp_lo, xp_hi, 60) if xp_hi > xp_lo else x_grid_global
                else:
                    x_grid_p = x_grid_global

                pb = _panel_base(cl, rl)
                grid_rows = [{**pb, x_var: float(xv)} for xv in x_grid_p.tolist()]
                Xg = _eval_factors(x_factors, grid_rows)[:, keep_cols]
                Zg = _eval_factors(z_factors, grid_rows)
                y_pop = Xg @ beta

                line_rows: list[dict[str, Any]] = []
                for c_nm in active_clusters:
                    yc = y_pop + Zg @ ranef_b[c_to_i[c_nm]]
                    for xv, yv in zip(x_grid_p.tolist(), yc.tolist()):
                        line_rows.append({"x": xv, "y": yv, "cluster": c_nm})

                pt_rows = []
                for i in idx_p_sel:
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

                layers_p: list[alt.Chart] = []
                if pt_rows:
                    layers_p.append(
                        alt.Chart(pl.DataFrame(pt_rows))
                        .mark_circle(size=40 if not multi_panel else 34, opacity=max(0.15, alpha), clip=True)
                        .encode(
                            x=alt.X("x:Q", title=x_label, scale=x_scale),
                            y=alt.Y("y:Q", title=y_label, scale=y_scale),
                            color=c_enc,
                            tooltip=[
                                alt.Tooltip("_row_id:Q", title="Row"),
                                alt.Tooltip("cluster:N", title=r_label),
                                alt.Tooltip("raw_x:Q", format=".3f", title=x_label),
                                alt.Tooltip("raw_y:Q", format=".3f", title=y_label),
                            ],
                        )
                    )
                if line_rows:
                    layers_p.append(
                        alt.Chart(pl.DataFrame(line_rows))
                        .mark_line(strokeDash=[5, 3], strokeWidth=1.8, opacity=0.9, clip=True)
                        .encode(
                            x=alt.X("x:Q", title=x_label, scale=x_scale),
                            y=alt.Y("y:Q", title=y_label, scale=y_scale),
                            color=c_enc,
                        )
                    )
                pop_df = pl.DataFrame({"x": x_grid_p.tolist(), "y": y_pop.tolist()})
                layers_p.append(
                    alt.Chart(pop_df)
                    .mark_line(strokeWidth=2.8, color="#111111", clip=True)
                    .encode(
                        x=alt.X("x:Q", title=x_label, scale=x_scale),
                        y=alt.Y("y:Q", title=y_label, scale=y_scale),
                    )
                )
                pch = alt.layer(*layers_p).properties(width=cell_w, height=cell_h)
                pt_title = _panel_title(cl, rl)
                if pt_title:
                    pch = pch.properties(title=pt_title)
                hcells.append(pch)
            vrows.append(alt.hconcat(*hcells, spacing=12) if len(hcells) > 1 else hcells[0])

        ch = (
            (alt.vconcat(*vrows, spacing=12) if len(vrows) > 1 else vrows[0])
            .resolve_scale(color="shared")
            .resolve_legend(color="shared")
        )
        out_w = width if not multi_panel else cell_w * len(col_levels) + 80
        out_h = height if not multi_panel else cell_h * len(row_levels) + 60
        return ch, out_w, out_h

    # Categorical primary predictor
    x_lvls = var_levels[x_var]
    x_vals = [str(v) for v in df.get_column(x_var).cast(pl.String).to_list()]
    x_axis = alt.Axis(values=list(range(len(x_lvls))), labelExpr=build_label_expr(x_lvls), grid=False, title=x_label)
    x_scale = alt.Scale(domain=[-0.5, len(x_lvls) - 0.5])

    vrows = []
    for rl in row_levels:
        hcells = []
        for cl in col_levels:
            idx_p_all = [i for i in range(df.height) if row_vals[i] == rl and col_vals[i] == cl]
            idx_p_sel = [i for i in idx_p_all if clusters_all[i] in sel_set]
            active_clusters = (
                [c for c in sel_clusters if any(clusters_all[i] == c for i in idx_p_sel)]
                if multi_panel
                else list(sel_clusters)
            )
            if not active_clusters:
                active_clusters = list(sel_clusters)

            pb = _panel_base(cl, rl)
            grid_rows = [{**pb, x_var: xl} for xl in x_lvls]
            Xg = _eval_factors(x_factors, grid_rows)[:, keep_cols]
            Zg = _eval_factors(z_factors, grid_rows)
            y_pop = Xg @ beta

            line_rows = []
            for c_nm in active_clusters:
                yc = y_pop + Zg @ ranef_b[c_to_i[c_nm]]
                for xi, yv in enumerate(yc.tolist()):
                    line_rows.append({"x_pos": float(xi), "x_idx": xi, "y": yv, "cluster": c_nm})

            pt_rows = []
            for xi, xl in enumerate(x_lvls):
                cell_i = [i for i in idx_p_sel if x_vals[i] == xl]
                if not cell_i:
                    continue
                jx = beeswarm_offsets(y_all[cell_i], min(0.28, jitx), rng)
                for loc_k, row_k in enumerate(cell_i):
                    jy = float(rng.uniform(-jity * 0.08 * y_span, jity * 0.08 * y_span)) if jity > 0 else 0.0
                    pt_rows.append(
                        {
                            "_row_id": rids[row_k],
                            "x_pos": float(xi) + float(jx[loc_k]),
                            "x_lbl": xl,
                            "y": float(y_all[row_k] + jy),
                            "raw_y": float(y_all[row_k]),
                            "cluster": clusters_all[row_k],
                        }
                    )

            pop_df = pl.DataFrame(
                {
                    "x_pos": [float(i) for i in range(len(x_lvls))],
                    "x_idx": list(range(len(x_lvls))),
                    "x_lbl": list(x_lvls),
                    "y": y_pop.tolist(),
                }
            )
            layers_p = []
            if pt_rows:
                layers_p.append(
                    alt.Chart(pl.DataFrame(pt_rows))
                    .mark_circle(size=40 if not multi_panel else 34, opacity=max(0.15, alpha), clip=True)
                    .encode(
                        x=alt.X("x_pos:Q", axis=x_axis, scale=x_scale, title=x_label),
                        y=alt.Y("y:Q", title=y_label, scale=y_scale),
                        color=c_enc,
                        tooltip=[
                            alt.Tooltip("_row_id:Q", title="Row"),
                            alt.Tooltip("cluster:N", title=r_label),
                            alt.Tooltip("x_lbl:N", title=x_label),
                            alt.Tooltip("raw_y:Q", format=".3f", title=y_label),
                        ],
                    )
                )
            if line_rows:
                layers_p.append(
                    alt.Chart(pl.DataFrame(line_rows))
                    .mark_line(strokeDash=[5, 3], strokeWidth=1.8, opacity=0.9, clip=True)
                    .encode(
                        x=alt.X("x_pos:Q", axis=x_axis, scale=x_scale, title=x_label),
                        y=alt.Y("y:Q", title=y_label, scale=y_scale),
                        color=c_enc,
                        order=alt.Order("x_idx:Q"),
                    )
                )
            layers_p.append(
                alt.Chart(pop_df)
                .mark_line(strokeWidth=2.8, color="#111111", clip=True)
                .encode(
                    x=alt.X("x_pos:Q", axis=x_axis, scale=x_scale, title=x_label),
                    y=alt.Y("y:Q", title=y_label, scale=y_scale),
                    order=alt.Order("x_idx:Q"),
                )
            )
            layers_p.append(
                alt.Chart(pop_df)
                .mark_point(filled=True, size=90, color="#111111", clip=True)
                .encode(
                    x=alt.X("x_pos:Q", axis=x_axis, scale=x_scale, title=x_label),
                    y=alt.Y("y:Q", title=y_label, scale=y_scale),
                    tooltip=[
                        alt.Tooltip("x_lbl:N", title=x_label),
                        alt.Tooltip("y:Q", format=".3f", title="Population Fixed Mean"),
                    ],
                )
            )
            pch = alt.layer(*layers_p).properties(width=cell_w, height=cell_h)
            pt_title = _panel_title(cl, rl)
            if pt_title:
                pch = pch.properties(title=pt_title)
            hcells.append(pch)
        vrows.append(alt.hconcat(*hcells, spacing=12) if len(hcells) > 1 else hcells[0])

    ch = (
        (alt.vconcat(*vrows, spacing=12) if len(vrows) > 1 else vrows[0])
        .resolve_scale(color="shared")
        .resolve_legend(color="shared")
    )
    out_w = width if not multi_panel else cell_w * len(col_levels) + 80
    out_h = height if not multi_panel else cell_h * len(row_levels) + 60
    return ch, out_w, out_h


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
