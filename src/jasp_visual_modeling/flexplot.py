"""Flexplot visual data exploration analysis (`flexplot`) — port of Classic `jaspVisualModeling`."""

from __future__ import annotations

import math
from typing import Any, Literal

import altair as alt
import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

import jasp
import jasp_graphs as jg

from ._common import (
    beeswarm_offsets,
    bin_continuous,
    build_label_expr,
    categorical_summary,
    coerce_float,
    coerce_int,
    coerce_single_str,
    coerce_str_list,
    discrete_color_scale,
    extract_complete_df,
    extract_qml_types,
    fit_smoother_1d,
    is_numeric_column,
    ordered_levels_for_col,
    resolve_discrete_palette,
    unwrap_jasp_float,
)


class FlexplotOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    dependent: str = ""
    dependent_types: list[str] = Field(default_factory=list, alias="dependent.types")
    variables: list[str] = Field(default_factory=list)
    variables_types: list[str] = Field(default_factory=list, alias="variables.types")
    paneled_vars: list[str] = Field(default_factory=list, alias="paneledVars")
    paneled_vars_types: list[str] = Field(default_factory=list, alias="paneledVars.types")

    alpha: float = Field(default=0.4, ge=0.0, le=1.0)
    jitx: float = Field(default=0.1, ge=0.0, le=0.5)
    jity: float = Field(default=0.0, ge=0.0, le=0.5)

    confidence: bool = False
    type: Literal["Loess", "Regression", "Quadratic", "Cubic", "None"] = "Loess"
    intervals: Literal["Quartiles", "Standard errors", "Standard deviations"] = "Quartiles"

    theme: str = "JASP"
    palette: str = "GGplot Default"
    bw: bool = False
    ghost: bool = True

    name_x: str = Field(default="", alias="nameX")
    name_y: str = Field(default="", alias="nameY")
    name_legend: str = Field(default="", alias="nameLegend")
    name_cols: str = Field(default="", alias="nameCols")
    name_rows: str = Field(default="", alias="nameRows")

    plot_width: int = Field(default=600, ge=100, le=2400, alias="plotWidth")
    plot_height: int = Field(default=450, ge=100, le=2400, alias="plotHeight")

    @model_validator(mode="before")
    @classmethod
    def _coerce_qml(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = unwrap_jasp_float(dict(data))
        for key, tkey in (
            ("dependent", "dependent.types"),
            ("variables", "variables.types"),
            ("paneledVars", "paneledVars.types"),
        ):
            if key in out and tkey not in out and tkey.replace(".", "_") not in out:
                t = extract_qml_types(out[key])
                if t:
                    out[tkey] = t
        if "fittedLineType" in out and "type" not in out:
            out["type"] = out["fittedLineType"]
        if "ghostLine" in out and "ghost" not in out:
            out["ghost"] = out["ghostLine"]
        if "type" in out and isinstance(out["type"], str):
            norm_map = {
                "loess": "Loess",
                "regression": "Regression",
                "lm": "Regression",
                "linear": "Regression",
                "quadratic": "Quadratic",
                "cubic": "Cubic",
                "none": "None",
            }
            out["type"] = norm_map.get(out["type"].strip().lower(), out["type"])
        if "intervals" in out and isinstance(out["intervals"], str):
            imap = {
                "quartiles": "Quartiles",
                "iqr": "Quartiles",
                "standard errors": "Standard errors",
                "se": "Standard errors",
                "sterr": "Standard errors",
                "ci": "Standard errors",
                "standard deviations": "Standard deviations",
                "sd": "Standard deviations",
                "stdev": "Standard deviations",
            }
            out["intervals"] = imap.get(out["intervals"].strip().lower(), out["intervals"])
        return out

    @field_validator(
        "variables", "paneled_vars", "dependent_types", "variables_types", "paneled_vars_types", mode="before"
    )
    @classmethod
    def _v_list(cls, v: Any) -> list[str]:
        return coerce_str_list(v)

    @field_validator(
        "dependent", "theme", "palette", "name_x", "name_y", "name_legend", "name_cols", "name_rows", mode="before"
    )
    @classmethod
    def _v_str(cls, v: Any) -> str:
        return coerce_single_str(v)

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


def _label_override(override: str, default_val: str) -> str:
    return override.strip() if override.strip() else default_val


def _method_key(fit_type: str) -> str:
    return {
        "Loess": "loess",
        "Regression": "lm",
        "Quadratic": "quadratic",
        "Cubic": "cubic",
        "None": "none",
    }.get(fit_type, "loess")


def render_flexplot_chart(
    sub: jasp.DatasetView,
    dependent: str,
    dep_type_decl: str,
    variables: tuple[str, ...],
    var_types_decl: tuple[str, ...],
    paneled_vars: tuple[str, ...],
    panel_types_decl: tuple[str, ...],
    *,
    alpha: float = 0.4,
    jitx: float = 0.1,
    jity: float = 0.0,
    confidence: bool = False,
    fit_type: Literal["Loess", "Regression", "Quadratic", "Cubic", "None"] = "Loess",
    intervals: Literal["Quartiles", "Standard errors", "Standard deviations"] = "Quartiles",
    palette: str = "GGplot Default",
    bw: bool = False,
    ghost: bool = True,
    name_x: str = "",
    name_y: str = "",
    name_legend: str = "",
    name_cols: str = "",
    name_rows: str = "",
    width: int = 600,
    height: int = 450,
    override_smooth_curves: dict[tuple[str, str, str], tuple[np.ndarray, np.ndarray]] | None = None,
) -> dict[str, Any]:
    """Reusable theme-free Vega-Lite v6 Flexplot builder (also used by `linmod` and `glinmod`)."""
    used_cols = list(dict.fromkeys([dependent] + list(variables) + list(paneled_vars)))
    df, rids_all = extract_complete_df(sub, used_cols)
    if df.height == 0:
        return {"error": "No complete observations available for the selected variables."}

    dep_s = df.get_column(dependent)
    dep_is_num = is_numeric_column(dep_s, dep_type_decl)
    dep_disp = sub.display_name(dependent)

    # Case 1: Univariate (0 predictors, 0 panels)
    if not variables and not paneled_vars:
        x_lbl = _label_override(name_x, dep_disp)
        y_lbl = _label_override(name_y, "Count")
        if dep_is_num:
            y_arr = dep_s.cast(pl.Float64, strict=False).to_numpy()
            y_arr = y_arr[np.isfinite(y_arr)]
            if len(y_arr) < 1:
                return {"error": f"Variable '{dep_disp}' has no finite observations."}
            edges, _ = jg.histogram_bin_edges(y_arr, bin_width_type="sturges")
            chart = jg.histogram(y_arr, bin_edges=edges, x_label=x_lbl, y_label=y_lbl, width=width, height=height)
            return {"chart": chart, "width": width, "height": height}
        dep_order = ordered_levels_for_col(sub, dependent)
        str_vals = [str(v) for v in dep_s.cast(pl.String).to_list()]
        counts: dict[str, int] = {}
        for s in str_vals:
            counts[s] = counts.get(s, 0) + 1
        cats = [lv for lv in dep_order if counts.get(lv, 0) > 0]
        for s in str_vals:
            if s not in cats:
                cats.append(s)
        chart = jg.frequency_bar(
            cats,
            [float(counts[c]) for c in cats],
            category_order=cats,
            category_label=x_lbl,
            y_label=y_lbl,
            width=width,
            height=height,
        )
        return {"chart": chart, "width": width, "height": height}

    # Panel columns (up to 2)
    col_var = paneled_vars[0] if len(paneled_vars) >= 1 else ""
    row_var = paneled_vars[1] if len(paneled_vars) >= 2 else ""
    col_title = _label_override(name_cols, sub.display_name(col_var) if col_var else "")
    row_title = _label_override(name_rows, sub.display_name(row_var) if row_var else "")

    def _extract_binned_or_cat(col_name: str, decl_t: str) -> tuple[list[str], list[str]]:
        s = df.get_column(col_name)
        if is_numeric_column(s, decl_t):
            return bin_continuous(s.cast(pl.Float64, strict=False).to_numpy(), n_bins=3)
        order = ordered_levels_for_col(sub, col_name)
        raw_s = [str(v) for v in s.cast(pl.String).to_list()]
        present_set = set(raw_s)
        present = [lv for lv in order if lv in present_set]
        for v in raw_s:
            if v not in present:
                present.append(v)
        return raw_s, present

    col_vals, col_levels = (
        _extract_binned_or_cat(col_var, panel_types_decl[0] if len(panel_types_decl) >= 1 else "")
        if col_var
        else (["__all__"] * df.height, ["__all__"])
    )
    row_vals, row_levels = (
        _extract_binned_or_cat(row_var, panel_types_decl[1] if len(panel_types_decl) >= 2 else "")
        if row_var
        else (["__all__"] * df.height, ["__all__"])
    )
    is_paneled = bool(col_var or row_var)

    # Case 2: 0 predictors + panels
    if not variables and is_paneled:
        x_lbl = _label_override(name_x, dep_disp)
        y_lbl = _label_override(name_y, "Count")
        cell_w = max(180, min(320, int(width // max(1, len(col_levels)))))
        cell_h = max(160, min(280, int(height // max(1, len(row_levels)))))

        if dep_is_num:
            all_y = dep_s.cast(pl.Float64, strict=False).to_numpy()
            edges, _ = jg.histogram_bin_edges(all_y, bin_width_type="sturges")
            x_dom = [float(edges[0]), float(edges[-1])]
            vrows: list[alt.TopLevelMixin] = []
            for rl in row_levels:
                hcells: list[alt.Chart] = []
                for cl in col_levels:
                    idx_p = [i for i in range(df.height) if col_vals[i] == cl and row_vals[i] == rl]
                    title_parts = []
                    if col_var:
                        title_parts.append(f"{col_title}: {cl}")
                    if row_var:
                        title_parts.append(f"{row_title}: {rl}")
                    sub_y = all_y[idx_p]
                    cnts, _ = np.histogram(sub_y, bins=edges) if len(sub_y) > 0 else (np.zeros(len(edges) - 1), edges)
                    hdf = pl.DataFrame(
                        {"b0": edges[:-1].tolist(), "b1": edges[1:].tolist(), "count": [int(c) for c in cnts.tolist()]}
                    )
                    hcells.append(
                        alt.Chart(hdf)
                        .mark_bar(opacity=0.82, clip=True)
                        .encode(
                            x=alt.X("b0:Q", bin=alt.Bin(binned=True), title=x_lbl, scale=alt.Scale(domain=x_dom)),
                            x2="b1:Q",
                            y=alt.Y("count:Q", title=y_lbl),
                        )
                        .properties(width=cell_w, height=cell_h, title=" | ".join(title_parts))
                    )
                vrows.append(alt.hconcat(*hcells, spacing=10) if len(hcells) > 1 else hcells[0])
            chart = (
                alt.vconcat(*vrows, spacing=10).resolve_scale(x="shared", y="shared")
                if len(vrows) > 1
                else vrows[0].resolve_scale(x="shared", y="shared")
            )
            return {"chart": chart, "width": cell_w * len(col_levels) + 60, "height": cell_h * len(row_levels) + 60}

        dep_order = ordered_levels_for_col(sub, dependent)
        all_s = [str(v) for v in dep_s.cast(pl.String).to_list()]
        cats = [lv for lv in dep_order if lv in set(all_s)]
        vrows_c: list[alt.TopLevelMixin] = []
        for rl in row_levels:
            hcells_c: list[alt.Chart] = []
            for cl in col_levels:
                idx_p = [i for i in range(df.height) if col_vals[i] == cl and row_vals[i] == rl]
                title_parts = []
                if col_var:
                    title_parts.append(f"{col_title}: {cl}")
                if row_var:
                    title_parts.append(f"{row_title}: {rl}")
                cnt_map = {c: 0 for c in cats}
                for i in idx_p:
                    cnt_map[all_s[i]] = cnt_map.get(all_s[i], 0) + 1
                cdf = pl.DataFrame({"cat": cats, "count": [cnt_map[c] for c in cats]})
                hcells_c.append(
                    alt.Chart(cdf)
                    .mark_bar(opacity=0.85, clip=True)
                    .encode(x=alt.X("cat:N", title=x_lbl, sort=cats), y=alt.Y("count:Q", title=y_lbl))
                    .properties(width=cell_w, height=cell_h, title=" | ".join(title_parts))
                )
            vrows_c.append(alt.hconcat(*hcells_c, spacing=10) if len(hcells_c) > 1 else hcells_c[0])
        chart = (
            alt.vconcat(*vrows_c, spacing=10).resolve_scale(y="shared")
            if len(vrows_c) > 1
            else vrows_c[0].resolve_scale(y="shared")
        )
        return {"chart": chart, "width": cell_w * len(col_levels) + 60, "height": cell_h * len(row_levels) + 60}

    # Predictors (1 or 2)
    x_var = variables[0]
    x_type_decl = var_types_decl[0] if len(var_types_decl) >= 1 else ""
    x_s = df.get_column(x_var)
    x_is_num = is_numeric_column(x_s, x_type_decl)
    x_label = _label_override(name_x, sub.display_name(x_var))
    y_label = _label_override(name_y, dep_disp)

    grp_var = variables[1] if len(variables) >= 2 else ""
    grp_type_decl = var_types_decl[1] if len(var_types_decl) >= 2 else ""
    grp_label = _label_override(name_legend, sub.display_name(grp_var) if grp_var else "")
    if grp_var:
        grp_vals, grp_levels = _extract_binned_or_cat(grp_var, grp_type_decl)
    else:
        grp_vals, grp_levels = (["__all__"] * df.height, ["__all__"])
    has_grp = bool(grp_var)

    # Case 3: Categorical DV -> proportional grouped bar chart (association plot)
    if not dep_is_num:
        dep_order = ordered_levels_for_col(sub, dependent)
        y_str = [str(v) for v in dep_s.cast(pl.String).to_list()]
        dep_levels = [lv for lv in dep_order if lv in set(y_str)]
        if x_is_num:
            x_cat_vals, x_cat_levels = bin_continuous(x_s.cast(pl.Float64, strict=False).to_numpy(), n_bins=3)
        else:
            x_cat_vals, x_cat_levels = _extract_binned_or_cat(x_var, x_type_decl)

        c_scale = discrete_color_scale(dep_levels, palette, grayscale=bw)
        cell_w = max(220, min(460, int(width // max(1, len(col_levels)))))
        cell_h = max(200, min(360, int(height // max(1, len(row_levels)))))

        vrows_cat: list[alt.TopLevelMixin] = []
        for rl in row_levels:
            hcells_cat: list[alt.Chart] = []
            for cl in col_levels:
                idx_p = [i for i in range(df.height) if col_vals[i] == cl and row_vals[i] == rl]
                rows_bar: list[dict[str, Any]] = []
                for xv in x_cat_levels:
                    sub_idx = [i for i in idx_p if x_cat_vals[i] == xv]
                    tot = max(1, len(sub_idx))
                    for dv_lvl in dep_levels:
                        cnt = sum(1 for i in sub_idx if y_str[i] == dv_lvl)
                        rows_bar.append({"x": xv, "y_lvl": dv_lvl, "prop": cnt / tot, "count": cnt})
                bdf = pl.DataFrame(rows_bar)
                title_parts = []
                if col_var:
                    title_parts.append(f"{col_title}: {cl}")
                if row_var:
                    title_parts.append(f"{row_title}: {rl}")
                hcells_cat.append(
                    alt.Chart(bdf)
                    .mark_bar(opacity=0.88, clip=True)
                    .encode(
                        x=alt.X("x:N", title=x_label, sort=x_cat_levels),
                        xOffset=alt.XOffset("y_lvl:N", sort=dep_levels),
                        y=alt.Y("prop:Q", title=f"Proportion ({y_label})", scale=alt.Scale(domain=[0.0, 1.0])),
                        color=alt.Color("y_lvl:N", title=y_label, sort=dep_levels, scale=c_scale, legend=alt.Legend(title=y_label)),
                        tooltip=[
                            alt.Tooltip("x:N", title=x_label),
                            alt.Tooltip("y_lvl:N", title=y_label),
                            alt.Tooltip("count:Q", title="Count"),
                            alt.Tooltip("prop:Q", format=".3f", title="Proportion"),
                        ],
                    )
                    .properties(width=cell_w, height=cell_h, title=" | ".join(title_parts) if title_parts else "")
                )
            vrows_cat.append(alt.hconcat(*hcells_cat, spacing=10) if len(hcells_cat) > 1 else hcells_cat[0])
        chart = alt.vconcat(*vrows_cat, spacing=10) if len(vrows_cat) > 1 else vrows_cat[0]
        if is_paneled:
            chart = chart.resolve_scale(color="shared").resolve_legend(color="shared")
        return {"chart": chart, "width": cell_w * len(col_levels) + 80, "height": cell_h * len(row_levels) + 60}

    # Case 4: Continuous DV + predictors (+ optional panels)
    y_all = dep_s.cast(pl.Float64, strict=False).to_numpy()
    y_min, y_max = float(np.min(y_all)), float(np.max(y_all))
    y_span = y_max - y_min if y_max > y_min else 1.0
    y_dom = [y_min - 0.08 * y_span, y_max + 0.08 * y_span]
    y_scale = alt.Scale(domain=y_dom, zero=False)
    rng = np.random.default_rng(42)

    color_scale = discrete_color_scale(grp_levels, palette, grayscale=bw) if has_grp else None
    single_color = resolve_discrete_palette(palette, 1, grayscale=bw)[0] if bw else "#333333"
    method_key = _method_key(fit_type)

    cell_w = width if not is_paneled else max(220, min(360, int(width // max(1, len(col_levels)))))
    cell_h = height if not is_paneled else max(200, min(320, int(height // max(1, len(row_levels)))))

    panel_coords = [(rl, cl) for rl in row_levels for cl in col_levels]
    ref_panel = panel_coords[len(panel_coords) // 2]

    # Subcase 4A: Categorical primary predictor -> beeswarm + interval summaries
    if not x_is_num:
        x_vals, x_levels = _extract_binned_or_cat(x_var, x_type_decl)
        tick_vals = list(range(len(x_levels)))
        x_axis = alt.Axis(values=tick_vals, labelExpr=build_label_expr(x_levels), grid=False, title=x_label)
        x_scale = alt.Scale(domain=[-0.5, len(x_levels) - 0.5])

        ref_summary_rows: list[dict[str, Any]] = []
        if ghost and is_paneled:
            r_rl, r_cl = ref_panel
            ref_idx = [i for i in range(df.height) if row_vals[i] == r_rl and col_vals[i] == r_cl]
            for gl in grp_levels:
                for xi, xl in enumerate(x_levels):
                    sub_y = np.array(
                        [y_all[i] for i in ref_idx if x_vals[i] == xl and grp_vals[i] == gl], dtype=np.float64
                    )
                    if len(sub_y) > 0:
                        c_v, _, _ = categorical_summary(sub_y, intervals)
                        ref_summary_rows.append({"x_pos": float(xi), "center": c_v, "grp": gl})

        vrows_b: list[alt.TopLevelMixin] = []
        for rl in row_levels:
            hcells_b: list[alt.LayerChart] = []
            for cl in col_levels:
                idx_p = [i for i in range(df.height) if row_vals[i] == rl and col_vals[i] == cl]
                pt_rows: list[dict[str, Any]] = []
                sum_rows: list[dict[str, Any]] = []
                n_g = max(1, len(grp_levels))

                for g_i, gl in enumerate(grp_levels):
                    dodge = (g_i - 0.5 * (n_g - 1)) * (0.24 / max(1.0, n_g - 0.5)) if has_grp else 0.0
                    for xi, xl in enumerate(x_levels):
                        cell_i = [i for i in idx_p if x_vals[i] == xl and grp_vals[i] == gl]
                        if not cell_i:
                            continue
                        gv = y_all[cell_i]
                        max_j = min(0.28 / max(1, n_g), jitx)
                        j_x = beeswarm_offsets(gv, max_j, rng)
                        j_y = rng.uniform(-jity * 0.1 * y_span, jity * 0.1 * y_span, size=len(cell_i)) if jity > 0.0 else np.zeros(len(cell_i))
                        for loc_k, row_k in enumerate(cell_i):
                            pt_rows.append(
                                {
                                    "_row_id": int(rids_all[row_k]),
                                    "x_pos": float(xi) + dodge + float(j_x[loc_k]),
                                    "x_lbl": xl,
                                    "y": float(y_all[row_k] + j_y[loc_k]),
                                    "raw_y": float(y_all[row_k]),
                                    "grp": gl,
                                }
                            )
                        c_v, lo_v, hi_v = categorical_summary(gv, intervals)
                        sum_rows.append(
                            {"x_pos": float(xi) + dodge, "x_idx": xi, "x_lbl": xl, "center": c_v, "lo": lo_v, "hi": hi_v, "grp": gl}
                        )

                layers_p: list[alt.Chart] = []
                if ghost and is_paneled and (rl, cl) != ref_panel and ref_summary_rows:
                    gdf = pl.DataFrame(ref_summary_rows)
                    layers_p.append(
                        alt.Chart(gdf)
                        .mark_line(color="#C30000", opacity=0.35, strokeDash=[5, 4], strokeWidth=1.8, clip=True)
                        .encode(
                            x=alt.X("x_pos:Q", axis=x_axis, scale=x_scale, title=x_label),
                            y=alt.Y("center:Q", scale=y_scale, title=y_label),
                            detail=alt.Detail("grp:N"),
                        )
                    )

                if pt_rows:
                    pdf = pl.DataFrame(pt_rows)
                    pt_enc: dict[str, Any] = {
                        "x": alt.X("x_pos:Q", axis=x_axis, scale=x_scale, title=x_label),
                        "y": alt.Y("y:Q", scale=y_scale, title=y_label),
                        "tooltip": [
                            alt.Tooltip("_row_id:Q", title="Row"),
                            alt.Tooltip("x_lbl:N", title=x_label),
                            alt.Tooltip("raw_y:Q", format=".3f", title=y_label),
                        ],
                    }
                    if has_grp and color_scale is not None:
                        pt_enc["color"] = alt.Color("grp:N", title=grp_label, sort=grp_levels, scale=color_scale, legend=alt.Legend(title=grp_label))
                        pt_enc["tooltip"].insert(2, alt.Tooltip("grp:N", title=grp_label))
                    else:
                        pt_enc["color"] = alt.value(single_color)

                    if not is_paneled:
                        sel = alt.selection_point(name="jasp_select", fields=["_row_id"], toggle=True)
                        pt_enc["opacity"] = alt.when(sel).then(alt.value(max(0.1, alpha))).otherwise(alt.value(max(0.05, alpha * 0.25)))
                        layers_p.append(alt.Chart(pdf).mark_circle(size=40, clip=True).encode(**pt_enc).add_params(sel))
                    else:
                        layers_p.append(alt.Chart(pdf).mark_circle(size=34, opacity=max(0.1, alpha), clip=True).encode(**pt_enc))

                if sum_rows:
                    sdf = pl.DataFrame(sum_rows)
                    s_col: Any = (
                        alt.Color("grp:N", title=grp_label, sort=grp_levels, scale=color_scale, legend=alt.Legend(title=grp_label))
                        if (has_grp and color_scale is not None)
                        else alt.value("#B22222" if not bw else "#111111")
                    )
                    if len(x_levels) > 1:
                        layers_p.append(
                            alt.Chart(sdf)
                            .mark_line(strokeWidth=1.8, opacity=0.85, clip=True)
                            .encode(
                                x=alt.X("x_pos:Q", axis=x_axis, scale=x_scale, title=x_label),
                                y=alt.Y("center:Q", scale=y_scale, title=y_label),
                                color=s_col,
                                order=alt.Order("x_idx:Q"),
                            )
                        )
                    layers_p.append(
                        alt.Chart(sdf)
                        .mark_rule(strokeWidth=2.2, clip=True)
                        .encode(
                            x=alt.X("x_pos:Q", axis=x_axis, scale=x_scale, title=x_label),
                            y=alt.Y("lo:Q", scale=y_scale, title=y_label),
                            y2="hi:Q",
                            color=s_col,
                        )
                    )
                    layers_p.append(
                        alt.Chart(sdf)
                        .mark_point(filled=True, size=90, clip=True)
                        .encode(
                            x=alt.X("x_pos:Q", axis=x_axis, scale=x_scale, title=x_label),
                            y=alt.Y("center:Q", scale=y_scale, title=y_label),
                            color=s_col,
                            tooltip=[
                                alt.Tooltip("x_lbl:N", title=x_label),
                                alt.Tooltip("center:Q", format=".3f", title="Center"),
                                alt.Tooltip("lo:Q", format=".3f", title="Lower"),
                                alt.Tooltip("hi:Q", format=".3f", title="Upper"),
                            ],
                        )
                    )

                title_parts = []
                if col_var:
                    title_parts.append(f"{col_title}: {cl}")
                if row_var:
                    title_parts.append(f"{row_title}: {rl}")
                if not layers_p:
                    layers_p.append(alt.Chart(pl.DataFrame({"t": ["No data"]})).mark_text(size=11).encode(text="t:N"))
                hcells_b.append(
                    alt.layer(*layers_p).properties(width=cell_w, height=cell_h, title=" | ".join(title_parts) if title_parts else "")
                )
            vrows_b.append(alt.hconcat(*hcells_b, spacing=12) if len(hcells_b) > 1 else hcells_b[0])

        chart = alt.vconcat(*vrows_b, spacing=12) if len(vrows_b) > 1 else vrows_b[0]
        if has_grp:
            chart = chart.resolve_scale(color="shared").resolve_legend(color="shared")
        return {"chart": chart, "width": cell_w * len(col_levels) + 80, "height": cell_h * len(row_levels) + 60}

    # Subcase 4B: Continuous primary predictor -> scatter + smoother / model curve + ghost lines
    x_all = x_s.cast(pl.Float64, strict=False).to_numpy()
    x_min, x_max = float(np.min(x_all)), float(np.max(x_all))
    x_span = x_max - x_min if x_max > x_min else 1.0
    x_dom = [x_min - 0.05 * x_span, x_max + 0.05 * x_span]
    x_scale_q = alt.Scale(domain=x_dom, zero=False)

    smooth_by_panel: dict[tuple[str, str], list[dict[str, Any]]] = {}
    if override_smooth_curves is not None:
        for rl, cl in panel_coords:
            s_rows: list[dict[str, Any]] = []
            for gl in grp_levels:
                curve = override_smooth_curves.get((rl, cl, gl))
                if curve is None:
                    continue
                xg, yh = curve
                for xv, yv in zip(xg.tolist(), yh.tolist()):
                    if math.isfinite(xv) and math.isfinite(yv):
                        s_rows.append({"x": xv, "y": yv, "lo": yv, "hi": yv, "grp": gl})
            smooth_by_panel[(rl, cl)] = s_rows
    elif method_key != "none":
        for rl, cl in panel_coords:
            idx_p = [i for i in range(df.height) if row_vals[i] == rl and col_vals[i] == cl]
            s_rows = []
            for gl in grp_levels:
                g_i = [i for i in idx_p if grp_vals[i] == gl]
                if len(g_i) < 2:
                    continue
                fit = fit_smoother_1d(x_all[g_i], y_all[g_i], method=method_key, ci_level=0.95)
                if fit is None:
                    continue
                xg, yh, clo, chi = fit
                for xv, yv, lv, hv in zip(xg.tolist(), yh.tolist(), clo.tolist(), chi.tolist()):
                    s_rows.append({"x": xv, "y": yv, "lo": lv, "hi": hv, "grp": gl})
            smooth_by_panel[(rl, cl)] = s_rows

    ref_ghost_rows = smooth_by_panel.get(ref_panel, []) if (ghost and is_paneled and (method_key != "none" or override_smooth_curves is not None)) else []

    vrows_s: list[alt.TopLevelMixin] = []
    for rl in row_levels:
        hcells_s: list[alt.LayerChart] = []
        for cl in col_levels:
            idx_p = [i for i in range(df.height) if row_vals[i] == rl and col_vals[i] == cl]
            layers_q: list[alt.Chart] = []

            if ref_ghost_rows and (rl, cl) != ref_panel:
                gdf = pl.DataFrame(ref_ghost_rows)
                layers_q.append(
                    alt.Chart(gdf)
                    .mark_line(color="#C30000", opacity=0.35, strokeDash=[5, 4], strokeWidth=1.8, clip=True)
                    .encode(
                        x=alt.X("x:Q", title=x_label, scale=x_scale_q),
                        y=alt.Y("y:Q", title=y_label, scale=y_scale),
                        detail=alt.Detail("grp:N"),
                    )
                )

            if idx_p:
                jx = rng.uniform(-jitx * 0.08 * x_span, jitx * 0.08 * x_span, size=len(idx_p)) if jitx > 0.0 else np.zeros(len(idx_p))
                jy = rng.uniform(-jity * 0.08 * y_span, jity * 0.08 * y_span, size=len(idx_p)) if jity > 0.0 else np.zeros(len(idx_p))
                p_rows = [
                    {
                        "_row_id": int(rids_all[row_k]),
                        "x": float(x_all[row_k] + jx[loc_k]),
                        "y": float(y_all[row_k] + jy[loc_k]),
                        "raw_x": float(x_all[row_k]),
                        "raw_y": float(y_all[row_k]),
                        "grp": grp_vals[row_k],
                    }
                    for loc_k, row_k in enumerate(idx_p)
                ]
                pdf = pl.DataFrame(p_rows)
                p_enc: dict[str, Any] = {
                    "x": alt.X("x:Q", title=x_label, scale=x_scale_q),
                    "y": alt.Y("y:Q", title=y_label, scale=y_scale),
                    "tooltip": [
                        alt.Tooltip("_row_id:Q", title="Row"),
                        alt.Tooltip("raw_x:Q", format=".3f", title=x_label),
                        alt.Tooltip("raw_y:Q", format=".3f", title=y_label),
                    ],
                }
                if has_grp and color_scale is not None:
                    p_enc["color"] = alt.Color("grp:N", title=grp_label, sort=grp_levels, scale=color_scale, legend=alt.Legend(title=grp_label))
                    p_enc["shape"] = alt.Shape("grp:N", title=grp_label, sort=grp_levels, legend=alt.Legend(title=grp_label))
                    p_enc["tooltip"].append(alt.Tooltip("grp:N", title=grp_label))
                else:
                    p_enc["color"] = alt.value(single_color)

                if not is_paneled:
                    sel = alt.selection_point(name="jasp_select", fields=["_row_id"], toggle=True)
                    p_enc["opacity"] = alt.when(sel).then(alt.value(max(0.1, alpha))).otherwise(alt.value(max(0.05, alpha * 0.25)))
                    layers_q.append(alt.Chart(pdf).mark_point(filled=True, size=46, clip=True).encode(**p_enc).add_params(sel))
                else:
                    layers_q.append(
                        alt.Chart(pdf).mark_point(filled=True, size=38, opacity=max(0.1, alpha), clip=True).encode(**p_enc)
                    )

            s_rows = smooth_by_panel.get((rl, cl), [])
            if s_rows:
                sdf = pl.DataFrame(s_rows)
                if confidence and override_smooth_curves is None:
                    r_enc: dict[str, Any] = {
                        "x": alt.X("x:Q", title=x_label, scale=x_scale_q),
                        "y": alt.Y("lo:Q", title=y_label, scale=y_scale),
                        "y2": "hi:Q",
                    }
                    if has_grp and color_scale is not None:
                        r_enc["color"] = alt.Color("grp:N", title=grp_label, sort=grp_levels, scale=color_scale, legend=alt.Legend(title=grp_label))
                    else:
                        r_enc["color"] = alt.value("#444444")
                    layers_q.append(alt.Chart(sdf).mark_area(opacity=0.2, clip=True).encode(**r_enc))

                l_enc: dict[str, Any] = {
                    "x": alt.X("x:Q", title=x_label, scale=x_scale_q),
                    "y": alt.Y("y:Q", title=y_label, scale=y_scale),
                }
                if has_grp and color_scale is not None:
                    l_enc["color"] = alt.Color("grp:N", title=grp_label, sort=grp_levels, scale=color_scale, legend=alt.Legend(title=grp_label))
                else:
                    l_enc["color"] = alt.value("#1F5A9C" if not bw else "#111111")
                layers_q.append(alt.Chart(sdf).mark_line(strokeWidth=2.2, clip=True).encode(**l_enc))

            title_parts = []
            if col_var:
                title_parts.append(f"{col_title}: {cl}")
            if row_var:
                title_parts.append(f"{row_title}: {rl}")
            if not layers_q:
                layers_q.append(alt.Chart(pl.DataFrame({"t": ["No data"]})).mark_text(size=11).encode(text="t:N"))
            hcells_s.append(
                alt.layer(*layers_q).properties(width=cell_w, height=cell_h, title=" | ".join(title_parts) if title_parts else "")
            )
        vrows_s.append(alt.hconcat(*hcells_s, spacing=12) if len(hcells_s) > 1 else hcells_s[0])

    chart = alt.vconcat(*vrows_s, spacing=12) if len(vrows_s) > 1 else vrows_s[0]
    if has_grp:
        chart = chart.resolve_scale(color="shared", shape="shared").resolve_legend(color="shared", shape="shared")
    return {"chart": chart, "width": cell_w * len(col_levels) + 80, "height": cell_h * len(row_levels) + 60}


@jasp.step(cache="auto")
def build_flexplot_step(
    sub: jasp.DatasetView,
    dependent: str,
    dep_type_decl: str,
    variables: tuple[str, ...],
    var_types_decl: tuple[str, ...],
    paneled_vars: tuple[str, ...],
    panel_types_decl: tuple[str, ...],
    alpha: float,
    jitx: float,
    jity: float,
    confidence: bool,
    fit_type: Literal["Loess", "Regression", "Quadratic", "Cubic", "None"],
    intervals: Literal["Quartiles", "Standard errors", "Standard deviations"],
    palette: str,
    bw: bool,
    ghost: bool,
    name_x: str,
    name_y: str,
    name_legend: str,
    name_cols: str,
    name_rows: str,
    width: int = 600,
    height: int = 450,
) -> dict[str, Any]:
    return render_flexplot_chart(
        sub,
        dependent,
        dep_type_decl,
        variables,
        var_types_decl,
        paneled_vars,
        panel_types_decl,
        alpha=alpha,
        jitx=jitx,
        jity=jity,
        confidence=confidence,
        fit_type=fit_type,
        intervals=intervals,
        palette=palette,
        bw=bw,
        ghost=ghost,
        name_x=name_x,
        name_y=name_y,
        name_legend=name_legend,
        name_cols=name_cols,
        name_rows=name_rows,
        width=width,
        height=height,
    )


@jasp.analysis("flexplot")
def run_flexplot(data: jasp.Dataset, opts: FlexplotOptions) -> jasp.Report:
    """NEO Python port of `jaspVisualModeling::flexplot`."""
    report = jasp.Report()
    if not opts.dependent:
        report.callout(
            "flexplot_empty",
            "Assign a Dependent Variable to generate a Flexplot.",
            level="info",
            title="Flexplot",
        )
        return report

    variables = tuple(opts.variables[:2])
    paneled = tuple(opts.paneled_vars[:2])
    proj_cols = list(dict.fromkeys([opts.dependent] + list(variables) + list(paneled)))
    sub = data.select(proj_cols)

    out = build_flexplot_step(
        sub,
        opts.dependent,
        opts.dependent_types[0] if opts.dependent_types else "",
        variables,
        tuple(opts.variables_types[: len(variables)]),
        paneled,
        tuple(opts.paneled_vars_types[: len(paneled)]),
        opts.alpha,
        opts.jitx,
        opts.jity,
        opts.confidence,
        opts.type,
        opts.intervals,
        opts.palette,
        opts.bw,
        opts.ghost if paneled else False,
        opts.name_x,
        opts.name_y,
        opts.name_legend,
        opts.name_cols,
        opts.name_rows,
        opts.plot_width,
        opts.plot_height,
    )
    if "error" in out:
        report.callout("flexplot_err", out["error"], level="warning", title="Flexplot")
    else:
        report.plot(
            "flexplot_main",
            "Flexplot",
            out["chart"],
            caption="Fife, D. A. (2022). Flexplot: Graphically-based data analysis. Psychological Methods, 27(4):477-496.",
            width=out["width"],
            height=out["height"],
        )
    return report
