"""Flexplot visual data exploration analysis (`flexplot`) — port of Classic `jaspVisualModeling`.

Delegates Flexplot rendering directly to `jasp_graphs.flexplot` with `jasp_stats.timeseries.fit_smoother_1d`.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from pydantic import Field, field_validator, model_validator

import jasp
from jasp.time import is_numeric_column
from jasp_graphs.flexplot import render_flexplot
from jasp_stats.timeseries import fit_smoother_1d

from ._common import extract_complete_df, ordered_levels_for_col


class FlexplotOptions(jasp.OptionsModel):
    dependent: jasp.QmlVar = ""
    dependent_types: jasp.QmlVars = Field(default_factory=list, alias="dependent.types")
    variables: jasp.QmlVars = Field(default_factory=list)
    variables_types: jasp.QmlVars = Field(default_factory=list, alias="variables.types")
    paneled_vars: jasp.QmlVars = Field(default_factory=list)
    paneled_vars_types: jasp.QmlVars = Field(default_factory=list, alias="paneledVars.types")

    alpha: jasp.QmlFloat = Field(default=0.4, ge=0.0, le=1.0)
    jitx: jasp.QmlFloat = Field(default=0.1, ge=0.0, le=0.5)
    jity: jasp.QmlFloat = Field(default=0.0, ge=0.0, le=0.5)

    confidence: jasp.QmlBool = False
    type: Literal["Loess", "Regression", "Quadratic", "Cubic", "None"] = "Loess"
    intervals: Literal["Quartiles", "Standard errors", "Standard deviations"] = "Quartiles"

    theme: jasp.QmlStr = "JASP"
    palette: jasp.QmlStr = "GGplot Default"
    bw: jasp.QmlBool = False
    ghost: jasp.QmlBool = True

    name_x: jasp.QmlStr = ""
    name_y: jasp.QmlStr = ""
    name_legend: jasp.QmlStr = ""
    name_cols: jasp.QmlStr = ""
    name_rows: jasp.QmlStr = ""

    plot_width: jasp.QmlInt = Field(default=600, ge=100, le=2400)
    plot_height: jasp.QmlInt = Field(default=450, ge=100, le=2400)

    @model_validator(mode="before")
    @classmethod
    def _coerce_qml(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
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

    @field_validator("alpha", mode="before")
    @classmethod
    def _v_alpha(cls, v: Any) -> float:
        return max(0.0, min(1.0, jasp.qml.coerce_float(v, 0.4)))

    @field_validator("jitx", "jity", mode="before")
    @classmethod
    def _v_jit(cls, v: Any) -> float:
        return max(0.0, min(0.5, jasp.qml.coerce_float(v, 0.0)))

    @field_validator("plot_width", "plot_height", mode="before")
    @classmethod
    def _v_dim(cls, v: Any) -> int:
        return max(100, jasp.qml.coerce_int(v, 480))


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

    decl_map: dict[str, str] = {dependent: dep_type_decl}
    for idx, c in enumerate(variables):
        decl_map.setdefault(c, var_types_decl[idx] if idx < len(var_types_decl) else "")
    for idx, c in enumerate(paneled_vars):
        decl_map.setdefault(c, panel_types_decl[idx] if idx < len(panel_types_decl) else "")

    display_names = {c: sub.display_name(c) for c in used_cols}
    numeric_cols = {c: is_numeric_column(df.get_column(c), decl_map.get(c, "")) for c in used_cols}
    level_orders = {
        c: ordered_levels_for_col(sub, c) for c in used_cols if not numeric_cols[c]
    }

    return render_flexplot(
        df,
        dependent,
        variables,
        paneled_vars,
        display_names=display_names,
        numeric_cols=numeric_cols,
        level_orders=level_orders,
        row_ids=rids_all,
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
        smoother_fn=fit_smoother_1d,
        override_smooth_curves=override_smooth_curves,
    )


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
