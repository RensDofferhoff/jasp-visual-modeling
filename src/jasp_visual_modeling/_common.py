"""Shared QML coercion, factor ordering, design matrix compiler, and plot helpers for `jaspVisualModelingNeo`.

Delegates palettes, KDE, Flexplot binning/beeswarm/summaries/labelExpr to `jasp_graphs`,
QR column rank selection to `jasp_stats.design`, and LOESS/polynomial smoothers to `jasp_stats.timeseries`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
from typing import Any, Sequence

import altair as alt
import numpy as np
import polars as pl

import jasp
import jasp_graphs as jg
from jasp.time import is_numeric_column
from jasp_graphs import (
    EXTRA_DISCRETE_PALETTES as _DISCRETE_PALETTES,
    discrete_color_scale as _jg_discrete_color_scale,
    fft_gaussian_kde,
    resolve_discrete_palette as _jg_resolve_discrete_palette,
)
from jasp_graphs.flexplot import (
    beeswarm_offsets,
    bin_continuous,
    build_label_expr,
    compute_panel_summary as categorical_summary,
)
from jasp_stats.design import qr_independent_cols
from jasp_stats.timeseries import (
    fit_smoother_1d,
    loess_1d,
    loess_eval_weights as _loess_eval_weights,
)


# ── Factor Levels & Complete-Case Projection ─────────────────────────────────


def ordered_levels_for_col(view: jasp.Dataset | jasp.DatasetView, col: str) -> list[str]:
    """Return canonical JASP factor level order (honoring `pl.Enum` manifest levels)."""
    series = view.select([col]).to_polars().get_column(col)
    return jasp.factor_levels(series, observed_only=False)


def extract_complete_df(
    view: jasp.Dataset | jasp.DatasetView,
    cols: Sequence[str],
) -> tuple[pl.DataFrame, list[int]]:
    """Project columns with `_row_id`, filter to complete finite rows, and return `(df, row_ids)`."""
    uniq = list(dict.fromkeys(cols))
    sub = view.select(uniq)
    df_raw = sub.to_polars(include_row_id=True)
    if df_raw.height == 0:
        return df_raw, []
    mask = pl.lit(True)
    for c in uniq:
        expr = pl.col(c).is_not_null()
        if df_raw.schema[c].is_float():
            expr = expr & pl.col(c).is_finite()
        mask = mask & expr
    df = df_raw.filter(mask)
    rids = [int(r) for r in df.get_column("__row_id").to_list()] if df.height > 0 else []
    return df, rids


# ── Palettes (defaulting to Flexplot's "GGplot Default") ─────────────────────


def resolve_discrete_palette(
    name: str | None,
    n: int,
    *,
    grayscale: bool = False,
) -> list[str]:
    """Return `n` hex colors for discrete groups (honoring grayscale, defaulting to GGplot Default)."""
    return _jg_resolve_discrete_palette(name or "GGplot Default", n, grayscale=grayscale)


def discrete_color_scale(
    domain: Sequence[str],
    palette_name: str | None = "GGplot Default",
    *,
    grayscale: bool = False,
) -> alt.Scale:
    return _jg_discrete_color_scale(domain, palette_name or "GGplot Default", grayscale=grayscale)


# ── Interaction Term Parsing & Design Matrix Compiler ────────────────────────


@dataclass(frozen=True)
class ParsedTerm:
    components: tuple[str, ...]
    flag: bool = False  # `polynoms` in linmod, `randeff2` in mixedmod

    @property
    def order(self) -> int:
        return len(self.components)


def parse_interaction_terms(
    raw_interactions: Any,
    variables: Sequence[str],
    flag_key: str = "polynoms",
    parallel_flags: Any = None,
) -> list[ParsedTerm]:
    """Parse JASP `interactions` option into deduplicated `ParsedTerm`s.

    Falls back to main effects for every variable in `variables` when empty.
    """
    var_set = set(variables)
    var_pos = {v: i for i, v in enumerate(variables)}
    items = jasp.qml.unwrap_qml(raw_interactions)
    pflags_raw = jasp.qml.unwrap_qml(parallel_flags)
    pflags: list[bool] = (
        [jasp.qml.coerce_bool(x, False) for x in pflags_raw]
        if isinstance(pflags_raw, (list, tuple))
        else []
    )

    parsed: list[ParsedTerm] = []
    seen_keys: set[tuple[str, ...]] = set()
    if isinstance(items, (list, tuple)):
        for idx, item in enumerate(items):
            comps_raw: Any = None
            flag_val = False
            if isinstance(item, dict):
                comps_raw = item.get("components", item.get("value"))
                if flag_key in item:
                    flag_val = jasp.qml.coerce_bool(item[flag_key], False)
                elif idx < len(pflags):
                    flag_val = pflags[idx]
            elif isinstance(item, (list, tuple)):
                comps_raw = item
                if idx < len(pflags):
                    flag_val = pflags[idx]
            elif isinstance(item, str) and item:
                comps_raw = [p.strip() for p in re.split(r"[:*×]", item) if p.strip()]
                if idx < len(pflags):
                    flag_val = pflags[idx]

            comps = [c for c in jasp.qml.coerce_str_list(comps_raw) if c in var_set]
            uniq_comps = tuple(sorted(dict.fromkeys(comps), key=lambda c: var_pos[c]))
            if not uniq_comps or uniq_comps in seen_keys:
                continue
            seen_keys.add(uniq_comps)
            parsed.append(ParsedTerm(components=uniq_comps, flag=flag_val))

    if not parsed and variables:
        for v in variables:
            parsed.append(ParsedTerm(components=(v,), flag=False))
    return parsed


@dataclass
class ColSpec:
    term_idx: int  # Index into `DesignSpec.terms` (-1 for intercept if present)
    term_label: str  # Human-readable term label (D11-decoded)
    col_label: str  # Human-readable coefficient label (D11-decoded)
    components: tuple[str, ...]
    # List of (var_name, kind, power_or_level): ("__num__", int_power) or ("__cat__", level_str)
    factors: tuple[tuple[str, str, int | str], ...]


@dataclass
class TermSpec:
    key: str  # Internal D11-safe slug / component signature
    label: str  # Display label (D11-decoded)
    components: tuple[str, ...]
    power: int  # 1 for main/interaction, 2/3 for polynomial power terms
    col_indices: list[int] = field(default_factory=list)


@dataclass
class DesignSpec:
    X: np.ndarray  # (n, p)
    col_specs: list[ColSpec]
    terms: list[TermSpec]  # Excludes intercept
    has_intercept: bool
    var_is_num: dict[str, bool]
    var_levels: dict[str, list[str]]
    var_means: dict[str, float]
    display_map: dict[str, str]


def build_design_matrix(
    df: pl.DataFrame,
    view: jasp.Dataset | jasp.DatasetView,
    variables: Sequence[str],
    var_types_decl: Sequence[str],
    terms: Sequence[ParsedTerm],
    *,
    include_intercept: bool = True,
    poly_degree: int = 1,
) -> DesignSpec:
    """Compile a treatment-coded design matrix preserving `jasp.factor_levels` order and raw numeric scale."""
    n = df.height
    display_map = {v: view.display_name(v) for v in variables}
    var_is_num: dict[str, bool] = {}
    var_levels: dict[str, list[str]] = {}
    var_means: dict[str, float] = {}
    num_arrays: dict[str, np.ndarray] = {}
    str_arrays: dict[str, list[str]] = {}

    for i, v in enumerate(variables):
        s = df.get_column(v)
        decl = var_types_decl[i] if i < len(var_types_decl) else ""
        is_num = is_numeric_column(s, decl)
        var_is_num[v] = is_num
        if is_num:
            arr = s.cast(pl.Float64, strict=False).to_numpy()
            num_arrays[v] = arr
            var_means[v] = float(np.mean(arr)) if len(arr) > 0 else 0.0
        else:
            all_lvls = ordered_levels_for_col(view, v)
            vals = [str(x) for x in s.cast(pl.String).to_list()]
            present_set = set(vals)
            present_lvls = [lv for lv in all_lvls if lv in present_set]
            for val in vals:
                if val not in present_lvls:
                    present_lvls.append(val)
            var_levels[v] = present_lvls
            str_arrays[v] = vals

    cols_data: list[np.ndarray] = []
    col_specs: list[ColSpec] = []
    term_specs: list[TermSpec] = []

    if include_intercept:
        cols_data.append(np.ones(n, dtype=np.float64))
        col_specs.append(
            ColSpec(
                term_idx=-1,
                term_label="Intercept",
                col_label="Intercept",
                components=(),
                factors=(),
            )
        )

    def _expand_term(components: tuple[str, ...], power: int) -> None:
        t_idx = len(term_specs)
        base_lbl = jasp.format_term_display(
            components,
            lambda c: display_map.get(c, jg.decode_label(c)),
            sep=" × ",
        )
        t_label = f"{base_lbl}^{power}" if (power > 1 and len(components) == 1) else base_lbl
        t_key = jasp.safe_slug_id("t", f"{'_'.join(components)}_p{power}", t_idx)
        tspec = TermSpec(key=t_key, label=t_label, components=components, power=power, col_indices=[])

        comp_bases: list[list[tuple[str, np.ndarray, tuple[str, str, int | str]]]] = []
        for c in components:
            disp = display_map[c]
            if var_is_num[c]:
                arr = num_arrays[c]
                lbl = f"{disp}^{power}" if power > 1 else disp
                comp_bases.append([(lbl, arr**power, (c, "__num__", power))])
            else:
                lvls = var_levels[c]
                if len(lvls) <= 1:
                    return
                s_arr = np.array(str_arrays[c], dtype=object)
                basis: list[tuple[str, np.ndarray, tuple[str, str, int | str]]] = []
                for lv in lvls[1:]:
                    vec = (s_arr == lv).astype(np.float64)
                    basis.append((f"{disp} ({lv} - {lvls[0]})", vec, (c, "__cat__", lv)))
                comp_bases.append(basis)

        def _recurse(
            depth: int,
            cur_lbls: list[str],
            cur_vec: np.ndarray,
            cur_facs: list[tuple[str, str, int | str]],
        ) -> None:
            if depth == len(comp_bases):
                c_idx = len(cols_data)
                cols_data.append(cur_vec)
                col_specs.append(
                    ColSpec(
                        term_idx=t_idx,
                        term_label=t_label,
                        col_label=" × ".join(cur_lbls),
                        components=components,
                        factors=tuple(cur_facs),
                    )
                )
                tspec.col_indices.append(c_idx)
                return
            for part_lbl, part_vec, part_fac in comp_bases[depth]:
                _recurse(depth + 1, cur_lbls + [part_lbl], cur_vec * part_vec, cur_facs + [part_fac])

        _recurse(0, [], np.ones(n, dtype=np.float64), [])
        if tspec.col_indices:
            term_specs.append(tspec)

    for term in terms:
        _expand_term(term.components, power=1)
        if term.flag and poly_degree >= 2 and len(term.components) == 1 and var_is_num.get(term.components[0], False):
            for deg in range(2, poly_degree + 1):
                _expand_term(term.components, power=deg)

    X = np.column_stack(cols_data) if cols_data else np.empty((n, 0), dtype=np.float64)
    return DesignSpec(
        X=X,
        col_specs=col_specs,
        terms=term_specs,
        has_intercept=include_intercept,
        var_is_num=var_is_num,
        var_levels=var_levels,
        var_means=var_means,
        display_map=display_map,
    )


def eval_design_rows(design: DesignSpec, rows: Sequence[dict[str, Any]]) -> np.ndarray:
    """Evaluate `design.col_specs` on new row dicts (e.g. prediction grids or EMMs)."""
    m = len(rows)
    p = len(design.col_specs)
    X_new = np.ones((m, p), dtype=np.float64)
    for j, cs in enumerate(design.col_specs):
        if not cs.factors:
            continue
        col = np.ones(m, dtype=np.float64)
        for v_name, kind, val in cs.factors:
            if kind == "__num__":
                pwr = int(val)
                vals = np.array([float(r[v_name]) for r in rows], dtype=np.float64)
                col *= vals**pwr
            else:
                target = str(val)
                match = np.array([1.0 if str(r[v_name]) == target else 0.0 for r in rows], dtype=np.float64)
                col *= match
        X_new[:, j] = col
    return X_new


# ── Shared Theme-Free Vega-Lite v6 Plot Builders ─────────────────────────────


def build_univariate_grid(
    df: pl.DataFrame,
    view: jasp.Dataset | jasp.DatasetView,
    cols: Sequence[str],
    types_decl: Sequence[str],
    *,
    width: int = 480,
    height: int = 320,
    n_cols: int = 2,
) -> tuple[alt.TopLevelMixin, int, int]:
    """Grid of theme-free univariate histograms (numeric) and bar charts (categorical)."""
    panels: list[alt.Chart] = []
    cell_w = max(210, min(320, width // max(1, min(n_cols, len(cols)))))
    cell_h = max(170, min(250, int(height * 0.72)))

    for i, c in enumerate(cols):
        s = df.get_column(c)
        disp = view.display_name(c)
        decl = types_decl[i] if i < len(types_decl) else ""
        if is_numeric_column(s, decl):
            arr = s.cast(pl.Float64, strict=False).to_numpy()
            arr = arr[np.isfinite(arr)]
            if len(arr) == 0:
                p = alt.Chart(pl.DataFrame({"t": ["No data"]})).mark_text(size=11).encode(text="t:N").properties(
                    width=cell_w, height=cell_h, title=disp
                )
            else:
                edges, _ = jg.histogram_bin_edges(arr, bin_width_type="sturges")
                cnts, edges = np.histogram(arr, bins=edges)
                hdf = pl.DataFrame(
                    {"bin_start": edges[:-1].tolist(), "bin_end": edges[1:].tolist(), "count": [int(x) for x in cnts.tolist()]}
                )
                p = (
                    alt.Chart(hdf)
                    .mark_bar(opacity=0.82, clip=True)
                    .encode(
                        x=alt.X("bin_start:Q", bin=alt.Bin(binned=True), title=disp),
                        x2="bin_end:Q",
                        y=alt.Y("count:Q", title="Count"),
                        tooltip=[
                            alt.Tooltip("bin_start:Q", format=".3f", title="From"),
                            alt.Tooltip("bin_end:Q", format=".3f", title="To"),
                            alt.Tooltip("count:Q", title="Count"),
                        ],
                    )
                    .properties(width=cell_w, height=cell_h, title=disp)
                )
        else:
            order = ordered_levels_for_col(view, c)
            vals = [str(v) for v in s.cast(pl.String).to_list()]
            counts: dict[str, int] = {}
            for v in vals:
                counts[v] = counts.get(v, 0) + 1
            cats = [lv for lv in order if counts.get(lv, 0) > 0]
            for v in vals:
                if v not in cats:
                    cats.append(v)
            cdf = pl.DataFrame({"cat": cats, "count": [counts[lv] for lv in cats]})
            p = (
                alt.Chart(cdf)
                .mark_bar(opacity=0.85, clip=True)
                .encode(
                    x=alt.X("cat:N", title=disp, sort=cats),
                    y=alt.Y("count:Q", title="Count"),
                    tooltip=[
                        alt.Tooltip("cat:N", title=disp),
                        alt.Tooltip("count:Q", title="Count"),
                    ],
                )
                .properties(width=cell_w, height=cell_h, title=disp)
            )
        panels.append(p)

    rows: list[alt.TopLevelMixin] = []
    for k in range(0, len(panels), n_cols):
        chunk = panels[k : k + n_cols]
        rows.append(alt.hconcat(*chunk, spacing=14) if len(chunk) > 1 else chunk[0])
    chart = alt.vconcat(*rows, spacing=14) if len(rows) > 1 else rows[0]
    actual_cols = min(n_cols, len(panels))
    actual_rows = len(rows)
    return chart, cell_w * actual_cols + 60, cell_h * actual_rows + 60


def build_diagnostics_triptych(
    fitted: np.ndarray,
    residuals: np.ndarray,
    *,
    alpha: float = 0.5,
    bw: bool = False,
    width: int = 480,
    height: int = 320,
) -> tuple[alt.TopLevelMixin, int, int]:
    """Build Flexplot's 3-panel residual diagnostics (Histogram, Residuals vs. Fitted, Scale-Location)."""
    mask = np.isfinite(fitted) & np.isfinite(residuals)
    f = fitted[mask]
    r = residuals[mask]
    cell_w = max(220, min(320, int(width * 0.62)))
    cell_h = max(190, min(260, int(height * 0.78)))
    pt_color = "#222222" if bw else "#333333"
    line_color = "#111111" if bw else "#1F5A9C"
    pt_alpha = max(0.15, min(1.0, alpha))

    # 1. Residual Histogram
    edges, _ = jg.histogram_bin_edges(r, bin_width_type="sturges")
    cnts, edges = np.histogram(r, bins=edges)
    hdf = pl.DataFrame(
        {"bin_start": edges[:-1].tolist(), "bin_end": edges[1:].tolist(), "count": [int(x) for x in cnts.tolist()]}
    )
    p_hist = (
        alt.Chart(hdf)
        .mark_bar(opacity=0.82, clip=True, color="#555555" if bw else "#4C78A8")
        .encode(
            x=alt.X("bin_start:Q", bin=alt.Bin(binned=True), title="Residuals"),
            x2="bin_end:Q",
            y=alt.Y("count:Q", title="Count"),
            tooltip=[
                alt.Tooltip("bin_start:Q", format=".3f", title="From"),
                alt.Tooltip("bin_end:Q", format=".3f", title="To"),
                alt.Tooltip("count:Q", title="Count"),
            ],
        )
        .properties(width=cell_w, height=cell_h, title="Histogram of Residuals")
    )

    # 2. Residuals vs. Fitted (Residual-Dependence plot)
    rdf = pl.DataFrame({"fitted": f.tolist(), "resid": r.tolist()})
    rd_layers: list[alt.Chart] = [
        alt.Chart(pl.DataFrame({"y": [0.0]}))
        .mark_rule(strokeDash=[5, 4], opacity=0.65, strokeWidth=1.2, color="#666666")
        .encode(y=alt.Y("y:Q", title="Residuals")),
        alt.Chart(rdf)
        .mark_circle(size=36, opacity=pt_alpha, color=pt_color, clip=True)
        .encode(
            x=alt.X("fitted:Q", title="Fitted Values", scale=alt.Scale(zero=False)),
            y=alt.Y("resid:Q", title="Residuals", scale=alt.Scale(zero=False)),
            tooltip=[
                alt.Tooltip("fitted:Q", format=".3f", title="Fitted"),
                alt.Tooltip("resid:Q", format=".3f", title="Residual"),
            ],
        ),
    ]
    sm_rd = fit_smoother_1d(f, r, method="loess")
    if sm_rd is not None:
        xg, yh, _, _ = sm_rd
        rd_layers.append(
            alt.Chart(pl.DataFrame({"fitted": xg.tolist(), "resid": yh.tolist()}))
            .mark_line(strokeWidth=2.0, color=line_color, clip=True)
            .encode(
                x=alt.X("fitted:Q", title="Fitted Values", scale=alt.Scale(zero=False)),
                y=alt.Y("resid:Q", title="Residuals", scale=alt.Scale(zero=False)),
            )
        )
    p_rd = alt.layer(*rd_layers).properties(width=cell_w, height=cell_h, title="Residuals vs. Fitted")

    # 3. Scale-Location plot (sqrt(|standardized residuals|) vs fitted)
    r_sd = float(np.std(r, ddof=1)) if len(r) > 1 else 1.0
    r_std = r / r_sd if r_sd > 1e-12 else np.zeros_like(r)
    sqrt_abs = np.sqrt(np.abs(r_std))
    sldf = pl.DataFrame({"fitted": f.tolist(), "sl": sqrt_abs.tolist()})
    sl_layers: list[alt.Chart] = [
        alt.Chart(sldf)
        .mark_circle(size=36, opacity=pt_alpha, color=pt_color, clip=True)
        .encode(
            x=alt.X("fitted:Q", title="Fitted Values", scale=alt.Scale(zero=False)),
            y=alt.Y("sl:Q", title="sqrt(|Std. Residuals|)", scale=alt.Scale(zero=True)),
            tooltip=[
                alt.Tooltip("fitted:Q", format=".3f", title="Fitted"),
                alt.Tooltip("sl:Q", format=".3f", title="sqrt(|Std. Resid|)"),
            ],
        )
    ]
    sm_sl = fit_smoother_1d(f, sqrt_abs, method="loess")
    if sm_sl is not None:
        xg, yh, _, _ = sm_sl
        sl_layers.append(
            alt.Chart(pl.DataFrame({"fitted": xg.tolist(), "sl": np.maximum(0.0, yh).tolist()}))
            .mark_line(strokeWidth=2.0, color=line_color, clip=True)
            .encode(
                x=alt.X("fitted:Q", title="Fitted Values", scale=alt.Scale(zero=False)),
                y=alt.Y("sl:Q", title="sqrt(|Std. Residuals|)", scale=alt.Scale(zero=True)),
            )
        )
    p_sl = alt.layer(*sl_layers).properties(width=cell_w, height=cell_h, title="Scale-Location")

    chart = alt.hconcat(p_hist, p_rd, p_sl, spacing=14)
    return chart, cell_w * 3 + 70, cell_h + 60


__all__ = [
    "ColSpec",
    "DesignSpec",
    "ParsedTerm",
    "TermSpec",
    "_DISCRETE_PALETTES",
    "_loess_eval_weights",
    "beeswarm_offsets",
    "bin_continuous",
    "build_design_matrix",
    "build_diagnostics_triptych",
    "build_label_expr",
    "build_univariate_grid",
    "categorical_summary",
    "discrete_color_scale",
    "eval_design_rows",
    "extract_complete_df",
    "fft_gaussian_kde",
    "fit_smoother_1d",
    "loess_1d",
    "ordered_levels_for_col",
    "parse_interaction_terms",
    "qr_independent_cols",
    "resolve_discrete_palette",
]
