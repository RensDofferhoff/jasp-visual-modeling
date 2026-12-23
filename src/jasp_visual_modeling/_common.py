"""Shared QML coercion, factor ordering, design matrix compiler, smoothers, and plot helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import re
from typing import Any, Literal, Sequence

import altair as alt
import numpy as np
import polars as pl
import pyarrow as pa
from scipy import stats as sp_stats

import jasp
import jasp_graphs as jg
from jasp_stats import bw_nrd0, r_quantile


# ── QML Wire Unwrapping & Coercion ───────────────────────────────────────────


def unwrap_jasp_float(val: Any) -> Any:
    """Recursively unwrap JASP wire float sentinels `{"$jaspFloat": "Inf" | "-Inf" | "NaN"}`."""
    if isinstance(val, dict):
        if "$jaspFloat" in val and len(val) == 1:
            tag = str(val["$jaspFloat"]).strip().lower()
            if tag in ("inf", "+inf", "infinity", "+infinity"):
                return math.inf
            if tag in ("-inf", "-infinity"):
                return -math.inf
            if tag in ("nan", "na"):
                return math.nan
            try:
                return float(val["$jaspFloat"])
            except (TypeError, ValueError):
                return math.nan
        return {k: unwrap_jasp_float(v) for k, v in val.items()}
    if isinstance(val, list):
        return [unwrap_jasp_float(x) for x in val]
    return val


def unwrap_qml(val: Any) -> Any:
    """Unwrap `{value, types}` / `{value, optionKey}` / `{"$jaspFloat": ...}` envelopes."""
    v = unwrap_jasp_float(val)
    if isinstance(v, dict) and "value" in v and ("types" in v or "optionKey" in v):
        return unwrap_jasp_float(v["value"])
    return v


def unwrap_component_scalar(val: Any) -> Any:
    """Unwrap QML 1-element list envelopes (e.g. `["x"]` -> `"x"`, `[0.5]` -> `0.5`)."""
    v = unwrap_qml(val)
    while isinstance(v, list) and len(v) == 1:
        v = unwrap_qml(v[0])
    if isinstance(v, list) and len(v) == 0:
        return None
    return v


def extract_qml_types(raw: Any) -> list[str]:
    """Extract `types` list from a QML `{value, types}` envelope."""
    if isinstance(raw, dict) and "types" in raw:
        t_raw = raw.get("types")
        if isinstance(t_raw, list):
            return [str(unwrap_component_scalar(t) or "") for t in t_raw if t is not None]
        if isinstance(t_raw, str) and t_raw:
            return [t_raw]
    return []


def coerce_str_list(val: Any) -> list[str]:
    v = unwrap_qml(val)
    if v is None:
        return []
    if isinstance(v, str):
        return [v] if v else []
    if isinstance(v, (list, tuple)):
        out: list[str] = []
        for item in v:
            u = unwrap_component_scalar(item)
            if isinstance(u, str) and u:
                out.append(u)
            elif u is not None and not isinstance(u, (dict, list)):
                s = str(u)
                if s:
                    out.append(s)
        return out
    return []


def coerce_single_str(val: Any, default: str = "") -> str:
    v = unwrap_component_scalar(val)
    if v is None:
        return default
    if isinstance(v, list):
        first = unwrap_component_scalar(v[0]) if v else None
        return str(first) if first is not None else default
    return str(v)


def coerce_bool(val: Any, default: bool = False) -> bool:
    v = unwrap_component_scalar(val)
    if v is None or v == "":
        return default
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(v)
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("true", "1", "yes"):
            return True
        if s in ("false", "0", "no", ""):
            return False
    return default


def coerce_float(val: Any, default: float = 0.0) -> float:
    v = unwrap_component_scalar(val)
    if v is None or v == "":
        return default
    if isinstance(v, bool):
        return float(v)
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def coerce_int(val: Any, default: int = 0) -> int:
    v = unwrap_component_scalar(val)
    if v is None or v == "":
        return default
    try:
        f = float(v)
        if not math.isfinite(f):
            return default
        return int(round(f))
    except (TypeError, ValueError):
        return default


# ── Factor Levels, Types & D11-Safe IDs ──────────────────────────────────────


def ordered_levels_for_col(view: jasp.Dataset | jasp.DatasetView, col: str) -> list[str]:
    """Return canonical JASP factor level order (never alphabetically sorting Arrow Dictionary / Enum)."""
    sub = view.select([col])
    pa_tbl = sub.to_pyarrow()
    field = pa_tbl.schema.field(col)
    if field.metadata and b"jasp:levels" in field.metadata:
        try:
            raw_lvls = json.loads(field.metadata[b"jasp:levels"].decode("utf-8"))
            if isinstance(raw_lvls, list):
                return [str(lv) for lv in raw_lvls if lv is not None]
        except (ValueError, UnicodeDecodeError):
            pass
    pa_col = pa_tbl.column(col).combine_chunks()
    if pa.types.is_dictionary(pa_col.type):
        return [str(v) for v in pa_col.dictionary.to_pylist() if v is not None]
    series = sub.to_polars().get_column(col)
    lvls = jasp.factor_levels(series)
    if lvls:
        return [str(v) for v in lvls]
    clean = series.drop_nulls()
    if clean.dtype.is_float():
        clean = clean.filter(~clean.is_nan())
    if clean.dtype.is_float() or clean.dtype.is_integer():
        return [str(v) for v in clean.unique().sort().to_list()]
    # Preserve order of first appearance for plain strings
    seen: set[str] = set()
    ordered: list[str] = []
    for v in clean.cast(pl.String).to_list():
        sv = str(v)
        if sv not in seen:
            seen.add(sv)
            ordered.append(sv)
    return ordered


def is_numeric_column(series: pl.Series, declared_type: str = "") -> bool:
    """Determine whether a column is treated as continuous/numeric vs categorical."""
    dt = declared_type.strip().lower()
    if dt == "scale":
        return True
    if dt in ("nominal", "ordinal"):
        return False
    return bool(series.dtype.is_float() or series.dtype.is_integer())


def safe_slug_id(prefix: str, text: str, idx: int = 0) -> str:
    """Create a D11-token-free deterministic ASCII node ID."""
    decoded = jasp.decode(jasp.slug_node_id(text))
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", decoded).strip("_")
    return f"{prefix}_{idx}_{cleaned}" if cleaned else f"{prefix}_{idx}"


def format_term_display(
    components: Sequence[str],
    display_map: dict[str, str],
    power: int = 1,
) -> str:
    """Format a model term using decoded display names (never raw D11 tokens)."""
    parts = [display_map.get(c, jg.decode_label(c)) for c in components]
    base = " × ".join(parts)
    if power > 1 and len(parts) == 1:
        return f"{base}^{power}"
    return base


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


# ── Palettes ─────────────────────────────────────────────────────────────────


_DISCRETE_PALETTES: dict[str, list[str]] = {
    "ggplot default": ["#F8766D", "#00BA38", "#619CFF", "#C77CFF", "#00BFC4", "#B79F00", "#F564E3", "#00B0F6"],
    "nature": ["#E64B35", "#4DBBD5", "#00A087", "#3C5488", "#F39B7F", "#8491B4", "#91D1C2", "#DC0000"],
    "aaas": ["#3B4992", "#EE0000", "#008B45", "#631879", "#008280", "#BB0021", "#5F559B", "#A20056"],
    "lancet": ["#00468B", "#ED0000", "#42B540", "#0099B4", "#925E9F", "#FDAF91", "#AD002A", "#ADB6B6"],
    "jco": ["#0073C2", "#EFC000", "#868686", "#CD534C", "#7AA6DC", "#003C67", "#8F7700", "#3B3B3B"],
    "tron": ["#FF410D", "#6EE2FF", "#F7C530", "#95CC5E", "#D0DFE6", "#F79D1E", "#748AA6", "#2CA02C"],
    "colorblind": ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7", "#999999"],
    "jasp": ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442", "#333333"],
}


def resolve_discrete_palette(
    name: str | None,
    n: int,
    *,
    grayscale: bool = False,
) -> list[str]:
    """Return `n` hex colors for discrete groups (honoring grayscale)."""
    n_eff = max(1, int(n))
    if grayscale:
        if n_eff == 1:
            return ["#303030"]
        shades = np.linspace(35, 195, n_eff)
        return [f"#{int(round(v)):02X}{int(round(v)):02X}{int(round(v)):02X}" for v in shades]
    key = (name or "GGplot Default").strip().lower()
    pal = _DISCRETE_PALETTES.get(key)
    if pal is None:
        pal_jg = jg.resolve_palette(key)
        pal = list(pal_jg) if pal_jg else _DISCRETE_PALETTES["ggplot default"]
    return [pal[i % len(pal)] for i in range(n_eff)]


def discrete_color_scale(
    domain: Sequence[str],
    palette_name: str | None = "GGplot Default",
    *,
    grayscale: bool = False,
) -> alt.Scale:
    dom = [str(d) for d in domain]
    rng = resolve_discrete_palette(palette_name, len(dom), grayscale=grayscale)
    return alt.Scale(domain=dom, range=rng)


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
    items = unwrap_qml(raw_interactions)
    pflags_raw = unwrap_qml(parallel_flags)
    pflags: list[bool] = (
        [coerce_bool(x, False) for x in pflags_raw]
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
                    flag_val = coerce_bool(item[flag_key], False)
                elif idx < len(pflags):
                    flag_val = pflags[idx]
            elif isinstance(item, (list, tuple)):
                comps_raw = item
                if idx < len(pflags):
                    flag_val = pflags[idx]
            elif isinstance(item, str) and item:
                # Handle "a:b" or "a*b" syntax
                comps_raw = [p.strip() for p in re.split(r"[:*×]", item) if p.strip()]
                if idx < len(pflags):
                    flag_val = pflags[idx]

            comps = [c for c in coerce_str_list(comps_raw) if c in var_set]
            # Preserve unique components sorted by input order for canonical matching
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
    term_idx: int  # Index into `DesignSpec.terms` (0 for intercept if present)
    term_label: str  # Human-readable term label (D11-decoded)
    col_label: str  # Human-readable coefficient label (D11-decoded)
    components: tuple[str, ...]
    # List of (var_name, power_or_level): ("__num__", int_power) or ("__cat__", level_str)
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
        t_label = format_term_display(components, display_map, power=power)
        t_key = safe_slug_id("t", f"{'_'.join(components)}_p{power}", t_idx)
        tspec = TermSpec(key=t_key, label=t_label, components=components, power=power, col_indices=[])

        # Build per-component basis columns: list of (label_part, vec, factor_tuple)
        comp_bases: list[list[tuple[str, np.ndarray, tuple[str, str, int | str]]]] = []
        for c in components:
            disp = display_map[c]
            if var_is_num[c]:
                arr = num_arrays[c]
                lbl = f"{disp}^{power}" if power > 1 else disp
                comp_bases.append([(lbl, arr ** power, (c, "__num__", power))])
            else:
                lvls = var_levels[c]
                if len(lvls) <= 1:
                    return  # Constant factor adds no non-intercept contrast columns
                s_arr = np.array(str_arrays[c], dtype=object)
                basis: list[tuple[str, np.ndarray, tuple[str, str, int | str]]] = []
                for lv in lvls[1:]:  # First level is reference (treatment coding)
                    vec = (s_arr == lv).astype(np.float64)
                    basis.append((f"{disp} ({lv} - {lvls[0]})", vec, (c, "__cat__", lv)))
                comp_bases.append(basis)

        # Cartesian product across interaction components
        def _recurse(depth: int, cur_lbls: list[str], cur_vec: np.ndarray, cur_facs: list[tuple[str, str, int | str]]) -> None:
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
                col *= vals ** pwr
            else:
                target = str(val)
                match = np.array([1.0 if str(r[v_name]) == target else 0.0 for r in rows], dtype=np.float64)
                col *= match
        X_new[:, j] = col
    return X_new


def qr_independent_cols(X: np.ndarray, tol: float = 1e-10) -> list[int]:
    """Identify linearly independent column indices via column-scaled QR (matching R `lm` aliasing)."""
    n, p = X.shape
    if p == 0:
        return []
    norms = np.linalg.norm(X, axis=0)
    nonzero = np.where(norms > 0.0)[0]
    if len(nonzero) == 0:
        return []
    Xs = np.zeros_like(X, dtype=np.float64)
    Xs[:, nonzero] = X[:, nonzero] / norms[nonzero]
    keep: list[int] = []
    # Incremental orthonormal basis check preserves input column order (like R `qr(X)$pivot`)
    q_cols: list[np.ndarray] = []
    for j in range(p):
        if norms[j] <= 0.0:
            continue
        v = Xs[:, j].copy()
        for q in q_cols:
            v -= float(np.dot(q, v)) * q
        # Re-orthogonalize once for stability
        for q in q_cols:
            v -= float(np.dot(q, v)) * q
        v_norm = float(np.linalg.norm(v))
        if v_norm > tol and len(q_cols) < n:
            q_cols.append(v / v_norm)
            keep.append(j)
    return keep


# ── KDE, Binning, Beeswarm Jitter, Summary Intervals & Smoothers ─────────────


def fft_gaussian_kde(
    values: np.ndarray,
    *,
    n_grid: int = 128,
    bw: float | None = None,
    cut: float = 3.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Binned FFT Gaussian KDE matching R `stats::density.default`."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 2:
        raise ValueError("KDE requires at least 2 finite values")
    bandwidth = bw if (bw is not None and bw > 0.0) else bw_nrd0(arr)
    if bandwidth <= 0.0 or not math.isfinite(bandwidth):
        raise ValueError("KDE bandwidth must be positive and finite")
    lo = float(arr.min()) - cut * bandwidth
    hi = float(arr.max()) + cut * bandwidth
    if hi <= lo:
        hi = lo + 1.0
    m = 1
    while m < n_grid:
        m <<= 1
    step = (hi - lo) / (m - 1)
    pos = (arr - lo) / step
    idx_lo = np.floor(pos).astype(np.int64)
    frac = pos - idx_lo
    weights = np.zeros(2 * m, dtype=np.float64)
    valid_lo = (idx_lo >= 0) & (idx_lo < m)
    valid_hi = (idx_lo + 1 >= 0) & (idx_lo + 1 < m)
    np.add.at(weights, idx_lo[valid_lo], (1.0 - frac[valid_lo]) / n)
    np.add.at(weights, idx_lo[valid_hi] + 1, frac[valid_hi] / n)
    kords = np.fft.fftfreq(2 * m, d=step)
    kernel_ft = np.exp(-2.0 * (math.pi * bandwidth * kords) ** 2)
    y_full = np.fft.ifft(np.fft.fft(weights) * kernel_ft).real / step
    return np.linspace(lo, hi, m), np.maximum(0.0, y_full[:m]), bandwidth


def bin_continuous(values: np.ndarray, n_bins: int = 3) -> tuple[list[str], list[str]]:
    """Bin numeric array into ordered quantile intervals (`[a, b]`, `(b, c]`, `(c, d]`)."""
    arr = np.asarray(values, dtype=np.float64)
    fin = arr[np.isfinite(arr)]
    if len(fin) == 0:
        return ([""] * len(arr), [])
    lo, hi = float(np.min(fin)), float(np.max(fin))
    if hi <= lo:
        lbl = f"{lo:.3g}"
        return ([lbl] * len(arr), [lbl])
    probs = [i / n_bins for i in range(1, n_bins)]
    cuts = r_quantile(fin, probs, qtype=7).tolist()
    edges = [lo] + [float(c) for c in cuts] + [hi]
    dedup = [edges[0]]
    for e in edges[1:]:
        if e > dedup[-1] + 1e-12:
            dedup.append(e)
    if len(dedup) < 3:
        dedup = np.linspace(lo, hi, n_bins + 1).tolist()
    k = len(dedup) - 1
    labels: list[str] = [
        f"{'[' if i == 0 else '('}{dedup[i]:.3g}, {dedup[i + 1]:.3g}]"
        for i in range(k)
    ]
    out: list[str] = []
    for v in arr.tolist():
        if not math.isfinite(v):
            out.append("")
            continue
        b_idx = k - 1
        for i in range(k):
            if v <= dedup[i + 1]:
                b_idx = i
                break
        out.append(labels[b_idx])
    return out, labels


def beeswarm_offsets(values: np.ndarray, max_jitter: float, rng: np.random.Generator) -> np.ndarray:
    """Density-proportional deterministic horizontal jitter matching Flexplot's beeswarm points."""
    n = len(values)
    if n == 0 or max_jitter <= 0.0:
        return np.zeros(n, dtype=np.float64)
    raw = rng.uniform(-max_jitter, max_jitter, size=n)
    if n < 3 or float(np.ptp(values)) == 0.0:
        return raw
    try:
        xg, dg, _ = fft_gaussian_kde(values, n_grid=128)
        peak = float(np.max(dg))
        if peak > 0.0:
            w = np.interp(values, xg, dg) / peak
            return raw * np.clip(w, 0.15, 1.0)
    except ValueError:
        pass
    return raw


def categorical_summary(
    vals: np.ndarray,
    intervals: Literal["Quartiles", "Standard errors", "Standard deviations"],
) -> tuple[float, float, float]:
    """Return `(center, lo, hi)` for categorical predictor summaries matching Flexplot."""
    n = len(vals)
    if n == 0:
        return (math.nan, math.nan, math.nan)
    if intervals == "Quartiles":
        q1, med, q3 = r_quantile(vals, [0.25, 0.5, 0.75], qtype=7).tolist()
        return (float(med), float(q1), float(q3))
    mu = float(np.mean(vals))
    if n < 2:
        return (mu, mu, mu)
    sd_v = float(np.std(vals, ddof=1))
    if intervals == "Standard deviations":
        return (mu, mu - sd_v, mu + sd_v)
    se_v = sd_v / math.sqrt(n)
    t_crit = float(sp_stats.t.ppf(0.975, df=n - 1))
    return (mu, mu - t_crit * se_v, mu + t_crit * se_v)


def _loess_eval_weights(x: np.ndarray, x0: float, q: int) -> tuple[np.ndarray, np.ndarray]:
    n = len(x)
    dist = np.abs(x - x0)
    idx = np.argsort(dist, kind="mergesort")[:q]
    d_max = float(dist[idx[-1]])
    if d_max <= 0.0:
        row = np.zeros(n, dtype=np.float64)
        row[idx] = 1.0 / len(idx)
        return idx, row
    u = dist[idx] / d_max
    w = np.where(u < 1.0, (1.0 - u**3) ** 3, 0.0)
    if int(np.sum(w > 0.0)) < min(3, q):
        u = dist[idx] / (d_max * 1.0001)
        w = (1.0 - u**3) ** 3
    x_sub = x[idx]
    xw = (x_sub - x0) / d_max
    n_uniq = int(np.unique(x_sub[w > 0.0]).size)
    deg = 2 if (n_uniq >= 3 and q >= 4) else (1 if n_uniq >= 2 else 0)
    while deg >= 1:
        cols = [np.ones(len(idx), dtype=np.float64), xw]
        if deg == 2:
            cols.append(xw * xw)
        X = np.column_stack(cols)
        XtW = X.T * w
        XtWX = XtW @ X
        e0 = np.zeros(deg + 1, dtype=np.float64)
        e0[0] = 1.0
        try:
            cond = float(np.linalg.cond(XtWX))
            if math.isfinite(cond) and cond < 1e10:
                c = np.linalg.solve(XtWX, e0)
                row = np.zeros(n, dtype=np.float64)
                row[idx] = c @ XtW
                return idx, row
        except np.linalg.LinAlgError:
            pass
        deg -= 1
    w_sum = float(np.sum(w))
    row = np.zeros(n, dtype=np.float64)
    row[idx] = w / w_sum if w_sum > 0.0 else (1.0 / len(idx))
    return idx, row


def loess_1d(
    x: np.ndarray,
    y: np.ndarray,
    x_eval: np.ndarray,
    *,
    span: float = 0.75,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Cleveland degree=2 local polynomial regression (LOESS) with effective df & pointwise SE."""
    n = len(x)
    if n < 3:
        if n == 2 and float(np.ptp(x)) > 0.0:
            slope, intercept = np.polyfit(x, y, 1)
            y_hat = intercept + slope * x_eval
        else:
            y_hat = np.full(len(x_eval), float(np.mean(y)), dtype=np.float64)
        return y_hat, np.zeros_like(y_hat), 1.0

    q = max(3, min(n, int(math.floor(span * n))))
    y_hat = np.empty(len(x_eval), dtype=np.float64)
    se_hat = np.empty(len(x_eval), dtype=np.float64)

    if n <= 800:
        L = np.vstack([_loess_eval_weights(x, float(xi), q)[1] for xi in x])
        r = y - (L @ y)
        I_L = np.eye(n, dtype=np.float64) - L
        M = I_L.T @ I_L
        delta1 = max(1.0, float(np.trace(M)))
        delta2 = max(1.0, float(np.sum(M * M)))
        df_eff = max(1.0, (delta1 * delta1) / delta2)
        s = math.sqrt(max(0.0, float(np.sum(r * r)) / delta1))
        for idx, x0 in enumerate(x_eval.tolist()):
            _, l0 = _loess_eval_weights(x, float(x0), q)
            y_hat[idx] = float(l0 @ y)
            se_hat[idx] = s * math.sqrt(max(0.0, float(np.sum(l0 * l0))))
        return y_hat, se_hat, df_eff

    df_eff = float(max(1, n - 4))
    for idx, x0 in enumerate(x_eval.tolist()):
        dist = np.abs(x - float(x0))
        order = np.argpartition(dist, q - 1)[:q]
        d_max = float(np.max(dist[order]))
        if d_max <= 0.0:
            y_hat[idx] = float(np.mean(y[order]))
            se_hat[idx] = float(np.std(y[order], ddof=1) / math.sqrt(q)) if q > 1 else 0.0
            continue
        u = dist[order] / (d_max * 1.0001)
        w = (1.0 - u**3) ** 3
        x_sub = x[order]
        xw = (x_sub - float(x0)) / d_max
        yw = y[order]
        n_uniq = int(np.unique(x_sub).size)
        deg = 2 if (n_uniq >= 3 and q >= 4) else (1 if n_uniq >= 2 else 0)
        if deg == 0:
            y_hat[idx] = float(np.average(yw, weights=w))
            se_hat[idx] = 0.0
            continue
        cols = [np.ones(q, dtype=np.float64), xw] + ([xw * xw] if deg == 2 else [])
        X = np.column_stack(cols)
        xtwx = (X.T * w) @ X
        xtw2x = (X.T * (w * w)) @ X
        xtwy = (X.T * w) @ yw
        try:
            reg = xtwx + 1e-12 * np.eye(deg + 1)
            beta = np.linalg.solve(reg, xtwy)
            resid = yw - (X @ beta)
            eff_df = max(1.0, float(np.sum(w)) - (deg + 1))
            s2 = float(np.sum(w * resid * resid)) / eff_df
            inv_xtwx = np.linalg.inv(reg)
            cov = inv_xtwx @ xtw2x @ inv_xtwx
            y_hat[idx] = float(beta[0])
            se_hat[idx] = math.sqrt(max(0.0, s2 * float(cov[0, 0])))
        except np.linalg.LinAlgError:
            y_hat[idx] = float(np.average(yw, weights=w))
            se_hat[idx] = 0.0
    return y_hat, se_hat, df_eff


def fit_smoother_1d(
    x: np.ndarray,
    y: np.ndarray,
    *,
    method: str = "loess",
    ci_level: float = 0.95,
    n_grid: int = 80,
    span: float = 0.75,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Fit 1D smoother (`loess`, `lm`/`regression`, `quadratic`, `cubic`) with pointwise t-CI."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(x_arr) & np.isfinite(y_arr)
    x_arr, y_arr = x_arr[mask], y_arr[mask]
    n = len(x_arr)
    if n < 2:
        return None
    x_min, x_max = float(np.min(x_arr)), float(np.max(x_arr))
    if x_max <= x_min:
        return None
    m = method.strip().lower()
    if m == "none":
        return None

    x_grid = np.linspace(x_min, x_max, n_grid)
    n_uniq = int(np.unique(x_arr).size)
    if m in ("loess", "smooth", "gam"):
        if n < 4 or n_uniq < 3:
            m = "lm"
        else:
            y_hat, se_hat, df_eff = loess_1d(x_arr, y_arr, x_grid, span=span)
            t_crit = float(sp_stats.t.ppf(0.5 + 0.5 * ci_level, df=max(1.0, df_eff)))
            return (x_grid, y_hat, y_hat - t_crit * se_hat, y_hat + t_crit * se_hat)

    deg = 1
    if m == "quadratic":
        deg = min(2, n_uniq - 1)
    elif m == "cubic":
        deg = min(3, n_uniq - 1)
    x_mid = 0.5 * (x_min + x_max)
    x_half = 0.5 * (x_max - x_min)
    xs = (x_arr - x_mid) / x_half
    xg = (x_grid - x_mid) / x_half
    X = np.vander(xs, N=deg + 1, increasing=True)
    Xg = np.vander(xg, N=deg + 1, increasing=True)
    beta, *_ = np.linalg.lstsq(X, y_arr, rcond=None)
    y_hat = Xg @ beta
    if n <= deg + 1:
        return (x_grid, y_hat, y_hat.copy(), y_hat.copy())
    resid = y_arr - (X @ beta)
    df_resid = max(1, n - (deg + 1))
    s2 = float(np.sum(resid * resid)) / df_resid
    try:
        xtx_inv = np.linalg.pinv(X.T @ X)
        var_pred = np.maximum(0.0, s2 * np.sum((Xg @ xtx_inv) * Xg, axis=1))
        se_hat = np.sqrt(var_pred)
    except np.linalg.LinAlgError:
        se_hat = np.zeros_like(y_hat)
    t_crit = float(sp_stats.t.ppf(0.5 + 0.5 * ci_level, df=df_resid))
    return (x_grid, y_hat, y_hat - t_crit * se_hat, y_hat + t_crit * se_hat)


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


def build_label_expr(levels: Sequence[str]) -> str:
    """Build a safe Vega-Lite axis `labelExpr` mapping integer ticks `0..k-1` to decoded level names."""
    expr = "''"
    for i in range(len(levels) - 1, -1, -1):
        expr = f"(datum.value == {i} ? {json.dumps(str(levels[i]))} : {expr})"
    return expr
