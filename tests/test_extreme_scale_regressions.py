"""Regression tests for extreme-scale responses and predictors in `jasp_visual_modeling`."""

from __future__ import annotations

import math
import warnings
from pathlib import Path

import numpy as np
import polars as pl

import jasp
import jasp.testing as jt
import jasp_visual_modeling as jvm


def _make_vm_ds(tmp_path: Path) -> jt.Dataset:
    rng = np.random.default_rng(61)
    n = 60
    x = rng.normal(0.0, 1.0, size=n)
    y = 1.5 * x + rng.normal(0.0, 1.0, size=n)
    df = pl.DataFrame(
        {
            "y_norm": y,
            "y_wide": y * 5e99,
            "y_narrow": y * 5e-100,
            "x_norm": x,
            "x_wide": x * 5e99,
            "x_narrow": x * 5e-100,
            "x_expon": np.geomspace(1e-40, 3.44e57, n),
            "grp": ["m" if i % 2 == 0 else "f" for i in range(n)],
            "cluster": [str((i % 5) + 1) for i in range(n)],
        }
    )
    return jt.make_dataset(df, tmp_path / "vm_ext.arrow", column_types={"grp": "nominal", "cluster": "nominal"})


def _get_table(doc: jasp.ResultDocument, table_id: str) -> jasp.TableNode:
    for node in doc.nodes:
        if isinstance(node, jasp.TableNode) and node.id == table_id:
            return node
    raise AssertionError(f"Table {table_id!r} not found")


def test_linmod_glinmod_mixedmod_scale_invariance_no_spurious_nan(tmp_path: Path) -> None:
    """`linmod`, `glinmod`, and `mixedmod` must produce finite scale-invariant stats on 1e99 and 1e-100."""
    ds = _make_vm_ds(tmp_path)

    # 1. linmod: narrow response, wide/narrow/expon predictors
    ref_lm = jt.run_analysis(jvm.MODULE.analyses["linmod"], ds, {"dependent": "y_norm", "variables": ["x_norm", "grp"], "pval": True})
    ref_slopes = _get_table(ref_lm.document, "linmod_table_slopes").rows
    for dep, preds in [
        ("y_narrow", ["x_norm", "grp"]),
        ("y_wide", ["x_norm", "grp"]),
        ("y_norm", ["x_wide"]),
        ("y_norm", ["x_narrow"]),
        ("y_norm", ["x_expon"]),
    ]:
        out = jt.run_analysis(jvm.MODULE.analyses["linmod"], ds, {"dependent": dep, "variables": preds, "pval": True})
        jt.assert_valid_document(out.document)
        slopes = _get_table(out.document, "linmod_table_slopes").rows
        for row in slopes:
            assert math.isfinite(row["val"]) and math.isfinite(row["se"]) and math.isfinite(row["t"]) and math.isfinite(row["p"])
        terms = _get_table(out.document, "linmod_table_terms").rows
        for row in terms:
            assert math.isfinite(row["f"]) and math.isfinite(row["p"])
        if dep in ("y_narrow", "y_wide"):
            assert math.isclose(slopes[1]["t"], ref_slopes[1]["t"], rel_tol=1e-9)

    # 2. glinmod (Normal): narrow response, wide/narrow/expon predictors
    for dep, preds in [
        ("y_narrow", ["x_norm", "grp"]),
        ("y_wide", ["x_norm", "grp"]),
        ("y_norm", ["x_wide"]),
        ("y_norm", ["x_narrow"]),
        ("y_norm", ["x_expon"]),
    ]:
        out = jt.run_analysis(jvm.MODULE.analyses["glinmod"], ds, {"dependent": dep, "variables": preds, "family": "Normal"})
        jt.assert_valid_document(out.document)
        ests = _get_table(out.document, "glinmod_table_ests").rows
        for row in ests:
            assert math.isfinite(row["estimate"]) and math.isfinite(row["se"]) and math.isfinite(row["stat"]) and math.isfinite(row["p"])

    # 3. mixedmod: wide and narrow responses with zero matmul overflow warnings
    ref_mm = jt.run_analysis(
        jvm.MODULE.analyses["mixedmod"],
        ds,
        {"dependent": "y_norm", "variables": ["x_norm"], "rvariables": "cluster"},
    )
    ref_fix = _get_table(ref_mm.document, "mixedmod_table_fixeff").rows
    for dep in ("y_wide", "y_narrow"):
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter("always", RuntimeWarning)
            out = jt.run_analysis(
                jvm.MODULE.analyses["mixedmod"],
                ds,
                {"dependent": dep, "variables": ["x_norm"], "rvariables": "cluster"},
            )
        assert not [w for w in ws if issubclass(w.category, RuntimeWarning)]
        jt.assert_valid_document(out.document)
        fix = _get_table(out.document, "mixedmod_table_fixeff").rows
        for r_ref, r_cur in zip(ref_fix, fix):
            assert math.isfinite(r_cur["t"]) and math.isfinite(r_cur["df"]) and math.isfinite(r_cur["p"])
            assert math.isclose(r_cur["t"], r_ref["t"], rel_tol=1e-6)
            assert math.isclose(r_cur["df"], r_ref["df"], rel_tol=1e-4)
