"""Comprehensive 4-layer test suite for `jasp-visual-modeling` (`jaspVisualModelingNeo`).

- Layer 0: Manifest, `Description.qml`, QML controls (`check_qml_options=True`, 0 warnings), no `FileSelector`
- Layer 1: Statistical accuracy against analytical / Classic R `test-regression-linmod.R` / REML / `scipy` MLE targets
- Layer 2: Granular `@jasp.step(cache="auto")` warm-cache hit assertions via `LocalDiskCas`
- Layer 3: D11 `_end` token safety, non-alphabetical factor levels, QML `{types, value}` envelopes, all plot modes & edge cases
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from scipy import optimize, special, stats

import jasp
from jasp.cache import LocalDiskCas
from jasp.testing import (
    assert_no_leaked_tokens,
    assert_valid_document,
    assert_valid_module,
    make_encoded_dataset,
    run as jasp_run,
)

from jasp_visual_modeling import (
    MODULE,
    FlexplotOptions,
    GlinmodOptions,
    LinmodOptions,
    MixedmodOptions,
    run_flexplot,
    run_glinmod,
    run_linmod,
    run_mixedmod,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _walk_nodes(nodes: list[Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for n in nodes:
        out[n.id] = n
        if getattr(n, "type", None) == "section":
            out.update(_walk_nodes(n.children))
    return out


def _find_node(doc: jasp.ResultDocument, node_id: str) -> Any:
    mapping = _walk_nodes(doc.nodes)
    assert node_id in mapping, f"Node '{node_id}' not found in {sorted(mapping.keys())}"
    return mapping[node_id]


def _has_node(doc: jasp.ResultDocument, node_id: str) -> bool:
    return node_id in _walk_nodes(doc.nodes)


def _table_rows(doc: jasp.ResultDocument, node_id: str) -> list[dict[str, Any]]:
    tbl = _find_node(doc, node_id)
    cols = [c.key for c in tbl.columns]
    rows: list[dict[str, Any]] = []
    for r in (tbl.rows or []):
        if isinstance(r, dict):
            rows.append(r)
        else:
            rows.append(dict(zip(cols, r)))
    return rows


def _make_ds(tmp_path: Path, df: pl.DataFrame, name: str = "data", levels: dict[str, list[str]] | None = None) -> jasp.Dataset:
    if levels:
        exprs = [pl.col(col).cast(pl.Enum(lvls)) for col, lvls in levels.items() if col in df.columns]
        if exprs:
            df = df.with_columns(exprs)
    return jasp.Dataset.from_polars(df, tmp_path / f"{name}.arrow", dataset_id=name)


def _rich_df(seed: int = 42, n: int = 90) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    group = np.array(["High", "Medium", "Low"])[np.arange(n) % 3]
    cond = np.array(["Treat", "Control"])[(np.arange(n) // 3) % 2]
    x1 = rng.normal(10.0, 3.0, size=n)
    x2 = rng.uniform(0.0, 10.0, size=n)
    x3 = rng.normal(0.0, 1.0, size=n)
    x4 = rng.normal(5.0, 2.0, size=n)
    g_eff = np.where(group == "High", 4.0, np.where(group == "Medium", 1.5, -2.0))
    c_eff = np.where(cond == "Treat", 2.0, 0.0)
    y = 5.0 + 1.8 * x1 + g_eff + c_eff + 0.5 * x2 + rng.normal(0.0, 1.2, size=n)
    y_cat = np.where(y > np.median(y), "Above", "Below")
    return pl.DataFrame(
        {"y": y, "x1": x1, "x2": x2, "x3": x3, "x4": x4, "group": group, "cond": cond, "y_cat": y_cat}
    )


def _assert_clean_doc(res: Any) -> jasp.ResultDocument:
    assert_valid_document(res.document)
    assert_no_leaked_tokens(res.document, check_ids=True)
    return res.document


# ---------------------------------------------------------------------------
# Layer 0: Module contract & QML checks
# ---------------------------------------------------------------------------


def test_layer0_module_contract_and_qml() -> None:
    warns = assert_valid_module(MODULE, check_qml_options=True)
    assert warns == [], f"Unexpected QML warnings: {warns}"
    assert set(MODULE.analyses.keys()) == {"flexplot", "linmod", "mixedmod", "glinmod"}

    qml_dir = Path(MODULE.ui_dir) / "qml"
    for qml_file in qml_dir.rglob("*.qml"):
        txt = qml_file.read_text(encoding="utf-8")
        assert "FileSelector" not in txt, f"Forbidden FileSelector in {qml_file}"
        assert "../../../" not in txt, f"Forbidden cross-module relative import in {qml_file}"
    # Verify Classic glinmod.qml varlist typo was fixed to vars
    glin_txt = (qml_dir / "glinmod.qml").read_text(encoding="utf-8")
    assert "varlist.count" not in glin_txt
    assert "vars.count" in glin_txt


# ---------------------------------------------------------------------------
# Layer 1A: Flexplot — all plot combinations & palettes
# ---------------------------------------------------------------------------


def test_flexplot_univariate_and_empty(tmp_path: Path) -> None:
    ds = _make_ds(tmp_path, _rich_df(), levels={"group": ["High", "Medium", "Low"], "y_cat": ["Above", "Below"]})

    # Empty assignment -> info callout
    r_empty = jasp_run(run_flexplot, ds, FlexplotOptions())
    doc_empty = _assert_clean_doc(r_empty)
    assert _has_node(doc_empty, "flexplot_empty")

    # Numeric DV histogram
    r_num = jasp_run(run_flexplot, ds, FlexplotOptions(dependent="y"))
    doc_num = _assert_clean_doc(r_num)
    assert _has_node(doc_num, "flexplot_main")

    # Categorical DV bar chart
    r_cat = jasp_run(run_flexplot, ds, FlexplotOptions(dependent="y_cat"))
    doc_cat = _assert_clean_doc(r_cat)
    assert _has_node(doc_cat, "flexplot_main")

    # Paneled univariate numeric & categorical
    r_pnum = jasp_run(run_flexplot, ds, FlexplotOptions(dependent="y", paneledVars=["group", "cond"]))
    _assert_clean_doc(r_pnum)
    r_pcat = jasp_run(run_flexplot, ds, FlexplotOptions(dependent="y_cat", paneledVars=["group"]))
    _assert_clean_doc(r_pcat)


@pytest.mark.parametrize("fit_type", ["Loess", "Regression", "Quadratic", "Cubic", "None"])
def test_flexplot_scatter_fit_types(tmp_path: Path, fit_type: str) -> None:
    ds = _make_ds(tmp_path, _rich_df(), levels={"group": ["High", "Medium", "Low"]})
    r = jasp_run(
        run_flexplot,
        ds,
        FlexplotOptions(
            dependent="y",
            variables=["x1", "group"],
            paneledVars=["cond"],
            type=fit_type,
            confidence=True,
            ghost=True,
            palette="Nature",
            nameX="Predictor X1",
            nameY="Outcome Y",
            nameLegend="Group",
            nameCols="Condition",
        ),
    )
    doc = _assert_clean_doc(r)
    assert _has_node(doc, "flexplot_main")


@pytest.mark.parametrize("intervals", ["Quartiles", "Standard errors", "Standard deviations"])
def test_flexplot_categorical_x_and_association(tmp_path: Path, intervals: str) -> None:
    ds = _make_ds(
        tmp_path,
        _rich_df(),
        levels={"group": ["High", "Medium", "Low"], "cond": ["Treat", "Control"], "y_cat": ["Above", "Below"]},
    )
    # Beeswarm with color + 2 panels + ghost lines + grayscale
    r_bee = jasp_run(
        run_flexplot,
        ds,
        FlexplotOptions(
            dependent="y",
            variables=["group", "cond"],
            paneledVars=["x2", "x3"],
            intervals=intervals,
            bw=True,
            ghost=True,
            alpha=0.5,
            jitx=0.2,
            jity=0.05,
        ),
    )
    _assert_clean_doc(r_bee)

    # Unpaneled categorical X (tests jasp_select interactive layer)
    r_bee_single = jasp_run(run_flexplot, ds, FlexplotOptions(dependent="y", variables=["group"], intervals=intervals))
    _assert_clean_doc(r_bee_single)

    # Categorical DV association plot (both numeric and categorical X)
    r_assoc1 = jasp_run(run_flexplot, ds, FlexplotOptions(dependent="y_cat", variables=["group"], paneledVars=["cond"]))
    _assert_clean_doc(r_assoc1)
    r_assoc2 = jasp_run(run_flexplot, ds, FlexplotOptions(dependent="y_cat", variables=["x1"]))
    _assert_clean_doc(r_assoc2)


# ---------------------------------------------------------------------------
# Layer 1B: Linear Modeling — Classic parity & analytical OLS targets
# ---------------------------------------------------------------------------


def test_linmod_classic_testthat_parity(tmp_path: Path) -> None:
    """Exact replica of Classic `tests/testthat/test-regression-linmod.R`."""
    x = np.arange(1, 33, dtype=np.float64)
    y = 2.0 + 3.0 * x + np.tile(np.array([1.0, -1.0, -1.0, 1.0]), 8)
    ds = _make_ds(tmp_path, pl.DataFrame({"x": x, "y": y}))
    opts = LinmodOptions(
        dependent="y",
        variables=["x"],
        interactions=[{"components": ["x"], "polynoms": False}],
        model=False,
        modinf=False,
        means=False,
        diff=False,
        sl=True,
    )
    doc = _assert_clean_doc(jasp_run(run_linmod, ds, opts))
    rows = _table_rows(doc, "linmod_table_slopes")
    assert math.isclose(rows[0]["val"], 2.0, abs_tol=1e-10)
    assert math.isclose(rows[1]["val"], 3.0, abs_tol=1e-10)


def test_linmod_ols_polynomial_interaction_emm_avp(tmp_path: Path) -> None:
    df = _rich_df(seed=7, n=120)
    ds = _make_ds(tmp_path, df, levels={"group": ["High", "Medium", "Low"], "cond": ["Treat", "Control"]})
    opts = LinmodOptions(
        dependent="y",
        variables=["x1", "group", "cond", "x2"],
        interactions=[
            {"components": ["x1"], "polynoms": True},
            {"components": ["group"], "polynoms": False},
            {"components": ["cond"], "polynoms": False},
            {"components": ["x2"], "polynoms": False},
            {"components": ["x1", "cond"], "polynoms": False},
        ],
        linetype="Quadratic",
        model=True,
        univariate=True,
        residuals=True,
        avp=True,
        modinf=True,
        means=True,
        diff=True,
        sl=True,
        ci=True,
        pval=True,
    )
    doc = _assert_clean_doc(jasp_run(run_linmod, ds, opts))

    # Cross-check OLS coefficients directly against numpy lstsq
    y = df["y"].to_numpy()
    x1 = df["x1"].to_numpy()
    x2 = df["x2"].to_numpy()
    g_med = (df["group"] == "Medium").cast(pl.Float64).to_numpy()
    g_low = (df["group"] == "Low").cast(pl.Float64).to_numpy()
    c_ctrl = (df["cond"] == "Control").cast(pl.Float64).to_numpy()
    X = np.column_stack([np.ones(len(y)), x1, x1**2, g_med, g_low, c_ctrl, x2, x1 * c_ctrl])
    beta_ref, *_ = np.linalg.lstsq(X, y, rcond=None)
    rss_ref = float(np.sum((y - X @ beta_ref) ** 2))
    tss_ref = float(np.sum((y - np.mean(y)) ** 2))
    r2_ref = 1.0 - rss_ref / tss_ref

    sl_rows = _table_rows(doc, "linmod_table_slopes")
    est = [r["val"] for r in sl_rows]
    np.testing.assert_allclose(est, beta_ref, rtol=1e-6, atol=1e-6)

    mod_rows = _table_rows(doc, "linmod_table_model")
    assert math.isclose(mod_rows[0]["r2"], r2_ref, rel_tol=1e-8)

    # Check factor-level order preserved (High, Medium, Low — NOT alphabetical!)
    means_rows = _table_rows(doc, "linmod_table_means")
    grp_means = [r["level"] for r in means_rows if r["var"] == "group"]
    assert grp_means == ["High", "Medium", "Low"]

    # Check all tables and plots emitted
    for nid in [
        "linmod_table_terms",
        "linmod_table_diff",
        "linmod_model_plot",
        "linmod_univariate_plot",
        "linmod_diagnostics_plot",
        "linmod_avp_plot",
    ]:
        assert _has_node(doc, nid)


def test_linmod_categorical_avp_and_edge_cases(tmp_path: Path) -> None:
    df = _rich_df(seed=11, n=60).with_columns(
        (pl.col("x1") * 2.0 + 1.0).alias("x1_dup")
    )
    ds = _make_ds(tmp_path, df, levels={"group": ["High", "Medium", "Low"]})

    # Singular design (x1_dup = 2*x1 + 1) -> aliasing footnote, no crash
    r_sing = jasp_run(run_linmod, ds, LinmodOptions(dependent="y", variables=["x1", "x1_dup", "group"], avp=True, pval=True))
    doc_sing = _assert_clean_doc(r_sing)
    sl_tbl = _find_node(doc_sing, "linmod_table_slopes")
    assert any("aliased" in fn.text.lower() for fn in (sl_tbl.footnotes or []))
    assert _has_node(doc_sing, "linmod_avp_plot")

    # Empty dependent -> info callout
    doc_empty = _assert_clean_doc(jasp_run(run_linmod, ds, LinmodOptions()))
    assert _has_node(doc_empty, "linmod_empty")

    # 5 predictors -> model plot still works cleanly
    r_5 = jasp_run(run_linmod, ds, LinmodOptions(dependent="y", variables=["x1", "x2", "x3", "x4", "group"], model=True))
    _assert_clean_doc(r_5)


# ---------------------------------------------------------------------------
# Layer 1C: Mixed Modeling — exact balanced REML & random slopes
# ---------------------------------------------------------------------------


def test_mixedmod_balanced_reml_exact_anova(tmp_path: Path) -> None:
    """Balanced one-way random-intercept LMM matches exact closed-form REML ANOVA equations."""
    rng = np.random.default_rng(123)
    n_groups, m = 12, 8
    group_effects = rng.normal(0.0, 2.5, size=n_groups)
    # Center to keep exact identifiable sample stats
    ids = np.repeat([f"S{i:02d}" for i in range(n_groups)], m)
    y = 10.0 + np.repeat(group_effects, m) + rng.normal(0.0, 1.0, size=n_groups * m)
    df = pl.DataFrame({"y": y, "subject": ids})
    ds = _make_ds(tmp_path, df)

    # Closed-form balanced REML formulas:
    mat = y.reshape(n_groups, m)
    g_means = mat.mean(axis=1)
    grand = y.mean()
    ms_between = m * float(np.sum((g_means - grand) ** 2)) / (n_groups - 1)
    ms_within = float(np.sum((mat - g_means[:, None]) ** 2)) / (n_groups * (m - 1))
    tau2_ref = max(0.0, (ms_between - ms_within) / m)
    sigma2_ref = ms_within
    icc_ref = tau2_ref / (tau2_ref + sigma2_ref)
    se_mu_ref = math.sqrt(ms_between / (n_groups * m))

    opts = MixedmodOptions(dependent="y", rvariables="subject", fixeff=True, randeff=True, model=True, univariates=True, residuals=True, nsamp=4)
    doc = _assert_clean_doc(jasp_run(run_mixedmod, ds, opts))

    icc_row = _table_rows(doc, "mixedmod_icc")[0]
    fe_row = _table_rows(doc, "mixedmod_table_fixeff")[0]
    re_rows = _table_rows(doc, "mixedmod_table_randeff")

    assert math.isclose(fe_row["estimate"], grand, rel_tol=1e-5, abs_tol=1e-5)
    assert math.isclose(fe_row["se"], se_mu_ref, rel_tol=1e-4, abs_tol=1e-4)
    assert math.isclose(re_rows[0]["variance"], tau2_ref, rel_tol=1e-4, abs_tol=1e-4)
    assert math.isclose(re_rows[1]["variance"], sigma2_ref, rel_tol=1e-4, abs_tol=1e-4)
    assert math.isclose(icc_row["icc"], icc_ref, rel_tol=1e-4, abs_tol=1e-4)
    assert _has_node(doc, "mixedmod_model_plot")
    assert _has_node(doc, "mixedmod_diagnostics_plot")


def test_mixedmod_random_slope_and_categorical_x(tmp_path: Path) -> None:
    rng = np.random.default_rng(77)
    n_groups, m = 20, 10
    b0 = rng.normal(0.0, 2.0, size=n_groups)
    b1 = rng.normal(0.0, 0.8, size=n_groups)
    time = np.tile(np.linspace(-2.0, 2.0, m), n_groups)
    grp = np.repeat([f"C{i:02d}" for i in range(n_groups)], m)
    arm = np.tile(["B_arm", "A_arm"], n_groups * m // 2)
    y = 4.0 + 1.5 * time + np.repeat(b0, m) + np.repeat(b1, m) * time + rng.normal(0.0, 0.6, size=n_groups * m)
    df = pl.DataFrame({"y": y, "time": time, "arm": arm, "cluster": grp})
    ds = _make_ds(tmp_path, df, levels={"arm": ["B_arm", "A_arm"]})

    opts = MixedmodOptions(
        dependent="y",
        variables=["time", "arm"],
        rvariables="cluster",
        interactions=[
            {"components": ["time"], "randeff2": True},
            {"components": ["arm"], "randeff2": False},
        ],
        fixeff=True,
        randeff=True,
        model=True,
        univariates=False,
        residuals=False,
        nsamp=5,
    )
    doc = _assert_clean_doc(jasp_run(run_mixedmod, ds, opts))
    fe = {r["term"]: r for r in _table_rows(doc, "mixedmod_table_fixeff")}
    assert abs(fe["Intercept"]["estimate"] - 4.0) < 1.5
    assert abs(fe["time"]["estimate"] - 1.5) < 0.7
    assert 1.0 <= fe["time"]["df"] <= n_groups * m - 1
    re_rows = _table_rows(doc, "mixedmod_table_randeff")
    assert len(re_rows) == 3  # Intercept, time, Residual
    assert re_rows[1]["variance"] > 0.1  # Recovers random slope variance

    # Also test categorical primary predictor plot
    opts_cat = MixedmodOptions(dependent="y", variables=["arm"], rvariables="cluster", model=True, univariates=False)
    doc_cat = _assert_clean_doc(jasp_run(run_mixedmod, ds, opts_cat))
    assert _has_node(doc_cat, "mixedmod_model_plot")

    # Edge case: single cluster -> warning callout
    ds_one = _make_ds(tmp_path, df.filter(pl.col("cluster") == "C00"), name="one")
    doc_one = _assert_clean_doc(jasp_run(run_mixedmod, ds_one, MixedmodOptions(dependent="y", variables=["time"], rvariables="cluster")))
    assert _has_node(doc_one, "mixedmod_err")


# ---------------------------------------------------------------------------
# Layer 1D: Generalized Linear Modeling — all 5 families vs scipy MLE
# ---------------------------------------------------------------------------


def test_glinmod_normal_logistic_poisson_nb_gamma(tmp_path: Path) -> None:
    rng = np.random.default_rng(2025)
    n = 120
    x = rng.normal(0.0, 1.0, size=n)
    g = np.array(["First", "Second"])[np.arange(n) % 2]
    X = np.column_stack([np.ones(n), x])

    # 1. Normal (identity) -> exact OLS
    y_norm = 3.0 + 2.0 * x + rng.normal(0.0, 0.8, size=n)
    b_ols, *_ = np.linalg.lstsq(X, y_norm, rcond=None)

    # 2. Logistic (logit) -> numeric 0/1 & factor with non-alphabetical levels ["No", "Yes"]
    eta_log = -0.3 + 1.6 * x
    p_log = special.expit(eta_log)
    y_bin = rng.binomial(1, p_log).astype(np.float64)
    y_fac = ["Yes" if v == 1.0 else "No" for v in y_bin]
    res_log = optimize.minimize(
        lambda b: -float(np.sum(y_bin * np.log(np.clip(special.expit(X @ b), 1e-15, 1 - 1e-15)) + (1 - y_bin) * np.log(np.clip(1 - special.expit(X @ b), 1e-15, 1 - 1e-15)))),
        np.zeros(2),
        method="BFGS",
    )

    # 3. Poisson (log)
    eta_pois = 0.8 + 0.5 * x
    y_pois = rng.poisson(np.exp(eta_pois)).astype(np.float64)
    res_pois = optimize.minimize(
        lambda b: -float(np.sum(y_pois * (X @ b) - np.exp(X @ b) - special.gammaln(y_pois + 1.0))),
        np.zeros(2),
        method="BFGS",
    )

    # 4. Negative Binomial (log) with strong overdispersion (theta = 2.0)
    mu_nb = np.exp(1.2 + 0.4 * x)
    th_true = 2.0
    y_nb = rng.negative_binomial(n=th_true, p=th_true / (th_true + mu_nb)).astype(np.float64)

    def _nb_nll(params: np.ndarray) -> float:
        b = params[:2]
        th = math.exp(float(params[2]))
        mu = np.exp(X @ b)
        return -float(
            np.sum(
                special.gammaln(y_nb + th)
                - special.gammaln(th)
                - special.gammaln(y_nb + 1.0)
                + th * math.log(th)
                + y_nb * np.log(mu)
                - (y_nb + th) * np.log(mu + th)
            )
        )

    res_nb = optimize.minimize(_nb_nll, np.array([1.0, 0.0, math.log(2.0)]), method="BFGS")

    # 5. Gamma (inverse link)
    eta_gam = 0.5 + 0.1 * np.clip(x, -2.0, 2.0)
    mu_gam = 1.0 / eta_gam
    y_gam = rng.gamma(shape=8.0, scale=mu_gam / 8.0)
    res_gam = optimize.minimize(
        lambda b: float(np.sum(np.log(1.0 / np.maximum(X @ b, 1e-6)) + y_gam * np.maximum(X @ b, 1e-6))),
        np.array([0.5, 0.0]),
        method="Nelder-Mead",
    )

    df = pl.DataFrame({"x": x, "g": g, "y_norm": y_norm, "y_bin": y_bin, "y_fac": y_fac, "y_pois": y_pois, "y_nb": y_nb, "y_gam": y_gam})
    ds = _make_ds(tmp_path, df, levels={"g": ["First", "Second"], "y_fac": ["No", "Yes"]})

    # Normal
    doc_n = _assert_clean_doc(jasp_run(run_glinmod, ds, GlinmodOptions(dependent="y_norm", variables=["x"], family="Normal", univariates=True)))
    est_n = [r["estimate"] for r in _table_rows(doc_n, "glinmod_table_ests")]
    np.testing.assert_allclose(est_n, b_ols, rtol=1e-6, atol=1e-6)
    assert _has_node(doc_n, "glinmod_univariate_plot")

    # Logistic (numeric & factor)
    doc_l = _assert_clean_doc(jasp_run(run_glinmod, ds, GlinmodOptions(dependent="y_bin", variables=["x"], family="Logistic")))
    est_l = [r["estimate"] for r in _table_rows(doc_l, "glinmod_table_ests")]
    np.testing.assert_allclose(est_l, res_log.x, rtol=1e-4, atol=1e-4)

    doc_lf = _assert_clean_doc(jasp_run(run_glinmod, ds, GlinmodOptions(dependent="y_fac", variables=["x"], family="Logistic")))
    est_lf = [r["estimate"] for r in _table_rows(doc_lf, "glinmod_table_ests")]
    np.testing.assert_allclose(est_lf, res_log.x, rtol=1e-4, atol=1e-4)
    assert math.isclose(_table_rows(doc_lf, "glinmod_table_ests")[1]["exp_est"], math.exp(res_log.x[1]), rel_tol=1e-4)

    # Poisson
    doc_p = _assert_clean_doc(jasp_run(run_glinmod, ds, GlinmodOptions(dependent="y_pois", variables=["x"], family="Poisson")))
    est_p = [r["estimate"] for r in _table_rows(doc_p, "glinmod_table_ests")]
    np.testing.assert_allclose(est_p, res_pois.x, rtol=1e-4, atol=1e-4)

    # Negative Binomial
    doc_nb = _assert_clean_doc(jasp_run(run_glinmod, ds, GlinmodOptions(dependent="y_nb", variables=["x"], family="negativebinomial")))
    est_nb = [r["estimate"] for r in _table_rows(doc_nb, "glinmod_table_ests")]
    np.testing.assert_allclose(est_nb, res_nb.x[:2], rtol=1e-3, atol=1e-3)
    sum_nb = _table_rows(doc_nb, "glinmod_table_summary")[0]
    assert math.isclose(sum_nb["theta"], math.exp(res_nb.x[2]), rel_tol=1e-2)

    # Gamma (inverse link)
    doc_g = _assert_clean_doc(jasp_run(run_glinmod, ds, GlinmodOptions(dependent="y_gam", variables=["x"], family="Gamma")))
    sum_g = _table_rows(doc_g, "glinmod_table_summary")[0]
    if sum_g["link"] == "inverse":
        est_g = [r["estimate"] for r in _table_rows(doc_g, "glinmod_table_ests")]
        np.testing.assert_allclose(est_g, res_gam.x, rtol=1e-2, atol=1e-2)

    # Multi-predictor GLM with color + panel + ghost lines
    doc_mp = _assert_clean_doc(
        jasp_run(
            run_glinmod,
            ds,
            GlinmodOptions(
                dependent="y_pois",
                variables=["x", "g", "y_norm"],
                family="Poisson",
                interactions=[{"components": ["x"]}, {"components": ["g"]}, {"components": ["x", "g"]}],
                ghost=True,
            ),
        )
    )
    assert _has_node(doc_mp, "glinmod_model_plot")

    # Validation edge case: negative values in Gamma / Poisson
    doc_bad_p = _assert_clean_doc(jasp_run(run_glinmod, ds, GlinmodOptions(dependent="x", variables=["y_norm"], family="Poisson")))
    assert _has_node(doc_bad_p, "glinmod_err")
    doc_bad_g = _assert_clean_doc(jasp_run(run_glinmod, ds, GlinmodOptions(dependent="x", variables=["y_norm"], family="Gamma")))
    assert _has_node(doc_bad_g, "glinmod_err")


def test_glinmod_negbin_mcfadden_r2_refits_null_theta(tmp_path: Path) -> None:
    """Negative Binomial McFadden R^2 must refit theta_null on `y ~ 1` (`MASS::glm.nb(y ~ 1)`)
    while preserving R `MASS::glm.nb`'s `null.deviance` convention (evaluated at full-model `theta`).
    """
    from jasp_visual_modeling._glm_engine import _nb_dev_resids, _nb_loglik, fit_glm

    rng = np.random.default_rng(403)
    n = 120
    x = rng.normal(0.0, 1.5, size=n)
    arm = np.array(["Arm β", "Arm α"])[np.arange(n) % 2]
    eta = 1.6 + 0.55 * x + np.where(arm == "Arm α", 0.7, 0.0)
    mu_true = np.exp(eta)
    th_true = 2.5
    y = rng.negative_binomial(n=th_true, p=th_true / (th_true + mu_true)).astype(np.float64)

    df = pl.DataFrame({"y": y, "x": x, "arm": arm})
    ds = _make_ds(tmp_path, df, levels={"arm": ["Arm β", "Arm α"]})

    doc = _assert_clean_doc(
        jasp_run(
            run_glinmod,
            ds,
            GlinmodOptions(dependent="y", variables=["x", "arm"], family="negativebinomial", model=False),
        )
    )
    row = _table_rows(doc, "glinmod_table_summary")[0]
    th_full = float(row["theta"])
    ll_full = -(float(row["aic"]) - 2.0 * 4.0) / 2.0  # rank=3 (Intercept, x, arm) + 1 theta param

    # Independent scipy MLE of intercept-only NB null model (`MASS::glm.nb(y ~ 1)`)
    mu_null = np.full(n, float(np.mean(y)), dtype=np.float64)
    opt_null = optimize.minimize_scalar(
        lambda log_th: -_nb_loglik(y, mu_null, math.exp(float(log_th))),
        bounds=(math.log(1e-3), math.log(1e5)),
        method="bounded",
    )
    th_null_ref = math.exp(float(opt_null.x))
    ll_null_ref = _nb_loglik(y, mu_null, th_null_ref)
    ll_null_fixed_full_th = _nb_loglik(y, mu_null, th_full)

    r2_expected = 1.0 - ll_full / ll_null_ref
    r2_inflated = 1.0 - ll_full / ll_null_fixed_full_th

    assert th_null_ref < th_full * 0.8, "Expected strong predictors to yield smaller null theta than full theta"
    assert r2_expected < r2_inflated - 0.01
    assert math.isclose(float(row["r2_like"]), r2_expected, rel_tol=1e-6, abs_tol=1e-8)

    # `null_deviance` must match R `MASS::glm.nb`'s `fit$null.deviance` (evaluated at full-model theta)
    null_dev_expected = float(np.sum(_nb_dev_resids(y, mu_null, th_full)))
    assert math.isclose(float(row["null_deviance"]), null_dev_expected, rel_tol=1e-6, abs_tol=1e-6)

    # Intercept-only NB model: McFadden R^2 == 0 and deviance == null_deviance
    res_null_only = fit_glm(np.ones((n, 1), dtype=np.float64), y, "negativebinomial")
    assert math.isclose(res_null_only.r2_like, 0.0, abs_tol=1e-9)
    assert math.isclose(res_null_only.deviance, res_null_only.null_deviance, rel_tol=1e-9)
    assert math.isclose(float(res_null_only.theta), th_null_ref, rel_tol=1e-5)


# ---------------------------------------------------------------------------
# Layer 2: CAS step caching warm hits
# ---------------------------------------------------------------------------


def test_layer2_cas_warm_hits_on_display_toggles(tmp_path: Path) -> None:
    ds = _make_ds(tmp_path, _rich_df(seed=5, n=60), levels={"group": ["High", "Medium", "Low"], "cond": ["Treat", "Control"]})
    cas = LocalDiskCas(tmp_path / "cas")

    # Linear modeling: toggling ci/pval/means/diff should reuse fit_linmod_step
    r1 = jasp_run(
        run_linmod,
        ds,
        LinmodOptions(dependent="y", variables=["x1", "group"], ci=False, pval=False, model=False),
        cache=cas,
        cas_threshold_ms=0.0,
    )
    r2 = jasp_run(
        run_linmod,
        ds,
        LinmodOptions(dependent="y", variables=["x1", "group"], ci=True, pval=True, model=False),
        cache=cas,
        cas_threshold_ms=0.0,
    )
    assert r1.stats.hits == 0
    assert r2.stats.hits >= 1
    _assert_clean_doc(r1)
    _assert_clean_doc(r2)

    # Mixed modeling: toggling randeff should hit cached fit_mixedmod_step
    m1 = jasp_run(
        run_mixedmod,
        ds,
        MixedmodOptions(dependent="y", variables=["x1"], rvariables="group", randeff=False, model=False, univariates=False),
        cache=cas,
        cas_threshold_ms=0.0,
    )
    m2 = jasp_run(
        run_mixedmod,
        ds,
        MixedmodOptions(dependent="y", variables=["x1"], rvariables="group", randeff=True, model=False, univariates=False),
        cache=cas,
        cas_threshold_ms=0.0,
    )
    assert m1.stats.hits == 0
    assert m2.stats.hits >= 1
    _assert_clean_doc(m1)
    _assert_clean_doc(m2)

    # Generalized linear modeling: toggling ests should hit cached fit_glinmod_step
    g1 = jasp_run(
        run_glinmod,
        ds,
        GlinmodOptions(dependent="y", variables=["x1", "group"], family="Normal", ests=False, model=False),
        cache=cas,
        cas_threshold_ms=0.0,
    )
    g2 = jasp_run(
        run_glinmod,
        ds,
        GlinmodOptions(dependent="y", variables=["x1", "group"], family="Normal", ests=True, model=False),
        cache=cas,
        cas_threshold_ms=0.0,
    )
    assert g1.stats.hits == 0
    assert g2.stats.hits >= 1
    _assert_clean_doc(g1)
    _assert_clean_doc(g2)

    # Flexplot: identical rerun should hit cached build_flexplot_step
    f_opts = FlexplotOptions(dependent="y", variables=["x1", "group"], type="Loess")
    f1 = jasp_run(run_flexplot, ds, f_opts, cache=cas, cas_threshold_ms=0.0)
    f2 = jasp_run(run_flexplot, ds, f_opts, cache=cas, cas_threshold_ms=0.0)
    assert f1.stats.hits == 0
    assert f2.stats.hits >= 1
    _assert_clean_doc(f1)
    _assert_clean_doc(f2)


# ---------------------------------------------------------------------------
# Layer 3: D11 `_end` token safety & QML wire envelopes across all 4 analyses
# ---------------------------------------------------------------------------


def test_layer3_d11_encoded_columns_and_qml_envelopes(tmp_path: Path) -> None:
    rng = np.random.default_rng(99)
    n = 60
    raw_df = pl.DataFrame(
        {
            "Score (A+B)": 5.0 + 1.5 * rng.normal(0.0, 1.0, size=n) + np.tile([0.0, 2.0, -1.0], n // 3),
            "국어 점수": rng.normal(70.0, 10.0, size=n),
            "Group Label": pl.Series(["High", "Medium", "Low"] * (n // 3)).cast(pl.Enum(["High", "Medium", "Low"])),
            "contBinom": pl.Series([0, 1] * (n // 2)).cast(pl.Int64),
        }
    )
    ds, col_map = make_encoded_dataset(raw_df, tmp_path / "d11")
    y_col = col_map["Score (A+B)"]
    x_col = col_map["국어 점수"]
    g_col = col_map["Group Label"]
    b_col = col_map["contBinom"]

    # QML {types, value} envelopes
    f_opts = FlexplotOptions.model_validate(
        {
            "dependent": {"types": ["scale"], "value": y_col},
            "variables": {"types": ["scale", "nominal"], "value": [x_col, g_col]},
            "paneledVars": {"types": [], "value": []},
            "type": "Loess",
            "confidence": True,
        }
    )
    _assert_clean_doc(jasp_run(run_flexplot, ds, f_opts))

    l_opts = LinmodOptions.model_validate(
        {
            "dependent": {"types": ["scale"], "value": y_col},
            "variables": {"types": ["scale", "nominal"], "value": [x_col, g_col]},
            "interactions": {"optionKey": "components", "types": ["scale", "nominal"], "value": [{"components": [x_col], "polynoms": False}, {"components": [g_col], "polynoms": False}]},
            "model": True,
            "univariate": True,
            "residuals": True,
            "avp": True,
            "pval": True,
        }
    )
    _assert_clean_doc(jasp_run(run_linmod, ds, l_opts))

    m_opts = MixedmodOptions.model_validate(
        {
            "dependent": {"types": ["scale"], "value": y_col},
            "variables": {"types": ["scale"], "value": [x_col]},
            "rvariables": {"types": ["nominal"], "value": g_col},
            "interactions": {"optionKey": "components", "types": ["scale"], "value": [{"components": [x_col], "randeff2": False}]},
            "fixeff": True,
            "randeff": True,
            "model": True,
            "univariates": True,
            "residuals": True,
        }
    )
    _assert_clean_doc(jasp_run(run_mixedmod, ds, m_opts))

    g_opts = GlinmodOptions.model_validate(
        {
            "dependent": {"types": ["nominal"], "value": b_col},
            "variables": {"types": ["scale", "nominal"], "value": [x_col, g_col]},
            "family": "Logistic",
            "model": True,
            "univariates": True,
            "ests": True,
        }
    )
    _assert_clean_doc(jasp_run(run_glinmod, ds, g_opts))


# ---------------------------------------------------------------------------
# Wave 1 Vision Audit P0 Regressions: Categorical AVP & Mixedmod Faceting
# ---------------------------------------------------------------------------


def test_linmod_categorical_avp_matches_classic_and_r_ng(tmp_path: Path) -> None:
    """Quadratic + interaction model categorical AVP must residualize on additive preceding
    main effects (`y ~ x1 + cond`), display all partial-residual scatter points with `jasp_select`,
    capped 95% t-CIs, and horizontal `labelExpr` x-axis ticks (matching Classic & R NG).
    """
    rng = np.random.default_rng(201)
    n = 84
    group = np.array(["High", "Medium", "Low"])[np.arange(n) % 3]
    cond = np.array(["Treatment", "Control"])[(np.arange(n) // 3) % 2]
    x1 = rng.normal(0.0, 2.0, size=n)
    g_eff = np.where(group == "High", 1.2, np.where(group == "Medium", 0.3, -0.8))
    c_eff = np.where(cond == "Treatment", 2.0, 0.0)
    # Strong quadratic curvature + interaction so additive vs full-other residualization differs sharply
    y_quad = 15.0 + 0.9 * x1 + 0.85 * (x1**2) + c_eff + 0.7 * x1 * (cond == "Control") + g_eff + rng.normal(0.0, 0.8, size=n)

    df = pl.DataFrame({"y_quad": y_quad, "x1": x1, "cond": cond, "group": group})
    ds = _make_ds(tmp_path, df, levels={"group": ["High", "Medium", "Low"], "cond": ["Treatment", "Control"]})

    opts = LinmodOptions(
        dependent="y_quad",
        variables=["x1", "cond", "group"],
        interactions=[
            {"components": ["x1"], "polynoms": True},
            {"components": ["cond"], "polynoms": False},
            {"components": ["group"], "polynoms": False},
            {"components": ["x1", "cond"], "polynoms": False},
        ],
        linetype="Quadratic",
        model=False,
        univariate=False,
        residuals=False,
        avp=True,
    )
    doc = _assert_clean_doc(jasp_run(run_linmod, ds, opts))
    avp_node = _find_node(doc, "linmod_avp_plot")
    spec = avp_node.spec

    # Independent reference: additive preceding predictors `y_quad ~ x1 + cond` + mean(y_quad)
    X_prev = np.column_stack([np.ones(n), x1, (cond == "Control").astype(np.float64)])
    beta_prev, *_ = np.linalg.lstsq(X_prev, y_quad, rcond=None)
    y_avp_ref = (y_quad - X_prev @ beta_prev) + float(np.mean(y_quad))

    # Full-other model (x1 + x1^2 + cond + x1:cond) would give very different spread & group means
    X_full_other = np.column_stack([np.ones(n), x1, x1**2, (cond == "Control").astype(np.float64), x1 * (cond == "Control")])
    beta_fo, *_ = np.linalg.lstsq(X_full_other, y_quad, rcond=None)
    y_avp_wrong = (y_quad - X_full_other @ beta_fo) + float(np.mean(y_quad))
    assert float(np.ptp(y_avp_ref)) > float(np.ptp(y_avp_wrong)) + 3.0

    # Verify layers: circle scatter + line + rule + point + 2 horizontal tick cap layers
    layers = spec.get("layer", [])
    mark_types = [ly.get("mark", {}).get("type") if isinstance(ly.get("mark"), dict) else ly.get("mark") for ly in layers]
    assert "circle" in mark_types, f"Missing partial-residual scatter circle layer: {mark_types}"
    assert "rule" in mark_types and "point" in mark_types
    horiz_ticks = [
        ly for ly in layers
        if isinstance(ly.get("mark"), dict) and ly["mark"].get("type") == "tick" and ly["mark"].get("orient") == "horizontal"
    ]
    assert len(horiz_ticks) == 2, f"Expected 2 horizontal error-bar cap layers, got {len(horiz_ticks)}"

    # Verify `jasp_select` param is preserved on the composite LayerChart
    params = spec.get("params", [])
    assert any(p.get("name") == "jasp_select" for p in params), f"Missing jasp_select param: {params}"

    # Verify horizontal x-axis (`x_pos:Q` with `labelExpr`, NOT vertical nominal `x:N`)
    circle_ly = next(ly for ly in layers if isinstance(ly.get("mark"), dict) and ly["mark"].get("type") == "circle")
    x_enc = circle_ly["encoding"]["x"]
    assert x_enc["type"] == "quantitative"
    assert "labelExpr" in x_enc.get("axis", {})
    assert circle_ly["encoding"]["y"]["title"] == "y_quad | x1, cond"

    # Verify scatter points cover full additive-residual range and group means match `y_avp_ref`
    datasets = spec.get("datasets", {})
    pts_ds = next(v for v in datasets.values() if len(v) == n)
    pt_ys = [r["raw_y"] for r in pts_ds]
    assert math.isclose(min(pt_ys), float(np.min(y_avp_ref)), abs_tol=1e-6)
    assert math.isclose(max(pt_ys), float(np.max(y_avp_ref)), abs_tol=1e-6)

    sum_ds = next(v for v in datasets.values() if len(v) == 3 and "center" in v[0])
    assert [r["x_lbl"] for r in sum_ds] == ["High", "Medium", "Low"]
    for row in sum_ds:
        lv = row["x_lbl"]
        exp_mean = float(np.mean(y_avp_ref[group == lv]))
        assert math.isclose(row["center"], exp_mean, rel_tol=1e-6, abs_tol=1e-6)


def test_mixedmod_faceting_and_stratified_cluster_sampling(tmp_path: Path) -> None:
    """Mixed model plot must facet 2nd predictor into column panels (3 quantile bins if continuous,
    factor levels if categorical) and 3rd predictor into row panels, with panel-specific predictions
    and stratified cluster sampling covering nested designs.
    """
    from jasp_visual_modeling.mixedmod import _select_stratified_clusters

    rng = np.random.default_rng(302)
    sites = [f"Site_{c}" for c in ["I", "H", "G", "F", "E", "D", "C", "B", "A"]]
    arms = ["Placebo", "Standard", "Active"]
    rows = []
    site_re = {s: float(rng.normal(0.0, 2.5)) for s in sites}
    for s in sites:
        for _ in range(8):
            arm = str(rng.choice(arms))
            dose = float(rng.uniform(-3.0, 3.0))
            a_eff = {"Placebo": 0.0, "Standard": 2.0, "Active": 4.2}[arm]
            y = 20.0 + a_eff + 2.2 * dose + site_re[s] + float(rng.normal(0.0, 1.0))
            rows.append({"y_score": y, "arm": arm, "dose": dose, "site": s})
    df = pl.DataFrame(rows)
    ds = _make_ds(tmp_path, df, levels={"site": sites, "arm": arms})

    # 1. Categorical X (`arm`) + continuous 2nd predictor (`dose`) -> 3 `hconcat` column panels
    doc_cat_dose = _assert_clean_doc(
        jasp_run(
            run_mixedmod,
            ds,
            MixedmodOptions(
                dependent="y_score",
                variables=["arm", "dose"],
                rvariables="site",
                interactions=[{"components": ["arm"], "randeff2": False}, {"components": ["dose"], "randeff2": False}],
                model=True,
                univariates=False,
                residuals=False,
                nsamp=5,
            ),
        )
    )
    spec_cd = _find_node(doc_cat_dose, "mixedmod_model_plot").spec
    assert "hconcat" in spec_cd, f"Expected faceted hconcat plot, got keys: {list(spec_cd.keys())}"
    assert len(spec_cd["hconcat"]) == 3
    titles = [p.get("title", "") for p in spec_cd["hconcat"]]
    assert all(t.startswith("dose: ") for t in titles), f"Unexpected panel titles: {titles}"
    assert spec_cd.get("resolve", {}).get("scale", {}).get("color") == "shared"
    assert spec_cd.get("resolve", {}).get("legend", {}).get("color") == "shared"

    # Population fixed-effect predictions must increase strictly across the 3 dose panels!
    pop_means_per_panel = []
    ds_map = spec_cd.get("datasets", {})
    for panel in spec_cd["hconcat"]:
        pop_ly = [ly for ly in panel["layer"] if isinstance(ly.get("mark"), dict) and ly["mark"].get("type") == "point"]
        assert len(pop_ly) == 1
        dname = pop_ly[0]["data"]["name"]
        pop_means_per_panel.append(float(np.mean([r["y"] for r in ds_map[dname]])))
    assert pop_means_per_panel[0] < pop_means_per_panel[1] < pop_means_per_panel[2], (
        f"Expected population predictions to increase across dose bins: {pop_means_per_panel}"
    )

    # 2. Continuous X (`dose`) + categorical 2nd predictor (`arm`) -> 3 `hconcat` panels by `arm`
    doc_num_arm = _assert_clean_doc(
        jasp_run(
            run_mixedmod,
            ds,
            MixedmodOptions(
                dependent="y_score",
                variables=["dose", "arm"],
                rvariables="site",
                interactions=[{"components": ["dose"], "randeff2": False}, {"components": ["arm"], "randeff2": False}],
                model=True,
                univariates=False,
                nsamp=4,
            ),
        )
    )
    spec_na = _find_node(doc_num_arm, "mixedmod_model_plot").spec
    assert "hconcat" in spec_na and len(spec_na["hconcat"]) == 3
    assert [p.get("title") for p in spec_na["hconcat"]] == ["arm: Placebo", "arm: Standard", "arm: Active"]

    # 3. Stratified cluster selection covers nested designs where clusters exist only in one panel
    all_lvls = ["C1", "C2", "C3", "C4", "C5", "C6"]
    clusters_nested = ["C1", "C2", "C3", "C4", "C5", "C6"]
    pkeys_nested = [("__all__", "P1"), ("__all__", "P1"), ("__all__", "P1"), ("__all__", "P2"), ("__all__", "P2"), ("__all__", "P2")]
    sel_nested = _select_stratified_clusters(all_lvls, clusters_nested, pkeys_nested, [("__all__", "P1"), ("__all__", "P2")], nsamp=2)
    assert any(c in {"C1", "C2", "C3"} for c in sel_nested)
    assert any(c in {"C4", "C5", "C6"} for c in sel_nested)
