# Methods Card: Visual Modeling (`flexplot`, `linmod`, `glinmod`, `mixedmod`)

> **Tier 2 Analysis Specification** — Maps JASP UI options, design-matrix construction, estimation kernels, plots, and footnotes in `jasp-visual-modeling` onto `jasp-stats` ([Chapter 1: Foundations, Moments, Quantiles & Normality](../../../../packages/jasp-stats/docs/methods/01-foundations-moments-quantiles-normality.md), [Chapter 3: Linear Models, GLMs, LMMs & Time Series](../../../../packages/jasp-stats/docs/methods/03-linear-glm-lmm-timeseries.md)) and `jasp-graphs`.

- **Analysis ID(s):** `flexplot`, `linmod`, `glinmod`, `mixedmod`
- **Source:** `python/modules/jasp-visual-modeling/src/jasp_visual_modeling/flexplot.py`, `linmod.py`, `glinmod.py`, `_glm_engine.py`, `mixedmod.py`, `_lmm_engine.py`, `_common.py`
- **Core Engines:** `jasp_stats` (`design.qr_independent_cols`, `glm.fit_glm_irls`, `lmm.fit_lmm`, `timeseries.fit_smoother_1d`, `timeseries.loess_1d`), `jasp_graphs` (`flexplot.render_flexplot`, `flexplot.bin_continuous`, `flexplot.beeswarm_offsets`, `flexplot.compute_panel_summary`, `histogram_bin_edges`)
- **Reference R Implementation:** `jaspVisualModeling` + `flexplot` (Fife, 2022), `stats::lm`, `stats::glm`, `MASS::glm.nb`, `lme4::lmer`, `lmerTest`

---

## 1. Statistical Models, Estimators & Formulas

### 1.1 Treatment-Coded Design Matrix (`_common.py`)

All three modeling analyses (`linmod`, `glinmod`, `mixedmod`) compile a treatment-coded design matrix $X \in \mathbb{R}^{n \times p}$ via `build_design_matrix`:
- **Intercept:** Column of ones (`include_intercept = True`).
- **Numeric predictors:** Raw scale $x_i$, plus polynomial powers $x_i^2, \dots, x_i^d$ when `polynoms` is checked on a single numeric main effect in `linmod` ($d = 2$ for `"Quadratic"`, $d = 3$ for `"Cubic"`).
- **Categorical predictors:** Reference-level dummy indicators $\mathbb{I}(g_i = l_k)$ for $k = 2, \dots, L$ where $l_1$ is the first level in `jasp.factor_levels` order (never alphabetically re-sorted).
- **Interactions:** Element-wise products of component bases across parsed `interactions` terms. Rank-deficient columns are identified by `jasp_stats.design.qr_independent_cols(X)` (column-pivoted QR, tolerance $10^{-7}$) and reported as `NaN` (aliased) in parameter tables.

### 1.2 Flexplot (`flexplot`)

Delegates to `jasp_graphs.flexplot.render_flexplot` with `jasp_stats.timeseries.fit_smoother_1d`:
- **Univariate (0 predictors, 0 panels):** Sturges-binned histogram (numeric DV) or ordered frequency bar chart (categorical DV).
- **Continuous binning (`bin_continuous`):** Numeric grouping or panel predictors are partitioned into 3 quantile bins via R type 7 tertiles ($p \in \lbrace 1/3, 2/3 \rbrace$), with equal-width fallback on ties.
- **Categorical summaries (`compute_panel_summary`):** Displays `(median, Q1, Q3)` for `"Quartiles"`, `(mean, mean - SD, mean + SD)` for `"Standard deviations"`, or `(mean, mean - t_crit * SE, mean + t_crit * SE)` at 95% confidence for `"Standard errors"`, overlaid on KDE-weighted deterministic beeswarm jitter (`beeswarm_offsets`).
- **Smoothers & ghost lines:** Fits `"Loess"` (degree-2 tricube, span $0.75$), `"Regression"` (linear), `"Quadratic"`, `"Cubic"`, or `"None"` with optional pointwise 95% $t$ ribbons (`confidence`) and reference-panel ghost curves (`ghost`).

### 1.3 Linear Modeling (`linmod`)

Fits the Gaussian linear model $y = X\beta + \varepsilon$, $\varepsilon \sim \mathcal{N}(0, \sigma^2 I_n)$ via scale-safe reduced QR (`_fit_ols` rescaling columns and $y$ whenever norms fall outside $[10^{-4}, 10^4]$):

```math
\hat{\beta} = R^{-1} Q^{\top} y, \qquad \mathrm{RSS} = \lVert y - X\hat{\beta} \rVert_2^2, \qquad \hat{\sigma}^2 = \frac{\mathrm{RSS}}{n - r}, \qquad \widehat{\mathrm{Var}}(\hat{\beta}) = \hat{\sigma}^2 (R^{\top} R)^{-1}, \tag{1.1}
```

where $r = \mathrm{rank}(X)$ and $\mathrm{df}_{\mathrm{resid}} = n - r$.

- **Omnibus fit & information criteria (`fit_linmod_step`, `_ols_bic_aic`):** With $\mathrm{TSS} = \sum_{i=1}^n (y_i - \bar{y})^2$, $\mathrm{df}_1 = r - 1$, $\mathrm{df}_2 = n - r$, and $k = r + 1$ (including $\sigma^2$):

```math
R^2 = 1 - \frac{\mathrm{RSS}}{\mathrm{TSS}}, \qquad R^2_{\mathrm{adj}} = 1 - (1 - R^2)\frac{n - 1}{\mathrm{df}_2}, \qquad F = \frac{(\mathrm{TSS} - \mathrm{RSS})/\mathrm{df}_1}{\mathrm{RSS}/\mathrm{df}_2}, \tag{1.2}
```

```math
\ell = -\frac{n}{2}\!\left(\ln(2\pi) + 1 + \ln\frac{\mathrm{RSS}}{n}\right), \qquad \mathrm{AIC} = -2\ell + 2k, \qquad \mathrm{BIC} = -2\ell + k\ln n. \tag{1.3}
```

- **Drop-one term comparisons:** For each term $m$ with $\mathrm{df}_m = r - r_{(-m)}$ non-aliased columns, refits the reduced model omitting term $m$ to compute Type III sum of squares $\mathrm{SS}_m = \mathrm{RSS}_{(-m)} - \mathrm{RSS}$, semi-partial $R^2_m = \mathrm{SS}_m / \mathrm{TSS}$, partial $F_m = (\mathrm{SS}_m / \mathrm{df}_m) / \hat{\sigma}^2$, $\Delta\mathrm{AIC}_m = \mathrm{AIC}_{(-m)} - \mathrm{AIC}$, and $\Delta\mathrm{BIC}_m = \mathrm{BIC}_{(-m)} - \mathrm{BIC}$ (positive values favor keeping term $m$).
- **Estimated Marginal Means & pairwise Cohen's $d$ (`_compute_emm_and_diffs`):** Averages the design rows across all combinations of other categorical factors while holding numeric covariates at their sample means $\bar{x}_j$, yielding EMM vector $\bar{x}_{c,l}$, $\widehat{\mathrm{EMM}} = \bar{x}_{c,l}^{\top}\hat{\beta}$, 95% Student $t$ CI, pairwise differences $\hat{\delta}_{ab} = (\bar{x}_{c,b} - \bar{x}_{c,a})^{\top}\hat{\beta}$, unadjusted two-sided $t$ tests, and standardized mean difference $d_{ab} = \hat{\delta}_{ab} / \hat{\sigma}$.
- **Added Variable Plot (`avp`):** For $\ge 2$ predictors, residualizes $y$ on all columns not involving the last predictor and restores the grand mean: $y_{\mathrm{AVP}} = \hat{e}_{(-\mathrm{last})} + \bar{y}$.

### 1.4 Generalized Linear Modeling (`glinmod`, `_glm_engine.py`)

Fits exponential-family models $g(\mu_i) = \eta_i = x_i^{\top}\beta$ with variance function $V(\mu_i)$ (Tier 1 Chapter 3):

| Family | Default Link $g(\mu)$ | Variance $V(\mu)$ | Dispersion $\phi$ | Test Statistic | Exponentiated Column |
|---|---|---|---|---|---|
| `Normal` | `identity` | $1$ | Estimated ($\mathrm{RSS}/\mathrm{df}_r$) | $t$ ($\mathrm{df}_r$) | — |
| `Logistic` | `logit` | $\mu(1 - \mu)$ | Fixed ($1$) | $z$ | Odds Ratio $\exp(\hat{\beta}_j)$ |
| `Poisson` | `log` | $\mu$ | Fixed ($1$) | $z$ | Rate Ratio $\exp(\hat{\beta}_j)$ |
| `negativebinomial` | `log` | $\mu + \mu^2 / \theta$ | Fixed ($1$), size $\theta$ MLE | $z$ | Rate Ratio $\exp(\hat{\beta}_j)$ |
| `Gamma` | `inverse` (auto-fallback `log`) | $\mu^2$ | Estimated (Pearson $\chi^2 / \mathrm{df}_r$) | $t$ ($\mathrm{df}_r$) | — |

- **Normal, Logistic, Poisson, and Gamma:** Delegated directly to `jasp_stats.glm.fit_glm_irls` (exact R `stats::glm.fit` parity). For `Gamma` with `inverse` link, if IRLS fails to converge or produces non-positive fitted values, `_glm_engine.py` automatically falls back to the `log` link and appends an informational footnote.
- **Negative Binomial (`MASS::glm.nb` parity in `_glm_engine.py`):** Initializes $\hat{\beta}^{(0)}$ from a Poisson log-link GLM, then alternates (up to 25 outer iterations, relative tolerance $10^{-6}$) between (a) bounded scalar optimization of $\ln \theta \in [\ln 10^{-3}, \ln 10^5]$ maximizing the NB2 log-likelihood with Fisher-information $\mathrm{SE}(\hat{\theta})$, and (b) damped log-link IRLS (`_irls_nb`) with column-norm rescaling and step-halving:

```math
\ell_{\mathrm{NB}}(\beta, \theta) = \sum_{i=1}^n \left[\ln\Gamma(y_i + \theta) - \ln\Gamma(\theta) - \ln\Gamma(y_i + 1) + \theta\ln\theta + y_i\ln\mu_i - (y_i + \theta)\ln(\mu_i + \theta)\right], \tag{1.4}
```

```math
D_i(y_i, \mu_i; \theta) = 2\left[y_i \ln\frac{y_i}{\mu_i} - (y_i + \theta)\ln\frac{y_i + \theta}{\mu_i + \theta}\right], \qquad \mathrm{AIC} = -2\ell + 2(r + 1), \qquad \mathrm{BIC} = -2\ell + (r + 1)\ln n. \tag{1.5}
```

- **Goodness of fit:** Reports $R^2 = 1 - D / D_0$ for `Normal`, and McFadden pseudo $R^2 = 1 - \ell_{\mathrm{full}} / \ell_{\mathrm{null}}$ for all non-Gaussian families.
- **Response-scale model curves (`_compute_glm_curves`):** Evaluates $\hat{\mu} = g^{-1}(X_{\mathrm{grid}}\hat{\beta})$ over an 80-point grid of the first numeric predictor, holding secondary/panel numeric predictors at bin medians and remaining predictors at sample means or reference levels.

### 1.5 Linear Mixed Modeling (`mixedmod`, `_lmm_engine.py`)

Fits a single-grouping-factor linear mixed model via `jasp_stats.lmm.fit_lmm` (Bates et al. `lme4` profiled REML Cholesky formulation, Tier 1 Chapter 3):

```math
y = X\beta + Z b + \varepsilon, \qquad b \sim \mathcal{N}\!\left(0,\; \sigma^2 \Lambda_{\theta}\Lambda_{\theta}^{\top}\right), \qquad \varepsilon \sim \mathcal{N}\!\left(0,\; \sigma^2 I_n\right), \tag{1.6}
```

where the random-effects block always contains a random intercept plus any rank-independent columns of fixed terms flagged in `randeff2`, with correlated unstructured covariance $\Psi = \sigma^2 \Lambda_{\theta}\Lambda_{\theta}^{\top}$.

- **Fixed-effect inference:** Profiled REML (`reml = True`), Satterthwaite denominator degrees of freedom $\nu_j$ (`compute_satterthwaite = True`), two-sided Student $t$ tests, and 95% confidence intervals $\hat{\beta}_j \pm t_{0.975, \nu_j} \mathrm{SE}(\hat{\beta}_j)$.
- **Null intraclass correlation (`icc_null`):** Fits the intercept-only random-intercept REML model and evaluates the exact scale-invariant variance ratio from the relative covariance factor $\theta_0$:

```math
\mathrm{ICC} = \frac{\theta_0^2}{\theta_0^2 + 1} = \frac{\hat{\tau}_0^2}{\hat{\tau}_0^2 + \hat{\sigma}_0^2}. \tag{1.7}
```

- **Nakagawa–Schielzeth pseudo $R^2$ (`r2_marginal`, `r2_conditional`):** Returned directly by `jasp_stats.lmm.fit_lmm` (marginal variance explained by fixed effects and conditional variance explained by fixed plus random effects).

---

## 2. QML Option Mapping & Defaults

| Analysis | UI / QML Option(s) | Python Field(s) | Default | Mathematical Role & Dispatch |
|---|---|---|---|---|
| `flexplot` | `dependent`, `variables`, `paneledVars`, `alpha`, `jitx`, `jity`, `confidence`, `type`, `intervals`, `palette`, `bw`, `ghost`, `name*` | Matching `snake_case` fields | `alpha=0.4`, `jitx=0.1`, `jity=0.0`, `confidence=False`, `type="Loess"`, `intervals="Quartiles"`, `ghost=True`, `600x450` | Up to 2 predictors and 2 panel variables; accepts `fittedLineType` and `ghostLine` aliases. |
| `linmod` | `dependent`, `variables`, `interactions`, `polynoms`, `linetype` | Matching `snake_case` fields | `linetype="Regression"` | OLS formula with optional interactions and degree-2/3 polynomials on flagged numeric main effects. |
| `linmod` | `model`, `univariate`, `residuals`, `avp` | `model`, `univariate`, `residuals`, `avp` | `model=True`, others `False` | Flexplot model plot (first 4 predictors), univariate grid, 3-panel residual diagnostics, Added Variable Plot. |
| `linmod` | `modinf`, `means`, `diff`, `sl`, `ci`, `pval` | Matching `snake_case` fields | All `True` except `pval=False` | Toggles Model Summary + Drop-One Comparisons, EMMs, Pairwise Differences, Parameter Estimates, 95% CIs, and $p$ value columns. |
| `glinmod` | `dependent`, `variables`, `family`, `link`, `interactions` | Matching `snake_case` fields | `family="Normal"`, `link=""` (canonical) | Dispatches to `fit_glm` (`Normal`, `Logistic`, `Poisson`, `negativebinomial`, `Gamma`; link override in `identity`/`logit`/`log`/`inverse`). |
| `glinmod` | `model`, `univariates`, `ests`, `alpha`, `jitx`, `jity`, `ghost` | Matching `snake_case` fields | `model=True`, `univariates=False`, `ests=True`, `alpha=0.4`, `jitx=0.0`, `jity=0.0`, `ghost=True` | Response-scale GLM Flexplot overlay, univariate distributions grid, and link-scale parameter table. |
| `mixedmod` | `dependent`, `variables`, `rvariables`, `interactions`, `randeff2` | Matching `snake_case` fields | `[]` / `""` | Fixed terms plus single clustering factor `rvariables` with random intercept and flagged random slopes (`randeff2`). |
| `mixedmod` | `model`, `univariates`, `residuals`, `fixeff`, `randeff`, `nsamp` | Matching `snake_case` fields | `model=True`, `univariates=True`, `residuals=False`, `fixeff=True`, `randeff=False`, `nsamp=3` | Model plot showing `nsamp` (1–20) sampled cluster BLUP lines + population line, univariates, residual triptych, fixed & random variance tables. |

---

## 3. Data Preprocessing, Factor Ordering, Guardrails & Caching

1. **Complete-case extraction (`extract_complete_df`):** Projects only active columns with original `__row_id` preserved for interactive brushing, then drops rows with `null` or non-finite floating-point values across all active variables.
2. **Minimum sample & domain guardrails:**
   - `linmod` and `glinmod` require $n \ge 3$ complete cases (and `linmod` requires $n > \mathrm{rank}(X)$); `mixedmod` requires $n \ge 4$, at least 2 distinct clusters in `rvariables`, and excludes `rvariables` if duplicated in `variables`.
   - `glinmod` validates response domains: binary 0/1 or exact 2-level factor for `Logistic` (modeling the second level in `jasp.factor_levels` order vs. the first as reference, or recoding two distinct numeric values to `0`/`1` with a footnote), $y \ge 0$ for `Poisson` and `negativebinomial`, and $y > 0$ for `Gamma`.
   - `mixedmod` prunes near-constant ($\mathrm{SD} \le 10^{-12}$) or rank-deficient random-slope columns via `qr_independent_cols` and reports singular boundary fits or non-convergence via footnotes.
3. **Factor level preservation:** All categorical predictors, binary outcomes, and clustering variables retain `jasp.factor_levels` order via `ordered_levels_for_col`.
4. **Caching (`@jasp.step`):** Core model fitting (`fit_linmod_step`, `fit_glinmod_step`, `fit_mixedmod_step`) is decoupled from plot rendering (`build_linmod_plots_step`, `build_flexplot_step`) and table-column display toggles (`ci`, `pval`, `modinf`, `means`, `diff`, `sl`, `fixeff`, `randeff`), so toggling display options reuses cached model fits without refitting.

---

## 4. Output Tables, Plots & Footnotes

- **`flexplot`:** Single Vega-Lite v6 `Flexplot` citing Fife (2022).
- **`linmod`:** `Model Summary` ($N$, $R^2$, Adjusted $R^2$, RMSE, $F$, $\mathrm{df}_1$, $\mathrm{df}_2$, optional $p$, AIC, BIC), `Model Comparisons (Drop-One Terms)` (Type III SS, semi-partial $R^2$, $F$, optional $p$, $\Delta\mathrm{AIC}$, $\Delta\mathrm{BIC}$ with direction footnote), `Parameter Estimates (Slopes & Intercept)` (with aliasing footnote when rank-deficient), `Estimated Marginal Means`, and `Pairwise Mean Differences` (including Cohen's $d$); plus `Model Plot`, `Univariate Distributions`, 3-panel `Residual Diagnostics` (Residual Histogram, Residuals vs. Fitted with LOESS, Scale-Location $\sqrt{\lvert r_{\mathrm{std}} \rvert}$ with LOESS), and `Added Variable Plot`.
- **`glinmod`:** `GLM Model Summary` (family, link, $N$, null/residual deviance, df, $R^2$ or McFadden $R^2$, AIC, BIC, plus NB $\theta$ or Gaussian/Gamma dispersion and convergence/fallback/recoding footnotes) and `Parameter Estimates (<link> link)` (link-scale estimates, SE, $t$/$z$, $p$, 95% CI, plus Odds Ratio / Rate Ratio for logit/log models); plus `GLM Model Plot` with response-scale curves and `Univariate Distributions`.
- **`mixedmod`:** `Model Summary & ICC` ($N$, clusters, null ICC, marginal & conditional $R^2$, AIC, BIC, log-likelihood, singularity/convergence footnotes), `Fixed Effects` (Satterthwaite df footnote, $t$, $p$, 95% CI), and `Random Effects Variance Components` (variance, SD, intercept-slope correlation, residual variance); plus `Mixed Model Plot` (solid black population-average line + `nsamp` evenly spaced cluster BLUP trajectories), `Univariate Distributions`, and `Residual Diagnostics` triptych.

---

## 5. Known Differences vs. `jaspVisualModeling` R & R Packages

| Area | `jaspVisualModeling` R + `flexplot` / `lme4` / `MASS` | `jasp-visual-modeling` (Python NEO) |
|---|---|---|
| **Linear Model Comparisons & Bayes Factor** | `flexplot::estimates` reports semi-partial $R^2$ and BIC-approximated Bayes factors ($\exp(\Delta\mathrm{BIC}/2)$) alongside visual model comparison tables. | `linmod.py` reports exact Type III drop-one SS, semi-partial $R^2$, $F$, optional $p$, $\Delta\mathrm{AIC}$, and $\Delta\mathrm{BIC}$ directly (no BIC-approximated BF column). |
| **Negative Binomial $\theta$ Optimization** | `MASS::glm.nb` uses Newton–Raphson on score equations for $\theta$. | `_glm_engine.py` maximizes the exact NB2 log-likelihood over $\ln\theta \in [\ln 10^{-3}, \ln 10^5]$ via `scipy.optimize.minimize_scalar` alternating with damped column-scaled IRLS, computing $\mathrm{SE}(\hat{\theta})$ from exact trigamma Fisher information. |
| **Gamma Inverse-Link Fallback** | R `stats::glm(..., Gamma("inverse"))` errors if linear predictor hits non-positive values without starting values. | `_glm_engine.py` automatically falls back to `log` link on failure and appends a footnote explaining the link switch. |
| **Mixed Model Sampled Clusters** | `flexplot::visualize` draws `nsamp` clusters randomly using R RNG. | `mixedmod.py` deterministically selects `nsamp` evenly spaced clusters across canonical factor order so plots are reproducible and cache-stable. |
| **Plot Rendering** | Static `ggplot2` / `patchwork` figures with explicit `theme` styling. | Theme-free Vega-Lite v6 specifications with row-level `jasp_select` tooltips and interactive brushing. |
