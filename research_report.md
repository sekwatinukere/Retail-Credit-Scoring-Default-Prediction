# Retail Credit Scoring and Default Prediction: A WoE Scorecard versus Gradient Boosting

**Technical report · Python / scikit-learn / XGBoost / LightGBM**

> **Data disclosure.** All results in this report were produced on a **synthetic dataset** that reproduces the schema and data-quality quirks of Kaggle's *Give Me Some Credit* (GMSC) dataset. They validate the methodology and code; they are **not** empirical findings about real borrowers or about the relative merit of scorecards and machine learning in practice. Section 8 explains how to regenerate every number on the real data.

---

## Abstract

This project builds and evaluates a retail probability-of-default (PD) model in the way a bank scorecard-development team would. A logistic-regression scorecard on Weight-of-Evidence (WoE) transformed variables, with monotonic binning, Information Value (IV) screening and points scaling (600 points at 50:1 odds, 20 points to double the odds), is benchmarked against a logistic regression on raw engineered features and a gradient-boosted tree model. Models are compared on an untouched test set using Gini, ROC-AUC and the Kolmogorov–Smirnov (KS) statistic, with bootstrap confidence intervals, a train/validation/test overfitting check, Population Stability Index (PSI) and decile calibration. On the synthetic data the three approaches reach a test Gini of 0.510–0.517 and KS of 0.383–0.390; differences are well inside sampling error. The scorecard is therefore preferred on explainability grounds, with no measurable accuracy penalty on this dataset. An illustrative IFRS 9 staging and expected-credit-loss (ECL) layer shows how PD output feeds provisioning, with LGD and EAD clearly flagged as placeholders.

---

## 1. Introduction and objectives

Retail lenders use application and behavioural scorecards to rank-order customers by default risk, set cut-offs, price risk and — under Basel IRB and IFRS 9 — derive capital and provisions. Logistic-regression scorecards remain the industry default because they are transparent, monotonic and easy to validate. Gradient-boosted trees often discriminate better but raise explainability and model-risk questions.

**Objectives**
1. Implement a standard scorecard pipeline (feature engineering → WoE/IV → logistic regression → points).
2. Compare it fairly against raw logistic regression and gradient boosting.
3. Evaluate with the metrics used in credit-risk model validation: **Gini, ROC-AUC, KS**, plus PSI and calibration.
4. Show how PD output connects to IFRS 9 staging and ECL.

---

## 2. Data

### 2.1 Target and schema
Binary target `default` (1 = serious delinquency, 90+ days past due, within two years). Ten predictors follow the GMSC schema: revolving utilisation of unsecured lines, age, counts of 30–59 / 60–89 / 90+ days-past-due events, debt ratio, monthly income, open credit lines, real-estate loans and number of dependents.

### 2.2 Synthetic data used here
80,000 accounts, 6.33% default rate (real GMSC is ≈ 6.7% on 150,000 rows). The generator draws a latent risk driver from age, income, utilisation, debt ratio and arrears history, includes mild non-linearities and one utilisation × arrears interaction, and injects GMSC-style defects: ~20% missing income, ~2.6% missing dependents and inflated debt-ratio values where income is missing. A fixed seed makes it reproducible.

> **Why this matters for interpretation.** Because the generator is largely additive in log-odds, a linear model is close to the true data-generating process. Absence of a boosting advantage should therefore **not** be generalised to real portfolios, where interactions and non-linearities are typically richer.

### 2.3 Splits
Stratified 60 / 20 / 20 split: train (48,000) for fitting, validation (16,000) for early stopping and hyper-parameter choice, test (16,000) touched only for final reporting. Default rates are identical across splits (6.33%). The split is random, not out-of-time (see §7).

---

## 3. Methodology

### 3.1 Cleaning and feature engineering
All imputation values and winsorisation caps are **learned on train only** and applied to validation/test, preventing leakage.

| Step | Treatment |
|---|---|
| Missing income | Median imputation **plus** `income_missing` flag (missingness is informative) |
| Missing dependents | Median |
| Sentinel past-due codes (≥ 90) | Treated as missing → 0 |
| Outliers | Winsorise utilisation (99.5th pct), debt ratio (95th pct), credit lines (99.9th pct); floor age at 18 |

**Engineered financial ratios**

| Feature | Definition | Rationale |
|---|---|---|
| `total_delinq` | 30–59 + 60–89 + 90+ counts | Aggregate arrears behaviour |
| `severe_delinq_share` | (60–89 + 90+) / (total + 1) | Severity mix |
| `est_debt_payment` | debt ratio × income | Absolute monthly obligation |
| `disposable_income` | income − est. debt payment | Capacity to pay |
| `income_per_dependent` | income / (dependents + 1) | Household burden |
| `credit_lines_per_year_adult` | open lines / (age − 17) | Credit-seeking intensity |
| `real_estate_share`, `unsecured_lines` | Secured vs unsecured mix | Product mix |
| `util_x_delinq` | utilisation × 1[any arrears] | Stress interaction |
| `high_util` | utilisation > 90% | Maxed-out revolving credit |

### 3.2 Weight of Evidence and Information Value
For each bin *i* of a variable, with *Gᵢ* and *Bᵢ* the share of all goods and all bads falling in it:

WoE<sub>i</sub> = ln(G<sub>i</sub> / B<sub>i</sub>)  IV = Σ (G<sub>i</sub> − B<sub>i</sub>) · WoE<sub>i</sub>

A 0.5 count smoothing avoids infinite WoE in empty cells. Higher WoE means safer. Conventional IV bands: < 0.02 useless, 0.02–0.1 weak, 0.1–0.3 medium, 0.3–0.5 strong, > 0.5 suspicious (check leakage).

**Binning algorithm (implemented from scratch in `src/woe.py`).** Start from 20 quantile bins (or one bin per value for discrete variables) → repeatedly merge (i) any bin holding < 3% of observations with its closest-bad-rate neighbour, then (ii) any adjacent pair that violates monotonic bad rate (direction taken from the Spearman-style sign of the relationship), then (iii) the most similar pair until ≤ 8 bins remain. Missing values form a separate bin. Monotonicity is enforced because credit officers and validators expect risk to move in one direction with each driver.

### 3.3 Scorecard model
1. **Variable selection.** Keep variables with IV ≥ 0.02; sort by IV and greedily drop any variable whose WoE has |ρ| ≥ 0.70 with an already-selected, higher-IV variable; cap at 10.
2. **Model.** L2-regularised logistic regression on WoE inputs: ln(p / (1−p)) = β₀ + Σ βⱼ · WoEⱼ. Because WoE is defined with goods in the numerator, coefficients should be negative; all ten are.
3. **Points scaling.** With Score₀ = 600, Odds₀ = 50:1 (good:bad) and PDO = 20:

   Factor = PDO / ln 2 = 28.85  Offset = Score₀ − Factor · ln(Odds₀) = 487.12
   Score = Offset + Factor · ln(good/bad) = Offset − Factor · logit(PD)

   Points per bin are allocated as −(βⱼ · WoE<sub>ij</sub> + β₀/n) · Factor + Offset/n, and exported to `reports/scorecard_points.csv`. A unit test confirms the score → PD mapping is exact and that +20 points halves the odds.

### 3.4 Challenger models
- **Logistic regression (raw)** — standardised engineered features; isolates the effect of binning.
- **Gradient boosting** — LightGBM and XGBoost when installed (shallow trees: 8 leaves / depth 3, learning rate 0.02, strong L2, row/column subsampling, early stopping on validation AUC). In the environment that produced the committed results neither library was available, so scikit-learn's `HistGradientBoostingClassifier` (same algorithm family; leaves 8, min leaf 200, L2 = 10) was used. Settings were chosen on the **validation** set only: an initial deeper configuration (24 leaves) overfit, with a train–test Gini gap of 0.114, and was replaced by the regularised configuration.

### 3.5 Evaluation metrics

| Metric | Definition | Use |
|---|---|---|
| **ROC-AUC** | Probability a random bad scores riskier than a random good | Rank-ordering power |
| **Gini** | 2·AUC − 1 (a.k.a. Somers' D / accuracy ratio) | Industry-standard discrimination |
| **KS** | max over cut-offs of \|cum. % bads − cum. % goods\| | Maximum separation; cut-off setting |
| **Brier** | Mean squared error of predicted PD | Calibration + sharpness |
| **PSI** | Σ (A−E)·ln(A/E) across score deciles | Stability; < 0.10 stable, 0.10–0.25 monitor, > 0.25 shift |
| **Decile / gains table** | Bad rate, capture and lift by risk decile | Rank-ordering and calibration |
| **Bootstrap CI** | 300 resamples of the test set, 95% percentile interval | Is a difference real? |

---

## 4. Results

### 4.1 Information Value

| Rank | Variable | IV | Strength |
|---|---|---|---|
| 1 | `util_x_delinq` | 0.329 | strong |
| 2 | `revolving_util` | 0.311 | strong |
| 3 | `total_delinq` | 0.265 | medium |
| 4 | `age` | 0.238 | medium |
| 5 | `high_util` | 0.183 | medium |
| 6 | `severe_delinq_share` | 0.162 | medium |
| 7 | `monthly_income` | 0.149 | medium |

Engineered ratios and the interaction rank at the top, showing the value of feature engineering beyond the raw GMSC fields. Several candidates are near-duplicates (e.g. `log_income` and `monthly_income`, both 0.149), which is why the correlation filter is needed. Selected variables (10): `util_x_delinq`, `revolving_util`, `total_delinq`, `age`, `high_util`, `severe_delinq_share`, `monthly_income`, `dpd_90`, `disposable_income`, `credit_lines_per_year_adult`.

![IV ranking](../reports/figures/iv_ranking.png)

The WoE profiles are monotonic and economically sensible: WoE falls steadily as utilisation and arrears rise, and rises with age (younger customers are riskier).

![WoE of top variables](../reports/figures/woe_top_variables.png)

By total points spread, the scorecard's largest drivers are **age (52 points), revolving utilisation (47), income (37) and total delinquencies (33)**; `credit_lines_per_year_adult` contributes only 1 point and is a candidate for removal.

### 4.2 Discrimination on the held-out test set

| Model | AUC | **Gini** | Gini 95% CI | **KS** | Brier |
|---|---|---|---|---|---|
| Scorecard (WoE + LR) | 0.7551 | 0.5103 | 0.475 – 0.540 | 0.3904 | 0.0553 |
| Logistic Regression (raw) | 0.7584 | 0.5168 | 0.482 – 0.546 | 0.3895 | 0.0548 |
| Gradient boosting (HistGBM)* | 0.7568 | 0.5136 | 0.478 – 0.544 | 0.3831 | 0.0547 |

\*scikit-learn fallback; XGBoost/LightGBM are used automatically when installed.

![ROC curves](../reports/figures/roc_curves.png)

**Finding 1 — no statistically meaningful difference.** The spread in Gini across models (0.007) is about a fifth of a single model's CI half-width (≈ 0.03), and the intervals overlap almost completely. On this data, discarding the scorecard for an ML model would buy nothing measurable.

**Finding 2 — binning costs very little.** Raw logistic regression edges the scorecard by 0.0065 Gini, the typical information loss from discretising continuous variables, but this too is within noise. The scorecard's monotonic, bin-level reason codes are worth far more than that.

### 4.3 Overfitting and stability

| Model | Gini train | Gini valid | Gini test | Train – test gap |
|---|---|---|---|---|
| Scorecard | 0.505 | 0.482 | 0.510 | −0.006 |
| Logistic (raw) | 0.510 | 0.495 | 0.517 | −0.007 |
| Gradient boosting | 0.540 | 0.493 | 0.514 | +0.027 |

The linear models show no overfitting. Boosting shows a modest gap (+0.027), acceptable after regularisation but a reminder that trees need tuning discipline. (Validation Gini is lower than test for every model; with ~1,000 bads per split this is sampling variation, not a systematic effect.)

**PSI of the scorecard score, train vs test = 0.0005** (threshold for concern: 0.10). This is unsurprising for a random split and would be the metric to track on live data month by month.

### 4.4 Rank-ordering and calibration (scorecard)

![KS](../reports/figures/ks_scorecard.png)

| Decile (riskiest first) | Avg predicted PD | Observed bad rate | Cum. bad capture | Lift |
|---|---|---|---|---|
| 1 | 21.8% | 20.6% | 32.5% | 3.25× |
| 2 | 10.5% | 12.2% | 51.8% | 1.93× |
| 3 | 7.5% | 8.4% | 65.1% | 1.33× |
| 5 | 4.6% | 4.3% | 82.3% | 0.67× |
| 10 | 1.1% | 0.9% | 100% | 0.14× |

Observed default rates fall monotonically across deciles (rank-ordering is sound), the riskiest decile captures a third of all defaults, and the three riskiest deciles capture 65%. Predicted PDs track observed rates closely, with slight over-prediction in the top decile (21.8% vs 20.6%).

![Calibration](../reports/figures/calibration.png)

---

## 5. Illustrative IFRS 9 staging and ECL

> **Placeholder disclosure.** GMSC contains no loss or exposure data. **Only the PD component below is data-driven.** LGD (45%) and EAD (a utilisation-based proxy on a R60,000 notional limit) are assumptions for demonstration, not estimates.

**Staging rules (simplified).** *Stage 3*: any 90+ DPD event. *Stage 2*: any 30+ DPD event, **or** a significant increase in credit risk proxied by PD ≥ 2.5× the portfolio median and ≥ 5%. *Stage 1*: otherwise.
**ECL** = PD × LGD × EAD, using 12-month PD for Stage 1 and a lifetime PD for Stage 2 (constant-hazard over an assumed 3 years: 1 − (1 − PD)³); Stage 3 uses PD = 1.

| Stage | Accounts | Share | EAD | ECL | Coverage |
|---|---|---|---|---|---|
| 1 | 10,551 | 65.9% | 188.1m | 3.7m | 2.0% |
| 2 | 4,341 | 27.1% | 104.2m | 16.0m | 15.3% |
| 3 | 1,108 | 6.9% | 23.3m | 10.5m | 45.0% (= LGD) |

Coverage rising steeply from Stage 1 to Stage 3 is the expected IFRS 9 shape, and Stage 2 coverage is about 7.7× Stage 1. That gap reflects two effects: Stage 2 is a riskier population, and it is provisioned on a lifetime horizon (with a 3-year term and constant hazard, lifetime PD is at most ~3× the 12-month PD for the same account). This is why the staging definition has an outsized provisioning impact. The 27% Stage 2 share is high because the synthetic data has frequent arrears events and the rule treats any 30+ DPD as Stage 2; a real portfolio would calibrate the SICR thresholds on observed migration and apply forward-looking macroeconomic scenarios, neither of which is done here.

---

## 6. Discussion

1. **Scorecards remain a strong default.** With competent feature engineering and monotonic WoE binning, the scorecard matched both challengers on every discrimination metric, while delivering a points table, bin-level reason codes and straightforward monitoring (PSI, characteristic analysis).
2. **Feature engineering did most of the work.** The top IV variables are engineered ratios and an interaction. A raw-field scorecard would likely rank lower; an ablation is a useful follow-up.
3. **Why boosting did not win here.** The synthetic risk surface is nearly additive and noisy, so there is little for trees to find beyond what the engineered interaction already provides. On real data, interactions (e.g. utilisation × delinquency × income band) are richer, and gains are plausible. This report neither confirms nor refutes that.
4. **Decision rule for a challenger.** Adopt the ML model only if (a) its uplift exceeds the CI width, (b) it survives out-of-time validation, and (c) it can be explained through SHAP, partial-dependence or monotonic constraints sufficiently for model-risk and regulatory review.

---

## 7. Limitations

- **Synthetic data** (see disclosure). The most important limitation.
- **Random, not out-of-time split.** Real validation should hold out the latest vintage to test drift and cycle effects.
- **No reject inference.** Only observed outcomes are modelled; real application scorecards must address selection bias.
- **Sentinel handling.** GMSC's 96/98 codes are mapped to 0; a dedicated flag/bin is better.
- **Binning on train only, fixed parameters.** No search over bin counts or minimum shares; no manual expert override of bins (common in practice).
- **Independent bootstrap CIs.** A paired test (DeLong) would detect smaller differences between models scored on the same accounts.
- **PD is not point-in-time or forward-looking**, as IFRS 9 requires; no macroeconomic overlay and no calibration to a long-run default rate.
- **IFRS 9 layer is illustrative** (LGD/EAD placeholders; Stage 3 uses ever-90+ in the window rather than current status).
- **Boosted models not explained** in this version, and a sklearn booster stood in for XGBoost/LightGBM in the committed run.

---

## 8. Reproducibility

```bash
pip install -r requirements.txt
python run_pipeline.py                      # regenerates reports/ and reports/figures/
jupyter lab notebooks/credit_scoring_pipeline.ipynb
```
Seed 42 throughout. Place the Kaggle file at `data/cs-training.csv` to run on **real GMSC**; the pipeline prints its data source on the first line and overwrites every output. After doing so, update §2.2 and the tables in §4–5 (the committed values are from the synthetic run).

## 9. Next steps
1. Run on real GMSC and on Home Credit Default Risk; add an out-of-time split where dates exist.
2. SHAP and monotonic-constraint variants of the boosters; ablation of engineered features.
3. PD calibration to a long-run default rate; PIT/TTC conversion and macro overlay for IFRS 9.
4. Survival analysis (Cox proportional hazards or discrete-time hazard) for lifetime PD on loan-level time-to-default data.
5. LGD (two-stage: cure probability × loss severity) and EAD/CCF models on data with recoveries and limits.
6. Paired DeLong test, reject inference and a champion/challenger monitoring dashboard.

## References
- Siddiqi, N. (2006). *Credit Risk Scorecards: Developing and Implementing Intelligent Credit Scoring.* Wiley.
- Thomas, L. C., Edelman, D. B., Crook, J. N. (2002). *Credit Scoring and Its Applications.* SIAM.
- Lessmann, S., Baesens, B., Seow, H.-V., Thomas, L. C. (2015). Benchmarking state-of-the-art classification algorithms for credit scoring: an update of research. *European Journal of Operational Research*, 247(1).
- IFRS Foundation. *IFRS 9 Financial Instruments* (impairment: staging and expected credit losses).
