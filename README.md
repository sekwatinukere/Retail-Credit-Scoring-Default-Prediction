# Retail Credit Scoring & Default Prediction

**WoE/IV logistic-regression scorecard vs. gradient boosting (XGBoost / LightGBM), evaluated with Gini, ROC-AUC and KS — plus an illustrative IFRS 9 staging & ECL layer.**

Built in Python (pandas, scikit-learn, XGBoost, LightGBM) as a portfolio project for retail credit-risk roles. It follows the workflow of a bank scorecard-development team: data cleaning → financial-ratio features → WoE binning and Information Value → points-scaled scorecard → challenger ML models → discrimination, stability and calibration checks → regulatory-style provisioning view.

> ### ⚠️ Read this first: the numbers below are from synthetic data
> The repo ships with a **synthetic dataset that mimics the schema of Kaggle's *Give Me Some Credit*** because the real file cannot be redistributed. Every result in this README and in `docs/research_report.md` therefore demonstrates that the **pipeline works**, not how any model performs on a real portfolio.
> To reproduce on real data, drop `cs-training.csv` into `data/` and re-run — the loader switches automatically and every table/figure regenerates. 

---

## Results at a glance

Held-out test set (16,000 accounts, 6.33% bad rate). 95% CI from 300 bootstrap resamples.

| Model | ROC-AUC | **Gini** | Gini 95% CI | **KS** | Brier |
|---|---|---|---|---|---|
| Scorecard (WoE + Logistic Regression) | 0.7551 | **0.510** | 0.475 – 0.540 | 0.390 | 0.0553 |
| Logistic Regression (raw features) | 0.7584 | **0.517** | 0.482 – 0.546 | 0.390 | 0.0548 |
| Gradient boosting* | 0.7568 | **0.514** | 0.478 – 0.544 | 0.383 | 0.0547 |

\*Generated here with scikit-learn's `HistGradientBoostingClassifier` (the sandbox that produced these numbers had no XGBoost/LightGBM). With `xgboost`/`lightgbm` installed, the code trains and reports **both** automatically.

**Honest reading:** the three models are statistically indistinguishable here (point estimates differ by ≤ 0.007 Gini; the CIs are ±0.03 wide). That is expected — the synthetic data is mostly additive in log-odds, which logistic regression models well. It is **not** evidence that a scorecard beats boosting on real portfolios; run the real data to find out.

Other checks: score PSI train→test = 0.0005 (stable) · train–test Gini gap ≤ 0.027 (no material overfit) · top risk decile captures 32.5% of defaults (lift 3.25×).

| | |
|---|---|
| ![ROC](reports/figures/roc_curves.png) | ![KS](reports/figures/ks_scorecard.png) |
| ![WoE](reports/figures/woe_top_variables.png) | ![IV](reports/figures/iv_ranking.png) |

Full write-up: **in the research report**.

---

## What's inside

| Credit-risk topic | Where it lives | Status |
|---|---|---|
| **Probability of Default (PD)** | Scorecard & ML models, `src/scorecard.py`, `src/models.py` | ✅ Implemented |
| **Scorecard development** — WoE binning, IV, logistic regression, PDO scaling | `src/woe.py`, `src/scorecard.py` | ✅ Implemented from scratch |
| **Discrimination metrics** — Gini, ROC-AUC, KS (+ bootstrap CIs) | `src/metrics.py` | ✅ Implemented |
| **Stability & calibration** — PSI, decile/gains table, calibration plot | `src/metrics.py`, notebook §7 | ✅ Implemented |
| **IFRS 9 staging & ECL** | `src/ifrs9.py` | 🟡 Illustrative — **LGD/EAD are placeholders** |
| **LGD, EAD modelling** | — | ⬜ Not possible with this data (no recovery/exposure fields) |
| **Survival analysis (lifetime PD)** | — | ⬜ Roadmap (needs time-to-default data, e.g. Home Credit / Freddie Mac) |

### Feature engineering (financial ratios)
`total_delinq`, `severe_delinq_share`, `est_debt_payment` (= debt ratio × income), `disposable_income`, `income_per_dependent`, `credit_lines_per_year_adult`, `real_estate_share`, `unsecured_lines`, `util_x_delinq` (interaction), `high_util`, `income_missing` (informative-missingness flag), plus winsorisation and train-only imputation.

### Scorecard design choices
- Quantile pre-binning (20) → merge until every bin ≥ 3% of the population and **bad rate is monotonic** (explainability requirement); missing values get their own bin.
- Variable selection: IV ≥ 0.02, then a greedy correlation filter (|ρ| < 0.70) on WoE values.
- Scaling: **600 points = 50:1 good:bad odds; +20 points doubles the odds** (`Factor = PDO / ln 2`).
- Per-bin points table exported to `reports/scorecard_points.csv`.

---

## Quick start

```bash
git clone <your-repo-url> && cd credit-scoring-project
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python run_pipeline.py            # trains everything, writes reports/ and reports/figures/
jupyter lab notebooks/credit_scoring_pipeline.ipynb   # step-by-step walkthrough
pytest -q                         # unit tests (metrics, WoE monotonicity, score↔PD mapping, leakage)
```

### Using the real data
1. Download `cs-training.csv` from the [Give Me Some Credit](https://www.kaggle.com/c/GiveMeSomeCredit) competition.
2. Save it as `data/cs-training.csv`.
3. Run `python run_pipeline.py`. The first line printed tells you which source was used.

Then **replace the numbers in the Results table above with your own** and update the report's data section — the committed outputs in `reports/` are from the synthetic run.

---

## Repository structure

```
credit-scoring-project/
├── README.md
├── run_pipeline.py                  # end-to-end script → reports/
├── requirements.txt
├── notebooks/
│   └── credit_scoring_pipeline.ipynb   # executed walkthrough with outputs
├── src/
│   ├── data.py          # real GMSC loader + synthetic generator
│   ├── features.py      # cleaning + financial ratios (fit on train only)
│   ├── woe.py           # WoE binning, monotonic merging, IV
│   ├── scorecard.py     # LR scorecard, variable selection, PDO points
│   ├── models.py        # raw LR, LightGBM, XGBoost (+ sklearn fallback)
│   ├── metrics.py       # Gini, AUC, KS, PSI, bootstrap CI, decile table
│   └── ifrs9.py         # illustrative staging + ECL
├── tests/test_core.py
├── reports/             # metrics.json, model_comparison.csv, iv_table.csv, scorecard_points.csv, figures/
├── docs/research_report.md
└── data/                # put cs-training.csv here
```

---

## Methodology notes & known limitations

- **Random split, not out-of-time.** Real validation should hold out the most recent vintage. GMSC has no dates, so this isn't possible here.
- **No reject inference.** The model is trained on accepted/observed accounts only.
- **Sentinel codes.** Real GMSC uses 96/98 in the past-due columns; they are currently set to 0 — a better treatment is a separate "sentinel" flag/bin.
- **IFRS 9 module is a demo.** PD is not point-in-time or forward-looking (no macro overlay); LGD = 45% and EAD are placeholders; "Stage 3" uses *ever* 90+ DPD in the window, not current status.
- **Model comparison uses independent bootstrap CIs.** A paired test (e.g. DeLong) would be more sensitive.
- Boosted-tree models are not explained here; SHAP is the natural next step for model-risk review.

## Roadmap
- [ ] Run on real GMSC and Home Credit Default Risk; publish real results
- [ ] SHAP explanations and monotonic constraints for the boosters
- [ ] PD calibration to a long-run default rate (Platt / isotonic / central-tendency scaling)
- [ ] Survival analysis for lifetime PD (Cox / discrete-time hazard) on a loan-level dataset
- [ ] LGD (two-stage) and EAD/CCF models on a dataset with recoveries and limits
- [ ] DeLong test; out-of-time validation; reject inference

## Further reading
- Siddiqi, N. (2006). *Credit Risk Scorecards*. Wiley.
- Thomas, L., Edelman, D., Crook, J. (2002). *Credit Scoring and Its Applications*. SIAM.
- Lessmann, S., et al. (2015). Benchmarking state-of-the-art classification algorithms for credit scoring. *European Journal of Operational Research*.

## License
MIT — see [`LICENSE`](LICENSE).
