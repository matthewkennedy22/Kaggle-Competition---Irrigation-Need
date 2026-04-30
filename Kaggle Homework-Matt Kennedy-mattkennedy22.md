# Kaggle Homework — Matt Kennedy — mattkennedy22

**Course / term:** _(optional)_  
**Competition:** [Playground Series S6E4 — Predicting Irrigation Need](https://www.kaggle.com/competitions/playground-series-s6e4)  
**Solo competition:** Yes (per assignment)  
**Kaggle profile:** https://www.kaggle.com/mattkennedy22  

**GitHub repository (public):** https://github.com/matthewkennedy22/Kaggle-Competition---Irrigation-Need  

**This homework document on GitHub:** [Kaggle Homework-Matt Kennedy-mattkennedy22.md](https://github.com/matthewkennedy22/Kaggle-Competition---Irrigation-Need/blob/main/Kaggle%20Homework-Matt%20Kennedy-mattkennedy22.md)

_All notebooks below link to the **`main`** branch on GitHub (rendered notebook view in the browser)._

---

## 1. Registration and repository

- [x] Registered for the competition and accepted the rules.
- **Competition URL:** https://www.kaggle.com/competitions/playground-series-s6e4
- **GitHub repo URL:** https://github.com/matthewkennedy22/Kaggle-Competition---Irrigation-Need

---

## 2. Upvoted Kaggle resources (3–4)

| # | URL | Type | Why I chose it / how it helps my modeling |
|---|-----|------|---------------------------------------------|
| 1 | [LGB × XGB × CAT Ensemble (Score ~0.9718)](https://www.kaggle.com/code/abdullahsafwan333/lgb-x-xgb-x-cat-ensemble-score-0-971798) | Notebook | Level-1 stacking: 97-feature `advanced_fe`, stratified CV, XGB + CatBoost, weighted OOF blend, threshold tuning. Details below. |
| 2 | [Aether — Calibrated LightGBM solution](https://www.kaggle.com/code/belbino/aether-calibrated-lgbm-solution) | Notebook | Sklearn `Encoder` + `FeatureEngineer`, miadul concat, calibrated LGBM artifact. Details below. |
| 3 | _Optional additional resource not used_ | — | Two high-quality resources were sufficient for this homework scope. |

**Resource 1 — LGB × XGB × CAT ensemble — takeaways**

- Shared advanced FE: interactions, group stats, frequency encoding, ratios.
- XGB on label-encoded + CatBoost on native categorical + LightGBM preds; ensemble weights + optional class multipliers on probs.
- Save OOF/test `.npy` for stacking.

_Local copy:_ `Reference Notebooks/LGB x XGB x CAT Ensemble | Score: 0.971798.ipynb`

**Resource 2 — Aether calibrated LGBM — takeaways**

- Concat external irrigation data with train.
- Explicit encoder + `pandas.eval` feature block; pretrained calibrated LGBM from Kaggle Models.

_Local copy:_ `Reference Notebooks/aether-calibrated-lgbm-solution.ipynb`

---

## 3. My notebooks and artifacts


### Direct links (GitHub — `main` branch)

| Artifact | Path in repo | View on GitHub |
|----------|--------------|----------------|
| **EDA** | `notebooks/eda/01_initial_eda.ipynb` | [Open EDA notebook](https://github.com/matthewkennedy22/Kaggle-Competition---Irrigation-Need/blob/main/notebooks/eda/01_initial_eda.ipynb) |
| **Boosting #1 (LightGBM)** | `notebooks/models/03_model_boosting.ipynb` | [Open LightGBM notebook](https://github.com/matthewkennedy22/Kaggle-Competition---Irrigation-Need/blob/main/notebooks/models/03_model_boosting.ipynb) |
| **Boosting #2 (XGBoost)** | `notebooks/models/04_model_boosting_xgboost.ipynb` | [Open XGBoost notebook](https://github.com/matthewkennedy22/Kaggle-Competition---Irrigation-Need/blob/main/notebooks/models/04_model_boosting_xgboost.ipynb) |
| **Assignment 4 (Optuna + ensemble)** | `notebooks/models/05_assignment4_optuna_ensemble.ipynb` | [Open Assignment 4 notebook](https://github.com/matthewkennedy22/Kaggle-Competition---Irrigation-Need/blob/main/notebooks/models/05_assignment4_optuna_ensemble.ipynb) |
| **Prior bagging (reference)** | `notebooks/models/02_model_bagging.ipynb` | [Open bagging notebook](https://github.com/matthewkennedy22/Kaggle-Competition---Irrigation-Need/blob/main/notebooks/models/02_model_bagging.ipynb) |

| Artifact | Notes |
|----------|--------|
| **Other reference (external)** | Upvoted kernel used for ideas (not my notebook): [Aether calibrated LGBM](https://www.kaggle.com/code/belbino/aether-calibrated-lgbm-solution). Local copy: `Reference Notebooks/aether-calibrated-lgbm-solution.ipynb`. |

---

## 4. EDA summary (`01_initial_eda.ipynb`)

From `data/train.csv` / `test.csv`.

### 4.1 Insights

- **Shapes:** Train **630,000 × 21**; test **270,000 × 20** (no target). Numeric + categorical columns.
- **Target:** ~**59%** Low, ~**38%** Medium, ~**3%** High → **balanced accuracy** matters more than raw accuracy.
- **Correlation + boxplots:** **`Soil_Moisture`**, **`Temperature_C`**, **`Wind_Speed_kmh`** show clearest numeric separation by class; categoricals are low-cardinality.

### 4.2 Especially important feature(s)

- **`Soil_Moisture`** — strongest linear tie to coded target in the heatmap; clear in boxplots.
- **`Wind_Speed_kmh`**, **`Temperature_C`** — next numeric drivers; useful for FE (ratios, interactions).

### 4.3 Potential issues

- No missing values in this download; no duplicate rows or duplicate `id`.
- **High** is rare; use class weights / stratified CV / per-class metrics.
- Pearson *r* vs coded target is rough; **boxplots** are clearer.

### 4.4 Something new I tried

- Correlation heatmap plus **target-stratified boxplots** for the same three numerics (`Soil_Moisture`, `Temperature_C`, `Wind_Speed_kmh`).

---

## 5. Modeling — additional boosting models

### 5.1 Approaches

**Boosting model 1 (LightGBM — `03_model_boosting.ipynb`):** median/mode impute + one-hot encoding with `LGBMClassifier` (`n_estimators=800`, `learning_rate=0.05`, `num_leaves=63`, `min_child_samples=40`, `subsample=0.8`, `colsample_bytree=0.8`, `class_weight="balanced"`), stratified CV and `balanced_accuracy`.

**Boosting model 2 (XGBoost — `04_model_boosting_xgboost.ipynb`):** same preprocessing pattern with `XGBClassifier` (multiclass softprob objective), stratified CV and `balanced_accuracy`.

**Hyperparameter experiments (requirement):** XGBoost notebook includes at least 3 manual parameter sets (`set_a_depth6_lr005`, `set_b_depth8_lr003`, `set_c_depth4_lr008`) and a comparison table (`trial_results`) to show performance changes from different gradient boosting inputs.

**Compute stability update used in both notebooks:** capped model threads (`N_JOBS_MODEL=4`), single-thread CV/search (`N_JOBS_CV=1`), and lighter tuning defaults (`TUNE_CV_SPLITS=3`, `TUNE_N_ITER=8`) to avoid memory crashes on local hardware.

### 5.2 What worked / what did not

- **What worked:** LightGBM boosting performed strongly on leaderboard and responded to tuning.
- **What did not (so far):** running overly aggressive parallel settings caused memory instability; capping model threads and keeping CV/search single-threaded fixed this.
- **XGBoost hyperparameters (manual trials):** three distinct parameter sets were tested in `04_model_boosting_xgboost.ipynb`, but none improved CV over the baseline; the best manual set matched the baseline CV mean, and two sets were slightly worse.
- **XGBoost tuning impact:** randomized tuning produced a small leaderboard gain vs manual-best, but XGBoost remained below LightGBM on public LB.
- **LightGBM hyperparameters (manual trials):** three distinct parameter sets were also tested in `03_model_boosting.ipynb`; performance shifted across settings, with the best manual configuration using fewer leaves and higher learning rate than baseline.

### 5.3 Were improvements meaningful?

- For LightGBM, tuning improvement was small but real:
  - **LightGBM:** 0.96623 -> 0.96732 (**+0.00109**)
- For XGBoost, improvements were minimal:
  - **XGBoost:** 0.96022 -> 0.96054 (**+0.00032**) on public LB (manual-best -> tuned)
- On CV, tuned LightGBM reached **0.96739** (`RandomizedSearchCV` best score) and tuned XGBoost reached **0.96235**.
- Interpretation: most gains came from model choice (LightGBM vs XGBoost) rather than small hyperparameter tweaks within XGBoost for this feature set.

### 5.4 Metrics and leaderboard

Validation: **`balanced_accuracy`**. Competition LB shown below is the **public leaderboard**.

| Model | Validation metric | CV mean ± std | Public LB | Notes |
|-------|-------------------|---------------|-----------|-------|
| Boosting #1 (LightGBM) — baseline | balanced_accuracy | 0.96640 ± 0.00075 | **0.96623** | `submission_boosting_lgbm_untuned.csv` |
| Boosting #1 (LightGBM) — tuned | balanced_accuracy | **0.96739** (`RandomizedSearchCV` best CV) | **0.96732** | `submission_boosting_lgbm_tuned.csv` |
| Boosting #2 (XGBoost) — baseline/manual-best | balanced_accuracy | 0.96215 ± 0.00061 | **0.96022** | `submission_boosting_xgb_manualbest.csv` |
| Boosting #2 (XGBoost) — tuned | balanced_accuracy | **0.96235** (`RandomizedSearchCV` best CV) | **0.96054** | `submission_boosting_xgb_tuned.csv` |

**Submissions for HW3:** two boosting model submissions (LightGBM and XGBoost) uploaded; leaderboard scores recorded above.

---

## 6. Comparing the two boosting algorithms

- **Current outcome:** LightGBM is the current best performer (`0.96732` public LB tuned).
- **XGBoost outcome:** tuned XGBoost reached `0.96054` public LB, below tuned LightGBM by **0.00678**.
- **Hyperparameter sensitivity (XGBoost):** three manual configurations were tested; CV changed slightly, but the best manual set essentially matched the baseline CV mean (0.96215), and deeper/slower settings underperformed for this pipeline.
- **Runtime note:** both are boosting models; memory-safe settings (single-thread CV/search, capped model threads) were retained to avoid local RAM exhaustion.

---

## 7. Phase 2 plan

1. **Feature engineering for boosting:** add compact interaction/ratio/group-stat features around moisture, temperature, and wind; re-run both LightGBM and XGBoost with identical CV.
2. **Budgeted tuning extension:** increase search budget (`n_iter=20-30`) for LightGBM first, then XGBoost if runtime allows, keeping memory-safe thread settings.
3. **Validation robustness:** repeat model comparison across multiple random seeds/fold splits to reduce single-split variance before final model lock.

**Constraints:** keep methods competition-legal, avoid heavy memory spikes, cap per-run wall time to workable local sessions, and log every experiment (params + CV + LB) for reproducibility.

---

## 8. Submission readiness checklist

- [x] EDA notebook completed and included in repo.
- [x] First boosting model notebook completed (`03_model_boosting.ipynb`).
- [x] Second boosting model notebook created (`04_model_boosting_xgboost.ipynb`).
- [x] Run LightGBM manual hyperparameter comparison (3+ sets) and record results.
- [x] Run XGBoost manual hyperparameter comparison (3+ sets) and record results.
- [x] Upload XGBoost submission(s) and record leaderboard score(s).
- [x] Public leaderboard scores for LightGBM recorded in this report.
- [x] Add final GitHub repository URL in Section 1.
- [x] Add direct GitHub links to notebooks in Section 3 (`blob/main`).
- [x] Final proofread complete.
- [ ] Export to PDF/HTML and submit deliverable.

---

## 9. Homework 4 — feature engineering, model search, and ensembling

### 9.1 Notebook

Primary notebook: [`notebooks/models/05_assignment4_optuna_ensemble.ipynb`](https://github.com/matthewkennedy22/Kaggle-Competition---Irrigation-Need/blob/main/notebooks/models/05_assignment4_optuna_ensemble.ipynb)

### 9.2 Approach

For Homework 4, I expanded the workflow beyond the two boosting notebooks by adding a notebook that combines:

- **Feature engineering:** moisture/temperature/wind interactions, rainfall/sunlight ratios, irrigation-per-area, log transforms, pH distance from neutral, and target-free group summaries.
- **Broad model screening:** class-style explicit cross-validation across multiple model families on a stratified sample.
- **Focused model comparison:** explicit cross-validation for LightGBM, CatBoost, XGBoost, HistGradientBoosting, and Extra Trees using `balanced_accuracy`.
- **Optuna tuning:** LightGBM hyperparameters are tuned with Optuna, matching the class emphasis on smarter search strategies.
- **Feature usefulness:** LightGBM feature importance is used as a first-pass way to identify which raw/engineered features matter.
- **Ensembling:** out-of-fold probabilities from LightGBM, CatBoost, and XGBoost are combined with equal averaging, Optuna-weighted averaging, and class-probability multipliers.

This is intentionally stacking-ready: each model produces out-of-fold probabilities that could become level-1 features for a meta-model.

### 9.3 Results table

The notebook was run in `QUICK_MODE=True`, using a stratified sample of 160,000 rows for model screening, Optuna tuning, and out-of-fold ensemble evaluation. This keeps runtime manageable while still preserving the target distribution.

| Approach | CV balanced accuracy | Public LB | Notes |
|----------|----------------------|-----------|-------|
| Homework 3 tuned LightGBM baseline | 0.96739 | 0.96732 | Previous best reference |
| Best screened model — LightGBM_FE | 0.96380 ± 0.00074 | _optional_ | Best model in class-style screen (`screen_results`) |
| OOF LightGBM with engineered features | 0.96305 | _optional_ | Best individual model in focused OOF comparison |
| Optuna LightGBM + engineered features | 0.96379 | **0.96628** | `submission_assignment4_lgbm_fe_optuna.csv` |
| CatBoost native categorical model | 0.96067 | _optional_ | Useful diversity model for ensemble |
| XGBoost engineered-features model | 0.96052 | _optional_ | Similar to CatBoost but slightly lower OOF CV |
| Weighted ensemble (LGBM + CatBoost + XGB) | 0.96314 | **0.96449** | `submission_assignment4_weighted_ensemble.csv` |
| Weighted ensemble + class multipliers | **0.96451** | **0.96718** | `submission_assignment4_weighted_ensemble_class_adjusted.csv` |

### 9.4 What I tried and what worked

- **Feature engineering:** I expanded from 19 original features to 37 model features. New features included moisture/temperature/wind interactions, rainfall-per-sunlight, irrigation-per-area, water-input totals, log transforms, pH distance from neutral, and target-free group summaries.
- **Model screening:** LightGBM remained the strongest model family on the engineered features (`0.96380` CV in the screening step). XGBoost and HistGradientBoosting were close but lower; Extra Trees was much weaker.
- **Focused model comparison:** LightGBM again led (`0.96305` OOF balanced accuracy), followed by CatBoost (`0.96067`) and XGBoost (`0.96052`). CatBoost was still useful because it handles categoricals natively and may add diversity to an ensemble.
- **Optuna tuning:** Optuna found a LightGBM configuration with `0.96379` CV balanced accuracy using `n_estimators=516`, `learning_rate=0.03313`, `num_leaves=88`, `min_child_samples=39`, `subsample=0.7291`, `colsample_bytree=0.7557`, and `reg_lambda=0.7846`.
- **Feature usefulness:** The strongest features by LightGBM importance were mostly intuitive raw variables: `Temperature_C`, `Soil_Moisture`, `Wind_Speed_kmh`, `Rainfall_mm`, and `Previous_Irrigation_mm`. Several engineered features also ranked highly, especially `moisture_deficit`, `moisture_x_temp`, `moisture_x_wind`, `rainfall_per_sunlight`, `humidity_temp_ratio`, and `water_input_total`.
- **Ensembling:** Equal averaging did not beat LightGBM (`0.96226` CV), but Optuna-weighted averaging improved to `0.96314`. Adding class-probability multipliers improved further to `0.96451` CV and scored **0.96718** on the public leaderboard, which was close to but slightly below the Homework 3 tuned LightGBM score (**0.96732**). This suggests that tuning class probabilities helped balanced accuracy, especially for the rare **High** class, but the final public LB gain was not enough to overtake the prior best.

### 9.5 What did not work as well

- The engineered-feature LightGBM results were below the Homework 3 tuned LightGBM CV baseline, so the new features were informative but did not immediately improve the strongest prior model.
- Extra Trees remained much weaker (`0.93223` OOF balanced accuracy), so I would not rely on it as a final competition model.
- Equal-weight averaging was too simple; it diluted the stronger LightGBM signal by giving too much weight to weaker models.

### 9.6 What I would continue using

- I would continue using LightGBM as the main model family.
- I would keep CatBoost as an ensemble candidate because it handles categorical features differently.
- I would keep Optuna for tuning model hyperparameters and ensemble weights.
- I would keep class-probability adjustment as a balanced-accuracy tuning technique, but verify it on leaderboard and/or repeated folds before relying on it.

### 9.7 Homework 4 checklist

- [x] Create notebook with class-style multi-model screening.
- [x] Add straightforward feature engineering.
- [x] Add Optuna tuning workflow.
- [x] Add CatBoost + LightGBM + XGBoost ensemble workflow.
- [x] Add feature importance / feature usefulness section.
- [x] Run the notebook in `QUICK_MODE=True`.
- [x] Generate Assignment 4 submission CSVs.
- [x] Upload Assignment 4 submission CSVs to Kaggle.
- [x] Fill results table with CV scores.
- [x] Fill results table with leaderboard scores after Kaggle upload.
- [ ] Commit and push final Assignment 4 notebook/results.

---

## Appendix — links

- **This repo (GitHub):** https://github.com/matthewkennedy22/Kaggle-Competition---Irrigation-Need  
- **Data:** https://www.kaggle.com/competitions/playground-series-s6e4/data  
- **Leaderboard:** https://www.kaggle.com/competitions/playground-series-s6e4/leaderboard  
- **Code:** https://www.kaggle.com/competitions/playground-series-s6e4/code  
- **Discussion:** https://www.kaggle.com/competitions/playground-series-s6e4/discussion  
- **Resource LGB×XGB×CAT:** https://www.kaggle.com/code/abdullahsafwan333/lgb-x-xgb-x-cat-ensemble-score-0-971798  
- **Resource Aether LGBM:** https://www.kaggle.com/code/belbino/aether-calibrated-lgbm-solution  
