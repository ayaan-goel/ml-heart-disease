# 10-Year Coronary Heart Disease Prediction

An end-to-end machine learning pipeline on the Framingham Heart Study dataset that predicts whether a patient develops coronary heart disease (CHD) within 10 years.

## Dataset

`framingham.csv` is the Kaggle subset of the Framingham Heart Study: 4,240 patients, 15 risk factors and the target `TenYearCHD`. Only 15.2% of patients developed CHD, so a model that always predicts "no CHD" already scores 84.8% accuracy.

| Column | Meaning | Missing |
|---|---|---|
| `male` | 1 = male, 0 = female | 0 |
| `age` | Age in years (32-70) | 0 |
| `education` | 1 = some high school, 2 = high school, 3 = some college, 4 = college degree | 105 |
| `currentSmoker` | 1 = smokes | 0 |
| `cigsPerDay` | Cigarettes smoked per day | 29 |
| `BPMeds` | 1 = on blood pressure medication | 53 |
| `prevalentStroke` | 1 = previous stroke | 0 |
| `prevalentHyp` | 1 = hypertensive | 0 |
| `diabetes` | 1 = diabetic | 0 |
| `totChol` | Total cholesterol (mg/dL) | 50 |
| `sysBP` | Systolic blood pressure (mmHg) | 0 |
| `diaBP` | Diastolic blood pressure (mmHg) | 0 |
| `BMI` | Body mass index (kg/m²) | 19 |
| `heartRate` | Resting heart rate (beats per minute) | 1 |
| `glucose` | Glucose level (mg/dL) | 388 |
| `TenYearCHD` | Target: 1 = developed CHD within 10 years | 0 |

## How to run

Tested with Python 3.13 on Windows.

```bash
pip install -r requirements.txt
python 07.py
```

The script takes about 5 minutes and writes all charts and CSV tables to `07_outputs/`.

Every random step uses a fixed seed (`SEED = 42`), so rerunning the script reproduces the same split, models and results.

To pick different decision thresholds, change `ACCURACY_TARGET` (default 0.81) or `RECALL_TARGET` (default 0.65) at the top of `07.py`.

## Project structure

```
.
├── 07.py                  # Full pipeline, sections Q1-Q7
├── framingham.csv         # Dataset
├── requirements.txt       # Pinned dependencies
└── 07_outputs/
    ├── 01-14_*.png             # EDA, model evaluation and comparison charts
    ├── model_comparison.csv    # Every model's test and cross-validated scores
    ├── feature_selection.csv   # Mutual information and RFE selection per feature
    ├── pca_tradeoff.csv        # Components, accuracy, recall and ROC-AUC per variance level
    └── threshold_sweep.csv     # Out-of-fold accuracy and recall at each decision threshold
```

## Pipeline

| Section | What it does |
|---|---|
| Q1 Preprocessing | Median/mode imputation, duplicate check, encoding check, stratified 80:20 split, standard scaling |
| Q2 EDA | Descriptive statistics, correlation heatmap, histograms, boxplots, count plots, scatter plots, CHD rate by risk factor |
| Q3 Feature selection | Mutual Information and RFE, SMOTE on the training set |
| Q4 Models | Logistic Regression, SVM, Random Forest, XGBoost, with and without SMOTE, plus GridSearchCV / RandomizedSearchCV tuning |
| Q5 Ensembles | Hard voting and stacking over SVM, XGBoost and Random Forest |
| Q6 PCA | Best model retrained on 70-99% of the variance (7 to 15 of 15 components); accuracy stays at 84-85% throughout |
| Q7 Comparison | Full comparison table, decision-threshold tuning and model selection |

Imputation, scaling and SMOTE are fitted inside pipelines on training data only, so no information leaks from the test set.

All 29 patients with a missing `cigsPerDay` are smokers, so they are given the smokers' median (20) instead of the overall median, which is 0 because half the patients don't smoke.

## Results

| Model | Test accuracy | Precision | Recall (CHD caught) | F1 |
|---|---|---|---|---|
| Always predict "no CHD" | 84.8% | 0% | 0% | 0.00 |
| Logistic Regression, threshold 0.5 | 84.4% | 41.2% | 5.4% | 0.10 |
| Logistic Regression, threshold 0.285 | 80.2% | 32.1% | 27.1% | 0.29 |
| Logistic Regression, threshold 0.16 (screening) | 69.0% | 26.9% | 60.5% | 0.37 |

- Accuracy plateaus at about 85% for every model, tuning and preprocessing choice, which is no better than the baseline.
- The models differ in how many CHD patients they catch, so the decision threshold is chosen from cross-validated training predictions.
- Logistic Regression was selected as the simplest model within one standard error of the best cross-validated ROC-AUC (0.73). Its ROC-AUC on the test set is 0.70.
- Ensembles add nothing over a single Logistic Regression: stacking reaches a cross-validated ROC-AUC of 0.725-0.728, and hard voting with SMOTE catches 60.5% of CHD patients at 67.5% accuracy, about the same as Logistic Regression with SMOTE.
- Hyperparameter tuning mainly helped the weaker models: cross-validated ROC-AUC rose from 0.644 to 0.693 for SVM and from 0.655 to 0.721 for XGBoost, while Logistic Regression barely moved (0.731 to 0.733).
- SMOTE trades accuracy for recall: for Logistic Regression it raises recall from 5.4% to 59.7% but lowers accuracy from 84.4% to 66.4%.

![Accuracy and recall for every model](07_outputs/14_model_comparison.png)

![Accuracy and recall at each decision threshold](07_outputs/13_threshold_tradeoff.png)

![Confusion matrices with and without SMOTE](07_outputs/10_confusion_matrices.png)

![PCA variance retained and model score by number of components](07_outputs/12_pca_tradeoff.png)

## Key insights

- CHD risk rises from 5% at ages 31-40 to 28% at ages 61-70.
- Patients with systolic BP above 160 mmHg have a 32% CHD rate, against 9% at or below 120. Patients already diagnosed with hypertension have a 25% rate, against 11% for the rest.
- Glucose above 126 mg/dL is linked to a 44% CHD rate, against 15% at or below 100, though only 82 patients are in that group.
- Smoking status alone barely matters (15.9% vs 14.5%), but more than 20 cigarettes a day reaches 21%.
- Total cholesterol above 240 mg/dL is linked to an 18% CHD rate, against 10% at or below 200.
- Men have a higher CHD rate than women (18.8% vs 12.4%).
- Age and systolic blood pressure are the strongest predictors by mutual information. Age, systolic BP, hypertension, cholesterol and glucose are in the top 8 by mutual information and are also selected by RFE.

![CHD rate by age, blood pressure, cholesterol, glucose and smoking](07_outputs/07_chd_rate_by_risk_factor.png)

![Mutual information per feature, with RFE selections highlighted](07_outputs/08_feature_selection.png)

## A note on 90%+ accuracy claims

Several published results on this dataset report 90-96% accuracy. Those numbers appear when the data is oversampled before the train/test split, so synthetic copies of patients end up in the test set. Reproducing that mistake here gives 95% accuracy with a Random Forest; done correctly, the same model scores about 84%.

## Limitations

- **Accuracy does not beat the baseline.** No model is reliably more accurate than always predicting "no CHD", so recall and ROC-AUC (about 0.73) are the more meaningful measures.
- **Many cases are still missed.** At the 80% accuracy threshold the model catches only about a quarter of CHD patients; catching more means flagging many healthy patients too.
- **One small test set.** The 848 test patients give accuracy a margin of roughly ±2.5 percentage points, so small differences between models are noise.
- **Limited population.** The data comes from a single town in Massachusetts, so results may not carry over to other populations.
- **Limited predictors.** The dataset has no HDL or LDL cholesterol, family history or physical activity, which clinical risk scores rely on.

## References

- [Framingham Heart Study](https://www.framinghamheartstudy.org/)
- [MIT 15.071 The Analytics Edge](https://ocw.mit.edu/courses/15-071-the-analytics-edge-spring-2017/), which uses the same dataset to predict 10-year CHD with logistic regression
- Chawla et al., [SMOTE: Synthetic Minority Over-sampling Technique](https://doi.org/10.1613/jair.953), Journal of Artificial Intelligence Research, 2002

## Authors

- Ayaan Goel
- Kshiti Bhavsar
