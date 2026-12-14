# LinearBoost default-settings benchmark

LinearBoost here is the code of the pull request branch better-defaults-and-benchmark: version string 0.2.1, with the new defaults.

53 binary classification datasets from PMLB (41 development, 12 held-out; see datasets.txt). Every model uses its library defaults. 3 x stratified 5-fold cross-validation, the same splits for every model. Scores are means over datasets of the per-dataset mean over folds.

Run on 2026-12-14: Python 3.14.7, linearboost 0.2.1, scikit-learn 1.9.1, numpy 2.5.3, xgboost 3.4.1, lightgbm 4.7.0; one thread per model.

## All datasets

| Model | Accuracy | Balanced accuracy | Weighted F1 | ROC AUC | Mean rank (accuracy) | Fit time, all datasets (s) |
|---|---|---|---|---|---|---|
| Random forest | 85.34 | 79.21 | 84.50 | 86.78 | 4.02 | 10.80 |
| XGBoost | 85.15 | 80.06 | 84.65 | 86.35 | 4.77 | 1.23 |
| HistGradientBoosting | 84.99 | 79.16 | 83.97 | 85.46 | 4.59 | 3.77 |
| LightGBM | 84.80 | 79.21 | 83.33 | 85.00 | 3.97 | 1.35 |
| LinearBoost (RBF, RFF) | 83.99 | 74.25 | 82.50 | 85.31 | 5.15 | 17.61 |
| LinearBoost (RBF, Nystroem) | 83.91 | 73.61 | 82.15 | 85.88 | 4.94 | 18.00 |
| Logistic regression | 82.79 | 74.77 | 81.57 | 83.90 | 5.19 | 0.14 |
| LinearBoost | 82.64 | 72.03 | 80.75 | 83.76 | 5.50 | 8.51 |
| SEFR | 76.27 | 72.72 | 76.42 | 79.74 | 8.07 | 0.05 |
| LinearBoost (0.2 defaults) | 73.32 | 62.97 | 70.62 | 73.43 | 8.79 | 2.63 |

Fit time: the sum over datasets of the mean time of one fit.

## LinearBoost against each model (accuracy)

Mean difference in points (LinearBoost minus the other model), wins/ties/losses for LinearBoost (a tie is within 0.5 points), and the Wilcoxon signed-rank p-value over datasets.

| Other model | Mean difference | W/T/L | p |
|---|---|---|---|
| Random forest | -2.70 | 14/6/33 | 0.0021 |
| XGBoost | -2.51 | 20/3/30 | 0.042 |
| HistGradientBoosting | -2.35 | 18/7/28 | 0.041 |
| LightGBM | -2.16 | 17/4/32 | 0.033 |
| LinearBoost (RBF, RFF) | -1.35 | 16/11/26 | 0.08 |
| LinearBoost (RBF, Nystroem) | -1.27 | 17/11/25 | 0.061 |
| Logistic regression | -0.15 | 17/15/21 | 0.57 |
| SEFR | +6.37 | 42/5/6 | 3.4e-08 |
| LinearBoost (0.2 defaults) | +9.32 | 49/2/2 | 1.6e-09 |

## LinearBoost against LinearBoost (0.2 defaults), by dataset role (accuracy)

| Datasets | n | Mean difference | W/T/L | p |
|---|---|---|---|---|
| development | 41 | +7.98 | 37/2/2 | 1.6e-07 |
| held-out | 12 | +13.92 | 12/0/0 | 0.00049 |
| all | 53 | +9.32 | 49/2/2 | 1.6e-09 |

## Accuracy by dataset

<details><summary>Show the table</summary>

| Dataset | Role | Samples | Features | Random forest | XGBoost | HistGradientBoosting | LightGBM | LinearBoost (RBF, RFF) | LinearBoost (RBF, Nystroem) | Logistic regression | LinearBoost | SEFR | LinearBoost (0.2 defaults) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| analcatdata_aids | development | 50 | 4 | 55.3 | 64.0 | 44.0 | 50.0 | 72.7 | 71.3 | 55.3 | 70.7 | 59.3 | 58.7 |
| analcatdata_asbestos | development | 83 | 3 | 77.9 | 75.1 | 75.9 | 74.3 | 75.9 | 76.0 | 79.1 | 78.4 | 78.7 | 58.0 |
| analcatdata_bankruptcy | development | 50 | 6 | 86.7 | 86.7 | 82.0 | 48.7 | 85.3 | 86.7 | 90.7 | 87.3 | 78.0 | 78.0 |
| analcatdata_boxing1 | development | 120 | 3 | 75.0 | 78.9 | 65.8 | 65.8 | 70.8 | 70.6 | 70.6 | 71.4 | 66.7 | 62.2 |
| analcatdata_boxing2 | development | 132 | 3 | 65.4 | 75.2 | 78.0 | 80.8 | 67.9 | 66.7 | 64.6 | 64.6 | 66.9 | 56.0 |
| analcatdata_creditscore | development | 100 | 6 | 99.0 | 98.0 | 99.0 | 99.0 | 97.3 | 95.3 | 82.7 | 87.0 | 80.7 | 75.7 |
| analcatdata_cyyoung8092 | development | 97 | 10 | 78.7 | 79.4 | 73.2 | 77.8 | 79.7 | 80.1 | 84.3 | 81.5 | 66.1 | 75.3 |
| analcatdata_cyyoung9302 | development | 92 | 10 | 84.8 | 82.6 | 84.1 | 83.4 | 85.9 | 86.7 | 87.0 | 84.8 | 67.4 | 80.0 |
| analcatdata_fraud | development | 42 | 11 | 64.5 | 71.6 | 69.2 | 69.2 | 65.5 | 68.0 | 68.8 | 62.7 | 66.4 | 69.9 |
| analcatdata_japansolvent | development | 52 | 9 | 85.3 | 80.1 | 82.0 | 84.5 | 83.9 | 84.4 | 81.9 | 82.5 | 74.8 | 72.2 |
| analcatdata_lawsuit | development | 264 | 4 | 98.6 | 98.0 | 97.2 | 98.4 | 94.5 | 94.3 | 96.6 | 92.8 | 95.7 | 92.8 |
| appendicitis | development | 106 | 7 | 87.4 | 84.5 | 86.4 | 83.9 | 85.2 | 86.5 | 88.0 | 88.3 | 87.1 | 84.9 |
| backache | development | 180 | 32 | 86.1 | 83.7 | 84.6 | 83.9 | 85.7 | 84.4 | 80.6 | 85.0 | 79.6 | 85.9 |
| biomed | development | 209 | 8 | 91.1 | 89.7 | 90.9 | 91.1 | 88.7 | 88.0 | 86.9 | 88.5 | 86.6 | 83.9 |
| breast_cancer | development | 286 | 9 | 74.6 | 65.3 | 68.9 | 70.9 | 74.0 | 74.2 | 74.5 | 74.0 | 69.5 | 68.9 |
| breast_cancer_wisconsin_diagnostic | development | 569 | 30 | 96.1 | 96.6 | 96.5 | 96.7 | 96.8 | 96.8 | 97.5 | 96.7 | 91.4 | 93.2 |
| breast_cancer_wisconsin_original | development | 683 | 9 | 96.9 | 96.7 | 96.4 | 96.8 | 95.8 | 95.9 | 96.6 | 94.0 | 93.8 | 92.0 |
| bupa | development | 345 | 5 | 56.9 | 55.7 | 57.5 | 56.1 | 61.4 | 61.4 | 62.6 | 63.4 | 61.3 | 62.6 |
| congressional_voting_records | development | 435 | 16 | 95.6 | 94.9 | 95.1 | 95.3 | 95.1 | 94.9 | 94.8 | 95.5 | 88.9 | 78.5 |
| credit_approval_australia | development | 653 | 15 | 88.0 | 87.7 | 86.5 | 87.0 | 86.5 | 87.0 | 86.7 | 86.3 | 86.1 | 69.3 |
| credit_approval_germany | development | 1000 | 20 | 76.0 | 75.8 | 76.2 | 76.0 | 75.1 | 76.3 | 75.9 | 74.9 | 71.3 | 66.8 |
| glass2 | development | 163 | 9 | 85.9 | 86.9 | 86.9 | 87.7 | 80.6 | 77.1 | 70.0 | 66.1 | 61.6 | 61.8 |
| haberman | development | 306 | 3 | 68.7 | 66.5 | 69.0 | 69.8 | 74.2 | 74.2 | 74.2 | 73.0 | 73.0 | 61.3 |
| heart_disease_cleveland | development | 297 | 13 | 81.5 | 80.5 | 79.7 | 81.2 | 81.4 | 82.9 | 83.0 | 83.4 | 81.7 | 72.6 |
| hepatitis | development | 155 | 19 | 83.2 | 81.1 | 80.6 | 79.4 | 82.2 | 82.8 | 82.4 | 82.8 | 83.9 | 79.4 |
| ionosphere | development | 351 | 33 | 93.1 | 92.3 | 93.2 | 93.7 | 88.9 | 89.6 | 88.2 | 83.9 | 79.8 | 76.3 |
| irish | development | 500 | 5 | 100.0 | 100.0 | 100.0 | 100.0 | 97.5 | 96.1 | 75.6 | 79.6 | 75.1 | 69.4 |
| labor | development | 57 | 16 | 91.3 | 87.9 | 91.3 | 85.5 | 91.4 | 86.7 | 87.1 | 87.9 | 80.2 | 67.2 |
| lupus | development | 87 | 3 | 67.8 | 69.1 | 71.7 | 73.6 | 74.7 | 75.5 | 75.9 | 76.3 | 73.2 | 67.5 |
| lymphography | development | 142 | 18 | 85.4 | 85.7 | 82.7 | 85.5 | 84.5 | 85.9 | 82.6 | 83.5 | 84.7 | 66.1 |
| molecular_biology_promoters | development | 106 | 57 | 87.7 | 89.0 | 88.7 | 91.5 | 83.4 | 84.6 | 79.6 | 81.8 | 78.9 | 67.5 |
| postoperative_patient_data | development | 88 | 8 | 61.5 | 56.2 | 70.9 | 71.2 | 64.1 | 68.3 | 70.5 | 70.5 | 49.6 | 70.8 |
| prnn_crabs | development | 200 | 7 | 94.0 | 93.3 | 92.2 | 95.2 | 99.0 | 99.0 | 98.7 | 91.3 | 60.3 | 75.3 |
| profb | development | 672 | 9 | 66.9 | 65.5 | 65.1 | 65.2 | 66.4 | 66.0 | 67.7 | 67.6 | 60.6 | 57.9 |
| saheart | development | 462 | 9 | 67.8 | 64.6 | 66.2 | 67.9 | 70.5 | 71.6 | 72.7 | 72.9 | 68.9 | 71.4 |
| sonar | development | 208 | 60 | 84.3 | 84.5 | 85.4 | 85.8 | 81.6 | 83.7 | 77.4 | 83.2 | 70.8 | 72.9 |
| spect | development | 267 | 22 | 83.1 | 81.9 | 82.8 | 82.6 | 78.9 | 81.4 | 81.8 | 82.9 | 81.5 | 81.4 |
| spectf | development | 349 | 44 | 92.3 | 90.7 | 90.1 | 89.4 | 82.4 | 81.4 | 80.9 | 81.9 | 76.2 | 77.1 |
| tic_tac_toe | development | 958 | 9 | 94.3 | 99.8 | 99.9 | 99.9 | 84.9 | 82.1 | 68.4 | 69.4 | 56.0 | 58.0 |
| titanic | development | 2099 | 8 | 77.8 | 79.2 | 79.5 | 79.7 | 79.2 | 79.4 | 78.0 | 78.4 | 77.8 | 68.4 |
| tokyo1 | development | 959 | 42 | 93.1 | 92.9 | 93.1 | 93.2 | 92.1 | 92.1 | 92.1 | 91.3 | 90.9 | 84.1 |
| adult | held-out | 48842 | 14 | 85.8 | 87.3 | 87.4 | 87.5 | 82.4 | 82.3 | 82.5 | 81.9 | 72.0 | 68.8 |
| churn | held-out | 5000 | 20 | 95.6 | 95.7 | 95.9 | 95.9 | 87.7 | 87.1 | 86.6 | 86.5 | 84.6 | 85.9 |
| clean1 | held-out | 476 | 168 | 99.5 | 100.0 | 100.0 | 100.0 | 90.9 | 89.4 | 99.6 | 97.4 | 68.8 | 59.4 |
| clean2 | held-out | 6598 | 168 | 100.0 | 100.0 | 100.0 | 100.0 | 90.4 | 86.9 | 100.0 | 91.0 | 82.4 | 84.6 |
| coil2000 | held-out | 9822 | 85 | 92.8 | 93.2 | 93.5 | 93.5 | 94.0 | 94.0 | 93.9 | 94.0 | 78.4 | 91.6 |
| dis | held-out | 3772 | 27 | 98.6 | 98.9 | 98.9 | 99.0 | 98.5 | 98.5 | 98.5 | 98.5 | 73.9 | 73.9 |
| hypothyroid | held-out | 3163 | 25 | 98.2 | 98.1 | 98.2 | 98.2 | 95.3 | 95.3 | 95.8 | 95.2 | 85.9 | 89.7 |
| kr_vs_kp | held-out | 3196 | 36 | 99.0 | 99.2 | 99.3 | 99.4 | 94.9 | 94.4 | 97.0 | 93.9 | 83.7 | 91.8 |
| magic | held-out | 19020 | 10 | 88.1 | 88.1 | 88.0 | 88.0 | 85.1 | 84.8 | 79.1 | 82.9 | 78.2 | 58.7 |
| mushroom | held-out | 8124 | 21 | 100.0 | 100.0 | 100.0 | 100.0 | 97.6 | 95.7 | 95.2 | 94.0 | 87.3 | 73.5 |
| phoneme | held-out | 5404 | 5 | 90.7 | 89.6 | 89.4 | 89.7 | 80.1 | 79.9 | 75.0 | 74.1 | 77.0 | 57.4 |
| spambase | held-out | 4601 | 57 | 95.2 | 95.4 | 95.6 | 95.8 | 93.1 | 92.7 | 92.5 | 92.6 | 89.1 | 79.6 |

</details>
