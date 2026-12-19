# Student Performance Prediction and Early-Warning System

Predicting students' final grades and flagging students at risk of failing, using machine learning on the **UCI Student Performance** dataset (1,044 records from math and Portuguese classes). The project goes beyond accuracy with **explainability (SHAP)**, **statistical testing** and a **fairness audit**.

> Course project · EE482 Engineering Applications of AI · King Abdulaziz University

## Highlights
- **Final-grade regression:** an MLP reached **R² = 0.86** (RMSE 1.43 on a 0-20 scale) on the held-out test set
- **Fail/pass classification:** **AUC = 0.95**. With a tuned decision threshold, the model caught **32 of 33** failing students in the test set
- **No data leakage:** students who appear in both subjects are kept in the same split (group-aware train/validation/test split)
- **Explainable:** SHAP shows which factors drive each prediction
- **Early warning:** compares predictions made at the start of the year, after the first period, and with all grades
- **Fair:** checks whether the warning system performs equally across sex, school and urban/rural address
- **Cost-sensitive:** chooses the alert threshold assuming a missed failing student costs 3x a false alarm

## Methods
- **Part A:** exploratory analysis, preprocessing (one-hot encoding, scaling), Linear/Ridge regression, logistic regression, KNN, MLP and K-means, tuned with 5-fold grouped cross-validation, one final test, threshold and error analysis
- **Part B:** SHAP explanations, early-warning scenarios, nested SHAP feature selection, gradient boosting comparison, corrected resampled t-tests with Holm correction, cluster-bootstrap confidence intervals, fairness audit and cost-sensitive thresholds

## Test-set results
| Regression (final grade) | RMSE | R² |
|---|---|---|
| Baseline (mean) | 3.87 | -0.01 |
| Linear regression | 1.51 | 0.85 |
| Ridge | 1.51 | 0.85 |
| KNN | 1.66 | 0.82 |
| **MLP** | **1.43** | **0.86** |

| Classification (fail = grade < 10) | F1 | AUC |
|---|---|---|
| Logistic regression | 0.76 | 0.95 |
| KNN | 0.72 | 0.92 |
| **MLP** | **0.75** | **0.95** |

## Run it
Open `student_performance.ipynb` in Google Colab and choose **Runtime → Run all** (CPU is enough, about 2-4 minutes). The notebook downloads the dataset from UCI automatically. All randomness uses `SEED = 42`, so the results are reproducible.

**Tools:** Python, pandas, scikit-learn, SHAP, SciPy, Matplotlib

## Author
**Abdulaziz AlQassab** · [LinkedIn](https://www.linkedin.com/in/abdulaziz-alqassab-16963a32b)
