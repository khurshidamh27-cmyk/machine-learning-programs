# 01 — Simple Linear Regression

## Objective

Implement and evaluate a supervised machine learning model that predicts an exam score from the number of study hours. This is an introductory, reproducible experiment rather than a real-world forecasting study.

## Algorithm

Simple linear regression fits a straight line by minimizing the sum of squared errors on training data.

```text
Predicted score = intercept + slope × study hours
```

- **Input (X):** study hours.
- **Target (y):** exam score out of 100.
- **Slope:** change in predicted score for one additional study hour.
- **Intercept:** predicted score at zero hours; this is outside the observed dataset range and should not be interpreted literally.

## Dataset

The included [dataset.csv](dataset.csv) contains 30 manually constructed synthetic observations, not actual student records. Study hours range from 1 to 10. The scores were designed to illustrate a roughly linear relationship with variation.

## Methodology

1. Load the CSV with Pandas.
2. Separate the feature and target.
3. Split into 80% training (24 observations) and 20% testing (6 observations), using random_state=42.
4. Train scikit-learn's LinearRegression on the training set only.
5. Compare test predictions with observed scores and a mean-prediction baseline.
6. Save evaluation metrics and a scatter plot with the fitted regression line.

## Experimental results

| Metric | Value |
|---|---:|
| Mean absolute error (MAE) | 1.4395 |
| Root mean squared error (RMSE) | 1.8802 |
| R-squared | 0.9878 |
| Baseline MAE | 14.0556 |

MAE measures average absolute prediction error in score points. RMSE gives greater weight to large errors. R-squared describes fit relative to predicting the mean of the test targets; it is not classification accuracy. On this split, the fitted model outperformed the training-mean baseline.

The fitted line predicts a score of approximately 64.76 for six hours. These numbers describe only this synthetic experiment. They do not establish a causal effect of studying or reliable performance on real student data.

## How to run

Use Python 3.11 or later (Python 3.11–3.14 recommended for the pinned dependencies). In a terminal, navigate to this folder and run:

```bash
python -m pip install -r requirements.txt
python linear_regression.py
```

The program prints the results and generates results.txt and regression_plot.png in this folder. The plot is generated locally, not stored as a binary file in the repository.

## Limitations and next experiments

- The dataset is small and synthetic, with a deliberately strong linear relationship.
- Six test samples are insufficient for strong generalization claims.
- Only one feature and one train/test split are evaluated.
- Future work: use a suitable real dataset, inspect residuals, run cross-validation, and compare alternative models.

## Files

| File | Purpose |
|---|---|
| linear_regression.py | Training, evaluation and plotting |
| dataset.csv | Synthetic input data |
| requirements.txt | Pinned Python dependencies |
| results.txt | Output from an executed experiment |
| README.md | Methodology, interpretation and limitations |
