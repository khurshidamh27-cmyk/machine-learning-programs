# Logistic Regression – Binary Classification

## Objective

Implement Logistic Regression for binary classification
and evaluate its classification performance.

## Dataset

Scikit-learn Iris Dataset

- Total samples: 150
- Input features: 4
- Target classes: 2 (after binary conversion)
- Class 0: Non-Setosa
- Class 1: Setosa

## Methodology

1. Load the Iris dataset.
2. Convert multiclass labels into binary labels.
3. Split the dataset into training and testing sets.
4. Train the Logistic Regression model.
5. Predict the test samples.
6. Evaluate accuracy and confusion matrix.
7. Visualize classification performance.

## Technologies

- Python
- Scikit-learn
- Matplotlib

## Results

| Metric | Value |
|---|---|
| Training samples | 105 |
| Testing samples | 45 |
| Accuracy | 100% |
| Incorrect predictions | 0 |

## Limitations

The Iris dataset is small, and Setosa is easily
distinguishable from the other classes.

Perfect accuracy on this test split does not guarantee
perfect performance on other datasets.

## Future Improvements

- Apply cross-validation.
- Compare with other classification algorithms.
- Evaluate precision, recall and F1-score.
- Experiment with more complex datasets.

## Execution

pip install scikit-learn matplotlib

python logistic_regression.py
