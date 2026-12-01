"""Fit and evaluate simple linear regression on synthetic study data."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

HERE = Path(__file__).resolve().parent


def main():
    data = pd.read_csv(HERE / "dataset.csv")
    X = data[["study_hours"]]
    y = data["exam_score"]

    # Keep test observations separate from model training.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = LinearRegression().fit(X_train, y_train)
    predictions = model.predict(X_test)
    baseline = DummyRegressor(strategy="mean").fit(X_train, y_train)
    example = model.predict(pd.DataFrame({"study_hours": [6.0]}))[0]

    results = (
        "Simple Linear Regression | Synthetic study data\n"
        f"Training samples: {len(X_train)}\n"
        f"Test samples: {len(X_test)}\n"
        f"Slope: {model.coef_[0]:.4f}\n"
        f"Intercept: {model.intercept_:.4f}\n"
        f"Test MAE: {mean_absolute_error(y_test, predictions):.4f}\n"
        f"Test RMSE: {mean_squared_error(y_test, predictions) ** 0.5:.4f}\n"
        f"Test R-squared: {r2_score(y_test, predictions):.4f}\n"
        f"Baseline test MAE: {mean_absolute_error(y_test, baseline.predict(X_test)):.4f}\n"
        f"Example prediction (6 study hours): {example:.2f}\n"
    )
    print(results, end="")
    (HERE / "results.txt").write_text(results, encoding="utf-8")

    # Plot the fitted line and distinguish training from test observations.
    x_line = X.sort_values("study_hours")
    plt.scatter(X_train["study_hours"], y_train, label="Training data")
    plt.scatter(X_test["study_hours"], y_test, label="Test data", marker="x")
    plt.plot(x_line["study_hours"], model.predict(x_line), label="Fitted line")
    plt.xlabel("Study hours")
    plt.ylabel("Exam score (out of 100)")
    plt.title("Simple Linear Regression (Synthetic Data)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(HERE / "regression_plot.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
