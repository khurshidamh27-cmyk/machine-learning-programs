# Linear Regression using Gradient Descent

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

# Load dataset
data = load_diabetes()

# Select BMI as the input feature
X = data.data[:, 2].reshape(-1, 1)
y = data.target

# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Feature scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train).ravel()
X_test = scaler.transform(X_test).ravel()

# Initialize parameters
m = 0.0
b = 0.0
lr = 0.01
n = len(X_train)
iterations = 1000

loss_history = []

# Gradient Descent
for i in range(iterations):

    y_pred = m * X_train + b

    loss = np.mean((y_train - y_pred) ** 2)
    loss_history.append(loss)

    dm = (-2 / n) * np.sum(X_train * (y_train - y_pred))
    db = (-2 / n) * np.sum(y_train - y_pred)

    m -= lr * dm
    b -= lr * db

# Predict test data
y_pred = m * X_test + b

# Model evaluation
print("Linear Regression using Gradient Descent")
print("Slope:", m)
print("Intercept:", b)
print("MSE:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# Regression graph
plt.scatter(X_test, y_test, label="Actual Data")
plt.plot(X_test, y_pred, color="red", label="Regression Line")

plt.xlabel("Standardized BMI")
plt.ylabel("Disease Progression")
plt.title("Linear Regression using Gradient Descent")
plt.legend()
plt.savefig("gradient_descent_plot.png")
plt.show()

# Loss convergence graph
plt.plot(loss_history)
plt.xlabel("Iterations")
plt.ylabel("Mean Squared Error")
plt.title("Gradient Descent Loss Convergence")
plt.savefig("loss_convergence.png")
plt.show()
