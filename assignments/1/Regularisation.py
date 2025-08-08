import pandas as pd
import re
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))
from models.linear_regression.linear_regression import PolynomialRegression

data = pd.read_csv('../../data/external/regularisation.csv')

# Shuffle the data
data = data.sample(frac=1, random_state=42).reset_index(drop=True)

train_size = int(0.8 * len(data))
val_size = int(0.1 * len(data))
test_size = len(data) - train_size - val_size

train_data = data[:train_size]
val_data = data[train_size:train_size + val_size]
test_data = data[train_size + val_size:]

X_train = train_data.iloc[:, 0].values
y_train = train_data.iloc[:, 1].values
X_test = test_data.iloc[:, 0].values
y_test = test_data.iloc[:, 1].values

best_degree = None
best_mse = float('inf')
best_model = None

degrees = []
train_mses = []
test_mses = []
train_variances = []
test_variances = []
train_stds = []
test_stds = []

regularisation_type = 'L1'
for degree in range(1, 21):

    model = PolynomialRegression(degree=degree, learning_rate=0.01, epochs=1000, regularization_param=0, regularization_type=regularisation_type)

    
    model.fit(X_train, y_train)

    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    train_mse = model.mse(y_train, y_train_pred)
    test_mse = model.mse(y_test, y_test_pred)
    train_variance = model.variance(y_train, y_train_pred)
    test_variance = model.variance(y_test, y_test_pred)
    train_std = model.std_deviation(y_train, y_train_pred)
    test_std = model.std_deviation(y_test, y_test_pred)

    degrees.append(degree)
    train_mses.append(train_mse)
    test_mses.append(test_mse)
    train_variances.append(train_variance)
    test_variances.append(test_variance)
    train_stds.append(train_std)
    test_stds.append(test_std)

    if test_mse < best_mse:
        best_mse = test_mse
        best_degree = degree
        best_model = model


# Save the coefficients of the best model to a file
best_model.save_model(f'best_polynomial_regression_degree_{best_degree}.npy')
print(f"Best model saved with degree {best_degree} and test MSE {best_mse:.4f}")

#Took the following snippet from chatgpt to print them as a table in terminal
print("\nDegree | Train MSE | Test MSE | Train Variance | Test Variance | Train Std | Test Std")
for i in range(len(degrees)):
    print(f"{degrees[i]:6} | {train_mses[i]:9.4f} | {test_mses[i]:8.4f} | {train_variances[i]:14.4f} | {test_variances[i]:12.4f} | {train_stds[i]:8.4f} | {test_stds[i]:7.4f}")

print(f"\nThe degree that minimizes the error on the test set is {best_degree} with an MSE of {best_mse:.4f}.")
