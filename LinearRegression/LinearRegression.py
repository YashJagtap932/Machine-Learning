import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
oil_sales = pd.read_csv('oil_sales_assignment_dataset.csv')
print(oil_sales.head())
print('\nDataset Information')
print(oil_sales.info())
print('\nMissing Values')
print(oil_sales.isnull().sum())
oil_sales = pd.get_dummies(oil_sales, drop_first=True)
X = oil_sales.drop('value_sales', axis=1)
y = oil_sales['value_sales']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
coefficients = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": model.coef_
})
print('\nintercept')
print(model.intercept_)
print('\coefficient')
print(coefficients)
# Evaluation
print("\nModel Evaluation")

print("R2 Score:", r2_score(y_test, y_pred))
print("MAE:", mean_absolute_error(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))

results = pd.DataFrame({
    "Actual": y_test,
    "Predicted": y_pred
})
print('\nActual vs Predicted')
print(results.head())

plt.figure(figsize=(8, 6))

plt.scatter(y_test, y_pred)

plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("Actual vs Predicted Value Sales")

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    color="red"
)

plt.show()
