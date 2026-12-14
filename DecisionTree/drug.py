import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder

import matplotlib.pyplot as plt
from sklearn.tree import plot_tree
print(os.getcwd())
df = pd.read_csv("DecisionTree/drug200.csv")
print(df.head())
print(df.info())
print(df.isnull().sum())
le = LabelEncoder()
df['Sex'] = le.fit_transform(df['Sex'])
df['BP'] = le.fit_transform(df['BP'])
df['Cholesterol'] = le.fit_transform(df['Cholesterol'])
df['Drug'] = le.fit_transform(df['Drug'])


X = df.drop('Drug', axis=1)
y = df['Drug']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)
model = DecisionTreeClassifier(
    max_depth=5,
    random_state=42
)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

results = (y_test, y_pred)
print(results)
feature_importance = pd.DataFrame({
    "feature": X.columns,
    "Importance": model.feature_importances_
})
importances = feature_importance.sort_values(
    by="Importance",
    ascending=False
)
print("Feature Importance")
print(importances)
plt.figure(figsize=(8, 6))

plot_tree(
    model,
    feature_names=X.columns,
    class_names=["drugA", "drugB", "drugC", "drugX", "drugY"],
    filled=True,
    rounded=True,
    fontsize=10
)

plt.show()
