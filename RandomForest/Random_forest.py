import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
from sklearn.tree import plot_tree
import matplotlib.pyplot as plt
df = pd.read_csv("RandomForest/college_student_placement_dataset.csv")
print(df.head())
print(df.info())
print(df.isnull().sum())

le = LabelEncoder()
df["Internship_Experience"] = le.fit_transform(df["Internship_Experience"])

X = df.drop(["College_ID", "Placement"], axis=1)
y = df["Placement"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42
)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

results = pd.DataFrame({
    "actual": y_test,
    "prediction": y_pred
})
print(results)
accuracy = accuracy_score(y_test, y_pred)
print(accuracy)
feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

print(feature_importance.sort_values(by="Importance", ascending=False))
plt.figure(figsize=(20, 10))

plot_tree(
    model.estimators_[0],
    feature_names=X.columns,
    class_names=["No", "Yes"],
    filled=True,
    rounded=True,
    fontsize=8
)

plt.show()
