import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
df = pd.read_csv("LogisticRegression/Social_Network_Ads.csv")
print(df.head())
print(df.isnull().sum())
print(df.info)
print(df.duplicated().sum())

le = LabelEncoder()
df["Gender"] = le.fit_transform(df["Gender"])

X = df.drop("Purchased", axis=1)
y = df["Purchased"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)
model = LogisticRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

result = pd.DataFrame({
    "actual": y_test,
    "prediction": y_pred
})
print(result)
accuracy = accuracy_score(y_test, y_pred)
print(accuracy)
