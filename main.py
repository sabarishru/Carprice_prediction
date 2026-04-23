import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

data = pd.read_csv("car data.csv")

data = data.dropna()

if "Car_Name" in data.columns:
    data = data.drop("Car_Name", axis=1)

target = "Selling_Price"

X = data.drop(target, axis=1)
y = data[target]

X = pd.get_dummies(X)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestRegressor()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("MAE:", mean_absolute_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

sample = X.iloc[0:1]
print("Predicted Price:", model.predict(sample)[0])