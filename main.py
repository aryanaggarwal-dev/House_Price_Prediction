import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import matplotlib.pyplot as plt

data = pd.read_csv("data.csv")

print("Dataset Preview:\n", data.head())


X = data[['Size', 'Rooms', 'Location']]
y = data['Price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = LinearRegression()
model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("\nPredictions:", predictions)

score = r2_score(y_test, predictions)
print("Accuracy (R2 Score):", score)

plt.scatter(y_test, predictions)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted")
plt.show()

size = float(input("\nEnter house size: "))
rooms = int(input("Enter number of rooms: "))
location = int(input("Enter location (1-3): "))

result = model.predict([[size, rooms, location]])
print("Predicted House Price:", result[0])