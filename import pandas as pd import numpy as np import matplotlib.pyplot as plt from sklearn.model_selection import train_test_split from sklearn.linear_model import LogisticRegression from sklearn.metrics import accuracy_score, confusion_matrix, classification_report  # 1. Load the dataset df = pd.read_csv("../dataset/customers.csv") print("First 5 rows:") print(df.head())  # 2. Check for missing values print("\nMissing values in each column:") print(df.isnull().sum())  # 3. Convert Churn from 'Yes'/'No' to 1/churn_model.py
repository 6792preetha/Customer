import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# 1. Load data
data = pd.read_csv("../dataset/customers.csv")
print(data.head())

# 2. Check missing values
print(data.isnull().sum())

# 3. Change Yes/No to 1/0
data["Churn"] = data["Churn"].map({"Yes": 1, "No": 0})

# 4. Choose inputs (X) and output (y)
X = data[["Customer Age", "Monthly Charges", "Tenure", "Customer Support Calls"]]
y = data["Churn"]

# 5. Plot churn count
data["Churn"].value_counts().plot(kind="bar")
plt.title("Churn Count (0 = No, 1 = Yes)")
plt.show()

# 6. Plot tenure
data["Tenure"].plot(kind="hist", bins=6)
plt.title("Tenure")
plt.show()

# 7. Plot monthly charges
data["Monthly Charges"].plot(kind="hist", bins=6)
plt.title("Monthly Charges")
plt.show()

# 8. Split into train and test data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 9. Train the model
model = LogisticRegression()
model.fit(X_train, y_train)

# 10. Test the model
predictions = model.predict(X_test)
print("Predictions:", predictions)
print("Actual:     ", y_test.values)

# 11. Check how good the model is
print("Accuracy:", accuracy_score(y_test, predictions))
print("Confusion Matrix:\n", confusion_matrix(y_test, predictions))
print("Classification Report:\n", classification_report(y_test, predictions))

# 12. Predict for one new customer
age = float(input("Age: "))
charges = float(input("Monthly Charges: "))
tenure = float(input("Tenure: "))
calls = float(input("Support Calls: "))

new_data = [[age, charges, tenure, calls]]
result = model.predict(new_data)

if result[0] == 1:
    print("Customer may LEAVE")
else:
    print("Customer may STAY")
  
