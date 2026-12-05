
import pandas as pd

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler

# 1. Load dataset
diabetes = load_diabetes()

X = diabetes.data
y = diabetes.target

# 2. Convert target into two classes
# 0 = Lower disease progression
# 1 = Higher disease progression
y = (y > y.mean()).astype(int)

# 3. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 4. Scale the data
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 5. Create Random Forest model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# 6. Train model
model.fit(X_train, y_train)

# 7. Make predictions
predictions = model.predict(X_test)

# 8. Evaluate model
accuracy = accuracy_score(y_test, predictions)

print("Diabetes Prediction Model")
print("-------------------------")
print("Accuracy:", accuracy)
print("\nClassification Report:")
print(classification_report(y_test, predictions))

# 9. Predict one sample
sample = X_test[0].reshape(1, -1)

result = model.predict(sample)

if result[0] == 1:
    print("Prediction: Higher disease progression group")
else:
    print("Prediction: Lower disease progression group")
