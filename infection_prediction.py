
# 1. Import Libraries
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.metrics import confusion_matrix

# 2. Load Dataset
df = pd.read_csv("data.csv")

print("First 5 Rows:")
print(df.head())

print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

# 3. Separate Input and Output
X = df[['age', 'sex', 'employment']]
y = df['infected']

print("\nTarget Distribution:")
print(y.value_counts())

# 4. Preprocessing
numerical_columns = ['age']
categorical_columns = ['sex', 'employment']

preprocessor = ColumnTransformer([
    ('num', SimpleImputer(strategy='median'),
     numerical_columns),

    ('cat', Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore'))
    ]), categorical_columns)
])

# 5. Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)

# 6. Create Logistic Regression Model
model = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(max_iter=1000))
])

# 7. Train Model
model.fit(X_train, y_train)

print("\nModel Training Completed!")

# 8. Make Predictions
y_pred = model.predict(X_test)

print("\nPredictions:")
print(y_pred)

# 9. Evaluate Model
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy * 100, "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

# 10. Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

# 11. Predict New Data
new_person = pd.DataFrame({
    'age': [30],
    'sex': ['m'],
    'employment': ['employed']
})

prediction = model.predict(new_person)

print("\nNew Person Prediction:")

if prediction[0] == 1:
    print("Infected")
else:
    print("Not Infected")
