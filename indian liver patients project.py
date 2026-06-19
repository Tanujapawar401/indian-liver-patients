import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
df = pd.read_csv("indian_liver_patient.csv")

# Handle missing values
imputer = SimpleImputer(strategy="mean")
df["Albumin_and_Globulin_Ratio"] = imputer.fit_transform(
    df[["Albumin_and_Globulin_Ratio"]]
)

# Convert Gender to numeric
encoder = LabelEncoder()
df["Gender"] = encoder.fit_transform(df["Gender"])

# Features and Target
X = df.drop("Dataset", axis=1)
y = df["Dataset"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", round(accuracy * 100, 2), "%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
