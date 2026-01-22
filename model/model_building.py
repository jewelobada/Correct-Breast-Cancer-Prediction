import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
import joblib

# Load dataset
df = pd.read_csv("breast_cancer_data.csv")  # your CSV file
features = ["radius_mean", "texture_mean", "perimeter_mean", "area_mean", "smoothness_mean"]
X = df[features]
y = df["diagnosis"]

# Encode target
le = LabelEncoder()
y = le.fit_transform(y)  # Benign=0, Malignant=1

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Feature scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train model
model = LogisticRegression()
model.fit(X_train, y_train)

# Save model
joblib.dump(model, "model/breast_cancer_model.pkl")
joblib.dump(scaler, "model/scaler.pkl")  # save scaler too
