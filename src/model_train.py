# ===========================================
# model_train.py – Train Renewal Prediction Model
# ===========================================

import pandas as pd
import os
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

# ---------------------------------------------
# 1️⃣ Load preprocessed data
# ---------------------------------------------
data_path = os.path.join("features", "preprocessed.csv")

if not os.path.exists(data_path):
    raise FileNotFoundError(f"Preprocessed data not found at {data_path}")

df = pd.read_csv(data_path)
print(f"✅ Loaded preprocessed data with shape: {df.shape}")

# ---------------------------------------------
# 2️⃣ Define features and target
# ---------------------------------------------
target_col = "renewed"
X = df.drop(columns=[target_col])
y = df[target_col]

# ---------------------------------------------
# 3️⃣ Split into training and testing data
# ---------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------------------------------------
# 4️⃣ Standardize features
# ---------------------------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------------------------------------------
# 5️⃣ Initialize and train the model
# ---------------------------------------------
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    random_state=42,
    class_weight="balanced"
)

model.fit(X_train_scaled, y_train)
print("✅ Model training completed successfully!")

# ---------------------------------------------
# 6️⃣ Evaluate model
# ---------------------------------------------
y_pred = model.predict(X_test_scaled)

print("\n🎯 Model Performance:")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print("\n📊 Classification Report:\n", classification_report(y_test, y_pred))
print("\n🧩 Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# ---------------------------------------------
# 7️⃣ Save model and scaler
# ---------------------------------------------
os.makedirs("models", exist_ok=True)
joblib.dump(model, os.path.join("models", "renewal_model.pkl"))
joblib.dump(scaler, os.path.join("models", "scaler.pkl"))

print("\n💾 Model and scaler saved in 'models/' folder successfully!")
