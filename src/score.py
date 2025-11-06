# ===========================================
# score.py — Predict Renewal using Trained Model (v3)
# ===========================================

import pandas as pd
import joblib
import os

# ---------------------------------------------
# 1️⃣ Load trained model & scaler
# ---------------------------------------------
MODEL_PATH = os.path.join("models", "renewal_model_v3_xgb.pkl")
SCALER_PATH = os.path.join("models", "scaler_v3.pkl")
TRAIN_FEATURES_PATH = os.path.join("features", "preprocessed.csv")

# Validate files
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"❌ Model not found at {MODEL_PATH}")
if not os.path.exists(SCALER_PATH):
    raise FileNotFoundError(f"❌ Scaler not found at {SCALER_PATH}")
if not os.path.exists(TRAIN_FEATURES_PATH):
    raise FileNotFoundError(f"❌ Feature reference not found at {TRAIN_FEATURES_PATH}")

# Load objects
model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

print("✅ Model & Scaler loaded successfully.")

# ---------------------------------------------
# 2️⃣ Example Input (single customer data)
# ---------------------------------------------
user_input = {
    "customer_age": 42,
    "policy_type": "Health",
    "premium_amount": 18000,
    "payment_frequency": "Quarterly",
    "previous_claims": 1,
    "late_payments": 0,
    "customer_tenure_years": 6,
    "interaction_score": 0.82,
    "loyalty_points": 1200,
    "region": "Urban"
}

input_df = pd.DataFrame([user_input])
print("\n📥 Raw Input:")
print(input_df)

# ---------------------------------------------
# 3️⃣ Preprocess — One-Hot Encode + Align Columns
# ---------------------------------------------
print("\n🔹 Preprocessing new input...")

# Load training feature structure
train_df = pd.read_csv(TRAIN_FEATURES_PATH)
train_columns = [c for c in train_df.columns if c != "renewed"]

# One-hot encode categorical columns
input_encoded = pd.get_dummies(input_df)

# Align new input with training columns (add missing columns as 0)
input_encoded = input_encoded.reindex(columns=train_columns, fill_value=0)

# Scale numerical values
input_scaled = scaler.transform(input_encoded)

# ---------------------------------------------
# 4️⃣ Predict Renewal Probability
# ---------------------------------------------
renewal_prob = model.predict_proba(input_scaled)[0][1]
renewal_pred = model.predict(input_scaled)[0]

# ---------------------------------------------
# 5️⃣ Display Result
# ---------------------------------------------
print("\n🧾 Customer Renewal Prediction:")
print(f"🔹 Renewal Probability: {renewal_prob:.3f}")
print(f"🔹 Prediction: {'✅ Likely to Renew' if renewal_pred == 1 else '⚠️ Unlikely to Renew'}")

# ---------------------------------------------
# 6️⃣ (Optional) Save Prediction for Records
# ---------------------------------------------
output_df = input_df.copy()
output_df["renewal_probability"] = renewal_prob
output_df["prediction"] = "Likely to Renew" if renewal_pred == 1 else "Unlikely to Renew"

os.makedirs("scored", exist_ok=True)
output_df.to_csv("scored/single_prediction.csv", index=False)

print("\n💾 Prediction saved to: scored/single_prediction.csv")
