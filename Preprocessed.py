# ===========================================
# train.py – Preprocessing for Wine Clustering
# ===========================================

import pandas as pd
import os
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------
# 1️⃣ Define dataset path
# ---------------------------------------------
data_path = os.path.join("wine-clustering.csv")

if not os.path.exists(data_path):
    raise FileNotFoundError(f"Dataset not found at {data_path}")

# ---------------------------------------------
# 2️⃣ Load dataset
# ---------------------------------------------
df = pd.read_csv(data_path)
print("✅ Dataset Loaded Successfully")
print(f"Shape before cleaning: {df.shape}")

# ---------------------------------------------
# 3️⃣ Drop null or missing values
# ---------------------------------------------
df = df.dropna()
print(f"✅ Null values dropped. Shape after cleaning: {df.shape}")

# ---------------------------------------------
# 4️⃣ Drop unwanted or irrelevant columns
# (if any future ID or redundant columns exist)
# ---------------------------------------------
unwanted_cols = []  # none for this dataset
for col in unwanted_cols:
    if col in df.columns:
        df = df.drop(col, axis=1)
        print(f"🗑️ Dropped column: {col}")

# ---------------------------------------------
# 5️⃣ Standardize numerical columns
# ---------------------------------------------
scaler = StandardScaler()
scaled_data = scaler.fit_transform(df)
scaled_df = pd.DataFrame(scaled_data, columns=df.columns)
print("📏 Data standardized successfully")

# ---------------------------------------------
# 6️⃣ Save preprocessed dataset
# ---------------------------------------------
os.makedirs("features", exist_ok=True)
preprocessed_path = os.path.join("features", "preprocessed.csv")
scaled_df.to_csv(preprocessed_path, index=False)
print(f"✅ Preprocessed data saved at: {preprocessed_path}")

# ---------------------------------------------
# 7️⃣ Split data into train and test sets (80:20)
# ---------------------------------------------
from sklearn.model_selection import train_test_split

X_train, X_test = train_test_split(scaled_df, test_size=0.2, random_state=10)

# Save splits
train_path = os.path.join("scored", "train.csv")
test_path = os.path.join("scored", "test.csv")
os.makedirs("scored", exist_ok=True)

X_train.to_csv(train_path, index=False)
X_test.to_csv(test_path, index=False)

print(f"✅ Train and test datasets saved at:\n   {train_path}\n   {test_path}")

# ---------------------------------------------
# ✅ Final message
# ---------------------------------------------
print("\n🎯 Preprocessing completed successfully!")
