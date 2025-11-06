# ===========================================
# model_train_v1_kmeans.py – Wine Clustering with KMeans + PCA
# ===========================================

import pandas as pd
import numpy as np
import os
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------------------------------------
# 1️⃣ Load Preprocessed Data
# ---------------------------------------------
data_path = os.path.join("features", "preprocessed.csv")
if not os.path.exists(data_path):
    raise FileNotFoundError(f"Preprocessed data not found at {data_path}")

df = pd.read_csv(data_path)
print(f"✅ Loaded preprocessed data: {df.shape}")

# ---------------------------------------------
# 2️⃣ Feature Matrix
# ---------------------------------------------
X = df.values  # all features (no target column)

# ---------------------------------------------
# 3️⃣ Scale Features (just to be safe)
# ---------------------------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("📏 Features scaled successfully.")

# ---------------------------------------------
# 4️⃣ Determine Optimal Number of Clusters (Elbow Method)
# ---------------------------------------------
inertia = []
K_range = range(2, 11)

print("🔍 Finding optimal number of clusters (Elbow Method)...")
for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X_scaled)
    inertia.append(kmeans.inertia_)

# Plot Elbow Curve
plt.figure(figsize=(7, 5))
plt.plot(K_range, inertia, 'bo-')
plt.title("Elbow Method for Optimal K")
plt.xlabel("Number of clusters (K)")
plt.ylabel("Inertia")
plt.grid(True)
plt.savefig("elbow_curve.png")
plt.close()
print("📊 Elbow curve saved as 'elbow_curve.png'")

# ---------------------------------------------
# 5️⃣ Train Final KMeans Model
# (Choose optimal K from elbow or fix K=3 for Wine dataset)
# ---------------------------------------------
optimal_k = 3
kmeans_final = KMeans(n_clusters=optimal_k, random_state=42)
y_pred = kmeans_final.fit_predict(X_scaled)

print(f"✅ KMeans trained with K={optimal_k}")

# ---------------------------------------------
# 6️⃣ Evaluate Clustering Quality
# ---------------------------------------------
sil_score = silhouette_score(X_scaled, y_pred)
print(f"🎯 Silhouette Score: {sil_score:.3f}")

# ---------------------------------------------
# 7️⃣ Dimensionality Reduction with PCA (2 Components)
# ---------------------------------------------
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)

pca_df = pd.DataFrame({
    'PC1': X_pca[:, 0],
    'PC2': X_pca[:, 1],
    'Cluster': y_pred
})

# ---------------------------------------------
# 8️⃣ Plot Cluster Visualization
# ---------------------------------------------
plt.figure(figsize=(8, 6))
sns.scatterplot(
    data=pca_df, x='PC1', y='PC2',
    hue='Cluster', palette='viridis', s=70
)
plt.title(f'Wine Clusters Visualization (K={optimal_k})')
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.legend()
plt.grid(True)
plt.savefig("cluster_plot.png")
plt.close()
print("📈 Cluster visualization saved as 'cluster_plot.png'")

# ---------------------------------------------
# 9️⃣ Save Model and Scaler
# ---------------------------------------------
os.makedirs("models", exist_ok=True)
joblib.dump(kmeans_final, os.path.join("models", "wine_kmeans_model.pkl"))
joblib.dump(scaler, os.path.join("models", "wine_scaler.pkl"))
joblib.dump(pca, os.path.join("models", "wine_pca.pkl"))

print("\n💾 Model, scaler, and PCA saved successfully in 'models/' folder.")

# ---------------------------------------------
# ✅ Final Message
# ---------------------------------------------
print("\n✅ Clustering completed successfully!")
print(f"   ➜ Elbow curve: elbow_curve.png")
print(f"   ➜ Cluster plot: cluster_plot.png")
print(f"   ➜ Silhouette Score: {sil_score:.3f}")
