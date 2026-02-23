"""
Case Study 02 - Phase 1 & 2
Task 1.1: Data Generation + SHA-256 Anonymization
Task 1.2: Feature Engineering (Velocity, Geospatial Jump)
Task 2.1: Temporal Analysis
Task 2.2: Outlier Detection via K-Means + PCA
"""
import pandas as pd
import numpy as np
import hashlib
import os
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from scipy.stats import zscore
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta

np.random.seed(42)
os.makedirs("data", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

N_TRANS = 12000
FRAUD_RATE = 0.035   # 3.5% fraud

print("Generating banking transaction dataset...")

# ──────────────────────────────────────────────
# 1. Raw Transaction Log
# ──────────────────────────────────────────────
merchant_cats = {
    "Grocery":     0.25,
    "Electronics": 0.10,
    "Restaurant":  0.20,
    "Gas Station": 0.12,
    "Online Shop": 0.18,
    "Pharmacy":    0.08,
    "Luxury":      0.03,
    "ATM":         0.04,
}
merchants    = list(merchant_cats.keys())
merch_probs  = list(merchant_cats.values())

account_ids  = [f"ACC{str(i).zfill(5)}" for i in range(1, 1001)]
base_time    = datetime(2024, 1, 1)

rows = []
for i in range(N_TRANS):
    is_fraud = np.random.rand() < FRAUD_RATE
    acct     = np.random.choice(account_ids)

    # Time: fraud skews to late night
    if is_fraud:
        hour = int(np.random.choice(range(0, 6), p=[0.25, 0.15, 0.15, 0.20, 0.15, 0.10]))
    else:
        hour = int(np.abs(np.random.normal(12, 5)) % 24)

    dt = base_time + timedelta(
        days=np.random.randint(0, 365),
        hours=hour,
        minutes=np.random.randint(0, 60),
        seconds=np.random.randint(0, 60)
    )

    # Amount: fraud tends higher
    if is_fraud:
        amount = round(np.random.exponential(500) + 200, 2)
    else:
        amount = round(np.abs(np.random.normal(120, 80)), 2)

    merchant  = np.random.choice(merchants, p=merch_probs)
    lat       = round(np.random.uniform(8.0, 28.0), 4)   # India lat range
    lon       = round(np.random.uniform(68.0, 90.0), 4)  # India lon range

    rows.append({
        "transaction_id": f"TXN{str(i).zfill(6)}",
        "account_number": acct,
        "timestamp":      dt,
        "amount":         amount,
        "merchant_cat":   merchant,
        "latitude":       lat,
        "longitude":      lon,
        "is_fraud":       int(is_fraud)
    })

df = pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)

# ──────────────────────────────────────────────
# Task 1.1 – SHA-256 hashing of account numbers
# ──────────────────────────────────────────────
def sha256(val):
    return hashlib.sha256(str(val).encode()).hexdigest()[:16]   # first 16 chars for readability

df["account_hash"] = df["account_number"].apply(sha256)
df.drop(columns=["account_number"], inplace=True)   # remove PII

df.to_csv("data/anonymized_transactions.csv", index=False)
print(f"[✓] Anonymized dataset: {len(df):,} rows  | Fraud: {df['is_fraud'].sum()} ({df['is_fraud'].mean()*100:.1f}%)")

# ──────────────────────────────────────────────
# Task 1.2 – Velocity & Geospatial Jump Features
# ──────────────────────────────────────────────
df["timestamp"] = pd.to_datetime(df["timestamp"])
df.sort_values(["account_hash", "timestamp"], inplace=True)
df.reset_index(drop=True, inplace=True)

# Velocity: transactions per 1-hour window per account
df["hour_bucket"] = df["timestamp"].dt.floor("1H")
hourly_vol = df.groupby(["account_hash", "hour_bucket"]).size().reset_index(name="velocity_1h")
df = df.merge(hourly_vol, on=["account_hash", "hour_bucket"], how="left")

# Geospatial Jump: haversine distance from previous transaction
def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlam = np.radians(lon2 - lon1)
    a = np.sin(dphi/2)**2 + np.cos(phi1)*np.cos(phi2)*np.sin(dlam/2)**2
    return 2 * R * np.arctan2(np.sqrt(a), np.sqrt(1-a))

df["prev_lat"] = df.groupby("account_hash")["latitude"].shift(1)
df["prev_lon"] = df.groupby("account_hash")["longitude"].shift(1)
df["geo_jump_km"] = df.apply(
    lambda r: haversine_km(r["prev_lat"], r["prev_lon"], r["latitude"], r["longitude"])
    if not pd.isna(r["prev_lat"]) else 0.0, axis=1
)

# Time since last transaction (seconds)
df["time_delta_s"] = df.groupby("account_hash")["timestamp"].diff().dt.total_seconds().fillna(0)

# Impossible travel: > 500 km in < 30 min
df["impossible_travel"] = ((df["geo_jump_km"] > 500) & (df["time_delta_s"] < 1800)).astype(int)

# Amount Z-score per account
df["amount_zscore"] = df.groupby("account_hash")["amount"].transform(zscore).fillna(0)

# Merchant encoding
df["merchant_enc"] = pd.Categorical(df["merchant_cat"]).codes
df["hour"]         = df["timestamp"].dt.hour
df["day_of_week"]  = df["timestamp"].dt.dayofweek

df.to_csv("data/feature_matrix.csv", index=False)
print(f"[✓] Feature matrix saved | {df.shape[1]} columns")

# ──────────────────────────────────────────────
# Task 2.1 – Temporal Spiking Analysis
# ──────────────────────────────────────────────
print("\n[TASK 2.1] Temporal Spiking Analysis")
hour_pivot = df.groupby(["hour", "is_fraud"]).size().unstack(fill_value=0)
hour_pivot.columns = ["Legitimate", "Fraud"]

fig, ax = plt.subplots(figsize=(12, 5))
hour_pivot["Legitimate"].plot(ax=ax, color="#3498db", label="Legitimate", linewidth=2, marker="o")
hour_pivot["Fraud"].plot(ax=ax, color="#e74c3c", label="Fraud", linewidth=2, marker="s")
ax.fill_between(hour_pivot.index, hour_pivot["Fraud"], alpha=0.3, color="#e74c3c")
ax.set_title("Transaction Volume by Hour – Midnight Burst Detection", fontsize=13, fontweight="bold")
ax.set_xlabel("Hour of Day (24H)")
ax.set_ylabel("# Transactions")
ax.legend()
ax.axvspan(0, 5, alpha=0.08, color="red", label="High-Risk Zone")
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/cs02_temporal_spike.png", dpi=150, bbox_inches="tight")
plt.close()
print("[✓] Temporal spike chart saved")

# Time-Series Heatmap
hour_day = df.groupby(["day_of_week", "hour"]).size().unstack(fill_value=0)
fig, ax = plt.subplots(figsize=(14, 4))
day_labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
sns.heatmap(hour_day, cmap="YlOrRd", ax=ax, cbar_kws={"label": "# Transactions"})
ax.set_yticklabels(day_labels, rotation=0)
ax.set_title("Transaction Volume Heatmap (Day × Hour)", fontsize=13)
ax.set_xlabel("Hour")
ax.set_ylabel("Day of Week")
plt.tight_layout()
plt.savefig("outputs/cs02_time_heatmap.png", dpi=150, bbox_inches="tight")
plt.close()
print("[✓] Time-series heatmap saved")

# ──────────────────────────────────────────────
# Task 2.2 – K-Means Clustering + PCA Plot
# ──────────────────────────────────────────────
print("\n[TASK 2.2] K-Means Clustering + PCA")
feat_cols = ["amount", "velocity_1h", "geo_jump_km", "time_delta_s",
             "amount_zscore", "hour", "day_of_week", "merchant_enc"]

X_cluster = df[feat_cols].fillna(0).values
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_cluster)

# K-Means with k=3
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df["cluster"] = kmeans.fit_predict(X_scaled)

# PCA to 2D
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
df["pca_x"] = X_pca[:, 0]
df["pca_y"] = X_pca[:, 1]
print(f"PCA variance explained: {pca.explained_variance_ratio_.sum()*100:.1f}%")

# Plot
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
colors_cluster = ["#3498db", "#2ecc71", "#e74c3c"]
for c in range(3):
    mask = df["cluster"] == c
    axes[0].scatter(df.loc[mask, "pca_x"], df.loc[mask, "pca_y"],
                    alpha=0.35, s=15, color=colors_cluster[c], label=f"Cluster {c}")
axes[0].set_title("K-Means Clusters (PCA 2D Projection)")
axes[0].set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
axes[0].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
axes[0].legend()

for flag, color, label in zip([0, 1], ["#3498db", "#e74c3c"], ["Legitimate", "Fraud"]):
    mask = df["is_fraud"] == flag
    axes[1].scatter(df.loc[mask, "pca_x"], df.loc[mask, "pca_y"],
                    alpha=0.35, s=15, color=color, label=label)
axes[1].set_title("True Fraud Labels (PCA 2D Projection)")
axes[1].set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
axes[1].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
axes[1].legend()

plt.suptitle("PCA Cluster Plot – Fraud Outlier Isolation", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/cs02_pca_clusters.png", dpi=150, bbox_inches="tight")
plt.close()
print("[✓] PCA cluster plot saved")

df.to_csv("data/feature_matrix.csv", index=False)
print("\n[✓] Phase 1 & 2 complete – feature_matrix.csv updated with clusters")
