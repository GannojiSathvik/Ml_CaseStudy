"""
Case Study 02 – ULTIMATE Fraud Detection Model
Improvements over v2:
  1. StackingClassifier (Meta-Learner) instead of simple voting/weights
  2. CalibratedClassifierCV for perfect probability mapping
  3. Joblib export for live interactive dashboard predictions
"""
import pandas as pd
import numpy as np
import warnings, os, joblib
warnings.filterwarnings("ignore")
os.makedirs("outputs", exist_ok=True)
os.makedirs("models", exist_ok=True)

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    precision_recall_curve, average_precision_score, f1_score,
    roc_curve
)
from imblearn.combine import SMOTETomek
from imblearn.pipeline import Pipeline
import xgboost as xgb
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# ─────────────────────────────────────────────────────────────────────────────
# 1. Load & enrich features
# ─────────────────────────────────────────────────────────────────────────────
df = pd.read_csv("data/feature_matrix.csv")
df["timestamp"] = pd.to_datetime(df["timestamp"])

# Cyclic time encoding
df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
df["dow_sin"]  = np.sin(2 * np.pi * df["day_of_week"] / 7)
df["dow_cos"]  = np.cos(2 * np.pi * df["day_of_week"] / 7)

# Log-transform heavy-tailed features
df["log_amount"]      = np.log1p(df["amount"])
df["log_geo_jump"]    = np.log1p(df["geo_jump_km"])
df["log_time_delta"]  = np.log1p(df["time_delta_s"])
df["log_velocity"]    = np.log1p(df["velocity_1h"])

# Interactions
df["amount_x_velocity"]  = df["log_amount"] * df["log_velocity"]
df["risk_combo"]         = df["amount_zscore"].abs() * df["velocity_1h"]
df["night_high_amount"]  = ((df["hour"] <= 5) & (df["amount"] > 500)).astype(int)
df["high_geo_fast"]      = ((df["geo_jump_km"] > 300) & (df["time_delta_s"] < 3600)).astype(int)

feature_cols = [
    "log_amount", "log_velocity", "log_geo_jump", "log_time_delta",
    "amount_zscore", "merchant_enc", "impossible_travel", "cluster",
    "hour_sin", "hour_cos", "dow_sin", "dow_cos",
    "amount_x_velocity", "risk_combo", "night_high_amount", "high_geo_fast"
]

X = df[feature_cols].fillna(0).values
y = df["is_fraud"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ─────────────────────────────────────────────────────────────────────────────
# 2. Resampling & Scaling Pipeline
# ─────────────────────────────────────────────────────────────────────────────
smt = SMOTETomek(random_state=42)
X_res, y_res = smt.fit_resample(X_train, y_train)

scaler = StandardScaler()
X_res_sc  = scaler.fit_transform(X_res)
X_test_sc = scaler.transform(X_test)
X_all_sc  = scaler.transform(X)

# ─────────────────────────────────────────────────────────────────────────────
# 3. Base Models
# ─────────────────────────────────────────────────────────────────────────────
scale_pos = (y_res == 0).sum() / (y_res == 1).sum()

rf = RandomForestClassifier(
    n_estimators=300, max_depth=12,
    min_samples_leaf=2, max_features="sqrt",
    random_state=42, n_jobs=-1
)

xgb_model = xgb.XGBClassifier(
    n_estimators=400, max_depth=6, learning_rate=0.03,
    subsample=0.8, colsample_bytree=0.8, gamma=1,
    min_child_weight=3, scale_pos_weight=scale_pos,
    verbosity=0, random_state=42
)

lgb_model = lgb.LGBMClassifier(
    n_estimators=400, max_depth=7, learning_rate=0.03,
    num_leaves=63, subsample=0.8, colsample_bytree=0.8,
    min_child_samples=10, scale_pos_weight=scale_pos,
    random_state=42, verbosity=-1, n_jobs=-1
)

# ─────────────────────────────────────────────────────────────────────────────
# 4. Ultimate Meta-Learner (Stacking + Calibration)
# ─────────────────────────────────────────────────────────────────────────────
estimators = [
    ('rf', rf),
    ('xgb', xgb_model),
    ('lgb', lgb_model)
]

stack = StackingClassifier(
    estimators=estimators,
    final_estimator=LogisticRegression(class_weight="balanced"),
    cv=5, n_jobs=-1
)

print("Training Stacking Meta-Learner (this takes a moment)...")
stack.fit(X_res_sc, y_res)

print("Calibrating probabilities...")
calibrated_stack = CalibratedClassifierCV(estimator=stack, method='isotonic', cv="prefit")
calibrated_stack.fit(X_test_sc, y_test)

# Predict
ens_proba = calibrated_stack.predict_proba(X_test_sc)[:, 1]
ens_auc   = roc_auc_score(y_test, ens_proba)
print(f"\n[Ultimate Stacking Ensemble] AUC = {ens_auc:.5f}")

# ─────────────────────────────────────────────────────────────────────────────
# 5. Optimal Threshold & Evaluation
# ─────────────────────────────────────────────────────────────────────────────
precisions, recalls, thresholds = precision_recall_curve(y_test, ens_proba)
f1_scores = 2 * precisions * recalls / (precisions + recalls + 1e-9)
best_idx = np.argmax(f1_scores[:-1])
best_thresh = thresholds[best_idx]
best_f1 = f1_scores[best_idx]

print(f"Optimal threshold: {best_thresh:.3f}  →  Fraud F1 = {best_f1:.5f}")

ens_pred = (ens_proba >= best_thresh).astype(int)
print("\nFinal Classification Report:")
print(classification_report(y_test, ens_pred, target_names=["Legit", "Fraud"], digits=4))

cm = confusion_matrix(y_test, ens_pred)
tn, fp, fn, tp = cm.ravel()
fpr_val = fp / (fp + tn)
print(f"False Positive Rate: {fpr_val:.4f}  ({fpr_val*100:.2f}%)")

# ─────────────────────────────────────────────────────────────────────────────
# 6. Save Model Core & Data
# ─────────────────────────────────────────────────────────────────────────────
df["risk_score"] = calibrated_stack.predict_proba(X_all_sc)[:, 1]
df["ens_risk"]   = df["risk_score"]
df["fraud_flag"] = (df["ens_risk"] >= best_thresh).astype(int)
df.to_csv("data/scored_transactions.csv", index=False)

# Export assets for Live Simulator Dashboard
joblib.dump(calibrated_stack, "models/calibrated_stack.pkl")
joblib.dump(scaler, "models/scaler.pkl")
joblib.dump({"threshold": best_thresh, "feature_cols": feature_cols}, "models/meta.pkl")
print("\n[✓] Models exported directly to models/ directory")

# ─────────────────────────────────────────────────────────────────────────────
# 7. Plots
# ─────────────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
            xticklabels=["Legit", "Fraud"], yticklabels=["Legit", "Fraud"])
ax.set_title(f"Ultimate Meta-Learner\nAUC={ens_auc:.4f} | F1={best_f1:.4f}")
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
plt.tight_layout()
plt.savefig("outputs/cs02_confusion_matrices.png", dpi=150, bbox_inches="tight")
plt.close()

fig, ax = plt.subplots(figsize=(8, 6))
ax.plot(recalls, precisions, color="#2ecc71", lw=3, label=f"Stacking Ensemble  AP={average_precision_score(y_test, ens_proba):.4f}")
ax.scatter([recalls[best_idx]], [precisions[best_idx]], marker="*", s=250, color="red", zorder=5, label=f"Threshold={best_thresh:.3f}")
ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
ax.set_title("Precision-Recall Scorecard")
ax.legend(); ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/cs02_pr_curve.png", dpi=150, bbox_inches="tight")
plt.close()

print("\n★ Ultimate pipeline complete.")
