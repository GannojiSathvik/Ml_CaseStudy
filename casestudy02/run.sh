#!/bin/bash
# ─── Case Study 02 – Full Pipeline Runner ───────────────────────────────────
set -e
cd "$(dirname "$0")"

echo "================================================================"
echo "  CASE STUDY 02: Banking Fraud Pattern Detection"
echo "================================================================"
echo ""
echo "[1/2] Generating dataset, EDA, PCA, K-Means clustering..."
python generate_and_eda.py

echo ""
echo "[2/2] Training fraud models (XGBoost + RF Ensemble + SMOTE)..."
python model.py

echo ""
echo "================================================================"
echo "  ✅ All scripts complete!"
echo "  Starting Streamlit Dashboard on http://localhost:8502"
echo "================================================================"
streamlit run dashboard.py --server.port 8502
