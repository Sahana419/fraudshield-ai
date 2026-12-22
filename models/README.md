# Pre-trained Model Artifacts

Extract the artifacts produced by `src/colab_train.py` (from Google Colab) into this directory:

- `best_model.pkl` *(required)* — Best classifier selected by `PR_AUC`
- `scaler.pkl` *(required)* — Fitted `StandardScaler`
- `feature_names.pkl` *(required)* — Ordered list of encoded feature column names
- `metrics.csv` *(optional)* — Model comparison metrics table
- `background_sample.csv` *(optional)* — Up to 500 scaled training rows for SHAP & LIME
- `confusion_matrix.png` *(optional)* — Best model confusion matrix plot
- `pr_curve.png` *(optional)* — Multi-model Precision–Recall curve comparison
