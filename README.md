# Fake Social Media Account Detector

Deep learning tabular classifier and Streamlit web application for detecting fake, spam, and automated social media accounts from profile metadata and behavioral metrics.

## Features

- **Automated Feature Extraction:** Computes digit ratios (`nums_len_username`, `nums_len_fullname`), word count, name-to-username similarity, bio character length, and engineered ratios (`following_over_followers`, `is_empty_bio`, `username_digits_high`) directly from plain text inputs.
- **Leakage-Free Model Tuning:** 5-fold Stratified Cross-Validation on `data/tabular/train.csv` (576 samples) with in-fold `StandardScaler` fitting and `log1p` transformation on count/ratio features.
- **Tuned Deep ANN Classifier:** TensorFlow/Keras neural network (`128 -> 64 -> 1`, ReLU, $L_2$ regularization `1e-4`, Dropout `0.4`) achieving **95.0% accuracy** and **0.9875 ROC-AUC** on the held-out test set (`data/tabular/test.csv`, 120 samples).
- **Interactive Streamlit UI:** Two-tab interface (`Analyze Account` and `Model Results`) with quick-fill presets, behavioral risk flags, raw feature inspection, and evaluation charts.

## Project Structure

```text
├── data/tabular/
│   ├── train.csv                      # Training dataset (576 rows)
│   └── test.csv                       # Held-out test dataset (120 rows)
├── models/
│   ├── tabular_ann.keras              # Tuned Keras ANN model
│   ├── tabular_scaler.pkl             # Fitted StandardScaler
│   └── feature_order.json             # Expected 14-feature input order
├── outputs/
│   ├── model_comparison.csv           # Baseline vs tuned test metrics
│   ├── tuning_results.csv             # 5-fold CV tuning logs
│   ├── model_comparison.png           # CV comparison bar chart
│   ├── tabular_confusion_matrix.png   # Test confusion matrix
│   ├── tabular_roc_curve.png          # Test ROC curves
│   └── tabular_training_curves.png    # ANN training loss & accuracy curves
├── src/
│   ├── train_tabular.py               # CV, feature selection, training, & evaluation
│   └── app.py                         # Streamlit frontend application
└── requirements.txt
```

## Model Performance (Held-Out `test.csv`)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Tuned) | 0.9250 | 0.9180 | 0.9333 | 0.9256 | 0.9817 |
| Random Forest (Tuned) | 0.9250 | 0.8923 | 0.9667 | 0.9280 | 0.9894 |
| Gradient Boosting (Tuned) | 0.9417 | 0.9344 | 0.9500 | 0.9421 | 0.9913 |
| **Deep ANN (Tuned)** | **0.9500** | **0.9355** | **0.9667** | **0.9508** | **0.9875** |

## Setup & Usage

Requires Python 3.9–3.11 (for `tensorflow==2.15.0`).

```bash
# 1. Create and activate virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Re-run cross-validation & training
python src/train_tabular.py

# 4. Launch the Streamlit app
streamlit run src/app.py
```
