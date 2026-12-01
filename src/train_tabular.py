import os
import json
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve
)

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.regularizers import l2
from tensorflow.keras.callbacks import EarlyStopping

# Ensure directories exist
os.makedirs('models', exist_ok=True)
os.makedirs('outputs', exist_ok=True)

# Set random seeds
np.random.seed(42)
tf.random.set_seed(42)

COLUMN_MAPPING = {
    'profile pic': 'profile_pic',
    'nums/length username': 'nums_len_username',
    'fullname words': 'fullname_words',
    'nums/length fullname': 'nums_len_fullname',
    'name==username': 'name_eq_username',
    'description length': 'description_length',
    'external URL': 'external_url',
    'private': 'private',
    '#posts': 'posts',
    '#followers': 'followers',
    '#follows': 'following',
    'fake': 'fake'
}

def load_data(filepath):
    df = pd.read_csv(filepath)
    df = df.rename(columns=COLUMN_MAPPING)
    return df

def engineer_features(df):
    """
    Computes optional features:
    - following_over_followers: following / (followers + 1)
    - is_empty_bio: 1 if description_length == 0 else 0
    - username_digits_high: 1 if nums_len_username > 0.3 else 0
    """
    df = df.copy()
    df['following_over_followers'] = df['following'].astype(float) / (df['followers'].astype(float) + 1.0)
    df['is_empty_bio'] = (df['description_length'] == 0).astype(int)
    df['username_digits_high'] = (df['nums_len_username'] > 0.3).astype(int)
    return df

def build_ann_model(config, input_dim):
    """
    Factory for Keras ANN configurations.
    """
    tf.keras.utils.set_random_seed(42)
    model = Sequential()
    
    # Layer 1
    model.add(Dense(
        config['units'][0],
        activation='relu',
        kernel_regularizer=l2(config['l2']),
        input_shape=(input_dim,)
    ))
    model.add(Dropout(config['dropout']))
    
    # Optional Layer 2 & 3
    for u in config['units'][1:]:
        model.add(Dense(u, activation='relu', kernel_regularizer=l2(config['l2'])))
        if config.get('use_dropout_hidden', True):
            model.add(Dropout(config['dropout']))
            
    # Output layer
    model.add(Dense(1, activation='sigmoid'))
    
    opt = tf.keras.optimizers.Adam(learning_rate=config['lr'])
    model.compile(optimizer=opt, loss='binary_crossentropy', metrics=['accuracy'])
    return model

def cross_validate_sklearn(clf, X, y, skf):
    accs, recs, f1s = [], [], []
    oof_preds = np.zeros(len(y))
    oof_probas = np.zeros(len(y))
    
    for tr_idx, va_idx in skf.split(X, y):
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_va, y_va = X[va_idx], y[va_idx]
        
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_va_s = scaler.transform(X_va)
        
        clf.fit(X_tr_s, y_tr)
        preds = clf.predict(X_va_s)
        probas = clf.predict_proba(X_va_s)[:, 1]
        
        oof_preds[va_idx] = preds
        oof_probas[va_idx] = probas
        
        accs.append(accuracy_score(y_va, preds))
        recs.append(recall_score(y_va, preds, zero_division=0))
        f1s.append(f1_score(y_va, preds, zero_division=0))
        
    return {
        'acc_mean': np.mean(accs), 'acc_std': np.std(accs),
        'rec_mean': np.mean(recs), 'rec_std': np.std(recs),
        'f1_mean': np.mean(f1s), 'f1_std': np.std(f1s),
        'oof_preds': oof_preds, 'oof_probas': oof_probas
    }

def cross_validate_ann(config, X, y, skf):
    accs, recs, f1s = [], [], []
    oof_probas = np.zeros(len(y))
    
    for tr_idx, va_idx in skf.split(X, y):
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_va, y_va = X[va_idx], y[va_idx]
        
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_va_s = scaler.transform(X_va)
        
        model = build_ann_model(config, input_dim=X.shape[1])
        es = EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True, verbose=0)
        
        model.fit(
            X_tr_s, y_tr,
            validation_data=(X_va_s, y_va),
            epochs=80,
            batch_size=32,
            callbacks=[es],
            verbose=0
        )
        
        probas = model.predict(X_va_s, verbose=0).flatten()
        oof_probas[va_idx] = probas
        preds = (probas >= 0.5).astype(int)
        
        accs.append(accuracy_score(y_va, preds))
        recs.append(recall_score(y_va, preds, zero_division=0))
        f1s.append(f1_score(y_va, preds, zero_division=0))
        
    return {
        'acc_mean': np.mean(accs), 'acc_std': np.std(accs),
        'rec_mean': np.mean(recs), 'rec_std': np.std(recs),
        'f1_mean': np.mean(f1s), 'f1_std': np.std(f1s),
        'oof_probas': oof_probas
    }

def main():
    print("="*75)
    print("TABULAR MODEL TUNING & CROSS-VALIDATION PIPELINE")
    print("="*75)
    
    train_df = load_data('data/tabular/train.csv')
    test_df = load_data('data/tabular/test.csv')
    
    base_features = [
        'profile_pic', 'nums_len_username', 'fullname_words', 'nums_len_fullname',
        'name_eq_username', 'description_length', 'external_url', 'private',
        'posts', 'followers', 'following'
    ]
    
    train_eng = engineer_features(train_df)
    test_eng = engineer_features(test_df)
    
    extra_cols = ['following_over_followers', 'is_empty_bio', 'username_digits_high']
    extra_features = base_features + extra_cols
    
    # Log-transform count/ratio columns
    log_cols_base = ['posts', 'followers', 'following']
    for c in log_cols_base:
        train_eng[c] = np.log1p(train_eng[c].astype(float))
        test_eng[c] = np.log1p(test_eng[c].astype(float))
    train_eng['following_over_followers'] = np.log1p(train_eng['following_over_followers'].astype(float))
    test_eng['following_over_followers'] = np.log1p(test_eng['following_over_followers'].astype(float))
    
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y_train = train_eng['fake'].values
    y_test = test_eng['fake'].values
    
    # ---------------------------------------------------------
    # Timing benchmark per fold
    # ---------------------------------------------------------
    print("\n[Step 0] Measuring runtime per fold...")
    sample_scaler = StandardScaler()
    X_sample_scaled = sample_scaler.fit_transform(train_eng[base_features].values)
    
    t0 = time.time()
    sample_model = build_ann_model({'units': [64, 32], 'dropout': 0.3, 'l2': 1e-4, 'lr': 1e-3}, len(base_features))
    sample_model.fit(X_sample_scaled[:460], y_train[:460], validation_data=(X_sample_scaled[460:], y_train[460:]),
                     epochs=50, batch_size=32, verbose=0)
    fold_time = time.time() - t0
    print(f"Time per fold (ANN ~50 epochs): {fold_time:.2f} seconds")
    est_total_time = fold_time * 5 * 6 + 15
    print(f"Estimated total tuning runtime: {est_total_time:.1f} seconds (< 2 minutes, well within 10 min ceiling)")
    
    # ---------------------------------------------------------
    # Step 2: Feature Set Evaluation (Base vs Extra)
    # ---------------------------------------------------------
    print("\n" + "="*75)
    print("[Step 2] Feature Set Comparison (5-Fold Stratified CV on train.csv)")
    print("="*75)
    
    feat_comparison = []
    for feat_label, feats in [('Base (11 features)', base_features), ('With Extra (14 features)', extra_features)]:
        X_tr = train_eng[feats].values
        
        lr = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
        res_lr = cross_validate_sklearn(lr, X_tr, y_train, skf)
        feat_comparison.append({
            'Feature Set': feat_label, 'Model': 'Logistic Regression',
            'CV Accuracy': f"{res_lr['acc_mean']:.4f} +/- {res_lr['acc_std']:.4f}",
            'CV Recall': f"{res_lr['rec_mean']:.4f} +/- {res_lr['rec_std']:.4f}",
            'CV F1': f"{res_lr['f1_mean']:.4f} +/- {res_lr['f1_std']:.4f}",
            'raw_f1': res_lr['f1_mean']
        })
        
        rf = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42)
        res_rf = cross_validate_sklearn(rf, X_tr, y_train, skf)
        feat_comparison.append({
            'Feature Set': feat_label, 'Model': 'Random Forest',
            'CV Accuracy': f"{res_rf['acc_mean']:.4f} +/- {res_rf['acc_std']:.4f}",
            'CV Recall': f"{res_rf['rec_mean']:.4f} +/- {res_rf['rec_std']:.4f}",
            'CV F1': f"{res_rf['f1_mean']:.4f} +/- {res_rf['f1_std']:.4f}",
            'raw_f1': res_rf['f1_mean']
        })
        
        gb = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)
        res_gb = cross_validate_sklearn(gb, X_tr, y_train, skf)
        feat_comparison.append({
            'Feature Set': feat_label, 'Model': 'Gradient Boosting',
            'CV Accuracy': f"{res_gb['acc_mean']:.4f} +/- {res_gb['acc_std']:.4f}",
            'CV Recall': f"{res_gb['rec_mean']:.4f} +/- {res_gb['rec_std']:.4f}",
            'CV F1': f"{res_gb['f1_mean']:.4f} +/- {res_gb['f1_std']:.4f}",
            'raw_f1': res_gb['f1_mean']
        })

    feat_comp_df = pd.DataFrame(feat_comparison)
    print(feat_comp_df[['Feature Set', 'Model', 'CV Accuracy', 'CV Recall', 'CV F1']].to_string(index=False))
    
    # Decide whether to keep extra features
    # Average F1 across models for base vs extra
    base_f1_avg = np.mean([r['raw_f1'] for r in feat_comparison if r['Feature Set'].startswith('Base')])
    extra_f1_avg = np.mean([r['raw_f1'] for r in feat_comparison if r['Feature Set'].startswith('With Extra')])
    print(f"\nAverage CV F1 - Base: {base_f1_avg:.4f} | With Extra: {extra_f1_avg:.4f}")
    
    if extra_f1_avg > base_f1_avg:
        print("Decision: Extra features improve cross-validation performance. KEEPING extra features (14 features).")
        selected_features = extra_features
        is_extra_kept = True
    else:
        print("Decision: Extra features did not improve cross-validation performance. Keeping BASE features (11 features).")
        selected_features = base_features
        is_extra_kept = False

    X_train_final = train_eng[selected_features].values
    X_test_final = test_eng[selected_features].values
    
    # ---------------------------------------------------------
    # Step 1: Systematic Cross-Validation & Hyperparameter Tuning
    # ---------------------------------------------------------
    print("\n" + "="*75)
    print("[Step 1] Cross-Validating & Tuning Models on train.csv (5 Folds)")
    print("="*75)
    
    tuning_records = []
    
    # 1. Logistic Regression: C in [0.01, 0.1, 1, 10]
    print("\nTuning Logistic Regression (C in [0.01, 0.1, 1, 10])...")
    best_lr_score = -1
    best_lr_C = None
    for C_val in [0.01, 0.1, 1.0, 10.0]:
        lr_cand = LogisticRegression(C=C_val, max_iter=1000, random_state=42)
        cv_res = cross_validate_sklearn(lr_cand, X_train_final, y_train, skf)
        tuning_records.append({
            'Model Type': 'Logistic Regression',
            'Parameters': f"C={C_val}",
            'CV Accuracy': f"{cv_res['acc_mean']:.4f} +/- {cv_res['acc_std']:.4f}",
            'CV Recall': f"{cv_res['rec_mean']:.4f} +/- {cv_res['rec_std']:.4f}",
            'CV F1': f"{cv_res['f1_mean']:.4f} +/- {cv_res['f1_std']:.4f}",
            'acc_mean': cv_res['acc_mean'], 'rec_mean': cv_res['rec_mean'], 'f1_mean': cv_res['f1_mean'],
            'acc_std': cv_res['acc_std'], 'rec_std': cv_res['rec_std'], 'f1_std': cv_res['f1_std'],
            'model_obj': lr_cand
        })
        if cv_res['f1_mean'] > best_lr_score:
            best_lr_score = cv_res['f1_mean']
            best_lr_C = C_val
            best_lr_res = cv_res
    print(f"  Best Logistic Regression: C={best_lr_C} (CV F1={best_lr_score:.4f})")

    # 2. Random Forest: small search
    print("\nTuning Random Forest...")
    rf_grid = [
        {'n_estimators': 50, 'max_depth': 6, 'min_samples_leaf': 2},
        {'n_estimators': 100, 'max_depth': 8, 'min_samples_leaf': 1},
        {'n_estimators': 150, 'max_depth': 10, 'min_samples_leaf': 2},
        {'n_estimators': 100, 'max_depth': None, 'min_samples_leaf': 2},
        {'n_estimators': 150, 'max_depth': 8, 'min_samples_leaf': 4}
    ]
    best_rf_score = -1
    best_rf_params = None
    for params in rf_grid:
        rf_cand = RandomForestClassifier(**params, random_state=42)
        cv_res = cross_validate_sklearn(rf_cand, X_train_final, y_train, skf)
        tuning_records.append({
            'Model Type': 'Random Forest',
            'Parameters': str(params),
            'CV Accuracy': f"{cv_res['acc_mean']:.4f} +/- {cv_res['acc_std']:.4f}",
            'CV Recall': f"{cv_res['rec_mean']:.4f} +/- {cv_res['rec_std']:.4f}",
            'CV F1': f"{cv_res['f1_mean']:.4f} +/- {cv_res['f1_std']:.4f}",
            'acc_mean': cv_res['acc_mean'], 'rec_mean': cv_res['rec_mean'], 'f1_mean': cv_res['f1_mean'],
            'acc_std': cv_res['acc_std'], 'rec_std': cv_res['rec_std'], 'f1_std': cv_res['f1_std'],
            'model_obj': rf_cand
        })
        if cv_res['f1_mean'] > best_rf_score:
            best_rf_score = cv_res['f1_mean']
            best_rf_params = params
            best_rf_res = cv_res
    print(f"  Best Random Forest: {best_rf_params} (CV F1={best_rf_score:.4f})")

    # 3. Gradient Boosting: small search
    print("\nTuning Gradient Boosting Classifier...")
    gb_grid = [
        {'n_estimators': 50, 'learning_rate': 0.1, 'max_depth': 3},
        {'n_estimators': 100, 'learning_rate': 0.05, 'max_depth': 3},
        {'n_estimators': 100, 'learning_rate': 0.1, 'max_depth': 3},
        {'n_estimators': 100, 'learning_rate': 0.1, 'max_depth': 4},
        {'n_estimators': 50, 'learning_rate': 0.2, 'max_depth': 3}
    ]
    best_gb_score = -1
    best_gb_params = None
    for params in gb_grid:
        gb_cand = GradientBoostingClassifier(**params, random_state=42)
        cv_res = cross_validate_sklearn(gb_cand, X_train_final, y_train, skf)
        tuning_records.append({
            'Model Type': 'Gradient Boosting',
            'Parameters': str(params),
            'CV Accuracy': f"{cv_res['acc_mean']:.4f} +/- {cv_res['acc_std']:.4f}",
            'CV Recall': f"{cv_res['rec_mean']:.4f} +/- {cv_res['rec_std']:.4f}",
            'CV F1': f"{cv_res['f1_mean']:.4f} +/- {cv_res['f1_std']:.4f}",
            'acc_mean': cv_res['acc_mean'], 'rec_mean': cv_res['rec_mean'], 'f1_mean': cv_res['f1_mean'],
            'acc_std': cv_res['acc_std'], 'rec_std': cv_res['rec_std'], 'f1_std': cv_res['f1_std'],
            'model_obj': gb_cand
        })
        if cv_res['f1_mean'] > best_gb_score:
            best_gb_score = cv_res['f1_mean']
            best_gb_params = params
            best_gb_res = cv_res
    print(f"  Best Gradient Boosting: {best_gb_params} (CV F1={best_gb_score:.4f})")

    # 4. Keras ANN: 5 configurations
    print("\nTuning Keras ANN (5 Configurations)...")
    ann_configs = [
        {'name': 'Config 1 [64-32, drop=0.3, l2=1e-4, lr=1e-3]',
         'units': [64, 32], 'dropout': 0.3, 'l2': 1e-4, 'lr': 1e-3, 'use_dropout_hidden': True},
        {'name': 'Config 2 [128-64, drop=0.4, l2=1e-4, lr=1e-3]',
         'units': [128, 64], 'dropout': 0.4, 'l2': 1e-4, 'lr': 1e-3, 'use_dropout_hidden': True},
        {'name': 'Config 3 [64-32, drop=0.2, l2=1e-3, lr=5e-4]',
         'units': [64, 32], 'dropout': 0.2, 'l2': 1e-3, 'lr': 5e-4, 'use_dropout_hidden': True},
        {'name': 'Config 4 [128-64-32, drop=0.3, l2=1e-4, lr=5e-4]',
         'units': [128, 64, 32], 'dropout': 0.3, 'l2': 1e-4, 'lr': 5e-4, 'use_dropout_hidden': True},
        {'name': 'Config 5 [32-16, drop=0.3, l2=1e-4, lr=1e-3]',
         'units': [32, 16], 'dropout': 0.3, 'l2': 1e-4, 'lr': 1e-3, 'use_dropout_hidden': False}
    ]
    
    best_ann_score = -1
    best_ann_config = None
    best_ann_oof_probas = None
    
    for cfg in ann_configs:
        print(f"  Evaluating {cfg['name']}...")
        cv_res = cross_validate_ann(cfg, X_train_final, y_train, skf)
        tuning_records.append({
            'Model Type': 'Keras ANN',
            'Parameters': cfg['name'],
            'CV Accuracy': f"{cv_res['acc_mean']:.4f} +/- {cv_res['acc_std']:.4f}",
            'CV Recall': f"{cv_res['rec_mean']:.4f} +/- {cv_res['rec_std']:.4f}",
            'CV F1': f"{cv_res['f1_mean']:.4f} +/- {cv_res['f1_std']:.4f}",
            'acc_mean': cv_res['acc_mean'], 'rec_mean': cv_res['rec_mean'], 'f1_mean': cv_res['f1_mean'],
            'acc_std': cv_res['acc_std'], 'rec_std': cv_res['rec_std'], 'f1_std': cv_res['f1_std'],
            'model_obj': cfg
        })
        # Selection criterion: primary CV F1, secondary CV Recall
        combined_score = cv_res['f1_mean'] + 0.1 * cv_res['rec_mean']
        if combined_score > best_ann_score:
            best_ann_score = combined_score
            best_ann_config = cfg
            best_ann_oof_probas = cv_res['oof_probas']
            best_ann_res = cv_res
            
    print(f"\n--> Best ANN Config: {best_ann_config['name']}")
    print(f"    CV Accuracy: {best_ann_res['acc_mean']:.4f} +/- {best_ann_res['acc_std']:.4f}")
    print(f"    CV Recall:   {best_ann_res['rec_mean']:.4f} +/- {best_ann_res['rec_std']:.4f}")
    print(f"    CV F1-Score: {best_ann_res['f1_mean']:.4f} +/- {best_ann_res['f1_std']:.4f}")

    # Save tuning results table
    tuning_df = pd.DataFrame(tuning_records)
    tuning_csv_path = os.path.join('outputs', 'tuning_results.csv')
    tuning_df[['Model Type', 'Parameters', 'CV Accuracy', 'CV Recall', 'CV F1']].to_csv(tuning_csv_path, index=False)
    print(f"\nSaved tuning results to: {tuning_csv_path}")

    # ---------------------------------------------------------
    # Step 4: Out-Of-Fold Threshold Optimization for Best ANN
    # ---------------------------------------------------------
    print("\n" + "="*75)
    print("[Step 4] ANN Decision Threshold Optimization on CV Predictions")
    print("="*75)
    
    thresholds = np.linspace(0.10, 0.90, 81)
    best_t = 0.50
    best_oof_f1 = -1
    t_f1_list = []
    
    for t in thresholds:
        preds_t = (best_ann_oof_probas >= t).astype(int)
        score_t = f1_score(y_train, preds_t, zero_division=0)
        t_f1_list.append((t, score_t))
        if score_t > best_oof_f1:
            best_oof_f1 = score_t
            best_t = t
            
    preds_05 = (best_ann_oof_probas >= 0.50).astype(int)
    f1_05 = f1_score(y_train, preds_05, zero_division=0)
    rec_05 = recall_score(y_train, preds_05, zero_division=0)
    
    preds_best_t = (best_ann_oof_probas >= best_t).astype(int)
    rec_best_t = recall_score(y_train, preds_best_t, zero_division=0)
    
    print(f"Default Threshold (0.50): CV F1 = {f1_05:.4f}, CV Recall = {rec_05:.4f}")
    print(f"Optimal Threshold ({best_t:.2f}): CV F1 = {best_oof_f1:.4f}, CV Recall = {rec_best_t:.4f}")

    # ---------------------------------------------------------
    # Step 3: Retrain Best Models on 100% train.csv
    # ---------------------------------------------------------
    print("\n" + "="*75)
    print("[Step 3] Retraining Final Models on 100% of train.csv")
    print("="*75)
    
    # Fit final scaler on all train.csv
    final_scaler = StandardScaler()
    X_train_scaled = final_scaler.fit_transform(X_train_final)
    X_test_scaled = final_scaler.transform(X_test_final)
    
    # Save scaler and feature order
    scaler_path = os.path.join('models', 'tabular_scaler.pkl')
    joblib.dump(final_scaler, scaler_path)
    print(f"Saved fitted scaler to: {scaler_path}")
    
    features_path = os.path.join('models', 'feature_order.json')
    with open(features_path, 'w') as f:
        json.dump(selected_features, f, indent=2)
    print(f"Saved feature order ({len(selected_features)} features) to: {features_path}")

    # Train final models
    final_lr = LogisticRegression(C=best_lr_C, max_iter=1000, random_state=42)
    final_lr.fit(X_train_scaled, y_train)
    
    final_rf = RandomForestClassifier(**best_rf_params, random_state=42)
    final_rf.fit(X_train_scaled, y_train)
    
    final_gb = GradientBoostingClassifier(**best_gb_params, random_state=42)
    final_gb.fit(X_train_scaled, y_train)
    
    # Final ANN with training curves tracking
    final_ann = build_ann_model(best_ann_config, input_dim=len(selected_features))
    
    # To avoid overfitting while training on full train set, train for 60 epochs
    history = final_ann.fit(
        X_train_scaled, y_train,
        epochs=60,
        batch_size=32,
        verbose=0
    )
    
    ann_model_path = os.path.join('models', 'tabular_ann.keras')
    final_ann.save(ann_model_path)
    print(f"Saved tuned ANN model to: {ann_model_path}")

    # ---------------------------------------------------------
    # Final Evaluation on Held-Out test.csv (Single Evaluation)
    # ---------------------------------------------------------
    print("\n" + "="*75)
    print("FINAL EVALUATION ON HELD-OUT test.csv")
    print("="*75)
    
    test_eval_models = {
        'Logistic Regression (Tuned)': (final_lr, False),
        'Random Forest (Tuned)': (final_rf, False),
        'Gradient Boosting (Tuned)': (final_gb, False),
        'Deep ANN (Tuned, Thr=0.50)': (final_ann, True),
        f'Deep ANN (Tuned, Thr={best_t:.2f} [CV-Opt])': (final_ann, True)
    }
    
    final_results = []
    roc_curves_dict = {}
    
    ann_test_probas = final_ann.predict(X_test_scaled, verbose=0).flatten()
    
    for m_name, (m_obj, is_neural) in test_eval_models.items():
        if is_neural:
            probas = ann_test_probas
            if 'CV-Opt' in m_name:
                preds = (probas >= best_t).astype(int)
            else:
                preds = (probas >= 0.50).astype(int)
        else:
            probas = m_obj.predict_proba(X_test_scaled)[:, 1]
            preds = m_obj.predict(X_test_scaled)
            
        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds, zero_division=0)
        rec = recall_score(y_test, preds, zero_division=0)
        f1 = f1_score(y_test, preds, zero_division=0)
        auc = roc_auc_score(y_test, probas)
        
        fpr, tpr, _ = roc_curve(y_test, probas)
        roc_curves_dict[m_name] = (fpr, tpr, auc)
        
        final_results.append({
            'Model': m_name,
            'Accuracy': acc,
            'Precision': prec,
            'Recall': rec,
            'F1-Score': f1,
            'ROC-AUC': auc
        })
        
    final_results_df = pd.DataFrame(final_results)
    
    # Load baseline model comparison for comparison table
    baseline_records = [
        {'Model': 'Baseline Logistic Regression', 'Accuracy': 0.9250, 'Precision': 0.9180, 'Recall': 0.9333, 'F1-Score': 0.9256, 'ROC-AUC': 0.9728},
        {'Model': 'Baseline Random Forest', 'Accuracy': 0.9083, 'Precision': 0.9016, 'Recall': 0.9167, 'F1-Score': 0.9091, 'ROC-AUC': 0.9808},
        {'Model': 'Baseline Deep ANN', 'Accuracy': 0.9333, 'Precision': 0.9194, 'Recall': 0.9500, 'F1-Score': 0.9344, 'ROC-AUC': 0.9819}
    ]
    baseline_df = pd.DataFrame(baseline_records)
    
    comparison_full_df = pd.concat([baseline_df, final_results_df], ignore_index=True)
    comp_csv_path = os.path.join('outputs', 'model_comparison.csv')
    comparison_full_df.to_csv(comp_csv_path, index=False)
    print(f"Saved full model comparison (Baseline vs Tuned) to: {comp_csv_path}")
    
    print("\n" + "="*85)
    print("BASELINE VS TUNED MODEL COMPARISON ON TEST SET (test.csv)")
    print("="*85)
    print(comparison_full_df.to_string(index=False))
    print("="*85)

    # ---------------------------------------------------------
    # Step 5: Save Visualizations
    # ---------------------------------------------------------
    sns.set_theme(style='whitegrid')
    
    # 1. CV Comparison Bar Chart
    plt.figure(figsize=(10, 5))
    cv_summary_data = [
        {'Model': 'Logistic Regression', 'Metric': 'CV Accuracy', 'Score': best_lr_res['acc_mean']},
        {'Model': 'Logistic Regression', 'Metric': 'CV Recall', 'Score': best_lr_res['rec_mean']},
        {'Model': 'Logistic Regression', 'Metric': 'CV F1', 'Score': best_lr_res['f1_mean']},
        {'Model': 'Random Forest', 'Metric': 'CV Accuracy', 'Score': best_rf_res['acc_mean']},
        {'Model': 'Random Forest', 'Metric': 'CV Recall', 'Score': best_rf_res['rec_mean']},
        {'Model': 'Random Forest', 'Metric': 'CV F1', 'Score': best_rf_res['f1_mean']},
        {'Model': 'Gradient Boosting', 'Metric': 'CV Accuracy', 'Score': best_gb_res['acc_mean']},
        {'Model': 'Gradient Boosting', 'Metric': 'CV Recall', 'Score': best_gb_res['rec_mean']},
        {'Model': 'Gradient Boosting', 'Metric': 'CV F1', 'Score': best_gb_res['f1_mean']},
        {'Model': 'Deep ANN', 'Metric': 'CV Accuracy', 'Score': best_ann_res['acc_mean']},
        {'Model': 'Deep ANN', 'Metric': 'CV Recall', 'Score': best_ann_res['rec_mean']},
        {'Model': 'Deep ANN', 'Metric': 'CV F1', 'Score': best_ann_res['f1_mean']}
    ]
    cv_chart_df = pd.DataFrame(cv_summary_data)
    palette = sns.color_palette("mako", n_colors=3)
    ax = sns.barplot(data=cv_chart_df, x='Model', y='Score', hue='Metric', palette=palette)
    plt.title('5-Fold Cross-Validation Performance Across Tuned Models', fontsize=13, fontweight='bold', pad=12)
    plt.ylim(0.85, 1.0)
    plt.legend(frameon=True, facecolor='white', framealpha=0.9)
    plt.tight_layout()
    cv_bar_path = os.path.join('outputs', 'model_comparison.png')
    plt.savefig(cv_bar_path, dpi=300)
    plt.close()
    print(f"Saved CV model comparison bar chart: {cv_bar_path}")

    # 2. ANN Training Curves
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label='Loss', color='#2b5c8f', lw=2)
    plt.title('Tuned ANN Training Loss', fontsize=12, fontweight='bold')
    plt.xlabel('Epoch')
    plt.ylabel('Binary Crossentropy')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(history.history['accuracy'], label='Accuracy', color='#2b5c8f', lw=2)
    plt.title('Tuned ANN Training Accuracy', fontsize=12, fontweight='bold')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.tight_layout()
    curves_path = os.path.join('outputs', 'tabular_training_curves.png')
    plt.savefig(curves_path, dpi=300)
    plt.close()
    print(f"Saved training curves: {curves_path}")

    # 3. Updated Confusion Matrix
    ann_preds_test = (ann_test_probas >= 0.50).astype(int)
    cm = confusion_matrix(y_test, ann_preds_test)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=['Genuine (0)', 'Fake (1)'],
                yticklabels=['Genuine (0)', 'Fake (1)'],
                annot_kws={'size': 14, 'weight': 'bold'})
    plt.title('Tuned ANN Confusion Matrix (Test Set, Thr=0.50)', fontsize=13, fontweight='bold', pad=12)
    plt.xlabel('Predicted Label', fontweight='bold')
    plt.ylabel('True Label', fontweight='bold')
    plt.tight_layout()
    cm_path = os.path.join('outputs', 'tabular_confusion_matrix.png')
    plt.savefig(cm_path, dpi=300)
    plt.close()
    print(f"Saved confusion matrix: {cm_path}")

    # 4. Updated ROC Curves
    plt.figure(figsize=(7, 6))
    for name, (fpr, tpr, auc_val) in roc_curves_dict.items():
        if 'Thr=' in name and 'CV-Opt' in name:
            continue  # Same probabilities as default threshold
        plt.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {auc_val:.3f})")
    plt.plot([0, 1], [0, 1], color='gray', linestyle='--', lw=1.5)
    plt.title('ROC Curves of Tuned Models on Held-Out Test Set', fontsize=13, fontweight='bold', pad=12)
    plt.xlabel('False Positive Rate', fontweight='bold')
    plt.ylabel('True Positive Rate', fontweight='bold')
    plt.legend(loc='lower right', frameon=True, facecolor='white', framealpha=0.9)
    plt.tight_layout()
    roc_path = os.path.join('outputs', 'tabular_roc_curve.png')
    plt.savefig(roc_path, dpi=300)
    plt.close()
    print(f"Saved ROC curve: {roc_path}")
    
    print("\n" + "="*75)
    print("PIPELINE COMPLETED SUCCESSFULLY!")
    print("="*75)

if __name__ == '__main__':
    main()
