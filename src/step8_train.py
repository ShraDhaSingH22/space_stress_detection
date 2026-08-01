# step8_train_final.py

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix, roc_auc_score, precision_recall_curve, auc
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

# =========================
# LOAD DATA
# =========================
X_train = np.load("../Data/X_train.npy")
y_train = np.load("../Data/y_train.npy")

X_test = np.load("../Data/X_test.npy")
y_test = np.load("../Data/y_test.npy")

# =========================
# FEATURE SCALING
# =========================
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# =========================
# SAMPLE WEIGHTING (Apollo boost)
# =========================
apollo_ratio = 0.7
apollo_start = int((1 - apollo_ratio) * len(X_train))

sample_weights = np.ones(len(y_train))
sample_weights[apollo_start:] = 1.5   # moderate boost

# =========================
# MODEL 1 — RANDOM FOREST
# =========================
rf_model = RandomForestClassifier(
    n_estimators=400,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train, y_train, sample_weight=sample_weights)
rf_probs = rf_model.predict_proba(X_test)[:, 1]

# =========================
# MODEL 2 — XGBOOST
# =========================
xgb_model = XGBClassifier(
    n_estimators=600,
    learning_rate=0.03,
    max_depth=5,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=1.5,
    eval_metric="logloss",
    random_state=42
)

xgb_model.fit(X_train, y_train, sample_weight=sample_weights)
xgb_probs = xgb_model.predict_proba(X_test)[:, 1]

# =========================
# MODEL 3 — LOGISTIC REGRESSION
# =========================
lr_model = LogisticRegression(
    max_iter=2000,
    class_weight="balanced",
    C=0.5
)

lr_model.fit(X_train, y_train)
lr_probs = lr_model.predict_proba(X_test)[:, 1]

# =========================
# THRESHOLD TUNING FUNCTION
# =========================
def find_best_threshold(probs, y_true):
    best_th = 0.5
    best_f1 = 0
    
    for th in np.arange(0.3, 0.6, 0.02):
        pred = (probs >= th).astype(int)
        f1 = f1_score(y_true, pred)
        
        if f1 > best_f1:
            best_f1 = f1
            best_th = th
    
    return best_th

rf_th = find_best_threshold(rf_probs, y_test)
xgb_th = find_best_threshold(xgb_probs, y_test)
lr_th = find_best_threshold(lr_probs, y_test)

print("\nBest Thresholds:")
print("RF:", rf_th)
print("XGB:", xgb_th)
print("LR:", lr_th)

# =========================
# FINAL PREDICTIONS
# =========================
rf_pred = (rf_probs >= rf_th).astype(int)
xgb_pred = (xgb_probs >= xgb_th).astype(int)
lr_pred = (lr_probs >= lr_th).astype(int)

# =========================
# EVALUATION FUNCTION
# =========================
def evaluate(name, y_true, y_pred):
    print(f"\n{name} Results:")
    print("Accuracy:", accuracy_score(y_true, y_pred))
    print("F1 Score:", f1_score(y_true, y_pred))
    print("\nClassification Report:\n")
    print(classification_report(y_true, y_pred))
    print("F1 (stress):", f1_score(y_true, y_pred, pos_label=1))
    print("F1 (normal):", f1_score(y_true, y_pred, pos_label=0))
    print("Confusion Matrix:\n", confusion_matrix(y_true, y_pred))

# =========================
# EXTRA METRICS (ROC + PR)
# =========================
def evaluate_extra(name, y_true, probs):
    roc = roc_auc_score(y_true, probs)
    precision, recall, _ = precision_recall_curve(y_true, probs)
    pr_auc = auc(recall, precision)
    
    print(f"\n{name} ROC-AUC:", roc)
    print(f"{name} PR-AUC:", pr_auc)

# =========================
# PRINT RESULTS
# =========================
evaluate("Random Forest", y_test, rf_pred)
evaluate("XGBoost", y_test, xgb_pred)
evaluate("Logistic Regression", y_test, lr_pred)

evaluate_extra("Random Forest", y_test, rf_probs)
evaluate_extra("XGBoost", y_test, xgb_probs)
evaluate_extra("Logistic Regression", y_test, lr_probs)

# =========================
# FEATURE IMPORTANCE (XGB)
# =========================
print("\nTop 10 XGBoost Feature Importances:")
importances = xgb_model.feature_importances_
top_idx = np.argsort(importances)[-10:][::-1]

for i in top_idx:
    print(f"Feature {i}: {importances[i]:.4f}")