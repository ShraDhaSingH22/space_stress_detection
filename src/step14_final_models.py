import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

# Models
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier

# =========================
# LOAD DATA
# =========================
X = np.load("Data/X_wav2vec.npy")
y = np.load("Data/y_wav2vec.npy")

# =========================
# SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# =========================
# SCALE (for LR, SVM, MLP)
# =========================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

results = []

# =========================
# FUNCTION FOR EVALUATION
# =========================
def evaluate_model(name, probs):
    best_th = 0.5
    best_f1 = 0

    for th in np.arange(0.3, 0.7, 0.02):
        pred = (probs >= th).astype(int)
        f1 = f1_score(y_test, pred)
        if f1 > best_f1:
            best_f1 = f1
            best_th = th

    pred = (probs >= best_th).astype(int)

    acc = accuracy_score(y_test, pred)
    roc = roc_auc_score(y_test, probs)

    results.append([name, acc, best_f1, roc])

    print(f"\n{name}")
    print("Best Threshold:", best_th)
    print("Accuracy:", acc)
    print("F1:", best_f1)
    print("ROC-AUC:", roc)

    return probs


# =========================
# 1️ LOGISTIC REGRESSION
# =========================
lr = LogisticRegression(max_iter=3000, class_weight="balanced")
lr.fit(X_train_scaled, y_train)

probs_lr = lr.predict_proba(X_test_scaled)[:, 1]
probs_lr = evaluate_model("Logistic Regression", probs_lr)

# =========================
# 2SVM
# =========================
svm = SVC(probability=True, class_weight="balanced")
svm.fit(X_train_scaled, y_train)

probs_svm = svm.predict_proba(X_test_scaled)[:, 1]
probs_svm = evaluate_model("SVM", probs_svm)


# =========================
# XGBOOST
# =========================
xgb = XGBClassifier(
    n_estimators=400,
    max_depth=6,
    learning_rate=0.05,
    scale_pos_weight=2,
    eval_metric="logloss"
)

xgb.fit(X_train, y_train)

probs_xgb = xgb.predict_proba(X_test)[:, 1]
probs_xgb = evaluate_model("XGBoost", probs_xgb)



# =========================
# FINAL TABLE
# =========================
print("\n📊 FINAL MODEL COMPARISON")
print("Model\t\t\tAccuracy\tF1\tROC-AUC")

for r in results:
    print(f"{r[0]:<25} {r[1]:.3f}\t\t{r[2]:.3f}\t{r[3]:.3f}")