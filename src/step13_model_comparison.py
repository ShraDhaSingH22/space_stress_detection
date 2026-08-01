import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from lightgbm import LGBMClassifier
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
# SCALE (for LR)
# =========================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

results = []

# =========================
# 1️⃣ LOGISTIC REGRESSION
# =========================
lr = LogisticRegression(max_iter=3000, class_weight="balanced")
lr.fit(X_train_scaled, y_train)

probs = lr.predict_proba(X_test_scaled)[:, 1]
pred = (probs >= 0.46).astype(int)

results.append([
    "Logistic Regression",
    accuracy_score(y_test, pred),
    f1_score(y_test, pred),
    roc_auc_score(y_test, probs)
])

# =========================
# 2️⃣ RANDOM FOREST
# =========================
rf = RandomForestClassifier(n_estimators=300, class_weight="balanced")
rf.fit(X_train, y_train)

probs = rf.predict_proba(X_test)[:, 1]
pred = (probs >= 0.4).astype(int)

results.append([
    "Random Forest",
    accuracy_score(y_test, pred),
    f1_score(y_test, pred),
    roc_auc_score(y_test, probs)
])

# =========================
# 3️⃣ LIGHTGBM (BEST)
# =========================
lgb = LGBMClassifier(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=7,
    class_weight="balanced"
)

lgb.fit(X_train, y_train)

probs = lgb.predict_proba(X_test)[:, 1]
pred = (probs >= 0.4).astype(int)

results.append([
    "LightGBM",
    accuracy_score(y_test, pred),
    f1_score(y_test, pred),
    roc_auc_score(y_test, probs)
])

# =========================
# 4️⃣ XGBOOST
# =========================
xgb = XGBClassifier(
    n_estimators=400,
    max_depth=6,
    learning_rate=0.05,
    scale_pos_weight=2,
    eval_metric="logloss"
)

xgb.fit(X_train, y_train)

probs = xgb.predict_proba(X_test)[:, 1]
pred = (probs >= 0.4).astype(int)

results.append([
    "XGBoost",
    accuracy_score(y_test, pred),
    f1_score(y_test, pred),
    roc_auc_score(y_test, probs)
])

# =========================
# PRINT RESULTS
# =========================
print("\n📊 MODEL COMPARISON\n")
print("Model\t\tAccuracy\tF1\tROC-AUC")

for r in results:
    print(f"{r[0]:<20} {r[1]:.3f}\t\t{r[2]:.3f}\t{r[3]:.3f}")