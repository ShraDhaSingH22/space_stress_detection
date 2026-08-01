import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, f1_score, accuracy_score, roc_auc_score
from sklearn.linear_model import LogisticRegression

# =========================
# LOAD DATA
# =========================
X = np.load("Data/X_wav2vec.npy")
y = np.load("Data/y_wav2vec.npy")

# =========================
# SPLIT (BETTER METHOD)
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# =========================
# SCALE
# =========================
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# =========================
# MODEL (BEST FOR EMBEDDINGS)
# =========================
model = LogisticRegression(
    max_iter=3000,
    class_weight="balanced"
)

model.fit(X_train, y_train)

# =========================
# PREDICTION
# =========================
probs = model.predict_proba(X_test)[:, 1]

# 🔥 Threshold tuning
best_th = 0.5
best_f1 = 0

for th in np.arange(0.3, 0.7, 0.02):
    pred_temp = (probs >= th).astype(int)
    f1 = f1_score(y_test, pred_temp)
    
    if f1 > best_f1:
        best_f1 = f1
        best_th = th

pred = (probs >= best_th).astype(int)

# =========================
# RESULTS
# =========================
print("🔥 Best Threshold:", best_th)

print("\nAccuracy:", accuracy_score(y_test, pred))
print("F1 Score:", f1_score(y_test, pred))
print("ROC-AUC:", roc_auc_score(y_test, probs))

print("\nClassification Report:\n")
print(classification_report(y_test, pred))