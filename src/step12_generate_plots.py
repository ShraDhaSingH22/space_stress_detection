import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    auc,
    precision_recall_curve
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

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
# SCALE
# =========================
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# =========================
# MODEL
# =========================
model = LogisticRegression(max_iter=3000, class_weight="balanced")
model.fit(X_train, y_train)

# =========================
# PREDICTIONS
# =========================
probs = model.predict_proba(X_test)[:, 1]
pred = (probs >= 0.46).astype(int)   # use your best threshold

# =========================
# 1️⃣ CONFUSION MATRIX
# =========================
cm = confusion_matrix(y_test, pred)

disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot()

plt.title("Confusion Matrix")
plt.savefig("confusion_matrix.png")
plt.close()

# =========================
# 2️⃣ ROC CURVE
# =========================
fpr, tpr, _ = roc_curve(y_test, probs)
roc_auc = auc(fpr, tpr)

plt.figure()
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
plt.plot([0, 1], [0, 1], linestyle='--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()

plt.savefig("roc_curve.png")
plt.close()

# =========================
# 3️⃣ PRECISION-RECALL CURVE (BONUS)
# =========================
precision, recall, _ = precision_recall_curve(y_test, probs)

plt.figure()
plt.plot(recall, precision)
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")

plt.savefig("pr_curve.png")
plt.close()

print("✅ All plots saved:")
print("confusion_matrix.png")
print("roc_curve.png")
print("pr_curve.png")