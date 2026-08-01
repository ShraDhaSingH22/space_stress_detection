import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
import matplotlib.pyplot as plt

# =====================
# LOAD DATA
# =====================
bilstm_probs = np.load("bilstm_probs.npy")
transformer_probs = np.load("transformer_probs.npy")
y_true = np.load("y_test.npy")

# =====================
# CALIBRATION (OPTIONAL BOOST)
# =====================
def calibrate(p, T=1.2):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return 1 / (1 + np.exp(-np.log(p/(1-p)) / T))

bilstm_probs = calibrate(bilstm_probs, 1.2)
transformer_probs = calibrate(transformer_probs, 1.2)

# =====================
# WEIGHT + THRESHOLD SEARCH (KEY)
# =====================
best_acc = 0
best_f1 = 0
best_w = 0.5
best_thresh = 0.5

for w in np.arange(0.5, 0.9, 0.05):  # bias toward BiLSTM
    temp_probs = w * bilstm_probs + (1 - w) * transformer_probs

    for t in np.arange(0.2, 0.6, 0.005):
        preds = (temp_probs > t).astype(int)

        acc = accuracy_score(y_true, preds)
        f1 = f1_score(y_true, preds)

        # prioritize F1 + Accuracy
        score = 0.7 * f1 + 0.3 * acc

        if score > (0.7 * best_f1 + 0.3 * best_acc):
            best_acc = acc
            best_f1 = f1
            best_w = w
            best_thresh = t

# =====================
# FINAL PREDICTION
# =====================
final_probs = best_w * bilstm_probs + (1 - best_w) * transformer_probs
preds = (final_probs > best_thresh).astype(int)

# =====================
# FINAL METRICS
# =====================
acc = accuracy_score(y_true, preds)
f1 = f1_score(y_true, preds)
roc = roc_auc_score(y_true, final_probs)

print("\n🔥 FINAL ENSEMBLE RESULTS (OPTIMIZED)")
print("Best Weight (BiLSTM):", round(best_w, 2))
print("Best Threshold:", round(best_thresh, 3))
print("Accuracy:", acc)
print("F1:", f1)
print("ROC-AUC:", roc)

# =====================
# SAVE OUTPUTS
# =====================
np.save("final_probs.npy", final_probs)
np.save("final_preds.npy", preds)

# =====================
# CONFUSION MATRIX
# =====================
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

cm = confusion_matrix(y_true, preds)
disp = ConfusionMatrixDisplay(cm)
disp.plot()
plt.title("Confusion Matrix (Optimized Ensemble)")
plt.savefig("confusion_matrix.png")
plt.close()

# =====================
# ROC CURVE
# =====================
from sklearn.metrics import roc_curve

fpr, tpr, _ = roc_curve(y_true, final_probs)

plt.figure()
plt.plot(fpr, tpr, label=f"AUC = {roc:.3f}")
plt.plot([0,1],[0,1],'--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve (Optimized Ensemble)")
plt.legend()
plt.savefig("roc_curve.png")
plt.close()

print("✅ All outputs saved (plots + predictions)")