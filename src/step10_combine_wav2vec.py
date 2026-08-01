import numpy as np
import os

# =========================
# LOAD DATA
# =========================
X_rav = np.load("Data/X_ravdess_wav2vec.npy")
y_rav = np.load("Data/y_ravdess_wav2vec.npy")

X_apo = np.load("Data/X_apollo_wav2vec.npy")
y_apo = np.load("Data/y_apollo_wav2vec.npy")

# =========================
# COMBINE
# =========================
X = np.vstack((X_rav, X_apo))
y = np.hstack((y_rav, y_apo))

# =========================
# SAVE
# =========================
os.makedirs("Data", exist_ok=True)

np.save("Data/X_wav2vec.npy", X)
np.save("Data/y_wav2vec.npy", y)

print("🔥 FINAL DATASET")
print("Shape:", X.shape)
print("Labels:", len(y))