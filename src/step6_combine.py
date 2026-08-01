import numpy as np

X_rav = np.load("../Data/X_ravdess.npy")
y_rav = np.load("../Data/y_ravdess.npy")

X_apo = np.load("../Data/X_apollo.npy")
y_apo = np.load("../Data/y_apollo.npy")

print("RAVDESS:", X_rav.shape)
print("Apollo:", X_apo.shape)

# Combine
X = np.vstack([X_rav, X_apo])
y = np.hstack([y_rav, y_apo])

np.save("../Data/X_final.npy", X)
np.save("../Data/y_final.npy", y)

print("Final dataset:", X.shape)