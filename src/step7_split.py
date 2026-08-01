import numpy as np

X_rav = np.load("../Data/X_ravdess.npy")
y_rav = np.load("../Data/y_ravdess.npy")

X_apo = np.load("../Data/X_apollo.npy")
y_apo = np.load("../Data/y_apollo.npy")

# Split Apollo
split = int(0.7 * len(X_apo))

X_apo_train = X_apo[:split]
y_apo_train = y_apo[:split]

X_apo_test = X_apo[split:]
y_apo_test = y_apo[split:]

# Combine training
X_train = np.vstack([X_rav, X_apo_train])
y_train = np.hstack([y_rav, y_apo_train])

# Test ONLY on Apollo (real-world scenario)
X_test = X_apo_test
y_test = y_apo_test

np.save("../Data/X_train.npy", X_train)
np.save("../Data/y_train.npy", y_train)
np.save("../Data/X_test.npy", X_test)
np.save("../Data/y_test.npy", y_test)

print("Train:", X_train.shape)
print("Test:", X_test.shape)