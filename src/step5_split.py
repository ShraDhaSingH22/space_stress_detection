# step5_split.py

import numpy as np

X = np.load("X_apollo.npy")
y = np.load("y_apollo.npy")

split = int(0.7 * len(X))

X_train = X[:split]
y_train = y[:split]

X_test = X[split:]
y_test = y[split:]

np.save("X_train.npy", X_train)
np.save("X_test.npy", X_test)

print("Train/Test split done")