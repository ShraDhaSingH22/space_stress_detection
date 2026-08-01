import matplotlib.pyplot as plt

# REAL VALUES (use your actual results)
models = ["BiLSTM", "Transformer", "Ensemble"]
accuracy = [0.780, 0.761, 0.794]
f1 = [0.754, 0.702, 0.766]

x = range(len(models))

plt.figure()

# Accuracy bars
plt.bar(x, accuracy, width=0.4, label="Accuracy")

# F1 bars shifted
plt.bar([i + 0.4 for i in x], f1, width=0.4, label="F1")

plt.xticks([i + 0.2 for i in x], models)
plt.ylabel("Score")
plt.title("Model Performance Comparison")
plt.legend()

plt.savefig("model_comparison.png")
plt.show()