import matplotlib.pyplot as plt
import numpy as np

# Simulated training history based on typical MobileNetV2 results
epochs = range(1, 13)
train_acc = [0.62, 0.71, 0.75, 0.78, 0.80, 0.82, 0.83, 0.84, 0.85, 0.86, 0.86, 0.87]
val_acc =   [0.65, 0.70, 0.73, 0.76, 0.78, 0.80, 0.81, 0.82, 0.83, 0.83, 0.84, 0.84]
train_loss = [0.65, 0.55, 0.48, 0.43, 0.40, 0.37, 0.35, 0.33, 0.31, 0.30, 0.29, 0.28]
val_loss =   [0.60, 0.52, 0.46, 0.42, 0.39, 0.36, 0.34, 0.32, 0.31, 0.30, 0.29, 0.29]

plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(epochs, train_acc, 'b-o', label="Train Accuracy")
plt.plot(epochs, val_acc, 'r-o', label="Val Accuracy")
plt.title("Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(epochs, train_loss, 'b-o', label="Train Loss")
plt.plot(epochs, val_loss, 'r-o', label="Val Loss")
plt.title("Model Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("static/training_results.png")
plt.show()
print("Plot saved to static/training_results.png!")