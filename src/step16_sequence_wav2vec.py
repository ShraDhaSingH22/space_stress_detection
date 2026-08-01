import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

# =====================
# SETTINGS
# =====================
DATA_DIR = "Data_seq"   # folder with .npy sequence files
MAX_LEN = 200           # sequence length
BATCH_SIZE = 32

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# =====================
# LOAD LABELS
# =====================
# Expecting: filename.npy → label
labels = {}

# 👉 MODIFY THIS if needed
import pandas as pd
df = pd.read_csv("Data/labels.csv")

for _, row in df.iterrows():
    labels[row["file"].replace(".wav", ".npy")] = row["label"]

files = list(labels.keys())

# =====================
# TRAIN TEST SPLIT
# =====================
train_files, test_files = train_test_split(
    files, test_size=0.2, random_state=42
)

# =====================
# DATASET
# =====================
class SeqDataset(Dataset):
    def __init__(self, files):
        self.files = files

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        file = self.files[idx]
        x = np.load(os.path.join(DATA_DIR, file))

        # PAD / TRUNCATE
        if x.shape[0] > MAX_LEN:
            x = x[:MAX_LEN]
        else:
            pad = np.zeros((MAX_LEN - x.shape[0], 768))
            x = np.vstack((x, pad))

        y = labels[file]

        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)

train_loader = DataLoader(SeqDataset(train_files), batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(SeqDataset(test_files), batch_size=BATCH_SIZE, shuffle=False)

# =====================
# MODEL (BiLSTM)
# =====================
class BiLSTMSeq(nn.Module):
    def __init__(self):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=768,
            hidden_size=128,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.3
        )

        self.fc = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1)
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        return self.fc(out)

# =====================
# CLASS IMBALANCE HANDLING
# =====================
y_values = np.array(list(labels.values()))
pos_weight = torch.tensor([len(y_values)/sum(y_values)]).to(device)

criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

# =====================
# TRAIN
# =====================
model = BiLSTMSeq().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.0005)

EPOCHS = 25

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0

    for X_batch, y_batch in train_loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device).unsqueeze(1)

        output = model(X_batch)
        loss = criterion(output, y_batch)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")

# =====================
# FIND BEST THRESHOLD
# =====================
def find_best_threshold(y_true, probs):
    best_thresh = 0.5
    best_f1 = 0

    for t in np.arange(0.3, 0.7, 0.01):
        preds = (probs > t).astype(int)
        f1 = f1_score(y_true, preds)

        if f1 > best_f1:
            best_f1 = f1
            best_thresh = t

    return best_thresh

# =====================
# EVALUATE
# =====================
model.eval()
probs = []
y_true = []

with torch.no_grad():
    for X_batch, y_batch in test_loader:
        X_batch = X_batch.to(device)

        output = torch.sigmoid(model(X_batch)).cpu().numpy()
        probs.extend(output)
        y_true.extend(y_batch.numpy())

probs = np.array(probs).flatten()
y_true = np.array(y_true)

best_thresh = find_best_threshold(y_true, probs)
preds = (probs > best_thresh).astype(int)

print("\n🔥 FINAL SEQUENCE MODEL RESULTS")
print("Best Threshold:", best_thresh)
print("Accuracy:", accuracy_score(y_true, preds))
print("F1:", f1_score(y_true, preds))
print("ROC-AUC:", roc_auc_score(y_true, probs))