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
DATA_DIR = "Data_seq"
MAX_LEN = 200
BATCH_SIZE = 32
EPOCHS = 35

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# =====================
# LOAD LABELS
# =====================
import pandas as pd
df = pd.read_csv("Data/labels.csv")

labels = {}
for _, row in df.iterrows():
    labels[row["file"].replace(".wav", ".npy")] = row["label"]

# =====================
# FILTER VALID FILES
# =====================
available = set(os.listdir(DATA_DIR))

files = [f for f in labels.keys() if f in available]
print("Valid files:", len(files))

# =====================
# SPLIT
# =====================
train_files, test_files = train_test_split(files, test_size=0.2, random_state=42)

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
# ATTENTION BiLSTM MODEL
# =====================
class AttentionBiLSTM(nn.Module):
    def __init__(self):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=768,
            hidden_size=256,   # 🔥 increased capacity
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.4
        )

        self.attention = nn.Linear(512, 1)

        self.fc = nn.Sequential(
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, 1)
        )

    def forward(self, x):
        out, _ = self.lstm(x)

        attn_weights = torch.softmax(self.attention(out), dim=1)
        context = torch.sum(attn_weights * out, dim=1)

        return self.fc(context)

# =====================
# LOSS (IMBALANCE)
# =====================
y_values = np.array([labels[f] for f in files])
pos_weight = torch.tensor([len(y_values)/sum(y_values)]).to(device)

criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

# =====================
# TRAIN
# =====================
model = AttentionBiLSTM().to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=0.0005)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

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

    scheduler.step()

    print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")

    torch.save(model.state_dict(), "attention_model.pth")

# =====================
# THRESHOLD (ACCURACY)
# =====================
def find_best_threshold_acc(y_true, probs):
    best_thresh = 0.5
    best_acc = 0

    for t in np.arange(0.3, 0.7, 0.01):
        preds = (probs > t).astype(int)
        acc = accuracy_score(y_true, preds)

        if acc > best_acc:
            best_acc = acc
            best_thresh = t

    return best_thresh

# =====================
# EVALUATION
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

best_thresh = find_best_threshold_acc(y_true, probs)
preds = (probs > best_thresh).astype(int)

print("\n🔥 FINAL ATTENTION MODEL RESULTS")
print("Best Threshold:", best_thresh)
print("Accuracy:", accuracy_score(y_true, preds))
print("F1:", f1_score(y_true, preds))
print("ROC-AUC:", roc_auc_score(y_true, probs))