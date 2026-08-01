import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
import pandas as pd

# =====================
# SETTINGS
# =====================
DATA_DIR = "Data_seq"
MAX_LEN = 200
BATCH_SIZE = 32
EPOCHS = 35
USE_TRANSFORMER = True   # 🔥 CHANGE TO TRUE FOR TRANSFORMER

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# =====================
# LOAD LABELS
# =====================
df = pd.read_csv("Data/labels.csv")

labels = {}
for _, row in df.iterrows():
    labels[row["file"].replace(".wav", ".npy")] = row["label"]

# =====================
# FILTER FILES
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
test_loader = DataLoader(SeqDataset(test_files), batch_size=BATCH_SIZE)

# =====================
# MODELS
# =====================
class AttentionBiLSTM(nn.Module):
    def __init__(self):
        super().__init__()

        self.lstm = nn.LSTM(
            768, 256, num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.4
        )

        self.att = nn.Linear(512, 1)

        self.fc = nn.Sequential(
            nn.Linear(512,128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128,1)
        )

    def forward(self, x):
        out,_ = self.lstm(x)
        w = torch.softmax(self.att(out), dim=1)
        ctx = torch.sum(w * out, dim=1)
        return self.fc(ctx)


class TransformerModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=768,
                nhead=8,
                batch_first=True
            ),
            num_layers=2
        )

        self.fc = nn.Sequential(
            nn.Linear(768,128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128,1)
        )

    def forward(self,x):
        x = self.encoder(x)
        x = torch.mean(x, dim=1)
        return self.fc(x)

# =====================
# SELECT MODEL
# =====================
print("🔥 Using Transformer Model")

model = TransformerModel().to(device)
save_name = "transformer_model.pth"

# =====================
# LOSS (STABLE)
# =====================
y_values = np.array([labels[f] for f in files])
pos_weight = torch.tensor([len(y_values)/sum(y_values)]).to(device)

criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

optimizer = torch.optim.Adam(model.parameters(), lr=0.0005)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

# =====================
# TRAIN
# =====================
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

    torch.save(model.state_dict(), save_name)

# =====================
# THRESHOLD SEARCH
# =====================
def find_best_threshold(y_true, probs):
    best_t = 0.5
    best_f1 = 0

    for t in np.arange(0.3, 0.7, 0.01):
        preds = (probs > t).astype(int)
        f1 = f1_score(y_true, preds)

        if f1 > best_f1:
            best_f1 = f1
            best_t = t

    return best_t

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

best_thresh = find_best_threshold(y_true, probs)
preds = (probs > best_thresh).astype(int)

print("\n🔥 FINAL RESULTS")
print("Best Threshold:", best_thresh)
print("Accuracy:", accuracy_score(y_true, preds))
print("F1:", f1_score(y_true, preds))
print("ROC-AUC:", roc_auc_score(y_true, probs))

## =====================
# SAVE OUTPUTS (IMPORTANT)
# =====================
import numpy as np

probs = np.array(probs).flatten()
y_true = np.array(y_true)

np.save("transformer_probs.npy", probs)
np.save("y_test.npy", y_true)

print("✅ Transformer predictions saved")