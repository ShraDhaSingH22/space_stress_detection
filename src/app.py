import streamlit as st
import torch
import torch.nn as nn
import numpy as np
import librosa
from transformers import Wav2Vec2Processor, Wav2Vec2Model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MAX_LEN = 200

# ------------------------
# MODEL
# ------------------------
class AttentionBiLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(768,256,num_layers=2,batch_first=True,bidirectional=True,dropout=0.4)
        self.att = nn.Linear(512,1)
        self.fc = nn.Sequential(
            nn.Linear(512,128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128,1)
        )

    def forward(self,x):
        out,_ = self.lstm(x)
        w = torch.softmax(self.att(out),dim=1)
        ctx = torch.sum(w*out,dim=1)
        return self.fc(ctx)

model = AttentionBiLSTM().to(device)
model.load_state_dict(torch.load("attention_model.pth", map_location=device))
model.eval()

threshold = float(np.load("best_threshold.npy")[0])

# ------------------------
# WAV2VEC
# ------------------------
processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")
wav2vec = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base-960h").to(device)

def extract_features(file):
    y, sr = librosa.load(file, sr=16000)
    inputs = processor(y, sampling_rate=16000, return_tensors="pt", padding=True)
    with torch.no_grad():
        feats = wav2vec(inputs.input_values.to(device)).last_hidden_state.squeeze(0).cpu().numpy()

    if feats.shape[0] > MAX_LEN:
        feats = feats[:MAX_LEN]
    else:
        pad = np.zeros((MAX_LEN - feats.shape[0], 768))
        feats = np.vstack([feats,pad])

    return torch.tensor(feats).unsqueeze(0).float().to(device)

# ------------------------
# UI
# ------------------------
st.title("Stress Detection Demo")

audio = st.file_uploader("Upload WAV File", type=["wav"])

if audio:
    x = extract_features(audio)
    prob = torch.sigmoid(model(x)).item()

    st.write(f"Probability of Stress: {prob:.3f}")

    if prob > threshold:
        st.error("STRESSED")
    else:
        st.success("NORMAL")