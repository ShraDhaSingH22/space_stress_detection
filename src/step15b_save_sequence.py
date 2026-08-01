import os
import torch
import librosa
import numpy as np
import pandas as pd
from transformers import Wav2Vec2Processor, Wav2Vec2Model

# =====================
# LOAD MODEL
# =====================
processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")
model = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base-960h")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

# =====================
# PATHS
# =====================
audio_dir = "Data/Apollo_Chunks"
labels_csv = "Data/labels.csv"
save_dir = "Data_seq"

os.makedirs(save_dir, exist_ok=True)

# =====================
# LOAD LABELS
# =====================
df = pd.read_csv(labels_csv)

# =====================
# PROCESS
# =====================
for i, row in df.iterrows():
    file_name = row["file"]
    audio_path = os.path.join(audio_dir, file_name)

    try:
        y, sr = librosa.load(audio_path, sr=16000)

        inputs = processor(y, sampling_rate=16000, return_tensors="pt", padding=True)
        input_values = inputs.input_values.to(device)

        with torch.no_grad():
            outputs = model(input_values)

        # 🔥 IMPORTANT: SAVE FULL SEQUENCE
        features = outputs.last_hidden_state.squeeze(0).cpu().numpy()

        save_name = file_name.replace(".wav", ".npy")
        np.save(os.path.join(save_dir, save_name), features)

        if i % 200 == 0:
            print(f"Processed {i}")

    except Exception as e:
        print("Error:", file_name, e)

print("✅ DONE: Sequence features saved in Data_seq/")