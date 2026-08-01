import os
import torch
import librosa
import numpy as np
import soundfile as sf
from transformers import Wav2Vec2Processor, Wav2Vec2Model

# =========================
# LOAD MODEL
# =========================
processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")
model = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base-960h")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

# =========================
# LABEL MAP
# =========================
EMOTION_MAP = {
    "01": 0,  # neutral
    "02": 0,  # calm
    "03": 0,  # happy
    "04": 0,  # sad
    "05": 1,  # angry
    "06": 1,  # fearful
    "07": 1,  # disgust
    "08": 0   # surprise
}

def parse_label(filename):
    return EMOTION_MAP.get(filename.split("-")[2], None)

# =========================
# FEATURE EXTRACTION
# =========================
def extract_wav2vec(file_path):
    try:
        y, sr = sf.read(file_path)

        if len(y.shape) > 1:
            y = y.mean(axis=1)

        if sr != 16000:
            y = librosa.resample(y, orig_sr=sr, target_sr=16000)

        y = y[:16000 * 6]  # 6 sec limit

        inputs = processor(y, sampling_rate=16000, return_tensors="pt", padding=True)
        input_values = inputs.input_values.to(device)

        with torch.no_grad():
            outputs = model(input_values)

        emb = outputs.last_hidden_state.mean(dim=1).squeeze().cpu().numpy()

        del inputs, input_values, outputs
        torch.cuda.empty_cache()

        return emb

    except Exception as e:
        print("Error:", file_path, e)
        torch.cuda.empty_cache()
        return None


# =========================
# MAIN FUNCTION
# =========================
def process_ravdess(ravdess_dir):
    X = []
    y = []

    for root, _, files in os.walk(ravdess_dir):
        for file in files:
            if not file.endswith(".wav"):
                continue

            label = parse_label(file)
            if label is None:
                continue

            path = os.path.join(root, file)

            feat = extract_wav2vec(path)

            if feat is None:
                continue

            X.append(feat)
            y.append(label)

    X = np.array(X)
    y = np.array(y)

    # Create Data folder if missing
    os.makedirs("Data", exist_ok=True)

    np.save("Data/X_ravdess_wav2vec.npy", X)
    np.save("Data/y_ravdess_wav2vec.npy", y)

    print("RAVDESS wav2vec shape:", X.shape)


# =========================
# RUN
# =========================
if __name__ == "__main__":
    process_ravdess("Data/RAVDESS")