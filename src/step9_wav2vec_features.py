import os
import torch
import librosa
import numpy as np
import pandas as pd
import soundfile as sf
from tqdm import tqdm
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
# FEATURE EXTRACTION (FAST + SAFE)
# =========================
def extract_wav2vec_features(file_path):
    try:
        # Faster loading
        y, sr = sf.read(file_path)

        # Convert stereo → mono
        if len(y.shape) > 1:
            y = y.mean(axis=1)

        # Resample
        if sr != 16000:
            y = librosa.resample(y, orig_sr=sr, target_sr=16000)

        # 🔥 SPEED BOOST (limit audio length)
        y = y[:16000 * 6]   # 6 seconds (fast + effective)

        inputs = processor(y, sampling_rate=16000, return_tensors="pt", padding=True)
        input_values = inputs.input_values.to(device)

        with torch.no_grad():
            outputs = model(input_values)

        embeddings = outputs.last_hidden_state.mean(dim=1).squeeze().cpu().numpy()

        # 🔥 FREE GPU MEMORY
        del inputs, input_values, outputs
        torch.cuda.empty_cache()

        return embeddings

    except RuntimeError as e:
        print("⚠️ GPU error, skipping:", file_path)
        torch.cuda.empty_cache()
        return None

    except Exception as e:
        print("❌ Error:", file_path, e)
        return None


# =========================
# MAIN PIPELINE
# =========================
def extract_all_wav2vec(chunks_dir, labels_csv):
    df = pd.read_csv(labels_csv)

    X = []
    y = []

    for i, row in tqdm(df.iterrows(), total=len(df), desc="Processing Audio"):
        file_path = os.path.join(chunks_dir, row["file"])
        label = row["label"]

        if not os.path.exists(file_path):
            continue

        feat = extract_wav2vec_features(file_path)

        if feat is None:
            continue

        X.append(feat)
        y.append(label)

        # 🔥 SAVE PROGRESS EVERY 200 FILES
        if i % 200 == 0 and i != 0:
            np.save("Data/X_partial.npy", np.array(X))
            np.save("Data/y_partial.npy", np.array(y))
            print(f"✅ Saved progress at {i}")

    X = np.array(X)
    y = np.array(y)

    # =========================
    # FINAL SAVE
    # =========================
    np.save("Data/X_apollo_wav2vec.npy", X)
    np.save("Data/y_apollo_wav2vec.npy", y)

    print("\n🔥 FINAL OUTPUT")
    print("Shape:", X.shape)


# =========================
# RUN
# =========================
if __name__ == "__main__":
    extract_all_wav2vec(
        chunks_dir="Data/Apollo_Chunks",
        labels_csv="Data/labels.csv"
    )