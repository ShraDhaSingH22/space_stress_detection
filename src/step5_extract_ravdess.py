import os
import numpy as np
from utils import extract_features

# Emotion mapping (IMPORTANT)
EMOTION_MAP = {
    "01": 0,  # neutral → normal
    "02": 0,  # calm → normal
    "03": 0,  # happy → normal
    "04": 0,  # sad → normal
    "05": 1,  # angry → stress
    "06": 1,  # fearful → stress
    "07": 1,  # disgust → stress
    "08": 0   # surprise → normal
}

def parse_label(filename):
    parts = filename.split("-")
    emotion = parts[2]
    return EMOTION_MAP.get(emotion, None)

def extract_ravdess_features(ravdess_dir):
    
    X = []
    y = []
    
    for root, _, files in os.walk(ravdess_dir):
        for file in files:
            if not file.endswith(".wav"):
                continue
            
            label = parse_label(file)
            if label is None:
                continue
            
            file_path = os.path.join(root, file)
            
            try:
                feat = extract_features(file_path)
                X.append(feat)
                y.append(label)
            except Exception as e:
                print("Error:", file, e)
    
    X = np.array(X)
    y = np.array(y)
    
    np.save("../Data/X_ravdess.npy", X)
    np.save("../Data/y_ravdess.npy", y)
    
    print("RAVDESS shape:", X.shape)
    print("Normal:", (y==0).sum(), "Stress:", (y==1).sum())


if __name__ == "__main__":
    extract_ravdess_features("../Data/RAVDESS")