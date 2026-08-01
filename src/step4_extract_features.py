import os
import numpy as np
import pandas as pd
from utils import extract_features

def extract_all_features(chunks_dir, labels_csv):
    
    df = pd.read_csv(labels_csv)
    
    X = []
    y = []
    
    for i, row in df.iterrows():
        file_path = os.path.join(chunks_dir, row["file"])
        label = row["label"]
        
        try:
            features = extract_features(file_path)
            X.append(features)
            y.append(label)
        except Exception as e:
            print("Error:", e)
            continue
    
    X = np.array(X)
    y = np.array(y)
    
    np.save("../Data/X_apollo.npy", X)
    np.save("../Data/y_apollo.npy", y)
    
    print("Feature shape:", X.shape)


if __name__ == "__main__":
    extract_all_features(
        chunks_dir="../Data/Apollo_Chunks",
        labels_csv="../Data/labels.csv"
    )