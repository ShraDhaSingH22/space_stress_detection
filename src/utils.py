# src/utils.py

import numpy as np
import librosa

def extract_features(file_path, sr=16000):
    y, sr = librosa.load(file_path, sr=sr)

    # Trim silence
    y, _ = librosa.effects.trim(y)

    # MFCC
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    mfcc_mean = np.mean(mfcc, axis=1)
    mfcc_std = np.std(mfcc, axis=1)

    # Chroma
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    chroma_mean = np.mean(chroma, axis=1)

    # Spectral features
    spec_centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
    spec_bandwidth = np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr))
    rolloff = np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr))
    zcr = np.mean(librosa.feature.zero_crossing_rate(y))

    # Energy
    rms = np.mean(librosa.feature.rms(y=y))

    # Combine all features
    features = np.hstack([
        mfcc_mean,
        mfcc_std,
        chroma_mean,
        spec_centroid,
        spec_bandwidth,
        rolloff,
        zcr,
        rms
    ])

    return features