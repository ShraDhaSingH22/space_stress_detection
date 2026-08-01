# step1_vad_segmentation.py

import webrtcvad
import librosa
import numpy as np

def get_speech_segments(audio_path, sr=16000):
    print(f"Processing: {audio_path}")
    
    y, sr = librosa.load(audio_path, sr=sr)
    vad = webrtcvad.Vad(3)  # aggressive mode
    
    frame_duration = 0.03  # 30 ms
    frame_length = int(sr * frame_duration)
    
    pcm = (y * 32767).astype(np.int16)
    
    speech_flags = []
    
    for i in range(0, len(pcm) - frame_length, frame_length):
        frame = pcm[i:i+frame_length].tobytes()
        speech_flags.append(vad.is_speech(frame, sr))
    
    segments = []
    start = None
    
    for i, flag in enumerate(speech_flags):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            segments.append((start, i))
            start = None
    
    return segments, y, sr