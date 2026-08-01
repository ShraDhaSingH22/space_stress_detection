# run_pipeline.py

import os
from step1_vad_segmentation import get_speech_segments
from step2_create_chunks import save_chunks
from step3_labeling import label_segments

apollo_dir = "Data/apollo"          # folder with 58 wav files
out_dir = "Data/Apollo_Chunks"

all_chunks = 0

for file in os.listdir(apollo_dir):
    if not file.endswith(".wav"):
        continue

    audio_path = os.path.join(apollo_dir, file)
    print(f"\nProcessing file: {file}")

    segments, y, sr = get_speech_segments(audio_path)

    # Save chunks (append mode)
    save_chunks(segments, y, sr, out_dir, file)

print("\nAll files processed!")

# Label after all chunks are created
label_segments(out_dir, "Data/labels.csv")