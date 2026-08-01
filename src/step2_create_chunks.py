# step2_create_chunks.py

import os
import soundfile as sf

def save_chunks(segments, y, sr, out_dir, source_file,
                min_sec=20, max_sec=40):
    
    import csv
    os.makedirs(out_dir, exist_ok=True)
    
    metadata_path = os.path.join(out_dir, "metadata.csv")
    write_header = not os.path.exists(metadata_path)
    
    existing = len([f for f in os.listdir(out_dir) if f.endswith(".wav")])
    chunk_id = existing
    
    with open(metadata_path, "a", newline="") as f:
        writer = csv.writer(f)
        
        if write_header:
            writer.writerow(["file", "source", "start_sec", "end_sec"])
        
        for start, end in segments:
            start_sec = start * 0.03
            end_sec = end * 0.03
            
            start_sample = int(start_sec * sr)
            end_sample = int(end_sec * sr)
            
            duration = end_sec - start_sec
            
            if duration < min_sec:
                continue
            
            segment = y[start_sample:end_sample]
            chunk_size = int(max_sec * sr)
            
            for i in range(0, len(segment), chunk_size):
                chunk = segment[i:i+chunk_size]
                
                if len(chunk) < min_sec * sr:
                    continue
                
                filename = f"chunk_{chunk_id}.wav"
                path = os.path.join(out_dir, filename)
                
                import soundfile as sf
                sf.write(path, chunk, sr)
                
                # Save real timestamps
                writer.writerow([filename, source_file,
                                 start_sec, end_sec])
                
                chunk_id += 1