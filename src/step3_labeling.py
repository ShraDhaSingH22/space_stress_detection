import pandas as pd

stress_ranges = [
    (600, 900),
    (1800, 2100),
]

def label_segments(chunks_dir, output_csv):
    
    meta = pd.read_csv(f"{chunks_dir}/metadata.csv")
    
    labels = []
    
    for _, row in meta.iterrows():
        start = row["start_sec"]
        end = row["end_sec"]
        
        label = 0
        
        for s, e in stress_ranges:
            if (start < e) and (end > s):
                label = 1
        
        labels.append(label)
    
    meta["label"] = labels
    meta.to_csv(output_csv, index=False)
    
    print("Labels saved:", output_csv)