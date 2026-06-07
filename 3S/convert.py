import json
import pandas as pd
import os

# daftar file JSON
json_files = ["AttentionResUNet_history.json", "ResUnet_history.json", "AttentionUnet_history.json", "UNet_history.json"]

for file in json_files:
    # baca JSON
    with open(file, "r") as f:
        data = json.load(f)
    
    # ubah ke DataFrame
    df = pd.DataFrame(data)
    
    # tambah kolom epoch (mulai dari 1)
    df.insert(0, "epoch", range(1, len(df) + 1))
    
    # nama file CSV (ganti ekstensi)
    csv_file = os.path.splitext(file)[0] + ".csv"
    
    # simpan ke CSV
    df.to_csv(csv_file, index=False)
    
    print(f"Saved: {csv_file}")