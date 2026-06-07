import os
import glob
import random
import shutil
from tqdm import tqdm

# ==========================================
# 1. FUNGSI PEMISAHAN DATA (PATIENT-LEVEL SPLIT)
# ==========================================
def split_dataset(source_dir, output_dir, train_ratio=0.8, seed=42):
    print(f"\n=== Memulai Pemisahan Data (Patient-Level Split) ===")
    print(f"Sumber Data : {source_dir}")
    print(f"Target Split: {output_dir}")
    
    train_dir = os.path.join(output_dir, 'train')
    val_dir = os.path.join(output_dir, 'val')
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(val_dir, exist_ok=True)

    all_files = glob.glob(os.path.join(source_dir, "*.npz"))
    if not all_files:
        print(f"❌ ERROR: Tidak ada file .npz ditemukan di {source_dir}")
        return False
    
    # Kelompokkan file berdasarkan Patient ID
    patient_files = {}
    for filepath in all_files:
        filename = os.path.basename(filepath)
        patient_id = filename.split('_slice_')[0]
        if patient_id not in patient_files:
            patient_files[patient_id] = []
        patient_files[patient_id].append(filepath)

    unique_patients = list(patient_files.keys())
    random.seed(seed)
    random.shuffle(unique_patients)

    # Tentukan batas indeks untuk rasio training (80%)
    split_idx = int(len(unique_patients) * train_ratio)
    train_patients = set(unique_patients[:split_idx])

    # Pindahkan file (Menggunakan shutil.move untuk menghemat disk space Kaggle)
    for patient_id, filepaths in tqdm(patient_files.items(), desc="Memindahkan file"):
        target_folder = train_dir if patient_id in train_patients else val_dir
        for filepath in filepaths:
            filename = os.path.basename(filepath)
            target_path = os.path.join(target_folder, filename)
            shutil.move(filepath, target_path)

    print("✅ Pemisahan data selesai!")
    return True

# ==========================================
# 2. FUNGSI VERIFIKASI DATA LEAKAGE
# ==========================================
def check_data_leakage(split_dir):
    print("\n=== Memulai Verifikasi Data Leakage ===")
    
    train_dir = os.path.join(split_dir, 'train')
    val_dir = os.path.join(split_dir, 'val')
    
    train_files = glob.glob(os.path.join(train_dir, "*.npz"))
    val_files = glob.glob(os.path.join(val_dir, "*.npz"))
    
    print(f"Total file di Training  : {len(train_files):,}")
    print(f"Total file di Validation: {len(val_files):,}")
    
    if len(train_files) == 0 or len(val_files) == 0:
        print("❌ Peringatan: Salah satu atau kedua folder kosong!")
        return

    train_patients = set()
    for f in train_files:
        filename = os.path.basename(f)
        patient_id = filename.split('_slice_')[0]
        train_patients.add(patient_id)
        
    val_patients = set()
    for f in val_files:
        filename = os.path.basename(f)
        patient_id = filename.split('_slice_')[0]
        val_patients.add(patient_id)
        
    print(f"Total Pasien Unik di Training  : {len(train_patients)}")
    print(f"Total Pasien Unik di Validation: {len(val_patients)}")
    
    leaked_patients = train_patients.intersection(val_patients)
    
    print("\n=== Hasil Verifikasi ===")
    if len(leaked_patients) == 0:
        print("✅ STATUS: AMAN!")
        print("Tidak ditemukan data leakage. Pasien di Training dan Validation 100% terpisah.\n")
    else:
        print("❌ STATUS: BAHAYA (DATA LEAKAGE TERDETEKSI)!")
        print(f"Ditemukan {len(leaked_patients)} pasien yang berada di kedua folder.")
        for pid in leaked_patients:
            print(f" - {pid}")

# ==========================================
# 3. EKSEKUSI UTAMA (CONTROLLER)
# ==========================================
if __name__ == "__main__":
    # --- KONFIGURASI MUDAH ---
    # Ubah mode ini menjadi "3" atau "5" sesuai data yang ingin Anda proses
    MODE_SLICES = 5  

    if MODE_SLICES == 3:
        SOURCE_DIR = "brats25d_3slices_preprocessed"
        SPLIT_DIR = "dataset_split_3slices"
    elif MODE_SLICES == 5:
        SOURCE_DIR = "brats25d_5slices_preprocessed"
        SPLIT_DIR = "dataset_split_5slices"
    else:
        raise ValueError("Mode tidak valid. Pilih 3 atau 5.")

    # 1. Jalankan Split
    is_success = split_dataset(SOURCE_DIR, SPLIT_DIR, train_ratio=0.8, seed=42)
    
    # 2. Jika Split sukses, otomatis jalankan Verifikasi
    if is_success:
        check_data_leakage(SPLIT_DIR)