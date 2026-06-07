import os
import glob
import numpy as np
import nibabel as nib
from tqdm import tqdm

# ==========================================
# 1. KONFIGURASI PATH & PARAMETER UTAMA
# ==========================================
INPUT_DIR = "training_data_additional"

# PENTING: Ubah SLICE_WINDOW sesuai kebutuhan eksperimen Anda!
# SLICE_WINDOW = 1 --> Akan menghasilkan 3 Slices (z-1, z, z+1) -> 12 Channels
# SLICE_WINDOW = 2 --> Akan menghasilkan 5 Slices (z-2, z-1, z, z+1, z+2) -> 20 Channels
SLICE_WINDOW = 1  

# Sesuaikan nama folder output agar tidak tertukar antara 3 slices dan 5 slices
OUTPUT_DIR = f"brats25d_{2*SLICE_WINDOW + 1}slices_preprocessed" 
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ==========================================
# 2. FUNGSI NORMALISASI (BUG-FREE)
# ==========================================
def normalize_volume(volume):
    """ 
    Percentile-clipped Z-score normalization HANYA pada area jaringan otak.
    Latar belakang (background) akan tetap dipertahankan pada nilai absolut 0.
    """
    mask = volume > 0
    if mask.sum() > 0:
        brain_pixels = volume[mask]
        
        # Cari nilai persentil 1% dan 99%
        p1 = np.percentile(brain_pixels, 1)
        p99 = np.percentile(brain_pixels, 99)
        
        # Lakukan clipping HANYA pada piksel otak untuk menghilangkan outlier/artefak
        brain_pixels_clipped = np.clip(brain_pixels, a_min=p1, a_max=p99)
        
        # Hitung Mean dan Std dari piksel yang sudah bersih
        mean = brain_pixels_clipped.mean()
        std = brain_pixels_clipped.std()
        
        # Terapkan Z-score kembali HANYA ke area mask (otak)
        volume[mask] = (brain_pixels_clipped - mean) / (std + 1e-8)
        
    return volume


# ==========================================
# 3. FUNGSI UTAMA PREPROCESSING
# ==========================================
def preprocess_dataset():
    patient_dirs = sorted(glob.glob(os.path.join(INPUT_DIR, "BraTS-GLI-*")))
    print(f"Ditemukan {len(patient_dirs)} pasien.")
    print(f"Memulai preprocessing untuk {2*SLICE_WINDOW + 1} Slices 2.5D (Hybrid Strategy)...")

    modalities = ['-t1c.nii', '-t1n.nii', '-t2f.nii', '-t2w.nii']
    seg_suffix = '-seg.nii'
    
    saved_slices_count = 0

    for p_dir in tqdm(patient_dirs, desc="Memproses Pasien"):
        patient_id = os.path.basename(p_dir)
        
        # --- A. Muat dan Normalisasi Gambar Anatomi (4 Modalitas) ---
        volumes = []
        for mod in modalities:
            path = os.path.join(p_dir, f"{patient_id}{mod}")
            if not os.path.exists(path):
                path = path + '.gz' # Coba tambahkan ekstensi .gz jika file uncompressed tidak ada
            
            # Load sebagai float32 dan terapkan normalisasi baru
            vol = nib.load(path).get_fdata().astype(np.float32)
            vol = normalize_volume(vol) 
            volumes.append(vol)
            
        volumes = np.stack(volumes, axis=0) # Bentuk: (4, H, W, D)
        
        # --- B. Muat Label Segmentasi (Mask Ground Truth) ---
        mask_path = os.path.join(p_dir, f"{patient_id}{seg_suffix}")
        if not os.path.exists(mask_path):
            mask_path = mask_path + '.gz'
            
        mask = nib.load(mask_path).get_fdata().astype(np.uint8)
        
        # --- C. Iterasi Pemotongan Sumbu Z (Axial Slices) ---
        _, _, _, D = volumes.shape
        
        for z in range(SLICE_WINDOW, D - SLICE_WINDOW):
            center_slice = volumes[0, :, :, z] # Ambil modalitas pertama (T1c) sebagai patokan
            y_mask = mask[:, :, z] # Mask selalu diambil dari irisan tengah
            
            # FILTER 1: Buang irisan yang tidak memiliki cukup jaringan otak (kurang dari 500 px)
            if np.count_nonzero(center_slice) < 500: 
                continue
                
            # FILTER 2: STRATEGI HYBRID NEGATIVE SAMPLING (Fokus Tumor)
            # Cek apakah irisan ini memiliki APAPUN selain background (Label 1, 2, 3, atau 4)
            has_lesion = np.count_nonzero(y_mask > 0) > 0
            
            if not has_lesion:
                # Jika irisan ini SEHAT TOTAL, buang 70%.
                # Pertahankan 30% secara acak sebagai "Negative Control" bagi model.
                if np.random.rand() > 0.30: 
                    continue
            
            # --- D. Penggabungan Format 2.5D ---
            # Jika lolos filter (karena ada lesi, ATAU masuk kuota 30% sehat), susun tensornya
            z_start = z - SLICE_WINDOW
            z_end = z + SLICE_WINDOW + 1
            slices = volumes[:, :, :, z_start:z_end] 
            
            # Transpose & Reshape dari (Channels, H, W, Slices) menjadi (Channels * Slices, H, W)
            C, H, W, S = slices.shape
            x_25d = slices.transpose(0, 3, 1, 2).reshape(C * S, H, W)
            
            # --- E. Simpan ke Format NPZ (Compressed) ---
            filename = f"{patient_id}_slice_{z:03d}.npz"
            save_path = os.path.join(OUTPUT_DIR, filename)
            
            np.savez_compressed(save_path, image=x_25d, mask=y_mask)
            saved_slices_count += 1

    print("\n" + "="*50)
    print(f"PREPROCESSING SELESAI!")
    print(f"Total Slice Disimpan  : {saved_slices_count:,}")
    print(f"Lokasi Folder Output  : {OUTPUT_DIR}/")
    print("="*50)

# ==========================================
# 4. EKSEKUSI
# ==========================================
if __name__ == "__main__":
    preprocess_dataset()