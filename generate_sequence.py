import os
import glob
from typing import Dict

import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# =============================================================================
# 1. KONFIGURASI PASIEN TARGET UNTUK SKRIPSI
# =============================================================================

TARGETS_3S = {
    "Best": "BraTS-GLI-00005-101",
    "Average": "BraTS-GLI-00027-100",
    "Worst": "BraTS-GLI-00033-100"
}

TARGETS_5S = {
    "Best": "BraTS-GLI-00005-101",
    "Average": "BraTS-GLI-00005-100",
    "Worst": "BraTS-GLI-00006-100"
}

MODELS = ["U-Net", "ResU-Net", "Attention U-Net", "Attention ResU-Net"]


# =============================================================================
# 2. FUNGSI UTILITAS & RENDERING WARNA KLINIS (WT, TC, ET)
# =============================================================================

def get_best_z_slice(gt_vol: np.ndarray) -> int:
    """Mencari irisan (slice) yang memiliki jumlah piksel tumor terbanyak"""
    if gt_vol is not None:
        # gt_vol berformat (D, H, W), jadi kita jumlahkan pada sumbu H dan W
        tumor_pixels_per_slice = np.sum(gt_vol > 0, axis=(1, 2))
        return int(np.argmax(tumor_pixels_per_slice))
    return 75 # Fallback ke tengah jika tidak ada GT

def create_clinical_overlay(bg_slice: np.ndarray, pred_slice: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """
    Membuat overlay dengan menggabungkan label menjadi region klinis (WT, TC, ET).
    Label 4 (RC) otomatis diabaikan (transparan).
    """
    mask = bg_slice > 0
    bg_norm = np.zeros_like(bg_slice)
    if mask.sum() > 0:
        p1, p99 = np.percentile(bg_slice[mask], 1), np.percentile(bg_slice[mask], 99)
        clipped = np.clip(bg_slice, p1, p99)
        bg_norm = (clipped - clipped.min()) / (clipped.max() - clipped.min() + 1e-8)
        
    overlay = (np.stack([bg_norm]*3, axis=-1) * 255).astype(np.uint8)
    
    if pred_slice is None:
        return overlay
        
    wt_mask = (pred_slice == 1) | (pred_slice == 2) | (pred_slice == 3)
    tc_mask = (pred_slice == 1) | (pred_slice == 3)
    et_mask = (pred_slice == 3)
    
    if wt_mask.any():
        overlay[wt_mask] = (overlay[wt_mask] * (1 - alpha) + np.array([0, 255, 0]) * alpha).astype(np.uint8)
        
    if tc_mask.any():
        base_tc = (np.stack([bg_norm[tc_mask]]*3, axis=-1) * 255).astype(np.uint8)
        overlay[tc_mask] = (base_tc * (1 - alpha) + np.array([255, 0, 0]) * alpha).astype(np.uint8)
        
    if et_mask.any():
        base_et = (np.stack([bg_norm[et_mask]]*3, axis=-1) * 255).astype(np.uint8)
        overlay[et_mask] = (base_et * (1 - alpha) + np.array([0, 0, 255]) * alpha).astype(np.uint8)
        
    return overlay

def plot_and_save_slice(category: str, pat_id: str, z: int, flair_slice: np.ndarray, gt_slice: np.ndarray, preds: Dict[str, np.ndarray], save_dir: str):
    """Mencetak 1 gambar 2x3 Grid (FLAIR, GT, dan 4 Model) untuk irisan spesifik."""
    fig = plt.figure(figsize=(12, 8))
    gs = fig.add_gridspec(2, 3)
    axes = [
        fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2]),
        fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1]), fig.add_subplot(gs[1, 2])
    ]
    
    axes[0].imshow(create_clinical_overlay(flair_slice, None))
    axes[0].set_title(f"MRI (FLAIR) - Slice {z}")
    axes[0].axis('off')
    
    if gt_slice is not None:
        axes[1].imshow(create_clinical_overlay(flair_slice, gt_slice))
    axes[1].set_title("Ground Truth (Clinical Regions)")
    axes[1].axis('off')
    
    ax_idx = 2
    for m_name in MODELS:
        if m_name in preds and preds[m_name] is not None:
            axes[ax_idx].imshow(create_clinical_overlay(flair_slice, preds[m_name]))
            axes[ax_idx].set_title(f"Pred: {m_name}")
        else:
            axes[ax_idx].set_title(f"Pred: {m_name} (No Data)")
        axes[ax_idx].axis('off')
        ax_idx += 1

    legend_elements = [
        mpatches.Patch(color=[0, 1, 0], label='Whole Tumor (WT)'),
        mpatches.Patch(color=[1, 0, 0], label='Tumor Core (TC)'),
        mpatches.Patch(color=[0, 0, 1], label='Enhancing Tumor (ET)'),
    ]
    fig.text(0.5, 0.08, f"*Pasien: {pat_id} ({category} Case) | Z-Axis: {z}\n*Visualisasi bersifat hierarkis (WT mencakup area Hijau+Merah+Biru).", 
             ha='center', fontsize=10, style='italic', color='#333333')
    fig.legend(handles=legend_elements, loc='lower center', ncol=3, bbox_to_anchor=(0.5, 0.02), fontsize=11)
    
    plt.tight_layout(rect=[0, 0.10, 1, 1]) 
    os.makedirs(save_dir, exist_ok=True)
    
    filename = f"{category}_{pat_id}_slice_{z:03d}.png"
    plt.savefig(os.path.join(save_dir, filename), dpi=300)
    plt.close()


# =============================================================================
# 3. PIPELINE EKSTRAKTOR UTAMA
# =============================================================================

def extract_sequence(target_dict: dict, root_dir: str, output_base: str):
    """Mengekstrak 5 irisan berurutan dari daftar pasien target."""
    test_root_dir = "./test_dataset"
    raw_pred_dir = os.path.join(output_base, "raw_predictions")
    save_dir = os.path.join(output_base, "selected_sequence")
    
    print(f"\n[{root_dir.upper()}] Memulai Ekstraksi Sequence...")
    os.makedirs(save_dir, exist_ok=True)
    
    for category, pat_id in target_dict.items():
        print(f"  => Memproses {category} Case: {pat_id}")
        pat_dir = os.path.join(test_root_dir, pat_id)
        
        # 1. Load FLAIR Asli & Transpose ke (D, H, W)
        flair_matches = glob.glob(os.path.join(pat_dir, "*t2f.nii*"))
        flair_vol = nib.load(flair_matches[0]).get_fdata().astype(np.float32)
        flair_vol = np.transpose(flair_vol, (2, 0, 1)) # [REVISI]: Agar orientasi sama dengan hasil prediksi
        
        # 2. Load Ground Truth & Transpose ke (D, H, W)
        gt_matches = glob.glob(os.path.join(pat_dir, "*seg.nii*"))
        if gt_matches:
            gt_vol = nib.load(gt_matches[0]).get_fdata().astype(np.uint8)
            gt_vol = np.transpose(gt_vol, (2, 0, 1)) # [REVISI]
        else:
            gt_vol = None
        
        # 3. Cari Z-Axis Tengah
        best_z = get_best_z_slice(gt_vol)
        
        # 4. Load Raw Predictions (.nii.gz) milik 4 Model
        pred_vols = {}
        for m_name in MODELS:
            m_clean = m_name.replace(" ", "_")
            pred_path = os.path.join(raw_pred_dir, f"{pat_id}_{m_clean}.nii.gz")
            if os.path.exists(pred_path):
                pred_vols[m_name] = nib.load(pred_path).get_fdata().astype(np.uint8)
            else:
                pred_vols[m_name] = None
                print(f"     [AWAS] Prediksi {m_name} tidak ditemukan untuk pasien ini!")

        # 5. Loop 5 Irisan Berurutan (Z-2 sampai Z+2)
        start_z = max(0, best_z - 2)
        end_z = min(flair_vol.shape[0] - 1, best_z + 2) # [REVISI]: Batas Z sekarang ada di index 0
        
        for z in range(start_z, end_z + 1):
            # [REVISI]: Cara mengambil irisan sekarang adalah index terdepan [z, :, :]
            flair_slice = flair_vol[z, :, :]
            gt_slice = gt_vol[z, :, :] if gt_vol is not None else None
            
            slice_preds_2d = {}
            for m_name in MODELS:
                if pred_vols[m_name] is not None:
                    slice_preds_2d[m_name] = pred_vols[m_name][z, :, :]
            
            plot_and_save_slice(category, pat_id, z, flair_slice, gt_slice, slice_preds_2d, save_dir)
            print(f"     - Rendered Slice {z}")

if __name__ == "__main__":
    print("="*60)
    print("SUTRADARA VISUALISASI AKTIF: GENERATE SEQUENCE")
    print("="*60)
    
    extract_sequence(TARGETS_3S, "3 Slices", "./output_3S")
    extract_sequence(TARGETS_5S, "5 Slices", "./output_5S")
    
    print("\n" + "="*60)
    print("[SELESAI] Silakan periksa folder 'output_3S/selected_sequence' dan 'output_5S/selected_sequence'!")
    print