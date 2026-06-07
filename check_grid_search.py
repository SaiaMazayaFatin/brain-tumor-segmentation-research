import os
import glob
import torch
import numpy as np
import nibabel as nib
from scipy.ndimage import label, generate_binary_structure
from scipy.spatial.distance import directed_hausdorff

# --- IMPORT ARSITEKTUR UNET DARI FILE SEBELUMNYA ---
# (Pastikan file ini berada di folder yang sama dengan inference_revision.py)
from inference_revision import UNet25D, load_brats_patient_with_gt, extract_25d_stack_padded

def compute_dice(pred: np.ndarray, gt: np.ndarray) -> float:
    intersection = np.logical_and(pred, gt).sum()
    total = pred.sum() + gt.sum()
    return (2.0 * intersection) / total if total > 0 else 1.0

def compute_hd95(pred: np.ndarray, gt: np.ndarray) -> float:
    if pred.sum() == 0 and gt.sum() == 0: return 0.0
    if pred.sum() == 0 or gt.sum() == 0: return 373.0
    pred_pts, gt_pts = np.argwhere(pred), np.argwhere(gt)
    return max(directed_hausdorff(pred_pts, gt_pts)[0], directed_hausdorff(gt_pts, pred_pts)[0])

def apply_cca_threshold(pred_mask: np.ndarray, min_size: int) -> np.ndarray:
    """Menghapus pulau voxel yang ukurannya di bawah min_size."""
    if min_size <= 0: return pred_mask
    
    s = generate_binary_structure(3, 3)
    labeled_array, num_features = label(pred_mask > 0, structure=s)
    cleaned_mask = np.zeros_like(pred_mask)
    
    for i in range(1, num_features + 1):
        component = (labeled_array == i)
        if component.sum() >= min_size:
            cleaned_mask[component] = pred_mask[component]
    return cleaned_mask

def compute_lesion_wise_metrics(pred: np.ndarray, gt: np.ndarray) -> float:
    """Menghitung L-DSC secara murni."""
    if pred.sum() == 0 and gt.sum() == 0: return 1.0
    if gt.sum() == 0 and pred.sum() > 0: return 0.0
    
    gt_labels, num_gt = label(gt)
    pred_labels, num_pred = label(pred)
    lesion_dscs = []
    
    for i in range(1, num_gt + 1):
        gt_lesion = (gt_labels == i)
        if (pred & gt_lesion).sum() > 0:
            lesion_dscs.append(compute_dice(pred, gt_lesion))
        else:
            lesion_dscs.append(0.0)
            
    for j in range(1, num_pred + 1):
        pred_lesion = (pred_labels == j)
        if (pred_lesion & gt).sum() == 0:
            lesion_dscs.append(0.0)
            
    return float(np.mean(lesion_dscs)) if lesion_dscs else 0.0

def run_grid_search(model_name: str, model_path: str, dataset_dir: str, thresholds: list, num_slices: int, use_residual: bool, use_attention: bool, max_patients: int = 3):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n🚀 Menguji Model: {model_name} ({num_slices} Slices) di {device}")
    
    # Load Model dengan argumen yang dinamis sesuai loop
    model = UNet25D(in_channels=4*num_slices, num_classes=5, use_residual=use_residual, use_attention=use_attention)
    state_dict = torch.load(model_path, map_location="cpu")
    cleaned_dict = { (k[7:] if k.startswith("module.") else k): v for k, v in (state_dict.get("state_dict", state_dict)).items() }
    model.load_state_dict(cleaned_dict, strict=True)
    model.to(device)
    model.eval()

    patient_dirs = sorted([os.path.join(dataset_dir, d) for d in os.listdir(dataset_dir) if os.path.isdir(os.path.join(dataset_dir, d))])
    
    for p_dir in patient_dirs[:max_patients]:
        pat_id = os.path.basename(p_dir)
        print(f"\n  [Pasien: {pat_id}]")
        
        volume_3d, gt_3d = load_brats_patient_with_gt(p_dir)
        if gt_3d is None: continue
            
        C, D, H, W = volume_3d.shape
        pad_size = num_slices // 2
        padded_vol = torch.nn.functional.pad(volume_3d.unsqueeze(0), (0,0, 0,0, pad_size, pad_size), mode='replicate').squeeze(0)
        pred_3d_raw = np.zeros((D, H, W), dtype=np.uint8)
        
        with torch.no_grad():
            for d in range(D):
                input_25d = extract_25d_stack_padded(padded_vol, d, num_slices).unsqueeze(0).to(device)
                logits = model(input_25d)
                pred_3d_raw[d] = torch.argmax(torch.nn.functional.softmax(logits, dim=1), dim=1)[0].cpu().numpy()
                
        for min_size in thresholds:
            pred_filtered = np.zeros_like(pred_3d_raw)
            for class_idx in [1, 2, 3]: 
                class_mask = (pred_3d_raw == class_idx)
                pred_filtered[apply_cca_threshold(class_mask, min_size) > 0] = class_idx
                
            regions = {
                "WT": (np.isin(pred_filtered, [1,2,3]), np.isin(gt_3d, [1,2,3])),
                "TC": (np.isin(pred_filtered, [1,3]), np.isin(gt_3d, [1,3])),
                "ET": (pred_filtered == 3, gt_3d == 3)
            }
            
            avg_g_dsc, avg_l_dsc = 0, 0
            for reg, (p_mask, g_mask) in regions.items():
                avg_g_dsc += compute_dice(p_mask, g_mask)
                avg_l_dsc += compute_lesion_wise_metrics(p_mask, g_mask)
                
            # Miku buat outputnya lebih padat agar tidak memenuhi terminal
            print(f"    > Threshold {min_size:3} Voxel | Avg G-DSC: {(avg_g_dsc/3)*100:.2f}% | Avg L-DSC: {(avg_l_dsc/3)*100:.2f}%")


if __name__ == "__main__":
    # --- KONFIGURASI UTAMA ---
    TEST_DIR = "./test_dataset"                  
    THRESHOLDS = [0, 25, 50, 75, 100, 125, 150, 175, 200, 225, 250, 275, 300, 325, 350, 375, 400, 425, 450, 475, 500]  
    SLICE_RUNS = [3, 5] # Menguji 3 slices dan 5 slices sekaligus
    
    print("="*60)
    print("🔍 FASE 2: GRID SEARCH OPTIMASI THRESHOLD CCA 🔍")
    print("="*60)

    for num_slices in SLICE_RUNS:
        base_dir = f"./models/{num_slices}S"
        
        # Spesifikasi 4 Model Ablation
        specs = [
            ("U-Net", False, False, f"best_UNet_{num_slices}S.pth"),
            ("ResU-Net", True, False, f"best_ResUNet_{num_slices}S.pth"),
            ("Attention U-Net", False, True, f"best_AttentionUNet_{num_slices}S.pth"),
            ("Attention ResU-Net", True, True, f"best_AttentionResUNet_{num_slices}S.pth"),
        ]
        
        print(f"\n\n{'='*60}\nMEMULAI PENCARIAN UNTUK ARSITEKTUR {num_slices} SLICES\n{'='*60}")
        
        for m_name, res, att, file_name in specs:
            model_path = os.path.join(base_dir, file_name)
            
            if os.path.exists(model_path):
                # Eksekusi fungsi pencarian untuk model ini
                run_grid_search(
                    model_name=m_name,
                    model_path=model_path,
                    dataset_dir=TEST_DIR,
                    thresholds=THRESHOLDS,
                    num_slices=num_slices,
                    use_residual=res,
                    use_attention=att,
                    max_patients=3 # Batasi 3 pasien pertama agar cepat
                )
            else:
                print(f"\n[WARNING] Bobot {m_name} ({num_slices}S) tidak ditemukan di {model_path}. Dilewati.")