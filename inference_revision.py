import os
import glob
import json
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import nibabel as nib
from scipy.spatial.distance import directed_hausdorff
from scipy.ndimage import label, generate_binary_structure


# =============================================================================
# 1. ARSITEKTUR U-NET (A - Clean)
# =============================================================================

class DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, use_final_relu: bool = True):
        super().__init__()
        layers: List[nn.Module] = [
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
        ]
        if use_final_relu:
            layers.append(nn.ReLU(inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)

class ResidualBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = DoubleConv(in_ch, out_ch, use_final_relu=False)
        self.shortcut = nn.Identity()
        if in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, bias=False),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.conv(x) + self.shortcut(x))

class AttentionGate(nn.Module):
    def __init__(self, F_g: int, F_l: int, F_int: int):
        super().__init__()
        self.W_g = nn.Sequential(nn.Conv2d(F_g, F_int, 1, bias=False), nn.BatchNorm2d(F_int))
        self.W_x = nn.Sequential(nn.Conv2d(F_l, F_int, 1, bias=False), nn.BatchNorm2d(F_int))
        self.psi = nn.Sequential(nn.Conv2d(F_int, 1, 1, bias=False), nn.BatchNorm2d(1), nn.Sigmoid())
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        g1, x1 = self.W_g(g), self.W_x(x)
        if g1.shape != x1.shape:
            g1 = F.interpolate(g1, size=x1.shape[2:], mode="bilinear", align_corners=False)
        return x * self.psi(self.relu(g1 + x1))

class UNet25D(nn.Module):
    def __init__(self, in_channels: int = 20, num_classes: int = 5, features: List[int] = [64, 128, 256, 512], use_residual: bool = False, use_attention: bool = False):
        super().__init__()
        self.use_attention = use_attention
        self.pool = nn.MaxPool2d(2, 2)
        self.downs, self.ups, self.attentions = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        Block = ResidualBlock if use_residual else DoubleConv

        in_ch = in_channels
        for f in features:
            self.downs.append(Block(in_ch, f))
            in_ch = f

        self.bottleneck = Block(features[-1], features[-1] * 2)

        for f in reversed(features):
            self.ups.append(nn.ConvTranspose2d(f * 2, f, 2, stride=2))
            if use_attention:
                self.attentions.append(AttentionGate(F_g=f, F_l=f, F_int=f // 2))
            self.ups.append(Block(f * 2, f))

        self.final_conv = nn.Conv2d(features[0], num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips: List[torch.Tensor] = []
        for down in self.downs:
            x = down(x)
            skips.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)
        skips = skips[::-1]
        att_idx = 0

        for i in range(0, len(self.ups), 2):
            x = self.ups[i](x)
            skip = skips[i // 2]
            if x.shape != skip.shape:
                x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
            if self.use_attention:
                skip = self.attentions[att_idx](x=skip, g=x)
                att_idx += 1
            x = torch.cat([skip, x], dim=1)
            x = self.ups[i + 1](x)
        return self.final_conv(x)


# =============================================================================
# 2. PRE-PROCESSING & DATA LOADER
# =============================================================================

def normalize_volume(volume: np.ndarray) -> np.ndarray:
    mask = volume > 0
    if mask.sum() > 0:
        brain_pixels = volume[mask]
        p1 = np.percentile(brain_pixels, 1)
        p99 = np.percentile(brain_pixels, 99)
        brain_pixels_clipped = np.clip(brain_pixels, a_min=p1, a_max=p99)
        mean = brain_pixels_clipped.mean()
        std = brain_pixels_clipped.std()
        volume[mask] = (brain_pixels_clipped - mean) / (std + 1e-8)
    return volume

def load_brats_patient_with_gt(patient_dir: str) -> Tuple[torch.Tensor, np.ndarray]:
    modalities = ["*t1c.nii*", "*t1n.nii*", "*t2f.nii*", "*t2w.nii*"]
    vols: List[np.ndarray] = []
    
    for mod in modalities:
        matches = glob.glob(os.path.join(patient_dir, mod))
        if not matches:
            raise FileNotFoundError(f"Modalitas hilang: {mod} di {patient_dir}")
        vol = nib.load(matches[0]).get_fdata().astype(np.float32)
        vol = normalize_volume(vol)
        vol = np.transpose(vol, (2, 0, 1))
        vols.append(vol)
        
    volume_3d = torch.tensor(np.stack(vols, axis=0), dtype=torch.float32)
    
    gt_vol = None
    gt_matches = glob.glob(os.path.join(patient_dir, "*seg.nii*"))
    if gt_matches:
        gt_vol = nib.load(gt_matches[0]).get_fdata().astype(np.uint8)
        gt_vol = np.transpose(gt_vol, (2, 0, 1))
        
    return volume_3d, gt_vol

def extract_25d_stack_padded(padded_vol: torch.Tensor, original_d_idx: int, num_slices: int) -> torch.Tensor:
    C = padded_vol.shape[0]
    slice_stack = padded_vol[:, original_d_idx : original_d_idx + num_slices, :, :]
    return slice_stack.reshape(C * num_slices, slice_stack.shape[2], slice_stack.shape[3])


# =============================================================================
# 3. METRIK KUANTITATIF (GLOBAL & LESION-WISE) & POST-PROCESSING
# =============================================================================

def apply_cca_threshold(pred_mask: np.ndarray, min_size: int = 100) -> np.ndarray:
    if min_size <= 0: return pred_mask
    
    s = generate_binary_structure(3, 3)
    cleaned_mask = np.zeros_like(pred_mask)
    
    for class_idx in np.unique(pred_mask):
        if class_idx == 0: continue 
        
        class_bin = (pred_mask == class_idx)
        labeled_array, num_features = label(class_bin, structure=s)
        
        for i in range(1, num_features + 1):
            component = (labeled_array == i)
            if component.sum() >= min_size:
                cleaned_mask[component] = class_idx
                
    return cleaned_mask

def compute_dice(pred: np.ndarray, gt: np.ndarray) -> float:
    intersection = np.logical_and(pred, gt).sum()
    total = pred.sum() + gt.sum()
    if total == 0: return 1.0
    return (2.0 * intersection) / total

def compute_hd95(pred: np.ndarray, gt: np.ndarray) -> float:
    if pred.sum() == 0 and gt.sum() == 0: return 0.0
    if pred.sum() == 0 or gt.sum() == 0: return 373.0
    pred_pts = np.argwhere(pred)
    gt_pts = np.argwhere(gt)
    hd_forward = directed_hausdorff(pred_pts, gt_pts)[0]
    hd_backward = directed_hausdorff(gt_pts, pred_pts)[0]
    return max(hd_forward, hd_backward)

def compute_lesion_wise_metrics(pred: np.ndarray, gt: np.ndarray) -> Tuple[float, float]:
    if pred.sum() == 0 and gt.sum() == 0: return 1.0, 0.0
    if gt.sum() == 0 and pred.sum() > 0: return 0.0, 373.0
    
    gt_labels, num_gt = label(gt)
    pred_labels, num_pred = label(pred)
    
    lesion_dscs, lesion_hds = [], []
    
    for i in range(1, num_gt + 1):
        gt_lesion = (gt_labels == i)
        pred_overlap = pred & gt_lesion
        if pred_overlap.sum() > 0:
            lesion_dscs.append(compute_dice(pred, gt_lesion))
            lesion_hds.append(compute_hd95(pred, gt_lesion))
        else:
            lesion_dscs.append(0.0)
            lesion_hds.append(373.0)
            
    for j in range(1, num_pred + 1):
        pred_lesion = (pred_labels == j)
        if (pred_lesion & gt).sum() == 0:
            lesion_dscs.append(0.0)
            lesion_hds.append(373.0)
            
    if not lesion_dscs: return 0.0, 373.0
    return float(np.mean(lesion_dscs)), float(np.mean(lesion_hds))

def evaluate_brats_regions(pred_3d: np.ndarray, gt_3d: np.ndarray) -> Dict[str, dict]:
    results = {}
    regions = {
        "WT": ((pred_3d == 1) | (pred_3d == 2) | (pred_3d == 3), (gt_3d == 1) | (gt_3d == 2) | (gt_3d == 3)),
        "TC": ((pred_3d == 1) | (pred_3d == 3), (gt_3d == 1) | (gt_3d == 3)),
        "ET": (pred_3d == 3, gt_3d == 3)
    }
    
    for reg_name, (pred_mask, gt_mask) in regions.items():
        g_dsc = compute_dice(pred_mask, gt_mask)
        g_hd = compute_hd95(pred_mask, gt_mask)
        l_dsc, l_hd = compute_lesion_wise_metrics(pred_mask, gt_mask)
        
        results[reg_name] = {
            "G_DSC": g_dsc, "G_HD": g_hd,
            "L_DSC": l_dsc, "L_HD": l_hd
        }
    return results


# =============================================================================
# 4. INFERENSI 3D & PENYIMPANAN RAW DATA
# =============================================================================

def infer_3d_volume(model: nn.Module, volume_3d: torch.Tensor, num_slices: int, device: torch.device) -> np.ndarray:
    C, D, H, W = volume_3d.shape
    pad_size = num_slices // 2
    padded_vol = F.pad(volume_3d.unsqueeze(0), (0,0, 0,0, pad_size, pad_size), mode='replicate').squeeze(0)
    
    pred_3d = np.zeros((D, H, W), dtype=np.uint8)
    model.eval()
    
    with torch.no_grad():
        for d in range(D):
            input_25d = extract_25d_stack_padded(padded_vol, d, num_slices).unsqueeze(0).to(device)
            logits = model(input_25d)
            pred_class = torch.argmax(F.softmax(logits, dim=1), dim=1)
            pred_3d[d, :, :] = pred_class[0].cpu().numpy()
            
    return pred_3d

def _extract_state_dict(raw_obj: object) -> Dict[str, torch.Tensor]:
    if isinstance(raw_obj, dict):
        if "state_dict" in raw_obj: raw_obj = raw_obj["state_dict"]
        elif "model_state_dict" in raw_obj: raw_obj = raw_obj["model_state_dict"]
    return { (k[7:] if k.startswith("module.") else k): v for k, v in raw_obj.items() }

def run_evaluation_pipeline(base_dir: str, test_root_dir: str, output_dir: str, num_slices: int) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[INFO] Menggunakan Device: {device} | Arsitektur: {num_slices} Slices")

    # Buat folder khusus raw predictions (menyimpan .nii.gz)
    raw_pred_dir = os.path.join(output_dir, "raw_predictions")
    os.makedirs(raw_pred_dir, exist_ok=True)

    specs = [
        ("U-Net", False, False, f"best_UNet_{num_slices}S.pth"),
        ("ResU-Net", True, False, f"best_ResUNet_{num_slices}S.pth"),
        ("Attention U-Net", False, True, f"best_AttentionUNet_{num_slices}S.pth"),
        ("Attention ResU-Net", True, True, f"best_AttentionResUNet_{num_slices}S.pth"),
    ]
    
    models = {}
    for name, res, att, file_name in specs:
        weight_path = os.path.join(base_dir, file_name)
        if os.path.exists(weight_path):
            net = UNet25D(in_channels=4*num_slices, num_classes=5, use_residual=res, use_attention=att)
            net.load_state_dict(_extract_state_dict(torch.load(weight_path, map_location="cpu")), strict=True)
            net.to(device)
            models[name] = net

    patient_dirs = sorted([os.path.join(test_root_dir, d) for d in os.listdir(test_root_dir) 
                           if os.path.isdir(os.path.join(test_root_dir, d))])
    
    all_patients_metrics = {}

    for pat_dir in patient_dirs:
        pat_id = os.path.basename(pat_dir)
        volume_3d, gt_3d = load_brats_patient_with_gt(pat_dir)
        
        patient_results = {}
        
        for m_name, net in models.items():
            # 1. Inferensi Mentah 
            pred_3d_raw = infer_3d_volume(net, volume_3d, num_slices, device)
            
            # 2. Pembersihan Artefak 2.5D
            pred_3d = apply_cca_threshold(pred_3d_raw, min_size=100)
            
            # 3. Simpan Hasil Prediksi dalam format NIfTI (.nii.gz)
            nifti_img = nib.Nifti1Image(pred_3d, affine=np.eye(4))
            m_name_clean = m_name.replace(" ", "_")
            nib.save(nifti_img, os.path.join(raw_pred_dir, f"{pat_id}_{m_name_clean}.nii.gz"))
            
            # 4. Hitung Metrik
            if gt_3d is not None:
                metrics = evaluate_brats_regions(pred_3d, gt_3d)
                avg_g_dsc = float(np.mean([metrics[r]["G_DSC"] for r in ["WT", "TC", "ET"]]))
                avg_l_dsc = float(np.mean([metrics[r]["L_DSC"] for r in ["WT", "TC", "ET"]]))
                
                patient_results[m_name] = {
                    "Avg_G_DSC": avg_g_dsc,
                    "Avg_L_DSC": avg_l_dsc,
                    "Regions": metrics
                }

        if patient_results:
            all_patients_metrics[pat_id] = patient_results
            print(f"[SELESAI] Pasien {pat_id} berhasil diproses dan disimpan.")
            
    # Ekspor semua hasil metrik ke file JSON
    json_path = os.path.join(output_dir, f"metrics_{num_slices}S.json")
    with open(json_path, 'w') as f:
        json.dump(all_patients_metrics, f, indent=4)
    print(f"\n[SUKSES] Seluruh log metrik telah diekspor ke: {json_path}")

if __name__ == "__main__":
    # 1. Jalankan Evaluasi untuk 3 Slices
    print("="*60)
    print("MEMULAI INFERENSI CEPAT 3 SLICES")
    print("="*60)
    run_evaluation_pipeline(
        base_dir="./models/3S", 
        test_root_dir="./test_dataset",
        output_dir="./output_3S", 
        num_slices=3
    )
    
    # 2. Jalankan Evaluasi untuk 5 Slices
    print("\n" + "="*60)
    print("MEMULAI INFERENSI CEPAT 5 SLICES")
    print("="*60)
    run_evaluation_pipeline(
        base_dir="./models/5S", 
        test_root_dir="./test_dataset",
        output_dir="./output_5S", 
        num_slices=5
    )